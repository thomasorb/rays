"""Editor smoke test, run in a hidden window (skipped without a display)."""

import os

import pytest

from conftest import DATA

tb = pytest.importorskip("ttkbootstrap")
if not os.environ.get("DISPLAY") and os.name != "nt":
    pytest.skip("no display available", allow_module_level=True)


@pytest.fixture
def app(monkeypatch, tmp_path):
    from rays.gui import settings

    # Never touch the user's ~/.config/rays/editor.json.
    monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(settings, "CONFIG_FILE", tmp_path / "editor.json")
    from rays.gui import app as app_module
    from rays.gui import component_panel
    from rays.gui.app import OpticalEditorApp

    # Error dialogs would block a headless test: turn them into failures.
    def fail(title, message):
        raise AssertionError(f"{title}: {message}")

    for module in (app_module, component_panel):
        monkeypatch.setattr(module.messagebox, "showerror", fail)

    root = tb.Window()
    root.withdraw()
    editor = OpticalEditorApp(root=root)
    yield editor
    root.destroy()


def test_every_registered_component_can_be_added_and_edited(app):
    from rays.core.components import component_names

    for name in component_names():
        app.add_type_var.set(name)
        app._add_component()
        assert app.model.components[app.selected_index].component_type == name
        app._show_component_panel()
        app._apply_component_changes()
    app._trace_rays()
    assert app.current_rays


def test_legacy_design_loads_traces_and_renders(app):
    from rays.core.layout import Layout

    app.model = Layout.load_json(DATA / "yang.json")
    app._rebuild_system()
    app._trace_rays()
    for view in ("xy", "xz", "yz"):
        app._set_view(view)
    assert app.current_rays


def test_material_edit_from_the_panel(app):
    index = [s.name for s in app.model.components].index("BS")
    app.selected_index = index
    app._show_component_panel()
    app.component_vars["material"].set("Custom")
    app.component_vars["material.n"].set(1.6)
    app._apply_component_changes()
    assert app.model.components[index].params["material"] == {"name": "Custom", "n": 1.6}
