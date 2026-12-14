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


def test_3d_view_shows_components_and_rays(app):
    pytest.importorskip("pyvista")
    app._trace_rays()
    app._set_view("3d")
    assert app.current_view == "3d"
    app.root.update()
    assert app.view_3d.plotter.renderer.actors
    app.view_3d.rotate(30, 10)
    app.view_3d.pan(5, 5)
    app.view_3d.zoom(1.2)
    app.root.update()
    # Click on the beam splitter: it gets selected in the panel.
    view = app.view_3d
    view._render()
    renderer = view.plotter.renderer
    renderer.SetWorldPoint(*app.system.component_by_name("BS").position, 1.0)
    renderer.WorldToDisplay()
    x, y, _ = renderer.GetDisplayPoint()
    assert view.pick(int(x), view._size[1] - 1 - int(y)) == "BS"
    app._on_pick_3d("BS")
    assert app._selected_name() == "BS"
    app._on_pick_3d(None)
    assert app._selected_name() == "BS"
    app._set_view("yz")
    assert app.current_view == "yz" and app.view_2d == "yz"


def test_3d_button_is_disabled_without_pyvista(monkeypatch, tmp_path):
    from rays import viz3d
    from rays.gui import settings
    from rays.gui.app import OpticalEditorApp

    monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(settings, "CONFIG_FILE", tmp_path / "editor.json")
    monkeypatch.setattr(viz3d, "available", lambda: False)
    root = tb.Window()
    root.withdraw()
    try:
        editor = OpticalEditorApp(root=root)
        (button,) = [w for w in editor.toolbar.winfo_children() if w.cget("text") == "3D"]
        assert button.instate(["disabled"])
        editor._set_view("3d")
        assert editor.current_view != "3d"
    finally:
        root.destroy()
