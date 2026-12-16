"""Editor smoke tests (skipped without PyQt6 or a display)."""

import os

import pytest

from conftest import DATA

pytest.importorskip("PyQt6")
if not os.environ.get("DISPLAY") and os.name != "nt":
    pytest.skip("no display available", allow_module_level=True)

DESIGNS = DATA.parents[3] / "Instrumentation" / "IRFTS" / "designs"


@pytest.fixture
def window(monkeypatch, tmp_path):
    from rays.gui import settings

    # Never touch the user's ~/.config/rays/editor.json.
    monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(settings, "CONFIG_FILE", tmp_path / "editor.json")
    from rays.gui.app import application
    from rays.gui.window import EditorWindow

    app = application()

    # Error dialogs would block a headless test: turn them into failures.
    def fail(self, title, message):
        raise AssertionError(f"{title}: {message}")

    monkeypatch.setattr(EditorWindow, "_error", fail)
    editor = EditorWindow()
    yield editor
    editor.close()
    app.processEvents()


def test_every_registered_component_can_be_added_and_edited(window):
    from rays.core.components import component_names

    for name in component_names():
        window.add_type_combo.setCurrentText(name)
        window._add_component()
        assert window.model.components[window.selected_index].component_type == name
        window._show_component_panel()
        window._apply_component_changes()
    window._trace_rays()
    assert window.current_rays


def test_legacy_design_loads_traces_and_renders(window):
    window._load_architecture(DATA / "yang.json")
    window._trace_rays()
    for view in ("xy", "xz", "yz"):
        window._set_view(view)
    assert window.current_rays
    assert window.current_file.endswith("yang.json")


def test_material_edit_from_the_panel(window):
    index = [s.name for s in window.model.components].index("BS")
    window.selected_index = index
    window._show_component_panel()
    window.component_vars["material"].set("Custom")
    window.component_vars["material.n"].set(1.6)
    window._apply_component_changes()
    assert window.model.components[index].params["material"] == {"name": "Custom", "n": 1.6}


def test_trace_settings_and_move_scan(window):
    window._show_trace_panel()
    window.trace_vars["n_rays"].set(7)
    window.trace_vars["seed"].set("")
    assert window._apply_trace_settings()
    assert window.model.source.n_rays == 7 and window.model.source.seed is None
    window._show_move_panel()
    window.move_vars["points"].set(3)
    window._run_move_scan()
    assert window.move_result_window is not None


def test_invalid_value_is_rejected(window, monkeypatch):
    from rays.gui.window import EditorWindow

    errors = []
    monkeypatch.setattr(EditorWindow, "_error", lambda self, title, message: errors.append(title))
    window.selected_index = 0
    window._show_component_panel()
    before = window.model.components[0].position
    window.component_vars["position_x"].set("abc")
    window._apply_component_changes()
    assert errors and window.model.components[0].position == before


def test_3d_view_selects_by_clicking(window):
    pytest.importorskip("pyvistaqt")
    from PyQt6.QtWidgets import QApplication

    window.show()  # the render window needs a real size to pick
    window._trace_rays()
    window._set_view("3d")
    assert window.current_view == "3d"
    QApplication.processEvents()
    view = window.view_3d
    view.render()
    renderer = view.renderer
    renderer.SetWorldPoint(*window.system.component_by_name("BS").position, 1.0)
    renderer.WorldToDisplay()
    x, y, _ = renderer.GetDisplayPoint()
    assert view.pick(int(x), int(y)) == "BS"
    window._on_pick_3d("BS")
    QApplication.processEvents()
    assert window._selected_name() == "BS"
    window._set_view("yz")
    assert window.current_view == "yz" and window.view_2d == "yz"


@pytest.mark.skipif(not DESIGNS.exists(), reason="IRFTS designs not available")
@pytest.mark.parametrize("name", ["classic_cc_fixed", "classic_cc_quadrature"])
def test_irfts_designs(window, name):
    window._load_architecture(DESIGNS / f"{name}.json")
    window._trace_rays()
    assert window.current_rays


def test_3d_button_is_disabled_without_pyvista(monkeypatch, tmp_path):
    from rays import viz3d
    from rays.gui import settings
    from rays.gui.app import application
    from rays.gui.window import EditorWindow

    monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(settings, "CONFIG_FILE", tmp_path / "editor.json")
    monkeypatch.setattr(viz3d, "available_qt", lambda: False)
    application()
    editor = EditorWindow()
    try:
        assert not editor.view_actions["3d"].isEnabled()
        editor._show_view_3d()
        assert editor.current_view != "3d"
    finally:
        editor.close()


def test_theme_switch_is_saved(window):
    from rays.gui import settings, theme

    window._set_theme("light")
    assert window.theme is theme.LIGHT
    assert settings.get_setting(theme.SETTING_KEY) == "light"
    assert theme.current() is theme.LIGHT
    window._set_view("xy")
    window._set_theme("dark")
    assert window.theme is theme.DARK


def test_return_in_panel_field_does_not_crash(window, tmp_path):
    """Return in a field rebuilds the panel that holds it; the field used to be
    deleted during its own signal (segfault, e.g. flipping a lens radius)."""
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication

    window.add_type_combo.setCurrentText("Lens")
    window._add_component()
    for value in ("-50", "50", "-50"):
        field = window.component_vars["radius1"]
        field.widget.setText(value)
        QTest.keyClick(field.widget, Qt.Key.Key_Return)
        QApplication.processEvents()
        spec = window.model.components[window.selected_index]
        assert spec.params["radius1"] == float(value)
    # Same for the configuration panel, rebuilt by its own Return.
    field = next(f for _, f in window.config_vars.values() if f.widget.metaObject().className() == "QLineEdit")
    QTest.keyClick(field.widget, Qt.Key.Key_Return)
    QApplication.processEvents()


def test_unhandled_exception_is_printed(capfd):
    from rays.gui import errors

    seen = []
    errors.set_console(seen.append)
    try:
        errors.report(ValueError("boom"), "test")
    finally:
        errors.set_console(None)
    assert "ValueError: boom" in capfd.readouterr().err
    assert "ValueError: boom" in seen[0]


def test_broadband_source_and_colour_in_trace_panel(window):
    from PyQt6.QtWidgets import QApplication

    window._show_trace_panel()
    window.trace_vars["spectrum"].widget.setCurrentText("blackbody")  # rebuilds the panel
    QApplication.processEvents()
    assert "temperature" in window.trace_vars and "wavelength" not in window.trace_vars
    window.trace_vars["n_wavelengths"].set(8)
    window.trace_vars["color"].set("#ff8800")
    window._trace_rays()
    source = window.model.source
    assert (source.spectrum, source.n_wavelengths, source.color) == ("blackbody", 8, "#ff8800")
    assert len({ray.wavelength for ray in window.current_rays}) == 8
    for view in ("xy", "3d", "xz"):
        window._set_view(view)
    window.trace_vars["spectrum"].widget.setCurrentText("mono")
    QApplication.processEvents()
    assert "wavelength" in window.trace_vars


def test_several_sources_in_the_editor(window):
    window._show_trace_panel()
    window._add_source()
    assert len(window.model.sources) == 2 and window.source_index == 1
    window.trace_vars["name"].set("sun")
    window._trace_rays()
    assert window.model.sources[1].name == "sun"
    assert {ray.source_index for ray in window.current_rays} == {0, 1}
    for view in ("xy", "3d", "xz"):
        window._set_view(view)
    # Switch to the first source, then remove the second.
    window.trace_vars["source"].widget.setCurrentText("SRC")
    assert window.source_index == 0
    window.source_index = 1
    window._remove_source()
    assert len(window.model.sources) == 1


def test_move_settings_are_kept_between_panels_and_sessions(window):
    from rays.gui.window import EditorWindow

    window._show_move_panel()
    window.move_vars["minimum"].set(-0.25)
    window.move_vars["maximum"].set(0.75)
    window.move_vars["points"].set(301)
    window._show_trace_panel()
    window._show_move_panel()
    assert window.move_vars["minimum"].get() == -0.25
    assert window.move_vars["points"].get() == 301
    window._show_component_panel()
    # A new editor (new session) gets them back from the settings.
    other = EditorWindow()
    try:
        other._show_move_panel()
        assert other.move_vars["maximum"].get() == 0.75
        assert other.move_vars["points"].get() == 301
    finally:
        other.close()


def test_fiber_source_in_trace_panel(window):
    from PyQt6.QtWidgets import QApplication

    window._show_trace_panel()
    window.trace_vars["kind"].widget.setCurrentText("fiber")  # rebuilds the panel
    QApplication.processEvents()
    assert "core_diameter" in window.trace_vars and "radius" not in window.trace_vars
    window.trace_vars["core_diameter"].set(105)
    window.trace_vars["n_rays"].set(20)
    window._trace_rays()
    assert window.model.source.kind == "fiber" and window.model.source.core_diameter == 105
    assert window.current_rays


def test_catalogue_part_and_source_preset(window):
    index = window.add_part_combo.findData("BSW28")
    window.add_part_combo.setCurrentIndex(index)
    window._add_part()
    spec = window.model.components[window.selected_index]
    assert spec.part == "BSW28" and spec.params["coating"].startswith("Thorlabs BSW28")
    assert window.component_vars["coating"].get() == spec.params["coating"]
    window._apply_component_changes()
    window._show_trace_panel()
    window.trace_vars["preset"].set("HNL020LB")
    window._apply_source_preset()
    assert window.model.source.radius == pytest.approx(0.315)
    window._trace_rays()
    assert window.current_rays
