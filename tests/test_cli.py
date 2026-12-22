import os

import pytest

from rays import cli

from conftest import DATA


def test_report_from_preset(capsys):
    assert cli.main(["--preset", "classic", "--report", "--rays", "50"]) == 0
    out = capsys.readouterr().out
    assert "50 source rays" in out and "DETECTOR DET1" in out


def test_report_from_file_with_overrides(capsys):
    cli.main([str(DATA / "yang.json"), "--report", "-r", "1", "-w", "1550"])
    assert "1 source rays" in capsys.readouterr().out


def test_bad_arguments_exit_with_a_message():
    for argv in (["missing.json"], ["--report"], [str(DATA / "yang.json"), "--new"]):
        with pytest.raises(SystemExit):
            cli.main(argv)


def test_preset_names_match_the_presets():
    from rays.presets import PRESETS

    assert sorted(cli.preset_slug(name) for name in PRESETS) == [
        "classic", "corner-cube", "thesee", "thesee-without-telescope",
    ]


@pytest.fixture
def editor(monkeypatch, tmp_path):
    """Run the editor launch path without entering the Qt event loop."""
    pytest.importorskip("PyQt6")
    if not os.environ.get("DISPLAY") and os.name != "nt":
        pytest.skip("no display available")
    from rays.gui import app as app_module
    from rays.gui import settings, window

    monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(settings, "CONFIG_FILE", tmp_path / "editor.json")
    opened = {}
    original = window.EditorWindow.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        opened["app"] = self

    monkeypatch.setattr(window.EditorWindow, "__init__", init)

    class NoLoop:
        """Stands for the QApplication: closes the window instead of running."""

        def exec(self):
            opened["app"].close()
            return 0

    # Keep the real application alive: it must exist before any widget.
    opened["qt"] = app_module.application()
    monkeypatch.setattr(app_module, "application", NoLoop)
    return opened, settings


def test_open_file_then_reopen_it_without_argument(editor):
    opened, settings = editor
    cli.main([str(DATA / "temp.json"), "--view", "xy"])
    app = opened["app"]
    assert app.current_file == str(DATA / "temp.json")
    assert app.current_view == "xy"
    assert settings.get_setting("last_architecture") == str(DATA / "temp.json")

    cli.main(["--rays", "7"])
    app = opened["app"]
    assert app.current_file == str(DATA / "temp.json")
    assert app.model.source.n_rays == 7


def test_preset_is_not_attached_to_the_last_file(editor):
    opened, _ = editor
    cli.main([str(DATA / "temp.json")])
    cli.main(["--preset", "corner-cube"])
    assert opened["app"].current_file is None
    assert opened["app"].model.component("CC1")
