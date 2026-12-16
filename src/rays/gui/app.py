"""Start the Qt editor."""

from __future__ import annotations

import sys
from pathlib import Path

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication

from ..core.layout import Layout
from .settings import apply_stored_settings, get_setting, set_last_directory, set_setting
from . import errors, theme
from .window import EditorWindow


def application() -> QApplication:
    """The running QApplication, created (with the dark theme) if needed."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
        app.setApplicationName("rays")
    app.setStyle("Fusion")
    app.setStyleSheet(theme.current().stylesheet())
    return app


def launch_optical_editor(model: Layout | None = None, path=None, view: str | None = None,
                     trace: bool = False):
    """
    Open the editor.

    * ``model`` given: edit it (``path`` is the file it comes from, if any).
    * ``path`` only: load that file.
    * neither: reopen the last edited file, or start from the classic
      Michelson preset.

    ``view`` ("xy", "xz", "yz" or "3d") overrides the last view; ``trace``
    traces the rays as soon as the window is open.
    """
    if model is None and path is not None:
        model = Layout.load_json(path)
    if model is None:
        last_file = get_setting("last_architecture")
        if last_file and Path(last_file).exists():
            try:
                model = Layout.load_json(last_file)
                path = last_file
            except Exception:
                pass
    if path is not None:
        path = str(Path(path).resolve())
        set_setting("last_architecture", path)
        set_last_directory(Path(path).parent)

    errors.install()
    apply_stored_settings()
    app = application()
    window = EditorWindow(model=model, path=path)
    errors.set_console(window._log)
    window.restore_geometry()
    window.show()
    if view is not None:
        window._set_view(view)
    if trace:
        QTimer.singleShot(200, window._trace_rays)
    return app.exec()
