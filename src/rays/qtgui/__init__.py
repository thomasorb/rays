"""
Qt (PyQt6) editor of optical layouts, dark theme (``rays --qt``).

Same features as the Tk editor (:mod:`rays.gui`), which stays available.
The 3D view needs pyvista and pyvistaqt (``pip install rays[3d]``).
"""

from __future__ import annotations


def launch_qt_editor(model=None, path=None, view=None, trace=False):
    """See :func:`rays.qtgui.app.launch_qt_editor`."""
    from .app import launch_qt_editor as _launch

    return _launch(model, path=path, view=view, trace=trace)


__all__ = ["launch_qt_editor"]
