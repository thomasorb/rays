"""
Tkinter editor of optical layouts (command ``rays``, or ``python -m rays``).

The editor is a thin front end: layouts are :class:`rays.core.layout.Layout`
objects and all physics is done by :mod:`rays.core`.
"""


def launch_optical_editor(model=None, path=None, view=None, trace=False):
    """Open the editor (see :func:`rays.gui.app.launch_optical_editor`)."""
    from .app import launch_optical_editor as _launch

    _launch(model, path=path, view=view, trace=trace)


__all__ = ["launch_optical_editor"]
