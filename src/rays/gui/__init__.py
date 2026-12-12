"""
Tkinter editor of optical layouts (``python -m rays.gui``).

The editor is a thin front end: layouts are :class:`rays.core.layout.Layout`
objects and all physics is done by :mod:`rays.core`.
"""


def launch_optical_editor(model=None):
    from .app import launch_optical_editor as _launch

    _launch(model)


__all__ = ["launch_optical_editor"]
