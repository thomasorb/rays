"""
Editor of optical layouts (command ``rays``, or ``python -m rays``), in
PyQt6 with a dark or light theme (View > Theme).

The editor is a thin front end: layouts are :class:`rays.core.layout.Layout`
objects and all physics is done by :mod:`rays.core`. The 3D view needs
pyvista and pyvistaqt (``pip install rays[3d]``).
"""


def launch_optical_editor(model=None, path=None, view=None, trace=False):
    """Open the editor (see :func:`rays.gui.app.launch_optical_editor`)."""
    from .app import launch_optical_editor as _launch

    return _launch(model, path=path, view=view, trace=trace)


__all__ = ["launch_optical_editor"]
