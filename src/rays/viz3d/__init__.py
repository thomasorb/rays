"""
Read-only 3D view of a layout (components and rays), drawn with pyvista.

pyvista is an optional dependency (``pip install rays[3d]``): this package
imports it only when a scene is built, and :func:`available` tells whether
it can be used. Nothing here changes the physics or the layout.

* :func:`build_scene` adds components, source and rays to a
  ``pyvista.Plotter``;
* :func:`show` opens them in a standalone interactive window;
* :class:`rays.viz3d.tkview.View3D` embeds the scene in a Tk window (used
  by the Tk editor's "3D" button), and :class:`rays.viz3d.qtview.QtView3D`
  in a Qt window (needs pyvistaqt; used by the Qt editor).
"""

from __future__ import annotations

import importlib.util


def available() -> bool:
    """True if pyvista (and VTK) can be imported."""
    return importlib.util.find_spec("pyvista") is not None


def available_qt() -> bool:
    """True if the Qt 3D view can be used (pyvista and pyvistaqt)."""
    return available() and importlib.util.find_spec("pyvistaqt") is not None


def build_scene(plotter, system, rays=None, source=None, labels=True):
    """See :func:`rays.viz3d.scene.build_scene`."""
    from .scene import build_scene as _build

    return _build(plotter, system, rays=rays, source=source, labels=labels)


def show(system, rays=None, source=None, labels=True, **plotter_options):
    """See :func:`rays.viz3d.scene.show`."""
    from .scene import show as _show

    return _show(system, rays=rays, source=source, labels=labels, **plotter_options)


__all__ = ["available", "available_qt", "build_scene", "show"]
