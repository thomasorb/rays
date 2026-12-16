"""
Qt widget showing a 3D scene in a native VTK render window (pyvistaqt).

The mouse works as in any VTK window (left drag: rotate, middle drag or
shift + left drag: pan, wheel or right drag: zoom); a left click without
dragging picks a component (``on_pick`` callback); ``r`` resets the camera.
The view is read only: it never changes the layout.
"""

from __future__ import annotations

from pyvistaqt import QtInteractor
from vtkmodules.vtkRenderingCore import vtkCellPicker

from .scene import build_scene, component_of_actor

#: A press and release closer than this (pixels) is a click, not a drag.
CLICK_TOLERANCE = 3
#: Picking tolerance, as a fraction of the window diagonal (thin edges).
PICK_TOLERANCE = 0.005


class QtView3D(QtInteractor):
    """
    Interactive 3D view. ``on_pick(name)`` is called with the name of the
    component clicked (``None`` if the click hit no component).
    """

    def __init__(self, parent=None, background="white", label_color=None,
                 color_of=None, on_pick=None, **kwargs):
        super().__init__(parent, **kwargs)
        self.on_pick = on_pick
        self.label_color = label_color
        self.color_of = color_of
        self.set_background(background)
        self.add_axes()
        self._picker = vtkCellPicker()
        self._picker.SetTolerance(PICK_TOLERANCE)
        self._press = None
        self._has_scene = False
        interactor = self.iren.interactor
        interactor.AddObserver("LeftButtonPressEvent", self._on_press)
        interactor.AddObserver("LeftButtonReleaseEvent", self._on_release)

    # ------------------------------------------------------------------

    def set_colors(self, background=None, label_color=None, color_of=None):
        """Change the colours; they apply from the next :meth:`set_scene`."""
        if background is not None:
            self.set_background(background)
        self.label_color = label_color
        self.color_of = color_of

    def set_scene(self, system, rays=None, source=None, selected=None, keep_camera=True,
                  source_labels=None):
        """
        Show ``system`` (and ``rays``), with the component named
        ``selected`` outlined; keeps the camera unless it is the first scene.
        """
        camera = self.camera_position if (keep_camera and self._has_scene) else None
        self.clear_actors()
        options = {} if self.color_of is None else {"color_of": self.color_of}
        build_scene(
            self, system, rays=rays, source=source, selected=selected,
            label_color=self.label_color, source_labels=source_labels, **options,
        )
        if camera is None:
            self.view_isometric()
            self.reset_camera()
        else:
            self.camera_position = camera
        self._has_scene = True
        self.render()

    def pick(self, x, y) -> str | None:
        """Name of the component at VTK display pixel (x, y) (origin at the bottom)."""
        if not self._picker.Pick(x, y, 0, self.renderer):
            return None
        return component_of_actor(self, self._picker.GetActor())

    # ------------------------------------------------------------------

    def _on_press(self, interactor, _event):
        self._press = interactor.GetEventPosition()

    def _on_release(self, interactor, _event):
        press, self._press = self._press, None
        if press is None:
            return
        x, y = interactor.GetEventPosition()
        if abs(x - press[0]) + abs(y - press[1]) > CLICK_TOLERANCE:
            return
        name = self.pick(x, y)
        if self.on_pick is not None:
            self.on_pick(name)
