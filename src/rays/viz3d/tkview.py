"""
Tk widget showing a 3D scene, rendered off screen by pyvista.

The VTK wheels have no Tk render window, so the scene is rendered off
screen and shown as an image; the mouse moves the camera:

* left click: pick a component (``on_pick`` callback);
* left drag: rotate (orbit around the focal point);
* right drag, middle drag or shift + left drag: pan;
* wheel: zoom;
* double click or ``r``: reset the camera.

The view is read only: it never changes the layout.
"""

from __future__ import annotations

import tkinter as tk

import numpy as np
import pyvista as pv
from PIL import Image, ImageTk
from vtkmodules.vtkRenderingCore import vtkCellPicker

from .scene import build_scene, component_of_actor

#: Degrees of rotation per pixel of mouse drag.
ROTATION_SPEED = 0.4
#: Zoom factor per wheel step.
ZOOM_STEP = 1.15
#: A press and release closer than this (pixels) is a click, not a drag.
CLICK_TOLERANCE = 3
#: Picking tolerance, as a fraction of the window diagonal (thin edges).
PICK_TOLERANCE = 0.005


class View3D(tk.Frame):
    """
    Frame holding an interactive (rotate, pan, zoom) 3D view.

    ``on_pick(name)`` is called with the name of the component clicked
    (``None`` if the click hit no component).
    """

    def __init__(self, master, background="white", on_pick=None, **kwargs):
        super().__init__(master, **kwargs)
        self.on_pick = on_pick
        self._picker = vtkCellPicker()
        self._picker.SetTolerance(PICK_TOLERANCE)
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(self, highlightthickness=0, background=background, takefocus=1)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self._background = background
        self._size = (640, 480)
        self.plotter = pv.Plotter(off_screen=True, window_size=self._size)
        self.plotter.set_background(background)
        self._photo = None
        self._image_id = None
        self._drag = None
        self._render_pending = False
        self._has_scene = False

        canvas = self.canvas
        canvas.bind("<Configure>", self._on_resize)
        canvas.bind("<ButtonPress-1>", lambda e: self._start(e, "rotate"))
        canvas.bind("<Shift-ButtonPress-1>", lambda e: self._start(e, "pan"))
        canvas.bind("<ButtonPress-2>", lambda e: self._start(e, "pan"))
        canvas.bind("<ButtonPress-3>", lambda e: self._start(e, "pan"))
        for button in (1, 2, 3):
            canvas.bind(f"<B{button}-Motion>", self._on_drag)
            canvas.bind(f"<ButtonRelease-{button}>", self._stop)
        canvas.bind("<Double-Button-1>", lambda e: self.reset_camera())
        canvas.bind("<MouseWheel>", self._on_wheel)  # Windows, macOS
        canvas.bind("<Button-4>", lambda e: self.zoom(ZOOM_STEP))  # X11
        canvas.bind("<Button-5>", lambda e: self.zoom(1 / ZOOM_STEP))
        canvas.bind("<Key-r>", lambda e: self.reset_camera())

    # ------------------------------------------------------------------
    # Scene
    # ------------------------------------------------------------------

    def set_scene(self, system, rays=None, source=None, selected=None, keep_camera=True):
        """
        Show ``system`` (and ``rays``), with the component named
        ``selected`` outlined; keeps the camera unless it is the first scene.
        """
        camera = self.plotter.camera_position if (keep_camera and self._has_scene) else None
        self.plotter.clear_actors()
        for title in list(self.plotter.scalar_bars.keys()):
            self.plotter.remove_scalar_bar(title)
        build_scene(self.plotter, system, rays=rays, source=source, selected=selected)
        if not self._has_scene:
            self.plotter.add_axes()
        if camera is None:
            self.plotter.view_isometric()
            self.plotter.reset_camera()
        else:
            self.plotter.camera_position = camera
        self._has_scene = True
        self.request_render()

    def reset_camera(self):
        self.plotter.view_isometric()
        self.plotter.reset_camera()
        self.request_render()

    def close(self):
        self.plotter.close()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def request_render(self):
        """Render at the next idle moment (several requests make one render)."""
        if not self._render_pending:
            self._render_pending = True
            self.after_idle(self._render)

    def _render(self):
        self._render_pending = False
        if not self.winfo_exists():
            return
        self.plotter.window_size = self._size
        self.plotter.render()
        image = np.asarray(self.plotter.screenshot(return_img=True))
        self._photo = ImageTk.PhotoImage(Image.fromarray(image), master=self.canvas)
        if self._image_id is None:
            self._image_id = self.canvas.create_image(0, 0, anchor="nw", image=self._photo)
        else:
            self.canvas.itemconfigure(self._image_id, image=self._photo)

    def _on_resize(self, event):
        size = (max(event.width, 16), max(event.height, 16))
        if size != self._size:
            self._size = size
            self.request_render()

    # ------------------------------------------------------------------
    # Mouse
    # ------------------------------------------------------------------

    def _start(self, event, mode):
        self.canvas.focus_set()
        self._drag = (mode, event.x, event.y)
        self._press = (mode, event.x, event.y)

    def _stop(self, event):
        press, self._press, self._drag = getattr(self, "_press", None), None, None
        if press is None or press[0] != "rotate":
            return
        if abs(event.x - press[1]) + abs(event.y - press[2]) <= CLICK_TOLERANCE:
            name = self.pick(event.x, event.y)
            if self.on_pick is not None:
                self.on_pick(name)

    def pick(self, x, y) -> str | None:
        """Name of the component under the canvas pixel (x, y), or None."""
        # VTK counts pixels from the bottom of the window.
        if not self._picker.Pick(x, self._size[1] - 1 - y, 0, self.plotter.renderer):
            return None
        return component_of_actor(self.plotter, self._picker.GetActor())

    def _on_drag(self, event):
        if self._drag is None:
            return
        mode, x0, y0 = self._drag
        dx, dy = event.x - x0, event.y - y0
        self._drag = (mode, event.x, event.y)
        if mode == "rotate":
            self.rotate(dx, dy)
        else:
            self.pan(dx, dy)

    def _on_wheel(self, event):
        self.zoom(ZOOM_STEP if event.delta > 0 else 1 / ZOOM_STEP)

    def rotate(self, dx, dy):
        camera = self.plotter.camera
        camera.Azimuth(-dx * ROTATION_SPEED)
        camera.Elevation(dy * ROTATION_SPEED)
        camera.OrthogonalizeViewUp()
        self.plotter.renderer.ResetCameraClippingRange()
        self.request_render()

    def pan(self, dx, dy):
        """Move the camera and its focal point in the view plane."""
        camera = self.plotter.camera
        position = np.array(camera.position)
        focal = np.array(camera.focal_point)
        up = np.array(camera.up)
        forward = focal - position
        distance = np.linalg.norm(forward)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right) or 1.0
        up = np.cross(right, forward) / (distance or 1.0)
        # Size of a pixel at the focal distance.
        height = 2 * distance * np.tan(np.radians(camera.view_angle) / 2)
        scale = height / self._size[1]
        shift = (-dx * right + dy * up) * scale
        camera.position = tuple(position + shift)
        camera.focal_point = tuple(focal + shift)
        self.request_render()

    def zoom(self, factor):
        self.plotter.camera.Dolly(factor)
        self.plotter.renderer.ResetCameraClippingRange()
        self.request_render()
