"""
Single-surface optical elements.

:class:`OpticalElement` is one surface that the tracer can hit: it knows its
pose (:class:`~rays.core.geometry.Transform`), computes intersections and
turns an incoming ray into child rays in :meth:`interact`.

:class:`SurfaceElement` adds a finite aperture shape (rectangle, disc, ...)
so that rays passing beside the surface miss it.
"""

from __future__ import annotations

from ..components import Component
from ..geometry import Plane, Transform
from ..units import metres_to_length


class OpticalElement(Component, abstract=True):
    def __init__(self, name=None, position=None, rotation=None, wavefront_error=None):
        self.name = name
        self.transform = Transform(position=position, rotation=rotation)
        self.surface = Plane(self.transform)
        #: Optional :class:`~rays.core.optics.wavefront_error.WavefrontError`.
        self.wavefront_error = wavefront_error

    # ------------------------------------------------------------------
    # Pose
    # ------------------------------------------------------------------

    @property
    def position(self):
        return self.transform.position

    @position.setter
    def position(self, value):
        self.transform.position = value

    @property
    def rotation(self):
        return self.transform.rotation

    @property
    def normal(self):
        """Surface normal (local ``+z``) in world coordinates."""
        return self.transform.normal

    # ------------------------------------------------------------------
    # Tracing
    # ------------------------------------------------------------------

    def intersect(self, ray) -> float | None:
        """Distance to the surface along ``ray``, or ``None`` if missed."""
        return self.surface.intersect(ray.origin, ray.direction)

    def interact(self, ray) -> list:
        """
        Handle a ray that has just reached the surface.

        Must return the rays that continue (children) and/or the stopped
        incoming ray; the incoming ray must not be returned alive unchanged.
        """
        raise NotImplementedError

    def add_to_system(self, system):
        system.add_element(self)

    # ------------------------------------------------------------------
    # Wavefront errors
    # ------------------------------------------------------------------

    def randomize_wavefront_error(self):
        if self.wavefront_error is not None:
            self.wavefront_error.randomize()

    def apply_wavefront_error(self, ray):
        """Add this element's OPD error at the ray's hit point to its OPL."""
        if self.wavefront_error is None:
            return
        x, y, _ = self.transform.world_to_local_point(ray.origin)
        opd_error_m = self.wavefront_error.opd(x, y)
        ray.optical_length += metres_to_length(opd_error_m)
        ray.phase_errors.append({"element": self.name, "opd_error": opd_error_m})


class SurfaceElement(OpticalElement, abstract=True):
    """A planar element limited by an aperture shape (``self.aperture``)."""

    aperture = None

    def intersect(self, ray) -> float | None:
        distance = self.surface.intersect(ray.origin, ray.direction)
        if distance is None:
            return None
        hit = ray.origin + distance * ray.direction
        if not self.aperture.contains(self.transform.world_to_local_point(hit)):
            return None
        return distance

    def get_outline(self):
        """World-space closed outline of the surface."""
        return self.transform.local_to_world_point(self.aperture.outline())

    def outlines(self):
        return [self.get_outline()]
