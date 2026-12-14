"""
Single-surface optical elements.

:class:`OpticalElement` is one surface that the tracer can hit: it knows its
pose (:class:`~rays.core.geometry.Transform`), computes intersections and
turns the rays that hit it into child rays in :meth:`interact`. Both work
on all the rays of a :class:`~rays.core.tracing.RayBatch` at once.

:class:`SurfaceElement` adds a finite aperture shape (rectangle, disc, ...)
so that rays passing beside the surface miss it.
"""

from __future__ import annotations

import numpy as np

from ..components import Component
from ..geometry import Plane, Transform
from ..tracing.batch import RayBatch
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

    def intersect(self, origins, directions) -> np.ndarray:
        """Distances ``(N,)`` to the surface along the rays; ``inf`` if missed."""
        return self.surface.intersect(origins, directions)

    def interact(self, rays: RayBatch) -> RayBatch:
        """
        Handle rays that have just reached the surface.

        Returns their children (a new batch, possibly empty). Rays that end
        here are stopped with ``rays.stop(mask, reason)``; every other ray
        must have at least one child.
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

    def apply_wavefront_error(self, rays: RayBatch):
        """Add this element's OPD error at the hit points to the rays' OPL."""
        if self.wavefront_error is None or not len(rays):
            return
        local = self.transform.world_to_local_point(rays.origin)
        opd_error_m = np.broadcast_to(
            self.wavefront_error.opd(local[:, 0], local[:, 1]), (len(rays),)
        )
        rays.opl = rays.opl + metres_to_length(opd_error_m)


class SurfaceElement(OpticalElement, abstract=True):
    """A planar element limited by an aperture shape (``self.aperture``)."""

    aperture = None

    def intersect(self, origins, directions) -> np.ndarray:
        distance = self.surface.intersect(origins, directions)
        finite = np.isfinite(distance)
        hits = origins + np.where(finite, distance, 0.0)[:, None] * directions
        inside = self.aperture.contains(self.transform.world_to_local_point(hits))
        return np.where(finite & inside, distance, np.inf)

    def get_outline(self):
        """World-space closed outline of the surface."""
        return self.transform.local_to_world_point(self.aperture.outline())

    def outlines(self):
        return [self.get_outline()]
