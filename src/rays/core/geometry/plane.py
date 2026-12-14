"""Infinite plane ``z = 0`` in the local frame of a :class:`Transform`."""

from __future__ import annotations

import numpy as np

from .transform import Transform

#: Below this |direction·normal| a ray is considered parallel to the plane.
PARALLEL_TOLERANCE = 1e-12

#: Intersections closer than this distance (mm) are ignored, so that a ray
#: leaving a surface does not hit it again immediately.
MIN_DISTANCE = 1e-9


class Plane:
    def __init__(self, transform: Transform):
        self.transform = transform

    def intersect(self, origins, directions) -> np.ndarray:
        """
        Distances along rays ``(N, 3)`` to the plane; ``inf`` where a ray is
        parallel to the plane or the plane is behind (or at) its origin.
        """
        # Only the local z components are needed: z = (p - position)·normal.
        normal = self.transform.normal_world
        oz = (np.asarray(origins) - self.transform.position) @ normal
        dz = np.asarray(directions) @ normal
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = -oz / dz
        miss = (np.abs(dz) < PARALLEL_TOLERANCE) | ~(distance > MIN_DISTANCE)
        return np.where(miss, np.inf, distance)
