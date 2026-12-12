"""Infinite plane ``z = 0`` in the local frame of a :class:`Transform`."""

from __future__ import annotations

from .transform import Transform

#: Below this |direction·normal| a ray is considered parallel to the plane.
PARALLEL_TOLERANCE = 1e-12

#: Intersections closer than this distance (mm) are ignored, so that a ray
#: leaving a surface does not hit it again immediately.
MIN_DISTANCE = 1e-9


class Plane:
    def __init__(self, transform: Transform):
        self.transform = transform

    def intersect(self, ray_origin, ray_direction) -> float | None:
        """
        Distance along the ray to the plane, or ``None`` when the ray is
        parallel to the plane or the plane is behind (or at) the origin.
        """
        origin = self.transform.world_to_local_point(ray_origin)
        direction = self.transform.world_to_local_vector(ray_direction)
        dz = direction[2]
        if abs(dz) < PARALLEL_TOLERANCE:
            return None
        distance = -origin[2] / dz
        if distance <= MIN_DISTANCE:
            return None
        return distance
