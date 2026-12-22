"""Spherical surface (lens face)."""

from __future__ import annotations

import numpy as np

from .plane import MIN_DISTANCE
from .transform import Transform


class SphericalSurface:
    """
    Sphere of signed ``radius`` (mm) through the local origin, with its
    centre at local ``(0, 0, radius)``: a positive radius is convex towards
    local -z (light coming along +z sees a convex surface), as in the usual
    lens sign convention. Only the cap on the vertex side is used.
    """

    curved = True

    def __init__(self, transform: Transform, radius: float):
        if radius == 0 or not np.isfinite(radius):
            raise ValueError("Use a Plane for a flat surface.")
        self.transform = transform
        self.radius = float(radius)

    @property
    def center_local(self) -> np.ndarray:
        return np.array([0.0, 0.0, self.radius])

    def intersect(self, origins, directions) -> np.ndarray:
        origin = self.transform.world_to_local_point(origins)
        direction = np.asarray(directions) @ self.transform.matrix
        oc = origin - self.center_local
        b = np.einsum("ij,ij->i", direction, oc)
        c = np.einsum("ij,ij->i", oc, oc) - self.radius**2
        disc = b * b - c
        root = np.sqrt(np.where(disc >= 0, disc, 0.0))
        best = np.full(len(origin), np.inf)
        for t in (-b - root, -b + root):  # nearest root first
            z = origin[:, 2] + t * direction[:, 2]
            # Keep the cap on the vertex side of the centre.
            on_cap = (z - self.radius) * np.sign(self.radius) < 0
            ok = (disc >= 0) & (t > MIN_DISTANCE) & on_cap & np.isinf(best)
            best = np.where(ok, t, best)
        return best

    def normals(self, points) -> np.ndarray:
        local = self.transform.world_to_local_point(points)
        normal = (self.center_local - local) / self.radius
        return normal @ self.transform.inverse_matrix

    def sag(self, x, y):
        r2 = np.asarray(x) ** 2 + np.asarray(y) ** 2
        R = self.radius
        return R - np.sign(R) * np.sqrt(np.maximum(R * R - r2, 0.0))

    def side(self, points) -> np.ndarray:
        local = self.transform.world_to_local_point(points)
        return local[..., 2] - self.sag(local[..., 0], local[..., 1])


def make_surface(transform: Transform, radius: float, conic: float = 0.0):
    """Plane for ``radius == 0`` (flat), sphere, or conic when ``conic != 0``."""
    from .conic import ConicSurface
    from .plane import Plane

    if radius == 0:
        return Plane(transform)
    if conic != 0:
        return ConicSurface(transform, radius, conic)
    return SphericalSurface(transform, radius)
