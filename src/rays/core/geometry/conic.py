"""Conic surface of revolution (telescope mirrors, conic lens faces)."""

from __future__ import annotations

import numpy as np

from .plane import MIN_DISTANCE
from .transform import Transform


class ConicSurface:
    """
    Conic of signed vertex ``radius`` (mm) and conic constant ``conic``
    (0: sphere, -1: paraboloid, < -1: hyperboloid), with its vertex at the
    local origin and the same radius sign convention as
    :class:`~.sphere.SphericalSurface`::

        z = c r² / (1 + sqrt(1 - (1 + k) c² r²))      c = 1 / radius

    Only the sheet that contains the vertex is used.
    """

    curved = True

    def __init__(self, transform: Transform, radius: float, conic: float):
        if radius == 0 or not np.isfinite(radius):
            raise ValueError("Use a Plane for a flat surface.")
        self.transform = transform
        self.radius = float(radius)
        self.conic = float(conic)

    def intersect(self, origins, directions) -> np.ndarray:
        o = self.transform.world_to_local_point(origins)
        d = np.asarray(directions) @ self.transform.matrix
        R, e = self.radius, 1.0 + self.conic
        # x² + y² + e z² - 2 R z = 0 along o + t d:  a t² + 2 b t + c = 0
        weights = np.array([1.0, 1.0, e])
        a = (d * d) @ weights
        b = (o * d) @ weights - R * d[:, 2]
        c = (o * o) @ weights - 2.0 * R * o[:, 2]
        disc = b * b - a * c
        # Citardauq form: stable when a -> 0 (ray along a paraboloid's axis).
        q = -(b + np.where(b >= 0, 1.0, -1.0) * np.sqrt(np.maximum(disc, 0.0)))
        with np.errstate(divide="ignore", invalid="ignore"):
            roots = np.sort(np.stack([c / q, q / a]), axis=0)  # NaN last
        best = np.full(len(o), np.inf)
        for t in roots:
            finite = np.isfinite(t)
            z = o[:, 2] + np.where(finite, t, 0.0) * d[:, 2]
            on_sheet = 1.0 - e * z / R > 0
            ok = (disc >= 0) & finite & (t > MIN_DISTANCE) & on_sheet & np.isinf(best)
            best = np.where(ok, t, best)
        return best

    def normals(self, points) -> np.ndarray:
        local = self.transform.world_to_local_point(points)
        normal = np.stack(
            [
                -local[..., 0] / self.radius,
                -local[..., 1] / self.radius,
                1.0 - (1.0 + self.conic) * local[..., 2] / self.radius,
            ],
            axis=-1,
        )
        normal /= np.linalg.norm(normal, axis=-1)[..., None]
        return normal @ self.transform.inverse_matrix

    def sag(self, x, y):
        r2 = np.asarray(x) ** 2 + np.asarray(y) ** 2
        c = 1.0 / self.radius
        root = np.sqrt(np.maximum(1.0 - (1.0 + self.conic) * c * c * r2, 0.0))
        return c * r2 / (1.0 + root)

    def side(self, points) -> np.ndarray:
        local = self.transform.world_to_local_point(points)
        return local[..., 2] - self.sag(local[..., 0], local[..., 1])
