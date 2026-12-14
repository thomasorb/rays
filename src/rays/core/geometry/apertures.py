"""
Shapes of finite planar surfaces, in the local ``z = 0`` plane.

A shape answers two questions: do local points lie on the surface
(:meth:`contains`, for one point ``(3,)`` or many ``(N, 3)``), and what is its
outline (:meth:`outline`) for drawing and picking.
"""

from __future__ import annotations

import numpy as np


class RectangularAperture:
    def __init__(self, width: float, height: float):
        self.width = float(width)
        self.height = float(height)

    def contains(self, local_points):
        local_points = np.asarray(local_points)
        return (np.abs(local_points[..., 0]) <= self.width / 2) & (
            np.abs(local_points[..., 1]) <= self.height / 2
        )

    def outline(self) -> np.ndarray:
        """Closed outline (first point repeated last), shape (5, 3)."""
        w, h = self.width / 2, self.height / 2
        return np.array(
            [[-w, -h, 0], [w, -h, 0], [w, h, 0], [-w, h, 0], [-w, -h, 0]],
            dtype=float,
        )


class CircularAperture:
    def __init__(self, diameter: float, n_outline_points: int = 128):
        self.diameter = float(diameter)
        self.n_outline_points = n_outline_points

    @property
    def radius(self) -> float:
        return self.diameter / 2

    def contains(self, local_points):
        local_points = np.asarray(local_points)
        return local_points[..., 0] ** 2 + local_points[..., 1] ** 2 <= self.radius**2

    def outline(self) -> np.ndarray:
        """Closed circular outline, shape (n_outline_points, 3)."""
        theta = np.linspace(0, 2 * np.pi, self.n_outline_points)
        return np.column_stack(
            [
                self.radius * np.cos(theta),
                self.radius * np.sin(theta),
                np.zeros_like(theta),
            ]
        )


class AnnularAperture:
    """Ring between an inner and an outer diameter (an aperture stop)."""

    def __init__(self, inner_diameter: float, outer_diameter: float):
        self.inner = CircularAperture(inner_diameter)
        self.outer = CircularAperture(outer_diameter)

    def contains(self, local_points):
        return self.outer.contains(local_points) & ~self.inner.contains(local_points)

    def outline(self) -> np.ndarray:
        return self.outer.outline()
