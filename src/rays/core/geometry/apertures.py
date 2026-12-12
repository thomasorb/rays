"""
Shapes of finite planar surfaces, in the local ``z = 0`` plane.

A shape answers two questions: does a local point lie on the surface
(:meth:`contains`), and what is its outline (:meth:`outline`) for drawing and
picking.
"""

from __future__ import annotations

import numpy as np


class RectangularAperture:
    def __init__(self, width: float, height: float):
        self.width = float(width)
        self.height = float(height)

    def contains(self, local_point) -> bool:
        return (
            abs(local_point[0]) <= self.width / 2
            and abs(local_point[1]) <= self.height / 2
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

    def contains(self, local_point) -> bool:
        return local_point[0] ** 2 + local_point[1] ** 2 <= self.radius**2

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

    def contains(self, local_point) -> bool:
        return self.outer.contains(local_point) and not self.inner.contains(
            local_point
        )

    def outline(self) -> np.ndarray:
        return self.outer.outline()
