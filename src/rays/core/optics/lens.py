"""Spherical singlet lens."""

from __future__ import annotations

import numpy as np

from ..config import config
from ..materials import AIR, BK7, Material
from .interfaces import CircularOpticalInterface
from .volumes import OpticalVolume


class Lens(OpticalVolume):
    """
    Spherical singlet lens.

    ``position`` is the vertex of the front surface; the lens axis is the
    local +z axis. ``radius1`` and ``radius2`` are the radii of curvature of
    the front and back surfaces (mm, 0: flat) with the usual sign
    convention: positive when the centre of curvature is further along +z.
    A biconvex lens has ``radius1 > 0`` and ``radius2 < 0``; a plano-convex
    lens with its flat side towards the light has ``radius1 = 0`` and
    ``radius2 < 0``. ``thickness`` is the centre thickness; ``front_R`` and
    ``back_R`` are the reflectances of the (coated) faces, or ``coating`` a
    spectral coating of both faces (see :mod:`.coatings`). ``conic1`` and
    ``conic2`` are the conic constants of the faces (0: sphere);
    ``diameter2`` is the diameter of the back face when it differs from the
    front one (0: same).
    """

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        radius1: float = 50.0,
        radius2: float = -50.0,
        thickness: float = 5.0,
        diameter: float = 25.4,
        material: Material = BK7(),
        front_R: float = 0.0,
        back_R: float = 0.0,
        coating: str = "",
        conic1: float = 0.0,
        conic2: float = 0.0,
        diameter2: float = 0.0,
    ):
        self._init_pose(name, position, rotation, thickness)
        self.radius1, self.radius2 = float(radius1), float(radius2)
        self.conic1, self.conic2 = float(conic1), float(conic2)
        self.diameter = float(diameter)
        self.diameter2 = float(diameter2)
        self.material = material
        self.front_R, self.back_R = float(front_R), float(back_R)
        self.front = CircularOpticalInterface(
            name=f"{name}.front", position=self.position, rotation=self.rotation,
            diameter=diameter, radius=radius1, conic=conic1, material1=AIR, material2=material,
            R=front_R, T=1.0 - front_R,
        )
        self.back = CircularOpticalInterface(
            name=f"{name}.back",
            position=self.position + self.thickness * self.transform.normal,
            rotation=self.rotation,
            diameter=diameter2 or diameter, radius=radius2, conic=conic2, material1=material, material2=AIR,
            R=back_R, T=1.0 - back_R,
        )
        if self.edge_thickness <= 0:
            raise ValueError(
                f"Edge thickness is {self.edge_thickness:.3f} mm: increase the "
                "thickness or the radii, or reduce the diameter."
            )
        #: Spectral AR coating of both faces (name, "" = front_R/back_R).
        self.coating = coating
        self.front.set_coating(coating)
        self.back.set_coating(coating)
        self._register_faces()

    @property
    def edge_thickness(self) -> float:
        return float(
            self.thickness
            - self.front.surface.sag(self.front.diameter / 2, 0)
            + self.back.surface.sag(self.back.diameter / 2, 0)
        )

    def focal_length(self, wavelength: float = 632.8e-9) -> float:
        """Effective focal length (mm) in air, thick-lens formula."""
        n = self.material.n(wavelength)
        c1 = 0.0 if self.radius1 == 0 else 1 / self.radius1
        c2 = 0.0 if self.radius2 == 0 else 1 / self.radius2
        power = (n - 1) * (c1 - c2 + (n - 1) * self.thickness * c1 * c2 / n)
        return np.inf if power == 0 else 1 / power

    def contains_world_point(self, points) -> np.ndarray:
        epsilon = config.GEOMETRY_EPSILON
        local = self.front.transform.world_to_local_point(points)
        radial = np.hypot(local[..., 0], local[..., 1])
        return (
            (self.front.surface.side(points) >= -epsilon)
            & (self.back.surface.side(points) <= epsilon)
            & (radial <= max(self.front.diameter, self.back.diameter) / 2 + epsilon)
        )

    def outlines(self):
        # (front, back) pairs: rims, then profiles along local x and y.
        front_x, front_y = self.front.profiles(always=True)
        back_x, back_y = self.back.profiles(always=True)
        return [
            self.front.get_outline(), self.back.get_outline(),
            front_x, back_x, front_y, back_y,
        ]

    def __repr__(self):
        return (
            f"Lens({self.name}, R1={self.radius1}, R2={self.radius2}, "
            f"t={self.thickness}, D={self.diameter}, material={self.material.name})"
        )
