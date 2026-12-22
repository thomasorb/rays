"""
Thick optical elements (plates).

An :class:`OpticalVolume` is made of two interfaces, ``front`` (air ->
material) and ``back`` (material -> air), separated by ``thickness`` along the
front normal. The reference ``position`` is the centre of the front face. The
back face can be tilted by ``wedge_angle_deg`` about the local y axis.

Rays that enter the volume remember it (``ray.current_volume``); if their
next intersection lies outside the volume (through a side), they are
stopped.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ..components import Component
from ..config import config
from ..geometry import Transform
from ..materials import AIR, BK7, Material
from .interfaces import CircularOpticalInterface, OpticalInterface, _check_coefficients


class OpticalVolume(Component, abstract=True):
    front = None
    back = None

    def _init_pose(self, name, position, rotation, thickness):
        if thickness <= 0:
            raise ValueError(f"thickness must be positive (got {thickness}).")
        self.name = name
        self.transform = Transform(position=position, rotation=rotation)
        self.thickness = float(thickness)

    def _back_pose(self, wedge_angle_deg: float):
        """Position and rotation of the back face."""
        back_position = self.position + self.thickness * self.transform.normal
        back_rotation = self.rotation * Rotation.from_euler(
            "y", wedge_angle_deg, degrees=True
        )
        return back_position, back_rotation

    def _register_faces(self):
        for interface in self.interfaces:
            interface.parent_volume = self

    # ------------------------------------------------------------------

    @property
    def position(self):
        return self.transform.position

    @property
    def rotation(self):
        return self.transform.rotation

    @property
    def normal(self):
        return self.front.normal

    @property
    def interfaces(self):
        return [self.front, self.back]

    def add_to_system(self, system):
        for interface in self.interfaces:
            system.add_element(interface)

    def outlines(self):
        return [self.front.get_outline(), self.back.get_outline()]

    def fill_polygons(self):
        """
        Polygons showing the glass in drawings. By default, ``outlines()``
        is read as (front, back) pairs of matching polylines, joined by
        quadrilaterals.
        """
        outlines = self.outlines()
        polygons = []
        for front, back in zip(outlines[0::2], outlines[1::2]):
            for k in range(len(front) - 1):
                polygons.append(np.array([front[k], front[k + 1], back[k + 1], back[k]]))
        return polygons

    # ------------------------------------------------------------------
    # Inside test
    # ------------------------------------------------------------------

    def contains_between_surfaces(self, points) -> np.ndarray:
        """True where ``points`` (N, 3) lie between the front and back planes."""
        front_z = self.front.transform.world_to_local_point(points)[..., 2]
        back_z = self.back.transform.world_to_local_point(points)[..., 2]
        epsilon = config.GEOMETRY_EPSILON
        return (front_z >= -epsilon) & (back_z <= epsilon)

    def contains_world_point(self, points) -> np.ndarray:
        """True where ``points`` (N, 3) lie inside the element."""
        return self.contains_between_surfaces(points) & self.front.aperture.contains(
            self.front.transform.world_to_local_point(points)
        )

    def __repr__(self):
        return (
            f"{type(self).__name__}({self.name}, thickness={self.thickness}, "
            f"material={self.material.name})"
        )


# ======================================================================
# Rectangular plates
# ======================================================================


class PlateBeamSplitter(OpticalVolume):
    """
    Rectangular thick beam splitter; the front face carries the coating.
    ``coating``, ``back_coating``: spectral coatings of the faces (names from
    :mod:`.coatings`), used instead of ``R, T`` and ``back_R, back_T``.
    """

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        thickness: float = 5.0,
        width: float = 25.0,
        height: float = 25.0,
        material: Material = BK7(),
        wedge_angle_deg: float = 0.0,
        R: float = 0.5,
        T: float = 0.5,
        back_R: float = 0.0,
        back_T: float = 1.0,
        coating: str = "",
        back_coating: str = "",
    ):
        self._init_pose(name, position, rotation, thickness)
        _check_coefficients(back_R, back_T, "back_")
        self.width, self.height = float(width), float(height)
        self.material = material
        self.wedge_angle_deg = float(wedge_angle_deg)
        self.R, self.T = float(R), float(T)
        self.back_R, self.back_T = float(back_R), float(back_T)

        self.front = OpticalInterface(
            name=f"{name}.front", position=self.position, rotation=self.rotation,
            width=width, height=height, material1=AIR, material2=material, R=R, T=T,
        )
        back_position, back_rotation = self._back_pose(self.wedge_angle_deg)
        self.back = OpticalInterface(
            name=f"{name}.back", position=back_position, rotation=back_rotation,
            width=width, height=height, material1=material, material2=AIR,
            R=back_R, T=back_T,
        )
        self.coating, self.back_coating = coating, back_coating
        self.front.set_coating(coating)
        self.back.set_coating(back_coating)
        self._register_faces()


class Window(OpticalVolume):
    """Rectangular plane-parallel plate, optionally coated on each face."""

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        thickness: float = 5.0,
        width: float = 25.0,
        height: float = 25.0,
        material: Material = BK7(),
        front_R: float = 0.0,
        front_T: float = 1.0,
        back_R: float = 0.0,
        back_T: float = 1.0,
        coating: str = "",
        back_coating: str = "",
    ):
        self._init_pose(name, position, rotation, thickness)
        self.width, self.height = float(width), float(height)
        self.material = material
        self.front_R, self.front_T = float(front_R), float(front_T)
        self.back_R, self.back_T = float(back_R), float(back_T)

        self.front = OpticalInterface(
            name=f"{name}.front", position=self.position, rotation=self.rotation,
            width=width, height=height, material1=AIR, material2=material,
            R=front_R, T=front_T,
        )
        back_position, back_rotation = self._back_pose(0.0)
        self.back = OpticalInterface(
            name=f"{name}.back", position=back_position, rotation=back_rotation,
            width=width, height=height, material1=material, material2=AIR,
            R=back_R, T=back_T,
        )
        self.coating, self.back_coating = coating, back_coating
        self.front.set_coating(coating)
        self.back.set_coating(back_coating)
        self._register_faces()


class Compensator(Window):
    """Michelson compensator plate: physically a :class:`Window`."""


# ======================================================================
# Circular plates
# ======================================================================


class CircularWindow(OpticalVolume):
    """Circular plane-parallel plate (detector window, round compensator...)."""

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        thickness: float = 5.0,
        diameter: float = 25.0,
        material: Material = BK7(),
        front_R: float = 0.0,
        front_T: float = 1.0,
        back_R: float = 0.0,
        back_T: float = 1.0,
        coating: str = "",
        back_coating: str = "",
    ):
        self._init_pose(name, position, rotation, thickness)
        self.diameter = float(diameter)
        self.material = material
        self.front_R, self.front_T = float(front_R), float(front_T)
        self.back_R, self.back_T = float(back_R), float(back_T)
        self.front = CircularOpticalInterface(
            name=f"{name}.front", position=self.position, rotation=self.rotation,
            diameter=diameter, material1=AIR, material2=material, R=front_R, T=front_T,
        )
        back_position, back_rotation = self._back_pose(0.0)
        self.back = CircularOpticalInterface(
            name=f"{name}.back", position=back_position, rotation=back_rotation,
            diameter=diameter, material1=material, material2=AIR, R=back_R, T=back_T,
        )
        self.coating, self.back_coating = coating, back_coating
        self.front.set_coating(coating)
        self.back.set_coating(back_coating)
        self._register_faces()


class CircularPlateBeamSplitter(OpticalVolume):
    """Circular thick beam splitter; the front face carries the coating."""

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        thickness: float = 6.0,
        diameter: float = 25.0,
        material: Material = BK7(),
        wedge_angle_deg: float = 0.0,
        R: float = 0.5,
        T: float = 0.5,
        back_R: float = 0.0,
        back_T: float = 1.0,
        coating: str = "",
        back_coating: str = "",
    ):
        self._init_pose(name, position, rotation, thickness)
        _check_coefficients(back_R, back_T, "back_")
        self.diameter = float(diameter)
        self.material = material
        self.wedge_angle_deg = float(wedge_angle_deg)
        self.R, self.T = float(R), float(T)
        self.back_R, self.back_T = float(back_R), float(back_T)

        self.front = CircularOpticalInterface(
            name=f"{name}.front", position=self.position, rotation=self.rotation,
            diameter=diameter, material1=AIR, material2=material, R=R, T=T,
        )
        back_position, back_rotation = self._back_pose(self.wedge_angle_deg)
        self.back = CircularOpticalInterface(
            name=f"{name}.back", position=back_position, rotation=back_rotation,
            diameter=diameter, material1=material, material2=AIR,
            R=back_R, T=back_T,
        )
        self.coating, self.back_coating = coating, back_coating
        self.front.set_coating(coating)
        self.back.set_coating(back_coating)
        self._register_faces()
