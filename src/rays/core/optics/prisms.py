"""
Solid glass elements bounded by flat faces: polarizing beam-splitter cube
and solid (total internal reflection) corner cube.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ..config import config
from ..geometry import CircularAperture, PolygonAperture, RectangularAperture, Transform
from ..materials import AIR, BK7, Material
from .corner_cube import _DIAGONAL_TO_X
from .interfaces import DEFAULT_PHASE_REFLECTION, Interface
from .volumes import OpticalVolume

_X_AXIS = np.array([1.0, 0.0, 0.0])
_CUBE_DIAGONAL = np.ones(3) / np.sqrt(3)


class Face(Interface, abstract=True):
    """
    Flat face of a solid element: an interface with any aperture shape,
    built by its parent element (not offered in the editor).
    """

    def __init__(self, name, position, rotation, aperture, material1, material2,
                 R=0.0, T=1.0, **polarizing):
        super().__init__(name, position, rotation)
        self.aperture = aperture
        self._init_interface(
            material1, material2, R, T, DEFAULT_PHASE_REFLECTION, **polarizing
        )


class _SolidElement(OpticalVolume, abstract=True):
    """Thick element made of flat faces (``self.faces``)."""

    #: Interfaces inside the element (not faces): they do not change
    #: whether a ray is inside it.
    internal = ()

    @property
    def interfaces(self):
        return list(self.faces) + list(self.internal)

    def _register_faces(self):
        for face in self.faces:
            face.parent_volume = self

    def outlines(self):
        return [interface.get_outline() for interface in self.interfaces]

    def fill_polygons(self):
        return [face.get_outline() for face in self.faces]

    @property
    def normal(self):
        return self.transform.normal


class PolarizingBeamSplitterCube(_SolidElement):
    """
    Polarizing beam-splitter cube of side ``size``, centred on ``position``.

    In the local frame, light entering through the -z face is split by the
    diagonal coating: p-polarized light goes on along +z, s-polarized light
    is reflected towards +x. ``Rs, Ts, Rp, Tp`` are the power coefficients
    of the coating (an ideal cube has Rs = Tp = 1); ``face_R`` is the
    reflectance of the six (anti-reflection coated) faces.
    """

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        size: float = 12.7,
        material: Material = BK7(),
        Rs: float = 1.0,
        Ts: float = 0.0,
        Rp: float = 0.0,
        Tp: float = 1.0,
        face_R: float = 0.0,
    ):
        self._init_pose(name, position, rotation, size)
        self.size = float(size)
        self.material = material
        self.Rs, self.Ts, self.Rp, self.Tp = float(Rs), float(Ts), float(Rp), float(Tp)
        self.face_R = float(face_R)
        half = self.size / 2

        def pose(local_center, local_rotation):
            return (
                self.position + self.rotation.apply(local_center),
                self.rotation * local_rotation,
            )

        square = RectangularAperture(self.size, self.size)
        face_poses = {
            "-z": ([0, 0, -half], Rotation.identity()),
            "+z": ([0, 0, half], Rotation.identity()),
            "-x": ([-half, 0, 0], Rotation.from_euler("y", 90, degrees=True)),
            "+x": ([half, 0, 0], Rotation.from_euler("y", 90, degrees=True)),
            "-y": ([0, -half, 0], Rotation.from_euler("x", 90, degrees=True)),
            "+y": ([0, half, 0], Rotation.from_euler("x", 90, degrees=True)),
        }
        self.faces = [
            Face(f"{name}.{label}", *pose(center, rot), square, AIR, material,
                 R=face_R, T=1 - face_R)
            for label, (center, rot) in face_poses.items()
        ]
        self.front = self.faces[0]
        self.back = self.faces[1]
        # Diagonal coating, normal (1, 0, -1)/√2: reflects +z into +x.
        self.coating = Face(
            f"{name}.coating", *pose([0, 0, 0], Rotation.from_euler("y", 135, degrees=True)),
            RectangularAperture(self.size * np.sqrt(2), self.size), material, material,
            R=0.0, T=1.0, Rs=Rs, Ts=Ts, Rp=Rp, Tp=Tp,
        )
        self.internal = (self.coating,)
        self._register_faces()

    def contains_world_point(self, points) -> np.ndarray:
        local = self.transform.world_to_local_point(points)
        return np.all(np.abs(local) <= self.size / 2 + config.GEOMETRY_EPSILON, axis=-1)

    def fill_polygons(self):
        return super().fill_polygons() + [self.coating.get_outline()]

    def __repr__(self):
        return f"PolarizingBeamSplitterCube({self.name}, size={self.size})"


class SolidCornerCube(_SolidElement):
    """
    Solid glass corner cube (retroreflecting prism) working by total
    internal reflection.

    Same placement as :class:`~rays.core.optics.corner_cube.CornerCube`:
    the optical axis is the local +x axis of ``rotation`` and the three
    back faces lie where the hollow cube's mirrors are. ``aperture`` is the
    diameter of the circular entrance face, inscribed in the triangular
    section of the prism. The total internal reflections change the
    polarization (Fresnel phases).
    """

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        aperture: float = 25.4,
        material: Material = BK7(),
        front_R: float = 0.0,
    ):
        if aperture <= 0:
            raise ValueError(f"aperture must be positive (got {aperture}).")
        self.name = name
        self.aperture = float(aperture)
        self.material = material
        self.front_R = float(front_R)
        rotation = Rotation.identity() if rotation is None else rotation
        self.transform = Transform(position, rotation)
        axis = rotation.apply(_X_AXIS)
        self.optical_axis = axis / np.linalg.norm(axis)
        # The cube frame is attached to ``rotation``: its diagonal (1, 1, 1)
        # is the local +x axis, so the roll of the cube about its optical
        # axis follows the roll of ``rotation`` (it matters for polarization).
        cube_rotation = rotation * _DIAGONAL_TO_X
        self.cube_rotation = cube_rotation

        # Cube frame: back faces x = h, y = h, z = h, vertex at (h, h, h),
        # entrance face perpendicular to the diagonal at distance
        # self.front_distance from the origin.
        h = np.sqrt(3) / 4 * self.aperture
        self.half_size = h
        self.front_distance = 3 * h / np.sqrt(3) - self.aperture / np.sqrt(2)
        t = self.aperture * np.sqrt(1.5)
        vertex = np.array([h, h, h])
        corners = [vertex - t * np.eye(3)[k] for k in range(3)]  # entrance triangle

        def world(points):
            return cube_rotation.apply(points) + self.position

        back_poses = [
            ([h, 0, 0], Rotation.from_euler("y", 90, degrees=True), (1, 2)),
            ([0, h, 0], Rotation.from_euler("x", -90, degrees=True), (0, 2)),
            ([0, 0, h], Rotation.identity(), (0, 1)),
        ]
        self.faces = []
        for k, (center, local_rotation, (a, b)) in enumerate(back_poses):
            face_transform = Transform(world(center), cube_rotation * local_rotation)
            triangle = face_transform.world_to_local_point(
                world(np.array([vertex, corners[a], corners[b]]))
            )
            self.faces.append(
                Face(f"{name}.B{k + 1}", face_transform.position, face_transform.rotation,
                     PolygonAperture(triangle), material, AIR)
            )
        front_rotation, _ = Rotation.align_vectors([self.optical_axis], [[0, 0, 1.0]])
        self.front = Face(
            f"{name}.front",
            self.position + self.front_distance * self.optical_axis,
            front_rotation, CircularAperture(self.aperture), AIR, material,
            R=front_R, T=1 - front_R,
        )
        self.faces.append(self.front)
        self.back = self.faces[0]
        self.thickness = float(np.sqrt(3) * h - self.front_distance)
        self._register_faces()

    @property
    def position(self):
        return self.transform.position

    @property
    def rotation(self):
        return self.transform.rotation

    def contains_world_point(self, points) -> np.ndarray:
        epsilon = config.GEOMETRY_EPSILON
        cube = self.cube_rotation.inv().apply(np.atleast_2d(points) - self.position)
        inside = np.all(cube <= self.half_size + epsilon, axis=-1) & (
            cube @ _CUBE_DIAGONAL >= self.front_distance - epsilon
        )
        return inside if np.ndim(points) > 1 else inside[0]

    def __repr__(self):
        return f"SolidCornerCube({self.name}, aperture={self.aperture})"
