"""
Hollow corner-cube retroreflector made of three mutually orthogonal mirrors.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ..components import Component
from .interfaces import Mirror

_X_AXIS = np.array([1.0, 0.0, 0.0])
_CUBE_DIAGONAL = np.ones(3) / np.sqrt(3)
#: Fixed rotation taking the cube diagonal onto the local x axis. Seen along
#: the axis, one edge between two faces then points along local +y (the
#: others at ±120°), so no edge lies in the local xz plane through the axis,
#: where beams usually travel.
_DIAGONAL_TO_X = Rotation.align_vectors(
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    [_CUBE_DIAGONAL, np.array([0.5, 0.5, -1.0]) / np.sqrt(1.5)],
)[0]


class CornerCube(Component):
    """
    Corner cube retroreflector.

    The three square mirrors (reflectance ``R``) are the inner faces of one
    corner of a cube of side ``mirror_size`` centred on ``position``; that
    corner (the vertex) is ``√3/2 × mirror_size`` from ``position`` along
    the optical axis. The cube looks along its optical axis,
    which is the local ``+x`` axis of ``rotation`` (the roll of
    ``rotation`` about that axis rolls the cube). ``aperture`` is the clear
    aperture diameter; the three square mirrors have side
    ``mirror_size = √3/2 × aperture``. ``coating_n``, ``coating_k``:
    complex index of a bare metal coating (see :class:`Mirror`); 0, 0 is
    an ideal coating that keeps the polarization like a perfect conductor.
    """

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        aperture: float = 10.0,
        R: float = 1.0,
        coating_n: float = 0.0,
        coating_k: float = 0.0,
    ):
        if aperture <= 0:
            raise ValueError(f"aperture must be positive (got {aperture}).")
        self.name = name
        self.aperture = float(aperture)
        self.R = float(R)
        self.coating_n, self.coating_k = float(coating_n), float(coating_k)
        self.mirror_size = np.sqrt(3) / 2 * self.aperture
        self._position = np.zeros(3) if position is None else np.asarray(position, dtype=float)

        self.rotation = Rotation.identity() if rotation is None else rotation
        axis = self.rotation.apply(_X_AXIS)
        self.optical_axis = axis / np.linalg.norm(axis)

        # Rotation that maps the cube diagonal (1, 1, 1) onto the optical axis;
        # in that frame the three mirrors are the planes x=0, y=0 and z=0.
        # The cube frame is attached to ``rotation``: its diagonal (1, 1, 1)
        # is the local +x axis, so the roll of the cube about its optical
        # axis follows the roll of ``rotation`` (it matters for polarization).
        cube_rotation = self.rotation * _DIAGONAL_TO_X
        self.cube_rotation = cube_rotation

        half = self.mirror_size / 2
        mirror_poses = [
            ("M1", [half, 0, 0], Rotation.from_euler("y", 90, degrees=True)),
            ("M2", [0, half, 0], Rotation.from_euler("x", -90, degrees=True)),
            ("M3", [0, 0, half], Rotation.identity()),
        ]
        self.m1, self.m2, self.m3 = (
            Mirror(
                name=f"{name}.{label}",
                position=cube_rotation.apply(local_center) + self._position,
                rotation=cube_rotation * local_rotation,
                width=self.mirror_size,
                height=self.mirror_size,
                R=self.R,
                coating_n=self.coating_n,
                coating_k=self.coating_k,
            )
            for label, local_center, local_rotation in mirror_poses
        )

    @classmethod
    def from_optical_axis(cls, name, position, optical_axis, aperture: float, **params):
        """Build a corner cube looking along ``optical_axis`` (3-vector)."""
        rotation, _ = Rotation.align_vectors([optical_axis], [_X_AXIS])
        return cls(name=name, position=position, rotation=rotation, aperture=aperture, **params)

    # ------------------------------------------------------------------

    @property
    def mirrors(self):
        return [self.m1, self.m2, self.m3]

    @property
    def position(self):
        return self._position

    @position.setter
    def position(self, new_position):
        self.translate(np.asarray(new_position, dtype=float) - self._position)

    def translate(self, delta):
        delta = np.asarray(delta, dtype=float)
        self._position = self._position + delta
        for mirror in self.mirrors:
            mirror.transform.position = mirror.transform.position + delta

    def add_to_system(self, system):
        for mirror in self.mirrors:
            system.add_element(mirror)

    def outlines(self):
        return [mirror.get_outline() for mirror in self.mirrors]

    def aperture_circle(self, n_points: int = 200) -> np.ndarray:
        """World-space circle of the clear aperture, centred on the vertex."""
        n = self.optical_axis
        reference = np.array([0, 0, 1.0]) if abs(n[2]) < 0.9 else np.array([0, 1.0, 0])
        u = np.cross(n, reference)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        angles = np.linspace(0, 2 * np.pi, n_points)[:, None]
        r = self.aperture / 2
        return self._position + r * np.cos(angles) * u + r * np.sin(angles) * v

    def __repr__(self):
        return (
            f"CornerCube({self.name}, position={self.position}, "
            f"axis={self.optical_axis}, aperture={self.aperture})"
        )
