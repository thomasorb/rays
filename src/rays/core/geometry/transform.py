"""
Rigid-body transforms.

Every optical surface is defined in its own local frame, where the surface
lies in the plane ``z = 0`` and its normal is ``+z``. A :class:`Transform`
(position + rotation) maps that local frame to world coordinates.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

_Z_AXIS = np.array([0.0, 0.0, 1.0])


class Transform:
    """Position (world coordinates, mm) and orientation (scipy ``Rotation``)."""

    def __init__(self, position=None, rotation: Rotation | None = None):
        self.position = (
            np.zeros(3) if position is None else np.asarray(position, dtype=float)
        )
        if rotation is None:
            rotation = Rotation.identity()
        elif not isinstance(rotation, Rotation):
            raise TypeError("rotation must be a scipy.spatial.transform.Rotation")
        self.rotation = rotation

    @property
    def rotation(self) -> Rotation:
        return self._rotation

    @rotation.setter
    def rotation(self, rotation: Rotation):
        # scipy's Rotation.apply costs ~10 µs per call; a cached 3x3 matrix
        # product is ~10x cheaper and works on (3,) and (N, 3) arrays alike.
        self._rotation = rotation
        self.matrix = rotation.as_matrix()
        self.inverse_matrix = self.matrix.T.copy()
        self.normal_world = self.matrix[:, 2].copy()

    # ------------------------------------------------------------------
    # Points
    # ------------------------------------------------------------------

    def local_to_world_point(self, point) -> np.ndarray:
        return np.asarray(point) @ self.inverse_matrix + self.position

    def world_to_local_point(self, point) -> np.ndarray:
        return (np.asarray(point) - self.position) @ self.matrix

    # ------------------------------------------------------------------
    # Vectors (no translation)
    # ------------------------------------------------------------------

    def local_to_world_vector(self, vector) -> np.ndarray:
        return np.asarray(vector) @ self.inverse_matrix

    def world_to_local_vector(self, vector) -> np.ndarray:
        return np.asarray(vector) @ self.matrix

    @property
    def normal(self) -> np.ndarray:
        """Local ``+z`` axis expressed in the world frame (a new array)."""
        return self.normal_world.copy()
