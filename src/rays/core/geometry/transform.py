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
        self._inverse = rotation.inv()

    # ------------------------------------------------------------------
    # Points
    # ------------------------------------------------------------------

    def local_to_world_point(self, point) -> np.ndarray:
        return self.rotation.apply(np.asarray(point)) + self.position

    def world_to_local_point(self, point) -> np.ndarray:
        return self._inverse.apply(np.asarray(point) - self.position)

    # ------------------------------------------------------------------
    # Vectors (no translation)
    # ------------------------------------------------------------------

    def local_to_world_vector(self, vector) -> np.ndarray:
        return self.rotation.apply(vector)

    def world_to_local_vector(self, vector) -> np.ndarray:
        return self._inverse.apply(vector)

    @property
    def normal(self) -> np.ndarray:
        """Local ``+z`` axis expressed in the world frame (a new array)."""
        return self.rotation.apply(_Z_AXIS)
