"""Opaque disc."""

from __future__ import annotations

import numpy as np

from ..geometry import CircularAperture
from ..tracing.batch import RayBatch
from .base import SurfaceElement


class Obscuration(SurfaceElement):
    """
    Opaque disc of ``diameter`` that stops the rays reaching it, e.g. the
    central obscuration of a telescope (secondary mirror and its baffle).
    The complement of :class:`~.aperture.Aperture`.
    """

    def __init__(self, name=None, position=None, rotation=None, diameter: float = 10.0):
        if diameter <= 0:
            raise ValueError("Obscuration needs diameter > 0.")
        super().__init__(name, position, rotation)
        self.diameter = float(diameter)
        self.aperture = CircularAperture(self.diameter)

    def interact(self, rays: RayBatch) -> RayBatch:
        rays.stop(np.ones(len(rays), dtype=bool), f"blocked by {self.name}")
        return RayBatch.concatenate([], rays.context)
