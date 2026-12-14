"""Aperture stop."""

from __future__ import annotations

import numpy as np

from ..geometry import AnnularAperture
from ..tracing.batch import RayBatch
from .base import SurfaceElement


class Aperture(SurfaceElement):
    """
    Circular aperture stop: an opaque ring between ``diameter`` (the hole)
    and ``outer_diameter``. Rays through the hole do not interact; rays on
    the ring are stopped.
    """

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        diameter: float = 10.0,
        outer_diameter: float = 25.0,
    ):
        if not 0 < diameter < outer_diameter:
            raise ValueError("Aperture needs 0 < diameter < outer_diameter.")
        super().__init__(name, position, rotation)
        self.diameter = float(diameter)
        self.outer_diameter = float(outer_diameter)
        self.aperture = AnnularAperture(self.diameter, self.outer_diameter)

    def interact(self, rays: RayBatch) -> RayBatch:
        rays.stop(np.ones(len(rays), dtype=bool), f"blocked by aperture {self.name}")
        return RayBatch.concatenate([], rays.context)

    def outlines(self):
        inner = self.transform.local_to_world_point(self.aperture.inner.outline())
        return [self.get_outline(), inner]
