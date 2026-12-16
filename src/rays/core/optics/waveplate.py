"""Zero-order wave plate (linear retarder)."""

from __future__ import annotations

import numpy as np

from ..geometry import CircularAperture
from ..materials import AIR
from ..tracing.batch import LABEL_TRANSMITTED, RayBatch
from .interfaces import DEFAULT_PHASE_REFLECTION, Interface

_X_AXIS = np.array([1.0, 0.0, 0.0])


class WavePlate(Interface):
    """
    Thin circular linear retarder, e.g. a zero-order quarter-wave plate.

    The field component along the slow axis is delayed by ``retardance``
    waves at ``design_wavelength_nm`` (scaled as 1/λ at other wavelengths,
    dispersion of the birefringence neglected). ``fast_axis_deg`` is the
    angle of the fast axis from the local x axis, about the plate normal.
    The plate is treated as infinitely thin; ``R`` is the reflectance of
    its faces (the rest is transmitted).
    """

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        diameter: float = 12.7,
        retardance: float = 0.25,
        fast_axis_deg: float = 0.0,
        design_wavelength_nm: float = 632.8,
        R: float = 0.0,
        wavefront_error=None,
        coating: str = "",
    ):
        super().__init__(name, position, rotation, wavefront_error)
        if design_wavelength_nm <= 0:
            raise ValueError("design_wavelength_nm must be positive.")
        self.diameter = float(diameter)
        self.retardance = float(retardance)
        self.fast_axis_deg = float(fast_axis_deg)
        self.design_wavelength_nm = float(design_wavelength_nm)
        self.aperture = CircularAperture(self.diameter)
        self._init_interface(AIR, AIR, R, 1.0 - R, DEFAULT_PHASE_REFLECTION)
        self.set_coating(coating)

    @property
    def fast_axis(self) -> np.ndarray:
        """Fast axis in world coordinates."""
        angle = np.radians(self.fast_axis_deg)
        local = np.array([np.cos(angle), np.sin(angle), 0.0])
        return self.transform.local_to_world_vector(local)

    def retard(self, rays: RayBatch):
        """Apply the retardance to the polarization of ``rays``."""
        d = rays.direction
        # Axes projected on the plane transverse to each ray.
        fast = self.fast_axis - np.outer(d @ self.fast_axis, np.ones(3)) * d
        fast /= np.linalg.norm(fast, axis=1)[:, None]
        slow = np.cross(d, fast)
        e_fast = np.einsum("ij,ij->i", rays.polarization, fast)
        e_slow = np.einsum("ij,ij->i", rays.polarization, slow)
        delay = 2 * np.pi * self.retardance * self.design_wavelength_nm * 1e-9 / rays.wavelength
        rays.apply_jones(
            e_fast[:, None] * fast + (np.exp(1j * delay) * e_slow)[:, None] * slow
        )

    def interact(self, rays: RayBatch) -> RayBatch:
        children = super().interact(rays)
        transmitted = np.flatnonzero(children.label == LABEL_TRANSMITTED)
        if len(transmitted):
            through = children.take(transmitted)
            self.retard(through)
            children.amplitude[transmitted] = through.amplitude
            children.polarization[transmitted] = through.polarization
        return children
