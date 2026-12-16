"""
A single coherent ray, as seen by the user.

Tracing works on :class:`~rays.core.tracing.batch.RayBatch` arrays. A
:class:`Ray` is the friendly view of one ray: it can describe a ray to trace
(``RayBatch.from_rays``), and :meth:`OpticalSystem.trace` returns its
finished rays as :class:`Ray` objects, whose ``path`` and ``branch_id`` are
rebuilt from the trace history on first access.

Branch naming: a source ray is called ``root.<i>`` where ``<i>`` is its
sample index; each child appends ``.R`` or ``.T``. Detectors add the fields
of rays of the same sample coherently.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..materials import AIR
from ..units import LENGTH_UNIT_M


class Ray:
    def __init__(
        self,
        origin,
        direction,
        wavelength: float = 632.8e-9,
        complex_amplitude: complex = 1.0 + 0.0j,
        branch_id: str = "root.0",
    ):
        #: Current position and unit direction (world, mm).
        self.origin = np.asarray(origin, dtype=float)
        self.direction = np.asarray(direction, dtype=float)
        self.direction = self.direction / np.linalg.norm(self.direction)
        #: Vacuum wavelength in metres.
        self.wavelength = float(wavelength)
        self.complex_amplitude = complex(complex_amplitude)
        #: Unit complex polarization vector (None: horizontal).
        self.polarization = None
        #: Intensity of the source ray this ray descends from.
        self.initial_intensity = abs(self.complex_amplitude) ** 2
        self.generation = 0
        #: Path lengths in mm (the optical one includes indices and
        #: wavefront errors).
        self.geometric_length = 0.0
        self.optical_length = 0.0
        self.current_material = AIR
        self.termination_reason = None
        #: Index of the emitting source in its system.
        self.source_index = 0
        self._branch_id = branch_id
        self._path = None
        self._history = None
        self._node = -1

    @classmethod
    def _from_batch(cls, rays, i: int) -> "Ray":
        """View of ray ``i`` of a finished :class:`RayBatch`."""
        ray = object.__new__(cls)
        ray.origin = rays.origin[i]
        ray.direction = rays.direction[i]
        ray.wavelength = float(rays.wavelength[i])
        ray.complex_amplitude = complex(rays.amplitude[i])
        ray.polarization = rays.polarization[i]
        ray.initial_intensity = float(rays.initial_intensity[i])
        ray.generation = int(rays.generation[i])
        ray.geometric_length = float(rays.length[i])
        ray.optical_length = float(rays.opl[i])
        ray.current_material = rays.context.media[rays.medium[i]]
        ray.termination_reason = rays.reason[i]
        ray.source_index = int(rays.source[i])
        ray._branch_id = None
        ray._path = None
        ray._history = rays.context.history
        ray._node = int(rays.node[i])
        return ray

    # ------------------------------------------------------------------
    # Trace history
    # ------------------------------------------------------------------

    @property
    def branch_id(self) -> str:
        if self._branch_id is None:
            self._branch_id = self._history.branch_id(self._node)
        return self._branch_id

    @property
    def path(self) -> np.ndarray:
        """Vertices of the ray path from the source (world, mm), shape (M, 3)."""
        if self._path is None:
            if self._history is None:
                self._path = self.origin[None, :].copy()
            else:
                self._path = self._history.path(self._node)
        return self._path

    @property
    def is_alive(self) -> bool:
        return self.termination_reason is None

    # ------------------------------------------------------------------
    # Intensity and phase
    # ------------------------------------------------------------------

    @property
    def amplitude(self) -> float:
        return abs(self.complex_amplitude)

    @property
    def intensity(self) -> float:
        return abs(self.complex_amplitude) ** 2

    @property
    def relative_intensity(self) -> float:
        if self.initial_intensity <= 0:
            return 0.0
        return self.intensity / self.initial_intensity

    @property
    def opl(self) -> float:
        """Optical path length in mm."""
        return self.optical_length

    @property
    def total_phase(self) -> float:
        """Propagation phase ``2π·OPL/λ`` (radians, not wrapped)."""
        return 2 * np.pi * self.optical_length * LENGTH_UNIT_M / self.wavelength

    @property
    def phase(self) -> float:
        return self.total_phase % (2 * np.pi)

    @property
    def field(self) -> complex:
        return self.complex_amplitude * np.exp(1j * self.phase)

    def opd(self, other: "Ray") -> float:
        """Optical path difference with ``other`` in mm."""
        return self.opl - other.opl

    def __repr__(self):
        return (
            f"Ray(I={self.relative_intensity:.3e}, generation={self.generation}, "
            f"branch={self.branch_id}, end={self.termination_reason!r})"
        )


class TracedRays(Sequence):
    """
    Finished rays of a trace: a read-only list of :class:`Ray`, created on
    access. ``batch`` gives the same rays as arrays, for fast analysis.
    """

    def __init__(self, batch):
        self.batch = batch

    def __len__(self):
        return len(self.batch)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return Ray._from_batch(self.batch, index)

    def __repr__(self):
        return f"<{len(self)} traced rays>"
