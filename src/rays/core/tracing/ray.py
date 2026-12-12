"""
Coherent ray.

A :class:`Ray` carries a complex amplitude and accumulates its geometric and
optical path lengths while it propagates. Interactions never modify a ray in
place: they :meth:`clone` it into children (reflected, transmitted) and stop
the parent.

Branch naming: a source ray is called ``root.<i>`` where ``<i>`` is its
sample index; each child appends ``.R`` or ``.T``. Detectors use the
``root.<i>`` prefix to know which rays must interfere.
"""

from __future__ import annotations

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
        self.origin = np.asarray(origin, dtype=float)
        self.direction = np.asarray(direction, dtype=float)
        self.direction = self.direction / np.linalg.norm(self.direction)

        #: Vacuum wavelength in metres.
        self.wavelength = float(wavelength)

        self.complex_amplitude = complex(complex_amplitude)

        #: Intensity of the source ray; shared by all its descendants so that
        #: relative intensities can be computed anywhere in the tree.
        self.initial_intensity = abs(self.complex_amplitude) ** 2

        self.branch_id = branch_id
        self.generation = 0

        #: Path lengths in mm. The optical length includes the refractive
        #: index of each medium and any wavefront error met on the way.
        self.geometric_length = 0.0
        self.optical_length = 0.0

        #: Vertices of the ray path (world coordinates).
        self.path = [self.origin.copy()]
        #: One entry per propagation step: distance, index, OPL increment.
        self.segments = []
        #: Wavefront errors applied by elements: {"element", "opd_error"}.
        self.phase_errors = []

        self.is_alive = True
        self.termination_reason = None

        #: Medium the ray currently travels in.
        self.current_material = AIR
        #: Thick element (OpticalVolume) the ray is inside, if any.
        self.current_volume = None

    # ==================================================================
    # Copy and propagation
    # ==================================================================

    def clone(self) -> "Ray":
        """
        Independent copy, used to create children at an interaction.

        Lists are copied; materials and volumes are shared references.
        """
        clone = object.__new__(Ray)
        clone.__dict__.update(self.__dict__)
        clone.origin = self.origin.copy()
        clone.direction = self.direction.copy()
        clone.path = [point.copy() for point in self.path]
        clone.segments = list(self.segments)
        clone.phase_errors = list(self.phase_errors)
        return clone

    def propagate(self, distance: float):
        """Move the ray forward by ``distance`` (mm) in its current medium."""
        self.origin = self.origin + distance * self.direction
        self.path.append(self.origin.copy())

        n = self.current_material.n(self.wavelength)
        self.geometric_length += distance
        self.optical_length += distance * n
        self.segments.append({"distance": distance, "n": n, "opl": distance * n})

    def stop(self, reason: str):
        self.is_alive = False
        self.termination_reason = reason

    # ==================================================================
    # Intensity
    # ==================================================================

    @property
    def amplitude(self) -> float:
        return abs(self.complex_amplitude)

    @property
    def intensity(self) -> float:
        """Absolute intensity ``|A|²`` (the source sets the normalisation)."""
        return abs(self.complex_amplitude) ** 2

    @property
    def relative_intensity(self) -> float:
        """Intensity relative to the source ray this ray descends from."""
        if self.initial_intensity <= 0:
            return 0.0
        return self.intensity / self.initial_intensity

    # ==================================================================
    # Phase
    # ==================================================================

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
        """Propagation phase wrapped to [0, 2π)."""
        return self.total_phase % (2 * np.pi)

    @property
    def field(self) -> complex:
        """Complex field: amplitude (including interface phases) × propagation phase."""
        return self.complex_amplitude * np.exp(1j * self.phase)

    def opd(self, other: "Ray") -> float:
        """Optical path difference with ``other`` in mm."""
        return self.opl - other.opl

    def phase_difference(self, other: "Ray") -> float:
        return (
            2 * np.pi * self.opd(other) * LENGTH_UNIT_M / self.wavelength
        ) % (2 * np.pi)

    # ==================================================================
    # Reporting
    # ==================================================================

    def summary(self):
        print(f"\n===== {self.branch_id} =====")
        for i, seg in enumerate(self.segments):
            print(
                f"{i:03d} L={seg['distance']:.6f} n={seg['n']:.4f} "
                f"OPL={seg['opl']:.6f}"
            )
        print()
        print("Geometric length   :", self.geometric_length)
        print("Optical length     :", self.opl)
        print("Amplitude          :", self.amplitude)
        print("Intensity          :", self.intensity)
        print("Relative intensity :", self.relative_intensity)
        print("Phase              :", self.phase)
        print("Complex amplitude  :", self.complex_amplitude)
        print("Field              :", self.field)
        if self.termination_reason:
            print("Termination        :", self.termination_reason)

    def __repr__(self):
        return (
            f"Ray(I={self.relative_intensity:.3e}, "
            f"generation={self.generation}, branch={self.branch_id})"
        )
