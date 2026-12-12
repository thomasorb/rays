"""
Detector: records every ray that reaches it and computes interference.

Hits are grouped by source sample (the ``root.<i>`` prefix of the ray's
branch). Rays of the same sample are mutually coherent, so their fields are
added before squaring; different samples are added in intensity:

    intensity = Σ_samples |Σ_hits E|²
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..geometry import RectangularAperture
from .base import SurfaceElement


def sample_id(branch_id: str) -> str:
    """Source-sample prefix of a branch: ``"root.17.T.R"`` -> ``"root.17"``."""
    return ".".join(branch_id.split(".")[:2])


class Detector(SurfaceElement):
    """Rectangular detector; it absorbs every ray that reaches it."""

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        width: float = 25.0,
        height: float = 25.0,
    ):
        super().__init__(name, position, rotation)
        self.width = float(width)
        self.height = float(height)
        self.aperture = RectangularAperture(self.width, self.height)
        self.hits = []

    def add_to_system(self, system):
        system.add_detector(self)

    # ------------------------------------------------------------------
    # Interaction
    # ------------------------------------------------------------------

    def interact(self, ray) -> list:
        self.hits.append(
            {
                "branch": ray.branch_id,
                "position": self.transform.world_to_local_point(ray.origin),
                "opl": ray.opl,
                "field": ray.field,
            }
        )
        ray.stop("detector")
        return [ray]

    def clear(self):
        self.hits.clear()

    # ------------------------------------------------------------------
    # Interference
    # ------------------------------------------------------------------

    @property
    def hit_groups(self) -> dict[str, list]:
        """Hits grouped by source sample."""
        groups = defaultdict(list)
        for hit in self.hits:
            groups[sample_id(hit["branch"])].append(hit)
        return groups

    @property
    def field(self) -> complex:
        """Coherent sum of all hit fields (meaningful for a single sample)."""
        return sum((hit["field"] for hit in self.hits), 0j)

    @property
    def intensity(self) -> float:
        """Σ over samples of |Σ fields|²."""
        return float(
            sum(
                abs(sum(hit["field"] for hit in hits)) ** 2
                for hits in self.hit_groups.values()
            )
        )

    @property
    def incoherent_field_norm(self) -> float:
        return float(sum(abs(hit["field"]) for hit in self.hits))

    @property
    def power(self) -> float:
        """Incoherent sum of hit intensities (no interference)."""
        return float(sum(abs(hit["field"]) ** 2 for hit in self.hits))

    @property
    def visibility(self) -> float:
        """Σ|ΣE| / ΣΣ|E| over samples: 1 for perfect constructive interference."""
        coherent = 0.0
        incoherent = 0.0
        for hits in self.hit_groups.values():
            coherent += abs(sum(hit["field"] for hit in hits))
            incoherent += sum(abs(hit["field"]) for hit in hits)
        return 0.0 if incoherent == 0 else coherent / incoherent

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    @property
    def phases(self) -> np.ndarray:
        return np.array([np.angle(hit["field"]) for hit in self.hits])

    @property
    def n_bundle_samples(self) -> int:
        return len(self.hit_groups)

    @property
    def mean_intensity_per_sample(self) -> float:
        n = self.n_bundle_samples
        return 0.0 if n == 0 else self.intensity / n

    def report(self, verbose: bool = False):
        print(f"\n===== DETECTOR {self.name} =====")
        print(f"Hits           : {len(self.hits)}")
        print(f"Bundle samples : {self.n_bundle_samples}")
        print(f"Power          : {self.power:.6f}")
        print(f"Intensity      : {self.intensity:.6f}")
        print(f"Mean/sample    : {self.mean_intensity_per_sample:.6f}")
        print(f"Phase std      : {np.std(self.phases) if self.hits else 0.0:.6f}")
        print(f"Visibility     : {self.visibility:.6f}")
        if not verbose:
            return
        print()
        for hit in self.hits:
            print(hit["branch"])
            print(f"    OPL   : {hit['opl']:.6f}")
            print(f"    Amp   : {abs(hit['field']):.6f}")
            print(f"    Phase : {np.angle(hit['field']):.6f}\n")
