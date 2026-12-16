"""
Detector: records every ray that reaches it and computes interference.

Hits are grouped by source sample (``RayBatch.sample``, the ``<i>`` of the
``root.<i>`` branch prefix). Rays of the same sample are mutually coherent, so their fields are
added before squaring; different samples are added in intensity:

    intensity = Σ_samples |Σ_hits E|²     (E: electric field vectors)
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..geometry import RectangularAperture
from ..tracing.batch import RayBatch
from .base import SurfaceElement


class Detector(SurfaceElement):
    """Rectangular detector; it absorbs every ray that reaches it.
    ``response``: optional spectral response (e.g. a Si photodiode), which
    weights the recorded intensities by wavelength."""

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        width: float = 25.0,
        height: float = 25.0,
        response: str = "",
    ):
        super().__init__(name, position, rotation)
        #: Spectral response (name from :mod:`.coatings`, "" = flat): the
        #: recorded intensities are weighted by it.
        self.response = response
        if response:
            from .coatings import get_response

            self._response = get_response(response)
        else:
            self._response = None
        self.width = float(width)
        self.height = float(height)
        self.aperture = RectangularAperture(self.width, self.height)
        self.clear()

    def add_to_system(self, system):
        system.add_detector(self)

    # ------------------------------------------------------------------
    # Interaction
    # ------------------------------------------------------------------

    def interact(self, rays: RayBatch) -> RayBatch:
        field, field_vector = rays.field, rays.field_vector
        if self._response is not None:
            weight = np.sqrt(self._response(rays.wavelength))
            field, field_vector = field * weight, field_vector * weight[:, None]
        self._chunks.append(
            (
                rays.sample.copy(),
                self.transform.world_to_local_point(rays.origin),
                rays.opl.copy(),
                field,
                rays.node.copy(),
                field_vector,
            )
        )
        self._history = rays.context.history
        self._cache = None
        rays.stop(np.ones(len(rays), dtype=bool), "detector")
        return RayBatch.concatenate([], rays.context)

    def clear(self):
        self._chunks = []
        self._history = None
        self._cache = None

    # ------------------------------------------------------------------
    # Recorded hits, as arrays
    # ------------------------------------------------------------------

    def _arrays(self):
        if self._cache is None:
            if self._chunks:
                columns = [np.concatenate(column) for column in zip(*self._chunks)]
            else:
                columns = [
                    np.zeros(0, dtype=int), np.zeros((0, 3)), np.zeros(0),
                    np.zeros(0, dtype=complex), np.zeros(0, dtype=int),
                    np.zeros((0, 3), dtype=complex),
                ]
            names = ("sample", "position", "opl", "field", "node", "field_vector")
            self._cache = dict(zip(names, columns))
        return self._cache

    @property
    def samples(self) -> np.ndarray:
        """Source-sample index of each hit."""
        return self._arrays()["sample"]

    @property
    def positions(self) -> np.ndarray:
        """Hit positions in the detector frame (mm), shape (N, 3)."""
        return self._arrays()["position"]

    @property
    def opls(self) -> np.ndarray:
        return self._arrays()["opl"]

    @property
    def fields(self) -> np.ndarray:
        """Complex scalar field of each hit (amplitude and phase)."""
        return self._arrays()["field"]

    @property
    def field_vectors(self) -> np.ndarray:
        """Electric field vector of each hit (world frame), shape (N, 3)."""
        return self._arrays()["field_vector"]

    @property
    def hits(self) -> list[dict]:
        """One dict per hit: branch, position, opl, field (slow for many hits)."""
        a = self._arrays()
        return [
            {
                "branch": self._history.branch_id(node),
                "position": position,
                "opl": float(opl),
                "field": complex(field),
            }
            for node, position, opl, field in zip(a["node"], a["position"], a["opl"], a["field"])
        ]

    @property
    def hit_groups(self) -> dict[str, list]:
        """Hits grouped by source sample (``"root.<i>"``)."""
        groups = defaultdict(list)
        for sample, hit in zip(self.samples, self.hits):
            groups[f"root.{sample}"].append(hit)
        return groups

    # ------------------------------------------------------------------
    # Interference
    # ------------------------------------------------------------------

    def _sample_sums(self):
        """
        Per source sample: coherent sum of the field vectors (N_samples, 3)
        and sum of the field magnitudes.
        """
        samples, vectors = self.samples, self.field_vectors
        if not len(samples):
            return np.zeros((0, 3), dtype=complex), np.zeros(0)
        _, group = np.unique(samples, return_inverse=True)
        coherent = np.stack(
            [
                np.bincount(group, vectors[:, k].real) + 1j * np.bincount(group, vectors[:, k].imag)
                for k in range(3)
            ],
            axis=1,
        )
        incoherent = np.bincount(group, np.linalg.norm(vectors, axis=1))
        return coherent, incoherent

    @property
    def field(self) -> complex:
        """Coherent sum of all hit fields (meaningful for a single sample)."""
        return complex(self.fields.sum())

    @property
    def intensity(self) -> float:
        """Σ over samples of |Σ field vectors|²."""
        coherent, _ = self._sample_sums()
        return float(np.sum(np.abs(coherent) ** 2))

    def stokes(self) -> np.ndarray:
        """
        Stokes parameters (S0, S1, S2, S3) of the light on the detector,
        summed over samples, in the detector's local (x, y) frame.
        S1 > 0: polarized along local x; S3 > 0: circular, counter-clockwise
        seen facing the incoming light along -z.
        """
        coherent, _ = self._sample_sums()
        local = coherent @ self.transform.matrix
        ex, ey = local[:, 0], local[:, 1]
        return np.array(
            [
                np.sum(abs(ex) ** 2 + abs(ey) ** 2),
                np.sum(abs(ex) ** 2 - abs(ey) ** 2),
                np.sum(2 * (ex.conj() * ey).real),
                np.sum(2 * (ex.conj() * ey).imag),
            ]
        )

    @property
    def incoherent_field_norm(self) -> float:
        return float(np.sum(np.abs(self.fields)))

    @property
    def power(self) -> float:
        """Incoherent sum of hit intensities (no interference)."""
        return float(np.sum(np.abs(self.fields) ** 2))

    @property
    def visibility(self) -> float:
        """Σ|ΣE| / ΣΣ|E| over samples: 1 for perfect constructive interference."""
        coherent, incoherent = self._sample_sums()
        total = incoherent.sum()
        return 0.0 if total == 0 else float(np.linalg.norm(coherent, axis=1).sum() / total)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    @property
    def phases(self) -> np.ndarray:
        return np.angle(self.fields)

    @property
    def n_bundle_samples(self) -> int:
        return len(np.unique(self.samples))

    @property
    def mean_intensity_per_sample(self) -> float:
        n = self.n_bundle_samples
        return 0.0 if n == 0 else self.intensity / n

    def report(self, verbose: bool = False):
        print(f"\n===== DETECTOR {self.name} =====")
        print(f"Hits           : {len(self.samples)}")
        print(f"Bundle samples : {self.n_bundle_samples}")
        print(f"Power          : {self.power:.6f}")
        print(f"Intensity      : {self.intensity:.6f}")
        print(f"Mean/sample    : {self.mean_intensity_per_sample:.6f}")
        print(f"Phase std      : {np.std(self.phases) if len(self.samples) else 0.0:.6f}")
        print(f"Visibility     : {self.visibility:.6f}")
        if not verbose:
            return
        print()
        for hit in self.hits:
            print(hit["branch"])
            print(f"    OPL   : {hit['opl']:.6f}")
            print(f"    Amp   : {abs(hit['field']):.6f}")
            print(f"    Phase : {np.angle(hit['field']):.6f}\n")
