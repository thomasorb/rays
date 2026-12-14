"""
Light sources. A source's :meth:`emit` returns the rays to trace, as a
:class:`~rays.core.tracing.RayBatch`.

Each emitted ray is a separate *source sample* named ``root.<i>``; rays from
different samples are mutually incoherent (see :mod:`.detector`).
"""

from __future__ import annotations

import numpy as np

from ..tracing import RayBatch
from ..tracing.batch import jones_vector, polarization_basis


def _unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("Direction vector cannot be zero.")
    return vector / norm


def transverse_basis(direction) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors orthogonal to ``direction`` and to each other."""
    k = _unit(direction)
    reference = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(k, reference)) > 0.95:
        reference = np.array([0.0, 1.0, 0.0])
    u = np.cross(k, reference)
    u /= np.linalg.norm(u)
    v = np.cross(k, u)
    v /= np.linalg.norm(v)
    return u, v


class _Polarized:
    """
    Polarization of a source: ``polarization_deg`` from horizontal (the xz
    plane) towards vertical (+y), ``ellipticity_deg`` (±45: circular).
    ``polarized=False`` gives natural light: every ray is emitted twice,
    with two orthogonal polarizations that do not interfere.
    """

    def _init_polarization(self, polarization_deg, ellipticity_deg, polarized):
        self.polarization_deg = float(polarization_deg)
        self.ellipticity_deg = float(ellipticity_deg)
        self.polarized = bool(polarized)

    def _make_batch(self, origins, amplitude) -> RayBatch:
        h, v = polarization_basis(self.direction)
        jones = jones_vector(self.polarization_deg, self.ellipticity_deg)
        states = [jones]
        if not self.polarized:
            states.append(np.array([-np.conj(jones[1]), np.conj(jones[0])]))
            amplitude = amplitude / np.sqrt(2)
        n = len(origins)
        return RayBatch(
            np.vstack([origins] * len(states)),
            self.direction,
            self.wavelength,
            amplitude,
            # Each copy is a separate (incoherent) sample.
            sample=np.arange(n * len(states)),
            polarization=np.vstack(
                [np.tile(j[0] * h[0] + j[1] * v[0], (n, 1)) for j in states]
            ),
        )


class Source(_Polarized):
    """A single ray of unit intensity."""

    def __init__(
        self,
        position=(0, 0, 0),
        direction=(1, 0, 0),
        wavelength=632.8e-9,
        polarization_deg=0.0,
        ellipticity_deg=0.0,
        polarized=True,
    ):
        self.position = np.asarray(position, dtype=float)
        self.direction = _unit(direction)
        self.wavelength = float(wavelength)
        self._init_polarization(polarization_deg, ellipticity_deg, polarized)

    def emit(self) -> RayBatch:
        return self._make_batch(self.position[None, :], 1.0)


class CircularBundleSource(_Polarized):
    """
    Collimated beam of ``n_rays`` parallel rays, uniformly distributed over a
    disc of ``radius`` (mm) centred on ``position``. The total intensity is 1
    (each ray has amplitude ``1/sqrt(n_rays)``).

    With a ``seed``, every :meth:`emit` returns the same ray positions, which
    makes successive traces directly comparable.
    """

    def __init__(
        self,
        position,
        direction,
        wavelength=632.8e-9,
        radius=2.0,
        n_rays=31,
        seed: int | None = None,
        polarization_deg=0.0,
        ellipticity_deg=0.0,
        polarized=True,
    ):
        if n_rays < 1:
            raise ValueError("n_rays must be at least 1.")
        self.position = np.asarray(position, dtype=float)
        self.direction = _unit(direction)
        self.wavelength = float(wavelength)
        self.radius = float(radius)
        self.n_rays = int(n_rays)
        self.seed = seed
        self._init_polarization(polarization_deg, ellipticity_deg, polarized)

    def emit(self) -> RayBatch:
        rng = np.random.default_rng(self.seed)
        u, v = transverse_basis(self.direction)
        # Uniform over the disc (same draw order as one ray at a time).
        r, theta = rng.random((self.n_rays, 2)).T
        r = self.radius * np.sqrt(r)
        theta = 2.0 * np.pi * theta
        origins = (
            self.position
            + (r * np.cos(theta))[:, None] * u
            + (r * np.sin(theta))[:, None] * v
        )
        return self._make_batch(origins, 1.0 / np.sqrt(self.n_rays))
