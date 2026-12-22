"""
Light sources. A source's :meth:`emit` returns the rays to trace, as a
:class:`~rays.core.tracing.RayBatch`.

Each emitted ray is a separate *source sample* named ``root.<i>``; rays from
different samples are mutually incoherent (see :mod:`.detector`).

Every source is monochromatic (``wavelength``) unless it is given a
``spectrum`` (:class:`.spectrum.Spectrum`, e.g. a 5800 K black body for the
Sun): each ray is then emitted at ``n_wavelengths`` wavelengths drawn from
the spectrum, as separate incoherent samples weighted by the spectrum, which
gives the white-light (broadband) interferogram on the detectors.
"""

from __future__ import annotations

import numpy as np

from ..tracing import RayBatch
from ..tracing.batch import jones_vector, polarization_basis
from .spectrum import Spectrum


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

    def _init_spectrum(self, spectrum, n_wavelengths, spectral_sampling, seed):
        if spectrum is not None and not isinstance(spectrum, Spectrum):
            raise TypeError("spectrum must be a rays Spectrum (or None).")
        self.spectrum = spectrum
        self.n_wavelengths = int(n_wavelengths)
        self.spectral_sampling = spectral_sampling
        self._spectrum_seed = seed
        if spectrum is not None:
            self.spectral_samples()  # validate now

    def spectral_samples(self) -> tuple[np.ndarray, np.ndarray]:
        """Emitted wavelengths (m) and their weights (sum 1)."""
        if self.spectrum is None:
            return np.array([self.wavelength]), np.array([1.0])
        sigma, weights = self.spectrum.sample(
            self.n_wavelengths, self.spectral_sampling, self._spectrum_seed
        )
        return 1e-2 / sigma, weights

    @property
    def is_broadband(self) -> bool:
        return self.spectrum is not None

    def _make_batch(self, origins, amplitude, directions=None) -> RayBatch:
        """Rays from ``origins`` along ``self.direction``, or along their own
        ``directions`` (N, 3)."""
        n = len(origins)
        if directions is None:
            directions = np.tile(self.direction, (n, 1))
        directions = np.asarray(directions, dtype=float)
        directions = directions / np.linalg.norm(directions, axis=1)[:, None]
        h, v = polarization_basis(directions)
        jones = jones_vector(self.polarization_deg, self.ellipticity_deg)
        states = [jones]
        if not self.polarized:
            states.append(np.array([-np.conj(jones[1]), np.conj(jones[0])]))
            amplitude = amplitude / np.sqrt(2)
        polarization = np.vstack([j[0] * h + j[1] * v for j in states])
        origins = np.vstack([origins] * len(states))
        directions = np.vstack([directions] * len(states))
        wavelengths, weights = (
            self.spectral_samples() if getattr(self, "spectrum", None) is not None
            else (np.array([self.wavelength]), np.array([1.0]))
        )
        m = len(wavelengths)
        return RayBatch(
            np.vstack([origins] * m),
            np.vstack([directions] * m),
            np.repeat(wavelengths, len(origins)),
            amplitude * np.repeat(np.sqrt(weights), len(origins)),
            # Each copy (position, polarization, wavelength) is a separate
            # (incoherent) sample.
            sample=np.arange(len(origins) * m),
            polarization=np.vstack([polarization] * m),
        )


class Source(_Polarized):
    """A single ray of unit intensity (monochromatic, or broadband with a
    ``spectrum``; ``seed`` only matters for ``spectral_sampling="random"``)."""

    def __init__(
        self,
        position=(0, 0, 0),
        direction=(1, 0, 0),
        wavelength=632.8e-9,
        polarization_deg=0.0,
        ellipticity_deg=0.0,
        polarized=True,
        spectrum: Spectrum | None = None,
        n_wavelengths: int = 64,
        spectral_sampling: str = "grid",
        seed: int | None = 0,
    ):
        self.position = np.asarray(position, dtype=float)
        self.direction = _unit(direction)
        self.wavelength = float(wavelength)
        self._init_polarization(polarization_deg, ellipticity_deg, polarized)
        self._init_spectrum(spectrum, n_wavelengths, spectral_sampling, seed)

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
        spectrum: Spectrum | None = None,
        n_wavelengths: int = 64,
        spectral_sampling: str = "grid",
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
        self._init_spectrum(spectrum, n_wavelengths, spectral_sampling, seed)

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


class FiberSource(_Polarized):
    """
    Output of a multimode fibre collimated by an ideal lens (or off-axis
    parabola) of focal length ``collimator_f`` (mm), the beam leaving the
    lens at ``position`` along ``direction``.

    Each point of the core (diameter ``core_diameter`` µm) becomes a plane
    wave tilted by up to ``θmax = core radius / f`` (the field of the
    interferometer); the fibre's numerical aperture ``na`` fills a beam of
    radius ``f · na`` (mm). Every ray has its own position in the beam and
    its own field angle (uniform over the core and over the beam), and is a
    separate incoherent sample: the detectors average the interferogram over
    the field, which gives the field (étendue) contrast loss. Natural light
    (``polarized=False``) by default: a fibre scrambles polarization.
    """

    def __init__(
        self,
        position,
        direction,
        wavelength=632.8e-9,
        core_diameter: float = 200.0,
        na: float = 0.22,
        collimator_f: float = 15.0,
        n_rays: int = 64,
        seed: int | None = None,
        polarization_deg=0.0,
        ellipticity_deg=0.0,
        polarized=False,
        spectrum: Spectrum | None = None,
        n_wavelengths: int = 64,
        spectral_sampling: str = "grid",
    ):
        if core_diameter <= 0 or collimator_f <= 0 or not 0 < na < 1:
            raise ValueError("Fibre: core diameter and focal length > 0, 0 < NA < 1.")
        if n_rays < 1:
            raise ValueError("n_rays must be at least 1.")
        self.position = np.asarray(position, dtype=float)
        self.direction = _unit(direction)
        self.wavelength = float(wavelength)
        self.core_diameter = float(core_diameter)
        self.na = float(na)
        self.collimator_f = float(collimator_f)
        self.n_rays = int(n_rays)
        self.seed = seed
        self._init_polarization(polarization_deg, ellipticity_deg, polarized)
        self._init_spectrum(spectrum, n_wavelengths, spectral_sampling, seed)

    @property
    def beam_radius(self) -> float:
        """Collimated beam radius (mm): f · tan(asin(NA))."""
        return self.collimator_f * np.tan(np.arcsin(self.na))

    @property
    def half_field(self) -> float:
        """Half field angle (rad): core radius / f."""
        return self.core_diameter * 1e-3 / 2 / self.collimator_f

    def emit(self) -> RayBatch:
        rng = np.random.default_rng(self.seed)
        u, v = transverse_basis(self.direction)

        def disc(radius):
            r, theta = rng.random((self.n_rays, 2)).T
            r = radius * np.sqrt(r)
            return r * np.cos(2 * np.pi * theta), r * np.sin(2 * np.pi * theta)

        x, y = disc(self.beam_radius)
        origins = self.position + x[:, None] * u + y[:, None] * v
        ax, ay = disc(np.tan(self.half_field))
        directions = self.direction + ax[:, None] * u + ay[:, None] * v
        return self._make_batch(origins, 1.0 / np.sqrt(self.n_rays), directions)


class ConeSource(_Polarized):
    """
    Beam converging to a point (a star focused by a telescope), or diverging
    from one. Rays start on a disc of ``radius`` (mm) centred on ``position``,
    uniformly distributed, and all cross the point ``focus_distance`` mm
    ahead along ``direction`` (negative: they come from a point behind).
    ``obscuration`` (0 to 1) is the diameter of the central obscuration as a
    fraction of the beam's; no ray starts in it. The total intensity is 1.
    """

    def __init__(
        self,
        position,
        direction,
        wavelength=632.8e-9,
        radius=5.0,
        focus_distance: float = 100.0,
        obscuration: float = 0.0,
        n_rays: int = 64,
        seed: int | None = None,
        polarization_deg=0.0,
        ellipticity_deg=0.0,
        polarized=True,
        spectrum: Spectrum | None = None,
        n_wavelengths: int = 64,
        spectral_sampling: str = "grid",
    ):
        if focus_distance == 0:
            raise ValueError("Cone: the focus distance cannot be zero.")
        if not 0 <= obscuration < 1:
            raise ValueError("Cone: the obscuration must be in [0, 1).")
        if n_rays < 1:
            raise ValueError("n_rays must be at least 1.")
        self.position = np.asarray(position, dtype=float)
        self.direction = _unit(direction)
        self.wavelength = float(wavelength)
        self.radius = float(radius)
        self.focus_distance = float(focus_distance)
        self.obscuration = float(obscuration)
        self.n_rays = int(n_rays)
        self.seed = seed
        self._init_polarization(polarization_deg, ellipticity_deg, polarized)
        self._init_spectrum(spectrum, n_wavelengths, spectral_sampling, seed)

    @property
    def focus(self) -> np.ndarray:
        """The point every ray (or its extension) goes through."""
        return self.position + self.focus_distance * self.direction

    def emit(self) -> RayBatch:
        rng = np.random.default_rng(self.seed)
        u, v = transverse_basis(self.direction)
        r, theta = rng.random((self.n_rays, 2)).T
        inner = self.obscuration**2
        r = self.radius * np.sqrt(inner + (1 - inner) * r)
        theta = 2.0 * np.pi * theta
        offsets = (r * np.cos(theta))[:, None] * u + (r * np.sin(theta))[:, None] * v
        directions = np.sign(self.focus_distance) * (self.focus_distance * self.direction - offsets)
        return self._make_batch(self.position + offsets, 1.0 / np.sqrt(self.n_rays), directions)
