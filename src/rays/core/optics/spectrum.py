"""
Source spectra for broadband (continuum) sources.

A spectrum is a spectral density ``S(σ)`` over the wavenumber ``σ`` (cm⁻¹).
A broadband source traces it as ``n`` monochromatic *spectral samples*
``(σ_k, w_k)``, ``Σ w_k = 1``. Different wavelengths do not interfere, so
each spectral sample is a separate (incoherent) source sample and the
detector adds them in intensity:

    I(OPD) = Σ_k w_k |Σ_hits E_k|²   →   ∫ S(σ) [1 + cos(2π σ OPD)] dσ

which gives the white-light interferogram: a central burst whose contrast
falls off over the coherence length ``~1/Δσ`` (a few µm for the full solar
near-infrared band, so a broadband source shows fringes only around ZPD).

Sampling ("grid" or "random") matters for an OPD scan:

* ``grid``: midpoints of ``n`` equal bins in σ, ``w_k ∝ S(σ_k)``. Exact
  for the band-limited spectrum, but the interferogram repeats every
  ``1/δσ`` of OPD (``δσ = (σ_max - σ_min)/n``): to resolve 0.5 cm⁻¹
  (max OPD ~1-2 cm, as an EM27/SUN) take ``δσ`` well below 0.5 cm⁻¹,
  i.e. ``n`` > 2·(σ_max - σ_min) / 1 cm⁻¹.
* ``random``: ``σ_k`` drawn with probability ``∝ S(σ)`` and equal
  weights. No recurrence, but a noise floor ``~1/√n`` on the fringes far
  from ZPD.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2

#: Second radiation constant hc/k in cm·K.
C2 = 1.438776877


def planck_wavenumber(sigma, temperature: float) -> np.ndarray:
    """
    Black-body spectral radiance per unit wavenumber, up to a constant:
    ``σ³ / (exp(c2 σ / T) - 1)`` (σ in cm⁻¹, T in K).
    """
    sigma = np.asarray(sigma, dtype=float)
    with np.errstate(over="ignore"):
        return sigma**3 / np.expm1(C2 * sigma / float(temperature))


class Spectrum:
    """Tabulated spectral density ``S(σ)`` (σ in cm⁻¹, ``S >= 0``)."""

    def __init__(self, wavenumbers, density, name: str = "spectrum"):
        sigma = np.asarray(wavenumbers, dtype=float).ravel()
        density = np.asarray(density, dtype=float).ravel()
        if sigma.shape != density.shape or len(sigma) < 2:
            raise ValueError("A spectrum needs at least two (wavenumber, density) points.")
        if np.any(sigma <= 0):
            raise ValueError("Wavenumbers must be positive.")
        if np.any(density < 0) or not np.any(density > 0):
            raise ValueError("Spectral density must be >= 0 and not all zero.")
        order = np.argsort(sigma)
        self.wavenumbers = sigma[order]
        self.density = density[order]
        self.name = name

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def blackbody(cls, temperature: float = 5800.0, sigma_min: float = 4000.0,
                  sigma_max: float = 9000.0, points: int = 4001) -> "Spectrum":
        """Black body at ``temperature`` (K), limited to ``[sigma_min, sigma_max]`` cm⁻¹."""
        if temperature <= 0:
            raise ValueError("Temperature must be positive.")
        sigma = np.linspace(*_band(sigma_min, sigma_max), int(points))
        return cls(sigma, planck_wavenumber(sigma, temperature), f"blackbody {temperature:g} K")

    @classmethod
    def flat(cls, sigma_min: float, sigma_max: float) -> "Spectrum":
        """Constant density over ``[sigma_min, sigma_max]`` cm⁻¹."""
        sigma = np.array(_band(sigma_min, sigma_max))
        return cls(sigma, [1.0, 1.0], "flat")

    @classmethod
    def from_file(cls, path, unit: str = "cm-1", sigma_min: float | None = None,
                  sigma_max: float | None = None) -> "Spectrum":
        """
        Two-column text file (``x  S``; ``#`` comments, comma or blank
        separated). ``unit`` of ``x``: ``"cm-1"`` (wavenumber) or ``"nm"``
        (wavelength; the density is then converted per unit wavenumber,
        ``S_σ = S_λ λ²``). Optionally cut to ``[sigma_min, sigma_max]``.
        """
        path = Path(path).expanduser()
        text = path.read_text().replace(",", " ")
        data = np.loadtxt(text.splitlines(), comments="#", ndmin=2)
        if data.shape[1] < 2:
            raise ValueError(f"{path}: expected two columns (x, density).")
        x, density = data[:, 0], data[:, 1]
        if unit == "nm":
            sigma, density = 1e7 / x, density * x**2
        elif unit == "cm-1":
            sigma = x
        else:
            raise ValueError(f"Unknown spectrum unit {unit!r} (use 'cm-1' or 'nm').")
        spectrum = cls(sigma, density, path.name)
        return spectrum.cut(sigma_min, sigma_max)

    def cut(self, sigma_min=None, sigma_max=None) -> "Spectrum":
        lo = self.wavenumbers[0] if not sigma_min else max(sigma_min, self.wavenumbers[0])
        hi = self.wavenumbers[-1] if not sigma_max else min(sigma_max, self.wavenumbers[-1])
        lo, hi = _band(lo, hi)
        inside = (self.wavenumbers > lo) & (self.wavenumbers < hi)
        sigma = np.concatenate([[lo], self.wavenumbers[inside], [hi]])
        return Spectrum(sigma, self(sigma), self.name)

    # ------------------------------------------------------------------

    def __call__(self, sigma) -> np.ndarray:
        """Density at ``sigma`` (linear interpolation, 0 outside)."""
        return np.interp(sigma, self.wavenumbers, self.density, left=0.0, right=0.0)

    @property
    def band(self) -> tuple[float, float]:
        return float(self.wavenumbers[0]), float(self.wavenumbers[-1])

    def sample(self, n: int, mode: str = "grid", rng=None) -> tuple[np.ndarray, np.ndarray]:
        """
        ``n`` spectral samples: wavenumbers (cm⁻¹) and weights (sum 1).
        See the module docstring for ``mode``.
        """
        n = int(n)
        if n < 1:
            raise ValueError("The number of wavelengths must be at least 1.")
        lo, hi = self.band
        if mode == "grid":
            step = (hi - lo) / n
            sigma = lo + step * (np.arange(n) + 0.5)
            weights = self(sigma)
            if not np.any(weights > 0):
                raise ValueError("The spectrum is zero at every sampled wavenumber.")
        elif mode == "random":
            # Inverse transform sampling of the piecewise linear density.
            fine = np.linspace(lo, hi, max(20 * n, 4001))
            cdf = np.concatenate([[0.0], np.cumsum(0.5 * (self(fine[1:]) + self(fine[:-1])))])
            cdf /= cdf[-1]
            rng = np.random.default_rng(rng)
            sigma = np.sort(np.interp(rng.random(n), cdf, fine))
            weights = np.ones(n)
        else:
            raise ValueError(f"Unknown spectral sampling {mode!r} (use 'grid' or 'random').")
        return sigma, weights / weights.sum()

    def mean_wavenumber(self) -> float:
        s, d = self.wavenumbers, self.density
        return float(_trapezoid(s * d, s) / _trapezoid(d, s))

    def __repr__(self):
        lo, hi = self.band
        return f"Spectrum({self.name}, {lo:g}-{hi:g} cm-1)"


def _band(sigma_min, sigma_max) -> tuple[float, float]:
    lo, hi = float(sigma_min), float(sigma_max)
    if not 0 < lo < hi:
        raise ValueError(f"Invalid band {lo:g}-{hi:g} cm-1: need 0 < min < max.")
    return lo, hi


def recurrence_opd_cm(sigma_min: float, sigma_max: float, n: int) -> float:
    """OPD (cm) after which a ``grid``-sampled interferogram repeats: 1/δσ."""
    return n / (sigma_max - sigma_min)
