"""
Optical materials.

A material only has to provide its refractive index ``n(wavelength)``, with
the wavelength in metres. Two materials compare equal when they describe the
same index law, so that a ray in a ``BK7()`` instance correctly leaves through
an interface built with another ``BK7()`` instance.
"""

from __future__ import annotations


class Material:
    """Base class for optical materials."""

    name = "Material"

    def n(self, wavelength: float) -> float:
        """Refractive index at ``wavelength`` (metres)."""
        raise NotImplementedError

    def _key(self) -> tuple:
        """Parameters that define the index law; used for equality."""
        return (id(self),)

    def __eq__(self, other):
        if not isinstance(other, Material):
            return NotImplemented
        return type(self) is type(other) and self._key() == other._key()

    def __hash__(self):
        return hash((type(self), self._key()))

    def __repr__(self):
        return self.name


class ConstantIndex(Material):
    """Non-dispersive material with a fixed refractive index."""

    def __init__(self, n: float, name: str | None = None):
        self.n0 = float(n)
        self.name = name if name is not None else f"n={n}"

    def n(self, wavelength: float) -> float:
        return self.n0

    def _key(self) -> tuple:
        return (self.n0,)


class SellmeierMaterial(Material):
    """
    Dispersive material described by a three-term Sellmeier equation::

        n² = 1 + Σ Bᵢ λ² / (λ² - Cᵢ)      with λ in µm and Cᵢ in µm²
    """

    def __init__(self, B1, B2, B3, C1, C2, C3, name: str = "Sellmeier"):
        self.B1, self.B2, self.B3 = B1, B2, B3
        self.C1, self.C2, self.C3 = C1, C2, C3
        self.name = name

    def n(self, wavelength: float) -> float:
        lam2 = (wavelength * 1e6) ** 2  # metres -> µm, squared
        n2 = (
            1
            + self.B1 * lam2 / (lam2 - self.C1)
            + self.B2 * lam2 / (lam2 - self.C2)
            + self.B3 * lam2 / (lam2 - self.C3)
        )
        return n2**0.5

    def _key(self) -> tuple:
        return (self.B1, self.B2, self.B3, self.C1, self.C2, self.C3)
