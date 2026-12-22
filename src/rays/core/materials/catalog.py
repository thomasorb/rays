"""
Named materials.

``AIR`` is a module-level instance; ``BK7()`` and ``FusedSilica()`` can be
instantiated freely since materials compare by value.
"""

from __future__ import annotations

from .material import ConstantIndex, Material, SellmeierMaterial

AIR = ConstantIndex(1.0, name="Air")


class BK7(SellmeierMaterial):
    """Schott N-BK7 (Sellmeier coefficients from the Schott catalogue)."""

    def __init__(self):
        super().__init__(
            B1=1.03961212,
            B2=0.231792344,
            B3=1.01046945,
            C1=0.00600069867,
            C2=0.0200179144,
            C3=103.560653,
            name="BK7",
        )


class FusedSilica(SellmeierMaterial):
    """Fused silica (Malitson 1965)."""

    def __init__(self):
        super().__init__(
            B1=0.6961663,
            B2=0.4079426,
            B3=0.8974794,
            C1=0.0684043**2,
            C2=0.1162414**2,
            C3=9.896161**2,
            name="Fused Silica",
        )


def _sellmeier(name, *coefficients):
    return lambda: SellmeierMaterial(*coefficients, name=name)


#: Lens glasses: (B1, B2, B3, C1, C2, C3), indices relative to air at 20 °C.
#: Schott glasses: Schott Zemax catalogue 2017-01-20b; CaF2: Malitson 1963,
#: Appl. Opt. 2, 1103 (24 °C). Both read from refractiveindex.info.
LENS_GLASSES = {
    "CaF2": _sellmeier("CaF2", 0.5675888, 0.4710914, 3.8484723,
                       0.050263605**2, 0.1003909**2, 34.649040**2),
    "N-FK51A": _sellmeier("N-FK51A", 0.971247817, 0.216901417, 0.904651666,
                          0.00472301995, 0.0153575612, 168.68133),
    "N-LAK9": _sellmeier("N-LAK9", 1.46231905, 0.344399589, 1.15508372,
                         0.00724270156, 0.0243353131, 85.4686868),
    "N-LAK22": _sellmeier("N-LAK22", 1.14229781, 0.535138441, 1.04088385,
                          0.00585778594, 0.0198546147, 100.834017),
}


#: Materials that can be selected by name (for example from the editor).
#: ``"Custom"`` is a constant index given separately.
NAMED_MATERIALS = {
    "Air": lambda: AIR,
    "BK7": BK7,
    "FusedSilica": FusedSilica,
    **LENS_GLASSES,
}

CUSTOM = "Custom"


def material_names() -> list[str]:
    """Names accepted by :func:`material_from_name`, ``"Custom"`` last."""
    return [*NAMED_MATERIALS, CUSTOM]


def material_from_name(name: str, n: float | None = None) -> Material:
    """
    Build a material from its catalogue name.

    ``"Custom"`` returns a :class:`ConstantIndex` with index ``n``.
    """
    if name == CUSTOM:
        if n is None:
            raise ValueError("A custom material needs a refractive index n.")
        return ConstantIndex(float(n), name=f"n={float(n):g}")
    try:
        return NAMED_MATERIALS[name]()
    except KeyError:
        raise ValueError(
            f"Unknown material {name!r}; expected one of {material_names()}"
        ) from None


def material_to_name(material: Material) -> tuple[str, float]:
    """
    Inverse of :func:`material_from_name`: return ``(name, n)``.

    Materials outside the catalogue are described as ``"Custom"`` with their
    index at 632.8 nm.
    """
    for name, factory in NAMED_MATERIALS.items():
        if factory() == material:
            return name, float(material.n(632.8e-9))
    return CUSTOM, float(material.n(632.8e-9))
