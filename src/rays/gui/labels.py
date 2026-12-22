"""
Labels and values of the component parameter panel.

The panel is generated from the component's constructor signature
(:func:`rays.core.components.describe`): adding a new component class to
``rays.core.optics`` makes it editable with no further work. Only the
labels of a few parameters and the units guessed from their names live
here.
"""

from __future__ import annotations

from ..core.materials import CUSTOM, material_from_name

#: Parameters whose value is a length in mm.
_LENGTH_PARAMETERS = {
    "width", "height", "thickness", "diameter", "outer_diameter", "aperture", "size",
    "hole_diameter",
}

#: Explicit labels for a few common parameter names.
_LABELS = {
    "R": "Reflectance",
    "T": "Transmittance",
    "front_R": "Front reflectance",
    "front_T": "Front transmittance",
    "back_R": "Back reflectance",
    "back_T": "Back transmittance",
    "phase_reflection": "Reflection phase [rad]",
    "material1": "Material 1",
    "material2": "Material 2",
    "radius": "Radius of curvature [mm] (0: flat)",
    "radius1": "Front radius [mm] (0: flat)",
    "radius2": "Back radius [mm] (0: flat)",
    "conic": "Conic constant (0: sphere)",
    "conic1": "Front conic constant (0: sphere)",
    "conic2": "Back conic constant (0: sphere)",
    "diameter2": "Back diameter [mm] (0: same as front)",
    "retardance": "Retardance [waves]",
    "design_wavelength_nm": "Design wavelength [nm]",
    "face_R": "Face reflectance",
    "Rs": "Rs (s reflectance)",
    "Ts": "Ts (s transmittance)",
    "Rp": "Rp (p reflectance)",
    "Tp": "Tp (p transmittance)",
}


def parameter_label(name: str) -> str:
    """Human-readable label of a constructor parameter, with its unit."""
    if name in _LABELS:
        return _LABELS[name]
    unit = ""
    if name in _LENGTH_PARAMETERS:
        unit = " [mm]"
    elif name.endswith("_deg"):
        name, unit = name[: -len("_deg")], " [deg]"
    return name.replace("_", " ").capitalize() + unit


def material_index(name: str, n) -> float:
    """Index shown next to a material (its value at 632.8 nm for named glasses)."""
    if name == CUSTOM:
        return float(n if n is not None else 1.5)
    return float(material_from_name(name).n(632.8e-9))


def _material_value(value) -> tuple[str, float | None]:
    if isinstance(value, dict):
        return value["name"], value.get("n")
    if isinstance(value, str):
        return value, None
    # A Material default from the signature.
    from ..core.materials import material_to_name

    return material_to_name(value)
