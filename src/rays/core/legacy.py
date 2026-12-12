"""
Conversion of layout files written by the first version of the editor.

Those files stored every component as a flat record holding *all* possible
fields (``width``, ``height``, ``thickness``, ``material``, ``R``, ...),
whether the component used them or not. Which fields were actually passed
to each class was defined by per-component JSON definition files; that
mapping is reproduced in :data:`V1_FIELD_MAP` so that old designs build
exactly the same system as before.
"""

from __future__ import annotations

#: For each component type: {old flat field: constructor parameter}.
V1_FIELD_MAP = {
    "CircularBeamSplitter": {"width": "diameter"},
    "CircularPlateBeamSplitter": {
        "width": "diameter",
        "thickness": "thickness",
        "material": "material",
        "R": "R",
        "T": "T",
        "wedge_angle_deg": "wedge_angle_deg",
        "back_R": "back_R",
        "back_T": "back_T",
    },
    "Compensator": {
        "width": "width",
        "height": "height",
        "thickness": "thickness",
        "material": "material",
    },
    "CornerCube": {"width": "aperture"},
    "Detector": {"width": "width", "height": "height"},
    "Mirror": {"width": "width", "height": "height"},
    "OpticalInterface": {
        "width": "width",
        "height": "height",
        "material1": "material1",
        "material2": "material2",
        "R": "R",
        "T": "T",
    },
    "PlateBeamSplitter": {
        "width": "width",
        "height": "height",
        "thickness": "thickness",
        "material": "material",
        "R": "R",
        "T": "T",
        "wedge_angle_deg": "wedge_angle_deg",
    },
    "Window": {
        "width": "width",
        "height": "height",
        "thickness": "thickness",
        "material": "material",
    },
}

_MATERIAL_FIELDS = ("material", "material1", "material2")


def convert_component_v1(item: dict) -> dict:
    component_type = item["component_type"]
    try:
        field_map = V1_FIELD_MAP[component_type]
    except KeyError:
        raise ValueError(f"Unknown component type in old layout: {component_type}")
    params = {}
    for old_name, new_name in field_map.items():
        if old_name not in item:
            continue
        value = item[old_name]
        if old_name in _MATERIAL_FIELDS:
            value = {"name": value, "n": item.get(f"{old_name}_n")}
        params[new_name] = value
    return {
        "type": component_type,
        "name": item["name"],
        "position": item["position"],
        "rotation_deg": item["rotation_deg"],
        "params": params,
    }


def convert_v1(data: dict) -> dict:
    """Convert a format-1 layout dictionary to format 2."""
    source = dict(data["source"])
    # Format 1 drew new random rays at every trace; a fixed seed makes
    # successive traces (and move scans) comparable.
    source.setdefault("seed", 0)
    return {
        "format": 2,
        "source": source,
        "components": [convert_component_v1(item) for item in data["components"]],
    }
