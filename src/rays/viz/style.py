"""
Display settings and component colours (matplotlib only, no physics).

Colours are optional: a component type missing from
:data:`COMPONENT_COLORS` gets a stable colour from :data:`FALLBACK_PALETTE`.
"""

from __future__ import annotations

import zlib

from ..core.config import Settings

style = Settings(
    defaults={
        "RAY_ALPHA": 0.1,
        "RAY_COLORMAP": "plasma",
    },
    descriptions={
        "RAY_ALPHA": "Opacity of the drawn rays.",
        "RAY_COLORMAP": "Matplotlib colormap of the ray relative intensity.",
    },
)

COMPONENT_COLORS = {
    "Mirror": "royalblue",
    "Detector": "forestgreen",
    "PlateBeamSplitter": "crimson",
    "CircularPlateBeamSplitter": "crimson",
    "CircularBeamSplitter": "crimson",
    "BeamSplitter": "crimson",
    "Compensator": "darkorange",
    "Window": "purple",
    "CircularWindow": "purple",
    "Obscuration": "black",
    "CornerCube": "#00BCD4",
    "OpticalInterface": "dimgray",
    "CircularOpticalInterface": "dimgray",
    "Aperture": "black",
    "CircularMirror": "royalblue",
    "Lens": "#4FC3F7",
    "WavePlate": "#AB47BC",
    "PolarizingBeamSplitterCube": "#E91E63",
    "SolidCornerCube": "#00BCD4",
}

FALLBACK_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]


def component_color(component_type: str) -> str:
    try:
        return COMPONENT_COLORS[component_type]
    except KeyError:
        index = zlib.crc32(component_type.encode()) % len(FALLBACK_PALETTE)
        return FALLBACK_PALETTE[index]


#: Default ray colours of the 2nd, 3rd... sources of a layout (the first one
#: uses the intensity colour map), so that several sources stand apart.
SOURCE_PALETTE = ["#4FC3F7", "#FF7043", "#66BB6A", "#AB47BC", "#FFEE58", "#EC407A"]


def source_color(spec, index: int = 0) -> str | None:
    """
    Display colour of source ``index``: its ``color`` if set, else None (the
    intensity colour map) for the first source and a palette colour for the
    others.
    """
    color = getattr(spec, "color", "") or None
    if color is None and index > 0:
        color = SOURCE_PALETTE[(index - 1) % len(SOURCE_PALETTE)]
    return color
