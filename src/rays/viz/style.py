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
