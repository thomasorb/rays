"""
Optical components, sources and wavefront-error models.

Every module of this package is imported by
:func:`rays.core.components.discover`; any :class:`~rays.core.components.Component`
subclass defined here is therefore available in the editor without further
registration.
"""

from .aperture import Aperture
from .base import OpticalElement, SurfaceElement
from .corner_cube import CornerCube
from .detector import Detector
from .figure_error import FigureError
from .interfaces import (
    BeamSplitter,
    CircularBeamSplitter,
    CircularOpticalInterface,
    Interface,
    Mirror,
    OpticalInterface,
)
from .sources import CircularBundleSource, Source
from .volumes import (
    CircularPlateBeamSplitter,
    Compensator,
    OpticalVolume,
    PlateBeamSplitter,
    Window,
)
from .wavefront_error import WavefrontError
from .zernike_figure_error import ZernikeFigureError

__all__ = [
    "Aperture",
    "BeamSplitter",
    "CircularBeamSplitter",
    "CircularBundleSource",
    "CircularOpticalInterface",
    "CircularPlateBeamSplitter",
    "Compensator",
    "CornerCube",
    "Detector",
    "FigureError",
    "Interface",
    "Mirror",
    "OpticalElement",
    "OpticalInterface",
    "OpticalVolume",
    "PlateBeamSplitter",
    "Source",
    "SurfaceElement",
    "WavefrontError",
    "Window",
    "ZernikeFigureError",
]
