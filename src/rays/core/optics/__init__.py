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
    CircularMirror,
    CircularOpticalInterface,
    Interface,
    Mirror,
    OpticalInterface,
)
from .lens import Lens
from .obscuration import Obscuration
from .prisms import PolarizingBeamSplitterCube, SolidCornerCube
from .sources import CircularBundleSource, FiberSource, Source
from .volumes import (
    CircularPlateBeamSplitter,
    CircularWindow,
    Compensator,
    OpticalVolume,
    PlateBeamSplitter,
    Window,
)
from .wavefront_error import WavefrontError
from .waveplate import WavePlate
from .zernike_figure_error import ZernikeFigureError

__all__ = [
    "Aperture",
    "BeamSplitter",
    "CircularBeamSplitter",
    "CircularBundleSource",
    "CircularMirror",
    "CircularOpticalInterface",
    "CircularPlateBeamSplitter",
    "CircularWindow",
    "Compensator",
    "CornerCube",
    "Detector",
    "FiberSource",
    "FigureError",
    "Interface",
    "Lens",
    "Mirror",
    "Obscuration",
    "OpticalElement",
    "OpticalInterface",
    "OpticalVolume",
    "PlateBeamSplitter",
    "PolarizingBeamSplitterCube",
    "SolidCornerCube",
    "Source",
    "SurfaceElement",
    "WavePlate",
    "WavefrontError",
    "Window",
    "ZernikeFigureError",
]
