"""
Physics core of rays: geometry, materials, components and tracing.

Nothing in this package depends on matplotlib or on a GUI.
"""

from .components import (
    Component,
    component_class,
    component_info,
    component_names,
    create_component,
    describe,
    registry,
)
from .config import config
from .materials import AIR, BK7, ConstantIndex, FusedSilica, Material, SellmeierMaterial
from .optics import *  # noqa: F401,F403 - re-export every component and source
from .optics import __all__ as _optics_all
from .system import OpticalSystem
from .tracing import Ray, RayBundle, Tracer

__all__ = [
    "AIR",
    "BK7",
    "Component",
    "ConstantIndex",
    "FusedSilica",
    "Material",
    "OpticalSystem",
    "Ray",
    "RayBundle",
    "SellmeierMaterial",
    "Tracer",
    "component_class",
    "component_info",
    "component_names",
    "config",
    "create_component",
    "describe",
    "registry",
    *_optics_all,
]
