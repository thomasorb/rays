"""Optical materials: index laws and a small catalogue of named glasses."""

from .catalog import (
    AIR,
    BK7,
    CUSTOM,
    FusedSilica,
    material_from_name,
    material_names,
    material_to_name,
)
from .material import ConstantIndex, Material, SellmeierMaterial

__all__ = [
    "AIR",
    "BK7",
    "CUSTOM",
    "ConstantIndex",
    "FusedSilica",
    "Material",
    "SellmeierMaterial",
    "material_from_name",
    "material_names",
    "material_to_name",
]
