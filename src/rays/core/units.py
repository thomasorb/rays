"""
Unit conventions of the core.

* Lengths (positions, sizes, thicknesses, optical path lengths) are in
  millimetres.
* Wavelengths are in metres, as is customary in optics (``632.8e-9``).
* Wavefront errors (OPD maps) are in metres, like wavelengths.

Use the constants below to convert between the two.
"""

from __future__ import annotations

#: Size of one length unit of the geometry, in metres.
LENGTH_UNIT_M = 1e-3


def metres_to_length(value_m):
    """Convert a value in metres into geometry units (mm)."""
    return value_m / LENGTH_UNIT_M


def length_to_metres(value):
    """Convert a value in geometry units (mm) into metres."""
    return value * LENGTH_UNIT_M
