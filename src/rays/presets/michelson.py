"""
Michelson interferometer layouts.

Geometry (top view, XZ plane; the beam splitter is at the origin)::

                 M1 (or CC1)
                  |
             compensator
                  |
    source ---- BS ------ M2 (or CC2)      <- moving arm along +x
                  |
                DET2
    DET1 on the source side (-x).

Each function returns a :class:`~rays.core.layout.Layout`, which can be
edited, saved, traced (``layout.build_system()``) or scanned
(``layout.scan(...)``).
"""

from __future__ import annotations

from ..core.layout import Layout, SourceSpec


def _material(name: str, n: float | None = None) -> dict:
    return {"name": name, "n": n}


def _common(layout: Layout, plate_size, plate_thickness, compensator_distance,
            detector_distance, detector_size, material):
    layout.add_component(
        "PlateBeamSplitter", "BS", [0, 0, 0], [0, 135, 0],
        thickness=plate_thickness, width=plate_size, height=plate_size,
        material=material, R=0.5, T=0.5,
    )
    layout.add_component(
        "Compensator", "COMP", [0, 0, compensator_distance], [0, 135, 0],
        thickness=plate_thickness, width=plate_size, height=plate_size,
        material=material,
    )
    layout.add_component(
        "Detector", "DET1", [-detector_distance, 0, 0], [0, -90, 0],
        width=detector_size, height=detector_size,
    )
    layout.add_component(
        "Detector", "DET2", [0, 0, -detector_distance], [0, 0, 0],
        width=detector_size, height=detector_size,
    )


def classic_michelson(
    arm_length: float = 50.0,
    compensator_distance: float = 25.0,
    mirror_size: float = 25.0,
    plate_size: float = 25.0,
    plate_thickness: float = 5.0,
    material: dict | None = None,
    detector_distance: float = 50.0,
    source: SourceSpec | None = None,
) -> Layout:
    """Compensated Michelson with two flat mirrors; M2 is the moving mirror."""
    material = material or _material("BK7")
    layout = Layout(source=source or SourceSpec())
    _common(layout, plate_size, plate_thickness, compensator_distance,
            detector_distance, mirror_size, material)
    layout.add_component(
        "Mirror", "M1", [0, 0, arm_length], [0, 0, 0],
        width=mirror_size, height=mirror_size,
    )
    layout.add_component(
        "Mirror", "M2", [arm_length, 0, 0], [0, -90, 0],
        width=mirror_size, height=mirror_size,
    )
    # Same component order as the historical default layout.
    order = ["BS", "COMP", "M1", "M2", "DET1", "DET2"]
    layout.components.sort(key=lambda spec: order.index(spec.name))
    return layout


def corner_cube_michelson(
    arm_length: float = 50.0,
    compensator_distance: float = 25.0,
    cube_aperture: float = 10.0,
    plate_size: float = 25.0,
    plate_thickness: float = 5.0,
    material: dict | None = None,
    detector_distance: float = 50.0,
    source: SourceSpec | None = None,
) -> Layout:
    """Compensated Michelson with two corner cubes; CC2 is the moving one."""
    material = material or _material("BK7")
    layout = Layout(source=source or SourceSpec())
    _common(layout, plate_size, plate_thickness, compensator_distance,
            detector_distance, plate_size, material)
    # A corner cube looks along the local +x axis of its rotation, i.e. the
    # direction of the incoming beam.
    layout.add_component(
        "CornerCube", "CC1", [0, 0, arm_length], [0, -90, 0], aperture=cube_aperture,
    )
    layout.add_component(
        "CornerCube", "CC2", [arm_length, 0, 0], [0, 0, 0], aperture=cube_aperture,
    )
    return layout


#: Presets offered by the editor's "New from preset" menu.
PRESETS = {
    "Classic Michelson": classic_michelson,
    "Corner-cube Michelson": corner_cube_michelson,
}
