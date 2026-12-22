import subprocess
import sys
from pathlib import Path

from rays.core.components import Component, component_names, describe, registry

EXPECTED = {
    "CircularMirror",
    "Lens",
    "PolarizingBeamSplitterCube",
    "SolidCornerCube",
    "WavePlate",
    "Aperture",
    "BeamSplitter",
    "CircularBeamSplitter",
    "CircularOpticalInterface",
    "CircularPlateBeamSplitter",
    "CircularWindow",
    "Obscuration",
    "Compensator",
    "CornerCube",
    "Detector",
    "Mirror",
    "OpticalInterface",
    "PlateBeamSplitter",
    "Window",
}


def test_all_components_are_discovered():
    assert set(component_names()) == EXPECTED


def test_abstract_bases_are_not_registered():
    names = set(registry())
    for abstract in ("OpticalElement", "SurfaceElement", "Interface", "OpticalVolume"):
        assert abstract not in names


def test_parameters_come_from_the_signature():
    info = describe(registry()["PlateBeamSplitter"])
    names = [p.name for p in info.parameters]
    assert names == [
        "thickness", "width", "height", "material", "wedge_angle_deg",
        "R", "T", "back_R", "back_T", "coating", "back_coating",
    ]
    assert info.parameter("material").kind == "material"
    assert info.parameter("R").default == 0.5


def test_every_component_builds_with_defaults_and_stores_its_parameters():
    for name, cls in registry().items():
        component = cls(name="X")
        assert isinstance(component, Component)
        for parameter in describe(cls).parameters:
            assert getattr(component, parameter.name) == parameter.default, (name, parameter)
        assert component.outlines()


def test_new_subclass_registers_itself():
    from rays.core.optics import Mirror

    class TestOnlyMirror(Mirror):
        pass

    try:
        assert "TestOnlyMirror" in registry()
    finally:
        from rays.core import components

        components._REGISTRY.pop("TestOnlyMirror")


def test_core_does_not_import_gui_or_plotting():
    src = Path(__file__).resolve().parents[1] / "src"
    code = (
        f"import sys; sys.path.insert(0, {str(src)!r});"
        "import rays.core; rays.core.registry();"
        "bad = [m for m in sys.modules if m.split('.')[0] in "
        "('matplotlib', 'PyQt6', 'pyvista', 'vtkmodules')];"
        "print(bad); sys.exit(1 if bad else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
