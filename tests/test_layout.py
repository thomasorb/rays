import json

import pytest

from rays.core.layout import ComponentSpec, Layout, default_params
from rays.presets import classic_michelson, corner_cube_michelson

from conftest import DATA

DESIGNS = sorted(DATA.glob("*.json"))
DESIGNS = [path for path in DESIGNS if path.name != "expected_results.json"]


@pytest.mark.parametrize("path", DESIGNS, ids=lambda p: p.name)
def test_legacy_designs_load_and_trace(path):
    layout = Layout.load_json(path)
    system = layout.build_system()
    rays = system.trace()
    assert rays
    assert {d.name for d in system.detectors}


def test_legacy_conversion_keeps_only_used_fields():
    layout = Layout.load_json(DATA / "classic_cc.json")
    bs = layout.component("BSW24")
    # Old circular plate: "width" was its diameter; back_R was used.
    assert bs.params["diameter"] == 50.8
    assert bs.params["back_R"] == 0.04
    assert "height" not in bs.params
    cc = layout.component("CC1")
    assert cc.params == {"aperture": 22.9}


def test_json_round_trip(tmp_path):
    layout = classic_michelson()
    layout.add_component("OpticalInterface", material2={"name": "Custom", "n": 1.42})
    path = tmp_path / "layout.json"
    layout.save_json(path)
    loaded = Layout.load_json(path)
    assert loaded.to_dict() == layout.to_dict()
    assert json.loads(path.read_text())["format"] == 2
    loaded.build_system()


def test_add_component_uses_signature_defaults_and_unique_names():
    layout = Layout()
    first = layout.add_component("Mirror")
    second = layout.add_component("Mirror")
    assert (first.name, second.name) == ("M1", "M2")
    assert first.params == default_params("Mirror") == {
        "width": 25.0, "height": 25.0, "R": 1.0, "coating_n": 0.0, "coating_k": 0.0,
        "coating": "",
    }


def test_invalid_parameters_are_rejected():
    layout = Layout()
    layout.add_component("PlateBeamSplitter", R=0.8, T=0.5)
    with pytest.raises(ValueError):
        layout.validate()
    with pytest.raises(ValueError):
        ComponentSpec("Mirror", "M", params={"colour": 1}).build()


def test_duplicate_names_are_rejected():
    layout = Layout()
    layout.add_component("Mirror", name="A")
    layout.add_component("Detector", name="A")
    with pytest.raises(ValueError):
        layout.validate()


def test_component_spec_from_component_round_trip():
    layout = corner_cube_michelson()
    system = layout.build_system()
    rebuilt = Layout.from_components(system.components, layout.source)
    for a, b in zip(rebuilt.components, layout.components):
        assert a.component_type == b.component_type
        assert a.position == pytest.approx(b.position)
        assert a.params.keys() >= b.params.keys()
