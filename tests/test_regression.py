"""
Regression test: detector results of reference layouts must not change.

After an intended physics change, regenerate the reference with::

    python tests/test_regression.py
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rays.core.config import config  # noqa: E402
from rays.core.layout import Layout  # noqa: E402
from rays.presets import PRESETS  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
EXPECTED = DATA / "expected_results.json"


def layouts():
    for name, preset in PRESETS.items():
        try:
            yield f"preset:{name}", preset()
        except FileNotFoundError:  # design files not distributed with rays
            continue
    for path in sorted(DATA.glob("*.json")):
        if path != EXPECTED:
            yield path.name, Layout.load_json(path)


def results(layout: Layout) -> dict:
    system = layout.build_system()
    system.trace()
    return {
        detector.name: {
            "hits": len(detector.hits),
            "intensity": detector.intensity,
            "power": detector.power,
            "visibility": detector.visibility,
        }
        for detector in system.detectors
    }


def compute_all() -> dict:
    config.reset()
    return {name: results(layout) for name, layout in layouts()}


@pytest.mark.parametrize("name", list(json.loads(EXPECTED.read_text())) if EXPECTED.exists() else [])
def test_layout_results_are_unchanged(name):
    expected = json.loads(EXPECTED.read_text())[name]
    layout = dict(layouts()).get(name)
    if layout is None:
        pytest.skip("design files not available")
    actual = results(layout)
    assert actual.keys() == expected.keys()
    for detector, values in expected.items():
        assert actual[detector]["hits"] == values["hits"], detector
        for key in ("intensity", "power", "visibility"):
            assert actual[detector][key] == pytest.approx(values[key], abs=1e-9), (detector, key)


if __name__ == "__main__":
    EXPECTED.write_text(json.dumps(compute_all(), indent=1, sort_keys=True))
    print(f"Wrote {EXPECTED}")
