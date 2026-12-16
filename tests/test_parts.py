"""Catalogue parts and spectral coating curves."""

import numpy as np
import pytest

from rays.core import parts
from rays.core.layout import Layout, SourceSpec
from rays.core.optics import coatings


def test_every_coating_and_response_loads():
    assert coatings.coating_names() and coatings.response_names()
    for name in coatings.coating_names():
        Rs, Rp, Ts, Tp = coatings.get_coating(name).coefficients(np.linspace(400e-9, 2600e-9, 50))
        assert np.all(Rs + Ts <= 1 + 1e-9) and np.all(Rp + Tp <= 1 + 1e-9)
    for name in coatings.response_names():
        assert coatings.get_response(name)(np.array([633e-9]))[0] > 0


@pytest.mark.parametrize("part_id", parts.part_ids())
def test_every_part_builds_and_round_trips(part_id):
    layout = Layout()
    spec = layout.add_part(part_id)
    spec.build()
    copy = Layout.from_dict(layout.to_dict())
    assert copy.components[0].part == part_id
    assert copy.components[0].params == spec.params
    for key in ("coating", "back_coating", "response"):
        name = spec.params.get(key)
        if name:
            assert name in coatings.coating_names() + coatings.response_names()


def test_source_presets():
    for part_id in parts.part_ids(sources=True):
        spec = parts.apply_source(part_id, SourceSpec())
        Layout(source=spec).build_system().emit()


def _split(polarization_deg, wavelength):
    layout = Layout(source=SourceSpec(kind="single", position=[0, 0, 0], direction=[1, 0, 0],
                                      polarization_deg=polarization_deg, wavelength=wavelength))
    layout.add_part("BSW28", name="BS", position=[20, 0, 0], rotation_deg=[0, 45, 0],
                    wedge_angle_deg=0.0)
    rays = layout.build_system().trace()
    reflected = sum(r.intensity for r in rays if r.path[-1][2] < -50 and abs(r.path[-1][0] - 20) < 1)
    transmitted = max(r.intensity for r in rays if r.path[-1][0] > 100)
    return reflected, transmitted


def test_measured_beamsplitter_curve_is_used():
    # Thorlabs data at 633 nm: Rs 63.6 %, Rp 37.5 %; at 1550 nm: Rs 66.7 %, Rp 34.7 %.
    for wavelength, Rs, Rp in ((633e-9, 0.636, 0.375), (1550e-9, 0.667, 0.347)):
        r_s, t_s = _split(90.0, wavelength)
        r_p, t_p = _split(0.0, wavelength)
        assert r_s == pytest.approx(Rs, abs=0.005)
        assert r_p == pytest.approx(Rp, abs=0.005)
        assert t_s == pytest.approx((1 - Rs) * 0.987, abs=0.01)
        assert t_p == pytest.approx((1 - Rp) * 0.993, abs=0.01)
