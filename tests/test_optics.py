"""Lenses, curved mirrors, polarization optics and solid prisms."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rays.core import (
    CircularBundleSource,
    CircularMirror,
    ConstantIndex,
    CornerCube,
    Detector,
    Lens,
    Mirror,
    OpticalSystem,
    PolarizingBeamSplitterCube,
    SolidCornerCube,
    Source,
    WavePlate,
)
from rays.core.optics.interfaces import fresnel_tir

GLASS = ConstantIndex(1.5, "n=1.5")


def axis_crossing(ray):
    """z where a ray in the xz plane crosses x = 0 (after its last vertex)."""
    origin, direction = ray.path[-2], ray.path[-1] - ray.path[-2]
    return origin[2] - origin[0] * direction[2] / direction[0]


# ----------------------------------------------------------------------
# Lenses and curved mirrors
# ----------------------------------------------------------------------


def test_lens_back_focal_length_matches_the_thick_lens_formula():
    lens = Lens("L", [0, 0, 0], radius1=50, radius2=-50, thickness=5, material=GLASS)
    system = OpticalSystem()
    system.set_source(Source([0.2, 0, -20], [0, 0, 1]))  # paraxial ray
    system.add(lens)
    rays = [r for r in system.trace() if r.branch_id == "root.0.T.T"]
    n, d = 1.5, 5.0
    f = lens.focal_length()
    assert f == pytest.approx(1 / ((n - 1) * (2 / 50 - (n - 1) * d / (n * 2500))))
    back_focal_length = f * (1 - (n - 1) * d / (n * 50))
    assert axis_crossing(rays[0]) == pytest.approx(d + back_focal_length, rel=1e-4)


def test_plano_convex_lens_ray_leaves_parallel_from_its_focus():
    # Ray from the front focal point of a plano-convex lens (flat side first).
    lens = Lens("L", [0, 0, 0], radius1=0, radius2=-51.5, thickness=4, material=GLASS)
    f = lens.focal_length()  # 103 mm
    # Front principal plane of a plano-convex lens, flat side first.
    h1 = -f * (1.5 - 1) * 4 / (1.5 * -51.5)
    system = OpticalSystem()
    system.set_source(Source([0, 0, h1 - f], [0.005, 0, 1]))
    system.add(lens)
    (ray,) = [r for r in system.trace() if r.branch_id == "root.0.T.T"]
    # Paraxial: exits nearly parallel to the axis.
    assert abs(ray.direction[0]) < 2e-5


def test_lens_rejects_a_negative_edge_thickness():
    with pytest.raises(ValueError):
        Lens("L", radius1=13, radius2=-13, thickness=1, diameter=25)


def test_concave_mirror_focuses_at_half_its_radius():
    mirror = CircularMirror("M", [0, 0, 0], diameter=25, radius=-200)
    system = OpticalSystem()
    system.set_source(Source([1, 0, -50], [0, 0, 1]))
    system.add(mirror)
    (ray,) = system.trace()
    assert axis_crossing(ray) == pytest.approx(-100, rel=1e-3)


# ----------------------------------------------------------------------
# Polarization
# ----------------------------------------------------------------------


def polarized_system(*components, angle=0.0, ellipticity=0.0, polarized=True,
                     origin=(0, 0, -50)):
    system = OpticalSystem()
    system.set_source(
        Source(origin, [0, 0, 1], polarization_deg=angle,
               ellipticity_deg=ellipticity, polarized=polarized)
    )
    system.add(*components)
    system.trace()
    return system


def test_quarter_wave_plate_at_45_degrees_makes_circular_light():
    system = polarized_system(
        WavePlate("QWP", [0, 0, 0], retardance=0.25, fast_axis_deg=45),
        Detector("D", [0, 0, 20]),
    )
    s0, s1, s2, s3 = system.detector_by_name("D").stokes()
    assert s0 == pytest.approx(1)
    assert abs(s3) == pytest.approx(1, abs=1e-9)


def test_half_wave_plate_rotates_linear_polarization():
    system = polarized_system(
        WavePlate("HWP", [0, 0, 0], retardance=0.5, fast_axis_deg=22.5),
        Detector("D", [0, 0, 20]),
    )
    s0, s1, s2, s3 = system.detector_by_name("D").stokes()
    # 0° -> 45°: S2 = ±S0 (sign depends on the detector's axes).
    assert abs(s2) == pytest.approx(1, abs=1e-9) and abs(s1) < 1e-9


@pytest.mark.parametrize(("angle", "transmitted"), [(0, 1.0), (90, 0.0), (45, 0.5)])
def test_polarizing_cube_transmits_p_and_reflects_s(angle, transmitted):
    system = polarized_system(
        PolarizingBeamSplitterCube("PBS", [0, 0, 0], size=20),
        Detector("T", [0, 0, 30]),
        Detector("R", [30, 0, 0], Rotation.from_euler("y", 90, degrees=True)),
        angle=angle,
    )
    assert system.detector_by_name("T").power == pytest.approx(transmitted)
    assert system.detector_by_name("R").power == pytest.approx(1 - transmitted)


def test_unpolarized_light_splits_evenly_in_a_polarizing_cube():
    system = polarized_system(
        PolarizingBeamSplitterCube("PBS", [0, 0, 0], size=20),
        Detector("T", [0, 0, 30]),
        polarized=False,
    )
    assert system.detector_by_name("T").intensity == pytest.approx(0.5)


def test_double_pass_through_a_quarter_wave_plate_sends_light_to_the_other_port():
    """Optical isolator: PBS + QWP at 45° + mirror sends the return beam to -x."""
    system = polarized_system(
        PolarizingBeamSplitterCube("PBS", [0, 0, 0], size=20),
        WavePlate("QWP", [0, 0, 30], diameter=20, retardance=0.25, fast_axis_deg=45),
        Mirror("M", [0, 0, 60]),
        Detector("OUT", [-40, 0, 0], Rotation.from_euler("y", 90, degrees=True)),
    )
    assert system.detector_by_name("OUT").power == pytest.approx(1.0)


def test_fresnel_rhomb_angle_gives_an_eighth_wave_per_reflection():
    # Fresnel's rhomb: n = 1.51, incidence 54.6° -> 45° between s and p.
    r_s, r_p = fresnel_tir(np.cos(np.radians([54.6])), np.array([1.51]), np.array([1.0]))
    assert abs(r_s[0]) == pytest.approx(1) and abs(r_p[0]) == pytest.approx(1)
    # Textbook convention (p vectors s × k): r_p has the opposite sign.
    delta = np.degrees(np.angle(-r_p[0] / r_s[0]))
    assert abs(delta) == pytest.approx(45, abs=0.1)


# ----------------------------------------------------------------------
# Corner cubes
# ----------------------------------------------------------------------


@pytest.mark.parametrize("cube_type", [CornerCube, SolidCornerCube])
def test_corner_cubes_send_light_back(cube_type):
    cube = cube_type.from_optical_axis("CC", [0, 0, 0], [0, 0, 1], aperture=25.4) \
        if cube_type is CornerCube else \
        SolidCornerCube("CC", [0, 0, 0], Rotation.from_euler("y", -90, degrees=True),
                        aperture=25.4, material=GLASS)
    system = OpticalSystem()
    system.set_source(CircularBundleSource([0, 0, -30], [0, 0, 1], radius=5, n_rays=50, seed=1))
    system.add(cube, Detector("D", [0, 0, -40], width=60, height=60))
    rays = system.trace()
    back = [r for r in rays if r.termination_reason == "detector"]
    assert len(back) == 50
    assert np.allclose([r.direction for r in back], [0, 0, -1], atol=1e-9)
    assert system.detector_by_name("D").power == pytest.approx(1.0)


def test_solid_corner_cube_changes_the_polarization():
    system = polarized_system(
        SolidCornerCube("CC", [0, 0, 50], Rotation.from_euler("y", -90, degrees=True),
                        aperture=25.4, material=GLASS),
        Detector("D", [0, 0, -60], width=60, height=60),
        origin=(3, 2, -50),  # off the vertex
    )
    s0, s1, s2, s3 = system.detector_by_name("D").stokes()
    assert s0 == pytest.approx(1.0)
    assert abs(s1) < 0.999  # no longer purely horizontal


# ----------------------------------------------------------------------
# Rays leaving the system
# ----------------------------------------------------------------------


def test_rays_leaving_the_system_are_extended_for_display():
    from rays.core.config import config

    config.update(ESCAPED_RAY_LENGTH=40.0)
    system = OpticalSystem()
    system.set_source(Source([0, 0, 0], [1, 0, 0]))
    system.add(Mirror("M", [0, 0, 30]))  # missed
    (ray,) = system.trace()
    assert ray.termination_reason == "left the system"
    assert ray.path[-1] == pytest.approx([40, 0, 0])
    assert ray.opl == 0.0


@pytest.mark.parametrize("cube_type", [SolidCornerCube])
def test_corner_cube_roll_about_its_axis_matters(cube_type):
    """
    Rolling the cube about its optical axis rolls its faces. (Not for the
    hollow cube with ideal mirrors: three orthogonal mirror images make -E
    whatever the roll.)
    """
    stokes = []
    for roll in (0, 30):
        rotation = Rotation.from_euler("y", -90, degrees=True) * Rotation.from_euler(
            "x", roll, degrees=True
        )
        params = {"material": GLASS} if cube_type is SolidCornerCube else {}
        cube = cube_type("CC", [0, 0, 50], rotation, aperture=25.4, **params)
        assert cube.optical_axis == pytest.approx([0, 0, 1])
        system = polarized_system(
            cube, Detector("D", [0, 0, -60], width=60, height=60), origin=(3, 2, -50)
        )
        stokes.append(system.detector_by_name("D").stokes())
    assert not np.allclose(stokes[0], stokes[1], atol=1e-3)


# ----------------------------------------------------------------------
# Metal coatings
# ----------------------------------------------------------------------

GOLD_633 = (0.18344, 3.4332)  # Johnson & Christy (1972), 632.8 nm


def test_metal_mirror_has_the_fresnel_reflectance_at_normal_incidence():
    system = polarized_system(
        Mirror("M", [0, 0, 30], coating_n=GOLD_633[0], coating_k=GOLD_633[1]),
        Detector("D", [0, 0, -60], width=60, height=60),
    )
    index = complex(*GOLD_633)
    expected = abs((1 - index) / (1 + index)) ** 2
    assert system.detector_by_name("D").power == pytest.approx(expected)


def test_metal_mirror_at_45_degrees_makes_linear_light_at_45_elliptical():
    """s and p get different phases on gold: light at 45° becomes elliptical."""
    system = polarized_system(
        Mirror("M", [0, 0, 30], Rotation.from_euler("y", 45, degrees=True),
               coating_n=GOLD_633[0], coating_k=GOLD_633[1]),
        Detector("D", [-40, 0, 30], Rotation.from_euler("y", 90, degrees=True),
                 width=60, height=60),
        angle=45,
    )
    s0, s1, s2, s3 = system.detector_by_name("D").stokes()
    assert abs(s3) / s0 > 0.1


def test_gold_hollow_corner_cube_changes_the_polarization():
    stokes = {}
    for coating in ((0.0, 0.0), GOLD_633):
        cube = CornerCube("CC", [0, 0, 50], Rotation.from_euler("y", -90, degrees=True),
                          aperture=25.4, coating_n=coating[0], coating_k=coating[1])
        system = polarized_system(
            cube, Detector("D", [0, 0, -60], width=60, height=60), origin=(3, 2, -50)
        )
        s = system.detector_by_name("D").stokes()
        stokes[coating] = s / s[0]
    assert stokes[(0.0, 0.0)][1] == pytest.approx(1.0)  # ideal: unchanged
    assert stokes[GOLD_633][1] < 0.999
