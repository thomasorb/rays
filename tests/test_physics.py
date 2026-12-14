import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rays.core import (
    AIR,
    BK7,
    CircularBundleSource,
    ConstantIndex,
    Detector,
    FigureError,
    Mirror,
    OpticalInterface,
    OpticalSystem,
    Ray,
    RayBatch,
    Source,
)
from rays.core.tracing.batch import LABEL_REFLECTED
from rays.core.config import config
from rays.core.layout import SourceSpec
from rays.presets import classic_michelson

WAVELENGTH = 632.8e-9
WAVELENGTH_MM = WAVELENGTH * 1e3


def michelson_intensities(displacement_mm=0.0, source=None):
    layout = classic_michelson(source=source or SourceSpec(kind="single"))
    layout.component("M2").position[0] += displacement_mm
    system = layout.build_system()
    system.trace()
    return [system.detector_by_name(name).intensity for name in ("DET1", "DET2")]


def test_single_ray_michelson_interferes():
    det1, det2 = michelson_intensities()
    # Interference: the two outputs differ and still sum to the input power.
    assert det1 + det2 == pytest.approx(1.0, abs=1e-9)
    assert abs(det1 - det2) > 1e-3


def test_fringe_period_is_half_a_wavelength_of_mirror_motion():
    """Moving the mirror by λ/2 (in mm) changes the OPD by λ: same intensity."""
    reference = michelson_intensities(0.0)
    shifted = michelson_intensities(WAVELENGTH_MM / 2)
    quarter = michelson_intensities(WAVELENGTH_MM / 4)
    assert shifted == pytest.approx(reference, abs=1e-6)
    # A quarter wave swaps the outputs (OPD changes by λ/2).
    assert quarter == pytest.approx(reference[::-1], abs=1e-6)


def test_bundle_with_many_rays_reaches_the_detectors():
    source = SourceSpec(kind="bundle", n_rays=2000, radius=1.0, seed=1)
    det1, det2 = michelson_intensities(source=source)
    assert det1 + det2 == pytest.approx(1.0, abs=1e-6)


def test_seeded_bundle_is_reproducible():
    source = CircularBundleSource([0, 0, 0], [1, 0, 0], radius=2, n_rays=5, seed=3)
    assert np.array_equal(source.emit().origin, source.emit().origin)


def test_relative_intensity_threshold_stops_weak_rays():
    config.update(MIN_RELATIVE_INTENSITY=0.3)
    system = OpticalSystem()
    system.set_source(Source([0, 0, 0], [0, 0, 1]))
    # 20 % reflective interface: the reflected ray (0.2) is stopped at the
    # next surface, the transmitted one (0.8) reaches the detector.
    system.add(
        OpticalInterface("IF", [0, 0, 10], material2=AIR, R=0.2, T=0.8),
        Mirror("M", [0, 0, -20]),
        Detector("D", [0, 0, 30]),
    )
    rays = system.trace()
    reasons = sorted(ray.termination_reason for ray in rays)
    assert reasons == ["below intensity threshold", "detector"]


def test_separately_built_materials_are_the_same_medium():
    # Enter glass through one interface and leave through another one built
    # with a different BK7 instance.
    system = OpticalSystem()
    system.set_source(Source([0, 0, 0], [0, 0, 1]))
    system.add(
        OpticalInterface("in", [0, 0, 10], material1=AIR, material2=BK7()),
        OpticalInterface("out", [0, 0, 20], material1=BK7(), material2=AIR),
        Detector("D", [0, 0, 30]),
    )
    system.trace()
    detector = system.detector_by_name("D")
    assert detector.power == pytest.approx(1.0)
    n = BK7().n(WAVELENGTH)
    assert detector.hits[0]["opl"] == pytest.approx(20 + 10 * n)


def hit(surface, ray):
    """Batch holding ``ray`` moved onto ``surface``, ready for ``interact``."""
    rays = RayBatch.from_rays([ray])
    rays.context.history.add(rays)
    rays.advance(surface.intersect(rays.origin, rays.direction))
    return rays


def test_total_internal_reflection_keeps_the_power():
    glass = ConstantIndex(1.5)
    tilt = Rotation.from_euler("y", 60, degrees=True)  # 60° > critical angle
    ray = Ray([0, 0, 0], [0, 0, 1])
    ray.current_material = glass
    surface = OpticalInterface("TIR", [0, 0, 1], tilt, 50, 50, glass, AIR, R=0.0, T=1.0)
    children = surface.interact(hit(surface, ray))
    assert list(children.label) == [LABEL_REFLECTED]
    assert children.intensity[0] == pytest.approx(1.0)


def test_generation_depth_stops_rays():
    config.update(MAX_RAY_GENERATION_DEPTH=0)
    mirror = Mirror("M", [0, 0, 1])
    rays = hit(mirror, Ray([0, 0, 0], [0, 0, 1]))
    children = mirror.interact(rays)
    assert len(children) == 0
    assert list(rays.reason) == ["max generation depth reached"]


def test_traced_rays_keep_their_path_and_branch():
    system = OpticalSystem()
    system.set_source(Source([0, 0, 0], [0, 0, 1]))
    system.add(Mirror("M", [0, 0, 10]), Detector("D", [0, 0, -10]))
    (ray,) = system.trace()
    assert ray.branch_id == "root.0.R"
    assert ray.termination_reason == "detector"
    assert ray.path[:, 2] == pytest.approx([0, 10, 10 - 1e-6, -10], abs=1e-9)


def test_wavefront_error_is_added_to_the_optical_path():
    error = FigureError(rms_opd=1e-7, seed=0)
    system = OpticalSystem()
    system.set_source(Source([0, 0, 0], [0, 0, 1]))
    system.add(
        Mirror("M", [0, 0, 10], wavefront_error=error),
        Detector("D", [0, 0, -10], Rotation.identity()),
    )
    system.trace()
    expected = 30 + error.current_opd * 1e3  # 10 mm out, 20 mm back; OPD m -> mm
    assert system.detector_by_name("D").hits[0]["opl"] == pytest.approx(expected)
