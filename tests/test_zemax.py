"""
Conic surfaces, Zemax import and the THÉSÉE preset.

References for SpIOMM: the semi-diameters computed by Zemax and stored in the
files, and F. Lavigne's thesis (2004, Université Laval), which gives the
focal lengths and spot sizes Zemax found for this design.
"""

import numpy as np
import pytest

from rays.core import CircularMirror, Lens, Obscuration, OpticalSystem, RayBatch, Source
from rays.core.materials import material_from_name
from rays.core.zemax import ZemaxImportError, parse_zmx
from rays.presets.thesee import CAMERAS, VERSIONS, thesee, zemax_folder, zemax_model

#: The SpIOMM files are not distributed with rays.
needs_files = pytest.mark.skipif(
    not all((zemax_folder() / name).exists() for name in VERSIONS.values()),
    reason="SpIOMM Zemax files not available",
)


class FixedRays:
    def __init__(self, origins, direction, wavelength):
        self.arguments = origins, direction, wavelength

    def emit(self):
        return RayBatch(*self.arguments)


def pupil_rings(n_rings=6):
    """Hexapolar pupil sampling (the Zemax spot diagram default)."""
    points = [(0.0, 0.0)]
    for ring in range(1, n_rings + 1):
        angles = 2 * np.pi * np.arange(6 * ring) / (6 * ring)
        points += [(ring / n_rings * np.cos(a), ring / n_rings * np.sin(a)) for a in angles]
    return np.array(points) * (1 - 1e-7)


def spot(model, layout, field, wavelengths, pupil=None):
    pupil = pupil_rings() if pupil is None else pupil
    star = model.source(field)
    origins = np.array(star.position) + np.c_[pupil, np.zeros(len(pupil))] * star.radius
    hits = []
    for wavelength in wavelengths:
        system = layout.build_system()
        system.sources = [FixedRays(origins, star.direction, wavelength)]
        system.trace()
        hits.append(system.detectors[0].positions[:, :2])
    return np.vstack(hits)


# ----------------------------------------------------------------------
# Surfaces and glasses
# ----------------------------------------------------------------------


@pytest.mark.parametrize("height", [1.0, 40.0, 90.0])
def test_paraboloid_has_no_spherical_aberration(height):
    system = OpticalSystem()
    system.set_source(Source([height, 0, -500], [0, 0, 1]))
    system.add(CircularMirror("M", [0, 0, 0], diameter=200, radius=-400, conic=-1))
    (ray,) = system.trace()
    origin, direction = ray.path[-2], ray.direction
    crossing = origin[2] - origin[0] * direction[2] / direction[0]
    assert crossing == pytest.approx(-200, abs=1e-6)


def test_conic_constant_zero_is_a_sphere():
    from rays.core.geometry import Transform
    from rays.core.geometry.conic import ConicSurface
    from rays.core.geometry.sphere import SphericalSurface

    rng = np.random.default_rng(1)
    origins = np.c_[rng.uniform(-10, 10, (50, 2)), np.full(50, -30.0)]
    directions = np.c_[rng.uniform(-0.2, 0.2, (50, 2)), np.ones(50)]
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    for radius in (40.0, -40.0):
        sphere = SphericalSurface(Transform(), radius)
        conic = ConicSurface(Transform(), radius, 0.0)
        t = sphere.intersect(origins, directions)
        np.testing.assert_allclose(conic.intersect(origins, directions), t, atol=1e-10)
        points = origins + t[:, None] * directions
        np.testing.assert_allclose(conic.normals(points), sphere.normals(points), atol=1e-12)


def test_mirror_hole_and_obscuration():
    def trace(component, x):
        system = OpticalSystem()
        system.set_source(Source([x, 0, -50], [0, 0, 1]))
        system.add(component)
        return system.trace()[0]

    mirror = CircularMirror("M", diameter=100, radius=-1000, hole_diameter=20)
    assert trace(mirror, 5).termination_reason == "left the system"
    assert trace(mirror, 5).direction[2] > 0
    assert trace(mirror, 15).direction[2] < 0
    disc = Obscuration("O", diameter=20)
    assert trace(disc, 5).termination_reason == "blocked by O"
    assert trace(disc, 15).termination_reason == "left the system"


@pytest.mark.parametrize("name, nd, vd", [
    ("N-FK51A", 1.48656, 84.47), ("N-LAK9", 1.69100, 54.71), ("N-LAK22", 1.65113, 55.89),
])
def test_schott_glasses_match_their_nd_and_abbe_number(name, nd, vd):
    glass = material_from_name(name)
    d, f, c = (glass.n(w * 1e-9) for w in (587.5618, 486.1327, 656.2725))
    assert d == pytest.approx(nd, abs=1e-5)
    assert (d - 1) / (f - c) == pytest.approx(vd, abs=0.02)


# ----------------------------------------------------------------------
# Importer
# ----------------------------------------------------------------------

DOUBLET = """MODE SEQ
UNIT MM X W X CM MR CPMM
ENPD 20
XFLN 0
WAVL 0.55
PWAV 1
SURF 0
  DISZ INFINITY
SURF 1
  STOP
  CURV 0.01
  DISZ 6
  GLAS N-LAK9 0 0
  DIAM 12 1 0
SURF 2
  CURV -0.012
  DISZ 3
  GLAS {glass} 0 0
  DIAM 12 1 0
SURF 3
  TYPE {type}
  CURV -0.002
  DISZ 80
  DIAM 12 1 0
SURF 4
  DISZ 0
  DIAM 5 0 0
"""


def test_cemented_group_focuses_at_its_paraxial_focal_length():
    model = parse_zmx(DOUBLET.format(glass="BK7", type="STANDARD"))
    layout = model.to_layout()
    kinds = [c.component_type for c in layout.components]
    assert kinds == ["CircularOpticalInterface"] * 3 + ["Detector"]
    system = layout.build_system()
    height = 0.05
    system.sources = [Source([height, 0, -10], [0, 0, 1], model.primary_wavelength)]
    (ray,) = [r for r in system.trace() if r.termination_reason == "detector"]
    slope = ray.direction[0] / ray.direction[2]
    assert -height / slope == pytest.approx(model.focal_length(), rel=1e-4)


@pytest.mark.parametrize("glass, kind, message", [
    ("SF99", "STANDARD", "unknown glass 'SF99'"),
    ("BK7", "EVENASPH", "type EVENASPH is not supported"),
])
def test_unsupported_content_is_refused(glass, kind, message):
    with pytest.raises(ZemaxImportError, match=message):
        parse_zmx(DOUBLET.format(glass=glass, type=kind)).to_layout()


# ----------------------------------------------------------------------
# SpIOMM against Zemax
# ----------------------------------------------------------------------


@needs_files
def test_spiomm_focal_lengths_match_the_published_ones():
    model = zemax_model()
    assert model.focal_length() == pytest.approx(-7413, abs=0.5)
    # Collimator and camera triplets: Lavigne 2004, table 3.11.
    assert model.focal_length(6, 11, 550e-9) == pytest.approx(434.55, abs=0.1)
    assert model.focal_length(26, 33, 550e-9) == pytest.approx(255.96, abs=0.1)


@needs_files
@pytest.mark.parametrize("version", VERSIONS)
def test_spiomm_image_height_matches_zemax(version):
    """Zemax semi-diameter of the image: largest ray height over all fields."""
    model = zemax_model(version)
    layout = model.to_layout()
    pupil = np.array([[0, 1], [0, -1], [1, 0], [-1, 0]]) * (1 - 1e-7)
    largest = max(
        np.hypot(*spot(model, layout, field, model.wavelengths, pupil).T).max()
        for field in model.fields
    )
    assert largest == pytest.approx(model.surfaces[-1].semi_diameter, abs=2.5e-3)


@needs_files
def test_spiomm_polychromatic_spots_match_the_published_ones():
    # Lavigne 2004, figure 3.14: 16.5 µm on axis, 19.4 µm at 0.07°.
    model = zemax_model()
    layout = model.to_layout()
    for field, published in (((0, 0), 16.469), ((0, 0.07), 19.370)):
        hits = spot(model, layout, field, model.wavelengths) * 1e3
        rms = np.sqrt(((hits - hits.mean(axis=0)) ** 2).sum(axis=1).mean())
        assert rms == pytest.approx(published, rel=0.06)


# ----------------------------------------------------------------------
# Folded THÉSÉE
# ----------------------------------------------------------------------


@needs_files
@pytest.mark.parametrize("version", VERSIONS)
def test_thesee_has_the_image_scale_of_the_unfolded_design(version):
    model = zemax_model(version)
    unfolded = spot(model, model.to_layout(), (0.05, 0), [650e-9]).mean(axis=0)
    system = thesee("hnu1024", version, fields=[(3, 0)], n_rays=300).build_system()
    system.trace()
    for detector in system.detectors:
        centre = detector.positions[:, :2].mean(axis=0)
        assert abs(centre[0]) == pytest.approx(abs(unfolded[0]), abs=0.01)
        assert abs(centre[1]) < 0.01


@needs_files
def test_thesee_arms_are_balanced_and_ports_complementary():
    config = dict(n_rays=100, wavelength=650e-9)
    intensities = {}
    for opd in (0.0, 325e-6, 650e-6):  # mm: 0, λ/2, λ
        system = thesee(opd=opd, **config).build_system()
        system.trace()
        cam1, cam2 = system.detectors
        _, counts = np.unique(cam1.samples, return_counts=True)
        assert (counts == 2).all()  # both arms, no vignetting on axis
        total = cam1.power + cam2.power
        assert cam1.intensity + cam2.intensity == pytest.approx(total)
        intensities[opd] = cam1.intensity / total
    assert intensities[0.0] == pytest.approx(0, abs=1e-6)
    assert intensities[325e-6] == pytest.approx(1, abs=1e-4)
    assert intensities[650e-6] == pytest.approx(0, abs=1e-4)


@needs_files
def test_thesee_camera_is_easy_to_change():
    layout = thesee("spiomm1", ports=1)
    detectors = [c for c in layout.components if c.component_type == "Detector"]
    assert [d.name for d in detectors] == ["CAM1"]
    assert (detectors[0].params["width"], detectors[0].params["height"]) == CAMERAS["spiomm1"].size
    with pytest.raises(ValueError):
        thesee("unknown")


def test_missing_zemax_file_is_explained(monkeypatch, tmp_path):
    monkeypatch.setenv("RAYS_ZEMAX_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="not distributed with rays"):
        thesee()


@needs_files
def test_michelson_is_folded_in_the_xz_plane():
    system = thesee(n_rays=5).build_system()
    for name in ("FIXED", "MOVING", "BS", "COMP"):
        component = system.component_by_name(name)
        assert component.transform.normal[1] == pytest.approx(0, abs=1e-12)


@needs_files
@pytest.mark.parametrize("field", [(0, 0), (2.5, 0), (-1.5, -2.5)])
def test_equivalent_source_matches_the_telescope(field):
    def cameras(telescope):
        system = thesee(telescope=telescope, fields=[field], n_rays=3000).build_system()
        system.trace()
        return system.detectors

    for full, short in zip(cameras(True), cameras(False)):
        a, b = full.positions[:, :2], short.positions[:, :2]
        np.testing.assert_allclose(a.mean(axis=0), b.mean(axis=0), atol=2e-3)


def test_cone_source_goes_through_its_focus():
    from rays.core.optics.sources import ConeSource

    for distance in (50.0, -50.0):
        source = ConeSource([1, 2, 3], [0, 0.6, 0.8], radius=4, focus_distance=distance,
                            obscuration=0.5, n_rays=500, seed=0)
        batch = source.emit()
        offsets = batch.origin - source.position
        radii = np.linalg.norm(offsets, axis=1)
        assert radii.min() >= 2 and radii.max() <= 4
        assert (batch.direction @ source.direction > 0).all()
        to_focus = source.focus - batch.origin
        np.testing.assert_allclose(np.cross(to_focus, batch.direction), 0, atol=1e-9)


def test_lens_with_a_smaller_back_face():
    lens = Lens("L", radius1=120, radius2=90, thickness=12, diameter=80, diameter2=70)
    assert lens.front.diameter == 80 and lens.back.diameter == 70
    assert lens.edge_thickness > 0
