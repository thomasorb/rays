"""Broadband (continuum) sources: spectra, sampling, white-light fringes."""

import numpy as np
import pytest

from rays.core.layout import Layout, SourceSpec
from rays.core.optics.spectrum import Spectrum, planck_wavenumber, recurrence_opd_cm
from rays.presets import classic_michelson


def test_blackbody_peak_follows_wien_law():
    sigma = np.linspace(100, 30000, 300001)
    peak = sigma[np.argmax(planck_wavenumber(sigma, 5800.0))]
    # Wien's law per unit wavenumber: σ_max = 1.9610 cm⁻¹/K · T.
    assert peak == pytest.approx(1.9610 * 5800, rel=1e-3)


@pytest.mark.parametrize("mode", ["grid", "random"])
def test_sampling_weights_and_band(mode):
    spectrum = Spectrum.blackbody(5800, 4000, 9000)
    sigma, weights = spectrum.sample(4000, mode, rng=1)
    assert weights.sum() == pytest.approx(1.0)
    assert sigma.min() >= 4000 and sigma.max() <= 9000
    # Same mean wavenumber as the spectrum (sampling is unbiased).
    assert np.sum(sigma * weights) == pytest.approx(spectrum.mean_wavenumber(), rel=5e-3)


def test_spectrum_file_in_nm_is_converted_to_wavenumber(tmp_path):
    path = tmp_path / "sun.txt"
    nm = np.linspace(1000, 2500, 151)
    density = np.ones_like(nm)  # flat per unit wavelength
    np.savetxt(path, np.c_[nm, density], header="nm  W/m2/nm")
    spectrum = Spectrum.from_file(path, "nm")
    assert spectrum.band == pytest.approx((4000, 10000))
    # S_σ = S_λ λ²: 6.25x denser at 2500 nm than at 1000 nm.
    assert spectrum(4000) / spectrum(10000) == pytest.approx(6.25)
    assert Spectrum.from_file(path, "nm", 5000, 6000).band == (5000, 6000)


def test_invalid_spectra_are_rejected():
    with pytest.raises(ValueError):
        Spectrum.blackbody(5800, 9000, 4000)
    with pytest.raises(ValueError):
        SourceSpec(spectrum="file").build()
    with pytest.raises(ValueError):
        SourceSpec(spectrum="blackbody", n_wavelengths=0).build()


def test_broadband_source_emits_incoherent_weighted_wavelengths():
    spec = SourceSpec(kind="bundle", n_rays=5, spectrum="blackbody", n_wavelengths=16,
                      polarized=False)
    batch = spec.build().emit()
    assert len(batch) == 5 * 2 * 16
    assert len(np.unique(batch.sample)) == len(batch)  # all incoherent
    assert len(np.unique(batch.wavelength)) == 16
    assert batch.initial_intensity.sum() == pytest.approx(1.0)


def _scan(spec, shifts_mm):
    layout = classic_michelson(source=spec)
    mirror = layout.component("M2")
    x0 = mirror.position[0]
    out = []
    for shift in shifts_mm:
        mirror.position[0] = x0 + shift
        system = layout.build_system()
        system.trace()
        out.append([d.intensity for d in system.detectors])
    return np.array(out)


def test_white_light_fringes_vanish_beyond_coherence_length():
    # 4000-9000 cm⁻¹: coherence length 1/Δσ = 2 µm of OPD.
    shifts = np.linspace(-4e-3, 4e-3, 41)  # mirror shift (mm), OPD = 2x
    mono = _scan(SourceSpec(kind="single"), shifts)
    broad = _scan(SourceSpec(kind="single", spectrum="blackbody", n_wavelengths=400), shifts)
    det1 = broad[:, 0]
    # Energy is conserved on both detectors.
    np.testing.assert_allclose(broad.sum(axis=1), mono.sum(axis=1), rtol=1e-9)
    # Monochromatic: full contrast everywhere; broadband: dark fringe at
    # ZPD only, about half far from it (small ripple from the sharp band
    # edges of the truncated black body).
    far = np.abs(shifts) > 2.5e-3
    assert np.ptp(mono[far, 0]) > 0.9
    assert det1.min() < 0.01 and np.ptp(det1[far]) < 0.1
    assert np.mean(det1[far]) == pytest.approx(0.5, abs=0.02)


def test_grid_sampling_recurs_after_one_over_step():
    spec = SourceSpec(kind="single", spectrum="blackbody", n_wavelengths=50,
                      sigma_min=5000, sigma_max=6000)
    period_mm = recurrence_opd_cm(5000, 6000, 50) * 10  # OPD 0.5 mm
    det1 = _scan(spec, [0.0, 0.1e-3, period_mm / 2])[:, 0]
    assert det1[1] > 0.05  # fringes lost off ZPD...
    # ...and back one period later (full contrast; the phase of the fringe
    # depends on σ_min/δσ).
    assert abs(det1[2] - 0.5) > 0.49


def test_layout_roundtrip_keeps_spectrum_and_color(tmp_path):
    layout = classic_michelson(source=SourceSpec(spectrum="blackbody", temperature=5778,
                                                 color="#ff8800"))
    path = tmp_path / "sun.json"
    layout.save_json(path)
    source = Layout.load_json(path).source
    assert (source.spectrum, source.temperature, source.color) == ("blackbody", 5778, "#ff8800")


# ----------------------------------------------------------------------
# Several sources
# ----------------------------------------------------------------------


def test_two_sources_add_in_intensity_and_keep_their_index():
    one = SourceSpec(kind="single")
    other = SourceSpec(kind="single", wavelength=532e-9, position=[-50.0, 1.0, 0.0])
    layout = classic_michelson()
    results = []
    for sources in ([one], [other], [one, other]):
        layout.sources = sources
        system = layout.build_system()
        rays = system.trace()
        results.append([d.intensity for d in system.detectors])
    # Mutually incoherent: intensities add.
    np.testing.assert_allclose(results[2], np.add(results[0], results[1]), atol=1e-12)
    assert {ray.source_index for ray in rays} == {0, 1}
    assert {ray.wavelength for ray in rays if ray.source_index == 1} == {532e-9}


def test_layout_with_several_sources_roundtrips_and_reads_old_files(tmp_path):
    layout = classic_michelson()
    layout.sources.append(SourceSpec(name="sun", spectrum="blackbody", color="#ffaa00"))
    path = tmp_path / "two.json"
    layout.save_json(path)
    loaded = Layout.load_json(path)
    assert [s.name for s in loaded.sources] == ["", "sun"]
    assert loaded.source_name(0) == "SRC" and loaded.source_name(1) == "sun"
    # Files with a single "source" entry still load.
    data = layout.to_dict()
    data["source"] = data.pop("sources")[1]
    assert Layout.from_dict(data).sources[0].name == "sun"


# ----------------------------------------------------------------------
# Fibre source
# ----------------------------------------------------------------------


def test_fiber_source_fills_beam_and_field():
    spec = SourceSpec(kind="fiber", core_diameter=200, na=0.22, collimator_f=15,
                      n_rays=4000, seed=1, polarized=False, position=[0, 0, 0],
                      direction=[1, 0, 0])
    source = spec.build()
    batch = source.emit()
    assert len(batch) == 2 * 4000 and len(np.unique(batch.sample)) == len(batch)
    radius = np.hypot(batch.origin[:, 1], batch.origin[:, 2])
    assert radius.max() <= source.beam_radius + 1e-9
    assert source.beam_radius == pytest.approx(15 * np.tan(np.arcsin(0.22)))
    angle = np.arccos(np.clip(batch.direction[:, 0], -1, 1))
    assert angle.max() == pytest.approx(0.1 / 15, rel=0.02)
    # Polarization stays transverse to each tilted ray.
    assert np.abs(np.einsum("ij,ij->i", batch.polarization, batch.direction)).max() < 1e-12
    assert batch.initial_intensity.sum() == pytest.approx(1.0)


def test_fiber_field_reduces_michelson_contrast_as_expected():
    # Michelson unbalanced by an OPD d: a plane wave at field angle θ sees
    # d·cos θ, so over a uniform disc of half-angle θ the fringes spread over
    # d·θ²/2 of OPD: contrast |sinc(σ d θ²/2)|.
    wavelength = 1e-6
    d_mm = 40.0  # OPD offset; σ·d·θ²/2 ≈ 0.89 → contrast ≈ 0.12
    theta = 0.1 / 15  # 200 µm core, f = 15 mm
    spec = SourceSpec(kind="fiber", wavelength=wavelength, n_rays=400, seed=2,
                      core_diameter=200, na=0.02, collimator_f=15, polarized=True)
    layout = classic_michelson(source=spec)
    mirror = layout.component("M2")
    x0 = mirror.position[0] + d_mm / 2
    steps = np.linspace(0, wavelength * 1e3, 13)[:-1]  # one fringe of OPD
    out = []
    for step in steps:
        mirror.position[0] = x0 + step / 2
        system = layout.build_system()
        system.trace()
        out.append(system.detector_by_name("DET1").intensity)
    out = np.array(out)
    contrast = np.ptp(out) / (out.max() + out.min())
    sigma_mm = 1 / (wavelength * 1e3)
    expected = abs(np.sinc(sigma_mm * d_mm * theta**2 / 2))
    assert expected < 0.2
    assert contrast == pytest.approx(expected, abs=0.05)
