# rays

Sequential-free, coherent 3D ray tracer for planar optics, built to model
Michelson interferometers (plate beam splitters, compensators, flat mirrors,
corner cubes, detectors). There are no curved surfaces or lenses yet.

Every ray carries a complex amplitude and an optical path length (OPL).
At each interface a ray is split into a reflected and a transmitted child,
so all the paths of an interferometer are followed. Detectors then sum the
fields of rays that come from the same source sample, which gives
interference.

The project ships a Tkinter editor (`editor/`) to build an optical layout
by hand, trace it and look at the result in three orthogonal views.

> This README describes the code as it is on branch `main`
> (commit `fd806ec`). See [Known issues](#known-issues) before relying on
> absolute phases or intensities.

## Running

There is no package to install: run everything from the `rays/` folder,
which must be on `sys.path`.

```bash
cd rays
python run.py          # opens the editor
```

Dependencies: `numpy`, `scipy`, `matplotlib`, `tkinter` (editor only),
`tqdm` (only for `OpticalSystem.trace(verbose=True)`), `pytest` (tests).

```bash
PYTHONPATH=. python -m pytest tests
```

## Layout

| Folder / file | Role |
| --- | --- |
| `geometry/` | `Transform` (position + rotation, local/world conversions), `Plane` (ray-plane intersection) |
| `materials/` | `Material` base, `ConstantIndex`, `SellmeierMaterial`, `BK7`, `FusedSilica`, `AIR` singleton |
| `optics/` | Optical elements, sources, detector, wavefront errors |
| `tracing/` | `Ray`, `RayBundle`, `Tracer` (nearest-intersection engine) |
| `system/` | `OpticalSystem`: holds elements, detectors and the source; runs the trace |
| `architectures/` | Scripted layouts: `ClassicMichelson`, `CornerCubeMichelson` |
| `plotting/views.py` | Matplotlib views of systems, rays, detector spots, histograms |
| `editor/` | Tkinter GUI, component registry, layout model (JSON save/load) |
| `config.py` | Numerical defaults, overridable from `~/.config/rays/editor.json` |
| `logger.py` | Debug logging hook (the editor plugs its console into it) |

## Physics model

- **Rays** (`tracing/ray.py`): origin, unit direction, wavelength, complex
  amplitude, geometric and optical length, current material and current
  volume. `ray.field = complex_amplitude * exp(i * 2π * OPL / λ)`.
- **Branches**: each child ray appends `.R` or `.T` to its parent's
  `branch_id` (for example `root.17.T.R.T`). The second token identifies the
  source sample, which is how detectors know which rays must interfere.
- **Interfaces** (`optics/base_optical_interface.py`): Snell refraction,
  specular reflection; amplitudes are multiplied by `sqrt(R)` (with a phase
  `phase_reflection`, π/2 by default) and `sqrt(T)`. A ray is stopped when
  `|amplitude|² < config.MIN_RELATIVE_INTENSITY` or when its generation
  reaches the interface's `max_generation_depth`.
- **Volumes** (`optics/optical_volume.py` and subclasses): a thick plate is
  two interfaces sharing a `parent_volume`. Rays inside a volume are killed
  when their next intersection lies outside it.
- **Tracer** (`tracing/tracer.py`): at every step, finds the nearest element
  hit by the ray among all elements (order independent), propagates the ray
  and calls `element.interact(ray)`, which returns the child rays.
- **Detector** (`optics/detector.py`): records each hit (local position,
  OPL, field) and stops the ray. `intensity` sums the fields per source
  sample, then sums `|E|²`; `power` is the incoherent sum; `visibility` is
  `Σ|ΣE| / ΣΣ|E|`.
- **Wavefront errors** (`optics/figure_error.py`,
  `optics/zernike_figure_error.py`): optional OPD maps attached to an
  element through `OpticalElement(wavefront_error=...)`;
  `OpticalSystem.run_monte_carlo` re-draws them between traces.

### Units

Positions and sizes are in millimetres (editor labels). Wavelengths are in
metres (`632.8e-9` by default; Sellmeier formulas convert to µm). See
known issue 1.

## Python API

```python
import editor  # must be imported first, see known issue 3

from scipy.spatial.transform import Rotation

from system.optical_system import OpticalSystem
from optics.bundle_source import CircularBundleSource
from optics.plate_beamsplitter import PlateBeamSplitter
from optics.mirror import Mirror
from optics.detector import Detector
from materials.bk7 import BK7

system = OpticalSystem()
system.set_source(CircularBundleSource(
    position=[-50, 0, 0], direction=[1, 0, 0],
    wavelength=632.8e-9, radius=2.0, n_rays=31,
))

bs = PlateBeamSplitter(
    name="BS", position=[0, 0, 0],
    rotation=Rotation.from_euler("y", 45, degrees=True),
    thickness=5, width=25, height=25, material=BK7(),
)
bs.add_to_system(system)          # volumes add their two interfaces

system.add_element(Mirror(name="M1", position=[50, 0, 0],
                          rotation=Rotation.from_euler("y", 90, degrees=True),
                          width=25, height=25))
system.add_element(Mirror(name="M2", position=[0, 0, 50],
                          width=25, height=25))
system.add_detector(Detector(name="DET", position=[0, 0, -50],
                             width=25, height=25))

rays = system.trace()
det = system.detector_by_name("DET")
print(det.intensity, det.power, det.visibility)
```

The easiest way to get a working layout is the editor model:

```python
from editor.model import OpticalArchitectureModel

model = OpticalArchitectureModel()          # classic Michelson
# or OpticalArchitectureModel.load_json("design.json")
system = model.build_system()
system.trace()
```

### Main classes

| Class | Module | Constructor | Notes |
| --- | --- | --- | --- |
| `OpticalSystem` | `system.optical_system` | `()` | `set_source`, `add_element`, `add_detector`, `trace(verbose=False)`, `report`, `total_intensity`, `total_power`, `detector_by_name`, `run_monte_carlo(n_iter, det1, det2)` |
| `Source` | `optics.source` | `position, direction, wavelength` | One ray, `branch_id="root"` |
| `CircularBundleSource` | `optics.bundle_source` | `position, direction, wavelength, radius, n_rays` | Amplitude `1/sqrt(n_rays)` per ray |
| `OpticalInterface` | `optics.optical_interface` | `material1, material2, R, T, phase_reflection, width, height, position, rotation, name` | Rectangular partially reflecting surface |
| `Mirror` | `optics.mirror` | as `OpticalInterface`, R=1, T=0 | |
| `BeamSplitter` | `optics.beamsplitter` | `R, T, width, height, ...` | Zero-thickness splitter |
| `CircularBeamSplitter` | `optics.circular_beamsplitter` | `R, T, diameter, ...` | |
| `Window` / `Compensator` | `optics.window` / `optics.compensator` | `name, position, rotation, thickness, width, height, material, front_R, front_T, back_R, back_T` | Thick plate |
| `PlateBeamSplitter` | `optics.plate_beamsplitter` | `name, position, rotation, thickness, width, height, material, wedge_angle_deg, R, T, back_R, back_T` | Thick plate, coated front face |
| `CircularPlateBeamSplitter` | `optics.circular_plate_beamsplitter` | same with `diameter` | |
| `CornerCube` | `optics.corner_cube` | `name, position, aperture, optical_axis` | Assembly of three mirrors; use `add_to_system` |
| `Detector` | `optics.detector` | `width, height, position, rotation, name` | |
| `ConstantIndex`, `SellmeierMaterial`, `BK7`, `FusedSilica`, `AIR` | `materials.*` | | `material.n(wavelength_m)` |

### Plotting

`plotting.views`: `plot_system(tracer, rays, view="xz")`,
`plot_system_3views(tracer, rays)`, `plot_ray`, `plot_overlay`,
`plot_detector_spots(xs, ys)`, `plot_opl_histogram`, `plot_phase_histogram`.
Views are `"xy"`, `"xz"`, `"yz"`.

## Editor

`python run.py` opens the editor. It reloads the last layout from
`~/.config/rays/editor.json`, which also stores window state and the
values of `config.py` changed from the configuration panel.

Components available in the editor are declared by one JSON file each in
`editor/component_definitions/` (`type`, `module`, `class`, `prefix`,
`color`, `add_mode`, `rotation_mode`, `constructor_map`, `defaults`,
`fields`). `editor/registry.py` loads them at import time.

Layouts are saved as JSON: a `source` (`SourceSpec`) and a list of
`components` (`ComponentSpec`).

## Configuration

`config.py` exposes, as module attributes:

| Name | Default | Meaning |
| --- | --- | --- |
| `MAX_RAY_GENERATION_DEPTH` | 1000 | Max splits per ray on an interface |
| `MAX_BS_RAY_GENERATION_DEPTH` | 10 | Same for zero-thickness beam splitters |
| `DEFAULT_R`, `DEFAULT_T` | 0.0, 1.0 | Default interface coefficients |
| `DEFAULT_BEAMSPLITTER_R`, `DEFAULT_BEAMSPLITTER_T` | 0.5, 0.5 | |
| `GEOMETRY_EPSILON` | 1e-6 | Offset applied after each interaction |
| `MIN_RELATIVE_INTENSITY` | 1e-3 | Rays below this intensity are stopped |
| `RAY_ALPHA`, `RAY_COLORMAP` | 0.1, `"plasma"` | Display only |

Values saved in `~/.config/rays/editor.json` override these defaults,
including when the physics is used from a script.

## Known issues

These were found while writing this README; none is fixed on `main` yet.

1. **Unit mismatch in phases.** OPL is in millimetres but `Ray.phase`
   divides it by the wavelength in metres, so phases are computed as if
   λ were 1000 times shorter. Interference patterns have the right shape but
   the wrong OPD scale.
2. **No interference with a single-ray `Source`.** Its rays are named
   `root.R...`/`root.T...`, so `Detector.hit_groups` puts each arm in its
   own group and `intensity` equals `power`. Bundles (`root.<i>...`) work.
3. **The physics cannot be imported on its own.** `optics/*` imports
   `config`, which imports `editor.settings`, which imports the whole
   editor, which imports `optics` again: `import optics.mirror` alone fails
   with a circular import. Importing `editor` first works around it.
4. **Intensity threshold is absolute.** The stop test compares
   `|amplitude|²` (not the intensity relative to the source ray) to
   `MIN_RELATIVE_INTENSITY`. With `CircularBundleSource`, each ray starts at
   `1/n_rays`, so with the default 1e-3 every ray is stopped at the first
   interface as soon as `n_rays > 1000`.
5. **Rays at `max_generation_depth` go through the element unchanged**
   instead of being stopped.
6. **`Tracer.trace` drops the remaining rays silently** when
   `max_interactions` is reached.
7. **Total internal reflection loses energy**: when refraction is
   impossible, only the `R` part is reflected.
8. Editor-only fields: `back_R`/`back_T` are validated in the editor but
   never passed to `PlateBeamSplitter`; `phase_reflection` is never passed.
9. `tests/test_editor_model.py::test_add_component_sets_expected_defaults`
   expects a detector rotated by -90° by default; the editor now uses 0°.
