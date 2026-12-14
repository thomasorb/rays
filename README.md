# rays

Coherent, non-sequential 3D ray tracer for planar optics, built to model
Michelson-type interferometers: plate beam splitters, compensators, flat
mirrors, corner cubes, apertures and detectors. There are no curved surfaces
or lenses yet.

Every ray carries a complex amplitude and an optical path length (OPL). At
each interface it splits into a reflected and a transmitted child, so all the
paths through the instrument are followed. Detectors add the fields of rays
coming from the same source sample, which produces the interference.

The code is split in three layers that only depend on the layers above them
in this list:

| Package | Role | Depends on |
| --- | --- | --- |
| `rays.core` | Physics: geometry, materials, components, tracing, layouts | numpy, scipy |
| `rays.viz` | Matplotlib drawings | `rays.core`, matplotlib |
| `rays.gui` | Tkinter editor | `rays.core`, `rays.viz`, ttkbootstrap |

`rays.presets` holds ready-made layouts (classic and corner-cube Michelson).

## Installation and launch

```bash
pip install -e ".[gui,test]"     # from the repository root
rays                             # or: python -m rays
```

Without installing: `python run.py` takes the same arguments as `rays`, and
the tests run with `python -m pytest` (the test configuration adds `src/` to
the path).

### Command line

```bash
rays                          # editor on the last edited file
rays design.json              # editor on design.json (remembered for next time)
rays -p corner-cube           # start from a preset (classic, corner-cube)
rays -n                       # start from the default layout
rays design.json -v xy -t     # open in the xy view and trace at once
rays design.json -r 1000 -s 3 # bundle of 1000 rays, seed 3 (not saved unless you save)
rays design.json -w 1550      # wavelength in nm
rays design.json --report     # no window: trace and print the detector results
```

`--debug` prints the tracer's debug messages, `rays -h` lists everything.

## Quick start

```python
from scipy.spatial.transform import Rotation as R

from rays.core import (
    BK7, CircularBundleSource, Detector, Mirror, OpticalSystem, PlateBeamSplitter,
)
from rays.viz import plot_system

system = OpticalSystem()
system.set_source(CircularBundleSource(
    position=[-50, 0, 0], direction=[1, 0, 0],
    wavelength=632.8e-9, radius=2.0, n_rays=31, seed=0,
))
system.add(
    PlateBeamSplitter("BS", [0, 0, 0], R.from_euler("y", 135, degrees=True),
                      thickness=5, material=BK7()),
    Mirror("M1", [0, 0, 50]),
    Mirror("M2", [50, 0, 0], R.from_euler("y", -90, degrees=True)),
    Detector("DET1", [-50, 0, 0], R.from_euler("y", -90, degrees=True)),
    Detector("DET2", [0, 0, -50]),
)

rays = system.trace()
det = system.detector_by_name("DET2")
print(det.intensity, det.power, det.visibility)
plot_system(system, rays, view="xz")
```

Layouts (what the editor saves) can be used from scripts too:

```python
import numpy as np

from rays.core.layout import Layout
from rays.presets import classic_michelson

layout = classic_michelson()                  # or Layout.load_json("design.json")
system = layout.build_system()
system.trace()

# Interferogram: move M2 along x by ±2.5 wavelengths (positions in mm).
x0 = layout.component("M2").position[0]
scan = layout.scan("M2", axis=0, positions=x0 + np.linspace(-1.6e-3, 1.6e-3, 101),
                   detector_names=["DET1", "DET2"])
```

See `examples/` for two notebooks (mirror scan, corner-cube Michelson).

## Units and conventions

* **Lengths** (positions, sizes, OPL) are in **millimetres**.
* **Wavelengths** and **wavefront errors (OPD maps)** are in **metres**.
  `rays.core.units` converts between the two.
* Every surface lies in the plane `z = 0` of its local frame; its normal is
  local `+z`. A component is placed by a `position` and a scipy `Rotation`;
  layouts store rotations as extrinsic `"xyz"` Euler angles in degrees.
* A thick plate's `position` is the centre of its front face; the back face is
  `thickness` further along the front normal, optionally tilted by
  `wedge_angle_deg` about the local y axis.
* A corner cube's `position` is its vertex; it looks along the local `+x`
  axis of its rotation (the direction of the incoming beam).

## Physics model

* **Rays**: a ray has an origin, a unit direction, a wavelength, a complex
  amplitude, geometric and optical lengths, a medium and possibly a thick
  element it is inside. `field = amplitude · exp(2iπ·OPL/λ)`. The engine
  stores rays as arrays in a `RayBatch` (one array per quantity, N rays);
  `system.trace()` returns the finished rays as a list of `Ray` objects
  (created on access; `rays.batch` has the same data as arrays).
* **Branches**: a source ray is called `root.<i>` (its sample index); each
  child appends `.R` or `.T`, e.g. `root.17.T.R.T`.
* **Interfaces** (`rays.core.optics.interfaces`): Snell refraction and
  specular reflection; amplitudes are multiplied by `sqrt(R)·exp(i·φ)` (φ =
  `phase_reflection`, π/2 by default) and `sqrt(T)`. On total internal
  reflection the power that cannot be transmitted is reflected. Materials are
  compared by value, so separately created `BK7()` instances are the same
  medium.
* **Thick elements** (`rays.core.optics.volumes`): two interfaces sharing a
  volume. A ray inside the volume whose next hit lies outside it (through a
  side) is stopped.
* **Tracer** (`rays.core.tracing.Tracer`): advances all live rays together,
  one generation per step. At each step it computes the distance from every
  ray to every surface (one numpy call per surface), moves each ray to its
  nearest surface (order independent), and lets each surface turn the rays
  that hit it into children. After an interaction a ray steps
  `GEOMETRY_EPSILON` off the surface; that step is counted in its path
  lengths. The tree of all rays is kept in a `TraceHistory`, from which
  `ray.path` and `ray.branch_id` are rebuilt.
* **Stopping rules**: a ray stops at a detector or an aperture stop, when it
  leaves the system, when its intensity *relative to its source ray* drops
  below `MIN_RELATIVE_INTENSITY`, after `MAX_RAY_GENERATION_DEPTH` splits,
  when the source ray reaches `MAX_INTERACTIONS_PER_RAY` interactions, or
  when components overlap so that the ray's medium is on neither side of the
  surface it reaches. Every finished ray is returned with its
  `termination_reason`.
* **Detector** (`rays.core.optics.detector`): records each hit as arrays
  (`samples`, `positions` in its frame, `opls`, `fields`; `hits` gives the
  same as a list of dicts). `intensity = Σ_samples |Σ_hits E|²` (coherent within
  a source sample), `power = Σ|E|²` (incoherent), `visibility =
  Σ|ΣE| / ΣΣ|E|`.
* **Sources**: `Source` (one ray of intensity 1) and `CircularBundleSource`
  (`n_rays` parallel rays uniformly spread over a disc, total intensity 1;
  with a `seed`, every trace uses the same rays).
* **Wavefront errors**: `FigureError` (random piston) and
  `ZernikeFigureError` (low-order Zernike map), attached with
  `wavefront_error=`. The OPD at the hit point is added to the ray's OPL;
  `OpticalSystem.run_monte_carlo` draws a new error before each trace.

## Components

| Component | Parameters (besides `name`, `position`, `rotation`) |
| --- | --- |
| `Mirror` | `width`, `height` |
| `BeamSplitter` (thin) | `width`, `height`, `R`, `T` |
| `CircularBeamSplitter` (thin) | `diameter`, `R`, `T` |
| `OpticalInterface` | `width`, `height`, `material1`, `material2`, `R`, `T`, `phase_reflection` |
| `CircularOpticalInterface` | `diameter`, `material1`, `material2`, `R`, `T`, `phase_reflection` |
| `PlateBeamSplitter` | `thickness`, `width`, `height`, `material`, `wedge_angle_deg`, `R`, `T`, `back_R`, `back_T` |
| `CircularPlateBeamSplitter` | `thickness`, `diameter`, `material`, `wedge_angle_deg`, `R`, `T`, `back_R`, `back_T` |
| `Window`, `Compensator` | `thickness`, `width`, `height`, `material`, `front_R`, `front_T`, `back_R`, `back_T` |
| `CornerCube` | `aperture` |
| `Aperture` (stop) | `diameter` (hole), `outer_diameter` |
| `Detector` | `width`, `height` |

This table is just the constructor signatures: `rays.core.describe(cls)`
returns the same information, and the editor builds its panels from it.

### Adding a component

Write a class deriving from `Component` (usually through one of the
existing bases) in any module of `src/rays/core/optics/`. That is all: it is
registered automatically, appears in the editor's "Add" list, gets a
parameter panel, is drawn, can be picked, and is saved in layouts.

```python
# src/rays/core/optics/lossy_mirror.py
from ..geometry import RectangularAperture
from ..materials import AIR
from .interfaces import DEFAULT_PHASE_REFLECTION, Interface


class LossyMirror(Interface):
    """Rectangular mirror that reflects only a fraction R of the light."""

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        width: float = 25.0,
        height: float = 25.0,
        R: float = 0.9,
    ):
        super().__init__(name, position, rotation)
        self.width, self.height = float(width), float(height)
        self.aperture = RectangularAperture(self.width, self.height)
        self._init_interface(AIR, AIR, R, 0.0, DEFAULT_PHASE_REFLECTION)
```

The contract (see `rays.core.components`):

1. The constructor takes `name`, `position`, `rotation`, then keyword
   parameters with a **type annotation** (`float`, `int`, `bool`, `str` or
   `Material`) and a **default**. Only those parameters are shown in the
   editor; others (e.g. `wavefront_error`) stay available from Python.
2. Each parameter is stored on `self` under the same name.
3. Invalid values raise `ValueError` in the constructor (the editor shows
   the message).
4. The component implements `add_to_system(system)` (single surfaces inherit
   it) and `outlines()` (surfaces inherit it from their aperture).
5. Only a new *kind* of surface needs its own `interact(rays)`. It receives
   the `RayBatch` of rays that hit it, returns their children (built with
   `rays.spawn(...)`, possibly an empty batch) and stops the rays that end
   there with `rays.stop(mask, reason)`. See `Interface.interact` and
   `Detector.interact`. Everything works on arrays: no loop over rays.
6. An intermediate base class that should not be offered in the editor is
   declared with `class MyBase(Component, abstract=True)`.

Optional display hints live in `rays.viz.style.COMPONENT_COLORS` (a stable
colour is chosen otherwise) and parameter labels in
`rays.gui.component_panel` (units are guessed from the name:
`width`/`height`/`thickness`/`diameter`/`aperture` in mm, `*_deg` in
degrees).

## Layout files

`Layout.save_json` writes:

```json
{
  "format": 2,
  "source": {"kind": "bundle", "position": [-50, 0, 0], "direction": [1, 0, 0],
             "wavelength": 6.328e-07, "radius": 2.0, "n_rays": 31, "seed": 0},
  "components": [
    {"type": "Mirror", "name": "M1", "position": [0, 0, 50],
     "rotation_deg": [0, 0, 0], "params": {"width": 25.0, "height": 25.0}}
  ]
}
```

Materials are written as `{"name": "BK7", "n": 1.5168}`; `n` only matters
for `"Custom"`. Files saved by the previous editor (flat records, no
`"format"` key) are converted when loaded (`rays.core.legacy`), keeping only
the fields that version actually used. Saving them again writes format 2,
which the previous version cannot read.

## Configuration

`rays.core.config.config` holds the tracing settings, `rays.viz.style.style`
the display ones. Both are in-memory objects:

```python
from rays.core.config import config
config.update(MIN_RELATIVE_INTENSITY=1e-4)
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `MAX_RAY_GENERATION_DEPTH` | 1000 | Splits along one branch before the ray is stopped |
| `MAX_INTERACTIONS_PER_RAY` | 1000 | Interactions traced per source ray (all descendants) |
| `GEOMETRY_EPSILON` | 1e-6 mm | Step off a surface after an interaction; inside-volume tolerance |
| `MIN_RELATIVE_INTENSITY` | 1e-3 | Rays fainter than this fraction of their source ray are stopped |
| `RAY_ALPHA` (display) | 0.1 | Ray opacity |
| `RAY_COLORMAP` (display) | `"plasma"` | Colormap of the relative intensity |

The editor saves these values (and its window state) in
`~/.config/rays/editor.json` and loads them at start-up; the core never
reads that file.

## Editor

* **File**: new, new from preset, open, save, save as. The last layout is
  reopened at start-up.
* **Canvas**: click a component to select it, drag to move it,
  shift-drag to rotate it about the axis normal to the view; drag the empty
  background to pan, scroll to zoom; drag the source star to move it.
* **Component panel**: generated from the component's parameters.
* **Trace panel**: source settings (single ray or bundle, random seed; leave
  the seed empty for new rays at each trace) and the Trace button. The debug
  console reports detector intensities and how rays ended.
* **Move scan**: moves one component along an axis and plots two detector
  intensities.
* **Config tab**: tracing and display settings.

## Tests

```bash
python -m pytest
```

* `test_registry.py`: discovery, introspection, the core imports neither
  matplotlib nor tkinter.
* `test_layout.py`: old and new layout files, round trips, validation.
* `test_physics.py`: interference of a single-ray Michelson, fringe period,
  large bundles, thresholds, total internal reflection, wavefront errors.
* `test_regression.py`: detector results of the presets and of the designs in
  `tests/data/` must not change. After an intended physics change, run
  `python tests/test_regression.py` to regenerate the reference.
* `test_gui.py`: editor smoke test in a hidden window (skipped without a
  display).

## Changes from the first version

Results of the old version are reproduced exactly when the old behaviours
listed below are emulated (checked on the presets and the four designs in
`tests/data/`).

Speed: the engine now traces all rays together with numpy (one step per
generation) and uses cached rotation matrices instead of scipy rotations.
A 1000-ray bundle through the classic Michelson takes about 25 ms instead of
4.8 s with the ray-by-ray engine (and about 5 times more in the first
version); 100 000 rays take about 1.4 s. The editor draws all rays as a single collection (about 10 times faster).

Physics fixes:

1. Phases used OPL in mm divided by a wavelength in m: phases were computed
   for a wavelength 1000 times too short. A compensated Michelson at zero
   OPD now gives exactly 0 and 1 on its two outputs.
2. A single-ray `Source` never interfered (its two arms ended up in
   different detector groups).
3. The intensity threshold was absolute: with the default 1e-3, bundles of
   more than 1000 rays were stopped at the first surface. It is now relative
   to the source ray.
4. Rays that reached the generation limit went through the surface
   unchanged; they are now stopped.
5. Rays still in flight when the interaction limit was reached disappeared;
   they are now returned, stopped.
6. Total internal reflection lost the power that could not be transmitted.
7. Wavefront errors were never applied (`run_monte_carlo` had no effect).
8. The offset applied after each interaction was not counted in the OPL
   (about 1 nm per surface).
9. Materials were compared by identity: a ray in one `BK7()` could not
   leave through an interface built with another `BK7()` instance.

Other fixes: `OpticalInterface` could not be built from the editor
(materials were passed as text); shift-drag rotation crashed (missing
import); bundles were drawn at random at every trace, which made move scans
noisy (sources now have a seed).
