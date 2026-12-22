<p align="center">
  <img src="art/banner.svg.png" alt="rays" width="100%">
</p>

**rays** is a coherent, non-sequential 3D ray tracer built to design
Michelson-type interferometers, with an interactive editor to draw the
instrument, trace it and look at it in 2D and 3D.

Every ray carries a complex amplitude, a polarization and an optical path
length. At each interface it splits into a reflected and a transmitted
child, so every path through the instrument is followed, and detectors add
the fields of the rays coming from the same source sample: the interference
comes out of the tracing. Plate beam splitters and compensators, flat and
curved mirrors, hollow and solid corner cubes, lenses, wave plates,
polarizing beam-splitter cubes, apertures and detectors are available, and
new components appear in the editor without any GUI code.

## The editor

![The rays editor](art/gui_screenshot.png)

```bash
rays                    # reopens the last layout
rays design.json        # or opens a layout file
```

The window has three areas:

* **The view, on the left.** The toolbar switches between the three
  projections **XY**, **XZ** and **YZ** and the **3D** view.
  * In 2D, click a component to select it, drag it to move it (positions
    snap to the millimetre) and shift-drag to rotate it about the axis
    normal to the view. Drag the gold star to move the source. Drag the
    empty background to pan, scroll to zoom.
  * In 3D (read only), drag to orbit, shift-drag or middle-drag to pan,
    scroll or right-drag to zoom, press `r` to reset the camera. A click on
    a component selects it and outlines it in orange.
  * Rays are coloured by their intensity relative to their source ray;
    dashed rays left the system, which shows leaks at a glance.
* **The panel, on the right.**
  * **Edit**: choose a component type and press **Add**, or select a
    component to edit its name, position, rotation and parameters (the
    form is generated from the component's constructor; materials come with
    their index). Press Return or **Apply** to rebuild the system;
    invalid values are refused and the previous ones restored. **Remove
    selected** deletes it.
  * **Trace** (toolbar): the source (single ray or bundle, position,
    direction, wavelength, bundle radius and number of rays, random seed,
    polarization) and the **Trace** button.
  * **Move** (toolbar): moves a component along an axis between two
    positions and plots the intensity of two detectors, e.g. the
    interferogram of a mirror scan.
  * **Config**: tracing settings (intensity threshold, depth limits...) and
    display settings (ray opacity and colour map), saved for next time.
* **The log, at the bottom**: detector intensities and powers after each
  trace, how the rays ended (detector, left the system, threshold...),
  errors. It can be hidden from the **View** menu.

The **File** menu creates a new layout (empty or from a preset), opens and
saves layouts as JSON (usual shortcuts). The **View** menu also chooses the
**Dark** or **Light** theme. The last layout, view, theme, window size and
settings are remembered in `~/.config/rays/editor.json`.

## Installation

```bash
pip install -e ".[gui,3d]"       # from the repository root: editor and 3D view
pip install -e ".[test]"         # tests
```

The editor needs PyQt6; the 3D view needs pyvista and pyvistaqt (the 3D
button is disabled without them). The physics (`rays.core`) only needs
numpy and scipy. Without installing, `python run.py` takes the same
arguments as `rays`.

## Command line

```bash
rays                          # editor on the last edited file
rays design.json              # editor on design.json (remembered for next time)
rays -p corner-cube           # start from a preset (classic, corner-cube, thesee, thesee-without-telescope)
rays lens.zmx                 # import a sequential Zemax file
rays -n                       # start from the default layout
rays design.json -v xy -t     # open in the xy view and trace at once (views: xy, xz, yz, 3d)
rays design.json -r 1000 -s 3 # bundle of 1000 rays, seed 3 (not saved unless you save)
rays design.json -w 1550      # wavelength in nm
rays design.json --report     # no window: trace and print the detector results
```

`--debug` prints the tracer's debug messages, `rays -h` lists everything.

## Code layout

The code is split in layers that only depend on the layers above them in
this list:

| Package | Role | Depends on |
| --- | --- | --- |
| `rays.core` | Physics: geometry, materials, components, tracing, layouts | numpy, scipy |
| `rays.viz` | Matplotlib drawings | `rays.core`, matplotlib |
| `rays.viz3d` | Read-only 3D view (optional) | `rays.core`, `rays.viz`, pyvista, pyvistaqt |
| `rays.gui` | Editor (PyQt6, dark or light theme) | `rays.core`, `rays.viz`, PyQt6 (`rays.viz3d` if installed) |

`rays.presets` holds ready-made layouts (classic and corner-cube Michelson,
THÉSÉE).

## Using rays from Python

Everything the editor does is available from scripts and notebooks:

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
* Every surface passes through the origin of its local frame (its vertex),
  with normal local `+z` there. A component is placed by a `position` and a scipy `Rotation`;
  layouts store rotations as extrinsic `"xyz"` Euler angles in degrees.
* A thick plate's `position` is the centre of its front face; the back face is
  `thickness` further along the front normal, optionally tilted by
  `wedge_angle_deg` about the local y axis.
* Radii of curvature (`Lens.radius1/radius2`, `CircularMirror.radius`,
  `CircularOpticalInterface.radius`): 0 is flat; the centre of curvature is
  at local `(0, 0, radius)`. For light travelling along local +z, a positive
  radius is convex and a negative one concave (usual lens convention:
  biconvex lens `radius1 > 0`, `radius2 < 0`; focusing mirror `radius < 0`).
* A corner cube (hollow or solid) looks along the local `+x` axis of its
  rotation; rolling the rotation about that axis rolls the cube (seen along
  the axis, one edge points to local +y by default, so that no edge lies in
  the horizontal plane of the beams). Its three
  back faces are the inner faces of one corner of a cube centred on
  `position`; the vertex is `√3/2 × mirror_size` further along the axis.
* Polarization angles are measured from horizontal (the xz plane) towards
  vertical (+y), in a right-handed basis (h, v, k) where k is the ray
  direction.

## Physics model

* **Rays**: a ray has an origin, a unit direction, a wavelength, a complex
  amplitude, a polarization (unit complex 3-vector transverse to the ray),
  geometric and optical lengths, a medium and possibly a thick element it
  is inside. Its electric field is
  `E = amplitude · exp(2iπ·OPL/λ) · polarization`. The engine
  stores rays as arrays in a `RayBatch` (one array per quantity, N rays);
  `system.trace()` returns the finished rays as a list of `Ray` objects
  (created on access; `rays.batch` has the same data as arrays).
* **Branches**: a source ray is called `root.<i>` (its sample index); each
  child appends `.R` or `.T`, e.g. `root.17.T.R.T`.
* **Interfaces** (`rays.core.optics.interfaces`): flat, spherical or
  conic surfaces with Snell refraction and specular reflection. A coating
  multiplies the s and p field components (relative to the plane of
  incidence) by `sqrt(Rs)·exp(i·φ)`, `sqrt(Rp)·exp(i·φ)` in reflection (φ =
  `phase_reflection`, π/2 by default) and `sqrt(Ts)`, `sqrt(Tp)` in
  transmission; most components have a non-polarizing coating
  (`Rs = Rp = R`, `Ts = Tp = T`), which only scales the amplitude. The
  reflected field is the mirror image `(I − 2nn)E` of the incoming one
  times these coefficients. On total internal reflection all the power is
  reflected, with the Fresnel phases of s and p (whatever the coating):
  this is what changes the polarization in a solid corner cube. Materials
  are compared by value, so separately created `BK7()` instances are the
  same medium.
* **Thick elements** (plates, lenses, cubes, solid corner cubes): faces
  sharing a volume. A ray inside the volume whose next hit lies outside it
  (through a side) is stopped.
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
  `termination_reason`. Rays that leave the system are drawn
  `ESCAPED_RAY_LENGTH` further (dashed), to make leaks visible; this does not
  change their path lengths.
* **Detector** (`rays.core.optics.detector`): records each hit as arrays
  (`samples`, `positions` in its frame, `opls`, `fields`; `hits` gives the
  same as a list of dicts, `field_vectors` the electric fields).
  `intensity = Σ_samples |Σ_hits E|²` with field vectors (coherent within a
  source sample, so that orthogonal polarizations do not interfere),
  `power = Σ|E|²` (incoherent), `visibility = Σ|ΣE| / ΣΣ|E|`, and
  `stokes()` the Stokes parameters in the detector's (x, y) frame.
* **Sources**: `Source` (one ray of intensity 1) and `CircularBundleSource`
  (`n_rays` parallel rays uniformly spread over a disc, total intensity 1;
  with a `seed`, every trace uses the same rays). Both are polarized
  (`polarization_deg`, `ellipticity_deg`: ±45 for circular light), or
  natural light with `polarized=False`: each ray is then emitted twice with
  orthogonal polarizations, as two mutually incoherent samples.
* **Wavefront errors**: `FigureError` (random piston) and
  `ZernikeFigureError` (low-order Zernike map), attached with
  `wavefront_error=`. The OPD at the hit point is added to the ray's OPL;
  `OpticalSystem.run_monte_carlo` draws a new error before each trace.

## Components

| Component | Parameters (besides `name`, `position`, `rotation`) |
| --- | --- |
| `Mirror` | `width`, `height`, `R` |
| `CircularMirror` | `diameter`, `radius` (curvature), `conic`, `hole_diameter`, `R` |
| `BeamSplitter` (thin) | `width`, `height`, `R`, `T` |
| `CircularBeamSplitter` (thin) | `diameter`, `R`, `T` |
| `OpticalInterface` | `width`, `height`, `material1`, `material2`, `R`, `T`, `phase_reflection` |
| `CircularOpticalInterface` | `diameter`, `radius` (curvature), `conic`, `material1`, `material2`, `R`, `T`, `phase_reflection` |
| `PlateBeamSplitter` | `thickness`, `width`, `height`, `material`, `wedge_angle_deg`, `R`, `T`, `back_R`, `back_T` |
| `CircularPlateBeamSplitter` | `thickness`, `diameter`, `material`, `wedge_angle_deg`, `R`, `T`, `back_R`, `back_T` |
| `Window`, `Compensator` | `thickness`, `width`, `height`, `material`, `front_R`, `front_T`, `back_R`, `back_T` |
| `CircularWindow` | `thickness`, `diameter`, `material`, `front_R`, `front_T`, `back_R`, `back_T` |
| `Lens` (singlet) | `radius1`, `radius2`, `conic1`, `conic2`, `thickness` (centre), `diameter`, `diameter2` (back, 0: same), `material`, `front_R`, `back_R` |
| `WavePlate` (thin linear retarder) | `diameter`, `retardance` (waves), `fast_axis_deg`, `design_wavelength_nm`, `R` |
| `PolarizingBeamSplitterCube` | `size`, `material`, `Rs`, `Ts`, `Rp`, `Tp`, `face_R` |
| `CornerCube` (hollow) | `aperture`, `R` |
| `SolidCornerCube` (glass, TIR) | `aperture`, `material`, `front_R` |
| `Aperture` (stop) | `diameter` (hole), `outer_diameter` |
| `Obscuration` (opaque disc) | `diameter` |
| `Detector` | `width`, `height` |

Notes on the optical parts:

* `Lens`: `position` is the front vertex, the axis is local +z;
  `lens.focal_length(wavelength)` gives the thick-lens focal length.
* `WavePlate`: infinitely thin; the slow-axis component is delayed by
  `retardance` waves at the design wavelength (scaled as 1/λ).
* `PolarizingBeamSplitterCube`: centred on `position`; light entering
  through the local -z face has its p part transmitted along +z and its s
  part reflected towards +x.
* `SolidCornerCube`: same placement as the hollow `CornerCube`, so one can
  be swapped for the other in a layout.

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
`rays.gui.labels` (units are guessed from the name:
`width`/`height`/`thickness`/`diameter`/`aperture` in mm, `*_deg` in
degrees).

## Zemax files

`rays.core.zemax` imports sequential `.zmx` files (also with `rays lens.zmx`
and **File > Load**):

```python
from rays.core.zemax import read_zmx

model = read_zmx("lens.zmx")
model.focal_length()             # paraxial, mm
layout = model.to_layout()       # editable layout, one source per field
```

It reads planes, spheres, conics, mirrors, cemented groups, coordinate
breaks, circular obscurations and stops. Everything else (aspheres, glasses
missing from `rays.core.materials.catalog`...) is refused with a message.
Coatings and tolerances are not read.

## THÉSÉE

`rays -p thesee`, or from Python:

```python
from rays.presets import thesee

layout = thesee(
    camera="hnu1024",              # or "ixon888", "spiomm1", "spiomm2", Camera(nx, ny, pixel_um)
    opd=0.0,                       # mm, at the field centre
    fields=[(0, 0), (3, 0)],       # stars, arcmin from the field centre
)
```

This is the OMM telescope, the SpIOMM collimator and two cameras from the
Zemax design, with the real folded interferometer in
between; `rays/presets/thesee.py` lists the source of every number. To scan
the OPD, move `MOVING` along z (OPD = 2 dz cos 8° at the field centre). The
Michelson is folded in the xz plane, the default view.

The Zemax files are **not distributed with rays**. Put `spiomm_final.zmx` and
`spiomm_fred_fit.zmx` in `~/.config/rays/zemax`, or set `RAYS_ZEMAX_DIR` to
their folder; without them the preset stops with a message and its tests are
skipped.

`rays -p thesee-without-telescope`, or `thesee(telescope=False)`, starts at the
telescope focus: each star is replaced by a `"cone"` source, a beam with the
telescope's aperture and central obscuration converging to the same point of
the focal surface. The aberrations of the telescope are not reproduced.

`version="fred_fit"` uses the second Zemax file (other distances around the
beam splitter).

Checks against Zemax (`tests/test_zemax.py`): focal length 7413.1 mm
(7413 mm in Lavigne 2004), image height within 2.5 µm of the Zemax one,
polychromatic spots within 6 % of the published radii.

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
| `ESCAPED_RAY_LENGTH` | 100 mm | How far rays leaving the system are drawn (display only) |
| `RAY_ALPHA` (display) | 0.1 | Ray opacity |
| `RAY_COLORMAP` (display) | `"plasma"` | Colormap of the relative intensity |

The editor saves these values (and its window state) in
`~/.config/rays/editor.json` and loads them at start-up; the core never
reads that file.

## Tests

```bash
python -m pytest
```

* `test_registry.py`: discovery, introspection, the core imports neither
  matplotlib nor Qt nor pyvista.
* `test_layout.py`: old and new layout files, round trips, validation.
* `test_physics.py`: interference of a single-ray Michelson, fringe period,
  large bundles, thresholds, total internal reflection, wavefront errors.
* `test_regression.py`: detector results of the presets and of the designs in
  `tests/data/` must not change. After an intended physics change, run
  `python tests/test_regression.py` to regenerate the reference.
* `test_zemax.py`: conics, Zemax import, SpIOMM against Zemax, THÉSÉE.
* `test_gui.py`: editor smoke tests, 3D picking and the IRFTS designs
  (skipped without PyQt6 or a display).
* `test_viz3d.py`: 3D meshes of every component type, off-screen render
  (skipped without pyvista).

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
