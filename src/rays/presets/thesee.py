"""
THÉSÉE / SpIOMM: imaging Fourier transform spectrometer of the OMM 1.6 m
telescope.

The telescope, the collimator and the camera lenses come from the Zemax
design of SpIOMM, which describes one unfolded arm:
the interferometer is a pair of tilted plates crossed twice, without beam
splitter nor mirrors. This preset replaces it by the real, folded Michelson
with its two arms and its two output ports. Every distance along the chief
ray (collimator to beam splitter, plates to mirror, plates to camera) is the
Zemax one.

The Zemax files are not distributed with rays. They are read from the folder
``$RAYS_ZEMAX_DIR`` (default ``~/.config/rays/zemax``), see :data:`VERSIONS`.

``telescope=False`` leaves the telescope out: each star becomes an equivalent
source just before the telescope focus, a cone of rays (with its central
obscuration) converging to the point where the telescope would focus it. The
positions, directions and apertures of the cones are measured by tracing the
telescope; its aberrations are not reproduced.

What the Zemax file does not give comes from F. Grandmont's thesis (2005,
Université Laval, chapter 4): off-axis angle 8° (figure 4.51), beam
splitter and compensator Ø100 mm (table 4.1), interferometer mirrors
Ø76.2 mm.

Geometry (world frame; the coating is crossed by the chief ray at the origin)::

    xz plane:  the Michelson is folded in this plane (the default view); the
               beam splitter normal is 30° from z, towards +x.
    yz plane:  telescope beam travels towards +z, 8° off the interferometer
               axis z; output port 1 comes back towards -z, on the other side.

    MOVING   transmitted arm, normal along z: moving it by dz changes the
             OPD by 2 dz cos(8°) for the field centre
    FIXED    reflected arm
    port 1   back on the telescope side (two reflections, or two
             transmissions, on the coating); port 2: the other output

The plates are centred between the two passes of the on-axis beam. The
lenses cover a circular field of 12' diameter: beyond it (corners of the
SpIOMM cameras) rays pass beside the lenses, as there are no lens barrels.

Not modelled: the folding mirror of port 2 (no effect on the images), the
real coatings (R = T = 0.5, perfect AR), the metrology.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.layout import ComponentSpec, Layout, SourceSpec
from ..core.materials import material_from_name
from ..core.tracing import RayBatch
from ..core.zemax import IDENTITY, Frame, ZemaxModel, read_zmx, surface_glass

#: Zemax files. "final": the published design (Lavigne 2004, table 3.7).
#: "fred_fit": same lenses, other distances around the interferometer.
VERSIONS = {"final": "spiomm_final.zmx", "fred_fit": "spiomm_fred_fit.zmx"}

# Surface numbers in these files.
TELESCOPE_END = 5  # focal plane of the telescope
COLLIMATOR_END = 11  # last surface before the interferometer
PLATES = (13, 14, 15, 16)  # faces of the two plates, first pass
MIRROR = 18
PLATES_BACK = (20, 21, 22, 23)  # second pass (unfolded)
CAMERA_START = 26  # first lens surface of the camera

BEAM_SPLITTER_ANGLE = 30.0  # deg, between its normal and the mirror normals
PLATE_DIAMETER = 100.0
MIRROR_DIAMETER = 76.2


@dataclass(frozen=True)
class Camera:
    """Detector format: pixels along x and y, pixel size in µm."""

    nx: int
    ny: int
    pixel_um: float

    @property
    def size(self) -> tuple[float, float]:
        """Width and height in mm."""
        return self.nx * self.pixel_um * 1e-3, self.ny * self.pixel_um * 1e-3


CAMERAS = {
    "hnu1024": Camera(1024, 1024, 13.0),  # Nüvü HNü 1024 (THÉSÉE)
    "ixon888": Camera(1024, 1024, 13.0),  # Andor iXon (prototype)
    "spiomm1": Camera(1340, 1300, 20.0),  # SpIOMM camera 1
    "spiomm2": Camera(2047, 2047, 15.0),  # SpIOMM camera 2
}


def zemax_folder() -> Path:
    """Folder of the Zemax files (they are not part of rays)."""
    return Path(os.environ.get("RAYS_ZEMAX_DIR") or Path.home() / ".config" / "rays" / "zemax")


def zemax_model(version: str = "final") -> ZemaxModel:
    """The unfolded Zemax design (see :data:`VERSIONS`)."""
    if version not in VERSIONS:
        raise ValueError(f"Unknown version {version!r}; expected {list(VERSIONS)}")
    path = zemax_folder() / VERSIONS[version]
    if not path.exists():
        raise FileNotFoundError(
            f"THÉSÉE needs the Zemax file {path}, which is not distributed with rays. "
            "Put it there, or set RAYS_ZEMAX_DIR to its folder."
        )
    return read_zmx(path)


def _unit(vector) -> np.ndarray:
    return np.asarray(vector, dtype=float) / np.linalg.norm(vector)


def _mirrored(vector, normal) -> np.ndarray:
    return vector - 2 * (vector @ normal) * normal


def _frame(origin, z_axis, x_axis=None) -> Frame:
    """Frame at ``origin`` with the given z axis; x axis in the yz plane (towards -y) by default."""
    z = _unit(z_axis)
    x = _unit(np.cross([1.0, 0.0, 0.0], z) if x_axis is None else x_axis)
    return Frame(np.asarray(origin, dtype=float), np.column_stack([x, np.cross(z, x), z]))


def _plate_step(direction, normal, thickness, n: float) -> np.ndarray:
    """Displacement of a ray across a layer of index ``n`` in air."""
    normal = normal * np.sign(direction @ normal)
    cos_i = direction @ normal
    cos_t = np.sqrt(1 - (1 - cos_i**2) / n**2)
    inside = direction / n + (cos_t - cos_i / n) * normal
    return inside * thickness / cos_t


def _chief_air_paths(model: ZemaxModel) -> tuple[float, float, float]:
    """
    Air distances along the chief ray of the Zemax model: collimator to
    first plate, last plate to mirror, plates (after the mirror) to camera.
    """
    frames = model.frames()
    k = np.array([0.0, 0.0, 1.0])
    point = frames[COLLIMATOR_END].origin.copy()
    distances = {}
    for number in (*PLATES, MIRROR, *PLATES_BACK, CAMERA_START):
        frame, normal = frames[number], frames[number].matrix[:, 2]
        before = model.surfaces[number - 1]
        if before.is_glass:
            n = material_from_name(surface_glass(before)).n(model.primary_wavelength)
            point = point + _plate_step(k, normal, before.thickness, n)
        else:
            step = ((frame.origin - point) @ normal) / (k @ normal)
            point = point + step * k
            distances[number] = step
    return distances[PLATES[0]], distances[MIRROR], distances[CAMERA_START]


def thesee(
    camera: str | Camera = "hnu1024",
    version: str = "final",
    opd: float = 0.0,
    ports: int = 2,
    off_axis_deg: float = 8.0,
    defocus: float = 0.0,
    fields=((0.0, 0.0),),
    wavelength: float = 650e-9,
    n_rays: int = 200,
    telescope: bool = True,
) -> Layout:
    """
    THÉSÉE on the OMM telescope, as an editable layout.

    ``telescope=False``: only the instrument, lit at the telescope focus by
    one equivalent ``"cone"`` source per star.

    ``camera``: a name of :data:`CAMERAS` or a :class:`Camera`; ``ports``: 1
    or 2 cameras; ``opd``: optical path difference (mm) at the field centre;
    ``defocus``: shift of the detectors away from the camera lenses (mm);
    ``fields``: stars, as (x, y) angles on the sky in arcmin from the field
    centre, one source each.
    """
    model = zemax_model(version)
    if isinstance(camera, str):
        if camera not in CAMERAS:
            raise ValueError(f"Unknown camera {camera!r}; expected {list(CAMERAS)}")
        camera = CAMERAS[camera]
    if ports not in (1, 2):
        raise ValueError("ports must be 1 or 2.")

    # Directions.
    theta, tilt = np.radians(off_axis_deg), np.radians(BEAM_SPLITTER_ANGLE)
    axis = np.array([0.0, 0.0, 1.0])  # interferometer axis, moving mirror normal
    beam = np.array([0.0, -np.sin(theta), np.cos(theta)])
    normal = np.array([np.sin(tilt), 0.0, np.cos(tilt)])  # beam splitter
    port1 = _mirrored(beam, axis)
    port2 = _mirrored(port1, normal)

    plate, gap = model.surfaces[PLATES[0]], model.surfaces[PLATES[1]].thickness
    second_plate = model.surfaces[PLATES[2]]
    glass = surface_glass(plate)
    n = material_from_name(glass).n(model.primary_wavelength)
    to_plate, to_mirror, to_camera = _chief_air_paths(model)
    cross_first = _plate_step(beam, normal, plate.thickness, n)
    cross_gap = _plate_step(beam, normal, gap, 1.0)
    cross_second = _plate_step(beam, normal, second_plate.thickness, n)

    # The chief ray crosses the coating at the origin. In the reflected arm
    # everything is the mirror image, through the coating, of the transmitted
    # arm without the gap: equal path lengths for every ray when opd = 0.
    entrance = -cross_first
    moving = cross_gap + cross_second + to_mirror * beam
    fixed = _mirrored(moving, normal)
    back_at_plates = moving + to_mirror * port1
    at_coating = (
        back_at_plates + _plate_step(port1, normal, second_plate.thickness, n)
        + _plate_step(port1, normal, gap, 1.0)
    )
    # The beam crosses the plates twice, at two places: centre them in between.
    centre = at_coating / 2
    moving = moving + axis * opd / (2 * np.cos(theta))

    specs = []

    # Telescope and collimator, along the beam.
    start = entrance - beam * (to_plate + model.frames()[COLLIMATOR_END].origin[2])
    front = _frame(start, beam)
    if telescope:
        specs += model.components(1, COLLIMATOR_END, front)
    else:
        collimator = TELESCOPE_END + 1
        specs += model.components(
            collimator, COLLIMATOR_END, model.frames(1, COLLIMATOR_END, front)[collimator]
        )

    # Interferometer. The coated (front) face of the beam splitter is on the
    # compensator side, so that both arms cross the same glass.
    material = {"name": glass, "n": float(n)}
    specs.append(ComponentSpec(
        "CircularPlateBeamSplitter", "BS", centre.tolist(),
        _frame([0, 0, 0], -normal).rotation_deg(),
        dict(thickness=plate.thickness, diameter=PLATE_DIAMETER, material=material, R=0.5, T=0.5),
    ))
    specs.append(ComponentSpec(
        "CircularWindow", "COMP", (centre + gap * normal).tolist(), _frame([0, 0, 0], normal).rotation_deg(),
        dict(thickness=second_plate.thickness, diameter=PLATE_DIAMETER, material=material),
    ))
    for name, position, direction in (
        ("MOVING", moving, axis), ("FIXED", fixed, _mirrored(axis, normal)),
    ):
        specs.append(ComponentSpec(
            "CircularMirror", name, position.tolist(), _frame(position, direction).rotation_deg(),
            dict(diameter=MIRROR_DIAMETER),
        ))

    # Cameras, centred on the chief ray of each port. Port 2 has its x axis
    # mirrored by the coating, so that x and y stay aligned with the field.
    exits = [
        (port1, at_coating + _plate_step(port1, normal, plate.thickness, n)),
        (port2, at_coating + _plate_step(port2, normal, gap, 1.0)
         + _plate_step(port2, normal, second_plate.thickness, n)),
    ]
    width, height = camera.size
    x_axes = [_frame([0, 0, 0], port1).matrix[:, 0]]
    x_axes.append(_mirrored(x_axes[0], normal))
    for index, (direction, exit_point) in enumerate(exits[:ports], start=1):
        frame = _frame(exit_point + to_camera * direction, direction, x_axes[index - 1])
        lenses = model.components(CAMERA_START, None, frame, prefix=f"P{index}_")
        detector = lenses[-1]
        detector.name = f"CAM{index}"
        detector.position = (np.array(detector.position) + defocus * direction).tolist()
        detector.params.update(width=width, height=height)
        specs += lenses

    star = _star if telescope else _focused_star
    return Layout(specs, sources=[star(model, front, xy, wavelength, n_rays) for xy in fields])


def thesee_without_telescope(**options) -> Layout:
    """:func:`thesee` lit by the equivalent source at the telescope focus."""
    return thesee(telescope=False, **options)


def _star(model, front: Frame, arcmin_xy, wavelength, n_rays) -> SourceSpec:
    """Star at ``arcmin_xy`` from the axis, in the telescope frame ``front``."""
    x, y = arcmin_xy
    source = model.source((x / 60, y / 60), n_rays, name=f"star {x:g}',{y:g}'")
    source.position = (front.origin + front.matrix @ np.array(source.position)).tolist()
    source.direction = (front.matrix @ np.array(source.direction)).tolist()
    source.wavelength = wavelength
    return source


#: Distance between an equivalent source and the telescope focus (mm).
CONE_LENGTH = 100.0


class _Rays:
    """Source of given parallel rays."""

    def __init__(self, origins, direction, wavelength):
        self.batch = RayBatch(origins, direction, wavelength)

    def emit(self):
        return self.batch


def _focused_star(model, front: Frame, arcmin_xy, wavelength, n_rays) -> SourceSpec:
    """The beam of :func:`_star` as the telescope sends it into the instrument."""
    star = _star(model, IDENTITY, arcmin_xy, wavelength, n_rays)
    telescope = Layout(model.components(1, TELESCOPE_END)).build_system()

    def after_telescope(pupil):
        """Last segment (origin, direction) of the rays at these (x, y) pupil points."""
        origins = np.array(star.position) + np.c_[pupil, np.zeros(len(pupil))] * star.radius
        telescope.sources = [_Rays(origins, star.direction, wavelength)]
        rays = [r for r in telescope.trace() if not r.termination_reason.startswith("blocked")]
        return np.array([r.path[-2] for r in rays]), np.array([r.direction for r in rays])

    # Obscuration: smallest pupil radius that goes through, on a diameter
    # orthogonal to the field angle.
    heights = np.linspace(0, 1, 2001)[:-1]
    angle = np.arctan2(arcmin_xy[1], arcmin_xy[0]) + np.pi / 2
    passing = len(after_telescope(heights[:, None] * [np.cos(angle), np.sin(angle)])[0])
    obscuration = float(heights[len(heights) - passing])

    # Best focus: point nearest to rays spread evenly over the open pupil.
    turns = np.arange(24) * np.pi / 12
    radii = np.sqrt(np.linspace(obscuration**2, 1, 9)[1:-1])
    pupil = np.array([(r * np.cos(a), r * np.sin(a)) for r in radii for a in turns])
    origins, directions = after_telescope(pupil)
    projectors = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    focus = np.linalg.solve(projectors.sum(axis=0), np.einsum("nij,nj->i", projectors, origins))

    # Cone around the mean of the marginal rays.
    _, edge = after_telescope(np.c_[np.cos(turns), np.sin(turns)] * (1 - 1e-6))
    direction = _unit(edge.mean(axis=0))
    slope = np.tan(np.arccos(edge @ direction)).mean()
    return SourceSpec(
        kind="cone", name=star.name,
        position=(front.origin + front.matrix @ (focus - CONE_LENGTH * direction)).tolist(),
        direction=(front.matrix @ direction).tolist(),
        radius=float(CONE_LENGTH * slope), focus_distance=CONE_LENGTH, obscuration=obscuration,
        wavelength=wavelength, n_rays=n_rays, polarized=False,
    )
