"""
Import of sequential Zemax lens files (``.zmx``, text format).

:func:`read_zmx` parses the file into a :class:`ZemaxModel`: surfaces,
fields, wavelengths and entrance pupil, exactly as written. The model then
converts to rays components, which are traced non-sequentially::

    model = read_zmx("lens.zmx")
    layout = model.to_layout()          # one source per field
    specs = model.components(6, 11)     # only surfaces 6 to 11

Supported: STANDARD surfaces (planes, spheres, conics), mirrors, glasses of
the rays catalogue, cemented groups, coordinate breaks, circular
obscurations and stops. Anything else (aspheres, gratings, unknown
glasses...) raises :class:`ZemaxImportError` rather than being approximated.
Coatings, tolerances, solves and the merit function are not read.

What a sequential file does not say has to be guessed: a mirror crossed
later by the beam (Cassegrain primary) gets a central hole, slightly larger
than the beam there.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .layout import ComponentSpec, Layout, SourceSpec, rotation_to_degrees
from .materials import material_from_name
from .materials.catalog import NAMED_MATERIALS

#: Zemax glass names -> rays material names (others are looked up as is).
#: N-FK51 was replaced by N-FK51A in the Schott catalogue, with the same nd
#: and Vd (1.48656, 84.47).
GLASS_NAMES = {
    "BK7": "BK7",
    "N-BK7": "BK7",
    "F_SILICA": "FusedSilica",
    "SILICA": "FusedSilica",
    "CAF2": "CaF2",
    "N-FK51": "N-FK51A",
}

#: Margin on the semi-diameters computed by Zemax (not entered by the
#: designer): Zemax does not clip rays there.
AUTO_DIAMETER_MARGIN = 1.05


class ZemaxImportError(ValueError):
    """The file uses something the importer does not handle."""


@dataclass
class ZemaxSurface:
    number: int
    type: str = "STANDARD"
    comment: str = ""
    curvature: float = 0.0
    conic: float = 0.0
    thickness: float = 0.0
    glass: str = ""
    semi_diameter: float = 0.0
    #: True when the semi-diameter was entered by the designer.
    fixed_diameter: bool = False
    #: Inner and outer radius of a circular obscuration, or None.
    obscuration: tuple[float, float] | None = None
    is_stop: bool = False
    parameters: dict[int, float] = field(default_factory=dict)

    @property
    def radius(self) -> float:
        """Radius of curvature (0: flat, the rays convention)."""
        return 0.0 if self.curvature == 0 else 1.0 / self.curvature

    @property
    def is_mirror(self) -> bool:
        return self.glass == "MIRROR"

    @property
    def is_glass(self) -> bool:
        return bool(self.glass) and not self.is_mirror

    @property
    def diameter(self) -> float:
        return 2 * self.semi_diameter * (1.0 if self.fixed_diameter else AUTO_DIAMETER_MARGIN)


@dataclass(frozen=True)
class Frame:
    """Pose of a surface: vertex and rotation matrix (local -> world)."""

    origin: np.ndarray
    matrix: np.ndarray

    def shifted(self, dx=0.0, dy=0.0, dz=0.0) -> "Frame":
        return Frame(self.origin + self.matrix @ np.array([dx, dy, dz]), self.matrix)

    def turned(self, sequence: str, angles) -> "Frame":
        return Frame(
            self.origin,
            self.matrix @ Rotation.from_euler(sequence, angles, degrees=True).as_matrix(),
        )

    def rotation_deg(self, reverse: bool = False) -> list[float]:
        """Component rotation; ``reverse``: local +z turned backwards."""
        rotation = Rotation.from_matrix(self.matrix)
        if reverse:
            rotation = rotation * Rotation.from_euler("x", 180, degrees=True)
        return rotation_to_degrees(rotation)


IDENTITY = Frame(np.zeros(3), np.eye(3))


class ZemaxModel:
    def __init__(self, surfaces, name="", fields=((0.0, 0.0),), wavelengths_um=(0.55,),
                 primary_wavelength=0, pupil_position=0.0, pupil_diameter=0.0):
        self.surfaces: list[ZemaxSurface] = surfaces
        self.name = name
        #: Field angles (x, y) in degrees.
        self.fields = list(fields)
        self.wavelengths = [w * 1e-6 for w in wavelengths_um]
        self.primary_wavelength = self.wavelengths[primary_wavelength]
        #: Entrance pupil: distance after surface 1, and diameter (mm).
        self.pupil_position = pupil_position
        self.pupil_diameter = pupil_diameter

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def frames(self, first: int = 1, last: int | None = None,
               start: Frame = IDENTITY) -> dict[int, Frame]:
        """Pose of surfaces ``first`` to ``last``, surface ``first`` being at
        ``start`` (before its own tilt, if it is a coordinate break)."""
        last = len(self.surfaces) - 1 if last is None else last
        frames, frame = {}, start
        for surface in self.surfaces[first:last + 1]:
            if surface.type == "COORDBRK":
                dx, dy, rx, ry, rz, order = (surface.parameters.get(i, 0.0) for i in range(1, 7))
                if order == 0:
                    frame = frame.shifted(dx, dy).turned("XYZ", [rx, ry, rz])
                else:
                    frame = frame.turned("ZYX", [rz, ry, rx]).shifted(dx, dy)
            frames[surface.number] = frame
            if np.isfinite(surface.thickness):
                frame = frame.shifted(dz=surface.thickness)
        return frames

    def focal_length(self, first: int = 1, last: int | None = None,
                     wavelength: float | None = None) -> float:
        """
        Paraxial effective focal length (mm) of surfaces ``first`` to
        ``last`` (default: the whole system), tilts ignored.
        """
        last = len(self.surfaces) - 1 if last is None else last
        wavelength = self.primary_wavelength if wavelength is None else wavelength
        height, angle, index = 1.0, 0.0, 1.0  # angle: index × slope
        for surface in self.surfaces[first:last + 1]:
            after = index
            if surface.is_mirror:
                after = -index
            elif surface.type != "COORDBRK":
                name = surface_glass(surface) if surface.is_glass else "Air"
                after = np.sign(index) * material_from_name(name).n(wavelength)
            angle -= height * surface.curvature * (after - index)
            index = after
            if np.isfinite(surface.thickness):
                height += surface.thickness * angle / index
        return np.inf if angle == 0 else -np.sign(index) / angle

    # ------------------------------------------------------------------
    # Conversion
    # ------------------------------------------------------------------

    def components(self, first: int = 1, last: int | None = None, start: Frame = IDENTITY,
                   prefix: str = "") -> list[ComponentSpec]:
        """
        Components for surfaces ``first`` to ``last`` (see :meth:`frames`).
        The last surface of the file becomes a detector. ``prefix`` is put
        before every component name.
        """
        last = len(self.surfaces) - 1 if last is None else last
        frames = self.frames(first, last, start)
        specs: list[ComponentSpec] = []
        counts: dict[str, int] = {}

        def add(kind, letter, surface, reverse=False, **params):
            counts[letter] = counts.get(letter, 0) + 1
            name = surface.comment.strip() or f"{letter}{counts[letter]}"
            if any(spec.name == prefix + name for spec in specs):
                name = f"{name}_{surface.number}"
            frame = frames[surface.number]
            specs.append(ComponentSpec(
                kind, prefix + name, frame.origin.tolist(), frame.rotation_deg(reverse), params,
            ))

        i = first
        while i <= last:
            surface = self.surfaces[i]
            self._check(surface)
            if surface.obscuration:
                inner, outer = surface.obscuration
                if inner > 0:
                    raise ZemaxImportError(f"Surface {i}: annular obscurations are not supported.")
                add("Obscuration", "OBS", surface, diameter=2 * outer)
            if surface.is_glass:
                i = self._add_glass(i, last, add)
                continue
            if surface.is_mirror:
                add("CircularMirror", "M", surface, diameter=surface.diameter,
                    radius=surface.radius, conic=surface.conic,
                    hole_diameter=self._hole_diameter(i))
            elif i == len(self.surfaces) - 1:
                size = 2 * surface.semi_diameter * AUTO_DIAMETER_MARGIN or 25.0
                add("Detector", "DET", surface, width=size, height=size)
            elif surface.is_stop:
                add("Aperture", "STOP", surface, diameter=2 * surface.semi_diameter,
                    outer_diameter=4 * surface.semi_diameter)
            elif surface.curvature and surface.type != "COORDBRK":
                raise ZemaxImportError(
                    f"Surface {i} is curved but has the same medium on both sides."
                    if not self.surfaces[i - 1].is_glass else
                    f"Surface {i} closes a lens that starts before surface {first}."
                )
            i += 1
        return specs

    @staticmethod
    def _check(surface: ZemaxSurface):
        if surface.type not in ("STANDARD", "COORDBRK"):
            raise ZemaxImportError(
                f"Surface {surface.number}: type {surface.type} is not supported."
            )
        if surface.is_glass:
            surface_glass(surface)

    def _add_glass(self, i, last, add) -> int:
        """Add the lens (or cemented group) starting at surface ``i``;
        returns the number of the first surface after it."""
        end = i
        while self.surfaces[end].is_glass:
            end += 1
            if end > last:
                raise ZemaxImportError(f"The glass after surface {end - 1} has no back surface.")
            self._check(self.surfaces[end])
            if self.surfaces[end].type == "COORDBRK" or self.surfaces[end].is_mirror:
                raise ZemaxImportError(
                    f"Surface {end}: mirrors and coordinate breaks inside glass are not supported."
                )
        group = self.surfaces[i:end + 1]
        if len(group) > 2:  # cemented: one interface per surface
            before = "Air"
            for surface in group:
                after = surface_glass(surface) if surface.is_glass else "Air"
                reverse = (surface if surface.is_glass else group[-2]).thickness < 0
                sign = -1 if reverse else 1
                add("CircularOpticalInterface", "S", surface, reverse,
                    diameter=surface.diameter, radius=sign * surface.radius,
                    conic=surface.conic, material1=_material(before), material2=_material(after))
                before = after
            return end + 1
        front, back = group
        material = _material(surface_glass(front))
        reverse = front.thickness < 0
        if front.curvature == 0 and back.curvature == 0:
            add("CircularWindow", "W", front, reverse, thickness=abs(front.thickness),
                diameter=max(front.diameter, back.diameter), material=material)
        else:
            sign = -1 if reverse else 1
            add("Lens", "L", front, reverse, radius1=sign * front.radius,
                radius2=sign * back.radius, thickness=abs(front.thickness),
                diameter=front.diameter, diameter2=back.diameter,
                conic1=front.conic, conic2=back.conic, material=material)
        return end + 1

    def _hole_diameter(self, mirror: int) -> float:
        """Hole needed by the beam when it crosses ``mirror`` again (0: none)."""
        frames = self.frames()
        vertex = frames[mirror].origin
        for i in range(mirror + 1, len(self.surfaces) - 1):
            a, b = frames[i].origin, frames[i + 1].origin
            length2 = float((b - a) @ (b - a))
            if length2 == 0:
                continue
            t = float((vertex - a) @ (b - a)) / length2
            if 1e-9 < t <= 1 + 1e-9 and np.linalg.norm(a + t * (b - a) - vertex) < 1e-6:
                beam = (1 - t) * self.surfaces[i].semi_diameter + t * self.surfaces[i + 1].semi_diameter
                return 2.5 * beam
        return 0.0

    def source(self, field_xy=(0.0, 0.0), n_rays: int = 200, distance: float = 100.0,
               name: str = "") -> SourceSpec:
        """Star at field angle ``(x, y)`` (degrees) filling the entrance pupil;
        the beam starts ``distance`` mm before surface 1."""
        slope = np.tan(np.radians(field_xy))
        path = self.pupil_position + distance
        return SourceSpec(
            name=name, position=[-slope[0] * path, -slope[1] * path, -distance],
            direction=[slope[0], slope[1], 1.0], wavelength=self.primary_wavelength,
            radius=self.pupil_diameter / 2, n_rays=n_rays, polarized=False,
        )

    def to_layout(self, n_rays: int = 200) -> Layout:
        """The whole system, with one source per field of the file."""
        sources = [
            self.source(xy, n_rays, name=f"field {xy[0]:g},{xy[1]:g}") for xy in self.fields
        ]
        return Layout(self.components(), sources=sources)


def surface_glass(surface: ZemaxSurface) -> str:
    """rays material name of a surface's glass."""
    name = GLASS_NAMES.get(surface.glass, surface.glass)
    if name not in NAMED_MATERIALS:
        raise ZemaxImportError(
            f"Surface {surface.number}: unknown glass {surface.glass!r}. Add its Sellmeier "
            "coefficients to rays.core.materials.catalog."
        )
    return name


def _material(name: str) -> dict:
    return {"name": name, "n": float(material_from_name(name).n(632.8e-9))}


# ======================================================================
# Parser
# ======================================================================


def _decode(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16")
    return data.decode("utf-8-sig", errors="replace")


def read_zmx(path) -> ZemaxModel:
    """Read a ``.zmx`` file."""
    return parse_zmx(_decode(Path(path).read_bytes()), str(path))


def parse_zmx(text: str, origin: str = "text") -> ZemaxModel:
    surfaces: list[ZemaxSurface] = []
    header: dict[str, list[str]] = {}
    wavelengths_m: dict[int, float] = {}
    in_surfaces = False
    for line in text.splitlines():
        words = line.split()
        if not words:
            continue
        key, args = words[0], words[1:]
        if key == "SURF":
            surfaces.append(ZemaxSurface(int(args[0])))
            in_surfaces = True
            continue
        if in_surfaces and line[0].isspace():
            _read_surface_line(surfaces[-1], key, args, line)
            continue
        in_surfaces = False
        if key == "WAVM":  # newer files: one line per wavelength
            wavelengths_m[int(args[0])] = float(args[1])
        elif not surfaces:
            header[key] = args

    if not surfaces:
        raise ZemaxImportError(f"{origin}: no surface found; is it a text .zmx file?")
    if header.get("MODE", ["SEQ"])[0] != "SEQ":
        raise ZemaxImportError("Only sequential Zemax files can be imported.")
    if header.get("UNIT", ["MM"])[0] != "MM":
        raise ZemaxImportError(f"Lens unit {header['UNIT'][0]} is not supported (mm only).")
    if int(header.get("FTYP", ["0"])[0]) != 0:
        raise ZemaxImportError("Only fields given as angles are supported (FTYP 0).")

    def floats(name):
        return [float(value) for value in header.get(name, [])]

    x, y = floats("XFLD") or [0.0], floats("YFLD") or [0.0]
    primary = int(header.get("PWAV", ["1"])[0]) - 1
    waves = floats("WAVL")
    if not waves:  # the file always lists 24, unused ones are left at 0.55
        waves = [wavelengths_m[i] for i in sorted(wavelengths_m)] or [0.55]
        waves = waves[:primary + 1] + [w for w in waves[primary + 1:] if w != 0.55]
    pupil = floats("PUPD") or [0.0, *(floats("ENPD") or [0.0])]
    return ZemaxModel(
        surfaces, " ".join(header.get("NAME", [])), list(zip(x, y)), waves, primary,
        pupil_position=pupil[0], pupil_diameter=pupil[1],
    )


def _read_surface_line(surface: ZemaxSurface, key: str, args: list[str], line: str):
    if key == "TYPE":
        surface.type = args[0]
    elif key == "COMM":
        surface.comment = line.strip()[5:].strip()
    elif key == "CURV":
        surface.curvature = float(args[0])
    elif key == "CONI":
        surface.conic = float(args[0])
    elif key == "DISZ":
        surface.thickness = np.inf if args[0] == "INFINITY" else float(args[0])
    elif key == "GLAS":
        surface.glass = args[0].upper()
    elif key == "DIAM":
        surface.semi_diameter = float(args[0])
        surface.fixed_diameter = len(args) > 1 and args[1] == "1"
    elif key == "PARM":
        surface.parameters[int(args[0])] = float(args[1])
    elif key == "OBSC":
        surface.obscuration = (float(args[0]), float(args[1]))
    elif key == "STOP":
        surface.is_stop = True
