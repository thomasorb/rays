"""
Interfaces between two media.

An :class:`Interface` separates ``material1`` and ``material2``. A ray coming
from either side is split into

* a reflected ray, amplitude × ``sqrt(R)·exp(i·phase_reflection)``,
* a transmitted (refracted, Snell's law) ray, amplitude × ``sqrt(T)``.

The coating may be polarizing: separate powers ``Rs, Rp, Ts, Tp`` for the
s and p components (relative to the plane of incidence).

Polarization: the field of the reflected ray is the mirror image of the
incoming field (``(I - 2nn)E``) times the coefficients, and the transmitted
field keeps its s and p components. On total internal reflection, the s and
p components get the Fresnel phases (|r| = 1), whatever the coating.

Spectral coating (optional, ``coating``: a name from
:mod:`.coatings`): ``Rs, Rp, Ts, Tp`` are then read at each ray's wavelength
from measured or catalogue curves, instead of the constant ``R`` and ``T``.

Metal coating (optional, :class:`Mirror`, :class:`CircularMirror`,
:class:`~rays.core.optics.corner_cube.CornerCube`): when the complex index
``coating_n + i·coating_k`` of the metal is given, the reflection
coefficients are the Fresnel ones of a bulk metal (s/p amplitude and phase,
which change the polarization); ``R`` and ``phase_reflection`` are then not
used. Protective overcoats are not modelled.

Concrete classes only differ by their aperture and fixed parameters:
:class:`OpticalInterface` (rectangular), :class:`CircularOpticalInterface`,
:class:`Mirror`, :class:`BeamSplitter`, :class:`CircularBeamSplitter`.
"""

from __future__ import annotations

import numpy as np

from ..config import config
from ..geometry import AnnularAperture, CircularAperture, RectangularAperture, make_surface
from ..materials import AIR, BK7, Material
from ..tracing.batch import LABEL_REFLECTED, LABEL_TRANSMITTED, RayBatch, polarization_basis
from .base import SurfaceElement

DEFAULT_PHASE_REFLECTION = np.pi / 2


def _check_coefficients(R: float, T: float, label: str = ""):
    for key, value in (("R", R), ("T", T)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{label}{key} must be between 0 and 1 (got {value}).")
    if R + T > 1.0 + 1e-12:
        raise ValueError(f"{label}R + T must not exceed 1 (got {R + T}).")


def refract(directions, normals, eta):
    """
    Snell refraction of unit ``directions`` (N, 3) through surfaces whose
    unit ``normals`` (N, 3) point against the incoming rays; ``eta`` is
    n_in / n_out. Returns the refracted directions and a mask of the rays
    that are totally internally reflected (their direction is meaningless).
    """
    cos_i = -np.einsum("ij,ij->i", normals, directions)
    k = 1.0 - eta**2 * (1.0 - cos_i**2)
    total_internal_reflection = k < 0.0
    refracted = (
        eta[:, None] * directions
        + (eta * cos_i - np.sqrt(np.maximum(k, 0.0)))[:, None] * normals
    )
    refracted /= np.linalg.norm(refracted, axis=1)[:, None]
    return refracted, total_internal_reflection


def fresnel_tir(cos_i, n_in, n_out):
    """
    Fresnel reflection coefficients (r_s, r_p) under total internal
    reflection (|r| = 1). The p coefficient is relative to the mirror image
    of the incoming p vector, so that r_s = r_p at normal incidence.
    """
    eta = n_in / n_out
    cos_t = 1j * np.sqrt(np.maximum(eta**2 * (1.0 - cos_i**2) - 1.0, 0.0))
    r_s = (n_in * cos_i - n_out * cos_t) / (n_in * cos_i + n_out * cos_t)
    r_p = (n_in * cos_t - n_out * cos_i) / (n_in * cos_t + n_out * cos_i)
    return r_s, r_p


def fresnel_metal(cos_i, n_in, metal_index):
    """
    Fresnel reflection coefficients (r_s, r_p) on a bulk absorbing medium of
    complex index ``metal_index = n + i·k`` (k > 0 for the exp(+2iπ·OPL/λ)
    convention of the rays). Same p convention as :func:`fresnel_tir`
    (r_s = r_p at normal incidence).
    """
    sin2 = 1.0 - cos_i**2
    # n_out·cos_t, with Im > 0 (wave decaying into the metal).
    n_cos_t = np.sqrt(metal_index**2 - (n_in**2) * sin2 + 0j)
    n_cos_t = np.where(n_cos_t.imag < 0, -n_cos_t, n_cos_t)
    cos_t = n_cos_t / metal_index
    r_s = (n_in * cos_i - n_cos_t) / (n_in * cos_i + n_cos_t)
    r_p = (n_in * cos_t - metal_index * cos_i) / (n_in * cos_t + metal_index * cos_i)
    return r_s, r_p


def _has_power(fields) -> np.ndarray:
    return np.einsum("ij,ij->i", fields, fields.conj()).real > 1e-24


def reflect(directions, normals):
    """Specular reflection of ``directions`` (N, 3) on ``normals`` (N, 3)."""
    dot = np.einsum("ij,ij->i", directions, normals)
    reflected = directions - 2.0 * dot[:, None] * normals
    return reflected / np.linalg.norm(reflected, axis=1)[:, None]


class Interface(SurfaceElement, abstract=True):
    """Partially reflecting surface between two materials."""

    def _init_interface(
        self,
        material1: Material,
        material2: Material,
        R: float,
        T: float,
        phase_reflection: float,
        Rs: float | None = None,
        Rp: float | None = None,
        Ts: float | None = None,
        Tp: float | None = None,
        metal_index: complex | None = None,
    ):
        """
        ``Rs, Rp, Ts, Tp`` default to ``R`` and ``T`` (non-polarizing).
        ``metal_index`` (complex): Fresnel reflection on a metal instead.
        """
        _check_coefficients(R, T)
        self.material1 = material1
        self.material2 = material2
        self.R = float(R)
        self.T = float(T)
        self.phase_reflection = float(phase_reflection)
        #: Power coefficients (Rs, Rp, Ts, Tp).
        self.coefficients = tuple(
            float(default if value is None else value)
            for value, default in ((Rs, R), (Rp, R), (Ts, T), (Tp, T))
        )
        Rs, Rp, Ts, Tp = self.coefficients
        _check_coefficients(Rs, Ts, "s: ")
        _check_coefficients(Rp, Tp, "p: ")
        #: Complex index of a metal coating (None: ideal coating R, phase).
        self.metal_index = None if metal_index is None else complex(metal_index)
        #: Set by an OpticalVolume when this interface is one of its faces.
        self.parent_volume = None
        #: Spectral coating (:class:`~.coatings.Coating`) and its name; when
        #: set, it replaces ``Rs, Rp, Ts, Tp`` at each ray's wavelength.
        self.spectral_coating = None
        self.coating = ""

    def set_coating(self, coating):
        """Use a spectral :class:`~.coatings.Coating` (or a coating name;
        None or "" keeps the constant coefficients)."""
        if isinstance(coating, str):
            from .coatings import get_coating

            self.coating = coating
            coating = get_coating(coating) if coating else None
        else:
            self.coating = "" if coating is None else coating.name
        self.spectral_coating = coating
        return self

    # ------------------------------------------------------------------

    def interact(self, rays: RayBatch) -> RayBatch:
        rays.stop(
            rays.relative_intensity < config.MIN_RELATIVE_INTENSITY,
            "below intensity threshold",
        )
        rays.stop(
            rays.generation >= config.MAX_RAY_GENERATION_DEPTH,
            "max generation depth reached",
        )

        # Side of the surface each ray comes from.
        media = rays.context.media
        medium1, medium2 = media.id(self.material1), media.id(self.material2)
        from_side1 = rays.medium == medium1
        from_side2 = rays.medium == medium2
        # Overlapping components (e.g. a mirror inside a glass plate): the
        # ray's medium is on neither side of this surface.
        rays.stop(
            ~(from_side1 | from_side2),
            f"inconsistent media at {self.name} "
            f"({self.material1.name} | {self.material2.name})",
        )
        go = np.flatnonzero(rays.alive)
        if not len(go):
            return RayBatch.concatenate([], rays.context)

        directions = rays.direction[go]
        medium_in = rays.medium[go]
        medium_out = np.where(from_side1[go], medium2, medium1)
        wavelengths = rays.wavelength[go]
        n_in = media.n(medium_in, wavelengths)
        n_out = media.n(medium_out, wavelengths)

        # Normals pointing back towards the incoming rays.
        normals = self.surface.normals(rays.origin[go])
        normals[np.einsum("ij,ij->i", directions, normals) > 0] *= -1
        cos_i = -np.einsum("ij,ij->i", directions, normals)

        # s and p unit vectors of the plane of incidence (any transverse
        # basis at normal incidence).
        s_hat = np.cross(directions, normals)
        s_norm = np.linalg.norm(s_hat, axis=1)
        normal_incidence = s_norm < 1e-12
        s_hat[normal_incidence] = polarization_basis(directions[normal_incidence])[1]
        s_hat /= np.where(normal_incidence, 1.0, s_norm)[:, None]
        p_in = np.cross(s_hat, directions)
        field = rays.polarization[go]
        e_s = np.einsum("ij,ij->i", field, s_hat)
        e_p = np.einsum("ij,ij->i", field, p_in)

        if self.spectral_coating is not None:
            Rs, Rp, Ts, Tp = self.spectral_coating.coefficients(wavelengths)
        else:
            Rs, Rp, Ts, Tp = (np.full(len(go), c) for c in self.coefficients)
        can_transmit = bool(np.any(Ts > 0) or np.any(Tp > 0))
        if can_transmit:
            transmitted_directions, tir = refract(directions, normals, n_in / n_out)
        else:
            tir = np.zeros(len(go), dtype=bool)

        # Reflection coefficients (amplitude) of the s and p components.
        phase = np.exp(1j * self.phase_reflection)
        r_s = np.sqrt(Rs) * phase
        r_p = np.sqrt(Rp) * phase
        if self.metal_index is not None:
            r_s, r_p = fresnel_metal(cos_i, n_in, self.metal_index)
        if tir.any():
            r_s[tir], r_p[tir] = fresnel_tir(cos_i[tir], n_in[tir], n_out[tir])
        children = []

        p_reflected = p_in - 2 * np.einsum("ij,ij->i", p_in, normals)[:, None] * normals
        reflected_field = (r_s * e_s)[:, None] * s_hat + (r_p * e_p)[:, None] * p_reflected
        reflected = _has_power(reflected_field)
        if reflected.any():
            child = rays.spawn(
                go[reflected],
                reflect(directions[reflected], normals[reflected]),
                1.0,
                LABEL_REFLECTED,
                medium_in[reflected],
                rays.volume[go[reflected]],
                # Mirror image of the incoming field: the reference that a
                # non-polarizing coating only multiplies by r.
                polarization=(
                    e_s[:, None] * s_hat + e_p[:, None] * p_reflected
                )[reflected],
            )
            child.apply_jones(reflected_field[reflected])
            children.append(child)

        transmitted = np.zeros(len(go), dtype=bool)
        if can_transmit:
            p_out = np.cross(s_hat, transmitted_directions)
            transmitted_field = (np.sqrt(Ts) * e_s)[:, None] * s_hat + (
                np.sqrt(Tp) * e_p
            )[:, None] * p_out
            transmitted = ~tir & _has_power(transmitted_field)
        if transmitted.any():
            volume = rays.volume[go[transmitted]]
            if self.parent_volume is not None:
                # Crossing a face of a thick element: enter or leave it.
                volume_id = rays.context.volumes.id(self.parent_volume)
                volume = np.where(volume < 0, volume_id, -1)
            child = rays.spawn(
                go[transmitted],
                transmitted_directions[transmitted],
                1.0,
                LABEL_TRANSMITTED,
                medium_out[transmitted],
                volume,
                polarization=(e_s[:, None] * s_hat + e_p[:, None] * p_out)[transmitted],
            )
            child.apply_jones(transmitted_field[transmitted])
            children.append(child)

        absorbed = np.zeros(len(rays), dtype=bool)
        absorbed[go[~reflected & ~transmitted]] = True
        rays.stop(absorbed, f"absorbed by {self.name}")

        children = RayBatch.concatenate(children, rays.context)
        # Step off the surface so it is not hit again; the step is counted
        # in the path lengths.
        children.advance(config.GEOMETRY_EPSILON)
        return children

    def __repr__(self):
        return (
            f"{type(self).__name__}({self.name}: {self.material1.name} -> "
            f"{self.material2.name}, R={self.R}, T={self.T})"
        )


# ======================================================================
# Concrete interfaces
# ======================================================================


class OpticalInterface(Interface):
    """Rectangular interface between two materials, with coating R and T."""

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        width: float = 25.0,
        height: float = 25.0,
        material1: Material = AIR,
        material2: Material = BK7(),
        R: float = 0.0,
        T: float = 1.0,
        phase_reflection: float = DEFAULT_PHASE_REFLECTION,
        wavefront_error=None,
        coating: str = "",
    ):
        super().__init__(name, position, rotation, wavefront_error)
        self.width = float(width)
        self.height = float(height)
        self.aperture = RectangularAperture(self.width, self.height)
        self._init_interface(material1, material2, R, T, phase_reflection)
        self.set_coating(coating)


class CircularOpticalInterface(Interface):
    """
    Circular interface between two materials, with coating R and T.
    ``radius`` is the radius of curvature (mm, 0: flat); positive when the
    centre of curvature is on the local +z side (convex for light going +z).
    ``conic``: conic constant (0: sphere).
    """

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        diameter: float = 25.0,
        radius: float = 0.0,
        material1: Material = AIR,
        material2: Material = BK7(),
        R: float = 0.0,
        T: float = 1.0,
        phase_reflection: float = DEFAULT_PHASE_REFLECTION,
        wavefront_error=None,
        coating: str = "",
        conic: float = 0.0,
    ):
        super().__init__(name, position, rotation, wavefront_error)
        self.diameter = float(diameter)
        self.radius = float(radius)
        self.conic = float(conic)
        _check_curvature(self.radius, self.conic, self.diameter)
        self.surface = make_surface(self.transform, self.radius, self.conic)
        self.aperture = CircularAperture(self.diameter)
        self._init_interface(material1, material2, R, T, phase_reflection)
        self.set_coating(coating)


def _check_curvature(radius: float, conic: float, diameter: float):
    """The surface must exist up to the rim."""
    if radius != 0 and (1.0 + conic) * (diameter / 2 / radius) ** 2 > 1.0:
        raise ValueError(
            f"|radius| ({abs(radius)}) must be at least half the diameter."
            if conic == 0 else
            f"No surface at the rim for radius {radius}, conic {conic}, diameter {diameter}."
        )


def _metal_index(coating_n: float, coating_k: float):
    """Complex index of a metal coating; None (ideal coating) when both are 0."""
    if coating_n == 0 and coating_k == 0:
        return None
    if coating_n < 0 or coating_k < 0:
        raise ValueError("coating_n and coating_k must not be negative.")
    return complex(coating_n, coating_k)


class Mirror(Interface):
    """
    Rectangular flat mirror in air, reflectance ``R`` (the rest is absorbed).
    ``coating_n``, ``coating_k``: complex index n + ik of a bare metal
    coating (e.g. gold at 632.8 nm, Johnson & Christy 1972: 0.183 + 3.43i);
    0, 0 means an ideal coating (``R``, same phase for s and p).
    """

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        width: float = 25.0,
        height: float = 25.0,
        R: float = 1.0,
        coating_n: float = 0.0,
        coating_k: float = 0.0,
        wavefront_error=None,
        coating: str = "",
    ):
        super().__init__(name, position, rotation, wavefront_error)
        self.width = float(width)
        self.height = float(height)
        self.aperture = RectangularAperture(self.width, self.height)
        self._init_interface(
            AIR, AIR, R, 0.0, DEFAULT_PHASE_REFLECTION,
            metal_index=_metal_index(coating_n, coating_k),
        )
        self.coating_n, self.coating_k = float(coating_n), float(coating_k)
        self.set_coating(coating)


class CircularMirror(Interface):
    """
    Circular mirror in air, reflectance ``R``. ``radius`` is the radius of
    curvature (mm, 0: flat). The centre of curvature is at local (0, 0, radius):
    for light arriving along +z, radius < 0 is concave (focusing) and
    radius > 0 convex. ``conic`` is the conic constant (0: sphere, -1:
    paraboloid). ``hole_diameter``: central hole, e.g. in the primary mirror
    of a Cassegrain telescope (0: none).
    """

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        diameter: float = 25.0,
        radius: float = 0.0,
        R: float = 1.0,
        coating_n: float = 0.0,
        coating_k: float = 0.0,
        wavefront_error=None,
        coating: str = "",
        conic: float = 0.0,
        hole_diameter: float = 0.0,
    ):
        super().__init__(name, position, rotation, wavefront_error)
        self.diameter = float(diameter)
        self.radius = float(radius)
        self.conic = float(conic)
        _check_curvature(self.radius, self.conic, self.diameter)
        self.surface = make_surface(self.transform, self.radius, self.conic)
        self.hole_diameter = float(hole_diameter)
        if not 0 <= self.hole_diameter < self.diameter:
            raise ValueError("The hole must be smaller than the mirror.")
        self.aperture = (
            AnnularAperture(self.hole_diameter, self.diameter)
            if self.hole_diameter else CircularAperture(self.diameter)
        )
        self._init_interface(
            AIR, AIR, R, 0.0, DEFAULT_PHASE_REFLECTION,
            metal_index=_metal_index(coating_n, coating_k),
        )
        self.coating_n, self.coating_k = float(coating_n), float(coating_k)
        self.set_coating(coating)

    def outlines(self):
        if not self.hole_diameter:
            return super().outlines()
        return [*super().outlines(), self._lift(self.aperture.inner.outline())]


class BeamSplitter(Interface):
    """Infinitely thin rectangular beam splitter in air (glass not modelled)."""

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        width: float = 25.0,
        height: float = 25.0,
        R: float = 0.5,
        T: float = 0.5,
        wavefront_error=None,
        coating: str = "",
    ):
        super().__init__(name, position, rotation, wavefront_error)
        self.width = float(width)
        self.height = float(height)
        self.aperture = RectangularAperture(self.width, self.height)
        self._init_interface(AIR, AIR, R, T, DEFAULT_PHASE_REFLECTION)
        self.set_coating(coating)


class CircularBeamSplitter(Interface):
    """Infinitely thin circular beam splitter in air (glass not modelled)."""

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        diameter: float = 25.0,
        R: float = 0.5,
        T: float = 0.5,
        wavefront_error=None,
        coating: str = "",
    ):
        super().__init__(name, position, rotation, wavefront_error)
        self.diameter = float(diameter)
        self.aperture = CircularAperture(self.diameter)
        self._init_interface(AIR, AIR, R, T, DEFAULT_PHASE_REFLECTION)
        self.set_coating(coating)
