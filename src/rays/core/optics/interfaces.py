"""
Interfaces between two media.

An :class:`Interface` separates ``material1`` and ``material2``. A ray coming
from either side is split into

* a reflected ray, amplitude × ``sqrt(R)·exp(i·phase_reflection)``,
* a transmitted (refracted, Snell's law) ray, amplitude × ``sqrt(T)``.

When refraction is impossible (total internal reflection), the power that
would have been transmitted is reflected as well.

Concrete classes only differ by their aperture and fixed parameters:
:class:`OpticalInterface` (rectangular), :class:`CircularOpticalInterface`,
:class:`Mirror`, :class:`BeamSplitter`, :class:`CircularBeamSplitter`.
"""

from __future__ import annotations

import numpy as np

from .. import logger
from ..config import config
from ..geometry import CircularAperture, RectangularAperture
from ..materials import AIR, BK7, Material
from .base import SurfaceElement

DEFAULT_PHASE_REFLECTION = np.pi / 2


def _check_coefficients(R: float, T: float, label: str = ""):
    for key, value in (("R", R), ("T", T)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{label}{key} must be between 0 and 1 (got {value}).")
    if R + T > 1.0 + 1e-12:
        raise ValueError(f"{label}R + T must not exceed 1 (got {R + T}).")


def refract(direction, normal, n_in: float, n_out: float):
    """
    Snell refraction of a unit ``direction`` through a surface whose unit
    ``normal`` points against the incoming ray. Returns ``None`` on total
    internal reflection.
    """
    cos_i = -np.dot(normal, direction)
    eta = n_in / n_out
    k = 1.0 - eta**2 * (1.0 - cos_i**2)
    if k < 0.0:
        return None
    return eta * direction + (eta * cos_i - np.sqrt(k)) * normal


def reflect(direction, normal):
    reflected = direction - 2.0 * np.dot(direction, normal) * normal
    return reflected / np.linalg.norm(reflected)


class Interface(SurfaceElement, abstract=True):
    """Partially reflecting surface between two materials."""

    def _init_interface(
        self,
        material1: Material,
        material2: Material,
        R: float,
        T: float,
        phase_reflection: float,
    ):
        _check_coefficients(R, T)
        self.material1 = material1
        self.material2 = material2
        self.R = float(R)
        self.T = float(T)
        self.phase_reflection = float(phase_reflection)
        #: Set by an OpticalVolume when this interface is one of its faces.
        self.parent_volume = None

    # ------------------------------------------------------------------

    def interact(self, ray) -> list:
        ray.is_alive = False

        if ray.relative_intensity < config.MIN_RELATIVE_INTENSITY:
            ray.stop("below intensity threshold")
            return [ray]

        if ray.generation >= config.MAX_RAY_GENERATION_DEPTH:
            ray.stop("max generation depth reached")
            return [ray]

        # Normal pointing back towards the incoming ray.
        normal = self.normal
        if np.dot(ray.direction, normal) > 0:
            normal = -normal

        material_in = ray.current_material
        if material_in == self.material1:
            material_out = self.material2
        elif material_in == self.material2:
            material_out = self.material1
        else:
            # Overlapping components (e.g. a mirror inside a glass plate):
            # the ray's medium is on neither side of this surface.
            ray.stop(
                f"inconsistent media: ray in {material_in.name} reached "
                f"{self.name} ({self.material1.name} | {self.material2.name})"
            )
            return [ray]

        n_in = material_in.n(ray.wavelength)
        n_out = material_out.n(ray.wavelength)

        transmitted_direction = (
            refract(ray.direction, normal, n_in, n_out) if self.T > 0 else None
        )
        total_internal_reflection = self.T > 0 and transmitted_direction is None
        reflected_power = self.R + (self.T if total_internal_reflection else 0.0)

        children = []

        if reflected_power > 0:
            reflected = ray.clone()
            reflected.is_alive = True
            reflected.branch_id += ".R"
            reflected.generation += 1
            reflected.direction = reflect(ray.direction, normal)
            reflected.complex_amplitude *= np.sqrt(reflected_power) * np.exp(
                1j * self.phase_reflection
            )
            reflected.current_material = material_in
            reflected.current_volume = ray.current_volume
            # Step off the surface so it is not hit again; the step is
            # counted in the path lengths.
            reflected.propagate(config.GEOMETRY_EPSILON)
            children.append(reflected)

        if transmitted_direction is not None:
            transmitted = ray.clone()
            transmitted.is_alive = True
            transmitted.branch_id += ".T"
            transmitted.generation += 1
            transmitted.direction = transmitted_direction / np.linalg.norm(
                transmitted_direction
            )
            transmitted.complex_amplitude *= np.sqrt(self.T)
            transmitted.current_material = material_out
            if self.parent_volume is not None:
                # Crossing a face of a thick element: enter or leave it.
                transmitted.current_volume = (
                    self.parent_volume if ray.current_volume is None else None
                )
            transmitted.propagate(config.GEOMETRY_EPSILON)
            children.append(transmitted)

        logger.log(self.name, ray.branch_id, "->", [c.branch_id for c in children])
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
    ):
        super().__init__(name, position, rotation, wavefront_error)
        self.width = float(width)
        self.height = float(height)
        self.aperture = RectangularAperture(self.width, self.height)
        self._init_interface(material1, material2, R, T, phase_reflection)


class CircularOpticalInterface(Interface):
    """Circular interface between two materials, with coating R and T."""

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        diameter: float = 25.0,
        material1: Material = AIR,
        material2: Material = BK7(),
        R: float = 0.0,
        T: float = 1.0,
        phase_reflection: float = DEFAULT_PHASE_REFLECTION,
        wavefront_error=None,
    ):
        super().__init__(name, position, rotation, wavefront_error)
        self.diameter = float(diameter)
        self.aperture = CircularAperture(self.diameter)
        self._init_interface(material1, material2, R, T, phase_reflection)


class Mirror(Interface):
    """Rectangular flat mirror in air (R = 1)."""

    def __init__(
        self,
        name=None,
        position=None,
        rotation=None,
        width: float = 25.0,
        height: float = 25.0,
        wavefront_error=None,
    ):
        super().__init__(name, position, rotation, wavefront_error)
        self.width = float(width)
        self.height = float(height)
        self.aperture = RectangularAperture(self.width, self.height)
        self._init_interface(AIR, AIR, 1.0, 0.0, DEFAULT_PHASE_REFLECTION)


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
    ):
        super().__init__(name, position, rotation, wavefront_error)
        self.width = float(width)
        self.height = float(height)
        self.aperture = RectangularAperture(self.width, self.height)
        self._init_interface(AIR, AIR, R, T, DEFAULT_PHASE_REFLECTION)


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
    ):
        super().__init__(name, position, rotation, wavefront_error)
        self.diameter = float(diameter)
        self.aperture = CircularAperture(self.diameter)
        self._init_interface(AIR, AIR, R, T, DEFAULT_PHASE_REFLECTION)
