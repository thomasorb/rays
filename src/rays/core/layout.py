"""
Serializable description of an optical layout.

A :class:`Layout` is plain data: a :class:`SourceSpec` and a list of
:class:`ComponentSpec` (component type name, label, pose, parameters). It can
be saved to and loaded from JSON, and turned into an
:class:`~rays.core.system.OpticalSystem` with :meth:`Layout.build_system`.

Component parameters are not hard-coded anywhere: they are read from the
component's constructor signature (see :mod:`rays.core.components`).

JSON format (``"format": 2``)::

    {
      "format": 2,
      "source": {"kind": "bundle", "position": [...], ...},
      "components": [
        {"type": "Mirror", "name": "M1", "position": [x, y, z],
         "rotation_deg": [rx, ry, rz], "params": {"width": 25.0, ...}},
        ...
      ]
    }

Rotations are extrinsic ``"xyz"`` Euler angles in degrees. Materials are
stored as ``{"name": "BK7", "n": 1.5168}`` (``n`` is only used for
``"Custom"``). Files written by earlier versions of the editor (flat
component entries) are converted on load, see :mod:`rays.core.legacy`.
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .components import component_class, component_info
from .materials import Material, material_from_name, material_to_name
from .optics.sources import CircularBundleSource, ConeSource, FiberSource, Source
from .optics.spectrum import Spectrum
from .system import OpticalSystem

FORMAT_VERSION = 2


# ======================================================================
# Rotations
# ======================================================================


def rotation_from_degrees(rotation_deg) -> Rotation:
    return Rotation.from_euler("xyz", rotation_deg, degrees=True)


def rotation_to_degrees(rotation: Rotation) -> list[float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # gimbal lock warning
        return rotation.as_euler("xyz", degrees=True).tolist()


# ======================================================================
# Parameter conversion (JSON <-> constructor values)
# ======================================================================


def _param_from_json(kind: str, value):
    if kind == "material":
        if isinstance(value, Material):
            return value
        if isinstance(value, str):
            return material_from_name(value)
        return material_from_name(value["name"], value.get("n"))
    if kind == "float":
        return float(value)
    if kind == "int":
        return int(value)
    if kind == "bool":
        return bool(value)
    return value


def _param_to_json(kind: str, value):
    if kind == "material":
        if isinstance(value, Material):
            name, n = material_to_name(value)
            return {"name": name, "n": n}
        return value
    if kind in ("float", "int"):
        return float(value) if kind == "float" else int(value)
    return value


def default_params(component_type: str) -> dict:
    """JSON-ready default parameters of a component type."""
    info = component_info(component_type)
    return {
        p.name: _param_to_json(p.kind, p.default)
        for p in info.parameters
        if not p.required
    }


def name_prefix(component_type: str) -> str:
    """Default label prefix: the capitals of the type (``PlateBeamSplitter`` -> ``PBS``)."""
    return "".join(re.findall(r"[A-Z]", component_type)) or component_type[:3].upper()


# ======================================================================
# Specs
# ======================================================================


@dataclass
class SourceSpec:
    """
    Source description; ``kind`` is ``"bundle"``, ``"single"``,
    ``"fiber"`` (collimated multimode fibre: ``core_diameter`` µm, ``na``,
    ``collimator_f`` mm, see :class:`~rays.core.optics.sources.FiberSource`)
    or ``"cone"`` (beam of ``radius`` mm focused ``focus_distance`` mm ahead,
    with a central ``obscuration``, see
    :class:`~rays.core.optics.sources.ConeSource`).

    ``spectrum``: ``"mono"`` (``wavelength``), ``"blackbody"``
    (``temperature``, e.g. 5800 K for the Sun) or ``"file"`` (two-column
    ``spectrum_file``, x in ``spectrum_unit`` "cm-1" or "nm"); broadband
    spectra are cut to ``[sigma_min, sigma_max]`` cm⁻¹ and traced as
    ``n_wavelengths`` incoherent wavelengths (``spectral_sampling`` "grid"
    or "random", see :mod:`rays.core.optics.spectrum`).
    ``color``: display colour of the source and its rays ("" = default).
    """

    kind: str = "bundle"
    #: Name shown in the editor ("" = SRC, SRC2, ...).
    name: str = ""
    position: list[float] = field(default_factory=lambda: [-50.0, 0.0, 0.0])
    direction: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])
    wavelength: float = 632.8e-9
    radius: float = 2.0
    n_rays: int = 31
    #: Random seed of the bundle sampling; ``None`` draws new rays each trace.
    seed: int | None = 0
    #: Polarization: angle from horizontal (xz plane) towards +y, ellipticity
    #: (±45: circular), and False for natural (unpolarized) light.
    polarization_deg: float = 0.0
    ellipticity_deg: float = 0.0
    polarized: bool = True
    spectrum: str = "mono"
    temperature: float = 5800.0
    sigma_min: float = 4000.0
    sigma_max: float = 9000.0
    n_wavelengths: int = 64
    spectral_sampling: str = "grid"
    spectrum_file: str = ""
    spectrum_unit: str = "cm-1"
    color: str = ""
    core_diameter: float = 200.0
    na: float = 0.22
    collimator_f: float = 15.0
    focus_distance: float = 100.0
    obscuration: float = 0.0

    def build_spectrum(self) -> Spectrum | None:
        """The source spectrum (None for a monochromatic source)."""
        if self.spectrum == "mono":
            return None
        if self.spectrum == "blackbody":
            return Spectrum.blackbody(self.temperature, self.sigma_min, self.sigma_max)
        if self.spectrum == "file":
            if not self.spectrum_file:
                raise ValueError("Choose a spectrum file.")
            return Spectrum.from_file(
                self.spectrum_file, self.spectrum_unit, self.sigma_min, self.sigma_max
            )
        raise ValueError(f"Unknown source spectrum {self.spectrum!r}")

    def build(self):
        polarization = dict(
            polarization_deg=self.polarization_deg,
            ellipticity_deg=self.ellipticity_deg,
            polarized=self.polarized,
            spectrum=self.build_spectrum(),
            n_wavelengths=self.n_wavelengths,
            spectral_sampling=self.spectral_sampling,
        )
        if self.kind == "single":
            return Source(
                self.position, self.direction, self.wavelength, seed=self.seed, **polarization
            )
        if self.kind == "bundle":
            return CircularBundleSource(
                position=self.position,
                direction=self.direction,
                wavelength=self.wavelength,
                radius=self.radius,
                n_rays=self.n_rays,
                seed=self.seed,
                **polarization,
            )
        if self.kind == "fiber":
            return FiberSource(
                position=self.position,
                direction=self.direction,
                wavelength=self.wavelength,
                core_diameter=self.core_diameter,
                na=self.na,
                collimator_f=self.collimator_f,
                n_rays=self.n_rays,
                seed=self.seed,
                **polarization,
            )
        if self.kind == "cone":
            return ConeSource(
                position=self.position,
                direction=self.direction,
                wavelength=self.wavelength,
                radius=self.radius,
                focus_distance=self.focus_distance,
                obscuration=self.obscuration,
                n_rays=self.n_rays,
                seed=self.seed,
                **polarization,
            )
        raise ValueError(f"Unknown source kind {self.kind!r}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "SourceSpec":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class ComponentSpec:
    component_type: str
    name: str
    position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation_deg: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    #: Constructor parameters, JSON-ready. Missing ones take their default.
    params: dict = field(default_factory=dict)
    #: Catalogue part id (see :mod:`rays.core.parts`), "" if none. Only a
    #: label: ``params`` holds the values actually used.
    part: str = ""

    @property
    def rotation(self) -> Rotation:
        return rotation_from_degrees(self.rotation_deg)

    def build(self):
        """Instantiate the component (raises ``ValueError`` on invalid parameters)."""
        info = component_info(self.component_type)
        kwargs = {}
        for parameter in info.parameters:
            if parameter.name in self.params:
                kwargs[parameter.name] = _param_from_json(
                    parameter.kind, self.params[parameter.name]
                )
        unknown = set(self.params) - set(kwargs)
        if unknown:
            raise ValueError(
                f"{self.name}: unknown parameters for {self.component_type}: "
                f"{sorted(unknown)}"
            )
        return info.cls(
            name=self.name,
            position=list(self.position),
            rotation=self.rotation,
            **kwargs,
        )

    @classmethod
    def from_component(cls, component) -> "ComponentSpec":
        """Describe an existing component instance."""
        info = component_info(type(component).__name__)
        rotation = getattr(component, "rotation", None)
        return cls(
            component_type=info.name,
            name=component.name,
            position=np.asarray(component.position, dtype=float).tolist(),
            rotation_deg=(
                rotation_to_degrees(rotation) if rotation is not None else [0.0] * 3
            ),
            params={
                p.name: _param_to_json(p.kind, getattr(component, p.name))
                for p in info.parameters
            },
        )

    def to_dict(self) -> dict:
        return {
            "type": self.component_type,
            "name": self.name,
            "position": [float(x) for x in self.position],
            "rotation_deg": [float(x) for x in self.rotation_deg],
            "params": dict(self.params),
            **({"part": self.part} if self.part else {}),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ComponentSpec":
        return cls(
            component_type=data["type"],
            name=data["name"],
            position=list(data.get("position", [0.0, 0.0, 0.0])),
            rotation_deg=list(data.get("rotation_deg", [0.0, 0.0, 0.0])),
            params=dict(data.get("params", {})),
            part=data.get("part", ""),
        )


# ======================================================================
# Layout
# ======================================================================


class Layout:
    """
    Components and sources (``sources``: one or more mutually incoherent
    :class:`SourceSpec`; ``source`` is the first one).
    """

    def __init__(self, components=None, source: SourceSpec | None = None,
                 sources=None):
        self.components: list[ComponentSpec] = list(components or [])
        if sources is not None and source is not None:
            raise ValueError("Give source or sources, not both.")
        if sources is None:
            sources = [source if source is not None else SourceSpec()]
        self.sources: list[SourceSpec] = list(sources)
        if not self.sources:
            raise ValueError("A layout needs at least one source.")

    @property
    def source(self) -> SourceSpec:
        """The first source."""
        return self.sources[0]

    @source.setter
    def source(self, spec: SourceSpec):
        self.sources[0] = spec

    def source_name(self, index: int) -> str:
        """Display name of source ``index`` (its name, or SRC, SRC2...)."""
        name = self.sources[index].name
        return name or ("SRC" if index == 0 else f"SRC{index + 1}")

    # ------------------------------------------------------------------
    # Editing
    # ------------------------------------------------------------------

    def component(self, name: str) -> ComponentSpec:
        for spec in self.components:
            if spec.name == name:
                return spec
        raise KeyError(f"No component named {name!r}")

    def unique_name(self, component_type: str) -> str:
        prefix = name_prefix(component_type)
        existing = {spec.name for spec in self.components}
        index = 1
        while f"{prefix}{index}" in existing:
            index += 1
        return f"{prefix}{index}"

    def add_component(
        self, component_type: str, name: str | None = None, position=None,
        rotation_deg=None, **params,
    ) -> ComponentSpec:
        """Add a component with default parameters (overridden by ``params``)."""
        component_class(component_type)  # fail early on unknown types
        spec = ComponentSpec(
            component_type=component_type,
            name=name or self.unique_name(component_type),
            position=list(position) if position is not None else [0.0, 0.0, 0.0],
            rotation_deg=list(rotation_deg) if rotation_deg is not None else [0.0] * 3,
            params={**default_params(component_type), **params},
        )
        self.components.append(spec)
        return spec

    def add_part(self, part_id: str, name: str | None = None, position=None,
                 rotation_deg=None, **params) -> ComponentSpec:
        """Add a catalogue part (see :mod:`rays.core.parts`)."""
        from . import parts

        part = parts.get_part(part_id)
        spec = parts.component_spec(
            part_id, name=name or self.unique_name(part.component_type),
            position=position, rotation_deg=rotation_deg, **params,
        )
        spec.params = {**default_params(spec.component_type), **spec.params}
        self.components.append(spec)
        return spec

    def validate(self):
        """Raise ``ValueError`` if names are not unique or a component is invalid."""
        names = [spec.name for spec in self.components]
        duplicates = {name for name in names if names.count(name) > 1}
        if duplicates:
            raise ValueError(f"Component names must be unique: {sorted(duplicates)}")
        for spec in self.components:
            spec.build()

    # ------------------------------------------------------------------
    # Building and tracing
    # ------------------------------------------------------------------

    def build_system(self) -> OpticalSystem:
        system = OpticalSystem()
        for spec in self.sources:
            system.add_source(spec.build())
        system.add(*(spec.build() for spec in self.components))
        return system

    def scan(
        self, component_name: str, axis: int, positions, detector_names,
    ) -> dict:
        """
        Move one component along ``axis`` (0, 1, 2 for x, y, z) through
        absolute ``positions`` (mm) and record detector intensities.

        Returns ``{"positions": array, <detector name>: array, ...}``. The
        layout is left unchanged.
        """
        spec = self.component(component_name)
        original = list(spec.position)
        results = {name: [] for name in detector_names}
        try:
            for value in positions:
                spec.position[axis] = float(value)
                system = self.build_system()
                system.trace()
                for name in detector_names:
                    results[name].append(system.detector_by_name(name).intensity)
        finally:
            spec.position = original
        return {
            "positions": np.asarray(positions, dtype=float),
            **{name: np.asarray(values) for name, values in results.items()},
        }

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "format": FORMAT_VERSION,
            "sources": [spec.to_dict() for spec in self.sources],
            "components": [spec.to_dict() for spec in self.components],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Layout":
        if data.get("format", 1) < FORMAT_VERSION:
            from .legacy import convert_v1

            data = convert_v1(data)
        return cls(
            components=[ComponentSpec.from_dict(item) for item in data["components"]],
            # "source": files written before several sources were possible.
            sources=[
                SourceSpec.from_dict(item)
                for item in (data["sources"] if "sources" in data else [data["source"]])
            ],
        )

    def save_json(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load_json(cls, path) -> "Layout":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_components(cls, components, source: SourceSpec | None = None) -> "Layout":
        """Describe a list of component instances as a layout."""
        return cls([ComponentSpec.from_component(c) for c in components], source)
