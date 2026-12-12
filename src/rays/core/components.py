"""
Component base class and automatic registry.

Every class deriving from :class:`Component` is registered under its class
name as soon as it is defined, unless it is declared abstract::

    class Mirror(Interface):                          # registered as "Mirror"
        ...

    class Interface(SurfaceElement, abstract=True):   # not registered
        ...

All components share the same constructor convention, which is what lets a
front end build and edit them without any extra description file::

    Component(name, position=None, rotation=None, <parameters>...)

* ``name``: unique label (str).
* ``position``: world position in mm (3 floats).
* ``rotation``: ``scipy.spatial.transform.Rotation``.
* ``<parameters>``: keyword arguments with a type annotation and a default.
  Supported annotations are ``float``, ``int``, ``bool``, ``str`` and
  :class:`~rays.core.materials.Material`. Parameters annotated with anything
  else (wavefront errors, ...) are available from Python but not described
  by :func:`describe`.

The constructor must store each parameter on ``self`` under the same name,
so that a component can be read back (``getattr(component, name)``).
Validation errors are raised as ``ValueError`` from the constructor.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import typing
from dataclasses import dataclass

import numpy as np

from .materials import Material

#: Annotations a front end knows how to edit.
PARAMETER_KINDS = {
    float: "float",
    int: "int",
    bool: "bool",
    str: "str",
    Material: "material",
}

#: Constructor arguments common to every component (not "parameters").
COMMON_ARGUMENTS = ("name", "position", "rotation")

_REGISTRY: dict[str, type] = {}


class Component:
    """
    Base class of every placeable optical component.

    Subclasses must implement :meth:`add_to_system` (unless they are a single
    element, see :class:`~rays.core.optics.base.OpticalElement`) and
    :meth:`outlines`.
    """

    def __init_subclass__(cls, abstract: bool = False, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._abstract = abstract
        if not abstract:
            _REGISTRY[cls.__name__] = cls

    # ------------------------------------------------------------------

    def add_to_system(self, system):
        """Register the surfaces of this component in an ``OpticalSystem``."""
        raise NotImplementedError

    def outlines(self) -> list[np.ndarray]:
        """
        World-space closed outlines of the component's surfaces, one
        ``(N, 3)`` array per surface. Used for drawing and picking.
        """
        raise NotImplementedError

    def parameters(self) -> dict:
        """Current values of the parameters described by :func:`describe`."""
        return {p.name: getattr(self, p.name) for p in describe(type(self)).parameters}


# ======================================================================
# Introspection
# ======================================================================


@dataclass(frozen=True)
class ParameterInfo:
    name: str
    kind: str  # one of PARAMETER_KINDS values
    default: object

    @property
    def required(self) -> bool:
        return self.default is inspect.Parameter.empty


@dataclass(frozen=True)
class ComponentInfo:
    name: str
    cls: type
    parameters: tuple[ParameterInfo, ...]
    doc: str

    def parameter(self, name: str) -> ParameterInfo:
        for parameter in self.parameters:
            if parameter.name == name:
                return parameter
        raise KeyError(name)


def describe(cls: type) -> ComponentInfo:
    """Describe the editable parameters of a component class from its signature."""
    signature = inspect.signature(cls.__init__)
    hints = typing.get_type_hints(cls.__init__)
    parameters = []
    for name, parameter in signature.parameters.items():
        if name == "self" or name in COMMON_ARGUMENTS:
            continue
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        kind = PARAMETER_KINDS.get(hints.get(name))
        if kind is None:
            continue
        parameters.append(ParameterInfo(name, kind, parameter.default))
    return ComponentInfo(
        name=cls.__name__,
        cls=cls,
        parameters=tuple(parameters),
        doc=inspect.getdoc(cls) or "",
    )


# ======================================================================
# Registry access
# ======================================================================

_DISCOVERED = False


def discover(package: str = "rays.core.optics"):
    """Import every module of ``package`` so that its components register."""
    global _DISCOVERED
    module = importlib.import_module(package)
    for info in pkgutil.walk_packages(module.__path__, prefix=f"{package}."):
        importlib.import_module(info.name)
    _DISCOVERED = True


def registry() -> dict[str, type]:
    """All registered component classes, by name."""
    if not _DISCOVERED:
        discover()
    return dict(sorted(_REGISTRY.items()))


def component_names() -> list[str]:
    return list(registry())


def component_class(name: str) -> type:
    try:
        return registry()[name]
    except KeyError:
        raise KeyError(f"Unknown component type {name!r}") from None


def component_info(name: str) -> ComponentInfo:
    return describe(component_class(name))


def create_component(component_type: str, name: str, position=None, rotation=None, **params):
    """Instantiate a registered component from its type name."""
    return component_class(component_type)(
        name=name, position=position, rotation=rotation, **params
    )
