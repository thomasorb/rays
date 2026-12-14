"""
Numerical settings of the ray tracer.

The core never reads files: values live in memory and can be changed with
:meth:`Settings.update`. Front ends (the editor, a script, a notebook) are
responsible for loading persisted values and pushing them here.

Usage::

    from rays.core.config import config

    config.MIN_RELATIVE_INTENSITY        # read
    config.update(MIN_RELATIVE_INTENSITY=1e-4)
    config.reset()                       # back to defaults
"""

from __future__ import annotations


class Settings:
    """
    A small attribute-style container with typed defaults.

    Attribute names are the keys of ``defaults``. :meth:`update` converts each
    value to the type of its default, so a string typed in a GUI field becomes
    a float when the default is a float.
    """

    def __init__(self, defaults: dict, descriptions: dict | None = None):
        object.__setattr__(self, "_defaults", dict(defaults))
        object.__setattr__(self, "_values", dict(defaults))
        object.__setattr__(self, "_descriptions", dict(descriptions or {}))

    def __getattr__(self, name):
        values = object.__getattribute__(self, "_values")
        try:
            return values[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        self.update({name: value})

    # ------------------------------------------------------------------

    @property
    def defaults(self) -> dict:
        return dict(self._defaults)

    def as_dict(self) -> dict:
        return dict(self._values)

    def description(self, name: str) -> str:
        return self._descriptions.get(name, "")

    def update(self, values: dict | None = None, **kwargs):
        """
        Set several values at once.

        Unknown keys raise ``KeyError``; values are converted to the type of
        their default (``bool``, ``int``, ``float`` or ``str``).
        """
        values = {**(values or {}), **kwargs}
        converted = {}
        for name, value in values.items():
            if name not in self._defaults:
                raise KeyError(f"Unknown setting: {name}")
            converted[name] = _convert(value, type(self._defaults[name]))
        self._values.update(converted)

    def update_known(self, values: dict):
        """Like :meth:`update`, silently ignoring unknown keys."""
        self.update({k: v for k, v in values.items() if k in self._defaults})

    def reset(self):
        self._values.clear()
        self._values.update(self._defaults)


def _convert(value, target_type):
    if target_type is bool:
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    return target_type(value)


# ======================================================================
# Ray tracing settings
# ======================================================================

config = Settings(
    defaults={
        "MAX_RAY_GENERATION_DEPTH": 1000,
        "MAX_INTERACTIONS_PER_RAY": 1000,
        "GEOMETRY_EPSILON": 1e-6,
        "MIN_RELATIVE_INTENSITY": 1e-3,
        "ESCAPED_RAY_LENGTH": 100.0,
    },
    descriptions={
        "MAX_RAY_GENERATION_DEPTH": (
            "Maximum number of splits along one branch; deeper rays are stopped."
        ),
        "MAX_INTERACTIONS_PER_RAY": (
            "Maximum number of interactions traced for one source ray and all "
            "of its descendants."
        ),
        "GEOMETRY_EPSILON": (
            "Offset [mm] applied to a ray after an interaction, and tolerance "
            "of the inside-volume test."
        ),
        "MIN_RELATIVE_INTENSITY": (
            "Rays whose intensity relative to their source ray falls below "
            "this value are stopped."
        ),
        "ESCAPED_RAY_LENGTH": (
            "Length [mm] over which rays that leave the system are drawn "
            "after their last surface (display only)."
        ),
    },
)
