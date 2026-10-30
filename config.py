from __future__ import annotations

from editor.settings import (
    get_setting,
)


_DEFAULTS = {

    # ==================================================
    # Ray tracing
    # ==================================================

    "MAX_RAY_GENERATION_DEPTH": 1000,

    "MAX_BS_RAY_GENERATION_DEPTH": 10,

    # ==================================================
    # Optical defaults
    # ==================================================

    "DEFAULT_R": 0.0,

    "DEFAULT_T": 1.0,

    "DEFAULT_BEAMSPLITTER_R": 0.5,

    "DEFAULT_BEAMSPLITTER_T": 0.5,

    # ==================================================
    # Numerical
    # ==================================================

    "GEOMETRY_EPSILON": 1e-6,

    "MIN_RELATIVE_INTENSITY": 1e-3,

    "RAY_ALPHA": 0.1,

    "RAY_COLORMAP": "plasma",

}


def __getattr__(
    name,
):
    """
    Dynamic configuration access.

    Values stored in editor.json
    override defaults.
    """

    if name not in _DEFAULTS:

        raise AttributeError(
            name
        )

    return get_setting(
        name,
        _DEFAULTS[name],
    )
