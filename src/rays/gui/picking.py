"""
Mouse picking of components in a 2D view.

Picking only uses the component outlines (``component.outlines()``), so it
works for every component type.
"""

from __future__ import annotations

import numpy as np
from matplotlib.path import Path as MplPath

from ..viz.views import view_axes
from .utils import _polyline_distances


def _element_projection(component, view: str) -> dict | None:
    """Projected outlines, centre and all points of a component in ``view``."""
    i, j = view_axes(view)
    outlines = [outline[:, [i, j]] for outline in component.outlines()]
    if not outlines:
        return None
    points = np.concatenate(outlines)
    return {
        "outlines": outlines,
        "center": np.asarray(component.position, dtype=float)[[i, j]],
        "points": list(points),
    }


def _projection_distance(projected: dict, x: float, y: float) -> float:
    """0 inside any projected outline, else the distance to the nearest edge."""
    point = np.array([x, y])
    distances = []
    for outline in projected["outlines"]:
        if len(outline) >= 3 and MplPath(outline).contains_point(point):
            return 0.0
        distances.extend(_polyline_distances(outline, point))
    return min(distances)


def _projected_points(component, view: str) -> list:
    projected = _element_projection(component, view)
    return [] if projected is None else projected["points"]
