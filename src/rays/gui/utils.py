"""Geometry helpers of the editor (projections, distances, snapping)."""

import numpy as np
from ..viz.views import VIEW_MAP


def _polyline_distances(
    polyline: np.ndarray,
    point: np.ndarray,
) -> list[float]:
    distances = []

    for start, end in zip(
        polyline[:-1],
        polyline[1:],
    ):
        distances.append(
            _point_segment_distance(
                point,
                start,
                end,
            )
        )

    return distances


def _point_segment_distance(
    point: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
) -> float:
    segment = end - start
    length_sq = float(
        np.dot(segment, segment)
    )

    if length_sq == 0:
        return float(
            np.linalg.norm(
                point - start
            )
        )

    t = np.dot(
        point - start,
        segment,
    ) / length_sq
    t = np.clip(t, 0.0, 1.0)
    projection = start + t * segment
    return float(
        np.linalg.norm(
            point - projection
        )
    )


def _project_point(
    point,
    view: str,
) -> np.ndarray:
    i, j = VIEW_MAP[view]
    array = np.asarray(
        point,
        dtype=float,
    )
    return array[[i, j]]


def _project_vector(
    vector,
    view: str,
) -> np.ndarray:
    return _project_point(
        vector,
        view,
    )


def _screen_rotation_axis(
    view: str,
) -> int:
    axes = set(
        VIEW_MAP[view]
    )
    for axis in range(3):
        if axis not in axes:
            return axis
    raise ValueError(
        f"Invalid view: {view}"
    )


def _snap_drag_coordinate(
    value: float,
) -> float:
    return float(
        np.round(value)
    )




