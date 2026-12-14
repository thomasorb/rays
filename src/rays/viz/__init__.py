"""Matplotlib drawings of systems, rays and results."""

from .style import COMPONENT_COLORS, component_color, style
from .views import (
    VIEW_MAP,
    plot_component,
    plot_detector_spots,
    plot_opl_histogram,
    plot_phase_histogram,
    plot_ray,
    plot_rays,
    plot_system,
    plot_system_3views,
    plot_wavefront_error,
    ray_color,
    ray_norm,
    view_axes,
)

__all__ = [
    "COMPONENT_COLORS",
    "VIEW_MAP",
    "component_color",
    "plot_component",
    "plot_detector_spots",
    "plot_opl_histogram",
    "plot_phase_histogram",
    "plot_ray",
    "plot_rays",
    "plot_system",
    "plot_system_3views",
    "plot_wavefront_error",
    "ray_color",
    "ray_norm",
    "style",
    "view_axes",
]
