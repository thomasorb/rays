"""
Matplotlib drawings of components, rays and results.

Everything is projected on one of three planes, ``"xy"``, ``"xz"`` or
``"yz"``. Components are drawn from their geometry only
(:meth:`~rays.core.components.Component.outlines`), so new component types
are drawn without any change here.
"""

from __future__ import annotations

import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.collections import LineCollection

from ..core.config import config
from ..core.tracing import Ray
from ..core.optics.volumes import OpticalVolume
from .style import component_color, style

VIEW_MAP = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}


def view_axes(view: str) -> tuple[int, int]:
    try:
        return VIEW_MAP[view]
    except KeyError:
        raise ValueError(f"Unknown view {view!r}; expected one of {list(VIEW_MAP)}")


def _axes(ax, figsize=None):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


# ======================================================================
# Rays
# ======================================================================


def ray_norm() -> colors.Normalize:
    """Log colour scale of the relative intensity, from the tracing threshold to 1."""
    return colors.LogNorm(vmin=config.MIN_RELATIVE_INTENSITY, vmax=1.0)


def ray_color(ray):
    """Colour of a ray from its intensity relative to its source ray."""
    intensity = max(ray.relative_intensity, config.MIN_RELATIVE_INTENSITY)
    return colormaps[style.RAY_COLORMAP](ray_norm()(intensity))


def plot_ray(ray, view: str = "xz", ax=None, **kwargs):
    ax = _axes(ax)
    i, j = view_axes(view)
    path = np.asarray(ray.path)
    options = dict(lw=1.5, color=ray_color(ray), alpha=style.RAY_ALPHA, zorder=1)
    options.update(kwargs)
    ax.plot(path[:, i], path[:, j], "-", **options)
    return ax


# ======================================================================
# Components
# ======================================================================


def plot_component(component, view: str = "xz", ax=None, color=None, label=True):
    """
    Draw a component: its surface outlines, the glass between the faces of a
    thick element, and the clear aperture of a corner cube.
    """
    ax = _axes(ax)
    i, j = view_axes(view)
    color = color or component_color(type(component).__name__)
    outlines = component.outlines()

    if isinstance(component, OpticalVolume):
        # Glass between the faces.
        for polygon in component.fill_polygons():
            ax.fill(polygon[:, i], polygon[:, j], color=color, alpha=0.15, lw=0, zorder=5)
        for outline in outlines:
            ax.plot(outline[:, i], outline[:, j], color=color, linewidth=2, zorder=20)
    else:
        for outline in outlines:
            ax.plot(outline[:, i], outline[:, j], color=color, linewidth=3, zorder=20)

    if hasattr(component, "aperture_circle"):
        circle = component.aperture_circle()
        ax.plot(circle[:, i], circle[:, j], "--", color="cyan", linewidth=1.5,
                alpha=0.8, zorder=25)
        ax.plot(component.position[i], component.position[j], marker="+",
                color="cyan", markersize=8, zorder=30)

    if label:
        center = np.asarray(component.position)
        ax.text(center[i], center[j], component.name, fontsize=8, ha="center", zorder=30)
    return ax


def ray_colors(intensity, color=None) -> np.ndarray:
    """
    RGBA colours of rays of relative ``intensity``: the intensity colour map
    or, with a ``color`` (e.g. the source's), that colour faded with the
    intensity (log scale, like the colour map).
    """
    level = ray_norm()(np.maximum(intensity, config.MIN_RELATIVE_INTENSITY))
    if color is None:
        return colormaps[style.RAY_COLORMAP](level)
    rgba = np.tile(colors.to_rgba(color), (len(level), 1))
    rgba[:, 3] = 0.15 + 0.85 * np.clip(level, 0, 1)
    return rgba


def plot_rays(rays, view: str = "xz", ax=None, color=None, **kwargs):
    """
    Draw many rays at once (one LineCollection, much faster than
    :func:`plot_ray` in a loop). Returns the projected paths. ``color``:
    one colour for every ray (faded with intensity) instead of the colour map.
    """
    ax = _axes(ax)
    i, j = view_axes(view)
    rays = [rays] if isinstance(rays, Ray) else rays
    paths = [np.asarray(ray.path)[:, [i, j]] for ray in rays]
    if not paths:
        return paths
    ray_rgba = ray_colors([ray.relative_intensity for ray in rays], color)
    if color is not None:
        ray_rgba[:, 3] *= style.RAY_ALPHA
    # Rays that left the system are dashed, so that leaks stand out.
    escaped = np.array([ray.termination_reason == "left the system" for ray in rays])
    for selection, linestyle in ((~escaped, "solid"), (escaped, "dashed")):
        if not selection.any():
            continue
        options = dict(
            colors=ray_rgba[selection],
            linewidths=1.5,
            linestyles=linestyle,
            alpha=None if color is not None else style.RAY_ALPHA,
            zorder=1,
        )
        options.update(kwargs)
        ax.add_collection(
            LineCollection([p for p, keep in zip(paths, selection) if keep], **options)
        )
    ax.autoscale_view()
    return paths


def plot_system(system, rays=None, view: str = "xz", figsize=(8, 6), ax=None):
    """Draw every component of an ``OpticalSystem`` and, optionally, rays."""
    ax = _axes(ax, figsize)
    for component in system.components:
        plot_component(component, view=view, ax=ax)
    if rays is not None:
        plot_rays(rays, view=view, ax=ax)
    ax.grid(True)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{view[0].upper()} [mm]")
    ax.set_ylabel(f"{view[1].upper()} [mm]")
    return ax.figure, ax


def plot_system_3views(system, rays=None, figsize=(15, 5)):
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    for ax, view in zip(axes, VIEW_MAP):
        plot_system(system, rays, view=view, ax=ax)
        ax.set_title(view.upper())
    fig.tight_layout()
    return fig, axes


# ======================================================================
# Results
# ======================================================================


def plot_detector_spots(detector, ax=None):
    """Spot diagram of the hits of a detector (local coordinates, mm)."""
    ax = _axes(ax)
    positions = detector.positions
    ax.scatter(positions[:, 0], positions[:, 1], s=2)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title(detector.name)
    ax.axis("equal")
    ax.grid(True)
    return ax.figure, ax


def plot_opl_histogram(opls, ax=None, bins=50):
    ax = _axes(ax)
    ax.hist(opls, bins=bins)
    ax.set_xlabel("Optical path length [mm]")
    ax.set_ylabel("Count")
    return ax.figure, ax


def plot_phase_histogram(phases, ax=None, bins=50):
    ax = _axes(ax)
    ax.hist(phases, bins=bins)
    ax.set_xlabel("Phase [rad]")
    ax.set_ylabel("Count")
    return ax.figure, ax


def plot_wavefront_error(error, npts: int = 256, cmap: str = "RdBu_r", ax=None):
    """Map of a wavefront error that provides ``opd_map`` (e.g. Zernike)."""
    ax = _axes(ax, figsize=(6, 5))
    x, y, opd = error.opd_map(npts)
    image = ax.imshow(
        opd * 1e9, origin="lower", extent=[x[0], x[-1], y[0], y[-1]], cmap=cmap
    )
    ax.figure.colorbar(image, ax=ax, label="OPD [nm]")
    if hasattr(error, "statistics"):
        stats = error.statistics()
        ax.set_title(f"PV={stats['pv_nm']:.1f} nm   RMS={stats['rms_nm']:.1f} nm")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_aspect("equal")
    return ax.figure, ax
