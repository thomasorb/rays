"""
pyvista meshes of components and rays.

Components are meshed from their geometry only, as the 2D views are: every
surface a component registers in a system (``add_to_system``) is filled
over its aperture and lifted on its sag, so curved surfaces look curved,
and the glass of a thick element is closed by a side wall between its
front and back rims. New component types are thus drawn without any change
here.
"""

from __future__ import annotations

import numpy as np
import pyvista as pv
from matplotlib import colors as mcolors

from ..core.config import config
from ..core.geometry.apertures import AnnularAperture
from ..core.optics.volumes import OpticalVolume
from ..core.tracing import Ray
from ..viz.style import component_color, source_color, style
from ..viz.views import ray_colors

#: Rings used to mesh a curved surface (a flat one needs a single fan).
CURVED_RINGS = 12
#: Colour and width of the edges of the selected component.
SELECTED_COLOR = "#ff6600"
SELECTED_LINE_WIDTH = 5
#: Actor names are "<component name>#<n>"; see :func:`component_of_actor`.
_ACTOR_SEPARATOR = "#"
#: Opacity of the glass of thick elements and of thin surfaces.
GLASS_OPACITY = 0.25
SURFACE_OPACITY = 0.6


# ======================================================================
# Surfaces
# ======================================================================


class _SurfaceCollector:
    """Stands for an ``OpticalSystem`` to list the surfaces of a component."""

    def __init__(self):
        self.surfaces = []

    def add_element(self, element):
        self.surfaces.append(element)

    add_detector = add_element


def component_surfaces(component) -> list:
    """The surfaces (elements) a component registers in a system."""
    collector = _SurfaceCollector()
    component.add_to_system(collector)
    return collector.surfaces


def _open(outline) -> np.ndarray:
    """Outline without its closing point."""
    outline = np.asarray(outline, dtype=float)
    if len(outline) > 1 and np.allclose(outline[0], outline[-1]):
        return outline[:-1]
    return outline


def _ring_mesh(inner, outer, n_rings: int, lift) -> pv.PolyData:
    """
    Quads between two matching closed local rings (inner may be a single
    point, repeated), on ``n_rings`` intermediate rings, lifted by ``lift``.
    """
    n = len(outer)
    t = np.linspace(0.0, 1.0, n_rings + 1)[:, None, None]
    grid = inner[None] + t * (outer - inner)[None]  # (rings, n, 3)
    points = lift(grid.reshape(-1, 3))
    faces = []
    for r in range(n_rings):
        for k in range(n):
            a, b = r * n + k, r * n + (k + 1) % n
            faces.append([4, a, b, b + n, a + n])
    return pv.PolyData(points, np.asarray(faces).ravel()).clean()


def surface_mesh(element) -> pv.PolyData | None:
    """Filled mesh of a single surface, or ``None`` if it has no aperture."""
    aperture = getattr(element, "aperture", None)
    if aperture is None or not hasattr(element, "_lift"):
        outline = _open(element.get_outline()) if hasattr(element, "get_outline") else None
        return _fan(outline) if outline is not None and len(outline) > 2 else None

    curved = getattr(element.surface, "curved", False)
    n_rings = CURVED_RINGS if curved else 1
    if isinstance(aperture, AnnularAperture):
        inner = _open(aperture.inner.outline())
        outer = _open(aperture.outer.outline())
        return _ring_mesh(inner, outer, n_rings, element._lift)
    outer = _open(aperture.outline())
    centre = np.repeat(outer.mean(axis=0, keepdims=True), len(outer), axis=0)
    return _ring_mesh(centre, outer, n_rings, element._lift)


def _fan(outline) -> pv.PolyData:
    """Fan of triangles from the centroid of a (convex) world outline."""
    outline = np.asarray(outline, dtype=float)
    n = len(outline)
    points = np.vstack([outline, outline.mean(axis=0)])
    faces = np.column_stack(
        [np.full(n, 3), np.arange(n), (np.arange(n) + 1) % n, np.full(n, n)]
    )
    return pv.PolyData(points, faces.ravel())


def _side_wall(front, back) -> pv.PolyData | None:
    """Quads between two matching closed rims (the edge of a plate or lens)."""
    front, back = _open(front), _open(back)
    if len(front) != len(back) or len(front) < 3:
        return None
    n = len(front)
    points = np.vstack([front, back])
    k = np.arange(n)
    faces = np.column_stack([np.full(n, 4), k, (k + 1) % n, (k + 1) % n + n, k + n])
    return pv.PolyData(points, faces.ravel())


def polylines(lines) -> pv.PolyData | None:
    """One PolyData holding several polylines."""
    lines = [np.asarray(line, dtype=float) for line in lines if len(line) > 1]
    if not lines:
        return None
    points = np.vstack(lines)
    cells, start = [], 0
    for line in lines:
        cells.extend([len(line), *range(start, start + len(line))])
        start += len(line)
    return pv.PolyData(points, lines=np.asarray(cells))


def component_meshes(component) -> dict:
    """
    Meshes of a component: ``"surfaces"`` (filled faces, list), ``"glass"``
    (side walls of a thick element, list), ``"edges"`` (outlines, PolyData)
    and ``"aperture"`` (clear aperture circle of a corner cube, or None).
    """
    surfaces = [m for m in map(surface_mesh, component_surfaces(component)) if m is not None]
    glass = []
    if isinstance(component, OpticalVolume) and len(component.interfaces) == 2:
        # Plates and lenses: close the glass between the two rims.
        wall = _side_wall(component.front.get_outline(), component.back.get_outline())
        if wall is not None:
            glass.append(wall)
    aperture = None
    if hasattr(component, "aperture_circle"):
        aperture = polylines([component.aperture_circle()])
    return {
        "surfaces": surfaces,
        "glass": glass,
        "edges": polylines(component.outlines()),
        "aperture": aperture,
    }


# ======================================================================
# Rays
# ======================================================================


def rays_mesh(rays) -> pv.PolyData | None:
    """
    Ray paths as polylines with a ``"relative_intensity"`` cell array
    (clipped to the tracing threshold, for a log colour scale).
    """
    rays = [rays] if isinstance(rays, Ray) else list(rays or ())
    rays = [ray for ray in rays if len(ray.path) > 1]
    mesh = polylines([ray.path for ray in rays])
    if mesh is None:
        return None
    mesh.cell_data["relative_intensity"] = np.maximum(
        [ray.relative_intensity for ray in rays], config.MIN_RELATIVE_INTENSITY
    )
    return mesh


# ======================================================================
# Scene
# ======================================================================


def _add_rays(plotter, rays, color=None):
    """Rays coloured by intensity (colour map) or in one ``color`` faded
    with the intensity."""
    mesh = rays_mesh(rays)
    if mesh is None:
        return
    if color is not None:
        rgba = ray_colors(mesh.cell_data["relative_intensity"], color)
        rgba[:, 3] = np.maximum(rgba[:, 3], 0.35)
        mesh.cell_data["rgba"] = (rgba * 255).astype(np.uint8)
        plotter.add_mesh(
            mesh, scalars="rgba", rgba=True, line_width=1.5, show_scalar_bar=False,
            pickable=False,
        )
        return
    plotter.add_mesh(
        mesh,
        scalars="relative_intensity",
        cmap=style.RAY_COLORMAP,
        log_scale=True,
        clim=[config.MIN_RELATIVE_INTENSITY, 1.0],
        # Thin 2D lines are faint at the 2D opacity: keep them visible.
        opacity=max(style.RAY_ALPHA, 0.35),
        line_width=1.5,
        show_scalar_bar=False,
        pickable=False,
    )


def component_of_actor(plotter, actor) -> str | None:
    """Name of the component an actor of :func:`build_scene` belongs to."""
    for name, candidate in plotter.renderer.actors.items():
        if candidate is actor and _ACTOR_SEPARATOR in name:
            return name.rsplit(_ACTOR_SEPARATOR, 1)[0]
    return None


def build_scene(
    plotter, system, rays=None, source=None, labels=True, selected=None,
    color_of=component_color, label_color=None, source_labels=None,
):
    """
    Add every component of ``system``, the source (any object with
    ``position`` and ``direction``, e.g. a ``SourceSpec``, or a list of them,
    named by ``source_labels``) and ``rays`` to
    a ``pyvista.Plotter``. The component named ``selected`` is outlined.
    Only the components can be picked (see :func:`component_of_actor`).
    ``color_of(type_name)`` gives the colour of a component type and
    ``label_color`` the colour of the labels (default: pyvista's).
    Returns the plotter.
    """
    label_points, label_names = [], []
    for component in system.components:
        color = mcolors.to_hex(color_of(type(component).__name__))
        meshes = component_meshes(component)
        is_volume = isinstance(component, OpticalVolume)
        count = iter(range(1_000_000))

        def add(mesh, **options):
            plotter.add_mesh(
                mesh, name=f"{component.name}{_ACTOR_SEPARATOR}{next(count)}", **options
            )

        for mesh in meshes["surfaces"]:
            add(
                mesh, color=color, smooth_shading=True,
                opacity=GLASS_OPACITY if is_volume else SURFACE_OPACITY,
            )
        for mesh in meshes["glass"]:
            add(mesh, color=color, opacity=GLASS_OPACITY, smooth_shading=True)
        if meshes["edges"] is not None:
            if selected is not None and component.name == selected:
                add(meshes["edges"], color=SELECTED_COLOR, line_width=SELECTED_LINE_WIDTH)
            else:
                add(meshes["edges"], color=color, line_width=2)
        if meshes["aperture"] is not None:
            add(meshes["aperture"], color="cyan", line_width=1)
        if component.name:
            label_points.append(np.asarray(component.position, dtype=float))
            label_names.append(component.name)

    if source is None:
        sources = []
    else:
        sources = list(source) if isinstance(source, (list, tuple)) else [source]
    colors = [source_color(spec, index) for index, spec in enumerate(sources)]
    for index, spec in enumerate(sources):
        position = np.asarray(spec.position, dtype=float)
        direction = np.asarray(spec.direction, dtype=float)
        direction = direction / (np.linalg.norm(direction) or 1.0)
        plotter.add_mesh(
            pv.Sphere(radius=1.0, center=position), color=colors[index] or "gold",
            pickable=False,
        )
        plotter.add_mesh(
            pv.Arrow(start=position, direction=direction, scale=10.0),
            color=colors[index] or "goldenrod", pickable=False,
        )
        label_points.append(position)
        if source_labels is not None:
            label_names.append(source_labels[index])
        else:
            label_names.append("SRC" if index == 0 else f"SRC{index + 1}")

    rays = [rays] if isinstance(rays, Ray) else list(rays or ())
    groups = {}
    for ray in rays:
        groups.setdefault(getattr(ray, "source_index", 0), []).append(ray)
    for index, group in groups.items():
        _add_rays(plotter, group, colors[index] if index < len(colors) else None)

    if labels and label_points:
        actor = plotter.add_point_labels(
            np.array(label_points), label_names, font_size=11, point_size=1,
            shape=None, show_points=False, always_visible=True,
            **({} if label_color is None else {"text_color": label_color}),
        )
        actor.SetPickable(False)
    return plotter


def show(system, rays=None, source=None, labels=True, **plotter_options):
    """Open the scene in a standalone interactive pyvista window."""
    plotter = pv.Plotter(**plotter_options)
    build_scene(plotter, system, rays=rays, source=source, labels=labels)
    plotter.add_axes()
    plotter.show()
    return plotter
