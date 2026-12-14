"""3D meshes of every component type (skipped without pyvista)."""

import pytest

pv = pytest.importorskip("pyvista")

from conftest import DATA  # noqa: E402


def test_every_component_type_is_meshed():
    from rays.core.components import component_class, component_names
    from rays.viz3d.scene import component_meshes

    for name in component_names():
        component = component_class(name)(name=name)
        meshes = component_meshes(component)
        assert meshes["surfaces"], name
        for mesh in meshes["surfaces"]:
            assert mesh.n_cells > 0
        assert meshes["edges"] is not None


def test_scene_renders_off_screen():
    from rays.core.layout import Layout
    from rays.viz3d import build_scene

    layout = Layout.load_json(DATA / "yang.json")
    system = layout.build_system()
    rays = system.trace()
    plotter = pv.Plotter(off_screen=True, window_size=(200, 150))
    build_scene(plotter, system, rays=rays, source=layout.source)
    image = plotter.screenshot(return_img=True)
    plotter.close()
    assert image.shape == (150, 200, 3)
    assert image.std() > 0
