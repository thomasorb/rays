"""2D ray drawing."""

import matplotlib

matplotlib.use("Agg")

import numpy as np

from rays.core.layout import Layout, SourceSpec
from rays.viz.views import ray_segments


def _traced():
    layout = Layout(source=SourceSpec(kind="bundle", position=[0, 0, 0], direction=[1, 0, 0],
                                      radius=2.0, n_rays=9, spectrum="blackbody",
                                      sigma_min=5000, sigma_max=10000, n_wavelengths=8))
    layout.add_part("BSW28", name="BS", position=[20, 0, 0], rotation_deg=[0, 45, 0])
    return layout.build_system().trace()


def test_segments_cover_every_ray_path_once():
    rays = _traced()
    (segments, level, escaped), = ray_segments(rays, "xz").values()
    points = np.concatenate([ray.path[:, [0, 2]] for ray in rays])
    # Same extent as the full paths, far fewer pieces, brightest = 1.
    assert np.allclose(segments.reshape(-1, 2).min(0), points.min(0), atol=0.05)
    assert np.allclose(segments.reshape(-1, 2).max(0), points.max(0), atol=0.05)
    assert len(segments) < sum(len(ray.path) - 1 for ray in rays) / 4
    assert np.isclose(level.max(), max(ray.relative_intensity for ray in rays))
    assert escaped.any()
