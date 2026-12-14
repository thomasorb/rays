"""
Non-sequential tracing engine, vectorised over rays.

The tracer advances all live rays together, one *step* at a time:

1. distance from every ray to every surface (one numpy call per surface);
2. each ray goes to its nearest surface (element order does not matter);
3. the rays are grouped by the surface they hit and each surface turns its
   group into children (reflected, transmitted) and/or stops them;
4. the children form the live rays of the next step.

A step therefore handles one generation of the whole ray tree; a typical
Michelson needs about 15 steps whatever the number of source rays.
"""

from __future__ import annotations

import numpy as np

from .. import logger
from ..config import config
from .batch import RayBatch
from .ray import TracedRays


class Tracer:
    def __init__(self):
        self.elements = []

    def add_element(self, element):
        self.elements.append(element)

    # ------------------------------------------------------------------

    def nearest_hits(self, rays: RayBatch):
        """Index of the nearest element hit by each ray (-1: none) and its distance."""
        if not self.elements:
            return np.full(len(rays), -1), np.full(len(rays), np.inf)
        distances = np.stack(
            [element.intersect(rays.origin, rays.direction) for element in self.elements]
        )
        nearest = np.argmin(distances, axis=0)
        distance = distances[nearest, np.arange(len(rays))]
        nearest[np.isinf(distance)] = -1
        return nearest, distance

    def _stop_escaping_rays(self, rays: RayBatch, nearest, distance):
        """
        A ray inside a thick element must hit one of its faces next;
        otherwise it escapes through a side and is stopped there.
        """
        for volume_id in np.unique(rays.volume[rays.volume >= 0]):
            inside = rays.volume == volume_id
            volume = rays.context.volumes[volume_id]
            ok = nearest[inside] >= 0
            points = rays.origin[inside] + np.where(ok, distance[inside], 0.0)[:, None] * rays.direction[inside]
            ok &= volume.contains_world_point(points)
            escaping = np.zeros(len(rays), dtype=bool)
            escaping[np.flatnonzero(inside)[~ok]] = True
            rays.stop(escaping, "escaped optical volume")

    # ------------------------------------------------------------------

    def trace(self, rays: RayBatch, max_interactions: int | None = None) -> TracedRays:
        """
        Trace ``rays`` and all their descendants.

        Returns every finished ray (:class:`TracedRays`, a list of
        :class:`Ray`): rays stopped by an
        element (detector, intensity threshold, ...) and rays that left the
        system. A source sample whose rays have had ``max_interactions``
        (default: ``config.MAX_INTERACTIONS_PER_RAY``) interactions in total
        is stopped.
        """
        if max_interactions is None:
            max_interactions = config.MAX_INTERACTIONS_PER_RAY
        context = rays.context
        history = context.history
        history.add(rays)

        n_samples = int(rays.sample.max()) + 1 if len(rays) else 0
        interactions = np.zeros(n_samples, dtype=int)
        finished = []
        active = rays

        while len(active):
            # Interaction budget per source sample.
            interactions += np.bincount(active.sample, minlength=n_samples)
            over_budget = interactions[active.sample] > max_interactions
            if over_budget.any():
                logger.log(f"Max interactions ({max_interactions}) reached.")
                active.stop(over_budget, "max interactions reached")

            nearest, distance = self.nearest_hits(active)
            self._stop_escaping_rays(active, nearest, distance)
            leaving = (nearest < 0) & active.alive
            active.stop(leaving, "left the system")
            # Show where rays that leave the system go (display only: path
            # lengths are not changed).
            history.set_end(
                active.node[leaving],
                active.origin[leaving]
                + config.ESCAPED_RAY_LENGTH * active.direction[leaving],
            )

            # Move the remaining rays to their surface.
            moving = active.alive
            active.advance(np.where(moving, distance, 0.0))
            history.set_end(active.node[moving], active.origin[moving])

            finished.append(active.take(~moving))
            children = []
            for index in np.unique(nearest[moving]):
                element = self.elements[index]
                hitting = active.take(moving & (nearest == index))
                element.apply_wavefront_error(hitting)
                children.append(element.interact(hitting))
                finished.append(hitting.take(~hitting.alive))
                logger.log(element.name, len(hitting), "rays")

            active = RayBatch.concatenate(children, context)
            history.add(active)

        return TracedRays(RayBatch.concatenate(finished, context))
