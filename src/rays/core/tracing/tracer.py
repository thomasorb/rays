"""
Non-sequential tracing engine.

At each step the tracer finds the nearest surface hit by the ray among *all*
registered elements (so element order does not matter), moves the ray there
and lets the element produce the child rays.
"""

from __future__ import annotations

import numpy as np

from .. import logger
from ..config import config


class Tracer:
    def __init__(self):
        self.elements = []

    def add_element(self, element):
        self.elements.append(element)

    # ------------------------------------------------------------------

    def find_next_element(self, ray):
        """Return ``(element, distance)`` of the nearest hit, or ``(None, None)``."""
        best_distance = np.inf
        best_element = None
        for element in self.elements:
            distance = element.intersect(ray)
            if distance is not None and distance < best_distance:
                best_distance = distance
                best_element = element
        if best_element is None:
            return None, None
        return best_element, best_distance

    # ------------------------------------------------------------------

    def trace(self, initial_ray, max_interactions: int | None = None) -> list:
        """
        Trace ``initial_ray`` and all its descendants.

        Returns every finished ray: rays stopped by an element (detector,
        intensity threshold, ...) and rays that left the system. If
        ``max_interactions`` (default: ``config.MAX_INTERACTIONS_PER_RAY``)
        is reached, the rays still in flight are stopped and returned too.
        """
        if max_interactions is None:
            max_interactions = config.MAX_INTERACTIONS_PER_RAY

        active = [initial_ray]
        finished = []
        interactions = 0

        while active:
            if interactions >= max_interactions:
                logger.log(f"Max interactions ({max_interactions}) reached.")
                for ray in active:
                    ray.stop("max interactions reached")
                finished.extend(active)
                break
            interactions += 1

            ray = active.pop()
            element, distance = self.find_next_element(ray)

            # A ray inside a thick element must hit one of its faces next;
            # otherwise it escapes through a side and is stopped there.
            if ray.current_volume is not None:
                next_point = (
                    None if element is None else ray.origin + distance * ray.direction
                )
                if next_point is None or not ray.current_volume.contains_world_point(
                    next_point
                ):
                    ray.stop("escaped optical volume")
                    finished.append(ray)
                    continue

            if element is None:
                ray.stop("left the system")
                finished.append(ray)
                continue

            ray.propagate(distance)
            element.apply_wavefront_error(ray)
            logger.log(element.name, type(element).__name__, ray.branch_id)

            for child in element.interact(ray):
                (active if child.is_alive else finished).append(child)

        return finished
