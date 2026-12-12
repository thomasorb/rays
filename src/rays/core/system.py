"""
Optical system: a source, components and detectors, traced together.

Typical use::

    system = OpticalSystem()
    system.set_source(CircularBundleSource(...))
    system.add(PlateBeamSplitter(...), Mirror(...), Detector(...))
    rays = system.trace()
    system.detector_by_name("DET1").intensity
"""

from __future__ import annotations

import numpy as np

from .tracing import Ray, RayBundle, Tracer


class OpticalSystem:
    def __init__(self):
        self.tracer = Tracer()
        #: Surfaces the tracer can hit (interfaces, mirrors, ...).
        self.elements = []
        #: Detectors (also registered in the tracer).
        self.detectors = []
        #: Components as added by the user (plates, corner cubes, ...).
        self.components = []
        self.source = None
        self.last_rays = []

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    def set_source(self, source):
        self.source = source

    def add(self, *components):
        """
        Add components. Each one registers its own surfaces through
        ``component.add_to_system(self)``.
        """
        for component in components:
            component.add_to_system(self)
            self.components.append(component)
        return self

    def add_element(self, element):
        """Register a single surface in the tracer."""
        self.elements.append(element)
        self.tracer.add_element(element)

    def add_detector(self, detector):
        self.detectors.append(detector)
        self.tracer.add_element(detector)

    def component_by_name(self, name):
        for component in self.components:
            if component.name == name:
                return component
        raise KeyError(f"No component named {name!r}")

    def detector_by_name(self, name):
        for detector in self.detectors:
            if detector.name == name:
                return detector
        raise KeyError(f"No detector named {name!r}")

    # ------------------------------------------------------------------
    # Tracing
    # ------------------------------------------------------------------

    def clear_detectors(self):
        for detector in self.detectors:
            detector.clear()

    def clear(self):
        self.clear_detectors()
        self.last_rays = []

    def randomize_wavefront_errors(self):
        for element in self.elements:
            element.randomize_wavefront_error()

    def trace(self, progress=None) -> list:
        """
        Emit the source rays and trace them; detectors are cleared first.

        ``progress`` is an optional wrapper around the iterable of source
        rays, for example ``tqdm.tqdm``.
        Returns all finished rays (also kept in ``self.last_rays``).
        """
        if self.source is None:
            raise RuntimeError("No source defined.")
        self.clear()

        emitted = self.source.emit()
        if isinstance(emitted, Ray):
            emitted = RayBundle([emitted])
        if not isinstance(emitted, RayBundle):
            raise TypeError(f"Unsupported emitted object: {type(emitted)}")

        source_rays = progress(emitted) if progress is not None else emitted
        all_rays = []
        for ray in source_rays:
            all_rays.extend(self.tracer.trace(ray))

        self.last_rays = all_rays
        return all_rays

    def run_monte_carlo(self, n_iter: int, detector1, detector2):
        """
        Trace ``n_iter`` times, drawing new wavefront errors each time.
        Returns the intensities of the two detectors as two arrays.
        """
        det1, det2 = [], []
        for _ in range(n_iter):
            self.randomize_wavefront_errors()
            self.trace()
            det1.append(detector1.intensity)
            det2.append(detector2.intensity)
        return np.asarray(det1), np.asarray(det2)

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------

    @property
    def total_intensity(self) -> float:
        """Sum of coherent detector intensities."""
        return sum(detector.intensity for detector in self.detectors)

    @property
    def total_power(self) -> float:
        """Sum of incoherent detector powers."""
        return sum(detector.power for detector in self.detectors)

    @property
    def n_rays(self) -> int:
        return len(self.last_rays)

    def report(self):
        print("\n=================================")
        print("      OPTICAL SYSTEM REPORT")
        print("=================================\n")
        print(f"Components : {len(self.components)}")
        print(f"Surfaces   : {len(self.elements)}")
        print(f"Detectors  : {len(self.detectors)}")
        for detector in self.detectors:
            detector.report()
