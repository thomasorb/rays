"""
Batches of rays, traced together with numpy.

A :class:`RayBatch` stores N rays as arrays ("structure of arrays"): every
operation of the tracer and of the optical elements acts on all rays of a
batch at once, which is what makes tracing fast in pure Python.

A batch shares a :class:`TraceContext` with every batch derived from it
(children, subsets). The context holds

* ``media``: the table mapping materials to the integer ids stored in
  ``RayBatch.medium`` (materials compare by value, see
  :class:`~rays.core.materials.Material`);
* ``volumes``: the same for thick elements (``RayBatch.volume``, -1 when
  the ray is outside any volume);
* ``history``: the tree of all rays created during a trace (used to
  rebuild paths and branch names, see :class:`TraceHistory`).
"""

from __future__ import annotations

import numpy as np

from ..materials import AIR
from ..units import LENGTH_UNIT_M

#: Values of ``RayBatch.label``: how a ray was created.
LABEL_SOURCE, LABEL_REFLECTED, LABEL_TRANSMITTED = 0, 1, 2
_LABEL_TEXT = {LABEL_REFLECTED: "R", LABEL_TRANSMITTED: "T"}


def polarization_basis(directions):
    """
    Horizontal and vertical unit vectors ``(h, v)`` transverse to unit
    ``directions`` (N, 3). "Vertical" is the part of +y orthogonal to the
    ray (+z for a ray along y), "horizontal" is ``v × k``, so that
    ``(h, v, k)`` is right-handed.
    """
    directions = np.atleast_2d(directions)
    up = np.tile([0.0, 1.0, 0.0], (len(directions), 1))
    along_y = np.abs(directions[:, 1]) > 0.999
    up[along_y] = [0.0, 0.0, 1.0]
    v = up - np.einsum("ij,ij->i", up, directions)[:, None] * directions
    v /= np.linalg.norm(v, axis=1)[:, None]
    h = np.cross(v, directions)
    return h, v


def jones_vector(angle_deg: float = 0.0, ellipticity_deg: float = 0.0) -> np.ndarray:
    """
    Jones vector (h, v components) of a polarization ellipse: ``angle_deg``
    from horizontal towards vertical, ``ellipticity_deg`` = ±45 for
    circular light (+: counter-clockwise seen facing the source).
    """
    psi, chi = np.radians(angle_deg), np.radians(ellipticity_deg)
    return np.array(
        [
            np.cos(psi) * np.cos(chi) - 1j * np.sin(psi) * np.sin(chi),
            np.sin(psi) * np.cos(chi) + 1j * np.cos(psi) * np.sin(chi),
        ]
    )


class _Table:
    """Objects <-> integer ids; objects are matched with ``==``."""

    def __init__(self, items=()):
        self.items = []
        self._ids = {}
        for item in items:
            self.id(item)

    def id(self, item) -> int:
        try:
            return self._ids[item]
        except KeyError:
            self._ids[item] = len(self.items)
            self.items.append(item)
            return len(self.items) - 1

    def __getitem__(self, index):
        return self.items[index]


class MediaTable(_Table):
    """Materials met during a trace; id 0 is always air."""

    def __init__(self):
        super().__init__([AIR])

    def n(self, ids: np.ndarray, wavelengths: np.ndarray) -> np.ndarray:
        """Refractive index of each ray's medium at its wavelength."""
        result = np.empty(len(ids))
        for medium in np.unique(ids):
            mask = ids == medium
            result[mask] = self.items[medium].n(wavelengths[mask])
        return result


class TraceHistory:
    """
    Every ray created during a trace, as a tree of *nodes*.

    A node is one straight piece of a ray: it starts at the source or just
    after an interaction (``start``) and ends at the next surface it hits
    (``end``, NaN if it never hit anything). ``parent`` links a child to
    the ray it was split from; ``label`` says whether it was reflected or
    transmitted. Nodes are stored in chunks while tracing and joined on
    first read.
    """

    def __init__(self):
        self._chunks = []  # (parent, label, sample, start)
        self._ends = []  # (nodes, points)
        self._count = 0
        self._cache = None

    def __len__(self):
        return self._count

    def add(self, rays: "RayBatch"):
        """Create one node per ray of ``rays`` and store their ids in ``rays.node``."""
        n = len(rays)
        rays.node = np.arange(self._count, self._count + n)
        self._chunks.append(
            (rays.parent.copy(), rays.label.copy(), rays.sample.copy(), rays.origin.copy())
        )
        self._count += n
        self._cache = None

    def set_end(self, nodes, points):
        self._ends.append((np.asarray(nodes).copy(), np.asarray(points).copy()))
        self._cache = None

    def _arrays(self):
        if self._cache is None:
            if self._chunks:
                parent, label, sample, start = (
                    np.concatenate(column) for column in zip(*self._chunks)
                )
            else:
                parent = label = sample = np.zeros(0, dtype=int)
                start = np.zeros((0, 3))
            end = np.full((self._count, 3), np.nan)
            for nodes, points in self._ends:
                end[nodes] = points
            self._cache = (parent, label, sample, start, end)
        return self._cache

    def lineage(self, node: int) -> list[int]:
        """Nodes from the source ray down to ``node``."""
        parent = self._arrays()[0]
        chain = []
        while node >= 0:
            chain.append(int(node))
            node = parent[node]
        return chain[::-1]

    def path(self, node: int) -> np.ndarray:
        """Vertices ``(M, 3)`` of the full path leading to ``node``."""
        _, _, _, start, end = self._arrays()
        points = []
        for i in self.lineage(node):
            points.append(start[i])
            if not np.isnan(end[i, 0]):
                points.append(end[i])
        return np.array(points)

    def branch_id(self, node: int) -> str:
        """Branch name such as ``"root.17.T.R"``."""
        _, label, sample, _, _ = self._arrays()
        chain = self.lineage(node)
        text = f"root.{sample[chain[0]]}"
        return text + "".join("." + _LABEL_TEXT[label[i]] for i in chain[1:])


class TraceContext:
    def __init__(self):
        self.media = MediaTable()
        self.volumes = _Table()
        self.history = TraceHistory()


class RayBatch:
    """
    N rays as arrays (lengths in mm, wavelengths in metres):

    ``origin``, ``direction`` (N, 3); ``wavelength``; complex ``amplitude``
    (including interface phases, not the propagation phase); unit complex
    ``polarization`` vector (N, 3), orthogonal to the direction, so that the
    electric field is ``amplitude · exp(2iπ·OPL/λ) · polarization``;
    ``initial_intensity`` of the source ray; ``opl`` and ``length`` (optical
    and geometric path lengths); ``generation`` (number of splits);
    ``sample`` (source-sample index: rays of one sample are coherent);
    ``source`` (index of the emitting source, when a system has several);
    ``medium`` and ``volume`` ids (see :class:`TraceContext`); ``node``,
    ``parent`` and ``label`` (see :class:`TraceHistory`); ``reason``, the
    termination reason (None while the ray is alive).
    """

    ARRAYS = (
        "origin", "direction", "wavelength", "amplitude", "polarization",
        "initial_intensity",
        "opl", "length", "generation", "sample", "source", "medium", "volume",
        "node", "parent", "label", "reason",
    )

    def __init__(
        self,
        origin,
        direction,
        wavelength=632.8e-9,
        amplitude=1.0,
        sample=None,
        context: TraceContext | None = None,
        polarization=None,
    ):
        self.origin = np.array(origin, dtype=float).reshape(-1, 3)
        n = len(self.origin)
        direction = np.broadcast_to(np.asarray(direction, dtype=float), (n, 3))
        self.direction = direction / np.linalg.norm(direction, axis=1)[:, None]
        self.wavelength = np.broadcast_to(np.asarray(wavelength, dtype=float), (n,)).copy()
        self.amplitude = np.broadcast_to(np.asarray(amplitude, dtype=complex), (n,)).copy()
        self.initial_intensity = np.abs(self.amplitude) ** 2
        if polarization is None:
            polarization = polarization_basis(self.direction)[0]  # horizontal
        polarization = np.broadcast_to(np.asarray(polarization, dtype=complex), (n, 3))
        self.polarization = polarization / np.linalg.norm(polarization, axis=1)[:, None]
        self.opl = np.zeros(n)
        self.length = np.zeros(n)
        self.generation = np.zeros(n, dtype=int)
        self.sample = np.arange(n) if sample is None else np.asarray(sample, dtype=int)
        self.source = np.zeros(n, dtype=int)
        self.medium = np.zeros(n, dtype=int)  # air
        self.volume = np.full(n, -1)
        self.node = np.full(n, -1)
        self.parent = np.full(n, -1)
        self.label = np.full(n, LABEL_SOURCE)
        self.reason = np.full(n, None, dtype=object)
        self.context = context or TraceContext()

    @classmethod
    def from_rays(cls, rays, context: TraceContext | None = None) -> "RayBatch":
        """Batch made of :class:`~rays.core.tracing.Ray` objects (one sample each)."""
        rays = list(rays)
        batch = cls(
            [ray.origin for ray in rays],
            [ray.direction for ray in rays],
            [ray.wavelength for ray in rays],
            [ray.complex_amplitude for ray in rays],
            sample=np.arange(len(rays)),
            context=context,
            polarization=[
                polarization_basis(ray.direction)[0][0]
                if ray.polarization is None
                else ray.polarization
                for ray in rays
            ],
        )
        batch.medium = np.array(
            [batch.context.media.id(ray.current_material) for ray in rays], dtype=int
        )
        return batch

    # ------------------------------------------------------------------
    # Containers
    # ------------------------------------------------------------------

    def __len__(self):
        return len(self.origin)

    def take(self, index) -> "RayBatch":
        """Copy of the rays selected by an index array or a boolean mask."""
        subset = object.__new__(RayBatch)
        for name in self.ARRAYS:
            setattr(subset, name, getattr(self, name)[index].copy())
        subset.context = self.context
        return subset

    @staticmethod
    def concatenate(batches, context: TraceContext) -> "RayBatch":
        batches = [batch for batch in batches if len(batch)]
        joined = object.__new__(RayBatch)
        for name in RayBatch.ARRAYS:
            if batches:
                value = np.concatenate([getattr(batch, name) for batch in batches])
            else:
                value = RayBatch([], [0, 0, 1]).__dict__[name]
            setattr(joined, name, value)
        joined.context = context
        return joined

    # ------------------------------------------------------------------
    # Physics
    # ------------------------------------------------------------------

    @property
    def n(self) -> np.ndarray:
        """Refractive index of the medium of each ray."""
        return self.context.media.n(self.medium, self.wavelength)

    def advance(self, distance):
        """Move the rays by ``distance`` (mm, scalar or per ray) in their medium."""
        self.origin = self.origin + np.asarray(distance)[..., None] * self.direction
        self.length = self.length + distance
        self.opl = self.opl + distance * self.n

    @property
    def intensity(self) -> np.ndarray:
        return np.abs(self.amplitude) ** 2

    @property
    def relative_intensity(self) -> np.ndarray:
        """Intensity relative to the source ray each ray descends from."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(
                self.initial_intensity > 0, self.intensity / self.initial_intensity, 0.0
            )

    @property
    def field(self) -> np.ndarray:
        """Complex scalar field: amplitude × exp(2iπ·OPL/λ)."""
        phase = 2 * np.pi * self.opl * LENGTH_UNIT_M / self.wavelength
        return self.amplitude * np.exp(1j * phase)

    @property
    def field_vector(self) -> np.ndarray:
        """Electric field vectors (N, 3): ``field × polarization``."""
        return self.field[:, None] * self.polarization

    @property
    def alive(self) -> np.ndarray:
        return np.equal(self.reason, None)

    def apply_jones(self, new_fields):
        """
        Replace the polarization of every ray by ``new_fields`` (N, 3), the
        image of its unit polarization vector by an optical element. The
        intensity changes by |new|², and the phase of the projection of the
        new field on the old polarization goes into the scalar amplitude,
        so that a non-polarizing element only changes the amplitude.
        """
        new_fields = np.asarray(new_fields, dtype=complex)
        norm = np.linalg.norm(new_fields, axis=1)
        projection = np.einsum("ij,ij->i", self.polarization.conj(), new_fields)
        phase = np.where(np.abs(projection) > 1e-12, projection / np.abs(projection + 0j), 1.0)
        safe = np.where(norm > 0, norm, 1.0)
        self.amplitude = self.amplitude * norm * phase
        self.polarization = np.where(
            norm[:, None] > 0, new_fields / (safe * phase)[:, None], self.polarization
        )

    def stop(self, mask, reason: str):
        """Stop the selected rays that are still alive."""
        self.reason[np.asarray(mask) & self.alive] = reason

    def spawn(
        self, index, direction, amplitude_factor, label, medium, volume, polarization=None
    ) -> "RayBatch":
        """
        Children of the rays ``index`` (e.g. their reflections): new
        direction, amplitude multiplied by ``amplitude_factor``, new
        ``polarization`` (default: unchanged), one more generation. They are
        not yet in the history.
        """
        children = self.take(index)
        children.direction = np.broadcast_to(direction, children.direction.shape).copy()
        children.amplitude = children.amplitude * amplitude_factor
        if polarization is not None:
            children.polarization = np.asarray(polarization, dtype=complex).copy()
        children.generation = children.generation + 1
        children.parent = self.node[index]
        children.node = np.full(len(children), -1)
        children.label = np.full(len(children), label)
        children.medium = np.broadcast_to(medium, (len(children),)).copy()
        children.volume = np.broadcast_to(volume, (len(children),)).copy()
        children.reason = np.full(len(children), None, dtype=object)
        return children
