"""
Spectral coatings and detector responses.

A :class:`Coating` gives the power coefficients ``Rs, Rp, Ts, Tp`` of a
surface as functions of the vacuum wavelength (s and p relative to the plane
of incidence, at the angle of the data, usually 45° for a beam splitter or
0° for an AR coating: the angle dependence is not modelled). Values are
interpolated linearly in wavelength; outside the data range the edge values
are kept and :attr:`Coating.range_nm` tells what is covered.

A :class:`Response` is a detector spectral response (relative, or A/W).

Curves are CSV files (``#`` header lines ``key: value`` give ``name``,
``source``, ``notes``), read from the package's ``rays/data/coatings`` and
``rays/data/responses`` folders and from the user's
``~/.config/rays/coatings`` and ``~/.config/rays/responses``:

    # name: Thorlabs BSW30 front
    wavelength_nm, Rs, Rp, Ts, Tp
    600, 0.52, 0.47, 0.48, 0.53

Responses have two columns, ``wavelength_nm, response``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

PACKAGE_DATA = Path(__file__).resolve().parents[2] / "data"
USER_DATA = Path.home() / ".config" / "rays"


def _read_csv(path: Path) -> tuple[dict, np.ndarray]:
    meta, rows = {}, []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            key, _, value = line[1:].partition(":")
            if value:
                meta[key.strip().lower()] = value.strip()
            continue
        fields = [f for f in line.replace(";", ",").replace("\t", ",").split(",") if f.strip()]
        try:
            rows.append([float(f) for f in fields])
        except ValueError:
            continue  # column titles
    if not rows:
        raise ValueError(f"{path}: no data rows.")
    data = np.array(rows, dtype=float)
    return meta, data[np.argsort(data[:, 0])]


class Coating:
    """Spectral power coefficients of a surface (see the module docstring)."""

    def __init__(self, name, wavelength_nm, Rs, Rp, Ts, Tp, source="", notes=""):
        self.name = name
        self.wavelength_nm = np.asarray(wavelength_nm, dtype=float)
        self.curves = [np.clip(np.asarray(c, dtype=float), 0.0, 1.0) for c in (Rs, Rp, Ts, Tp)]
        for c in self.curves:
            if c.shape != self.wavelength_nm.shape:
                raise ValueError(f"Coating {name}: every curve needs one value per wavelength.")
        for r, t in ((self.curves[0], self.curves[2]), (self.curves[1], self.curves[3])):
            if np.any(r + t > 1.0 + 1e-3):
                raise ValueError(f"Coating {name}: R + T > 1.")
            excess = np.maximum(r + t - 1.0, 0.0)  # rounding in the files
            t -= excess
        self.source, self.notes = source, notes

    @classmethod
    def constant(cls, R: float, T: float, name="constant") -> "Coating":
        return cls(name, [1.0, 1e5], [R, R], [R, R], [T, T], [T, T])

    @classmethod
    def from_csv(cls, path) -> "Coating":
        path = Path(path)
        meta, data = _read_csv(path)
        if data.shape[1] < 5:
            raise ValueError(f"{path}: expected wavelength_nm, Rs, Rp, Ts, Tp.")
        if data[:, 1:5].max() > 1.5:  # percentages
            data[:, 1:5] /= 100.0
        return cls(meta.get("name", path.stem), data[:, 0], *data[:, 1:5].T,
                   source=meta.get("source", ""), notes=meta.get("notes", ""))

    @property
    def range_nm(self) -> tuple[float, float]:
        return float(self.wavelength_nm[0]), float(self.wavelength_nm[-1])

    def coefficients(self, wavelengths_m) -> tuple[np.ndarray, ...]:
        """``(Rs, Rp, Ts, Tp)`` at ``wavelengths_m`` (arrays)."""
        nm = np.atleast_1d(np.asarray(wavelengths_m, dtype=float)) * 1e9
        return tuple(np.interp(nm, self.wavelength_nm, c) for c in self.curves)

    def mean(self, wavelength_m) -> tuple[float, float]:
        """Unpolarized (R, T) at one wavelength."""
        Rs, Rp, Ts, Tp = (float(c[0]) for c in self.coefficients(wavelength_m))
        return (Rs + Rp) / 2, (Ts + Tp) / 2

    def __repr__(self):
        lo, hi = self.range_nm
        return f"Coating({self.name}, {lo:g}-{hi:g} nm)"


class Response:
    """Detector spectral response (relative or A/W), 0 outside its data."""

    def __init__(self, name, wavelength_nm, response, source="", notes="", unit=""):
        self.name = name
        self.wavelength_nm = np.asarray(wavelength_nm, dtype=float)
        self.response = np.maximum(np.asarray(response, dtype=float), 0.0)
        self.source, self.notes, self.unit = source, notes, unit

    @classmethod
    def from_csv(cls, path) -> "Response":
        path = Path(path)
        meta, data = _read_csv(path)
        return cls(meta.get("name", path.stem), data[:, 0], data[:, 1],
                   source=meta.get("source", ""), notes=meta.get("notes", ""),
                   unit=meta.get("unit", ""))

    def __call__(self, wavelengths_m) -> np.ndarray:
        nm = np.atleast_1d(np.asarray(wavelengths_m, dtype=float)) * 1e9
        return np.interp(nm, self.wavelength_nm, self.response, left=0.0, right=0.0)

    def __repr__(self):
        return f"Response({self.name})"


# ----------------------------------------------------------------------
# Registries
# ----------------------------------------------------------------------


def _folders(kind: str):
    return [PACKAGE_DATA / kind, USER_DATA / kind]


@lru_cache(maxsize=None)
def _load(kind: str) -> dict:
    factory = Coating.from_csv if kind == "coatings" else Response.from_csv
    items = {}
    for folder in _folders(kind):
        if folder.is_dir():
            for path in sorted(folder.glob("*.csv")):
                item = factory(path)
                items[item.name] = item
    return items


def reload():
    """Forget the loaded curves (after adding a file)."""
    _load.cache_clear()


def coating_names() -> list[str]:
    return sorted(_load("coatings"))


def response_names() -> list[str]:
    return sorted(_load("responses"))


def get_coating(name: str) -> Coating:
    try:
        return _load("coatings")[name]
    except KeyError:
        raise ValueError(f"Unknown coating {name!r}; known: {coating_names()}") from None


def get_response(name: str) -> Response:
    try:
        return _load("responses")[name]
    except KeyError:
        raise ValueError(f"Unknown detector response {name!r}; known: {response_names()}") from None
