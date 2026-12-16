"""
Bank of catalogue parts (Thorlabs, Edmund...).

A part is a JSON entry that fixes the component type and its parameters
(geometry, material, coating curves by name, see
:mod:`rays.core.optics.coatings`), plus free-form ``specs`` (the catalogue
characteristics, for display), a ``status`` telling which values are measured,
specified or still to verify, and the product ``url``.

Files: ``rays/data/parts/*.json`` (shipped) and ``~/.config/rays/parts/*.json``
(user additions, same format, override the shipped ids)::

    {"vendor": "Thorlabs",
     "parts":   [{"id": ..., "description": ..., "component_type": ...,
                  "params": {...}, "specs": {...}, "status": {...}, "url": ...}],
     "sources": [{"id": ..., "description": ..., "source": {SourceSpec fields}, ...}]}
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "parts"
USER_DIR = Path.home() / ".config" / "rays" / "parts"


@dataclass
class Part:
    id: str
    vendor: str
    description: str = ""
    #: Component type name, or "" for a source preset.
    component_type: str = ""
    params: dict = field(default_factory=dict)
    #: SourceSpec fields for a source preset.
    source: dict = field(default_factory=dict)
    specs: dict = field(default_factory=dict)
    status: dict = field(default_factory=dict)
    url: str = ""

    @property
    def is_source(self) -> bool:
        return not self.component_type

    @property
    def label(self) -> str:
        return f"{self.vendor} {self.id}: {self.description}"

    def summary(self) -> str:
        """Multi-line text of the characteristics."""
        lines = [self.label]
        for key, value in self.specs.items():
            lines.append(f"  {key}: {value}")
        for key, value in self.status.items():
            lines.append(f"  [{key}: {value}]")
        if self.url:
            lines.append(f"  {self.url}")
        return "\n".join(lines)


_PARTS: dict[str, Part] | None = None


def _load_file(path: Path, parts: dict[str, Part]):
    data = json.loads(path.read_text())
    vendor = data.get("vendor", "")
    for entry in data.get("parts", []) + data.get("sources", []):
        entry = dict(entry)
        entry.setdefault("vendor", vendor)
        entry.pop("cart", None)
        part = Part(**{k: v for k, v in entry.items() if k in Part.__dataclass_fields__})
        parts[part.id] = part


def _load() -> dict[str, Part]:
    global _PARTS
    if _PARTS is None:
        parts: dict[str, Part] = {}
        for folder in (DATA_DIR, USER_DIR):
            if folder.is_dir():
                for path in sorted(folder.glob("*.json")):
                    try:
                        _load_file(path, parts)
                    except (OSError, ValueError, TypeError) as exc:
                        print(f"rays: cannot read parts file {path}: {exc}")
        _PARTS = parts
    return _PARTS


def reload():
    global _PARTS
    _PARTS = None


def part_ids(component_type: str | None = None, sources: bool = False) -> list[str]:
    """Ids of the components (of one type), or of the source presets."""
    return sorted(
        pid for pid, part in _load().items()
        if part.is_source == sources
        and (component_type is None or part.component_type == component_type)
    )


def get_part(part_id: str) -> Part:
    try:
        return _load()[part_id]
    except KeyError:
        raise KeyError(f"Unknown part {part_id!r}; known: {sorted(_load())}") from None


def component_spec(part_id: str, name: str | None = None, position=None,
                   rotation_deg=None, **overrides):
    """A :class:`~rays.core.layout.ComponentSpec` built from a part."""
    from .layout import ComponentSpec

    part = get_part(part_id)
    if part.is_source:
        raise ValueError(f"{part_id} is a source preset, use source_spec().")
    params = {**part.params, **overrides}
    return ComponentSpec(
        component_type=part.component_type,
        name=name or part.id,
        position=list(position if position is not None else [0.0, 0.0, 0.0]),
        rotation_deg=list(rotation_deg if rotation_deg is not None else [0.0, 0.0, 0.0]),
        params=params,
        part=part.id,
    )


def apply_source(part_id: str, spec):
    """Set the fields of a :class:`~rays.core.layout.SourceSpec` from a preset."""
    part = get_part(part_id)
    if not part.is_source:
        raise ValueError(f"{part_id} is not a source preset.")
    for key, value in part.source.items():
        if not hasattr(spec, key):
            raise ValueError(f"{part_id}: unknown source field {key!r}.")
        setattr(spec, key, value)
    return spec
