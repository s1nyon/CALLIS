"""Semantic taxonomy loading and lookup utilities.

The taxonomy is the single source of truth for map-facing semantic class IDs,
human-readable names, display colours, and coarse traversability priors.  This
module intentionally has no ROS dependency: it can be used by offline tools,
training pipelines, and ROS nodes alike.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import yaml

__all__ = [
    "SemanticClass",
    "SemanticTaxonomy",
    "default_taxonomy_path",
    "load_taxonomy",
    "parse_hex_color",
    "clear_taxonomy_cache",
]

_HEX_COLOR_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")


@dataclass(frozen=True)
class SemanticClass:
    """A single semantic class definition."""

    id: int
    key: str
    name_en: str
    name_zh: str
    color_hex: str
    color_rgb: Tuple[int, int, int]
    traversable_prior: str
    trainable: bool


@dataclass(frozen=True)
class SemanticTaxonomy:
    """Immutable collection of semantic classes with lookup helpers."""

    schema_version: int
    ignore_id: int
    classes: Tuple[SemanticClass, ...]

    def by_id(self, class_id: int) -> SemanticClass:
        """Return the class whose numeric ID is ``class_id``.

        Raises:
            KeyError: If no class with that ID is present.
        """

        for semantic_class in self.classes:
            if semantic_class.id == class_id:
                return semantic_class
        raise KeyError("Unknown semantic class id: {!r}".format(class_id))

    def by_key(self, key: str) -> SemanticClass:
        """Return the class whose stable key is ``key``.

        Raises:
            KeyError: If no class with that key is present.
        """

        for semantic_class in self.classes:
            if semantic_class.key == key:
                return semantic_class
        raise KeyError("Unknown semantic class key: {!r}".format(key))

    def color_rgb(self, class_id: int) -> Tuple[int, int, int]:
        """Return the display colour for ``class_id`` as an ``(R, G, B)`` tuple."""

        return self.by_id(class_id).color_rgb

    def name_en(self, class_id: int) -> str:
        """Return the English name for ``class_id``."""

        return self.by_id(class_id).name_en

    def palette_lut(self, size: int = 256) -> np.ndarray:
        """Build a lookup table mapping class IDs to RGB colours.

        Args:
            size: Number of entries in the lookup table.  Class IDs outside
                ``[0, size)`` are omitted.

        Returns:
            A ``(size, 3)`` ``uint8`` array.  Entries without a corresponding
            class are black.
        """

        if isinstance(size, bool) or not isinstance(size, (int, np.integer)):
            raise TypeError("size must be an integer")
        if int(size) <= 0:
            raise ValueError("size must be positive")

        lut = np.zeros((int(size), 3), dtype=np.uint8)
        for semantic_class in self.classes:
            if 0 <= semantic_class.id < int(size):
                lut[semantic_class.id] = semantic_class.color_rgb
        return lut


def parse_hex_color(value: str) -> Tuple[int, int, int]:
    """Parse ``#RRGGBB`` or ``RRGGBB`` into an ``(R, G, B)`` tuple."""

    if not isinstance(value, str):
        raise TypeError("value must be a string")

    text = value.strip()
    if not _HEX_COLOR_RE.fullmatch(text):
        raise ValueError(
            "color must be '#RRGGBB' or 'RRGGBB', got {!r}".format(value)
        )

    if text.startswith("#"):
        text = text[1:]
    return (
        int(text[0:2], 16),
        int(text[2:4], 16),
        int(text[4:6], 16),
    )


def default_taxonomy_path() -> Path:
    """Return the default path of ``config/taxonomy.yaml``."""

    return Path(__file__).resolve().parents[2] / "config" / "taxonomy.yaml"


def _rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def _coerce_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("{} must be an integer".format(field_name))
    return int(value)


def _coerce_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("1", "true", "yes", "on"):
            return True
        if normalized in ("0", "false", "no", "off"):
            return False
    raise ValueError("{} must be a boolean".format(field_name))


def _coerce_rgb(value: Any, field_name: str) -> Tuple[int, int, int]:
    if isinstance(value, str):
        return parse_hex_color(value)
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError("{} must be a colour string or RGB sequence".format(field_name))
    if len(value) != 3:
        raise ValueError("{} must contain exactly three channels".format(field_name))

    channels: List[int] = []
    for channel in value:
        if isinstance(channel, bool) or not isinstance(channel, (int, np.integer)):
            raise ValueError("{} channels must be integers".format(field_name))
        integer_channel = int(channel)
        if not 0 <= integer_channel <= 255:
            raise ValueError("{} channels must be in [0, 255]".format(field_name))
        channels.append(integer_channel)
    return (channels[0], channels[1], channels[2])


def _extract_color(raw: Mapping[str, Any], index: int) -> Tuple[str, Tuple[int, int, int]]:
    for field_name in ("color_hex", "color", "color_rgb"):
        if field_name not in raw:
            continue
        rgb = _coerce_rgb(raw[field_name], "classes[{}].{}".format(index, field_name))
        return _rgb_to_hex(rgb), rgb
    raise ValueError("classes[{}] is missing a colour".format(index))


def _parse_class(raw: Any, index: int) -> SemanticClass:
    if not isinstance(raw, dict):
        raise ValueError("classes[{}] must be a mapping".format(index))

    try:
        class_id = _coerce_int(raw["id"], "classes[{}].id".format(index))
        key = str(raw["key"]).strip()
    except KeyError as exc:
        raise ValueError(
            "classes[{}] is missing required field {!r}".format(index, exc.args[0])
        ) from exc

    if not key:
        raise ValueError("classes[{}].key must not be empty".format(index))

    name_en = str(raw.get("name_en") or key)
    name_zh = str(raw.get("name_zh") or name_en)
    color_hex, color_rgb = _extract_color(raw, index)

    prior = raw.get(
        "traversable_prior",
        raw.get("traversability", raw.get("traversable", "unknown")),
    )
    if prior is None:
        prior = "unknown"
    traversable_prior = str(prior).strip()
    if not traversable_prior:
        traversable_prior = "unknown"

    trainable_value = raw.get("trainable", False)
    trainable = _coerce_bool(
        trainable_value, "classes[{}].trainable".format(index)
    )

    return SemanticClass(
        id=class_id,
        key=key,
        name_en=name_en,
        name_zh=name_zh,
        color_hex=color_hex,
        color_rgb=color_rgb,
        traversable_prior=traversable_prior,
        trainable=trainable,
    )


def _load_document(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise OSError("Unable to read taxonomy file: {}".format(path)) from exc

    if not text.strip():
        raise ValueError("Taxonomy file is empty: {}".format(path))

    if path.suffix.lower() == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


def _load_taxonomy_file(path: Path) -> SemanticTaxonomy:
    document = _load_document(path)

    if isinstance(document, list):
        # Very old JSON taxonomies were a bare class list.
        classes_raw: Any = document
        schema_version = 1
        ignore_id = 255
    elif isinstance(document, dict):
        if "classes" not in document:
            raise ValueError(
                "Taxonomy document must contain a 'classes' list: {}".format(path)
            )
        classes_raw = document["classes"]
        schema_version = _coerce_int(
            document.get("schema_version", 1), "schema_version"
        )
        ignore_id = _coerce_int(document.get("ignore_id", 255), "ignore_id")
    else:
        raise ValueError(
            "Taxonomy document must be a mapping or list: {}".format(path)
        )

    if not isinstance(classes_raw, (list, tuple)):
        raise ValueError("'classes' must be a list")

    parsed: List[SemanticClass] = []
    seen_ids: Dict[int, str] = {}
    seen_keys: Dict[str, int] = {}
    for index, raw_class in enumerate(classes_raw):
        semantic_class = _parse_class(raw_class, index)
        if semantic_class.id in seen_ids:
            raise ValueError(
                "Duplicate semantic class id {} (classes[{!r}] and classes[{}])".format(
                    semantic_class.id, seen_ids[semantic_class.id], index
                )
            )
        if semantic_class.key in seen_keys:
            raise ValueError(
                "Duplicate semantic class key {!r} (classes[{}] and classes[{}])".format(
                    semantic_class.key, seen_keys[semantic_class.key], index
                )
            )
        seen_ids[semantic_class.id] = semantic_class.key
        seen_keys[semantic_class.key] = index
        parsed.append(semantic_class)

    return SemanticTaxonomy(
        schema_version=schema_version,
        ignore_id=ignore_id,
        classes=tuple(parsed),
    )


@lru_cache(maxsize=1)
def _load_cached_taxonomy(path_str: str) -> SemanticTaxonomy:
    return _load_taxonomy_file(Path(path_str))


def clear_taxonomy_cache() -> None:
    """Clear the default-taxonomy cache (useful after editing config in place)."""

    _load_cached_taxonomy.cache_clear()


def load_taxonomy(
    path: Optional[Union[str, Path]] = None,
) -> SemanticTaxonomy:
    """Load a semantic taxonomy from YAML or JSON.

    ``None`` selects :func:`default_taxonomy_path`; that path is cached through
    :func:`functools.lru_cache`.  Explicit paths are read fresh on every call so
    callers can safely use temporary or experiment-specific taxonomies.
    """

    default_path = default_taxonomy_path()
    if path is None:
        return _load_cached_taxonomy(str(default_path))

    requested_path = Path(path).expanduser()
    if requested_path.resolve() == default_path:
        return _load_cached_taxonomy(str(default_path))
    return _load_taxonomy_file(requested_path)