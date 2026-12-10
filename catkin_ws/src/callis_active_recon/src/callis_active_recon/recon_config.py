#!/usr/bin/env python3
"""Pure-Python active-reconstruction constants, configuration and helpers.

This module intentionally has **no ROS dependency**.  It was extracted verbatim
from :mod:`scripts.recon_controller` (state constants, palette, configuration
dataclass and the pure data/candidate helpers) so that the same contracts can be
reused by offline tools, tests and ROS nodes alike.

Contents:

* public state names and the ordered state tuple;
* :data:`DEFAULT_CLASS_COLORS`, generated from the Layer-0 semantic taxonomy
  (:func:`callis_core.taxonomy.load_taxonomy`) with the historical built-in
  palette as a safety fallback;
* coercion / JSON / coverage normalisation helpers;
* packed-RGB decoding helpers;
* :class:`ActiveReconConfig`;
* lazy module loaders for the sibling sandbox / core / VLM modules;
* candidate accessors that accept dataclass objects or mapping stand-ins.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

# Package root is ``.../catkin_ws/src/callis_active_recon`` (parents[2]); the
# sibling helper scripts live in ``<package root>/scripts``.  The catkin source
# root is ``parents[3]`` (i.e. ``.../catkin_ws/src``).
_SCRIPT_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

# Make the Layer-0 package importable in standalone (non-catkin) usage.
_CORE_SRC_DIR = Path(__file__).resolve().parents[3] / "callis_core" / "src"
if _CORE_SRC_DIR.is_dir() and str(_CORE_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_SRC_DIR))

try:  # callis_core is zero-ROS, but stay importable without PyYAML installed.
    from callis_core.taxonomy import load_taxonomy as _load_taxonomy
except Exception:  # pragma: no cover - defensive fallback
    _load_taxonomy = None  # type: ignore[assignment]

# State names used by the public ``state`` field.
STATE_WAITING = "WAITING"
STATE_ACTIVE = "ACTIVE"
STATE_HOVER_STANDBY = "HOVER_STANDBY"
STATE_MISSION_ACTIVE = "MISSION_ACTIVE"
STATE_RETURNING_HOME = "RETURNING_HOME"
STATE_LANDING = "LANDING"
STATE_FAULT_ODOM_DIVERGED = "FAULT_ODOM_DIVERGED"
STATE_DONE = "DONE"
STATE_ORDER = (
    STATE_WAITING,
    STATE_ACTIVE,
    STATE_HOVER_STANDBY,
    STATE_MISSION_ACTIVE,
    STATE_RETURNING_HOME,
    STATE_LANDING,
    STATE_FAULT_ODOM_DIVERGED,
    STATE_DONE,
)

# Historical built-in Callis semantic palette (semantic id -> hex colour).
# Kept only as a fallback for environments where the Layer-0 taxonomy cannot be
# loaded; ``DEFAULT_CLASS_COLORS`` below is authoritative.
_FALLBACK_CLASS_COLORS: Dict[int, str] = {
    0: "#64748B",
    1: "#3B82F6",
    2: "#E9A23B",
    3: "#16865D",
    4: "#8BCB77",
    5: "#A78BFA",
    6: "#A48365",
    7: "#EF6461",
    8: "#CBD5E1",
}


def _load_default_class_colors() -> Dict[int, str]:
    """Build ``{class_id: color_hex}`` from the Layer-0 semantic taxonomy."""
    if _load_taxonomy is not None:
        try:
            tax = _load_taxonomy()
            return {int(semantic_class.id): str(semantic_class.color_hex) for semantic_class in tax.classes}
        except Exception:  # pragma: no cover - defensive fallback
            pass
    return dict(_FALLBACK_CLASS_COLORS)


# Built-in Callis semantic palette (semantic id -> hex colour).  Used by
# ``decode_packed_rgb_to_labels`` whenever no usable classes JSON is supplied.
DEFAULT_CLASS_COLORS: Dict[int, str] = _load_default_class_colors()

DEFAULT_MISSION_TEXT = (
    "尽可能补全建图区域内的 Unknown 未知区域，在有限时间内最大化语义地图覆盖率。"
)

# Planning may be re-requested no faster than this while a goal is being flown.
_PLAN_MIN_GAP_ACTIVE_S = 5.0
_PLAN_MIN_GAP_IDLE_S = 2.0
_VISIT_HISTORY_LIMIT = 12
_DECISION_LOG_LIMIT = 500
_STUCK_MOVE_EPS_M = 0.35
_HOME_REACH_RADIUS_M = 2.5
_HOME_TIMEOUT_S = 45.0
_LANDING_TIMEOUT_S = 35.0
_LAYER_NAMES = ("ground", "facade", "roof")


# ---------------------------------------------------------------------------
# Small coercion / JSON helpers
# ---------------------------------------------------------------------------


def _as_float(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(number):
        return float(default)
    return number


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "on"):
            return True
        if text in ("0", "false", "no", "off", ""):
            return False
    return bool(default)


def _as_pose4(value: Any, default: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    """Coerce a list/tuple/mapping into ``(x, y, z, yaw_rad)``."""
    if value is None:
        return tuple(float(v) for v in default)  # type: ignore[return-value]
    if isinstance(value, Mapping):
        try:
            xyz = (
                value["x"],
                value["y"],
                value["z"],
                value.get("yaw", value.get("yaw_rad", 0.0)),
            )
        except KeyError:
            return tuple(float(v) for v in default)  # type: ignore[return-value]
    else:
        try:
            raw = list(value)
        except TypeError:
            return tuple(float(v) for v in default)  # type: ignore[return-value]
        if len(raw) < 3:
            return tuple(float(v) for v in default)  # type: ignore[return-value]
        xyz = (raw[0], raw[1], raw[2], raw[3] if len(raw) >= 4 else 0.0)

    result = tuple(_as_float(v, default[i]) for i, v in enumerate(xyz))
    return result  # type: ignore[return-value]


def _as_pose(value: Any) -> Optional[Tuple[float, float, float, float]]:
    """Coerce a live UAV pose, returning ``None`` for invalid input."""
    if value is None:
        return None
    try:
        raw = list(value)
    except TypeError:
        return None
    if len(raw) < 3:
        return None
    xyz = [_as_float(raw[i], float("nan")) for i in range(3)]
    if not all(math.isfinite(v) for v in xyz):
        return None
    yaw = _as_float(raw[3], 0.0) if len(raw) >= 4 else 0.0
    return (xyz[0], xyz[1], xyz[2], yaw)


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read a field from either a mapping-like or attribute-like object."""
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _jsonable(value: Any) -> Any:
    """Best-effort conversion to strict JSON-compatible Python objects."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.reshape(-1).tolist()]
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    return str(value)


def _empty_layer_stats() -> Dict[str, Any]:
    return {"total": 0, "known": 0, "unknown": 0, "known_pct": 0.0}


def _empty_coverage() -> Dict[str, Any]:
    return {
        "total_voxels": 0,
        "known_voxels": 0,
        "unknown_voxels": 0,
        "overall_known_pct": 0.0,
        "layers": {name: _empty_layer_stats() for name in _LAYER_NAMES},
    }


def _coverage_to_dict(coverage: Any) -> Dict[str, Any]:
    """Normalise a CoverageSummary / mapping into a JSON-ready dictionary."""
    if coverage is None:
        return _empty_coverage()

    if isinstance(coverage, Mapping):
        raw = dict(coverage)
    else:
        to_dict = getattr(coverage, "to_dict", None)
        if callable(to_dict):
            try:
                raw = dict(to_dict())
            except Exception:
                raw = {}
        else:
            raw = {
                "total_voxels": getattr(coverage, "total_voxels", 0),
                "known_voxels": getattr(coverage, "known_voxels", 0),
                "unknown_voxels": getattr(coverage, "unknown_voxels", 0),
                "overall_known_pct": getattr(coverage, "overall_known_pct", 0.0),
                "layers": getattr(coverage, "layers", {}),
            }

    result = {
        "total_voxels": _as_int(raw.get("total_voxels", 0), 0),
        "known_voxels": _as_int(raw.get("known_voxels", 0), 0),
        "unknown_voxels": _as_int(raw.get("unknown_voxels", 0), 0),
        "overall_known_pct": _as_float(raw.get("overall_known_pct", 0.0), 0.0),
        "layers": {},
    }
    raw_layers = raw.get("layers", {})
    if not isinstance(raw_layers, Mapping):
        raw_layers = {}
    for name in _LAYER_NAMES:
        stats = raw_layers.get(name, {})
        if not isinstance(stats, Mapping):
            stats = {}
        result["layers"][name] = {
            "total": _as_int(stats.get("total", 0), 0),
            "known": _as_int(stats.get("known", 0), 0),
            "unknown": _as_int(stats.get("unknown", 0), 0),
            "known_pct": _as_float(stats.get("known_pct", 0.0), 0.0),
        }
    return result


def _coverage_layer_pct(coverage: Mapping[str, Any], layer: str) -> float:
    layers = coverage.get("layers", {})
    if isinstance(layers, Mapping):
        stats = layers.get(layer, {})
        if isinstance(stats, Mapping):
            return _as_float(stats.get("known_pct", 0.0), 0.0)
    return 0.0


# ---------------------------------------------------------------------------
# Packed RGB decoding
# ---------------------------------------------------------------------------


def _parse_color(value: Any) -> Optional[Tuple[int, int, int]]:
    if isinstance(value, (list, tuple, np.ndarray)):
        try:
            raw = list(value)
        except TypeError:
            return None
        if len(raw) < 3:
            return None
        channels = []
        for item in raw[:3]:
            try:
                number = int(item)
            except (TypeError, ValueError):
                return None
            if not 0 <= number <= 255:
                return None
            channels.append(number)
        return (channels[0], channels[1], channels[2])

    if not isinstance(value, str):
        return None

    text = value.strip()
    if text.startswith("#"):
        text = text[1:]
    if len(text) == 3:
        text = "".join(char * 2 for char in text)
    elif len(text) == 8:
        # #RRGGBBAA -> ignore alpha
        text = text[:6]
    if len(text) != 6:
        return None
    try:
        return (
            int(text[0:2], 16),
            int(text[2:4], 16),
            int(text[4:6], 16),
        )
    except ValueError:
        return None


def _class_color_map(classes_config_path: Optional[Union[str, Path]] = None) -> Dict[int, str]:
    """Load ``id -> hex`` from Callis classes JSON, falling back to built-ins."""
    fallback = dict(DEFAULT_CLASS_COLORS)
    if classes_config_path is None:
        return fallback

    try:
        with Path(classes_config_path).expanduser().open("r", encoding="utf-8") as stream:
            config = json.load(stream)
    except Exception:
        return fallback
    if not isinstance(config, Mapping):
        return fallback

    raw_classes = config.get("classes")
    entries: Dict[int, Any] = {}
    if isinstance(raw_classes, list):
        for item in raw_classes:
            if not isinstance(item, Mapping):
                continue
            class_id = item.get("id")
            color = item.get("color")
            if class_id is None or color is None:
                continue
            try:
                class_id_int = int(class_id)
            except (TypeError, ValueError):
                continue
            if 0 <= class_id_int <= 255:
                entries[class_id_int] = color
    elif isinstance(raw_classes, Mapping):
        for key, color in raw_classes.items():
            try:
                class_id_int = int(key)
            except (TypeError, ValueError):
                continue
            if 0 <= class_id_int <= 255:
                entries[class_id_int] = color
    elif isinstance(config.get("colors"), Mapping):
        for key, color in config["colors"].items():
            try:
                class_id_int = int(key)
            except (TypeError, ValueError):
                continue
            if 0 <= class_id_int <= 255:
                entries[class_id_int] = color

    parsed: Dict[int, str] = {}
    for class_id, color in entries.items():
        if _parse_color(color) is not None:
            parsed[class_id] = str(color)
    return parsed or fallback


def _color_code_map(classes_config_path: Optional[Union[str, Path]] = None) -> Dict[int, int]:
    """Return ``packed_rgb_uint32 -> semantic_id``."""
    code_map: Dict[int, int] = {}
    for class_id, color in _class_color_map(classes_config_path).items():
        rgb = _parse_color(color)
        if rgb is None:
            continue
        code = (rgb[0] << 16) | (rgb[1] << 8) | rgb[2]
        code_map[code] = int(class_id)
    return code_map


def decode_packed_rgb_to_labels(
    rgb_packed_f32: np.ndarray,
    classes_config_path: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Decode Callis RViz-packed float32 RGB back to semantic labels.

    ``live_semantic_fusion.pack_rgb_float32`` stores an RGB triple in the low
    24 bits of a float32 bit pattern.  This function reverses that operation
    exactly and maps colours to class ids with a vectorised search.  Unmatched
    colours are label ``0`` (Unknown).

    Parameters
    ----------
    rgb_packed_f32:
        Any shape; values are interpreted as float32 bit patterns.
    classes_config_path:
        Optional ``semantic_classes_v1.json``.  Missing/unreadable/invalid
        files fall back to :data:`DEFAULT_CLASS_COLORS`.

    Returns
    -------
    np.ndarray
        ``uint8`` labels with the same shape as the input.
    """
    source = np.asarray(rgb_packed_f32, dtype=np.float32)
    original_shape = source.shape
    flat = np.ascontiguousarray(source.reshape(-1), dtype=np.float32)
    if flat.size == 0:
        return np.zeros(original_shape, dtype=np.uint8)

    # Exact inverse of live_semantic_fusion.pack_rgb_float32.
    codes_u32 = (flat.view(np.uint32) & np.uint32(0x00FFFFFF)).astype(np.uint32, copy=False)

    code_map = _color_code_map(classes_config_path)
    if not code_map:
        return np.zeros(original_shape, dtype=np.uint8)

    sorted_codes = np.asarray(sorted(code_map.keys()), dtype=np.uint32)
    sorted_ids = np.asarray([code_map[int(code)] for code in sorted_codes], dtype=np.uint8)

    positions = np.searchsorted(sorted_codes, codes_u32)
    clipped = np.minimum(positions, max(0, sorted_codes.size - 1))
    matched = (positions < sorted_codes.size) & (sorted_codes[clipped] == codes_u32)

    labels = np.zeros(codes_u32.shape, dtype=np.uint8)
    labels[matched] = sorted_ids[clipped[matched]]
    return labels.reshape(original_shape)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class ActiveReconConfig:
    """Runtime configuration for :class:`ActiveReconController`."""

    mode: str = "greedy"  # 'greedy' | 'llm' | 'vlm'
    mission_text: str = DEFAULT_MISSION_TEXT
    budget_s: float = 300.0
    home_pose: Tuple[float, float, float, float] = (0.0, 0.0, 7.0, 0.0)
    reach_radius_m: float = 2.8
    hover_observe_s: float = 2.5
    goal_timeout_s: float = 45.0
    resend_interval_s: float = 4.0
    replan_interval_s: float = 15.0
    qwen_timeout_s: float = 15.0
    fallback_wait_s: float = 12.0
    return_home_on_budget: bool = True
    standby_after_recon: bool = False
    enable_sandbox_queries: bool = True
    default_mission_budget_s: float = 180.0
    odom_guard_enabled: bool = True
    odom_z_min_m: float = -1.5
    odom_z_max_m: float = 26.0
    odom_max_jump_m: float = 15.0
    low_yield_ratio: float = 0.15
    low_yield_strikes: int = 2
    blacklist_radius_m: float = 8.0
    max_plan_length: int = 3
    timeline_interval_s: float = 5.0

    def __post_init__(self) -> None:
        self.mode = str(self.mode).strip().lower()
        if self.mode not in ("greedy", "llm", "vlm"):
            raise ValueError("mode must be one of: greedy, llm, vlm")
        self.mission_text = str(self.mission_text)
        self.budget_s = max(0.0, _as_float(self.budget_s, 300.0))
        self.home_pose = _as_pose4(self.home_pose, (0.0, 0.0, 7.0, 0.0))
        self.reach_radius_m = max(0.0, _as_float(self.reach_radius_m, 2.8))
        self.hover_observe_s = max(0.0, _as_float(self.hover_observe_s, 2.5))
        self.goal_timeout_s = max(0.1, _as_float(self.goal_timeout_s, 45.0))
        self.resend_interval_s = max(0.1, _as_float(self.resend_interval_s, 4.0))
        self.replan_interval_s = max(0.1, _as_float(self.replan_interval_s, 15.0))
        self.qwen_timeout_s = max(0.1, _as_float(self.qwen_timeout_s, 12.0))
        self.fallback_wait_s = max(0.0, _as_float(self.fallback_wait_s, 3.5))
        self.return_home_on_budget = _as_bool(self.return_home_on_budget, True)
        self.standby_after_recon = _as_bool(self.standby_after_recon, False)
        self.enable_sandbox_queries = _as_bool(self.enable_sandbox_queries, True)
        self.default_mission_budget_s = max(
            10.0, _as_float(self.default_mission_budget_s, 180.0)
        )
        self.odom_guard_enabled = _as_bool(self.odom_guard_enabled, True)
        self.odom_z_min_m = _as_float(self.odom_z_min_m, -1.5)
        self.odom_z_max_m = _as_float(self.odom_z_max_m, 26.0)
        self.odom_max_jump_m = max(2.0, _as_float(self.odom_max_jump_m, 15.0))
        self.low_yield_ratio = max(0.0, _as_float(self.low_yield_ratio, 0.15))
        self.low_yield_strikes = max(1, _as_int(self.low_yield_strikes, 2))
        self.blacklist_radius_m = max(0.0, _as_float(self.blacklist_radius_m, 8.0))
        self.max_plan_length = max(1, _as_int(self.max_plan_length, 3))
        self.timeline_interval_s = max(0.1, _as_float(self.timeline_interval_s, 5.0))

    @classmethod
    def from_dict(
        cls,
        cfg: Dict[str, Any],
        mode: Optional[str] = None,
        budget_override_s: Optional[float] = None,
        mission_override: Optional[str] = None,
    ) -> "ActiveReconConfig":
        """Build from the top-level ``active_recon.json`` layout.

        The loader understands the existing nested layout::

            {
              "mission_text": ..., "budget_s": ..., "home_pose": [...],
              "execution": {...},
              "viewpoint_planning": {...}
            }

        A flat dictionary is also accepted.  Unknown keys are ignored.
        """
        raw: Mapping[str, Any] = cfg if isinstance(cfg, Mapping) else {}
        execution = raw.get("execution")
        if not isinstance(execution, Mapping):
            execution = {}
        planning = raw.get("viewpoint_planning")
        if not isinstance(planning, Mapping):
            planning = {}

        def pick(name: str, default: Any, *sections: Mapping[str, Any]) -> Any:
            for section in sections:
                if isinstance(section, Mapping) and section.get(name) is not None:
                    return section[name]
            if raw.get(name) is not None:
                return raw[name]
            return default

        defaults = cls()
        mode_value = mode if mode is not None else pick(
            "mode", defaults.mode, execution, planning
        )
        mission_value = (
            mission_override
            if mission_override is not None
            else pick("mission_text", defaults.mission_text)
        )
        budget_value = (
            budget_override_s
            if budget_override_s is not None
            else pick("budget_s", defaults.budget_s)
        )

        return cls(
            mode=str(mode_value),
            mission_text=str(mission_value),
            budget_s=_as_float(budget_value, defaults.budget_s),
            home_pose=_as_pose4(
                pick("home_pose", defaults.home_pose, execution),
                defaults.home_pose,
            ),
            reach_radius_m=_as_float(
                pick("reach_radius_m", defaults.reach_radius_m, execution),
                defaults.reach_radius_m,
            ),
            hover_observe_s=_as_float(
                pick("hover_observe_s", defaults.hover_observe_s, execution),
                defaults.hover_observe_s,
            ),
            goal_timeout_s=_as_float(
                pick("goal_timeout_s", defaults.goal_timeout_s, execution),
                defaults.goal_timeout_s,
            ),
            resend_interval_s=_as_float(
                pick("resend_interval_s", defaults.resend_interval_s, execution),
                defaults.resend_interval_s,
            ),
            replan_interval_s=_as_float(
                pick("replan_interval_s", defaults.replan_interval_s, execution),
                defaults.replan_interval_s,
            ),
            qwen_timeout_s=_as_float(
                pick("qwen_timeout_s", defaults.qwen_timeout_s, execution),
                defaults.qwen_timeout_s,
            ),
            fallback_wait_s=_as_float(
                pick("fallback_wait_s", defaults.fallback_wait_s, execution),
                defaults.fallback_wait_s,
            ),
            return_home_on_budget=_as_bool(
                pick(
                    "return_home_on_budget",
                    defaults.return_home_on_budget,
                    execution,
                ),
                defaults.return_home_on_budget,
            ),
            standby_after_recon=_as_bool(
                pick(
                    "standby_after_recon",
                    defaults.standby_after_recon,
                    execution,
                ),
                defaults.standby_after_recon,
            ),
            enable_sandbox_queries=_as_bool(
                pick(
                    "enable_sandbox_queries",
                    defaults.enable_sandbox_queries,
                    execution,
                    planning,
                ),
                defaults.enable_sandbox_queries,
            ),
            default_mission_budget_s=_as_float(
                pick(
                    "default_mission_budget_s",
                    defaults.default_mission_budget_s,
                    execution,
                ),
                defaults.default_mission_budget_s,
            ),
            odom_guard_enabled=_as_bool(
                pick("odom_guard_enabled", defaults.odom_guard_enabled, execution),
                defaults.odom_guard_enabled,
            ),
            odom_z_min_m=_as_float(
                pick("odom_z_min_m", defaults.odom_z_min_m, execution),
                defaults.odom_z_min_m,
            ),
            odom_z_max_m=_as_float(
                pick("odom_z_max_m", defaults.odom_z_max_m, execution),
                defaults.odom_z_max_m,
            ),
            odom_max_jump_m=_as_float(
                pick("odom_max_jump_m", defaults.odom_max_jump_m, execution),
                defaults.odom_max_jump_m,
            ),
            low_yield_ratio=_as_float(
                pick("low_yield_ratio", defaults.low_yield_ratio, planning),
                defaults.low_yield_ratio,
            ),
            low_yield_strikes=_as_int(
                pick("low_yield_strikes", defaults.low_yield_strikes, planning),
                defaults.low_yield_strikes,
            ),
            blacklist_radius_m=_as_float(
                pick("blacklist_radius_m", defaults.blacklist_radius_m, planning),
                defaults.blacklist_radius_m,
            ),
            max_plan_length=_as_int(
                pick(
                    "max_plan_length",
                    defaults.max_plan_length,
                    planning,
                    execution,
                ),
                defaults.max_plan_length,
            ),
            timeline_interval_s=_as_float(
                pick("timeline_interval_s", defaults.timeline_interval_s, execution),
                defaults.timeline_interval_s,
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-ready dictionary of every configuration field."""
        return _jsonable(asdict(self))


# ---------------------------------------------------------------------------
# Lazy module loading
# ---------------------------------------------------------------------------

_CORE_MODULES: Optional[Tuple[Any, Any]] = None
_VLM_MODULES: Optional[Tuple[Optional[Any], Optional[Any]]] = None
_SANDBOX_MODULE: Optional[Any] = None
_SANDBOX_LOAD_TRIED = False


def _sandbox_module() -> Optional[Any]:
    """Import ``callis_semantic_sandbox/scripts/sandbox_query.py`` lazily."""
    global _SANDBOX_MODULE, _SANDBOX_LOAD_TRIED
    if not _SANDBOX_LOAD_TRIED:
        _SANDBOX_LOAD_TRIED = True
        try:
            import sandbox_query as mod  # type: ignore

            _SANDBOX_MODULE = mod
        except Exception:
            sandbox_scripts = (
                _SCRIPT_DIR.parent.parent / "callis_semantic_sandbox" / "scripts"
            )
            if sandbox_scripts.is_dir() and str(sandbox_scripts) not in sys.path:
                sys.path.insert(0, str(sandbox_scripts))
            try:
                import sandbox_query as mod  # type: ignore

                _SANDBOX_MODULE = mod
            except Exception:
                _SANDBOX_MODULE = None
    return _SANDBOX_MODULE


def _core_modules() -> Tuple[Any, Any]:
    """Import ``hole_extractor`` and ``viewpoint_planner`` lazily."""
    global _CORE_MODULES
    if _CORE_MODULES is None:
        import hole_extractor  # type: ignore
        import viewpoint_planner  # type: ignore

        _CORE_MODULES = (hole_extractor, viewpoint_planner)
    return _CORE_MODULES


def _vlm_modules() -> Tuple[Optional[Any], Optional[Any]]:
    """Import the optional ``callis_vlm`` helpers lazily.

    Returns ``(qwen_client_module, recon_prompt_module)``; either may be
    ``None`` when the sibling package is not present.
    """
    global _VLM_MODULES
    if _VLM_MODULES is None:
        qwen_module = None
        prompt_module = None
        try:
            import qwen_client as qwen_module  # type: ignore
            import recon_prompt as prompt_module  # type: ignore
        except Exception:
            vlm_scripts = _SCRIPT_DIR.parent.parent / "callis_vlm" / "scripts"
            if vlm_scripts.is_dir() and str(vlm_scripts) not in sys.path:
                sys.path.insert(0, str(vlm_scripts))
            try:
                import qwen_client as qwen_module  # type: ignore
            except Exception:
                qwen_module = None
            try:
                import recon_prompt as prompt_module  # type: ignore
            except Exception:
                prompt_module = None
        _VLM_MODULES = (qwen_module, prompt_module)
    return _VLM_MODULES


# ---------------------------------------------------------------------------
# Candidate helpers (accept ViewpointCandidate objects or mapping stand-ins)
# ---------------------------------------------------------------------------


def _candidate_id(candidate: Any) -> str:
    value = _field(candidate, "candidate_id", _field(candidate, "id", ""))
    return str(value)


def _candidate_viewpoint(candidate: Any) -> Tuple[float, float, float, float]:
    raw = _field(candidate, "viewpoint", None)
    if raw is None:
        raw = _field(candidate, "view_xyz", None)
    pose = _as_pose(raw)
    if pose is None:
        return (0.0, 0.0, 0.0, 0.0)
    return pose


def _candidate_centroid(candidate: Any) -> Tuple[float, float, float]:
    raw = _field(candidate, "hole_centroid", None)
    if raw is None:
        raw = _field(candidate, "hole_xyz", None)
    if raw is None:
        return (0.0, 0.0, 0.0)
    try:
        values = list(raw)
    except TypeError:
        return (0.0, 0.0, 0.0)
    return tuple(_as_float(values[i], 0.0) for i in range(min(3, len(values))))


def _candidate_expected_gain(candidate: Any) -> int:
    return max(0, _as_int(_field(candidate, "expected_gain", 0), 0))


def _candidate_layer(candidate: Any) -> str:
    return str(_field(candidate, "layer", "unknown"))


def _candidate_source_hole(candidate: Any) -> str:
    return str(_field(candidate, "source_hole_id", ""))


def _candidate_cost(candidate: Any) -> float:
    return _as_float(_field(candidate, "cost_m", 0.0), 0.0)


def _candidate_utility(candidate: Any) -> float:
    return _as_float(_field(candidate, "utility", 0.0), 0.0)


def _candidate_prompt_dict(candidate: Any) -> Dict[str, Any]:
    to_prompt = getattr(candidate, "to_prompt_dict", None)
    if callable(to_prompt):
        try:
            return _jsonable(to_prompt())
        except Exception:
            pass
    centroid = _candidate_centroid(candidate)
    viewpoint = _candidate_viewpoint(candidate)
    return {
        "id": _candidate_id(candidate),
        "layer": _candidate_layer(candidate),
        "hole_xyz": [round(value, 1) for value in centroid],
        "unk_vox": _candidate_expected_gain(candidate),
        "context": list(_field(candidate, "context_classes", []) or []),
        "view_xyz": [round(value, 1) for value in viewpoint[:3]],
        "yaw_deg": round(math.degrees(viewpoint[3]) % 360.0, 1),
        "expected_gain": _candidate_expected_gain(candidate),
        "cost_m": round(_candidate_cost(candidate), 2),
        "utility": round(_candidate_utility(candidate), 2),
    }