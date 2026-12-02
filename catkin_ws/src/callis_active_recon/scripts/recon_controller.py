#!/usr/bin/env python3
"""Self-contained active-reconstruction state machine and async decision loop.

This module intentionally has no ROS dependency.  It orchestrates the pure
Python building blocks that live next to it:

* :mod:`hole_extractor`       -- Unknown-hole extraction + coverage summary
* :mod:`viewpoint_planner`    -- safe viewpoint candidates + greedy planning
* :mod:`som_renderer`         -- optional Set-of-Mark top-down image for VLM
* :mod:`callis_vlm`           -- optional Qwen client / prompt validation

The controller is driven by ``step(now_s, ...)``.  Expensive planning runs in a
background daemon thread, while ``step`` stays non-blocking.  A ``plan_worker_fn``
can be injected for fully offline tests so no Qwen client or network access is
required.

Typical use::

    controller = ActiveReconController(recon_cfg_dict, ActiveReconConfig.from_dict(recon_cfg_dict))
    while not done:
        result = controller.step(now, pose, bridge_ready, bridge_done, (xyz, labels))
        if result["publish_goal"] is not None:
            bridge.publish_goal(result["publish_goal"])
        if result["trigger_land"]:
            bridge.land()
        done = result["done"]

All public data structures are JSON-serializable through
:meth:`ActiveReconController.export_summary`.
"""

from __future__ import annotations

import json
import math
import queue
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# Make sibling modules importable when this file is loaded directly by path.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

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

# Built-in Callis semantic palette (semantic id -> hex colour).  Used by
# ``decode_packed_rgb_to_labels`` whenever no usable classes JSON is supplied.
DEFAULT_CLASS_COLORS: Dict[int, str] = {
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


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------


class ActiveReconController:
    """Non-blocking active-reconstruction state machine.

    Parameters
    ----------
    recon_cfg_dict:
        Raw ``active_recon.json`` mapping.  It is passed to the existing
        extractor/planner ``from_dict`` helpers and also supplies SoM options.
    config:
        Parsed :class:`ActiveReconConfig`.
    qwen_client_obj:
        Optional Qwen client instance exposing ``chat_json(...)``.  A fake
        object with the same method is sufficient for tests.
    classes_config_path:
        Optional semantic classes JSON (used by decode/SoM rendering).
    output_dir:
        Optional directory for ``som_step_NNN.png`` snapshots.
    plan_worker_fn:
        Optional offline mock.  Called in the planning thread with exactly
        ``(xyz, labels, uav_pose, trajectory_xy, time_left_s, history,
        blacklist, step_idx)`` and must return a dict.  Recognised keys are
        ``candidates`` (ViewpointCandidate list), ``decision`` (plan/skip/done),
        ``source``, ``coverage``, ``holes``, ``greedy``, ``error`` and
        ``qwen``.
    decision_fn:
        Optional dependency-injected decision function used instead of Qwen.
        It may accept any of ``payload``, ``candidates``, ``greedy_decision``,
        ``mode``, ``history`` or ``uav_pose`` and should return a decision
        mapping (or ``(decision, error)``).
    recon_prompt_obj:
        Optional injected ``recon_prompt`` module/object.  When omitted the
        sibling ``callis_vlm`` module is imported lazily.
    """

    def __init__(
        self,
        recon_cfg_dict: Dict[str, Any],
        config: ActiveReconConfig,
        qwen_client_obj: Optional[Any] = None,
        classes_config_path: Optional[Union[str, Path]] = None,
        output_dir: Optional[Union[str, Path]] = None,
        plan_worker_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        decision_fn: Optional[Callable[..., Any]] = None,
        recon_prompt_obj: Optional[Any] = None,
    ) -> None:
        self.recon_cfg_dict: Dict[str, Any] = (
            dict(recon_cfg_dict) if isinstance(recon_cfg_dict, Mapping) else {}
        )
        self.config = config if isinstance(config, ActiveReconConfig) else ActiveReconConfig.from_dict(
            self.recon_cfg_dict
        )
        self.qwen_client_obj = qwen_client_obj
        self.classes_config_path = (
            str(classes_config_path) if classes_config_path is not None else None
        )
        self.output_dir = Path(output_dir).expanduser() if output_dir is not None else None
        self.plan_worker_fn = plan_worker_fn
        self.decision_fn = decision_fn
        self._recon_prompt_obj = recon_prompt_obj

        # Public state-machine state.
        self.state: str = STATE_WAITING
        self.budget_start_s: Optional[float] = None
        self.active_candidate: Optional[Any] = None
        self.planned_queue: List[Any] = []
        self.visit_log: List[Dict[str, Any]] = []
        self.history: List[Dict[str, Any]] = []
        self.coverage_timeline: List[Dict[str, Any]] = []
        self.decision_log: List[Dict[str, Any]] = []
        self.blacklist: List[Tuple[float, float, float]] = []
        self.strike_counts: Dict[Tuple[int, int, int], int] = {}
        self.initial_coverage: Optional[Dict[str, Any]] = None
        self.final_coverage: Optional[Dict[str, Any]] = None
        self.travel_distance_m: float = 0.0
        self.qwen_stats: Dict[str, Any] = {
            "call_count": 0,
            "ok_count": 0,
            "fallback_count": 0,
            "latencies": [],
            "total_tokens": 0,
            "timeout_count": 0,
            "early_fallback_count": 0,
            "errors": [],
        }

        # Latest map / pose.
        self.latest_xyz: Optional[np.ndarray] = None
        self.latest_labels: Optional[np.ndarray] = None
        self._has_snapshot = False
        self._has_pose = False
        self._last_uav_pose: Optional[Tuple[float, float, float, float]] = None
        self._last_uav_xyz: Optional[np.ndarray] = None
        self._last_pose_s: Optional[float] = None
        self.fault_reason: Optional[str] = None
        self._latest_known_voxels = 0
        self._latest_total_voxels = 0
        self._last_coverage: Optional[Dict[str, Any]] = None

        # Goal execution.
        self._goal_phase: Optional[str] = None  # 'flying' | 'hovering'
        self._goal_started_s: Optional[float] = None
        self._hover_started_s: Optional[float] = None
        self._hover_end_s: Optional[float] = None
        self._known_before_goal = 0
        self._last_resend_s: Optional[float] = None
        self._motion_ref_s: Optional[float] = None
        self._motion_ref_xyz: Optional[np.ndarray] = None

        # Return-home / landing execution.
        self._home_started_s: Optional[float] = None
        self._last_home_resend_s: Optional[float] = None
        self._home_motion_ref_s: Optional[float] = None
        self._home_motion_ref_xyz: Optional[np.ndarray] = None
        self._landing_started_s: Optional[float] = None
        self.active_end_coverage: Optional[Dict[str, Any]] = None

        # Timeline / planning scheduling.
        self._last_timeline_s: Optional[float] = None
        self._last_plan_s = -1.0e9
        self._last_plan_request_s = -1.0e9
        self._no_candidate_streak = 0
        self.model_done_requested = False
        self._skipped_ids: set = set()
        self._last_decision_source = "none"
        self._current_now_s = 0.0
        self._pending_publish_goal: Optional[Tuple[float, float, float, float]] = None
        self._events: List[Dict[str, Any]] = []
        self._step_index = 0

        # Async planning state.
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._shutdown = False
        self._plan_thread: Optional[threading.Thread] = None
        self._plan_in_flight = False
        self._plan_started_s = -1.0e9
        self._plan_result: Optional[Any] = None
        self._plan_step_idx = 0
        self._plan_request_step_idx = 0
        self._fallback_used_for_plan = False
        self._sandbox_round_in_flight = False
        self._preview_candidates: List[Any] = []
        self._preview_greedy: Optional[Dict[str, Any]] = None
        self._preview_coverage: Optional[Dict[str, Any]] = None
        self._preview_holes: List[Any] = []
        self._preview_ready_wall_s: Optional[float] = None

        # Cached pure-Python config objects.
        self._hole_cfg_cache: Optional[Any] = None
        self._planner_cfg_cache: Optional[Any] = None
        self._camera_cache: Optional[Any] = None

        # Interactive mission & Qwen Web Console trace state.
        self._active_mission_text: str = str(self.config.mission_text)
        self._active_mission_budget_s: float = float(self.config.budget_s)
        self._mission_start_s: Optional[float] = None
        self._mission_index: int = 0
        self._pending_mission: Optional[Tuple[str, float]] = None
        self._pending_stop_mission: bool = False
        self._pending_return_home: bool = False
        self.qwen_trace: List[Dict[str, Any]] = []
        self.mission_reports: List[Dict[str, Any]] = []
        self.latest_mission_report: Optional[Dict[str, Any]] = None
        self._latest_candidates_view: List[Dict[str, Any]] = []

    # -- introspection -----------------------------------------------------
    @property
    def elapsed_s(self) -> float:
        if self.state == STATE_MISSION_ACTIVE and self._mission_start_s is not None:
            return max(0.0, float(self._current_now_s) - float(self._mission_start_s))
        if self.budget_start_s is None:
            return 0.0
        return max(0.0, float(self._current_now_s) - float(self.budget_start_s))

    @property
    def budget_left_s(self) -> float:
        budget = (
            float(self._active_mission_budget_s)
            if self.state == STATE_MISSION_ACTIVE
            else float(self.config.budget_s)
        )
        return max(0.0, budget - self.elapsed_s)

    @property
    def current_mission_text(self) -> str:
        return str(self._active_mission_text)

    @property
    def planning_in_flight(self) -> bool:
        with self._lock:
            return bool(self._plan_in_flight)

    # -- interactive mission / command API (thread-safe for Web/ROS) -------
    def submit_mission(
        self, mission_text: str, budget_s: Optional[float] = None
    ) -> Dict[str, Any]:
        """Queue a natural-language mission from the Web console or ROS topic."""
        text = str(mission_text or "").strip()
        if not text:
            return {"ok": False, "error": "任务内容不能为空"}
        budget = (
            float(self.config.default_mission_budget_s)
            if budget_s is None
            else max(15.0, _as_float(budget_s, self.config.default_mission_budget_s))
        )
        with self._lock:
            if self.state in (
                STATE_RETURNING_HOME,
                STATE_LANDING,
                STATE_FAULT_ODOM_DIVERGED,
                STATE_DONE,
            ):
                return {
                    "ok": False,
                    "error": "当前状态为 {0}，无法下发新任务".format(self.state),
                }
            self._pending_mission = (text, budget)
            self._pending_stop_mission = False
        return {
            "ok": True,
            "accepted": True,
            "mission": text,
            "budget_s": budget,
            "state": self.state,
        }

    def stop_current_mission(self) -> Dict[str, Any]:
        """Stop the current active/mission phase and hold safely in HOVER_STANDBY."""
        with self._lock:
            if self.state in (
                STATE_RETURNING_HOME,
                STATE_LANDING,
                STATE_FAULT_ODOM_DIVERGED,
                STATE_DONE,
            ):
                return {"ok": False, "error": "当前状态为 {0}，无法切换悬停".format(self.state)}
            self._pending_stop_mission = True
            self._pending_mission = None
        return {"ok": True, "command": "stop_mission", "state": self.state}

    def request_return_home(self) -> Dict[str, Any]:
        """Command the UAV to return home and land cleanly."""
        with self._lock:
            if self.state in (STATE_DONE, STATE_FAULT_ODOM_DIVERGED):
                return {"ok": False, "error": "当前状态为 {0}，禁止自动返航".format(self.state)}
            self._pending_return_home = True
            self._pending_mission = None
            self._pending_stop_mission = False
        return {"ok": True, "command": "return_home", "state": self.state}

    def web_state_snapshot(self) -> Dict[str, Any]:
        """Return a thread-safe JSON snapshot formatted for ``WebConsoleServer``."""
        with self._lock:
            pose = self._last_uav_pose
            total = int(self._latest_total_voxels)
            known = int(self._latest_known_voxels)
            ratio = (float(known) / float(total)) if total > 0 else 0.0
            rounds = [dict(item) for item in self.qwen_trace]
            candidates = [dict(item) for item in self._latest_candidates_view]
            report = (
                dict(self.latest_mission_report)
                if isinstance(self.latest_mission_report, Mapping)
                else self.latest_mission_report
            )
            cur_budget = (
                float(self._active_mission_budget_s)
                if self.state == STATE_MISSION_ACTIVE
                else float(self.config.budget_s)
            )
            return {
                "status": self.state,
                "state": self.state,
                "mode": self.config.mode,
                "uav_position": (
                    {
                        "x": round(float(pose[0]), 2),
                        "y": round(float(pose[1]), 2),
                        "z": round(float(pose[2]), 2),
                    }
                    if pose is not None
                    else {}
                ),
                "elapsed_s": round(self.elapsed_s, 1),
                "budget_s": round(cur_budget, 1),
                "budget_left_s": round(self.budget_left_s, 1),
                "map_stats": {
                    "total_voxels": total,
                    "known_voxels": known,
                    "known_ratio": round(ratio, 4),
                },
                "current_mission": self._active_mission_text,
                "current_task": self._active_mission_text,
                "mission_report": report,
                "mission_reports": [dict(r) for r in self.mission_reports],
                "candidate_viewpoints": candidates,
                "rounds": rounds,
                "visit_count": len(self.visit_log),
                "travel_distance_m": round(float(self.travel_distance_m), 2),
                "planning_in_flight": bool(self._plan_in_flight),
                "standby_after_recon": bool(self.config.standby_after_recon),
                "fault_reason": self.fault_reason,
            }

    # -- public API --------------------------------------------------------
    def step(
        self,
        now_s: float,
        uav_pose: Sequence[float],
        bridge_ready: bool,
        bridge_done: bool,
        map_snapshot: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Advance the controller by one non-blocking control tick."""
        now = _as_float(now_s, self._current_now_s)
        self._current_now_s = now
        self._events = []
        self._pending_publish_goal = None
        self._step_index += 1

        pose = _as_pose(uav_pose)
        if pose is not None:
            fault_reason = self._check_odom_divergence(now, pose)
            if fault_reason is not None:
                self._enter_fault_odom_diverged(now, fault_reason, pose)
                return self._make_result()
            if self.state != STATE_FAULT_ODOM_DIVERGED:
                self._last_uav_pose = pose
                self._has_pose = True
                self._last_pose_s = float(now)
                self._update_travel(pose)

        if map_snapshot is not None and self.state != STATE_FAULT_ODOM_DIVERGED:
            self._update_snapshot(map_snapshot)

        if bridge_done and self.state not in (STATE_DONE, STATE_FAULT_ODOM_DIVERGED):
            self._enter_done(now, reason="bridge_done")
            return self._make_result()

        if self.state in (STATE_DONE, STATE_FAULT_ODOM_DIVERGED):
            return self._make_result()

        self._process_pending_commands(now)

        if self.state == STATE_WAITING:
            if bool(bridge_ready) and self._has_snapshot and self._has_pose:
                self._enter_active(now)
            else:
                return self._make_result()

        if self.state in (STATE_ACTIVE, STATE_MISSION_ACTIVE):
            active_budget = (
                float(self._active_mission_budget_s)
                if self.state == STATE_MISSION_ACTIVE
                else float(self.config.budget_s)
            )
            if self.elapsed_s >= active_budget:
                self._finish_active(now, "budget")
            else:
                self._consume_plan_result(now)

                if self.active_candidate is None and self.planned_queue:
                    self._activate_next_goal(now)

                self._process_active_goal(now)

                if self.active_candidate is None and self.planned_queue:
                    self._activate_next_goal(now)

                self._maybe_use_greedy_fallback(now)
                self._maybe_start_planning(now)
                self._record_timeline(now)
                self._check_active_end(now)

        elif self.state == STATE_HOVER_STANDBY:
            self._consume_plan_result(now)
            self._record_timeline(now)

        elif self.state == STATE_RETURNING_HOME:
            self._process_returning_home(now)

        elif self.state == STATE_LANDING:
            if (
                self._landing_started_s is not None
                and now - self._landing_started_s >= _LANDING_TIMEOUT_S
            ):
                self._enter_done(now, reason="landing_timeout")

        return self._make_result()

    def shutdown(self) -> None:
        """Stop accepting new planning work and wait briefly for the worker."""
        self._shutdown = True
        self._cancel.set()
        thread = self._plan_thread
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=2.0)
        with self._lock:
            self._plan_in_flight = False

    def export_summary(self) -> Dict[str, Any]:
        """Return a complete, JSON-serializable experiment summary."""
        final_coverage = self._compute_coverage_dict()
        if final_coverage.get("total_voxels", 0) == 0 and self.final_coverage:
            final_coverage = _coverage_to_dict(self.final_coverage)
        self.final_coverage = final_coverage

        initial_coverage = _coverage_to_dict(self.initial_coverage)
        # If the mission never reached ACTIVE, initial == final for a sane delta.
        if self.initial_coverage is None and final_coverage.get("total_voxels", 0) == 0:
            initial_coverage = _empty_coverage()

        delta_pct = float(final_coverage.get("overall_known_pct", 0.0)) - float(
            initial_coverage.get("overall_known_pct", 0.0)
        )

        config_dict = _jsonable(asdict(self.config))
        latencies = [float(v) for v in self.qwen_stats.get("latencies", []) if _as_float(v, -1.0) >= 0.0]
        mean_latency = (sum(latencies) / len(latencies)) if latencies else 0.0
        errors = list(self.qwen_stats.get("errors", []))
        qwen_summary = {
            "call_count": int(self.qwen_stats.get("call_count", 0)),
            "ok_count": int(self.qwen_stats.get("ok_count", 0)),
            "fallback_count": int(self.qwen_stats.get("fallback_count", 0)),
            "mean_latency_s": round(float(mean_latency), 4),
            "total_tokens": int(self.qwen_stats.get("total_tokens", 0)),
            "timeout_count": int(self.qwen_stats.get("timeout_count", 0)),
            "early_fallback_count": int(self.qwen_stats.get("early_fallback_count", 0)),
            "last_error": errors[-1] if errors else None,
        }

        blacklist_json = [[float(v) for v in point] for point in self.blacklist]
        strikes_json = {
            "{0:.1f},{1:.1f},{2:.1f}".format(*key): int(value)
            for key, value in self.strike_counts.items()
        }

        summary = {
            "config": config_dict,
            "mode": self.config.mode,
            "state": self.state,
            "elapsed_s": round(self.elapsed_s, 4),
            "budget_s": float(self.config.budget_s),
            "budget_start_s": self.budget_start_s,
            "travel_distance_m": round(float(self.travel_distance_m), 4),
            "initial_coverage": initial_coverage,
            "active_end_coverage": _coverage_to_dict(self.active_end_coverage)
            if self.active_end_coverage is not None
            else final_coverage,
            "final_coverage": final_coverage,
            "coverage_delta_pct": round(float(delta_pct), 4),
            "coverage_timeline": _jsonable(self.coverage_timeline),
            "decision_log": _jsonable(self.decision_log),
            "visit_log": _jsonable(self.visit_log),
            "history": _jsonable(self.history),
            "blacklist_count": len(self.blacklist),
            "blacklist": blacklist_json,
            "strike_counts": strikes_json,
            "qwen_stats": qwen_summary,
            "counts": {
                "timeline_entries": len(self.coverage_timeline),
                "decisions": len(self.decision_log),
                "visits": len(self.visit_log),
                "planned_queue": len(self.planned_queue),
            },
            "active_candidate_id": (
                _candidate_id(self.active_candidate)
                if self.active_candidate is not None
                else None
            ),
            "planned_queue_ids": [
                _candidate_id(candidate) for candidate in self.planned_queue
            ],
            "mission_reports": _jsonable(self.mission_reports),
            "mission_report": _jsonable(self.latest_mission_report),
            "qwen_trace": _jsonable(self.qwen_trace),
            "fault_reason": self.fault_reason,
        }
        return _jsonable(summary)

    # -- state transitions -------------------------------------------------
    def _enter_active(self, now_s: float) -> None:
        self.state = STATE_ACTIVE
        self.budget_start_s = float(now_s)
        coverage = self._compute_coverage_dict()
        self.initial_coverage = coverage
        self._last_coverage = coverage
        self._last_timeline_s = float(now_s)
        self.coverage_timeline.append(self._timeline_entry(0.0, coverage))
        self._emit(
            "state_transition",
            from_state=STATE_WAITING,
            to_state=STATE_ACTIVE,
            total_voxels=self._latest_total_voxels,
            known_voxels=self._latest_known_voxels,
            overall_known_pct=coverage.get("overall_known_pct", 0.0),
        )

    def _process_pending_commands(self, now_s: float) -> None:
        with self._lock:
            return_home = self._pending_return_home
            stop_mission = self._pending_stop_mission
            pending_mission = self._pending_mission
            self._pending_return_home = False
            self._pending_stop_mission = False
            self._pending_mission = None

        if return_home and self.state not in (
            STATE_RETURNING_HOME,
            STATE_LANDING,
            STATE_DONE,
        ):
            self._clear_active_goal()
            self.planned_queue = []
            self._enter_returning_home(now_s, "user_return_home")
            return

        if stop_mission and self.state in (STATE_ACTIVE, STATE_MISSION_ACTIVE):
            self._enter_hover_standby(now_s, "user_stop_mission")
            return

        if pending_mission is not None and self.state in (
            STATE_ACTIVE,
            STATE_HOVER_STANDBY,
            STATE_MISSION_ACTIVE,
        ):
            mission_text, budget_s = pending_mission
            self._enter_mission_active(now_s, mission_text, budget_s)

    def _enter_hover_standby(self, now_s: float, reason: str) -> None:
        previous = self.state
        self._clear_active_goal()
        self.planned_queue = []
        self.model_done_requested = False
        self.state = STATE_HOVER_STANDBY
        self._pending_publish_goal = None
        if previous == STATE_ACTIVE and self.active_end_coverage is None:
            self.active_end_coverage = self._compute_coverage_dict()
        self._emit(
            "state_transition",
            from_state=previous,
            to_state=STATE_HOVER_STANDBY,
            reason=reason,
        )

    def _enter_mission_active(
        self, now_s: float, mission_text: str, budget_s: float
    ) -> None:
        previous = self.state
        self._clear_active_goal()
        self.planned_queue = []
        self.model_done_requested = False
        self._no_candidate_streak = 0
        self._last_plan_request_s = -1.0e9
        self._last_plan_s = -1.0e9
        with self._lock:
            self._plan_result = None
            self._mission_index += 1
            self._active_mission_text = str(mission_text)
            self._active_mission_budget_s = float(budget_s)
            self._mission_start_s = float(now_s)
            self.latest_mission_report = None
        self.state = STATE_MISSION_ACTIVE
        self._emit(
            "state_transition",
            from_state=previous,
            to_state=STATE_MISSION_ACTIVE,
            mission=str(mission_text),
            budget_s=float(budget_s),
            mission_index=int(self._mission_index),
        )

    def _check_active_end(self, now_s: float) -> None:
        if self.state not in (STATE_ACTIVE, STATE_MISSION_ACTIVE):
            return

        active_budget = (
            float(self._active_mission_budget_s)
            if self.state == STATE_MISSION_ACTIVE
            else float(self.config.budget_s)
        )
        if self.elapsed_s >= active_budget:
            self._finish_active(now_s, "budget")
            return

        if self.active_candidate is not None or self.planned_queue:
            return
        if self.planning_in_flight:
            return

        if self.model_done_requested:
            self._finish_active(now_s, "model_done")
            return
        if self._no_candidate_streak >= 2:
            self._finish_active(now_s, "no_candidates")

    def _finish_active(self, now_s: float, reason: str) -> None:
        was_mission = self.state == STATE_MISSION_ACTIVE
        if self.active_candidate is not None:
            self._emit(
                "goal_aborted",
                candidate_id=_candidate_id(self.active_candidate),
                reason=reason,
                realized_gain=max(
                    0, int(self._latest_known_voxels) - int(self._known_before_goal)
                ),
            )
        self._clear_active_goal()
        self.planned_queue = []
        self.final_coverage = self._compute_coverage_dict()
        if not was_mission:
            self.active_end_coverage = dict(self.final_coverage)
        self._emit(
            "mission_finished" if was_mission else "active_finished",
            reason=reason,
            mission=self._active_mission_text,
            elapsed_s=round(self.elapsed_s, 3),
            overall_known_pct=self.final_coverage.get("overall_known_pct", 0.0),
        )
        if was_mission or self.config.standby_after_recon:
            self._enter_hover_standby(now_s, reason)
            return
        if self.config.return_home_on_budget:
            self._enter_returning_home(now_s, reason)
        else:
            self._enter_landing(now_s, reason)

    def _enter_returning_home(self, now_s: float, reason: str) -> None:
        previous = self.state
        self.state = STATE_RETURNING_HOME
        self._home_started_s = float(now_s)
        self._last_home_resend_s = float(now_s)
        self._home_motion_ref_s = float(now_s)
        self._home_motion_ref_xyz = (
            self._last_uav_xyz.copy() if self._last_uav_xyz is not None else None
        )
        self._pending_publish_goal = tuple(float(v) for v in self.config.home_pose)  # type: ignore[assignment]
        self._emit(
            "state_transition",
            from_state=previous,
            to_state=STATE_RETURNING_HOME,
            reason=reason,
            home_pose=list(self.config.home_pose),
        )

    def _enter_landing(self, now_s: float, reason: str) -> None:
        previous = self.state
        self.state = STATE_LANDING
        self._landing_started_s = float(now_s)
        self._pending_publish_goal = None
        self._emit(
            "state_transition",
            from_state=previous,
            to_state=STATE_LANDING,
            reason=reason,
            trigger_land=True,
        )

    def _enter_done(self, now_s: float, reason: str) -> None:
        previous = self.state
        self.state = STATE_DONE
        self._pending_publish_goal = None
        self.final_coverage = self._compute_coverage_dict()
        self._emit(
            "state_transition",
            from_state=previous,
            to_state=STATE_DONE,
            reason=reason,
        )

    def _check_odom_divergence(
        self, now_s: float, pose: Tuple[float, float, float, float]
    ) -> Optional[str]:
        if not self.config.odom_guard_enabled:
            return None
        if self.state not in (
            STATE_ACTIVE,
            STATE_MISSION_ACTIVE,
            STATE_HOVER_STANDBY,
            STATE_RETURNING_HOME,
        ):
            return None
        x, y, z = float(pose[0]), float(pose[1]), float(pose[2])
        if z < float(self.config.odom_z_min_m) or z > float(self.config.odom_z_max_m):
            return "odom_z_out_of_bounds:{0:.2f}m (valid [{1:.1f}, {2:.1f}])".format(
                z, self.config.odom_z_min_m, self.config.odom_z_max_m
            )
        if abs(x) > 1500.0 or abs(y) > 1500.0:
            return "odom_xy_out_of_bounds:({0:.1f},{1:.1f})".format(x, y)
        if self._last_uav_xyz is not None and self._last_pose_s is not None:
            dt_s = abs(float(now_s) - float(self._last_pose_s))
            jump_m = float(
                np.linalg.norm(
                    np.asarray([x, y, z], dtype=np.float64) - self._last_uav_xyz
                )
            )
            if jump_m > float(self.config.odom_max_jump_m) and (
                dt_s <= 2.0 or jump_m > 50.0
            ):
                return "odom_jump:{0:.2f}m in {1:.2f}s (limit={2:.1f}m)".format(
                    jump_m, dt_s, self.config.odom_max_jump_m
                )
        return None

    def _enter_fault_odom_diverged(
        self,
        now_s: float,
        reason: str,
        bad_pose: Tuple[float, float, float, float],
    ) -> None:
        previous = self.state
        self._clear_active_goal()
        self.planned_queue = []
        self._pending_publish_goal = None
        with self._lock:
            self._plan_result = None
            self._sandbox_round_in_flight = False
            self.fault_reason = str(reason)
            self.state = STATE_FAULT_ODOM_DIVERGED
        self.final_coverage = self._compute_coverage_dict()
        self._emit(
            "odom_diverged_fault",
            from_state=previous,
            to_state=STATE_FAULT_ODOM_DIVERGED,
            reason=str(reason),
            bad_pose=[round(float(v), 2) for v in bad_pose[:3]],
            last_valid_pose=(
                [round(float(v), 2) for v in self._last_uav_pose[:3]]
                if self._last_uav_pose is not None
                else None
            ),
        )

    # -- snapshot / pose ---------------------------------------------------
    def _update_travel(self, pose: Sequence[float]) -> None:
        xyz = np.asarray(pose[:3], dtype=np.float64)
        if not np.all(np.isfinite(xyz)):
            return
        if self._last_uav_xyz is not None:
            distance = float(np.linalg.norm(xyz - self._last_uav_xyz))
            if math.isfinite(distance) and distance > 0.0:
                self.travel_distance_m += distance
        self._last_uav_xyz = xyz

    def _update_snapshot(
        self, map_snapshot: Tuple[np.ndarray, np.ndarray]
    ) -> bool:
        try:
            if not isinstance(map_snapshot, (tuple, list)) or len(map_snapshot) != 2:
                return False
            raw_xyz, raw_labels = map_snapshot
        except Exception:
            return False

        try:
            xyz = np.asarray(raw_xyz, dtype=np.float32)
            labels = np.asarray(raw_labels).reshape(-1)
        except Exception:
            return False

        if xyz.ndim != 2 or xyz.shape[1] < 3 or xyz.shape[0] == 0:
            return False
        if labels.size != xyz.shape[0]:
            return False

        xyz = np.ascontiguousarray(xyz[:, :3], dtype=np.float32)
        labels = np.ascontiguousarray(labels, dtype=np.uint8).reshape(-1)
        self.latest_xyz = xyz
        self.latest_labels = labels
        self._has_snapshot = True
        self._latest_total_voxels = int(xyz.shape[0])
        self._latest_known_voxels = int(np.count_nonzero(labels != 0))
        return True

    def _compute_coverage_dict(self) -> Dict[str, Any]:
        if self.latest_xyz is None or self.latest_labels is None:
            return _empty_coverage()
        try:
            hole_extractor, _ = _core_modules()
            coverage = hole_extractor.compute_coverage_summary(
                self.latest_xyz,
                self.latest_labels,
                self._hole_extractor_config(),
            )
            return _coverage_to_dict(coverage)
        except Exception:
            return self._fallback_coverage_dict()

    def _fallback_coverage_dict(self) -> Dict[str, Any]:
        """Standalone fallback in case the sibling extractor is unavailable."""
        if self.latest_xyz is None or self.latest_labels is None:
            return _empty_coverage()
        xyz = self.latest_xyz
        labels = self.latest_labels
        total = int(xyz.shape[0])
        if total == 0:
            return _empty_coverage()
        known_mask = labels != 0
        known = int(np.count_nonzero(known_mask))

        section = self.recon_cfg_dict.get("hole_extraction", {})
        if not isinstance(section, Mapping):
            section = {}
        thresholds = section.get("layer_thresholds_m", {})
        if not isinstance(thresholds, Mapping):
            thresholds = {}
        ground_max = _as_float(thresholds.get("ground_max_z", 2.5), 2.5)
        facade_max = _as_float(thresholds.get("facade_max_z", 6.9), 6.9)

        z = xyz[:, 2]
        masks = (
            z < ground_max,
            (z >= ground_max) & (z < facade_max),
            z >= facade_max,
        )
        layers: Dict[str, Dict[str, Any]] = {}
        for name, mask in zip(_LAYER_NAMES, masks):
            layer_total = int(np.count_nonzero(mask))
            layer_known = int(np.count_nonzero(known_mask & mask))
            layers[name] = {
                "total": layer_total,
                "known": layer_known,
                "unknown": layer_total - layer_known,
                "known_pct": (100.0 * layer_known / layer_total) if layer_total else 0.0,
            }
        overall = (100.0 * known / total) if total else 0.0
        return {
            "total_voxels": total,
            "known_voxels": known,
            "unknown_voxels": total - known,
            "overall_known_pct": overall,
            "layers": layers,
        }

    def _hole_extractor_config(self) -> Any:
        if self._hole_cfg_cache is None:
            hole_extractor, _ = _core_modules()
            self._hole_cfg_cache = hole_extractor.HoleExtractorConfig.from_dict(
                self.recon_cfg_dict
            )
        return self._hole_cfg_cache

    def _planner_config(self) -> Any:
        if self._planner_cfg_cache is None:
            _, viewpoint_planner = _core_modules()
            planner_cfg = viewpoint_planner.ViewpointPlannerConfig.from_dict(
                self.recon_cfg_dict
            )
            planner_cfg.blacklist_radius_m = float(self.config.blacklist_radius_m)
            self._planner_cfg_cache = planner_cfg
        return self._planner_cfg_cache

    def _camera_model(self) -> Any:
        if self._camera_cache is None:
            _, viewpoint_planner = _core_modules()
            self._camera_cache = viewpoint_planner.CameraModel.from_dict(
                self.recon_cfg_dict
            )
        return self._camera_cache

    # -- goal lifecycle ----------------------------------------------------
    def _activate_next_goal(self, now_s: float) -> bool:
        while self.planned_queue:
            candidate = self.planned_queue.pop(0)
            if self._candidate_is_blacklisted(candidate):
                self._emit(
                    "candidate_skipped",
                    candidate_id=_candidate_id(candidate),
                    reason="blacklist",
                )
                continue

            self.active_candidate = candidate
            self._goal_phase = "flying"
            self._goal_started_s = float(now_s)
            self._hover_started_s = None
            self._hover_end_s = None
            self._known_before_goal = int(self._latest_known_voxels)
            self._last_resend_s = float(now_s)
            self._motion_ref_s = float(now_s)
            self._motion_ref_xyz = (
                self._last_uav_xyz.copy() if self._last_uav_xyz is not None else None
            )
            self._pending_publish_goal = _candidate_viewpoint(candidate)
            self._emit(
                "goal_selected",
                candidate_id=_candidate_id(candidate),
                layer=_candidate_layer(candidate),
                viewpoint=list(_candidate_viewpoint(candidate)),
                expected_gain=_candidate_expected_gain(candidate),
                queue_length=len(self.planned_queue),
            )
            return True
        return False

    def _process_active_goal(self, now_s: float) -> None:
        candidate = self.active_candidate
        if candidate is None:
            return
        if self._last_uav_pose is None:
            return

        viewpoint = _candidate_viewpoint(candidate)
        uav_xyz = np.asarray(self._last_uav_pose[:3], dtype=np.float64)
        goal_xyz = np.asarray(viewpoint[:3], dtype=np.float64)
        distance = float(np.linalg.norm(uav_xyz - goal_xyz))

        if self._goal_phase == "flying":
            if distance <= float(self.config.reach_radius_m):
                self._goal_phase = "hovering"
                self._hover_started_s = float(now_s)
                self._hover_end_s = float(now_s) + float(
                    self.config.hover_observe_s
                )
                self._emit(
                    "goal_reached",
                    candidate_id=_candidate_id(candidate),
                    distance_m=round(distance, 3),
                    hover_observe_s=float(self.config.hover_observe_s),
                )
                return

            goal_started = (
                float(self._goal_started_s)
                if self._goal_started_s is not None
                else float(now_s)
            )
            if float(now_s) - goal_started >= float(self.config.goal_timeout_s):
                self._finish_goal_timeout(now_s)
                return

            self._maybe_resend_goal(now_s, candidate, uav_xyz)
            return

        if self._goal_phase == "hovering":
            hover_end = (
                float(self._hover_end_s)
                if self._hover_end_s is not None
                else float(now_s)
            )
            if float(now_s) >= hover_end:
                self._settle_goal(now_s)

    def _maybe_resend_goal(
        self,
        now_s: float,
        candidate: Any,
        uav_xyz: np.ndarray,
    ) -> None:
        ref_s = (
            float(self._motion_ref_s)
            if self._motion_ref_s is not None
            else float(now_s)
        )
        if float(now_s) - ref_s < float(self.config.resend_interval_s):
            return

        if self._motion_ref_xyz is None:
            moved = float("inf")
        else:
            moved = float(np.linalg.norm(uav_xyz - self._motion_ref_xyz))

        if moved < _STUCK_MOVE_EPS_M:
            self._pending_publish_goal = _candidate_viewpoint(candidate)
            self._last_resend_s = float(now_s)
            self._emit(
                "goal_resend",
                candidate_id=_candidate_id(candidate),
                moved_m=round(moved, 3),
                reason="stuck",
            )

        self._motion_ref_s = float(now_s)
        self._motion_ref_xyz = uav_xyz.copy()

    def _settle_goal(self, now_s: float) -> None:
        candidate = self.active_candidate
        if candidate is None:
            self._clear_active_goal()
            return

        known_after = int(self._latest_known_voxels)
        realized_gain = max(0, known_after - int(self._known_before_goal))
        expected_gain = _candidate_expected_gain(candidate)
        low_yield = (
            expected_gain > 0
            and realized_gain
            < float(self.config.low_yield_ratio) * float(expected_gain)
        )

        visit = self._record_visit(
            now_s,
            status="visited",
            realized_gain=realized_gain,
            strike=False,
            extra={"low_yield": bool(low_yield)},
        )
        if low_yield:
            self._register_strike(candidate, now_s, reason="low_yield")
            self._emit(
                "low_yield",
                candidate_id=_candidate_id(candidate),
                expected_gain=expected_gain,
                realized_gain=realized_gain,
                ratio=round(
                    (realized_gain / expected_gain) if expected_gain else 0.0, 4
                ),
            )

        self._emit(
            "goal_settled",
            candidate_id=_candidate_id(candidate),
            status="visited",
            realized_gain=realized_gain,
            expected_gain=expected_gain,
            known_voxels=known_after,
            flight_s=round(
                max(
                    0.0,
                    float(
                        self._hover_started_s
                        if self._hover_started_s is not None
                        else (self._goal_started_s or now_s)
                    )
                    - float(self._goal_started_s or now_s),
                ),
                3,
            ),
            hover_s=round(
                max(
                    0.0,
                    float(now_s)
                    - float(
                        self._hover_started_s
                        if self._hover_started_s is not None
                        else now_s
                    ),
                ),
                3,
            ),
        )
        _ = visit
        self._clear_active_goal()
        self._activate_next_goal(now_s)

    def _finish_goal_timeout(self, now_s: float) -> None:
        candidate = self.active_candidate
        if candidate is None:
            return
        self._record_visit(now_s, status="timeout", strike=False)
        self._register_strike(candidate, now_s, reason="timeout")
        self._emit(
            "goal_timeout",
            candidate_id=_candidate_id(candidate),
            timeout_s=float(self.config.goal_timeout_s),
        )
        self._clear_active_goal()
        self._activate_next_goal(now_s)

    def _clear_active_goal(self) -> None:
        self.active_candidate = None
        self._goal_phase = None
        self._goal_started_s = None
        self._hover_started_s = None
        self._hover_end_s = None
        self._known_before_goal = int(self._latest_known_voxels)
        self._last_resend_s = None
        self._motion_ref_s = None
        self._motion_ref_xyz = None

    def _record_visit(
        self,
        now_s: float,
        status: str,
        realized_gain: Optional[int] = None,
        strike: bool = False,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        candidate = self.active_candidate
        if candidate is None:
            return None

        known_after = int(self._latest_known_voxels)
        if realized_gain is None:
            realized_gain = max(0, known_after - int(self._known_before_goal))

        goal_started = (
            float(self._goal_started_s)
            if self._goal_started_s is not None
            else float(now_s)
        )
        hover_started = (
            float(self._hover_started_s)
            if self._hover_started_s is not None
            else goal_started
        )
        flight_s = max(0.0, hover_started - goal_started)
        hover_s = max(0.0, float(now_s) - hover_started) if status == "visited" else 0.0

        entry: Dict[str, Any] = {
            "t_s": round(self.elapsed_s, 3),
            "candidate_id": _candidate_id(candidate),
            "source_hole_id": _candidate_source_hole(candidate),
            "layer": _candidate_layer(candidate),
            "hole_xyz": [round(v, 2) for v in _candidate_centroid(candidate)],
            "viewpoint": [round(v, 3) for v in _candidate_viewpoint(candidate)],
            "expected_gain": int(_candidate_expected_gain(candidate)),
            "realized_gain": int(realized_gain),
            "known_before": int(self._known_before_goal),
            "known_after": known_after,
            "status": str(status),
            "flight_s": round(flight_s, 3),
            "hover_s": round(hover_s, 3),
        }
        if extra:
            entry.update(extra)
        self.visit_log.append(entry)

        history_entry = {
            "candidate_id": entry["candidate_id"],
            "layer": entry["layer"],
            "hole_xyz": entry["hole_xyz"],
            "expected_gain": entry["expected_gain"],
            "realized_gain": entry["realized_gain"],
            "status": entry["status"],
            "t_s": entry["t_s"],
        }
        self.history.append(history_entry)
        if len(self.history) > _VISIT_HISTORY_LIMIT:
            self.history = self.history[-_VISIT_HISTORY_LIMIT:]

        if strike:
            self._register_strike(candidate, now_s, reason=status)
        return entry

    # -- blacklist / strikes ----------------------------------------------
    @staticmethod
    def _region_key(centroid: Sequence[float]) -> Tuple[int, int, int]:
        return (
            int(round(_as_float(centroid[0], 0.0) / 2.0)),
            int(round(_as_float(centroid[1], 0.0) / 2.0)),
            int(round(_as_float(centroid[2], 0.0) / 2.0)),
        )

    def _register_strike(self, candidate: Any, now_s: float, reason: str) -> int:
        centroid = _candidate_centroid(candidate)
        c_arr = np.asarray(centroid, dtype=np.float64)
        radius = max(4.0, float(self.config.blacklist_radius_m))
        matched_key: Optional[Tuple[int, int, int]] = None
        for existing_key in self.strike_counts.keys():
            ex = np.asarray([existing_key[0] * 2.0, existing_key[1] * 2.0, existing_key[2] * 2.0], dtype=np.float64)
            if float(np.linalg.norm(c_arr[:2] - ex[:2])) <= radius:
                matched_key = existing_key
                break
        key = matched_key if matched_key is not None else self._region_key(centroid)
        count = int(self.strike_counts.get(key, 0)) + 1
        self.strike_counts[key] = count
        self._emit(
            "strike",
            candidate_id=_candidate_id(candidate),
            reason=str(reason),
            strike_count=count,
            threshold=int(self.config.low_yield_strikes),
        )

        if count >= int(self.config.low_yield_strikes):
            already = False
            for point in self.blacklist:
                delta = np.asarray(point, dtype=np.float64) - np.asarray(
                    centroid, dtype=np.float64
                )
                if float(np.linalg.norm(delta)) < 1.0e-3:
                    already = True
                    break
            if not already:
                self.blacklist.append(
                    (float(centroid[0]), float(centroid[1]), float(centroid[2]))
                )
                self._emit(
                    "blacklist_added",
                    candidate_id=_candidate_id(candidate),
                    hole_xyz=[float(v) for v in centroid],
                    strike_count=count,
                )
        return count

    def _candidate_is_blacklisted(self, candidate: Any) -> bool:
        if not self.blacklist:
            return False
        centroid = np.asarray(_candidate_centroid(candidate), dtype=np.float64)
        radius = float(self.config.blacklist_radius_m)
        for point in self.blacklist:
            if float(np.linalg.norm(centroid - np.asarray(point, dtype=np.float64))) <= radius:
                return True
        return False

    # -- coverage timeline -------------------------------------------------
    def _timeline_entry(
        self,
        t_s: float,
        coverage: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cov = coverage if coverage is not None else self._compute_coverage_dict()
        uav_xyz: List[float] = []
        if self._last_uav_pose is not None:
            uav_xyz = [round(float(v), 3) for v in self._last_uav_pose[:3]]
        return {
            "t_s": round(float(t_s), 3),
            "total_voxels": int(cov.get("total_voxels", 0)),
            "known_voxels": int(cov.get("known_voxels", 0)),
            "overall_known_pct": round(
                float(cov.get("overall_known_pct", 0.0)), 4
            ),
            "ground_pct": round(_coverage_layer_pct(cov, "ground"), 4),
            "facade_pct": round(_coverage_layer_pct(cov, "facade"), 4),
            "roof_pct": round(_coverage_layer_pct(cov, "roof"), 4),
            "travel_distance_m": round(float(self.travel_distance_m), 3),
            "uav_xyz": uav_xyz,
        }

    def _record_timeline(self, now_s: float) -> None:
        if self._last_timeline_s is None:
            self._last_timeline_s = float(now_s)
            return
        if float(now_s) - float(self._last_timeline_s) < float(
            self.config.timeline_interval_s
        ):
            return
        coverage = self._compute_coverage_dict()
        self._last_coverage = coverage
        self.coverage_timeline.append(self._timeline_entry(self.elapsed_s, coverage))
        self._last_timeline_s = float(now_s)

    # -- return home -------------------------------------------------------
    def _process_returning_home(self, now_s: float) -> None:
        if self._last_uav_pose is None:
            return
        uav_xyz = np.asarray(self._last_uav_pose[:3], dtype=np.float64)
        home_xyz = np.asarray(self.config.home_pose[:3], dtype=np.float64)
        distance = float(np.linalg.norm(uav_xyz - home_xyz))

        if distance <= _HOME_REACH_RADIUS_M:
            self._enter_landing(now_s, "home_reached")
            return

        started = (
            float(self._home_started_s)
            if self._home_started_s is not None
            else float(now_s)
        )
        if float(now_s) - started >= _HOME_TIMEOUT_S:
            self._enter_landing(now_s, "home_timeout")
            return

        ref_s = (
            float(self._home_motion_ref_s)
            if self._home_motion_ref_s is not None
            else float(now_s)
        )
        if float(now_s) - ref_s < float(self.config.resend_interval_s):
            return

        if self._home_motion_ref_xyz is None:
            moved = float("inf")
        else:
            moved = float(np.linalg.norm(uav_xyz - self._home_motion_ref_xyz))
        if moved < _STUCK_MOVE_EPS_M:
            self._pending_publish_goal = tuple(
                float(v) for v in self.config.home_pose
            )  # type: ignore[assignment]
            self._last_home_resend_s = float(now_s)
            self._emit("home_resend", moved_m=round(moved, 3), reason="stuck")

        self._home_motion_ref_s = float(now_s)
        self._home_motion_ref_xyz = uav_xyz.copy()

    # -- planning: trigger / fallback / consume ---------------------------
    def _maybe_start_planning(self, now_s: float) -> None:
        if self.state not in (STATE_ACTIVE, STATE_MISSION_ACTIVE) or self._shutdown:
            return
        if self.latest_xyz is None or self.latest_labels is None:
            return
        active_budget = (
            float(self._active_mission_budget_s)
            if self.state == STATE_MISSION_ACTIVE
            else float(self.config.budget_s)
        )
        if self.elapsed_s >= active_budget:
            return

        queue_length = len(self.planned_queue)
        has_active = self.active_candidate is not None
        hovering = self._goal_phase == "hovering"

        if queue_length == 0:
            needs_plan = True
        elif queue_length <= 1 and (
            hovering
            or (float(now_s) - float(self._last_plan_s))
            >= float(self.config.replan_interval_s)
        ):
            needs_plan = True
        else:
            needs_plan = False
        if not needs_plan:
            return

        with self._lock:
            if self._plan_in_flight or self._plan_result is not None:
                return
            if self._plan_thread is not None and self._plan_thread.is_alive():
                return

        min_gap = _PLAN_MIN_GAP_ACTIVE_S if has_active else _PLAN_MIN_GAP_IDLE_S
        if (
            self._last_plan_request_s > -1.0e8
            and float(now_s) - float(self._last_plan_request_s) < min_gap
        ):
            return
        if not has_active and queue_length == 0 and self._no_candidate_streak >= 2:
            return

        self._start_planning(now_s)
        # A fast injected mock may already be done; consume immediately so a
        # single-step unit test sees the goal without an extra tick.
        self._consume_plan_result(now_s)

    def _start_planning(self, now_s: float) -> None:
        xyz = self.latest_xyz
        labels = self.latest_labels
        if xyz is None or labels is None:
            return
        pose = self._last_uav_pose or self.config.home_pose

        started_thread: Optional[threading.Thread] = None
        with self._lock:
            if self._shutdown or self._plan_in_flight or self._plan_result is not None:
                return
            self._plan_in_flight = True
            self._plan_started_s = float(now_s)
            self._last_plan_request_s = float(now_s)
            self._plan_step_idx += 1
            self._plan_request_step_idx = int(self._plan_step_idx)
            self._fallback_used_for_plan = False
            self._sandbox_round_in_flight = False
            self._preview_ready_wall_s = None
            self._preview_candidates = []
            self._preview_greedy = None
            self._skipped_ids = set()

            trajectory_xy = self._trajectory_xy()
            args = (
                xyz,
                labels,
                tuple(float(v) for v in pose),
                trajectory_xy,
                float(self.budget_left_s),
                [dict(item) for item in self.history],
                [tuple(float(v) for v in point) for point in self.blacklist],
                int(self._plan_request_step_idx),
            )
            thread = threading.Thread(
                target=self._plan_thread_main,
                args=args,
                name="callis-active-recon-planner",
                daemon=True,
            )
            self._plan_thread = thread
            thread.start()
            started_thread = thread

        # Injected mock workers are usually instantaneous.  Give them a short
        # grace period (outside the lock) so offline tests can observe the goal
        # in the same step; real/default planning remains fully asynchronous.
        if callable(self.plan_worker_fn) and started_thread is not None:
            started_thread.join(timeout=0.05)

    def _plan_thread_main(
        self,
        xyz: np.ndarray,
        labels: np.ndarray,
        uav_pose: Tuple[float, float, float, float],
        trajectory_xy: Optional[np.ndarray],
        time_left_s: float,
        history: List[Dict[str, Any]],
        blacklist: List[Tuple[float, float, float]],
        step_idx: int,
    ) -> None:
        try:
            if callable(self.plan_worker_fn):
                raw = self.plan_worker_fn(
                    xyz,
                    labels,
                    uav_pose,
                    trajectory_xy,
                    time_left_s,
                    history,
                    blacklist,
                    step_idx,
                )
            else:
                raw = self._default_plan_worker(
                    xyz,
                    labels,
                    uav_pose,
                    trajectory_xy,
                    time_left_s,
                    history,
                    blacklist,
                    step_idx,
                )
        except Exception as exc:  # noqa: BLE001 - containment is intentional
            raw = {
                "candidates": [],
                "decision": None,
                "source": "error",
                "error": "{0}: {1}".format(type(exc).__name__, exc),
            }

        with self._lock:
            if self._shutdown:
                self._plan_in_flight = False
                return
            self._plan_result = raw
            self._plan_in_flight = False

    def _default_plan_worker(
        self,
        xyz: np.ndarray,
        labels: np.ndarray,
        uav_pose: Tuple[float, float, float, float],
        trajectory_xy: Optional[np.ndarray],
        time_left_s: float,
        history: List[Dict[str, Any]],
        blacklist: List[Tuple[float, float, float]],
        step_idx: int,
    ) -> Dict[str, Any]:
        hole_extractor, viewpoint_planner = _core_modules()

        holes, coverage_obj = hole_extractor.extract_unknown_holes(
            xyz, labels, self._hole_extractor_config()
        )
        coverage = _coverage_to_dict(coverage_obj)
        visited_regions = [
            tuple(float(v) for v in entry["hole_xyz"])
            for entry in self.visit_log
            if isinstance(entry.get("hole_xyz"), (list, tuple)) and len(entry["hole_xyz"]) >= 3
        ]
        visited_viewpoints = [
            tuple(float(v) for v in entry["viewpoint"][:3])
            for entry in self.visit_log
            if isinstance(entry.get("viewpoint"), (list, tuple)) and len(entry["viewpoint"]) >= 3
        ]
        candidates = viewpoint_planner.plan_viewpoint_candidates(
            xyz,
            labels,
            holes,
            uav_pose=uav_pose,
            config=self._planner_config(),
            camera=self._camera_model(),
            blacklist=blacklist,
            visited_regions=visited_regions,
            visited_viewpoints=visited_viewpoints,
        )
        greedy = self._select_greedy(candidates)
        self._publish_candidate_preview(
            candidates, coverage, holes, greedy, step_idx
        )

        mission_text = self.current_mission_text
        phase_name = str(self.state)
        payload = self._build_qwen_payload(
            mission_text=mission_text,
            uav_pose=uav_pose,
            time_left_s=time_left_s,
            coverage=coverage,
            candidates=candidates,
            history=history,
        )

        decision: Optional[Dict[str, Any]] = None
        source = "greedy"
        error: Optional[str] = None
        fallback_reason: Optional[str] = None
        qwen_meta: Dict[str, Any] = {}
        som_path: Optional[str] = None
        som_error: Optional[str] = None
        sandbox_calls_trace: List[Dict[str, Any]] = []
        sandbox_views_trace: List[Dict[str, Any]] = []
        trace_prompt_text = ""

        if self.config.mode == "greedy":
            decision = greedy
        elif callable(self.decision_fn):
            decision, error = self._invoke_decision_fn(
                self.decision_fn, payload, candidates, greedy
            )
            if decision is not None:
                source = "decision_fn"
            else:
                source = "greedy_fallback"
                fallback_reason = error or "decision_fn_failed"
                decision = self._fallback_decision(greedy, fallback_reason)
        else:
            prompt_module = self._get_recon_prompt()
            image_bytes = None

            if self.config.mode == "vlm":
                image_bytes, som_path, som_error = self._render_som(
                    xyz, labels, candidates, uav_pose, trajectory_xy, step_idx
                )
                if som_error:
                    qwen_meta["som_error"] = som_error

            client = self._resolve_qwen_client()
            if client is None:
                source = "greedy_fallback"
                fallback_reason = "qwen_client_unavailable"
                decision = self._fallback_decision(greedy, fallback_reason)
                self._record_qwen_not_called(fallback_reason)
            else:
                sandbox_mod = _sandbox_module() if self.config.enable_sandbox_queries else None
                allow_sandbox = bool(
                    self.config.mode == "vlm"
                    and self.config.enable_sandbox_queries
                    and sandbox_mod is not None
                )
                system_prompt, user_text = self._build_recon_prompts(
                    prompt_module,
                    payload,
                    include_image=image_bytes is not None,
                    max_plan_length=self.config.max_plan_length,
                    allow_sandbox_query=allow_sandbox,
                )
                trace_prompt_text = "[SYSTEM]\n{0}\n\n[USER]\n{1}".format(
                    system_prompt, user_text
                )
                qwen_result, call_error, elapsed_s = self._call_qwen_with_timeout(
                    client, system_prompt, user_text, image_bytes
                )
                if call_error is not None:
                    source = "greedy_fallback"
                    fallback_reason = call_error
                    decision = self._fallback_decision(greedy, fallback_reason)
                    self._record_qwen_call(
                        latency_s=elapsed_s,
                        usage={},
                        ok=False,
                        error=call_error,
                        timed_out=(call_error == "qwen_timeout"),
                    )
                    qwen_meta.update(
                        {
                            "ok": False,
                            "latency_s": round(float(elapsed_s), 3),
                            "error": call_error,
                        }
                    )
                else:
                    (
                        ok,
                        parsed,
                        latency_s,
                        usage,
                        response_error,
                    ) = self._extract_qwen_result(qwen_result, elapsed_s)
                    clean_decision: Optional[Dict[str, Any]] = None
                    validation_error: Optional[str] = None
                    if ok and parsed is not None:
                        clean_decision, validation_error = self._sanitize_decision(
                            parsed, candidates, allow_sandbox_query=allow_sandbox
                        )

                    # Bounded 1-round 3-D sandbox tool-use when Qwen requests it.
                    if (
                        clean_decision is not None
                        and allow_sandbox
                        and clean_decision.get("sandbox_queries")
                    ):
                        self._record_qwen_call(
                            latency_s=latency_s,
                            usage=usage,
                            ok=True,
                            error=None,
                            timed_out=False,
                        )
                        with self._lock:
                            self._sandbox_round_in_flight = True
                            self._preview_ready_wall_s = time.monotonic()
                        try:
                            (
                                sb_results,
                                sb_images,
                                sb_calls,
                                sb_views,
                                sb_candidates,
                            ) = self._execute_sandbox_queries(
                                sandbox_mod,
                                xyz,
                                labels,
                                uav_pose,
                                clean_decision["sandbox_queries"],
                                step_idx,
                                existing_candidates=candidates,
                            )
                            sandbox_calls_trace.extend(sb_calls)
                            sandbox_views_trace.extend(sb_views)
                            if sb_candidates:
                                candidates = list(candidates) + sb_candidates
                                payload = self._build_qwen_payload(
                                    mission_text=mission_text,
                                    uav_pose=uav_pose,
                                    time_left_s=time_left_s,
                                    coverage=coverage,
                                    candidates=candidates,
                                    history=history,
                                )
                            sys2, usr2 = self._build_recon_prompts(
                                prompt_module,
                                payload,
                                include_image=image_bytes is not None,
                                max_plan_length=self.config.max_plan_length,
                                allow_sandbox_query=False,
                                sandbox_results=sb_results,
                            )
                            trace_prompt_text = (
                                "[ROUND 1 REASON]\n{0}\n\n[ROUND 2 SYSTEM]\n{1}\n\n[ROUND 2 USER]\n{2}"
                            ).format(clean_decision.get("reason", ""), sys2, usr2)
                            q2_res, q2_err, q2_elapsed = self._call_qwen_with_timeout(
                                client,
                                sys2,
                                usr2,
                                image_bytes,
                                extra_images_png=sb_images,
                            )
                        finally:
                            with self._lock:
                                self._sandbox_round_in_flight = False
                        latency_s = float(latency_s) + float(q2_elapsed)
                        if q2_err is not None:
                            clean_decision = None
                            response_error = q2_err
                            self._record_qwen_call(
                                latency_s=q2_elapsed,
                                usage={},
                                ok=False,
                                error=q2_err,
                                timed_out=(q2_err == "qwen_timeout"),
                            )
                        else:
                            (
                                ok2,
                                parsed2,
                                lat2,
                                usage2,
                                resp_err2,
                            ) = self._extract_qwen_result(q2_res, q2_elapsed)
                            usage = usage2 or usage
                            response_error = resp_err2
                            clean_decision = None
                            validation_error = None
                            if ok2 and parsed2 is not None:
                                clean_decision, validation_error = self._sanitize_decision(
                                    parsed2, candidates, allow_sandbox_query=False
                                )

                    if clean_decision is not None:
                        decision = clean_decision
                        source = "qwen"
                        self._record_qwen_call(
                            latency_s=latency_s,
                            usage=usage,
                            ok=True,
                            error=None,
                            timed_out=False,
                        )
                    else:
                        source = "greedy_fallback"
                        fallback_reason = (
                            response_error
                            or validation_error
                            or "qwen_invalid_decision"
                        )
                        decision = self._fallback_decision(greedy, fallback_reason)
                        self._record_qwen_call(
                            latency_s=latency_s,
                            usage=usage,
                            ok=False,
                            error=fallback_reason,
                            timed_out=False,
                        )
                    qwen_meta.update(
                        {
                            "ok": bool(clean_decision is not None),
                            "latency_s": round(float(latency_s), 3),
                            "usage": _jsonable(usage),
                            "error": (
                                None
                                if clean_decision is not None
                                else fallback_reason
                            ),
                        }
                    )

        if decision is None:
            decision = self._fallback_decision(greedy, "no_decision")
            source = "greedy_fallback"
            fallback_reason = fallback_reason or "no_decision"

        return {
            "candidates": list(candidates),
            "decision": decision,
            "source": source,
            "phase": phase_name,
            "mission": mission_text,
            "coverage": coverage,
            "holes": [hole.to_dict() for hole in holes if hasattr(hole, "to_dict")],
            "greedy": greedy,
            "qwen": qwen_meta,
            "som_path": som_path,
            "som_error": som_error,
            "sandbox_calls": sandbox_calls_trace,
            "sandbox_views": sandbox_views_trace,
            "prompt_text": trace_prompt_text,
            "error": error,
            "fallback_reason": fallback_reason,
        }

    def _publish_candidate_preview(
        self,
        candidates: Sequence[Any],
        coverage: Dict[str, Any],
        holes: Sequence[Any],
        greedy: Dict[str, Any],
        step_idx: int,
    ) -> None:
        with self._lock:
            self._preview_candidates = list(candidates)
            self._preview_greedy = dict(greedy)
            self._preview_coverage = _coverage_to_dict(coverage)
            self._preview_holes = list(holes)
            self._plan_request_step_idx = int(step_idx)
            self._preview_ready_wall_s = time.monotonic()

    def _maybe_use_greedy_fallback(self, now_s: float) -> None:
        if self.active_candidate is not None or self.planned_queue:
            return
        with self._lock:
            if not self._plan_in_flight or self._fallback_used_for_plan:
                return
            if self._sandbox_round_in_flight:
                return
            if self._preview_ready_wall_s is None:
                return
            waited_qwen_s = time.monotonic() - float(self._preview_ready_wall_s)
            if waited_qwen_s < float(self.config.fallback_wait_s):
                return
            candidates = list(self._preview_candidates)
            greedy = dict(self._preview_greedy) if self._preview_greedy else None
            coverage = self._preview_coverage
            holes = list(self._preview_holes)
            if not candidates or greedy is None:
                return
            self._fallback_used_for_plan = True

        fallback_decision = self._fallback_decision(greedy, "fallback_wait")
        with self._lock:
            self.qwen_stats["early_fallback_count"] = int(
                self.qwen_stats.get("early_fallback_count", 0)
            ) + 1
            self.qwen_stats["fallback_count"] = int(
                self.qwen_stats.get("fallback_count", 0)
            ) + 1
        self._emit(
            "plan_fallback",
            reason="fallback_wait",
            candidate_count=len(candidates),
            waited_s=round(float(waited_qwen_s), 3),
        )
        self._apply_plan_result(
            {
                "candidates": candidates,
                "decision": fallback_decision,
                "source": "greedy_fallback",
                "coverage": coverage,
                "holes": holes,
                "greedy": greedy,
                "fallback_reason": "fallback_wait",
            },
            now_s,
        )

    def _consume_plan_result(self, now_s: float) -> None:
        with self._lock:
            raw = self._plan_result
            if raw is None:
                return
            self._plan_result = None
            self._plan_in_flight = False
            self._sandbox_round_in_flight = False
            thread = self._plan_thread
            if thread is not None and not thread.is_alive():
                self._plan_thread = None

        result = self._normalize_plan_result(raw)
        error = result.get("error")
        if error:
            self._emit("plan_error", error=str(error))
            self._no_candidate_streak += 1
            self._last_plan_s = float(now_s)
            self._append_decision_log(
                now_s,
                {
                    "source": "error",
                    "mode": self.config.mode,
                    "plan": [],
                    "skip": [],
                    "done": False,
                    "reason": str(error),
                    "candidate_count": 0,
                    "error": str(error),
                },
            )
            if not result.get("candidates"):
                return

        self._apply_plan_result(result, now_s)

    def _normalize_plan_result(self, raw: Any) -> Dict[str, Any]:
        if raw is None:
            return {
                "candidates": [],
                "decision": None,
                "source": "worker",
                "error": "empty_plan_result",
            }
        if isinstance(raw, (list, tuple)) and not isinstance(raw, Mapping):
            return {
                "candidates": list(raw),
                "decision": None,
                "source": "worker",
            }
        if not isinstance(raw, Mapping):
            return {
                "candidates": [],
                "decision": None,
                "source": "worker",
                "error": "invalid_plan_result_type:{0}".format(type(raw).__name__),
            }

        candidates_raw = raw.get("candidates")
        if candidates_raw is None:
            candidates_raw = raw.get("candidate_list")
        if candidates_raw is None:
            candidates_raw = raw.get("viewpoints")
        if candidates_raw is None:
            candidates_raw = []
        if isinstance(candidates_raw, Mapping):
            candidates = list(candidates_raw.values())
        elif isinstance(candidates_raw, (list, tuple)):
            candidates = list(candidates_raw)
        else:
            candidates = []

        decision = raw.get("decision")
        if decision is None and any(key in raw for key in ("plan", "skip", "done")):
            decision = {
                "plan": raw.get("plan", []),
                "skip": raw.get("skip", []),
                "done": raw.get("done", False),
                "reason": raw.get("reason", ""),
            }

        qwen_meta = raw.get("qwen")
        if not isinstance(qwen_meta, Mapping):
            qwen_meta = {}
        else:
            qwen_meta = dict(qwen_meta)
        if "latency_s" in raw and "latency_s" not in qwen_meta:
            qwen_meta["latency_s"] = raw.get("latency_s")
        if "qwen_ok" in raw and "ok" not in qwen_meta:
            qwen_meta["ok"] = raw.get("qwen_ok")
        if "qwen_error" in raw and "error" not in qwen_meta:
            qwen_meta["error"] = raw.get("qwen_error")

        return {
            "candidates": candidates,
            "decision": decision,
            "source": str(raw.get("source") or raw.get("decision_source") or "worker"),
            "phase": raw.get("phase"),
            "mission": raw.get("mission"),
            "coverage": raw.get("coverage"),
            "holes": list(raw.get("holes") or []),
            "greedy": raw.get("greedy"),
            "qwen": qwen_meta,
            "som_path": raw.get("som_path"),
            "som_error": raw.get("som_error"),
            "sandbox_calls": list(raw.get("sandbox_calls") or []),
            "sandbox_views": list(raw.get("sandbox_views") or []),
            "prompt_text": raw.get("prompt_text"),
            "error": raw.get("error"),
            "fallback_reason": raw.get("fallback_reason"),
            "trajectory_xy": raw.get("trajectory_xy"),
        }

    def _apply_plan_result(self, result: Dict[str, Any], now_s: float) -> None:
        if self.state not in (STATE_ACTIVE, STATE_MISSION_ACTIVE):
            return
        candidates = [candidate for candidate in result.get("candidates", [])]
        source = str(result.get("source") or "worker")
        error = result.get("error")
        fallback_reason = result.get("fallback_reason")
        qwen_meta = result.get("qwen") if isinstance(result.get("qwen"), Mapping) else {}

        decision = result.get("decision")
        if decision is None:
            greedy = result.get("greedy") or self._select_greedy(candidates)
            decision = greedy
            if source in ("worker", "error"):
                source = "greedy"

        clean_decision, validation_error = self._sanitize_decision(decision, candidates)
        if clean_decision is None:
            greedy = result.get("greedy") or self._select_greedy(candidates)
            clean_decision = self._fallback_decision(greedy, validation_error or "invalid")
            source = "greedy_fallback"
            fallback_reason = validation_error or fallback_reason or "invalid_decision"
        decision = clean_decision

        skip_ids = set(str(item) for item in decision.get("skip", []) if isinstance(item, str))
        plan_ids = [str(item) for item in decision.get("plan", []) if isinstance(item, str)]
        by_id = {_candidate_id(candidate): candidate for candidate in candidates}

        selected: List[Any] = []
        for candidate_id in plan_ids:
            if candidate_id in skip_ids:
                continue
            candidate = by_id.get(candidate_id)
            if candidate is not None:
                selected.append(candidate)

        # A valid non-terminal decision must contain at least one usable
        # candidate.  If the model returned only skips, fall back this round.
        if not selected and not bool(decision.get("done")) and candidates:
            greedy = result.get("greedy") or self._select_greedy(candidates)
            clean_decision, _ = self._sanitize_decision(greedy, candidates)
            if clean_decision is not None:
                decision = clean_decision
                source = "greedy_fallback"
                fallback_reason = fallback_reason or "empty_plan"
                skip_ids = set()
                plan_ids = [
                    str(item)
                    for item in decision.get("plan", [])
                    if isinstance(item, str)
                ]
                selected = [
                    by_id[item]
                    for item in plan_ids
                    if item in by_id
                ]

        self.model_done_requested = bool(decision.get("done", False))
        self._skipped_ids = skip_ids
        self._last_decision_source = source
        self._last_plan_s = float(now_s)

        active_id = (
            _candidate_id(self.active_candidate)
            if self.active_candidate is not None
            else None
        )
        new_queue: List[Any] = []
        seen_ids = set()
        for candidate in selected:
            candidate_id = _candidate_id(candidate)
            if active_id is not None and candidate_id == active_id:
                continue
            if candidate_id in seen_ids:
                continue
            seen_ids.add(candidate_id)
            new_queue.append(candidate)
        self.planned_queue = new_queue

        if selected:
            self._no_candidate_streak = 0
        else:
            self._no_candidate_streak += 1

        coverage = result.get("coverage")
        if coverage is not None:
            normalized_coverage = _coverage_to_dict(coverage)
            self._last_coverage = normalized_coverage
            if self.initial_coverage is None:
                self.initial_coverage = normalized_coverage

        log_entry: Dict[str, Any] = {
            "source": source,
            "mode": self.config.mode,
            "phase": str(result.get("phase") or self.state),
            "mission": str(result.get("mission") or self._active_mission_text),
            "plan": list(plan_ids),
            "skip": sorted(skip_ids),
            "done": bool(decision.get("done", False)),
            "reason": str(decision.get("reason", "")),
            "mission_progress": str(decision.get("mission_progress", "")),
            "mission_report": str(decision.get("mission_report", "")),
            "candidate_count": len(candidates),
            "selected_count": len(selected),
            "qwen_ok": bool(qwen_meta.get("ok", False)),
            "qwen_latency_s": _as_float(qwen_meta.get("latency_s", 0.0), 0.0),
            "qwen_error": qwen_meta.get("error"),
            "fallback_reason": fallback_reason,
            "error": error,
            "som_path": result.get("som_path"),
            "sandbox_call_count": len(result.get("sandbox_calls") or []),
        }
        self._append_decision_log(now_s, log_entry)
        self._record_web_trace(
            now_s=now_s,
            result=result,
            candidates=candidates,
            decision=decision,
            source=source,
            plan_ids=plan_ids,
            qwen_meta=qwen_meta,
        )
        self._emit(
            "plan_applied",
            source=source,
            plan=list(plan_ids),
            skip=sorted(skip_ids),
            done=bool(decision.get("done", False)),
            candidate_count=len(candidates),
            selected_count=len(selected),
            fallback_reason=fallback_reason,
        )

        if self.active_candidate is None and self.planned_queue:
            self._activate_next_goal(now_s)

    def _record_web_trace(
        self,
        now_s: float,
        result: Mapping[str, Any],
        candidates: Sequence[Any],
        decision: Mapping[str, Any],
        source: str,
        plan_ids: Sequence[str],
        qwen_meta: Mapping[str, Any],
    ) -> None:
        som_path = result.get("som_path")
        som_name = Path(str(som_path)).name if som_path else ""
        views_3d = list(result.get("sandbox_views") or [])
        cand_rows = []
        for cand in candidates:
            vp = _candidate_viewpoint(cand)
            cand_rows.append(
                {
                    "id": _candidate_id(cand),
                    "x": round(float(vp[0]), 1),
                    "y": round(float(vp[1]), 1),
                    "z": round(float(vp[2]), 1),
                    "score": round(float(_candidate_utility(cand)), 1),
                    "reason": "{0} · gain={1} · cost={2:.1f}m".format(
                        _candidate_layer(cand),
                        _candidate_expected_gain(cand),
                        _candidate_cost(cand),
                    ),
                }
            )
        trace_phase = str(result.get("phase") or self.state)
        report_text = str(decision.get("mission_report", "") or "").strip()
        trace_entry = {
            "round": int(self._plan_request_step_idx),
            "phase": trace_phase,
            "task": str(result.get("mission") or self._active_mission_text),
            "source": str(source),
            "elapsed_s": round(self.elapsed_s, 1),
            "duration_s": round(_as_float(qwen_meta.get("latency_s", 0.0), 0.0), 2),
            "som_image": som_name,
            "views_3d": views_3d,
            "prompt": str(result.get("prompt_text") or ""),
            "candidate_viewpoints": cand_rows,
            "sandbox_calls": list(result.get("sandbox_calls") or []),
            "reasoning": str(decision.get("reason", "")),
            "selected_viewpoints": list(plan_ids),
            "progress": str(decision.get("mission_progress", "") or ""),
            "mission_report": report_text,
            "output": _jsonable(decision),
        }
        with self._lock:
            self._latest_candidates_view = cand_rows
            self.qwen_trace.append(trace_entry)
            if len(self.qwen_trace) > 120:
                self.qwen_trace = self.qwen_trace[-120:]
            if report_text and trace_phase == STATE_MISSION_ACTIVE:
                report_obj = {
                    "mission": str(result.get("mission") or self._active_mission_text),
                    "round": int(self._plan_request_step_idx),
                    "t_s": round(self.elapsed_s, 1),
                    "report": report_text,
                    "images": ([som_name] if som_name else [])
                    + [str(v.get("filename", "")) for v in views_3d if isinstance(v, Mapping)],
                }
                self.latest_mission_report = report_obj
                self.mission_reports.append(report_obj)

    def _append_decision_log(self, now_s: float, entry: Dict[str, Any]) -> None:
        record = dict(entry)
        record["t_s"] = round(self.elapsed_s, 3)
        record["step_idx"] = int(self._plan_request_step_idx)
        self.decision_log.append(record)
        if len(self.decision_log) > _DECISION_LOG_LIMIT:
            self.decision_log = self.decision_log[-_DECISION_LOG_LIMIT:]

    # -- decision helpers --------------------------------------------------
    def _select_greedy(self, candidates: Sequence[Any]) -> Dict[str, Any]:
        try:
            _, viewpoint_planner = _core_modules()
            return viewpoint_planner.select_greedy_plan(
                list(candidates), max_plan_length=self.config.max_plan_length
            )
        except Exception:
            ranked = sorted(
                list(candidates),
                key=lambda candidate: (
                    -_candidate_utility(candidate),
                    -_candidate_expected_gain(candidate),
                    _candidate_cost(candidate),
                    _candidate_id(candidate),
                ),
            )
            limit = max(0, int(self.config.max_plan_length))
            plan = [_candidate_id(candidate) for candidate in ranked[:limit]]
            return {
                "plan": plan,
                "skip": [],
                "done": not plan,
                "reason": "greedy_fallback",
            }

    def _fallback_decision(
        self, greedy: Optional[Dict[str, Any]], reason: str
    ) -> Dict[str, Any]:
        base = dict(greedy) if isinstance(greedy, Mapping) else {
            "plan": [],
            "skip": [],
            "done": True,
            "reason": "greedy_utility",
        }
        base["plan"] = list(base.get("plan", []))
        base["skip"] = list(base.get("skip", []))
        base["done"] = bool(base.get("done", False))
        base["reason"] = "greedy_fallback:{0}".format(reason)
        return base

    def _sanitize_decision(
        self,
        raw: Any,
        candidates: Sequence[Any],
        allow_sandbox_query: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        valid_ids = [_candidate_id(candidate) for candidate in candidates]
        prompt_module = self._get_recon_prompt()
        if prompt_module is not None:
            validate = getattr(prompt_module, "validate_recon_decision", None)
            if callable(validate):
                try:
                    return validate(
                        raw,
                        valid_ids=valid_ids,
                        max_plan_length=self.config.max_plan_length,
                        allow_sandbox_query=allow_sandbox_query,
                    )
                except TypeError:
                    try:
                        return validate(
                            raw,
                            valid_ids=valid_ids,
                            max_plan_length=self.config.max_plan_length,
                        )
                    except Exception:
                        pass
                except Exception:
                    pass

        if not isinstance(raw, Mapping):
            return None, "not_a_dict"
        if "done" not in raw or not isinstance(raw.get("done"), bool):
            return None, "done_missing_or_not_bool"
        raw_plan = raw.get("plan")
        if not isinstance(raw_plan, list):
            return None, "plan_not_list"

        valid_set = set(valid_ids)
        limit = max(0, int(self.config.max_plan_length))
        plan: List[str] = []
        plan_seen = set()
        for item in raw_plan:
            if not isinstance(item, str) or item not in valid_set or item in plan_seen:
                continue
            plan.append(item)
            plan_seen.add(item)
            if len(plan) >= limit:
                break

        done = bool(raw["done"])
        if not done and not plan:
            return None, "empty_or_invalid_plan"

        raw_skip = raw.get("skip", [])
        if not isinstance(raw_skip, list):
            raw_skip = []
        skip: List[str] = []
        skip_seen = set()
        for item in raw_skip:
            if (
                not isinstance(item, str)
                or item not in valid_set
                or item in plan_seen
                or item in skip_seen
            ):
                continue
            skip.append(item)
            skip_seen.add(item)

        reason_value = raw.get("reason", "")
        reason = "" if reason_value is None else str(reason_value)[:200]
        return (
            {"plan": plan, "skip": skip, "done": done, "reason": reason},
            None,
        )

    def _invoke_decision_fn(
        self,
        decision_fn: Callable[..., Any],
        payload: Dict[str, Any],
        candidates: Sequence[Any],
        greedy: Dict[str, Any],
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        available: Dict[str, Any] = {
            "payload": payload,
            "candidates": list(candidates),
            "greedy_decision": greedy,
            "greedy": greedy,
            "mode": self.config.mode,
            "history": list(self.history),
            "uav_pose": self._last_uav_pose,
            "time_left_s": self.budget_left_s,
        }

        result: Any = None
        attempts: List[Tuple[str, Any]] = []
        try:
            import inspect

            signature = inspect.signature(decision_fn)
            kwargs: Dict[str, Any] = {}
            accepts_var_kwargs = False
            for parameter in signature.parameters.values():
                if parameter.kind == inspect.Parameter.VAR_KEYWORD:
                    accepts_var_kwargs = True
                    continue
                if parameter.kind not in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                ):
                    continue
                if parameter.name in available:
                    kwargs[parameter.name] = available[parameter.name]
            if accepts_var_kwargs:
                kwargs = dict(available)
            attempts.append(("kwargs", kwargs))
        except Exception:
            pass

        # Positional fallbacks keep simple lambdas usable even when their
        # parameter names do not match our keyword vocabulary.
        attempts.extend(
            [
                ("args", (payload, candidates, greedy)),
                ("args", (payload, candidates)),
                ("args", (payload,)),
                ("args", (candidates, greedy)),
            ]
        )

        last_error: Optional[str] = None
        for call_kind, call_args in attempts:
            try:
                if call_kind == "kwargs":
                    result = decision_fn(**call_args)
                else:
                    result = decision_fn(*call_args)
                last_error = None
                break
            except TypeError as exc:
                last_error = "decision_fn_error:{0}: {1}".format(
                    type(exc).__name__, exc
                )
                continue
            except Exception as exc:  # noqa: BLE001
                return None, "decision_fn_error:{0}: {1}".format(
                    type(exc).__name__, exc
                )
        if last_error is not None:
            return None, last_error

        validation_error: Optional[str] = None
        raw = result
        if isinstance(result, tuple) and len(result) == 2:
            raw, validation_error = result
        elif hasattr(result, "decision") and not isinstance(result, Mapping):
            raw = getattr(result, "decision")
        elif hasattr(result, "parsed") and not isinstance(result, Mapping):
            raw = getattr(result, "parsed")
        elif isinstance(result, Mapping) and "decision" in result and "plan" not in result:
            raw = result.get("decision")

        if raw is None:
            return None, validation_error or "decision_fn_returned_none"
        clean, error = self._sanitize_decision(raw, candidates)
        if clean is None:
            return None, validation_error or error or "decision_fn_invalid"
        return clean, None

    def _build_qwen_payload(
        self,
        mission_text: str,
        uav_pose: Sequence[float],
        time_left_s: float,
        coverage: Mapping[str, Any],
        candidates: Sequence[Any],
        history: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        pose = _as_pose(uav_pose) or (0.0, 0.0, 0.0, 0.0)
        return {
            "mission": str(mission_text),
            "uav": {
                "xyz": [round(float(value), 1) for value in pose[:3]],
                "yaw_deg": round(float(math.degrees(pose[3])) % 360.0, 1),
            },
            "budget": {"time_left_s": round(max(0.0, float(time_left_s)), 1)},
            "coverage": {
                "overall_pct": round(
                    float(coverage.get("overall_known_pct", 0.0)), 2
                ),
                "ground_pct": round(_coverage_layer_pct(coverage, "ground"), 2),
                "facade_pct": round(_coverage_layer_pct(coverage, "facade"), 2),
                "roof_pct": round(_coverage_layer_pct(coverage, "roof"), 2),
            },
            "candidates": [_candidate_prompt_dict(candidate) for candidate in candidates],
            "history": _jsonable(list(history)),
        }

    def _build_recon_prompts(
        self,
        prompt_module: Optional[Any],
        payload: Dict[str, Any],
        include_image: bool,
        max_plan_length: int,
        allow_sandbox_query: bool = False,
        sandbox_results: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Tuple[str, str]:
        if prompt_module is not None:
            builder = getattr(prompt_module, "build_recon_prompts", None)
            if callable(builder):
                try:
                    return builder(
                        payload,
                        include_image=include_image,
                        max_plan_length=max_plan_length,
                        allow_sandbox_query=allow_sandbox_query,
                        sandbox_results=sandbox_results,
                    )
                except TypeError:
                    try:
                        return builder(
                            payload,
                            include_image=include_image,
                            max_plan_length=max_plan_length,
                        )
                    except Exception:
                        pass
                except Exception:
                    pass

        system_prompt = (
            "你是无人机主动三维语义建图调度员。只输出严格 JSON："
            '{"plan":["H01"],"skip":[],"done":false,"reason":"简短理由"}。'
            "plan 只能从 candidates[*].id 中选择，数量 1 到 {0}。".format(
                max(1, int(max_plan_length))
            )
        )
        return system_prompt, json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    def _execute_sandbox_queries(
        self,
        sandbox_mod: Any,
        xyz: np.ndarray,
        labels: np.ndarray,
        uav_pose: Tuple[float, float, float, float],
        queries: Sequence[Mapping[str, Any]],
        step_idx: int,
        existing_candidates: Optional[Sequence[Any]] = None,
    ) -> Tuple[
        List[Dict[str, Any]],
        List[bytes],
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        List[Dict[str, Any]],
    ]:
        """Run bounded 3-D sandbox queries and synthesize safe S01/S02 viewpoints."""
        sb_results: List[Dict[str, Any]] = []
        sb_images: List[bytes] = []
        sb_calls: List[Dict[str, Any]] = []
        sb_views: List[Dict[str, Any]] = []
        sb_candidates: List[Dict[str, Any]] = []

        try:
            sandbox = sandbox_mod.SemanticSandbox(
                xyz, labels, uav_xyz=uav_pose[:3]
            )
        except Exception as exc:  # noqa: BLE001
            return (
                [{"error": "sandbox_init_failed:{0}".format(exc)}],
                [],
                [{"name": "sandbox_init", "status": "error", "result": str(exc)}],
                [],
                [],
            )

        _, viewpoint_planner = _core_modules()
        planner_cfg = self._planner_config()
        camera = self._camera_model()
        req_clear = max(3.0, float(planner_cfg.safety_clearance_m))
        overhead_margin = float(getattr(planner_cfg, "overhead_clearance_m", 2.5))
        min_z_m = float(planner_cfg.min_z_m)
        max_z_m = float(planner_cfg.max_z_m)
        roi_xy = planner_cfg.roi_xy
        min_cost_floor = max(12.0, float(planner_cfg.min_cost_floor_m))
        existing_gains = [
            _candidate_expected_gain(c)
            for c in (existing_candidates or [])
            if _candidate_expected_gain(c) > 0
        ]
        gain_cap = int(max(3000, min(8000, round(1.25 * max(existing_gains))))) if existing_gains else 5000

        for q_idx, raw_q in enumerate(queries[:2], start=1):
            tool = str(raw_q.get("tool", "query_semantic_stats"))
            cx = float(raw_q.get("center_x", 0.0))
            cy = float(raw_q.get("center_y", 0.0))
            radius_m = float(raw_q.get("radius_m", 22.0))
            t0 = time.monotonic()
            stats: Dict[str, Any] = {}
            img_name = ""
            try:
                if tool == "query_3d_view":
                    view = str(raw_q.get("view", "oblique"))
                    z_band = str(raw_q.get("z_band", "all"))
                    png_bytes, stats = sandbox.query_3d_view(
                        center_x=cx,
                        center_y=cy,
                        radius_m=radius_m,
                        view=view,
                        z_band=z_band,
                    )
                    sb_images.append(png_bytes)
                    if self.output_dir is not None:
                        img_name = "sandbox_step_{0:03d}_q{1}.png".format(
                            int(step_idx), int(q_idx)
                        )
                        out_path = self.output_dir / img_name
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        out_path.write_bytes(png_bytes)
                        sb_views.append(
                            {
                                "filename": img_name,
                                "caption": "S{0:02d} {1}/{2} ({3:.0f},{4:.0f}) r={5:.0f}m".format(
                                    q_idx, view, z_band, cx, cy, radius_m
                                ),
                            }
                        )
                else:
                    stats = sandbox.query_semantic_stats(
                        center_x=cx, center_y=cy, radius_m=radius_m
                    )
            except Exception as exc:  # noqa: BLE001
                stats = {"error": "{0}: {1}".format(type(exc).__name__, exc)}

            dur = round(max(0.0, time.monotonic() - t0), 3)
            compact_stats = {
                "query_id": "S{0:02d}".format(q_idx),
                "tool": tool,
                "center_xy": [round(cx, 1), round(cy, 1)],
                "radius_m": round(radius_m, 1),
                "total_voxels": stats.get("total_voxels", 0),
                "known_pct": round(float(stats.get("known_pct", 0.0)), 1),
                "class_counts": stats.get("class_counts", {}),
                "building_z_max_m": stats.get("building_z_max_m"),
                "low_obstacles": stats.get("low_obstacles", [])[:4],
            }
            if img_name:
                compact_stats["image"] = img_name
            if "error" in stats:
                compact_stats["error"] = stats["error"]

            # Synthesize a collision-checked inspection viewpoint S01/S02 targeting
            # the queried region, scored on the same visibility scale as H01..H10.
            local_r = radius_m + 24.0
            dx_all = xyz[:, 0] - np.float32(cx)
            dy_all = xyz[:, 1] - np.float32(cy)
            local_mask = (dx_all * dx_all + dy_all * dy_all) <= np.float32(local_r * local_r)
            local_xyz = xyz[local_mask]
            local_occ = viewpoint_planner.OccupancyIndex(
                local_xyz, res_m=planner_cfg.occ_res_m
            )

            bldg_z = stats.get("building_z_max_m")
            base_safe_z = max(
                11.0,
                (float(bldg_z) + 3.5) if isinstance(bldg_z, (int, float)) else 12.0,
            )
            base_safe_z = min(max(base_safe_z, min_z_m), max_z_m)
            dx_u = float(uav_pose[0]) - cx
            dy_u = float(uav_pose[1]) - cy
            base_angle = math.atan2(dy_u, dx_u) if math.hypot(dx_u, dy_u) > 1.0 else math.pi

            chosen_vp: Optional[Tuple[float, float, float, float, float]] = None
            angle_offsets = (
                0.0,
                math.pi / 4.0,
                -math.pi / 4.0,
                math.pi / 2.0,
                -math.pi / 2.0,
                3.0 * math.pi / 4.0,
                -3.0 * math.pi / 4.0,
                math.pi,
            )
            for standoff in (12.0, 16.0, 20.0):
                for offset in angle_offsets:
                    ang = base_angle + offset
                    vx = cx + standoff * math.cos(ang)
                    vy = cy + standoff * math.sin(ang)
                    if roi_xy is not None and not viewpoint_planner._point_in_roi(vx, vy, roi_xy):
                        continue
                    vz = base_safe_z
                    local_top = local_occ.local_max_z((vx, vy), req_clear)
                    if local_top is not None and local_top >= 3.0:
                        min_over_z = local_top + overhead_margin
                        if vz < min_over_z:
                            if min_over_z <= max_z_m:
                                vz = min_over_z
                            else:
                                continue
                    clearance = float(local_occ.min_clearance((vx, vy, vz), req_clear))
                    if clearance < req_clear:
                        continue
                    yaw = math.atan2(cy - vy, cx - vx)
                    chosen_vp = (vx, vy, vz, yaw, clearance)
                    break
                if chosen_vp is not None:
                    break

            if chosen_vp is None:
                compact_stats["viewpoint_skipped"] = "unsafe_clearance"
            else:
                vx, vy, safe_z, yaw, clearance = chosen_vp
                # Estimate camera-visible gain on coarse 1.5m unknown cells so S01/S02
                # share the same physical scale as H01..H10.
                reg_mask = (dx_all * dx_all + dy_all * dy_all) <= np.float32(radius_m * radius_m)
                unk_pts = xyz[reg_mask & (labels == 0)]
                vis_gain = 0
                if unk_pts.shape[0] > 0:
                    coarse_res = 1.5
                    cells = np.floor(unk_pts.astype(np.float64) / coarse_res).astype(np.int64)
                    uniq_cells, counts = np.unique(cells, axis=0, return_counts=True)
                    coarse_centers = (uniq_cells.astype(np.float32) + np.float32(0.5)) * np.float32(coarse_res)
                    hole_mask = np.ones(coarse_centers.shape[0], dtype=bool)
                    vis_gain, _, _ = viewpoint_planner.estimate_visible_gain(
                        (vx, vy, safe_z),
                        yaw,
                        local_occ,
                        coarse_centers,
                        counts.astype(np.float64),
                        hole_mask,
                        camera,
                        planner_cfg,
                    )
                norm_gain = min(gain_cap, max(int(vis_gain), 300))
                dz_u = safe_z - float(uav_pose[2])
                cost_m = math.hypot(vx - float(uav_pose[0]), vy - float(uav_pose[1])) + float(
                    planner_cfg.altitude_penalty_weight
                ) * abs(dz_u)
                sb_candidates.append(
                    {
                        "id": "S{0:02d}".format(q_idx),
                        "candidate_id": "S{0:02d}".format(q_idx),
                        "layer": "sandbox_target",
                        "hole_xyz": [round(cx, 1), round(cy, 1), round(max(1.0, safe_z - 5.0), 1)],
                        "hole_centroid": [cx, cy, max(1.0, safe_z - 5.0)],
                        "viewpoint": [vx, vy, safe_z, yaw],
                        "view_xyz": [round(vx, 1), round(vy, 1), round(safe_z, 1)],
                        "expected_gain": int(norm_gain),
                        "cost_m": round(cost_m, 2),
                        "utility": round(float(norm_gain) / max(cost_m, min_cost_floor), 2),
                        "clearance_m": round(float(clearance), 2),
                        "source_hole_id": "sandbox_S{0:02d}".format(q_idx),
                    }
                )

            sb_results.append(compact_stats)
            sb_calls.append(
                {
                    "name": tool,
                    "args": dict(raw_q),
                    "result": compact_stats,
                    "duration_s": dur,
                    "status": "error" if "error" in stats else "ok",
                }
            )

        return sb_results, sb_images, sb_calls, sb_views, sb_candidates

    def _get_recon_prompt(self) -> Optional[Any]:
        if self._recon_prompt_obj is not None:
            return self._recon_prompt_obj
        _, prompt_module = _vlm_modules()
        return prompt_module

    def _resolve_qwen_client(self) -> Optional[Any]:
        client = self.qwen_client_obj
        if client is None:
            return None
        if callable(getattr(client, "chat_json", None)):
            return client
        return None

    def _render_som(
        self,
        xyz: np.ndarray,
        labels: np.ndarray,
        candidates: Sequence[Any],
        uav_pose: Sequence[float],
        trajectory_xy: Optional[np.ndarray],
        step_idx: int,
    ) -> Tuple[Optional[bytes], Optional[str], Optional[str]]:
        try:
            import som_renderer  # type: ignore
        except Exception as exc:  # noqa: BLE001
            return None, None, "som_renderer_unavailable:{0}".format(exc)

        som_cfg = self.recon_cfg_dict.get("som_renderer", {})
        if not isinstance(som_cfg, Mapping):
            som_cfg = {}
        bounds_xy = self._roi_bounds_xy()

        output_path: Optional[Path] = None
        if self.output_dir is not None:
            output_path = self.output_dir / "som_step_{0:03d}.png".format(
                int(step_idx)
            )
            try:
                output_path.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                return None, None, "som_output_dir_error:{0}".format(exc)

        kwargs = {
            "xyz": xyz,
            "labels": labels,
            "candidates": list(candidates),
            "uav_pose": tuple(uav_pose),
            "trajectory_xy": trajectory_xy,
            "classes_config_path": self.classes_config_path,
            "max_size_px": _as_int(som_cfg.get("max_size_px", 768), 768),
            "background_hex": str(som_cfg.get("background_hex", "#171d24")),
            "unknown_highlight_hex": str(
                som_cfg.get("unknown_highlight_hex", "#FF3DF0")
            ),
            "bounds_xy": bounds_xy,
            "title": "Callis Active Recon - Unknown Candidates (H01..H{0:02d})".format(
                len(candidates)
            ),
        }
        try:
            png_bytes, _meta = som_renderer.render_som_topdown(
                **kwargs, output_path=output_path
            )
            return bytes(png_bytes), (str(output_path) if output_path else None), None
        except Exception as exc:  # noqa: BLE001
            # Retry in memory if only the file write failed.
            try:
                png_bytes, _meta = som_renderer.render_som_topdown(
                    **kwargs, output_path=None
                )
                return (
                    bytes(png_bytes),
                    None,
                    "som_save_error:{0}".format(exc),
                )
            except Exception as exc2:  # noqa: BLE001
                return None, None, "som_render_error:{0}".format(exc2)

    def _roi_bounds_xy(self) -> Optional[Tuple[float, float, float, float]]:
        roi = self.recon_cfg_dict.get("roi_bounds_xy_m")
        if not isinstance(roi, Mapping):
            return None
        try:
            return (
                float(roi["x_min"]),
                float(roi["y_min"]),
                float(roi["x_max"]),
                float(roi["y_max"]),
            )
        except (KeyError, TypeError, ValueError):
            return None

    # -- Qwen call / stats -------------------------------------------------
    def _call_qwen_with_timeout(
        self,
        client: Any,
        system_prompt: str,
        user_text: str,
        image_bytes: Optional[bytes],
        extra_images_png: Optional[Sequence[bytes]] = None,
    ) -> Tuple[Any, Optional[str], float]:
        """Run ``chat_json`` in a disposable daemon thread with a hard timeout."""
        result_queue: "queue.Queue[Any]" = queue.Queue(maxsize=1)

        def _run() -> None:
            try:
                if extra_images_png:
                    try:
                        response = client.chat_json(
                            system_prompt,
                            user_text,
                            image_png_bytes=image_bytes,
                            extra_images_png=extra_images_png,
                        )
                    except TypeError:
                        response = client.chat_json(
                            system_prompt, user_text, image_png_bytes=image_bytes
                        )
                else:
                    response = client.chat_json(
                        system_prompt, user_text, image_png_bytes=image_bytes
                    )
                result_queue.put(response)
            except Exception as exc:  # noqa: BLE001
                result_queue.put(exc)

        thread = threading.Thread(
            target=_run,
            name="callis-active-recon-qwen",
            daemon=True,
        )
        started = time.monotonic()
        thread.start()
        timeout_s = max(0.1, float(self.config.qwen_timeout_s))
        while True:
            elapsed = time.monotonic() - started
            if self._cancel.is_set():
                return None, "qwen_cancelled", elapsed
            remaining = timeout_s - elapsed
            if remaining <= 0.0:
                return None, "qwen_timeout", elapsed
            try:
                response = result_queue.get(timeout=min(0.1, remaining))
                return response, None, time.monotonic() - started
            except queue.Empty:
                continue

    def _extract_qwen_result(
        self, response: Any, fallback_latency: float
    ) -> Tuple[bool, Optional[Dict[str, Any]], float, Dict[str, Any], Optional[str]]:
        if response is None:
            return False, None, float(fallback_latency), {}, "qwen_no_response"
        if isinstance(response, BaseException):
            return (
                False,
                None,
                float(fallback_latency),
                {},
                "qwen_exception:{0}: {1}".format(type(response).__name__, response),
            )
        if isinstance(response, Mapping) and (
            "plan" in response or "done" in response
        ):
            return True, dict(response), float(fallback_latency), {}, None

        ok = bool(_field(response, "ok", False))
        parsed = _field(response, "parsed", None)
        latency_s = _as_float(_field(response, "latency_s", fallback_latency), fallback_latency)
        usage = _field(response, "usage", {})
        if not isinstance(usage, Mapping):
            usage = {}
        error = _field(response, "error", None)
        return ok, parsed if isinstance(parsed, Mapping) else None, latency_s, dict(usage), (
            str(error) if error else None
        )

    def _record_qwen_call(
        self,
        latency_s: float,
        usage: Mapping[str, Any],
        ok: bool,
        error: Optional[str],
        timed_out: bool,
    ) -> None:
        tokens = 0
        if isinstance(usage, Mapping):
            tokens = _as_int(usage.get("total_tokens", 0), 0)
            if tokens <= 0:
                tokens = _as_int(usage.get("prompt_tokens", 0), 0) + _as_int(
                    usage.get("completion_tokens", 0), 0
                )
        with self._lock:
            self.qwen_stats["call_count"] = int(self.qwen_stats.get("call_count", 0)) + 1
            self.qwen_stats["latencies"].append(max(0.0, float(latency_s)))
            self.qwen_stats["total_tokens"] = int(
                self.qwen_stats.get("total_tokens", 0)
            ) + max(0, tokens)
            if ok:
                self.qwen_stats["ok_count"] = int(
                    self.qwen_stats.get("ok_count", 0)
                ) + 1
            else:
                self.qwen_stats["fallback_count"] = int(
                    self.qwen_stats.get("fallback_count", 0)
                ) + 1
                if error:
                    self.qwen_stats["errors"].append(str(error))
            if timed_out:
                self.qwen_stats["timeout_count"] = int(
                    self.qwen_stats.get("timeout_count", 0)
                ) + 1

    def _record_qwen_not_called(self, reason: str) -> None:
        with self._lock:
            self.qwen_stats["fallback_count"] = int(
                self.qwen_stats.get("fallback_count", 0)
            ) + 1
            self.qwen_stats["errors"].append(str(reason))

    # -- misc --------------------------------------------------------------
    def _trajectory_xy(self) -> Optional[np.ndarray]:
        points: List[Tuple[float, float]] = []
        for entry in self.coverage_timeline:
            uav_xyz = entry.get("uav_xyz") if isinstance(entry, Mapping) else None
            if isinstance(uav_xyz, (list, tuple)) and len(uav_xyz) >= 2:
                points.append((float(uav_xyz[0]), float(uav_xyz[1])))
        if self._last_uav_pose is not None:
            points.append((float(self._last_uav_pose[0]), float(self._last_uav_pose[1])))
        if not points:
            return None
        return np.asarray(points, dtype=np.float64)

    def _emit(self, event: str, **fields: Any) -> None:
        record = {"event": str(event), "t_s": round(self.elapsed_s, 3)}
        record.update({key: _jsonable(value) for key, value in fields.items()})
        self._events.append(record)

    def _make_result(self) -> Dict[str, Any]:
        return {
            "publish_goal": (
                tuple(float(v) for v in self._pending_publish_goal)
                if self._pending_publish_goal is not None
                else None
            ),
            "trigger_land": self.state == STATE_LANDING,
            "state": self.state,
            "done": self.state == STATE_DONE,
            "events": list(self._events),
            "status": self._status_dict(),
        }

    def _status_dict(self) -> Dict[str, Any]:
        coverage = self._last_coverage or self._empty_status_coverage()
        overall_pct = float(coverage.get("overall_known_pct", 0.0))
        if self._latest_total_voxels:
            overall_pct = (
                100.0 * float(self._latest_known_voxels) / float(self._latest_total_voxels)
            )
        return {
            "state": self.state,
            "mode": self.config.mode,
            "elapsed_s": round(self.elapsed_s, 3),
            "budget_left_s": round(self.budget_left_s, 3),
            "active_candidate_id": (
                _candidate_id(self.active_candidate)
                if self.active_candidate is not None
                else None
            ),
            "planned_queue_ids": [
                _candidate_id(candidate) for candidate in self.planned_queue
            ],
            "queue_length": len(self.planned_queue),
            "goal_phase": self._goal_phase,
            "total_voxels": int(self._latest_total_voxels),
            "known_voxels": int(self._latest_known_voxels),
            "overall_known_pct": round(overall_pct, 4),
            "travel_distance_m": round(float(self.travel_distance_m), 3),
            "blacklist_count": len(self.blacklist),
            "planning_in_flight": self.planning_in_flight,
            "model_done_requested": bool(self.model_done_requested),
            "last_decision_source": self._last_decision_source,
            "visit_count": len(self.visit_log),
            "qwen_call_count": int(self.qwen_stats.get("call_count", 0)),
            "qwen_fallback_count": int(self.qwen_stats.get("fallback_count", 0)),
        }

    def _empty_status_coverage(self) -> Dict[str, Any]:
        total = int(self._latest_total_voxels)
        known = int(self._latest_known_voxels)
        return {
            "overall_known_pct": (100.0 * known / total) if total else 0.0,
            "layers": {name: _empty_layer_stats() for name in _LAYER_NAMES},
        }


__all__ = [
    "STATE_WAITING",
    "STATE_ACTIVE",
    "STATE_HOVER_STANDBY",
    "STATE_MISSION_ACTIVE",
    "STATE_RETURNING_HOME",
    "STATE_LANDING",
    "STATE_DONE",
    "STATE_ORDER",
    "DEFAULT_CLASS_COLORS",
    "DEFAULT_MISSION_TEXT",
    "decode_packed_rgb_to_labels",
    "ActiveReconConfig",
    "ActiveReconController",
]