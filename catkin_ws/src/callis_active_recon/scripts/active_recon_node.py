#!/usr/bin/env python3
"""Thin ROS 1 adapter for the Callis active-reconstruction controller.

The module deliberately imports ``rospy`` only inside :func:`main`, so the
message/state parsing helpers and the CLI parser can be exercised on a machine
without a ROS installation.  All planning, Qwen calls, and map export live in
``recon_controller.py``; this file only translates ROS messages into controller
inputs and controller decisions back into ROS messages.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import threading
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_DEFAULT_RECON_CONFIG = _SCRIPT_DIR.parent / "config" / "active_recon.json"
_DEFAULT_VLM_CONFIG = (
    _SCRIPT_DIR.parents[1] / "callis_vlm" / "config" / "qwen_active_recon.json"
)
_DEFAULT_CLASSES_CONFIG = (
    _SCRIPT_DIR.parents[1]
    / "callis_road_segmentation"
    / "config"
    / "semantic_classes_v1.json"
)

_POINT_FIELD_FLOAT32 = 7

# 低空空地协同：地面无人车状态 / 目标 / 指令话题。
_UGV_STATUS_TOPIC = "/callis/ugv/status"
_UGV_GOAL_TOPIC = "/callis/ugv/goal"
_UGV_MISSION_TOPIC = "/callis/ugv/mission"
_UGV_COMMAND_TOPIC = "/callis/ugv/command"
_UGV_ALLOWED_COMMANDS = frozenset({"stop", "resume", "return_start"})

# State strings used by callis_uav_local_planning/scripts/super_px4_bridge.py
# plus a few generic spellings accepted from older bridge implementations.
_BRIDGE_DONE_STATES = frozenset(
    {"DONE", "FINISHED", "COMPLETE", "COMPLETED", "LANDED", "MISSION_COMPLETE"}
)
_BRIDGE_READY_STATES = frozenset(
    {
        "READY",
        "HOVER_READY",
        "TRACKING_SUPER",
        "CONNECTED",
        "ACTIVE",
        "RUNNING",
        "FLYING",
        "ARMED",
        "OFFBOARD",
        "MISSION",
    }
)
_BRIDGE_NOT_READY_STATES = frozenset(
    {
        "",
        "WAIT_READY",
        "WAITING",
        "INIT",
        "INITIALIZING",
        "TAKEOFF",
        "LANDING",
        "DISCONNECTED",
        "ERROR",
        "FAILED",
        "STOPPED",
        "STOP",
        "EMER",
    }
)


def _ensure_script_paths() -> None:
    """Make sibling modules, callis_vlm, and callis_semantic_sandbox importable."""
    candidates = (
        _SCRIPT_DIR,
        _SCRIPT_DIR.parents[1] / "callis_vlm" / "scripts",
        _SCRIPT_DIR.parents[1] / "callis_semantic_sandbox" / "scripts",
    )
    for directory in candidates:
        value = str(directory)
        if value not in sys.path:
            sys.path.insert(0, value)


def _load_recon_controller() -> Any:
    """Import the pure-Python controller lazily.

    Importing it at module scope would make the helper functions unusable in
    an environment where the controller's optional dependencies are missing.
    """
    _ensure_script_paths()
    import recon_controller  # type: ignore[import-not-found]

    return recon_controller


def _as_float32_contiguous(values: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(values, dtype=np.float32))


def unpack_semantic_pointcloud2(
    message: Any, classes_config_path: Optional[Any] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract ``xyz`` and semantic ``labels`` from a PointCloud2 message.

    The online semantic map has the fields ``x/y/z/rgb`` as FLOAT32 and a
    ``point_step`` of at least 16 bytes.  A structured NumPy dtype is built
    from the advertised field offsets, so the entire cloud is decoded with a
    single ``np.frombuffer`` instead of a per-point Python loop.

    Returns:
        ``(xyz, labels)`` where ``xyz`` is ``float32[N, 3]`` and ``labels`` is
        ``uint8[N]``.  Points with any non-finite coordinate are removed.
    """
    point_step = int(getattr(message, "point_step", 0) or 0)
    if point_step < 16:
        raise ValueError(
            "semantic PointCloud2 point_step must be >= 16, got {}".format(point_step)
        )

    width = int(getattr(message, "width", 0) or 0)
    height = int(getattr(message, "height", 1) or 1)
    count = width * height
    if count < 0:
        raise ValueError("PointCloud2 width/height must be non-negative")

    fields = list(getattr(message, "fields", None) or [])
    offsets: Dict[str, int] = {}
    for field in fields:
        name = str(getattr(field, "name", ""))
        if name not in ("x", "y", "z", "rgb"):
            continue
        datatype = int(getattr(field, "datatype", _POINT_FIELD_FLOAT32))
        if datatype != _POINT_FIELD_FLOAT32:
            raise ValueError(
                "semantic PointCloud2 field {!r} must be FLOAT32 (datatype 7), "
                "got {}".format(name, datatype)
            )
        offsets[name] = int(getattr(field, "offset", -1))

    missing = [name for name in ("x", "y", "z", "rgb") if name not in offsets]
    if missing:
        raise ValueError(
            "semantic PointCloud2 is missing fields: {}".format(", ".join(missing))
        )
    if any(offset < 0 or offset + 4 > point_step for offset in offsets.values()):
        raise ValueError(
            "semantic PointCloud2 field offsets do not fit in point_step={}".format(
                point_step
            )
        )

    if count == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0,), dtype=np.uint8),
        )

    raw = message.data
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raw = bytes(raw)
    required_bytes = count * point_step
    if len(raw) < required_bytes:
        raise ValueError(
            "semantic PointCloud2 data is truncated: need {} bytes, got {}".format(
                required_bytes, len(raw)
            )
        )

    dtype = np.dtype(
        {
            "names": ["x", "y", "z", "rgb"],
            "formats": ["<f4", "<f4", "<f4", "<f4"],
            "offsets": [offsets["x"], offsets["y"], offsets["z"], offsets["rgb"]],
            "itemsize": point_step,
        }
    )
    points = np.frombuffer(raw, dtype=dtype, count=count)

    xyz = np.empty((count, 3), dtype=np.float32)
    xyz[:, 0] = points["x"]
    xyz[:, 1] = points["y"]
    xyz[:, 2] = points["z"]
    rgb = _as_float32_contiguous(points["rgb"])

    controller = _load_recon_controller()
    labels = controller.decode_packed_rgb_to_labels(rgb, classes_config_path)
    labels = np.asarray(labels, dtype=np.uint8)
    if labels.ndim != 1 or labels.shape[0] != count:
        raise ValueError(
            "decode_packed_rgb_to_labels returned shape {}, expected ({},)".format(
                labels.shape, count
            )
        )

    finite = np.isfinite(xyz).all(axis=1)
    if not finite.all():
        xyz = xyz[finite]
        labels = labels[finite]

    return _as_float32_contiguous(xyz), np.ascontiguousarray(labels, dtype=np.uint8)


def _coerce_optional_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(float(value)):
            return bool(value)
        return None
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "yes", "on", "ready"):
            return True
        if lowered in ("0", "false", "no", "off", "not_ready"):
            return False
    return None


def parse_bridge_state_text(raw_text: str) -> Tuple[Optional[bool], bool]:
    """Parse ``/callis/super/bridge_state`` into ``(ready, done)``.

    The bridge normally publishes compact JSON such as
    ``{"state":"TRACKING_SUPER","ready_for_goals":true,...}``, but plain state
    strings (``"DONE"``, ``"HOVER_READY"``) are accepted as well.  ``ready`` is
    ``None`` when the payload carries no state this node understands.
    """
    text = "" if raw_text is None else str(raw_text).strip()
    if not text:
        return None, False

    payload: Any = None
    if text.startswith("{"):
        try:
            payload = json.loads(text)
        except (TypeError, ValueError):
            payload = None

    state = ""
    ready: Optional[bool] = None
    if isinstance(payload, dict):
        state = str(payload.get("state", "")).strip()
        ready = _coerce_optional_bool(payload.get("ready_for_goals"))
        if ready is None:
            ready = _coerce_optional_bool(payload.get("ready"))
    else:
        state = text

    state = state.strip().strip('"').strip("'").strip().upper()
    if not state:
        return ready, False
    if state in _BRIDGE_DONE_STATES:
        return False, True
    if ready is not None:
        return ready, False
    if state in _BRIDGE_READY_STATES:
        return True, False
    if state in _BRIDGE_NOT_READY_STATES:
        return False, False
    return None, False


def yaw_from_quaternion(qx: float, qy: float, qz: float, qw: float) -> float:
    """Return planar yaw (rad) from a quaternion, sanitising bad values."""
    siny_cosp = 2.0 * (float(qw) * float(qz) + float(qx) * float(qy))
    cosy_cosp = 1.0 - 2.0 * (float(qy) ** 2 + float(qz) ** 2)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return yaw if math.isfinite(yaw) else 0.0


def quaternion_from_yaw(yaw_rad: float) -> Tuple[float, float, float, float]:
    """Return ``(x, y, z, w)`` for a pure yaw rotation."""
    half_yaw = 0.5 * float(yaw_rad)
    return 0.0, 0.0, math.sin(half_yaw), math.cos(half_yaw)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "ROS 1 active-reconstruction node: subscribe to the live semantic "
            "map/odometry, run the active-recon controller, and publish 3-D "
            "viewpoint goals to SUPER."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("greedy", "llm", "vlm"),
        default="greedy",
        help="Decision mode: deterministic greedy, Qwen text, or Qwen text+SoM.",
    )
    parser.add_argument(
        "--recon-config",
        type=Path,
        default=_DEFAULT_RECON_CONFIG,
        help="Active-recon JSON configuration.",
    )
    parser.add_argument(
        "--vlm-config",
        type=Path,
        default=_DEFAULT_VLM_CONFIG,
        help="Qwen client JSON configuration (used by llm/vlm modes).",
    )
    parser.add_argument(
        "--classes-config",
        type=Path,
        default=_DEFAULT_CLASSES_CONFIG,
        help="Semantic class colour/id table.",
    )
    parser.add_argument(
        "--model", type=str, default=None, help="Optional Qwen model name override."
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=None,
        help="Optional dotenv file overriding ~/.callis/qwen.env.",
    )
    parser.add_argument(
        "--budget-s",
        type=float,
        default=None,
        help="Optional active-recon time budget override in seconds.",
    )
    parser.add_argument(
        "--mission", type=str, default=None, help="Optional mission text override."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for active_recon_summary.json and SoM PNG exports.",
    )
    parser.add_argument(
        "--map-topic", type=str, default="/callis/live/semantic_map"
    )
    parser.add_argument("--odom-topic", type=str, default="/callis/super/odom")
    parser.add_argument(
        "--bridge-state-topic", type=str, default="/callis/super/bridge_state"
    )
    parser.add_argument("--goal-topic", type=str, default="/callis/super/goal")
    parser.add_argument("--land-topic", type=str, default="/callis/super/land_trigger")
    parser.add_argument(
        "--status-topic", type=str, default="/callis/active_recon/status"
    )
    parser.add_argument(
        "--mission-topic", type=str, default="/callis/vlm/mission"
    )
    parser.add_argument(
        "--command-topic", type=str, default="/callis/vlm/command"
    )
    parser.add_argument("--map-frame", type=str, default="callis_map")
    parser.add_argument(
        "--web-port",
        type=int,
        default=8088,
        help="Port for local Web mission & Qwen inspector console (0 disables).",
    )
    parser.add_argument(
        "--keep-web-alive",
        action="store_true",
        default=False,
        help="Keep the Web console serving final results after completion until terminated.",
    )
    standby = parser.add_mutually_exclusive_group()
    standby.add_argument(
        "--standby-after-recon",
        dest="standby_after_recon",
        action="store_true",
        help="Hold safely in HOVER_STANDBY after initial recon instead of auto-landing.",
    )
    standby.add_argument(
        "--no-standby-after-recon",
        dest="standby_after_recon",
        action="store_false",
        help="Return home and land automatically when initial recon budget ends (default).",
    )
    parser.set_defaults(standby_after_recon=False)
    parser.add_argument(
        "--map-unpack-min-interval-s",
        type=float,
        default=2.0,
        help=(
            "Minimum interval between semantic PointCloud2 unpacks; prevents "
            "re-decoding a million-point cloud at message rate."
        ),
    )
    landing = parser.add_mutually_exclusive_group()
    landing.add_argument(
        "--auto-land",
        dest="auto_land",
        action="store_true",
        help="Publish the landing trigger when the controller requests it (default).",
    )
    landing.add_argument(
        "--no-auto-land",
        dest="auto_land",
        action="store_false",
        help="Do not publish land triggers; exit two seconds after completion.",
    )
    parser.set_defaults(auto_land=True)
    parser.add_argument(
        "--rate-hz", type=float, default=5.0, help="Controller loop rate."
    )
    return parser


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return str(value)


def _emit_json(payload: Mapping[str, Any]) -> None:
    print(
        json.dumps(dict(payload), ensure_ascii=False, separators=(",", ":")),
        flush=True,
    )


def _emit_event_payload(event: Any) -> None:
    if isinstance(event, Mapping):
        payload = dict(event)
    elif is_dataclass(event):
        payload = asdict(event)
    elif isinstance(event, str):
        payload = {"event": event}
    else:
        payload = {"event": str(event)}
    if "event" not in payload:
        payload = {"event": "EVENT", **payload}
    _emit_json(payload)


def _field(result: Any, name: str, default: Any = None) -> Any:
    if isinstance(result, Mapping):
        return result.get(name, default)
    return getattr(result, name, default)


def _goal_to_pose(goal: Any) -> Optional[Tuple[float, float, float, float]]:
    """Normalise a controller goal into ``(x, y, z, yaw_rad)``."""
    if goal is None:
        return None

    xyz: Optional[Sequence[float]] = None
    yaw: Any = None
    extra: Dict[str, Any] = {}

    if isinstance(goal, Mapping):
        extra = dict(goal)
        for key in ("xyz", "position", "view_xyz", "goal_xyz"):
            value = goal.get(key)
            if value is not None:
                try:
                    xyz = [float(part) for part in value]
                except (TypeError, ValueError):
                    xyz = None
                if xyz is not None:
                    break
        yaw = goal.get("yaw_rad", goal.get("yaw", goal.get("goal_yaw")))
        if xyz is None:
            try:
                xyz = [
                    float(goal["x"]),
                    float(goal["y"]),
                    float(goal["z"]),
                ]
            except (KeyError, TypeError, ValueError):
                xyz = None
    elif isinstance(goal, (tuple, list, np.ndarray)) and len(goal) >= 3:
        try:
            xyz = [float(part) for part in goal[:3]]
            if len(goal) >= 4:
                yaw = goal[3]
        except (TypeError, ValueError):
            xyz = None
    else:
        for key in ("xyz", "position", "view_xyz", "goal_xyz"):
            value = getattr(goal, key, None)
            if value is not None:
                try:
                    xyz = [float(part) for part in value]
                except (TypeError, ValueError):
                    xyz = None
                if xyz is not None:
                    break
        yaw = getattr(goal, "yaw_rad", getattr(goal, "yaw", None))
        if yaw is None:
            yaw = getattr(goal, "goal_yaw", None)
        if xyz is None:
            try:
                xyz = [
                    float(getattr(goal, "x")),
                    float(getattr(goal, "y")),
                    float(getattr(goal, "z")),
                ]
            except (AttributeError, TypeError, ValueError):
                xyz = None

    if xyz is None or len(xyz) < 3:
        return None
    try:
        x, y, z = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
        yaw_value = 0.0 if yaw is None else float(yaw)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (x, y, z, yaw_value)):
        return None
    return x, y, z, yaw_value


def _controller_step(
    controller: Any,
    now_s: float,
    xyz: np.ndarray,
    labels: np.ndarray,
    uav_pose: Tuple[float, float, float, float],
    bridge_ready: Optional[bool],
    bridge_done: bool,
) -> Any:
    """Invoke ``controller.step`` with the canonical ``map_snapshot`` contract."""
    return controller.step(
        now_s=now_s,
        uav_pose=uav_pose,
        bridge_ready=bool(bridge_ready),
        bridge_done=bool(bridge_done),
        map_snapshot=(xyz, labels),
    )


def _build_config(config_cls: Any, raw: Mapping[str, Any], args: argparse.Namespace) -> Any:
    if hasattr(config_cls, "from_dict"):
        cfg = config_cls.from_dict(
            dict(raw),
            mode=args.mode,
            budget_override_s=args.budget_s,
            mission_override=args.mission,
        )
        if hasattr(cfg, "standby_after_recon"):
            cfg.standby_after_recon = bool(getattr(args, "standby_after_recon", False))
        return cfg
    return config_cls(**raw)


def _create_controller(
    controller_cls: Any,
    raw_config: Mapping[str, Any],
    config: Any,
    args: argparse.Namespace,
    client: Any,
) -> Any:
    return controller_cls(
        recon_cfg_dict=dict(raw_config),
        config=config,
        qwen_client_obj=client,
        classes_config_path=args.classes_config,
        output_dir=args.output_dir,
    )


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(
            dict(payload),
            handle,
            ensure_ascii=False,
            indent=2,
            default=_json_default,
        )
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(str(temporary), str(path))


def _error(message: str) -> int:
    print(
        json.dumps({"event": "ERROR", "message": str(message)}, ensure_ascii=False),
        file=sys.stderr,
        flush=True,
    )
    return 2


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not math.isfinite(args.rate_hz) or args.rate_hz <= 0.0:
        return _error("--rate-hz must be positive")
    if (
        not math.isfinite(args.map_unpack_min_interval_s)
        or args.map_unpack_min_interval_s < 0.0
    ):
        return _error("--map-unpack-min-interval-s must be non-negative")
    if args.budget_s is not None and (
        not math.isfinite(args.budget_s) or args.budget_s < 0.0
    ):
        return _error("--budget-s must be non-negative")

    try:
        raw_config = json.loads(args.recon_config.read_text(encoding="utf-8"))
        if not isinstance(raw_config, dict):
            raise ValueError("configuration root must be a JSON object")
    except (OSError, ValueError, TypeError) as exc:
        return _error("failed to load recon config: {}".format(exc))

    try:
        import rospy
        from geometry_msgs.msg import PoseStamped
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import Bool, String
    except ImportError as exc:
        return _error("ROS 1 Python environment required: {}".format(exc))

    try:
        _ensure_script_paths()
        recon_controller = _load_recon_controller()
        import qwen_client
    except ImportError as exc:
        return _error("failed to import active-recon modules: {}".format(exc))

    client = None
    if args.mode in ("llm", "vlm"):
        try:
            client_config = qwen_client.load_client_config(
                str(args.vlm_config),
                model_override=args.model,
                env_file_override=args.env_file,
            )
            client = qwen_client.QwenClient(client_config)
        except (OSError, ValueError, TypeError) as exc:
            return _error("failed to initialise Qwen client: {}".format(exc))

    try:
        config = _build_config(
            getattr(recon_controller, "ActiveReconConfig"), raw_config, args
        )
        controller = _create_controller(
            getattr(recon_controller, "ActiveReconController"),
            raw_config,
            config,
            args,
            client,
        )
    except Exception as exc:  # controller construction errors vary by config backend
        return _error("failed to construct active-recon controller: {}".format(exc))

    try:
        rospy.init_node("active_recon_node", anonymous=False)
    except Exception as exc:
        try:
            controller.shutdown()
        except Exception:
            pass
        return _error("failed to initialise ROS node: {}".format(exc))

    goal_pub = rospy.Publisher(args.goal_topic, PoseStamped, queue_size=10)
    land_pub = rospy.Publisher(args.land_topic, Bool, queue_size=1, latch=True)
    status_pub = rospy.Publisher(args.status_topic, String, queue_size=1)
    ugv_goal_pub = rospy.Publisher(_UGV_GOAL_TOPIC, PoseStamped, queue_size=10)
    ugv_mission_pub = rospy.Publisher(_UGV_MISSION_TOPIC, String, queue_size=5)
    ugv_command_pub = rospy.Publisher(_UGV_COMMAND_TOPIC, String, queue_size=5)

    lock = threading.Lock()
    state: Dict[str, Any] = {
        "xyz": None,
        "labels": None,
        "uav_pose": None,
        "bridge_ready": None,
        "bridge_done": False,
        "ugv": None,
    }
    last_unpack_at = -float("inf")
    initial_snapshot_saved = False

    def _save_map_snapshot(filename: str, snap_xyz: np.ndarray, snap_labels: np.ndarray) -> None:
        if args.output_dir is None or snap_xyz is None or snap_labels is None or snap_xyz.shape[0] == 0:
            return
        try:
            out_path = Path(args.output_dir) / filename
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = out_path.with_name(out_path.name + ".tmp.npz")
            lbl_u8 = np.ascontiguousarray(snap_labels, dtype=np.uint8)
            np.savez_compressed(
                tmp_path,
                xyz=np.ascontiguousarray(snap_xyz, dtype=np.float32),
                labels=lbl_u8,
                label=lbl_u8,
                frame_id=np.asarray(args.map_frame),
            )
            os.replace(str(tmp_path), str(out_path))
        except Exception as exc:
            rospy.logwarn("active_recon_node: failed to save %s: %s", filename, exc)

    def on_map(message: Any) -> None:
        nonlocal last_unpack_at, initial_snapshot_saved
        now = time.monotonic()
        with lock:
            if now - last_unpack_at < args.map_unpack_min_interval_s:
                return
            last_unpack_at = now
        try:
            xyz, labels = unpack_semantic_pointcloud2(
                message, args.classes_config
            )
        except Exception as exc:
            rospy.logwarn_throttle(
                5.0, "active_recon_node: cannot decode semantic map: %s", exc
            )
            return
        should_save_initial = False
        with lock:
            state["xyz"] = xyz
            state["labels"] = labels
            state["map_count"] = int(xyz.shape[0])
            if not initial_snapshot_saved and xyz.shape[0] > 0:
                initial_snapshot_saved = True
                should_save_initial = True
        if should_save_initial:
            _save_map_snapshot("initial_map_snapshot.npz", xyz, labels)

    def on_odom(message: Any) -> None:
        position = message.pose.pose.position
        orientation = message.pose.pose.orientation
        yaw = yaw_from_quaternion(
            orientation.x, orientation.y, orientation.z, orientation.w
        )
        pose = (
            float(position.x),
            float(position.y),
            float(position.z),
            float(yaw),
        )
        with lock:
            state["uav_pose"] = pose

    def on_bridge_state(message: Any) -> None:
        ready, done = parse_bridge_state_text(str(message.data))
        with lock:
            if ready is not None:
                state["bridge_ready"] = ready
            state["bridge_done"] = bool(state["bridge_done"] or done)

    def on_ugv_status(message: Any) -> None:
        raw_text = str(message.data or "").strip()
        if not raw_text:
            return
        try:
            parsed = json.loads(raw_text)
        except (TypeError, ValueError):
            rospy.logwarn_throttle(
                5.0, "active_recon_node: invalid /callis/ugv/status JSON"
            )
            return
        if not isinstance(parsed, Mapping):
            rospy.logwarn_throttle(
                5.0, "active_recon_node: /callis/ugv/status must be a JSON object"
            )
            return
        with lock:
            state["ugv"] = dict(parsed)

    def on_mission_msg(message: Any) -> None:
        raw_text = str(message.data or "").strip()
        if not raw_text:
            return
        mission_text = raw_text
        budget_override: Optional[float] = None
        if raw_text.startswith("{"):
            try:
                parsed = json.loads(raw_text)
                if isinstance(parsed, Mapping):
                    mission_text = str(parsed.get("mission") or "").strip()
                    if parsed.get("budget_s") is not None:
                        budget_override = float(parsed["budget_s"])
            except Exception:
                pass
        if mission_text:
            resp = controller.submit_mission(mission_text, budget_override)
            _emit_json({"event": "MISSION_SUBMITTED", **resp})

    def on_command_msg(message: Any) -> None:
        cmd = str(message.data or "").strip().lower()
        if cmd == "return_home":
            resp = controller.request_return_home()
            _emit_json({"event": "USER_COMMAND", **resp})
        elif cmd == "stop_mission":
            resp = controller.stop_current_mission()
            _emit_json({"event": "USER_COMMAND", **resp})

    rospy.Subscriber(args.map_topic, PointCloud2, on_map, queue_size=1)
    rospy.Subscriber(args.odom_topic, Odometry, on_odom, queue_size=10)
    rospy.Subscriber(
        args.bridge_state_topic, String, on_bridge_state, queue_size=10
    )
    rospy.Subscriber(args.mission_topic, String, on_mission_msg, queue_size=5)
    rospy.Subscriber(args.command_topic, String, on_command_msg, queue_size=5)
    rospy.Subscriber(_UGV_STATUS_TOPIC, String, on_ugv_status, queue_size=5)

    web_server = None
    web_port = int(getattr(args, "web_port", 0) or 0)
    if web_port > 0:
        try:
            import web_console  # type: ignore

            web_out_dir = Path(args.output_dir) if args.output_dir is not None else Path("/tmp/callis_active_recon_web")
            web_out_dir.mkdir(parents=True, exist_ok=True)

            def _web_on_mission(mission: str, budget_s: float) -> Dict[str, Any]:
                resp = controller.submit_mission(mission, budget_s)
                _emit_json({"event": "WEB_MISSION_SUBMITTED", **resp})
                return resp

            def _web_on_command(cmd: str) -> Dict[str, Any]:
                if cmd == "return_home":
                    resp = controller.request_return_home()
                elif cmd == "stop_mission":
                    resp = controller.stop_current_mission()
                else:
                    resp = {"ok": False, "error": "unsupported command"}
                _emit_json({"event": "WEB_COMMAND", **resp})
                return resp

            def _web_state_snapshot() -> Dict[str, Any]:
                snapshot = controller.web_state_snapshot()
                with lock:
                    ugv = state.get("ugv")
                    if ugv:
                        merged = dict(snapshot) if isinstance(snapshot, Mapping) else {}
                        merged["ugv"] = dict(ugv)
                        return merged
                return snapshot

            def _web_on_ugv_goal(payload: Dict[str, Any]) -> Dict[str, Any]:
                goal = payload if isinstance(payload, Mapping) else {}
                if "mission" in goal:
                    mission = str(goal.get("mission") or "").strip()
                    if not mission:
                        resp: Dict[str, Any] = {
                            "ok": False,
                            "error": "mission must be non-empty",
                        }
                    else:
                        message = String()
                        message.data = mission
                        ugv_mission_pub.publish(message)
                        resp = {"ok": True, "mission": mission}
                else:
                    try:
                        x = float(goal["x"])
                        y = float(goal["y"])
                    except (KeyError, TypeError, ValueError):
                        resp = {
                            "ok": False,
                            "error": "x/y must be finite numbers",
                        }
                    else:
                        if not math.isfinite(x) or not math.isfinite(y):
                            resp = {
                                "ok": False,
                                "error": "x/y must be finite numbers",
                            }
                        else:
                            pose = PoseStamped()
                            pose.header.stamp = rospy.Time.now()
                            pose.header.frame_id = args.map_frame
                            pose.pose.position.x = x
                            pose.pose.position.y = y
                            pose.pose.position.z = 0.0
                            pose.pose.orientation.w = 1.0
                            ugv_goal_pub.publish(pose)
                            resp = {
                                "ok": True,
                                "x": x,
                                "y": y,
                                "frame_id": args.map_frame,
                            }
                _emit_json({"event": "WEB_UGV_GOAL", **resp})
                return resp

            def _web_on_ugv_command(command: str) -> Dict[str, Any]:
                cmd = str(command or "").strip()
                if cmd not in _UGV_ALLOWED_COMMANDS:
                    resp: Dict[str, Any] = {
                        "ok": False,
                        "error": "unsupported ugv command",
                    }
                else:
                    message = String()
                    message.data = cmd
                    ugv_command_pub.publish(message)
                    resp = {"ok": True, "command": cmd}
                _emit_json({"event": "WEB_UGV_COMMAND", **resp})
                return resp

            web_server = web_console.WebConsoleServer(
                output_dir=web_out_dir,
                host="0.0.0.0",
                port=web_port,
                state_provider=_web_state_snapshot,
                on_mission=_web_on_mission,
                on_command=_web_on_command,
                on_ugv_goal=_web_on_ugv_goal,
                on_ugv_command=_web_on_ugv_command,
            )
            web_server.start()
            _emit_json({"event": "WEB_CONSOLE_READY", "url": web_server.url, "port": web_server.server_port})
        except Exception as exc:
            rospy.logwarn("active_recon_node: failed to start WebConsoleServer: %s", exc)
            web_server = None

    rate = rospy.Rate(args.rate_hz)
    last_status_at = 0.0
    land_sent = False
    done_announced = False
    done_at: Optional[float] = None
    finished = False

    try:
        while not rospy.is_shutdown():
            now_s = rospy.get_time()
            with lock:
                xyz = state["xyz"]
                labels = state["labels"]
                uav_pose = state["uav_pose"]
                bridge_ready = state["bridge_ready"]
                bridge_done = bool(state["bridge_done"])
                map_count = int(state.get("map_count", 0))

            result = None
            if xyz is not None and uav_pose is not None:
                try:
                    result = _controller_step(
                        controller,
                        now_s,
                        xyz,
                        labels,
                        uav_pose,
                        bridge_ready,
                        bridge_done,
                    )
                except Exception as exc:
                    rospy.logerr_throttle(
                        5.0, "active_recon_node: controller.step failed: %s", exc
                    )

            goal = _field(result, "publish_goal") if result is not None else None
            pose = _goal_to_pose(goal)
            if pose is not None:
                seed = goal if isinstance(goal, Mapping) else {}
                qx, qy, qz, qw = quaternion_from_yaw(pose[3])
                message = PoseStamped()
                message.header.stamp = rospy.Time.now()
                message.header.frame_id = args.map_frame
                message.pose.position.x = pose[0]
                message.pose.position.y = pose[1]
                message.pose.position.z = pose[2]
                message.pose.orientation.x = qx
                message.pose.orientation.y = qy
                message.pose.orientation.z = qz
                message.pose.orientation.w = qw
                goal_pub.publish(message)
                event = {
                    "event": "GOAL_SENT",
                    "x": round(pose[0], 3),
                    "y": round(pose[1], 3),
                    "z": round(pose[2], 3),
                    "yaw_rad": round(pose[3], 4),
                }
                for key in ("id", "candidate_id", "layer"):
                    value = seed.get(key)
                    if value is not None:
                        event[key] = value
                _emit_json(event)

            if result is not None:
                events = _field(result, "events", None) or []
                if isinstance(events, (str, Mapping)):
                    events = [events]
                for event in events:
                    _emit_event_payload(event)

                trigger_land = bool(_field(result, "trigger_land", False))
                if trigger_land and args.auto_land:
                    if not land_sent:
                        land_pub.publish(Bool(data=True))
                        land_sent = True
                        _emit_json({"event": "LAND_TRIGGER_SENT"})

                done = bool(_field(result, "done", False)) or (
                    not args.auto_land and trigger_land
                )
                if done:
                    if not done_announced:
                        done_announced = True
                        _emit_json({"event": "DONE"})
                    if args.auto_land:
                        finished = True
                    else:
                        if done_at is None:
                            done_at = now_s
                        elif now_s - done_at >= 2.0:
                            finished = True
            elif not done_announced:
                done = False

            if now_s - last_status_at >= 1.0:
                last_status_at = now_s
                status: Any = None
                if result is not None:
                    status = _field(result, "status")
                    if callable(status):
                        status = status()
                if status is None:
                    status_method = getattr(controller, "status", None)
                    if callable(status_method):
                        try:
                            status = status_method()
                        except Exception:
                            status = None
                payload: Dict[str, Any] = dict(status) if isinstance(status, Mapping) else {}
                payload.update(
                    {
                        "event": "STATUS",
                        "mode": args.mode,
                        "done": bool(done),
                        "map_points": map_count,
                        "bridge_ready": bridge_ready,
                        "bridge_done": bridge_done,
                        "land_sent": land_sent,
                    }
                )
                status_pub.publish(
                    String(
                        data=json.dumps(
                            payload,
                            ensure_ascii=False,
                            separators=(",", ":"),
                            default=_json_default,
                        )
                    )
                )
                _emit_json(payload)

            if finished:
                break
            rate.sleep()
    except rospy.ROSInterruptException:
        return 0
    finally:
        exported_once = False

        def _export_final_artifacts() -> None:
            nonlocal exported_once
            if exported_once:
                return
            exported_once = True
            try:
                controller.shutdown()
            except Exception as exc:
                rospy.logwarn("active_recon_node: controller.shutdown failed: %s", exc)
            if args.output_dir is not None:
                with lock:
                    final_xyz = state["xyz"]
                    final_labels = state["labels"]
                _save_map_snapshot("final_map_snapshot.npz", final_xyz, final_labels)
                try:
                    summary = controller.export_summary()
                    _atomic_write_json(
                        Path(args.output_dir) / "active_recon_summary.json", summary
                    )
                    try:
                        import web_console  # type: ignore

                        trace_html = Path(args.output_dir) / "qwen_trace_report.html"
                        web_console.export_trace_html(
                            summary,
                            getattr(controller, "qwen_trace", []),
                            trace_html,
                        )
                        _emit_json({"event": "TRACE_HTML_EXPORTED", "path": str(trace_html)})
                    except Exception as exc:
                        rospy.logwarn("active_recon_node: failed to export trace HTML: %s", exc)
                    _emit_json(
                        {
                            "event": "SUMMARY_EXPORTED",
                            "path": str(
                                Path(args.output_dir) / "active_recon_summary.json"
                            ),
                        }
                    )
                except Exception as exc:
                    rospy.logwarn(
                        "active_recon_node: failed to export summary: %s", exc
                    )

        _export_final_artifacts()
        if finished and args.keep_web_alive and web_server is not None:
            _emit_json({"event": "WEB_KEEPALIVE", "url": web_server.url})
            try:
                while not rospy.is_shutdown():
                    time.sleep(0.5)
            except (KeyboardInterrupt, rospy.ROSInterruptException):
                pass
        if web_server is not None:
            try:
                web_server.stop()
            except Exception as exc:
                rospy.logwarn("active_recon_node: web_server.stop failed: %s", exc)

    if finished:
        rospy.signal_shutdown("active recon mission complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
