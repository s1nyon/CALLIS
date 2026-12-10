"""Frozen, schema-versioned data contracts shared by every Callis layer.

This module is Layer 0: it is pure Python (>= 3.8), has no ROS dependency and
does not even require NumPy at import time.  ROS nodes, offline tools, tests
and dataset exporters all speak the same dictionaries/JSON produced here, so
field names and value conventions must stay stable.

Conventions
-----------
* Lengths are metres, timestamps are seconds and angles are radians.
* Poses use ``xyz`` translations and ``quat_xyzw`` unit quaternions in XYZW
  order, expressed in :data:`FRAME_MAP`.
* Every serialised payload carries an integer ``schema_version`` equal to
  :data:`SCHEMA_VERSION`; incompatible versions are rejected on decode.
"""

from __future__ import annotations

import json
import math
import operator
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Optional, Protocol, Tuple, runtime_checkable

if TYPE_CHECKING:  # pragma: no cover - typing only, keeps the import light
    import numpy as np

__all__ = [
    "SCHEMA_VERSION",
    "FRAME_MAP",
    "FRAME_UAV_BASE",
    "FRAME_UGV_BASE",
    "FRAME_LIDAR",
    "FRAME_RGB_OPTICAL",
    "SOURCE_UAV",
    "SOURCE_UGV",
    "SOURCE_BOTH",
    "VALID_MISSION_ACTIONS",
    "VALID_AGENT_NAMES",
    "VALID_AGENT_STATES",
    "SemanticMapMeta",
    "KeyframePoseItem",
    "MissionCmd",
    "AgentStatus",
    "TraversabilityGridSpec",
]

#: Version of the contract layout implemented by this module.
SCHEMA_VERSION = 1

# --- Canonical frame names -------------------------------------------------
#: World-fixed map frame shared by UAV and UGV maps.
FRAME_MAP = "callis_map"
#: UAV body frame (ROS FLU convention: X forward, Y left, Z up).
FRAME_UAV_BASE = "uav_base"
#: UGV body frame (base_link equivalent).
FRAME_UGV_BASE = "ugv_base"
#: LiDAR sensor frame.
FRAME_LIDAR = "lidar_link"
#: Optical frame of the RGB camera (z forward, x right, y down).
FRAME_RGB_OPTICAL = "rgb_optical"

# --- Sensor/source provenance bit flags ------------------------------------
SOURCE_UAV = 1
SOURCE_UGV = 2
SOURCE_BOTH = SOURCE_UAV | SOURCE_UGV  # == 3

VALID_MISSION_ACTIONS = frozenset({"GOTO", "SCOUT", "RECON", "CANCEL"})
VALID_AGENT_NAMES = frozenset({"uav", "ugv"})
VALID_AGENT_STATES = frozenset(
    {"IDLE", "PLANNING", "ACTIVE", "WAITING", "DONE", "FAILED"}
)


# ---------------------------------------------------------------------------
# Internal coercion helpers
# ---------------------------------------------------------------------------
def _as_mapping(value: Any, owner: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(
            "{} must be a mapping, got {}".format(owner, type(value).__name__)
        )
    return value


def _required(data: Mapping, name: str, owner: str) -> Any:
    if name not in data:
        raise ValueError("{} is missing required field {!r}".format(owner, name))
    return data[name]


def _coerce_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError("{} must be an integer".format(name))
    try:
        return int(operator.index(value))
    except TypeError as exc:
        raise TypeError("{} must be an integer".format(name)) from exc


def _coerce_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError("{} must be a number".format(name)) from exc
    if not math.isfinite(number):
        raise ValueError("{} must be finite".format(name))
    return number


def _coerce_floats(value: Any, length: int, name: str) -> Tuple[float, ...]:
    if value is None or isinstance(value, (str, bytes)):
        raise TypeError(
            "{} must be a sequence of {} numbers".format(name, length)
        )
    try:
        items = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "{} must be a sequence of {} numbers".format(name, length)
        ) from exc
    if len(items) != length:
        raise ValueError(
            "{} must contain exactly {} values, got {}".format(
                name, length, len(items)
            )
        )
    if not all(math.isfinite(item) for item in items):
        raise ValueError("{} must contain only finite values".format(name))
    return items


def _coerce_schema_version(value: Any) -> int:
    version = _coerce_int(value, "schema_version")
    if version != SCHEMA_VERSION:
        raise ValueError(
            "unsupported schema_version {!r}; this build supports {}".format(
                version, SCHEMA_VERSION
            )
        )
    return version


def _coerce_text(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError("{} must be a string".format(name))
    return value


# ---------------------------------------------------------------------------
# Map metadata / keyframes
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SemanticMapMeta:
    """Metadata describing a semantic map artifact.

    ``schema_version`` is declared last because Python dataclasses forbid a
    non-default field (``voxel_m``) after a defaulted one; dictionary order in
    :meth:`to_dict` still follows the canonical schema order.

    Attributes:
        voxel_m: Edge length of a voxel in metres; must be finite and > 0.
        frame_id: World frame the map is expressed in.
        profile: Build profile, typically ``"low_alt"`` or ``"high_alt"``.
        git_commit: Commit that produced the artifact, or ``""`` if unknown.
        schema_version: Contract layout version.
    """

    voxel_m: float
    frame_id: str = FRAME_MAP
    profile: str = "low_alt"
    git_commit: str = ""
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        voxel_m = _coerce_float(self.voxel_m, "voxel_m")
        if voxel_m <= 0.0:
            raise ValueError("voxel_m must be positive, got {}".format(voxel_m))
        object.__setattr__(self, "voxel_m", voxel_m)
        for name in ("frame_id", "profile", "git_commit"):
            object.__setattr__(self, name, _coerce_text(getattr(self, name), name))
        object.__setattr__(
            self, "schema_version", _coerce_schema_version(self.schema_version)
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly dictionary in canonical schema order."""

        return {
            "schema_version": self.schema_version,
            "voxel_m": self.voxel_m,
            "frame_id": self.frame_id,
            "profile": self.profile,
            "git_commit": self.git_commit,
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "SemanticMapMeta":
        """Rebuild metadata from :meth:`to_dict` output (or equivalent JSON)."""

        mapping = _as_mapping(data, "SemanticMapMeta")
        return cls(
            voxel_m=_required(mapping, "voxel_m", "SemanticMapMeta"),
            frame_id=mapping.get("frame_id", FRAME_MAP),
            profile=mapping.get("profile", "low_alt"),
            git_commit=mapping.get("git_commit", ""),
            schema_version=mapping.get("schema_version", SCHEMA_VERSION),
        )


@dataclass(frozen=True)
class KeyframePoseItem:
    """One keyframe pose entry inside a map manifest/index.

    Attributes:
        kf_id: Monotonic keyframe identifier.
        stamp_s: Capture timestamp in seconds (ROS time, not wall clock).
        xyz: Translation in :data:`FRAME_MAP`, metres.
        quat_xyzw: Unit quaternion ``(qx, qy, qz, qw)``.
    """

    kf_id: int
    stamp_s: float
    xyz: Tuple[float, float, float]
    quat_xyzw: Tuple[float, float, float, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "kf_id", _coerce_int(self.kf_id, "kf_id"))
        object.__setattr__(self, "stamp_s", _coerce_float(self.stamp_s, "stamp_s"))
        object.__setattr__(self, "xyz", _coerce_floats(self.xyz, 3, "xyz"))
        quat = _coerce_floats(self.quat_xyzw, 4, "quat_xyzw")
        if math.sqrt(sum(component * component for component in quat)) <= 0.0:
            raise ValueError("quat_xyzw must have a non-zero norm")
        object.__setattr__(self, "quat_xyzw", quat)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly dictionary."""

        return {
            "kf_id": self.kf_id,
            "stamp_s": self.stamp_s,
            "xyz": list(self.xyz),
            "quat_xyzw": list(self.quat_xyzw),
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "KeyframePoseItem":
        """Rebuild a keyframe pose from :meth:`to_dict` output."""

        mapping = _as_mapping(data, "KeyframePoseItem")
        return cls(
            kf_id=_required(mapping, "kf_id", "KeyframePoseItem"),
            stamp_s=_required(mapping, "stamp_s", "KeyframePoseItem"),
            xyz=_required(mapping, "xyz", "KeyframePoseItem"),
            quat_xyzw=_required(mapping, "quat_xyzw", "KeyframePoseItem"),
        )


# ---------------------------------------------------------------------------
# Mission command
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MissionCmd:
    """High-level mission command issued by the operator/console.

    Attributes:
        mission_id: Unique mission identifier, non-empty.
        action: One of :data:`VALID_MISSION_ACTIONS`.
        target_xy: Optional single goal ``(x, y)`` in :data:`FRAME_MAP`.
        waypoints: Optional ordered ``(x, y, z)`` waypoints in metres.
        query_text: Natural-language query for ``SCOUT``/``RECON`` missions.
        policy: Planner policy name selected for this mission.
        schema_version: Contract layout version.
    """

    mission_id: str
    action: str
    target_xy: Optional[Tuple[float, float]] = None
    waypoints: Tuple[Tuple[float, float, float], ...] = ()
    query_text: str = ""
    policy: str = "default"
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.mission_id, str) or not self.mission_id:
            raise ValueError("mission_id must be a non-empty string")
        if self.action not in VALID_MISSION_ACTIONS:
            raise ValueError(
                "action must be one of {}, got {!r}".format(
                    sorted(VALID_MISSION_ACTIONS), self.action
                )
            )

        target_xy = self.target_xy
        if target_xy is not None:
            target_xy = _coerce_floats(target_xy, 2, "target_xy")
        object.__setattr__(self, "target_xy", target_xy)

        try:
            waypoints = tuple(
                _coerce_floats(waypoint, 3, "waypoints[]")
                for waypoint in self.waypoints
            )
        except TypeError as exc:
            raise TypeError("waypoints must be an iterable of (x, y, z)") from exc
        object.__setattr__(self, "waypoints", waypoints)

        object.__setattr__(self, "query_text", _coerce_text(self.query_text, "query_text"))
        object.__setattr__(self, "policy", _coerce_text(self.policy, "policy"))
        object.__setattr__(
            self, "schema_version", _coerce_schema_version(self.schema_version)
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly dictionary."""

        return {
            "mission_id": self.mission_id,
            "action": self.action,
            "target_xy": list(self.target_xy) if self.target_xy is not None else None,
            "waypoints": [list(waypoint) for waypoint in self.waypoints],
            "query_text": self.query_text,
            "policy": self.policy,
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "MissionCmd":
        """Rebuild a command from :meth:`to_dict` output (lists are accepted)."""

        mapping = _as_mapping(data, "MissionCmd")
        waypoints_raw = mapping.get("waypoints") or ()
        if isinstance(waypoints_raw, (str, bytes)):
            raise TypeError("waypoints must be a sequence of (x, y, z) triples")
        return cls(
            mission_id=_required(mapping, "mission_id", "MissionCmd"),
            action=_required(mapping, "action", "MissionCmd"),
            target_xy=mapping.get("target_xy"),
            waypoints=tuple(waypoints_raw),
            query_text=mapping.get("query_text", ""),
            policy=mapping.get("policy", "default"),
            schema_version=mapping.get("schema_version", SCHEMA_VERSION),
        )

    def to_json(self) -> str:
        """Serialise the command to compact UTF-8 JSON text."""

        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @classmethod
    def from_json(cls, payload: Any) -> "MissionCmd":
        """Parse a command from JSON text or UTF-8 bytes."""

        return cls.from_dict(_loads_json(payload, "MissionCmd"))


# ---------------------------------------------------------------------------
# Agent status feedback
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AgentStatus:
    """Status heartbeat published by a UAV or UGV agent.

    Attributes:
        mission_id: Mission this status belongs to.
        agent: ``"uav"`` or ``"ugv"``.
        state: One of :data:`VALID_AGENT_STATES`.
        pose_xyyaw: ``(x, y, yaw)`` in :data:`FRAME_MAP`, metres/radians.
        detail: Free-form human-readable progress or failure detail.
        metrics: JSON-serialisable telemetry values (copied on construction).
        schema_version: Contract layout version.
    """

    mission_id: str
    agent: str
    state: str
    pose_xyyaw: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    detail: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.mission_id, str) or not self.mission_id:
            raise ValueError("mission_id must be a non-empty string")
        if self.agent not in VALID_AGENT_NAMES:
            raise ValueError(
                "agent must be one of {}, got {!r}".format(
                    sorted(VALID_AGENT_NAMES), self.agent
                )
            )
        if self.state not in VALID_AGENT_STATES:
            raise ValueError(
                "state must be one of {}, got {!r}".format(
                    sorted(VALID_AGENT_STATES), self.state
                )
            )

        object.__setattr__(
            self, "pose_xyyaw", _coerce_floats(self.pose_xyyaw, 3, "pose_xyyaw")
        )
        object.__setattr__(self, "detail", _coerce_text(self.detail, "detail"))

        if not isinstance(self.metrics, Mapping):
            raise TypeError("metrics must be a mapping")
        object.__setattr__(self, "metrics", dict(self.metrics))
        object.__setattr__(
            self, "schema_version", _coerce_schema_version(self.schema_version)
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly dictionary."""

        return {
            "mission_id": self.mission_id,
            "agent": self.agent,
            "state": self.state,
            "pose_xyyaw": list(self.pose_xyyaw),
            "detail": self.detail,
            "metrics": dict(self.metrics),
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "AgentStatus":
        """Rebuild a status from :meth:`to_dict` output (lists are accepted)."""

        mapping = _as_mapping(data, "AgentStatus")
        metrics = mapping.get("metrics")
        if metrics is None:
            metrics = {}
        return cls(
            mission_id=_required(mapping, "mission_id", "AgentStatus"),
            agent=_required(mapping, "agent", "AgentStatus"),
            state=_required(mapping, "state", "AgentStatus"),
            pose_xyyaw=mapping.get("pose_xyyaw", (0.0, 0.0, 0.0)),
            detail=mapping.get("detail", ""),
            metrics=metrics,
            schema_version=mapping.get("schema_version", SCHEMA_VERSION),
        )

    def to_json(self) -> str:
        """Serialise the status to compact UTF-8 JSON text."""

        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @classmethod
    def from_json(cls, payload: Any) -> "AgentStatus":
        """Parse a status from JSON text or UTF-8 bytes."""

        return cls.from_dict(_loads_json(payload, "AgentStatus"))


# ---------------------------------------------------------------------------
# 2.5D traversability grid interface
# ---------------------------------------------------------------------------
@runtime_checkable
class TraversabilityGridSpec(Protocol):
    """Canonical read-only view of a 2.5D traversability grid.

    Implementations (for example the UGV semantic costmap) expose six
    read-only arrays/metadata values and two index conversions.  Grids are
    stored as ``(H, W)`` indexed ``[gy, gx]``; ``origin_xy`` is the world
    position of the corner of cell ``(gx=0, gy=0)``, with ``gx`` growing along
    ``+x`` and ``gy`` growing along ``+y``.  Every array shares the same shape.

    Attributes:
        origin_xy: World ``(x, y)`` in metres of grid cell ``(0, 0)``.
        resolution_m: Cell edge length in metres.
        cost: ``(H, W)`` traversal cost, higher is worse.
        semantic_id: ``(H, W)`` uint8 semantic class IDs.
        traversable: ``(H, W)`` boolean mask of cells the UGV may enter.
        unknown: ``(H, W)`` boolean mask of unobserved cells.
    """

    @property
    def origin_xy(self) -> Tuple[float, float]:
        """World position of the grid origin corner, metres."""

    @property
    def resolution_m(self) -> float:
        """Cell edge length in metres."""

    @property
    def cost(self) -> "np.ndarray":
        """``(H, W)`` traversal cost where larger values are less desirable."""

    @property
    def semantic_id(self) -> "np.ndarray":
        """``(H, W)`` uint8 semantic class IDs (see ``callis_core.taxonomy``)."""

    @property
    def traversable(self) -> "np.ndarray":
        """``(H, W)`` boolean mask of cells that may be traversed."""

    @property
    def unknown(self) -> "np.ndarray":
        """``(H, W)`` boolean mask of cells without observations."""

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates to integer cell indices ``(gx, gy)``."""

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        """Convert cell indices ``(gx, gy)`` to world centre ``(x, y)`` metres."""


# ---------------------------------------------------------------------------
# JSON helper (shared by MissionCmd and AgentStatus)
# ---------------------------------------------------------------------------
def _loads_json(payload: Any, owner: str) -> Mapping:
    if isinstance(payload, (bytes, bytearray)):
        try:
            payload = bytes(payload).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("{} JSON payload is not valid UTF-8".format(owner)) from exc
    if not isinstance(payload, str):
        raise TypeError(
            "{} JSON payload must be str or bytes, got {}".format(
                owner, type(payload).__name__
            )
        )
    try:
        decoded = json.loads(payload)
    except ValueError as exc:
        raise ValueError("{} JSON payload is invalid: {}".format(owner, exc)) from exc
    return _as_mapping(decoded, owner + " JSON payload")