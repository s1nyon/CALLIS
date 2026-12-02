#!/usr/bin/env python3
"""Hardware-independent UAV flight/telemetry interface for Callis v2.0.

The upper layers (survey routing, mapping, semantic perception) only depend on
the contracts in this module.  A simulation backend talks to PX4 through
MAVROS (``backend_name == "px4_sitl"``), while the real M400 backend replaces
it with the DJI PSDK implementation (``backend_name == "dji_psdk"``) without
changing any consumer code.

The module is self-contained and uses only the Python standard library.
"""

from __future__ import annotations

import json
import math
import numbers
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "STANDARD_TOPICS",
    "FlightMode",
    "FaultCode",
    "UavTelemetry",
    "FlightCommand",
    "SafetyPolicy",
    "UavFlightBackend",
    "FailsafeSupervisor",
]


# ---------------------------------------------------------------------------
# Topic contract (shared by simulation and real hardware)
# ---------------------------------------------------------------------------

STANDARD_TOPICS: Dict[str, str] = {
    "lidar_points": "/uav/lidar/points",
    "rgb_image": "/uav/rgb/image_raw",
    "rgb_info": "/uav/rgb/camera_info",
    "payload_imu": "/uav/payload/imu",
    "gnss_fix": "/uav/gnss/rtk_fix",
    "gnss_enu": "/uav/gnss/enu_pose",
    "gnss_heading": "/uav/gnss/heading",
    "gnss_velocity": "/uav/gnss/velocity",
    "flight_state": "/uav/flight/state",
    "flight_command": "/uav/flight/command",
    "flight_waypoint": "/uav/flight/waypoint_goal",
    "flight_mission": "/uav/flight/mission",
}

_ALLOWED_BACKENDS = ("px4_sitl", "dji_psdk")


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class FlightMode(Enum):
    """Normalised flight modes shared by PX4/MAVROS and DJI PSDK."""

    IDLE = "IDLE"
    ARMED = "ARMED"
    TAKEOFF = "TAKEOFF"
    CRUISE = "CRUISE"
    HOVER = "HOVER"
    RTL = "RTL"
    LANDING = "LANDING"
    FAULT_HOLD = "FAULT_HOLD"
    MANUAL_OVERRIDE = "MANUAL_OVERRIDE"


class FaultCode(Enum):
    """Fault codes understood by the safety supervisor."""

    NONE = "NONE"
    COMM_LOSS = "COMM_LOSS"
    GNSS_LOSS = "GNSS_LOSS"
    LOW_BATTERY = "LOW_BATTERY"
    LANDING_ABORT = "LANDING_ABORT"


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _finite_float(value: Any, field_name: str) -> float:
    """Return ``value`` as a finite float, or raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{field_name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return result


def _nonnegative_float(value: Any, field_name: str) -> float:
    result = _finite_float(value, field_name)
    if result < 0.0:
        raise ValueError(f"{field_name} must be >= 0, got {value!r}")
    return result


def _positive_float(value: Any, field_name: str) -> float:
    result = _finite_float(value, field_name)
    if result <= 0.0:
        raise ValueError(f"{field_name} must be > 0, got {value!r}")
    return result


def _bounded_float(value: Any, field_name: str, low: float, high: float) -> float:
    result = _finite_float(value, field_name)
    if result < low or result > high:
        raise ValueError(
            f"{field_name} must be within [{low}, {high}], got {value!r}"
        )
    return result


def _nonnegative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, got {value!r}")
    if isinstance(value, numbers.Integral):
        result = int(value)
    elif isinstance(value, numbers.Real):
        numeric = float(value)
        if not math.isfinite(numeric) or not numeric.is_integer():
            raise ValueError(f"{field_name} must be an integer, got {value!r}")
        result = int(numeric)
    else:
        raise ValueError(f"{field_name} must be an integer, got {value!r}")
    if result < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value!r}")
    return result


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a bool, got {value!r}")
    return value


def _triplet_items(value: Any, field_name: str) -> Tuple[Any, Any, Any]:
    if isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{field_name} must be a sequence of three numbers")
    try:
        items = tuple(value)
    except TypeError as exc:
        raise ValueError(
            f"{field_name} must be a sequence of three numbers, got {value!r}"
        ) from exc
    if len(items) != 3:
        raise ValueError(f"{field_name} must have exactly 3 elements, got {len(items)}")
    return items  # type: ignore[return-value]


def _coerce_triplet(value: Any, field_name: str) -> Tuple[float, float, float]:
    items = _triplet_items(value, field_name)
    return tuple(  # type: ignore[return-value]
        _finite_float(item, f"{field_name}[{index}]") for index, item in enumerate(items)
    )


def _coerce_mode(value: Any) -> FlightMode:
    if isinstance(value, FlightMode):
        return value
    if isinstance(value, str):
        try:
            return FlightMode(value)
        except ValueError as exc:
            raise ValueError(f"unknown flight mode {value!r}") from exc
    raise ValueError(f"flight mode must be a FlightMode or str, got {value!r}")


def _coerce_fault(value: Any) -> FaultCode:
    if isinstance(value, FaultCode):
        return value
    if isinstance(value, str):
        try:
            return FaultCode(value)
        except ValueError as exc:
            raise ValueError(f"unknown fault code {value!r}") from exc
    raise ValueError(f"fault code must be a FaultCode or str, got {value!r}")


def _coerce_faults(value: Any) -> Tuple[FaultCode, ...]:
    if isinstance(value, (str, bytes, bytearray)):
        raise ValueError("active_faults must be an iterable of FaultCode values")
    try:
        items = tuple(value)
    except TypeError as exc:
        raise ValueError(
            f"active_faults must be an iterable of FaultCode values, got {value!r}"
        ) from exc
    return tuple(_coerce_fault(item) for item in items)


def _decode_json_payload(payload: Any) -> Dict[str, Any]:
    if isinstance(payload, (bytes, bytearray)):
        payload = payload.decode("utf-8")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON payload: {exc}") from exc
    if isinstance(payload, Mapping):
        return dict(payload)
    raise ValueError(f"JSON payload must decode to an object, got {type(payload).__name__}")


def _check_payload_fields(payload: Mapping[str, Any], cls: type) -> None:
    expected = {field.name for field in fields(cls)}
    missing = sorted(expected - set(payload))
    unknown = sorted(set(payload) - expected)
    if missing:
        raise ValueError(f"missing fields for {cls.__name__}: {missing}")
    if unknown:
        raise ValueError(f"unknown fields for {cls.__name__}: {unknown}")


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------


@dataclass
class UavTelemetry:
    """One normalized snapshot of UAV state, independent of the autopilot.

    ``position_enu`` and ``velocity_enu`` are ``(east, north, up)`` metres and
    metres/second.  ``altitude_agl_m`` is the height above ground.  Faults are
    ordered by the backend; the supervisor re-derives safety actions itself.
    """

    stamp_s: float
    backend_name: str
    connected: bool
    armed: bool
    mode: FlightMode
    position_enu: Tuple[float, float, float]
    velocity_enu: Tuple[float, float, float]
    yaw_rad: float
    altitude_agl_m: float
    battery_pct: float
    gnss_fix_status: int
    active_faults: Tuple[FaultCode, ...]

    def __post_init__(self) -> None:
        self.stamp_s = _nonnegative_float(self.stamp_s, "stamp_s")
        if self.backend_name not in _ALLOWED_BACKENDS:
            raise ValueError(
                f"backend_name must be one of {_ALLOWED_BACKENDS}, "
                f"got {self.backend_name!r}"
            )
        self.connected = _require_bool(self.connected, "connected")
        self.armed = _require_bool(self.armed, "armed")
        self.mode = _coerce_mode(self.mode)
        self.position_enu = _coerce_triplet(self.position_enu, "position_enu")
        self.velocity_enu = _coerce_triplet(self.velocity_enu, "velocity_enu")
        self.yaw_rad = _finite_float(self.yaw_rad, "yaw_rad")
        self.altitude_agl_m = _finite_float(self.altitude_agl_m, "altitude_agl_m")
        self.battery_pct = _bounded_float(self.battery_pct, "battery_pct", 0.0, 100.0)
        self.gnss_fix_status = _nonnegative_int(
            self.gnss_fix_status, "gnss_fix_status"
        )
        self.active_faults = _coerce_faults(self.active_faults)
        self.validate()

    def validate(self) -> None:
        """Validate the normalized snapshot; raises ``ValueError`` on failure."""
        if not isinstance(self.backend_name, str) or (
            self.backend_name not in _ALLOWED_BACKENDS
        ):
            raise ValueError(
                f"backend_name must be one of {_ALLOWED_BACKENDS}, "
                f"got {self.backend_name!r}"
            )
        if not isinstance(self.connected, bool):
            raise ValueError("connected must be a bool")
        if not isinstance(self.armed, bool):
            raise ValueError("armed must be a bool")
        if not isinstance(self.mode, FlightMode):
            raise ValueError("mode must be a FlightMode")
        for name in ("position_enu", "velocity_enu"):
            values = getattr(self, name)
            if not isinstance(values, tuple) or len(values) != 3:
                raise ValueError(f"{name} must be a tuple of three numbers")
            for index, item in enumerate(values):
                _finite_float(item, f"{name}[{index}]")
        _nonnegative_float(self.stamp_s, "stamp_s")
        _finite_float(self.yaw_rad, "yaw_rad")
        _finite_float(self.altitude_agl_m, "altitude_agl_m")
        _bounded_float(self.battery_pct, "battery_pct", 0.0, 100.0)
        _nonnegative_int(self.gnss_fix_status, "gnss_fix_status")
        if not isinstance(self.active_faults, tuple):
            raise ValueError("active_faults must be a tuple of FaultCode values")
        for fault in self.active_faults:
            if not isinstance(fault, FaultCode):
                raise ValueError("active_faults must contain only FaultCode values")

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return {
            "stamp_s": float(self.stamp_s),
            "backend_name": self.backend_name,
            "connected": self.connected,
            "armed": self.armed,
            "mode": self.mode.value,
            "position_enu": [float(value) for value in self.position_enu],
            "velocity_enu": [float(value) for value in self.velocity_enu],
            "yaw_rad": float(self.yaw_rad),
            "altitude_agl_m": float(self.altitude_agl_m),
            "battery_pct": float(self.battery_pct),
            "gnss_fix_status": int(self.gnss_fix_status),
            "active_faults": [fault.value for fault in self.active_faults],
        }

    def to_json(self) -> str:
        """Serialize to JSON without losing enum or tuple semantics."""
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, payload: Any) -> "UavTelemetry":
        """Rebuild a snapshot from :meth:`to_json` (or an equivalent dict)."""
        data = _decode_json_payload(payload)
        _check_payload_fields(data, cls)
        return cls(
            stamp_s=data["stamp_s"],
            backend_name=data["backend_name"],
            connected=data["connected"],
            armed=data["armed"],
            mode=data["mode"],
            position_enu=data["position_enu"],
            velocity_enu=data["velocity_enu"],
            yaw_rad=data["yaw_rad"],
            altitude_agl_m=data["altitude_agl_m"],
            battery_pct=data["battery_pct"],
            gnss_fix_status=data["gnss_fix_status"],
            active_faults=data["active_faults"],
        )


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

COMMAND_TYPES = ("TAKEOFF", "HOVER", "WAYPOINT", "RTL", "LAND", "ABORT")


@dataclass
class FlightCommand:
    """Normalised high-level command sent to any flight backend.

    ``target_xyz_m`` is an optional ENU position.  A ``WAYPOINT`` command must
    carry a target; the remaining commands operate on the current pose unless
    a target is explicitly supplied.  ``validate()`` is strict and raises
    ``ValueError`` for malformed commands; objects are deliberately not
    validated at construction so callers can inspect and report bad input.
    """

    command: str
    target_xyz_m: Optional[Tuple[float, float, float]] = None
    yaw_rad: Optional[float] = None
    speed_mps: Optional[float] = None
    stamp_s: float = 0.0

    def validate(self) -> None:
        if not isinstance(self.command, str):
            raise ValueError(
                f"command must be a string, got {type(self.command).__name__}"
            )
        if self.command not in COMMAND_TYPES:
            raise ValueError(
                f"unknown command {self.command!r}; expected one of {COMMAND_TYPES}"
            )
        if self.stamp_s is None:
            raise ValueError("stamp_s is required")
        _nonnegative_float(self.stamp_s, "stamp_s")

        if self.target_xyz_m is not None:
            _coerce_triplet(self.target_xyz_m, "target_xyz_m")
        if self.command == "WAYPOINT" and self.target_xyz_m is None:
            raise ValueError("WAYPOINT requires target_xyz_m")

        if self.yaw_rad is not None:
            _finite_float(self.yaw_rad, "yaw_rad")
        if self.speed_mps is not None:
            _positive_float(self.speed_mps, "speed_mps")

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return {
            "command": self.command,
            "target_xyz_m": (
                None
                if self.target_xyz_m is None
                else [float(value) for value in self.target_xyz_m]
            ),
            "yaw_rad": None if self.yaw_rad is None else float(self.yaw_rad),
            "speed_mps": None if self.speed_mps is None else float(self.speed_mps),
            "stamp_s": float(self.stamp_s),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, payload: Any) -> "FlightCommand":
        data = _decode_json_payload(payload)
        _check_payload_fields(data, cls)
        target = data["target_xyz_m"]
        if target is not None:
            target = _coerce_triplet(target, "target_xyz_m")
        command = cls(
            command=data["command"],
            target_xyz_m=target,
            yaw_rad=data["yaw_rad"],
            speed_mps=data["speed_mps"],
            stamp_s=data["stamp_s"],
        )
        command.validate()
        command.stamp_s = float(command.stamp_s)
        if command.yaw_rad is not None:
            command.yaw_rad = float(command.yaw_rad)
        if command.speed_mps is not None:
            command.speed_mps = float(command.speed_mps)
        return command


# ---------------------------------------------------------------------------
# Safety policy and supervisor
# ---------------------------------------------------------------------------


@dataclass
class SafetyPolicy:
    """Thresholds for the four procurement 3.3.1 failsafe reactions."""

    comm_timeout_s: float = 5.0
    low_battery_rtl_pct: float = 25.0
    critical_battery_land_pct: float = 15.0
    min_gnss_status: int = 1
    max_landing_err_m: float = 0.30
    max_cruise_speed_mps: float = 20.0
    min_survey_alt_m: float = 95.0

    def __post_init__(self) -> None:
        self.comm_timeout_s = _positive_float(self.comm_timeout_s, "comm_timeout_s")
        self.low_battery_rtl_pct = _bounded_float(
            self.low_battery_rtl_pct, "low_battery_rtl_pct", 0.0, 100.0
        )
        self.critical_battery_land_pct = _bounded_float(
            self.critical_battery_land_pct,
            "critical_battery_land_pct",
            0.0,
            100.0,
        )
        if self.critical_battery_land_pct > self.low_battery_rtl_pct:
            raise ValueError(
                "critical_battery_land_pct must be <= low_battery_rtl_pct"
            )
        self.min_gnss_status = _nonnegative_int(
            self.min_gnss_status, "min_gnss_status"
        )
        self.max_landing_err_m = _positive_float(
            self.max_landing_err_m, "max_landing_err_m"
        )
        self.max_cruise_speed_mps = _positive_float(
            self.max_cruise_speed_mps, "max_cruise_speed_mps"
        )
        self.min_survey_alt_m = _nonnegative_float(
            self.min_survey_alt_m, "min_survey_alt_m"
        )


class FailsafeSupervisor:
    """Deterministic safety state machine for procurement clause 3.3.1.

    Priority (highest first):

    1. critical battery  -> ``LOW_BATTERY`` + ``LAND``
    2. low battery       -> ``LOW_BATTERY`` + ``RTL``
    3. landing abort     -> ``LANDING_ABORT`` + ``HOVER``
    4. GNSS loss         -> ``GNSS_LOSS`` + ``HOVER``
    5. comm loss         -> ``COMM_LOSS`` + ``RTL``

    ``evaluate`` reports every currently active fault in priority order while
    returning the command of the highest-priority fault.  A healthy flight
    returns ``([], None)``.
    """

    def __init__(self, policy: Optional[SafetyPolicy] = None) -> None:
        if policy is None:
            policy = SafetyPolicy()
        if not isinstance(policy, SafetyPolicy):
            raise ValueError("policy must be a SafetyPolicy")
        self.policy = policy

    @staticmethod
    def _in_flight(telemetry: UavTelemetry) -> bool:
        # ARMED means motors armed on the ground; only airborne/transition
        # modes should trigger airborne-only failsafes.
        return telemetry.mode not in (FlightMode.IDLE, FlightMode.ARMED)

    def evaluate(
        self,
        telemetry: UavTelemetry,
        last_cmd_stamp_s: float,
        now_s: float,
        landing_offset_m: float = 0.0,
    ) -> Tuple[List[FaultCode], Optional[FlightCommand]]:
        """Derive active faults and the highest-priority corrective command.

        ``landing_offset_m`` is the horizontal touchdown error during the
        ``LANDING`` phase.  The command timestamp is ``now_s``.
        """
        if not isinstance(telemetry, UavTelemetry):
            raise ValueError("telemetry must be a UavTelemetry instance")
        telemetry.validate()
        last_cmd_stamp_s = _nonnegative_float(last_cmd_stamp_s, "last_cmd_stamp_s")
        now_s = _nonnegative_float(now_s, "now_s")
        landing_offset_m = _nonnegative_float(landing_offset_m, "landing_offset_m")

        policy = self.policy
        faults: List[FaultCode] = []
        command_name: Optional[str] = None

        # 1/2. Battery: critical LAND has priority over low-battery RTL.
        if telemetry.battery_pct <= policy.critical_battery_land_pct:
            faults.append(FaultCode.LOW_BATTERY)
            command_name = "LAND"
        elif telemetry.battery_pct <= policy.low_battery_rtl_pct:
            faults.append(FaultCode.LOW_BATTERY)
            command_name = "RTL"

        # 3. Touchdown error during landing: abort, climb back to a hover.
        if (
            telemetry.mode == FlightMode.LANDING
            and landing_offset_m > policy.max_landing_err_m
        ):
            faults.append(FaultCode.LANDING_ABORT)
            if command_name is None:
                command_name = "HOVER"

        in_flight = self._in_flight(telemetry)

        # 4. GNSS loss in flight: hold position and wait for recovery/operator.
        if in_flight and telemetry.gnss_fix_status < policy.min_gnss_status:
            faults.append(FaultCode.GNSS_LOSS)
            if command_name is None:
                command_name = "HOVER"

        # 5. Command link timeout in flight: return to launch.
        if in_flight and (now_s - last_cmd_stamp_s) > policy.comm_timeout_s:
            faults.append(FaultCode.COMM_LOSS)
            if command_name is None:
                command_name = "RTL"

        if command_name is None:
            return faults, None
        command = FlightCommand(command=command_name, stamp_s=now_s)
        command.validate()
        return faults, command


# ---------------------------------------------------------------------------
# Backend contract
# ---------------------------------------------------------------------------


class UavFlightBackend(ABC):
    """Abstract flight backend.

    Implementations translate these calls to MAVROS/PX4 (simulation) or the
    DJI M400 PSDK (real aircraft).  Command methods return ``True`` when the
    command was accepted by the backend.
    """

    @abstractmethod
    def connect(self) -> bool:
        """Establish the link and return ``True`` on success."""

    @abstractmethod
    def send_takeoff(self, alt_m: float) -> bool:
        """Take off to ``alt_m`` metres above ground and hold."""

    @abstractmethod
    def send_waypoint(
        self,
        x: float,
        y: float,
        z: float,
        yaw_rad: float,
        speed_mps: float,
    ) -> bool:
        """Fly to an ENU waypoint at the given yaw and speed."""

    @abstractmethod
    def send_hover(self) -> bool:
        """Hold the current position."""

    @abstractmethod
    def send_rtl(self) -> bool:
        """Return to launch."""

    @abstractmethod
    def send_land(self) -> bool:
        """Land at the current position."""

    @abstractmethod
    def get_telemetry(self) -> UavTelemetry:
        """Return the latest normalised telemetry snapshot."""