#!/usr/bin/env python3
"""ROS-free mission/goal state bridge for the ``move_base`` backend.

This module contains *only* pure-Python state management for
``ugv_nav_node.py --backend move_base``.  It deliberately has no top-level
``rospy`` (or any ROS) import so that the logic can be unit-tested on a plain
Python 3.8+ interpreter without a ROS master.

The ROS adapter is expected to:

* call :meth:`MoveBaseMissionBridge.set_goal` for a new mission goal,
* call :meth:`MoveBaseMissionBridge.update_map_summary` whenever the live
  semantic road map changes,
* call :meth:`MoveBaseMissionBridge.on_move_base_status` from the actionlib
  goal callback,
* call :meth:`MoveBaseMissionBridge.step` on a timer / pose callback and act
  on the returned :class:`BridgeAction`,
* call :meth:`MoveBaseMissionBridge.handle_command` for operator commands.

The adapter owns all ROS I/O (publishing ``move_base_msgs/MoveBaseActionGoal``
and cancel messages).  The bridge never publishes ``/cmd_vel``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

__all__ = [
    "MoveBaseBridgeConfig",
    "BridgeAction",
    "MoveBaseMissionBridge",
    "map_semantic_cell_to_cost",
    "GOAL_STATUS_ACTIVE",
    "GOAL_STATUS_PREEMPTED",
    "GOAL_STATUS_SUCCEEDED",
    "GOAL_STATUS_ABORTED",
    "GOAL_STATUS_REJECTED",
    "GOAL_STATUS_RECALLED",
]

# actionlib_msgs/GoalStatus values.
GOAL_STATUS_ACTIVE = 1
GOAL_STATUS_PREEMPTED = 2
GOAL_STATUS_SUCCEEDED = 3
GOAL_STATUS_ABORTED = 4
GOAL_STATUS_REJECTED = 5
GOAL_STATUS_RECALLED = 8

STATE_IDLE = "IDLE"
STATE_WAITING_MAP = "WAITING_MAP"
STATE_WAITING_UAV_SCOUT = "WAITING_UAV_SCOUT"
STATE_NAVIGATING = "NAVIGATING"
STATE_ARRIVED = "ARRIVED"
STATE_STOPPED = "STOPPED"
STATE_FAILED = "FAILED"

_VALID_STATES = (
    STATE_IDLE,
    STATE_WAITING_MAP,
    STATE_WAITING_UAV_SCOUT,
    STATE_NAVIGATING,
    STATE_ARRIVED,
    STATE_STOPPED,
    STATE_FAILED,
)

_XY = Tuple[float, float]
_XYYAW = Tuple[float, float, float]


@dataclass
class MoveBaseBridgeConfig:
    """Tunable parameters for the move_base mission bridge."""

    goal_tolerance_m: float = 0.65
    live_road_wait_timeout_s: float = 35.0
    min_initial_road_cells: int = 80
    goal_redispatch_dist_m: float = 0.50
    max_goal_retries: int = 3
    retry_backoff_s: float = 3.0
    map_frame: str = "callis_map"
    enable_uav_scout: bool = False
    scout_policy: str = "leapfrog"  # "sequential" (Scout-then-Execute) or "leapfrog"
    verified_confirm_count: int = 2
    sequential_scout_timeout_s: float = 120.0
    stagnation_timeout_s: float = 28.0
    scout_request_cooldown_s: float = 10.0
    scout_wait_timeout_s: float = 40.0
    scout_retarget_dist_m: float = 10.0
    resume_unknown_ratio: float = 0.22
    hold_resume_cooldown_s: float = 8.0


@dataclass
class BridgeAction:
    """One side-effect request produced by the bridge.

    ``send_goal_xyyaw`` is ``(x, y, yaw)`` in :attr:`MoveBaseBridgeConfig.map_frame`.
    ``scout_request`` carries an optional JSON-ready dict for ``/callis/active_recon/mission``.
    """

    send_goal_xyyaw: Optional[_XYYAW] = None
    cancel_goal: bool = False
    state: str = STATE_IDLE
    reason: str = ""
    scout_request: Optional[Dict[str, Any]] = None


def _is_finite(value: float) -> bool:
    """Return True for finite floats (NaN/Inf are rejected)."""
    return math.isfinite(value)


class MoveBaseMissionBridge:
    """State machine connecting a mission goal to a move_base action goal.

    The class is intentionally ROS-free and side-effect free: it computes
    actions, while the ROS adapter performs them.  This makes every transition
    deterministic and unit-testable with explicit timestamps.
    """

    def __init__(
        self,
        config: Optional[MoveBaseBridgeConfig] = None,
        static_map_loaded: bool = False,
    ) -> None:
        self.config = config if config is not None else MoveBaseBridgeConfig()
        self.static_map_loaded = bool(static_map_loaded)

        self.state = STATE_IDLE
        self.mode = "MOVE_BASE_TEB"

        self.goal_xy: Optional[_XY] = None
        self.goal_description = ""
        self.goal_set_time_s: Optional[float] = None

        self.start_xy: Optional[_XY] = None
        self.last_pose_xyyaw: Optional[_XYYAW] = None

        self.retries = 0
        self.pending_dispatch = False
        self.retry_at_s: Optional[float] = None
        self.wait_started_s: Optional[float] = None

        self.arrived = False
        self.stopped = False
        self.reason = ""

        self.road_cell_count = 0
        self.total_known_cells = 0
        self.map_revision = 0

        self.last_status_code: Optional[int] = None
        self.dispatch_count = 0
        self.last_dispatched_goal_xy: Optional[_XY] = None
        self.last_dispatch_xyyaw: Optional[_XYYAW] = None

        # Demand-driven leapfrog UAV scout state
        self.corridor_assessment: Optional[Any] = None
        self.uav_scout_status: Dict[str, Any] = {}
        self.scout_requests_sent: int = 0
        self.active_scout_mission_id: int = 0
        self.last_scout_request_s: float = -math.inf
        self.last_scout_target_xy: Optional[_XY] = None
        self.scout_wait_started_s: Optional[float] = None
        self.scout_wait_start_road_cells: int = 0
        self.scout_wait_total_s: float = 0.0
        self.hold_cooldown_until_s: float = -math.inf
        self.flank_sweep_pending: bool = False
        self._standby_sent_for_arrival: bool = False
        self.verified_streak: int = 0
        self.last_verified_revision: int = -1
        self.last_verified_s: float = -math.inf
        self.corridor_verified_ready: bool = False
        self._pending_cancel_for_scout: bool = False
        self._nav_best_goal_dist_m: float = math.inf
        self._nav_last_progress_s: Optional[float] = None
        self._reverify_wait_mission_id: Optional[int] = None

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _coerce_pose(pose_xyyaw: Any) -> Optional[_XYYAW]:
        """Return a validated pose tuple or None for malformed input."""
        if pose_xyyaw is None:
            return None
        try:
            if len(pose_xyyaw) < 3:
                return None
            x = float(pose_xyyaw[0])
            y = float(pose_xyyaw[1])
            yaw = float(pose_xyyaw[2])
        except (TypeError, ValueError, IndexError):
            return None
        if not (_is_finite(x) and _is_finite(y) and _is_finite(yaw)):
            return None
        return (x, y, yaw)

    @staticmethod
    def _coerce_goal(goal_xy: Any) -> _XY:
        try:
            if len(goal_xy) < 2:
                raise ValueError("goal_xy must contain two elements")
            x = float(goal_xy[0])
            y = float(goal_xy[1])
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError("goal_xy must be a finite (x, y) pair") from exc
        if not (_is_finite(x) and _is_finite(y)):
            raise ValueError("goal_xy must be a finite (x, y) pair")
        return (x, y)

    @staticmethod
    def _distance(a: _XY, b: _XY) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def _record_pose(self, pose_xyyaw: Optional[_XYYAW]) -> None:
        if pose_xyyaw is None:
            return
        if self.start_xy is None:
            self.start_xy = (pose_xyyaw[0], pose_xyyaw[1])
        self.last_pose_xyyaw = pose_xyyaw

    def _road_ready(self) -> bool:
        """Whether a goal may be dispatched with the currently known map."""
        if self.static_map_loaded:
            return True
        return self.road_cell_count >= max(0, int(self.config.min_initial_road_cells))

    def _heading_to_goal(self, pose_xyyaw: Optional[_XYYAW]) -> float:
        if self.goal_xy is None or pose_xyyaw is None:
            return 0.0
        dx = self.goal_xy[0] - pose_xyyaw[0]
        dy = self.goal_xy[1] - pose_xyyaw[1]
        if abs(dx) < 1e-12 and abs(dy) < 1e-12:
            return 0.0
        return math.atan2(dy, dx)

    def _action(
        self,
        send_goal_xyyaw: Optional[_XYYAW] = None,
        cancel_goal: bool = False,
        state: Optional[str] = None,
        reason: Optional[str] = None,
        scout_request: Optional[Dict[str, Any]] = None,
    ) -> BridgeAction:
        return BridgeAction(
            send_goal_xyyaw=send_goal_xyyaw,
            cancel_goal=bool(cancel_goal),
            state=state if state is not None else self.state,
            reason=self.reason if reason is None else reason,
            scout_request=scout_request,
        )

    def _build_scout_request(
        self,
        target_xy: _XY,
        pose: Optional[_XYYAW],
        now_s: float,
        mode: str,
        reason: str,
    ) -> Dict[str, Any]:
        self.active_scout_mission_id += 1
        self.scout_requests_sent += 1
        self.last_scout_request_s = float(now_s)
        self.last_scout_target_xy = (float(target_xy[0]), float(target_xy[1]))
        ugv_xy = (
            [float(pose[0]), float(pose[1])]
            if pose is not None
            else (list(self.start_xy) if self.start_xy is not None else [0.0, 0.0])
        )
        return {
            "mission_id": int(self.active_scout_mission_id),
            "mode": str(mode),
            "target_xy": [float(target_xy[0]), float(target_xy[1])],
            "goal_xy": list(self.goal_xy) if self.goal_xy is not None else None,
            "ugv_xy": ugv_xy,
            "reason": str(reason),
            "budget_s": float(self.config.scout_wait_timeout_s),
        }

    def _should_issue_scout(
        self,
        target_xy: _XY,
        now_s: float,
        force: bool = False,
        pose: Optional[_XYYAW] = None,
    ) -> bool:
        if force or self.last_scout_target_xy is None:
            return True
        uav_state = str(self.uav_scout_status.get("state", "")).upper()
        uav_mode = str(self.uav_scout_status.get("mode", "")).strip().lower()
        if uav_state == "WAIT_BRIDGE" and self.scout_requests_sent > 0:
            return False
        # Do not preempt an in-flight SAM-Road global route with incremental
        # corridor hops; let SUPER fly the street-following global route smoothly.
        if uav_state == "SCOUTING" and uav_mode == "sam_road_global":
            return False
        elapsed = float(now_s) - self.last_scout_request_s
        moved = self._distance(target_xy, self.last_scout_target_xy)
        if moved >= max(0.5, float(self.config.scout_retarget_dist_m)):
            # Avoid rapid preemption storms right after ANY mission dispatch
            # (including the 50-200 ms window before uav_scout_executor echoes
            # state="SCOUTING"), and never yank an actively scouting UAV
            # backward along the same corridor.
            if elapsed < 4.0:
                return False
            if uav_state == "SCOUTING" and pose is not None:
                ux, uy = float(pose[0]), float(pose[1])
                old_dx = self.last_scout_target_xy[0] - ux
                old_dy = self.last_scout_target_xy[1] - uy
                new_dx = float(target_xy[0]) - ux
                new_dy = float(target_xy[1]) - uy
                old_d = math.hypot(old_dx, old_dy)
                new_d = math.hypot(new_dx, new_dy)
                if old_d > 1.0 and new_d > 1.0:
                    cos_ang = (old_dx * new_dx + old_dy * new_dy) / (old_d * new_d)
                    if cos_ang > 0.65 and new_d < old_d:
                        return False
            return True
        uav_idle = uav_state in ("", "HOVER_STANDBY", "IDLE", "COMPLETED")
        if uav_idle:
            raw_done = self.uav_scout_status.get("last_completed_mission_id", 0)
            try:
                done_id = int(raw_done or 0)
            except (TypeError, ValueError):
                done_id = 0
            # When the UAV has already finished its last mission and is idling
            # in HOVER_STANDBY, dispatch the next leg promptly (2 s) instead of
            # letting the aerial scout sit idle for 10 s.
            if (
                uav_state in ("HOVER_STANDBY", "COMPLETED")
                and self.active_scout_mission_id > 0
                and done_id >= self.active_scout_mission_id
                and elapsed >= 2.0
            ):
                return True
            if elapsed >= max(1.0, float(self.config.scout_request_cooldown_s)):
                return True
        return False

    def _default_corridor_target(self, pose: Optional[_XYYAW]) -> Optional[_XY]:
        if self.goal_xy is None:
            return None
        if pose is None:
            return self.goal_xy
        dx = self.goal_xy[0] - pose[0]
        dy = self.goal_xy[1] - pose[1]
        dist = math.hypot(dx, dy)
        if dist <= 12.0 or dist <= 1e-6:
            return self.goal_xy
        step = min(14.0, dist)
        return (pose[0] + dx / dist * step, pose[1] + dy / dist * step)

    def update_corridor_assessment(self, assessment: Any, now_s: float = 0.0) -> None:
        """Store latest CorridorAssessment from corridor_scout_planner."""
        del now_s
        self.corridor_assessment = assessment

    def update_uav_scout_status(
        self, status_dict: Optional[Dict[str, Any]], now_s: float = 0.0
    ) -> None:
        """Store latest /callis/active_recon/status JSON payload."""
        del now_s
        if isinstance(status_dict, dict):
            self.uav_scout_status = dict(status_dict)

    def _dispatch(
        self,
        pose_xyyaw: Optional[_XYYAW],
        now_s: float,
        reason: str,
    ) -> Optional[_XYYAW]:
        """Consume ``pending_dispatch`` and produce the goal tuple to send."""
        if self.goal_xy is None:
            return None
        gx, gy = self.goal_xy
        yaw = self._heading_to_goal(pose_xyyaw)
        dispatch = (gx, gy, yaw)

        self.pending_dispatch = False
        self.retry_at_s = None
        self.state = STATE_NAVIGATING
        self.arrived = False
        self.reason = reason
        self.last_dispatched_goal_xy = (gx, gy)
        self.last_dispatch_xyyaw = dispatch
        self.dispatch_count += 1
        return dispatch

    def _schedule_retry(self, now_s: float, label: str) -> None:
        """Schedule a retry, or enter terminal FAILED when exhausted."""
        max_retries = max(0, int(self.config.max_goal_retries))
        if self.retries < max_retries:
            self.retries += 1
            self.retry_at_s = float(now_s) + max(0.0, float(self.config.retry_backoff_s))
            self.pending_dispatch = False
            self.arrived = False
            self.state = STATE_NAVIGATING
            self.reason = "{}_retry_{}_of_{}".format(label, self.retries, max_retries)
        else:
            self.retry_at_s = None
            self.pending_dispatch = False
            self.arrived = False
            self.state = STATE_FAILED
            self.reason = "{}_max_retries_exceeded".format(label)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set_goal(
        self,
        goal_xy: _XY,
        description: str = "",
        now_s: float = 0.0,
    ) -> None:
        """Set/replace the active goal and arm a dispatch.

        If no static map is available and the live road map has not reached
        ``min_initial_road_cells`` yet, the mission waits in ``WAITING_MAP``.
        Otherwise it becomes ready to navigate; the actual goal message is
        emitted by :meth:`step` (or by an immediate command handler).
        """
        self.goal_xy = self._coerce_goal(goal_xy)
        self.goal_description = str(description or "")
        self.goal_set_time_s = float(now_s)

        self.retries = 0
        self.retry_at_s = None
        self.arrived = False
        self.stopped = False
        self.pending_dispatch = True
        self.wait_started_s = None
        self.scout_wait_started_s = None
        self.hold_cooldown_until_s = -math.inf
        self.flank_sweep_pending = False
        self.last_scout_target_xy = None
        self.corridor_assessment = None
        self._standby_sent_for_arrival = False
        self.verified_streak = 0
        self.last_verified_revision = -1
        self.last_verified_s = -math.inf
        self.corridor_verified_ready = False
        self._pending_cancel_for_scout = False
        self._nav_best_goal_dist_m = math.inf
        self._nav_last_progress_s = None
        self._reverify_wait_mission_id = None
        self.last_status_code = None

        if (
            self.config.enable_uav_scout
            and str(self.config.scout_policy).strip().lower() == "sequential"
            and not self.static_map_loaded
        ):
            self.pending_dispatch = False
            self.state = STATE_WAITING_UAV_SCOUT
            self.scout_wait_started_s = float(now_s)
            self.scout_wait_start_road_cells = int(self.road_cell_count)
            self._pending_cancel_for_scout = True
            self.reason = "sequential_scouting_corridor"
        elif self._road_ready():
            self.state = STATE_NAVIGATING
            self.reason = "goal_set_ready"
        else:
            self.state = STATE_WAITING_MAP
            self.wait_started_s = float(now_s)
            self.reason = "waiting_for_live_road_map"

    def update_map_summary(
        self,
        road_cell_count: int,
        total_known_cells: int,
        map_revision: int,
    ) -> None:
        """Update map counters and react to road-map availability changes.

        A new higher ``map_revision`` also recovers a terminal ``FAILED``
        mission by resetting retries and preparing a fresh dispatch.
        """
        try:
            road = max(0, int(road_cell_count))
        except (TypeError, ValueError):
            road = 0
        try:
            known = max(0, int(total_known_cells))
        except (TypeError, ValueError):
            known = 0
        try:
            revision = int(map_revision)
        except (TypeError, ValueError):
            revision = self.map_revision

        revision_increased = revision > self.map_revision
        self.road_cell_count = road
        self.total_known_cells = known
        self.map_revision = revision

        if self.state == STATE_WAITING_MAP and self._road_ready():
            self.pending_dispatch = True
            self.state = STATE_NAVIGATING
            self.wait_started_s = None
            self.reason = "road_map_ready"
            return

        if (
            self.state == STATE_FAILED
            and revision_increased
            and self.goal_xy is not None
        ):
            self.retries = 0
            self.retry_at_s = None
            self.arrived = False
            self.pending_dispatch = True
            if self._road_ready():
                self.state = STATE_NAVIGATING
                self.wait_started_s = None
                self.reason = "map_revision_recovery"
            else:
                self.state = STATE_WAITING_MAP
                self.wait_started_s = None
                self.reason = "map_revision_recovery_waiting_road"

    def handle_command(
        self,
        command: str,
        pose_xyyaw: Optional[_XYYAW],
        now_s: float,
    ) -> BridgeAction:
        """Handle an operator command: stop/pause, resume, home/return_start."""
        cmd = str(command or "").strip().lower()
        pose = self._coerce_pose(pose_xyyaw)
        self._record_pose(pose)

        if cmd in ("stop", "pause"):
            self.stopped = True
            self.pending_dispatch = False
            self.retry_at_s = None
            self.arrived = False
            self.state = STATE_STOPPED
            self.reason = "{}_requested".format(cmd)
            return self._action(cancel_goal=True)

        if cmd == "resume":
            if self.goal_xy is None:
                return self._action(reason="resume_without_goal")

            self.stopped = False
            self.arrived = False
            self.retry_at_s = None
            self.pending_dispatch = True

            if not self._road_ready():
                self.state = STATE_WAITING_MAP
                self.wait_started_s = float(now_s)
                self.reason = "resume_waiting_for_live_road_map"
                return self._action()

            send = self._dispatch(pose, now_s, "resume_dispatched")
            return self._action(send_goal_xyyaw=send)

        if cmd in ("return_start", "home"):
            if self.start_xy is None:
                return self._action(reason="return_start_without_recorded_start")

            self.set_goal(self.start_xy, description="return_start", now_s=now_s)
            if not self._road_ready():
                return self._action()

            send = self._dispatch(pose, now_s, "return_start_dispatched")
            return self._action(send_goal_xyyaw=send)

        return self._action(reason="unknown_command:{}".format(cmd or "<empty>"))

    def on_move_base_status(self, status_code: int, now_s: float) -> None:
        """Consume an actionlib ``GoalStatus`` code.

        Standard codes: 1=ACTIVE, 2=PREEMPTED, 3=SUCCEEDED, 4=ABORTED,
        5=REJECTED, 8=RECALLED.  ABORTED/REJECTED (and, when not explicitly
        stopped, PREEMPTED/RECALLED) trigger bounded retries with backoff.
        """
        try:
            code = int(status_code)
        except (TypeError, ValueError):
            return
        self.last_status_code = code

        if code == GOAL_STATUS_ACTIVE:
            if self.goal_xy is None or self.stopped:
                return
            if self.state == STATE_NAVIGATING:
                self.pending_dispatch = False
                self.reason = "move_base_active"
            return

        if code == GOAL_STATUS_SUCCEEDED:
            if self.goal_xy is None or self.stopped:
                return
            self.arrived = True
            self.pending_dispatch = False
            self.retry_at_s = None
            self.state = STATE_ARRIVED
            self.reason = "move_base_succeeded"
            return

        if code == GOAL_STATUS_PREEMPTED:
            if self.stopped:
                self.state = STATE_STOPPED
                self.pending_dispatch = False
                self.reason = "move_base_preempted_after_stop"
                return
            if self.state != STATE_NAVIGATING or self.goal_xy is None:
                return
            self._schedule_retry(now_s, "preempted")
            return

        if code in (GOAL_STATUS_ABORTED, GOAL_STATUS_REJECTED):
            if self.stopped or self.state != STATE_NAVIGATING or self.goal_xy is None:
                return
            label = "aborted" if code == GOAL_STATUS_ABORTED else "rejected"
            if self.config.enable_uav_scout:
                self.flank_sweep_pending = True
            self._schedule_retry(now_s, label)
            return

        if code == GOAL_STATUS_RECALLED:
            if self.stopped:
                self.state = STATE_STOPPED
                self.pending_dispatch = False
                self.reason = "move_base_recalled_after_stop"
                return
            if self.state != STATE_NAVIGATING or self.goal_xy is None:
                return
            self._schedule_retry(now_s, "recalled")

    def step(
        self,
        pose_xyyaw: Optional[_XYYAW],
        now_s: float,
    ) -> BridgeAction:
        """Advance the state machine and return at most one action.

        Records the start pose on the first valid pose, enforces the live-map
        gate/timeout, detects geometric arrival, honours retry backoff, and
        emits a goal whose yaw points from the current pose toward the goal
        (0.0 when no pose is available).
        """
        pose = self._coerce_pose(pose_xyyaw)
        self._record_pose(pose)

        if self.stopped:
            return self._action(state=STATE_STOPPED)

        if self.goal_xy is None:
            if self.state != STATE_FAILED:
                self.state = STATE_IDLE
            return self._action(reason=self.reason or "no_active_goal")

        if self.state == STATE_ARRIVED:
            scout_req = None
            if (
                self.config.enable_uav_scout
                and not self._standby_sent_for_arrival
                and pose is not None
            ):
                self._standby_sent_for_arrival = True
                scout_req = self._build_scout_request(
                    (pose[0], pose[1]), pose, now_s, "standby", "ugv_arrived_standby"
                )
            return self._action(state=STATE_ARRIVED, scout_request=scout_req)
        if self.state == STATE_FAILED:
            return self._action(state=STATE_FAILED)

        scout_req: Optional[Dict[str, Any]] = None

        if self.state == STATE_WAITING_MAP:
            if self.wait_started_s is None:
                self.wait_started_s = float(now_s)

            # In demand-driven scout mode, immediately dispatch an initial UAV
            # corridor scout while UGV waits for the first road patch to appear.
            if self.config.enable_uav_scout:
                cand_target = (
                    getattr(self.corridor_assessment, "scout_target_xy", None)
                    if self.corridor_assessment is not None
                    else None
                ) or self._default_corridor_target(pose)
                if cand_target is not None and self._should_issue_scout(
                    cand_target, now_s, force=(self.scout_requests_sent == 0)
                ):
                    scout_req = self._build_scout_request(
                        cand_target, pose, now_s, "corridor", "initial_corridor_scout"
                    )

            if self._road_ready():
                self.pending_dispatch = True
                self.state = STATE_NAVIGATING
                self.wait_started_s = None
                self.reason = "road_map_ready"
            else:
                elapsed = float(now_s) - self.wait_started_s
                timeout = max(0.0, float(self.config.live_road_wait_timeout_s))
                if elapsed < timeout:
                    return self._action(state=STATE_WAITING_MAP, scout_request=scout_req)
                # Fallback: do not deadlock forever waiting for a live road
                # map; dispatch with the map available so move_base/TEB can
                # either succeed or fail into the normal retry path.
                self.pending_dispatch = True
                self.state = STATE_NAVIGATING
                self.wait_started_s = None
                self.reason = "live_road_wait_timeout_fallback"

        # ------------------------------------------------------------------
        # Paradigm A: Sequential Scout-then-Execute (UAV verifies full known
        # connected corridor before UGV departs; zero blind driving).
        # ------------------------------------------------------------------
        is_sequential = (
            self.config.enable_uav_scout
            and str(self.config.scout_policy).strip().lower() == "sequential"
            and not self.static_map_loaded
        )
        if is_sequential:
            ca = self.corridor_assessment
            uav_state_now = str(self.uav_scout_status.get("state", "")).upper()
            cancel_now = bool(self._pending_cancel_for_scout)
            self._pending_cancel_for_scout = False

            if self.state == STATE_WAITING_UAV_SCOUT:
                if self.scout_wait_started_s is None:
                    self.scout_wait_started_s = float(now_s)
                    self.scout_wait_start_road_cells = int(self.road_cell_count)
                wait_elapsed = float(now_s) - self.scout_wait_started_s

                corridor_verified = bool(
                    ca is not None and getattr(ca, "corridor_verified", False)
                )
                if corridor_verified:
                    if (
                        self.map_revision != self.last_verified_revision
                        or (float(now_s) - self.last_verified_s) >= 1.5
                    ):
                        self.verified_streak += 1
                        self.last_verified_revision = self.map_revision
                        self.last_verified_s = float(now_s)
                else:
                    self.verified_streak = 0

                # If we entered WAITING_UAV_SCOUT because of a stagnation/blockage
                # flank_sweep, wait for the UAV to actually complete that sweep
                # (or hit a 35 s cap) before allowing stale corridor_verified to
                # prematurely cancel the sweep and send UAV back to overwatch.
                reverify_pending = self._reverify_wait_mission_id is not None
                if reverify_pending:
                    raw_done = self.uav_scout_status.get("last_completed_mission_id", 0)
                    try:
                        done_id = int(raw_done or 0)
                    except (TypeError, ValueError):
                        done_id = 0
                    if done_id >= int(self._reverify_wait_mission_id) or wait_elapsed >= 35.0:
                        self._reverify_wait_mission_id = None
                        reverify_pending = False

                need_confirms = max(1, int(self.config.verified_confirm_count))
                verified_ok = (not reverify_pending) and (self.verified_streak >= need_confirms)
                timed_out = wait_elapsed >= max(
                    15.0, float(self.config.sequential_scout_timeout_s)
                )

                if verified_ok or timed_out:
                    self.scout_wait_total_s += max(0.0, wait_elapsed)
                    self.scout_wait_started_s = None
                    self._reverify_wait_mission_id = None
                    self.corridor_verified_ready = bool(verified_ok)
                    self._nav_best_goal_dist_m = math.inf
                    self._nav_last_progress_s = float(now_s)
                    self.state = STATE_NAVIGATING
                    self.pending_dispatch = True
                    self.reason = (
                        "sequential_corridor_verified"
                        if verified_ok
                        else "sequential_scout_timeout_fallback"
                    )
                    # Send UAV to destination overwatch so it clears the road
                    # above Husky while watching over the goal area.
                    if self.goal_xy is not None:
                        scout_req = self._build_scout_request(
                            self.goal_xy,
                            pose,
                            now_s,
                            "overwatch",
                            "sequential_goal_overwatch",
                        )
                else:
                    cand_target = (
                        getattr(ca, "scout_target_xy", None)
                        if ca is not None
                        else None
                    ) or self._default_corridor_target(pose) or self.goal_xy

                    if reverify_pending:
                        # Let the summoned bottleneck flank_sweep finish
                        # without being overwritten by a generic corridor req.
                        pass
                    elif self.flank_sweep_pending and cand_target is not None:
                        self.flank_sweep_pending = False
                        scout_req = self._build_scout_request(
                            cand_target,
                            pose,
                            now_s,
                            "flank_sweep",
                            "sequential_blocked_flank_sweep",
                        )
                    elif cand_target is not None and self._should_issue_scout(
                        cand_target,
                        now_s,
                        force=(self.last_scout_target_xy is None),
                        pose=pose,
                    ):
                        repeat_near = (
                            self.last_scout_target_xy is not None
                            and self._distance(cand_target, self.last_scout_target_xy) < 6.0
                            and uav_state_now in ("HOVER_STANDBY", "IDLE", "COMPLETED")
                        )
                        req_mode = "flank_sweep" if repeat_near else "corridor"
                        req_reason = (
                            "sequential_flank_sweep"
                            if repeat_near
                            else (
                                str(getattr(ca, "reason", "sequential_corridor_scout"))
                                if ca is not None
                                else "initial_sequential_corridor_scout"
                            )
                        )
                        scout_req = self._build_scout_request(
                            cand_target, pose, now_s, req_mode, req_reason
                        )
                    return self._action(
                        cancel_goal=cancel_now,
                        state=STATE_WAITING_UAV_SCOUT,
                        reason="sequential_scouting_corridor",
                        scout_request=scout_req,
                    )
            elif self.state == STATE_NAVIGATING:
                # Track UGV progress toward goal; if TEB oscillates for >=30 s
                # without making 1.5 m net progress, summon a local flank_sweep
                # ahead of UGV to re-map the bottleneck cleanly.
                if pose is not None and self.goal_xy is not None:
                    cur_dist = self._distance((pose[0], pose[1]), self.goal_xy)
                    if self._nav_last_progress_s is None:
                        self._nav_best_goal_dist_m = cur_dist
                        self._nav_last_progress_s = float(now_s)
                    elif cur_dist <= self._nav_best_goal_dist_m - 1.5:
                        self._nav_best_goal_dist_m = cur_dist
                        self._nav_last_progress_s = float(now_s)
                    elif (
                        cur_dist > float(self.config.goal_tolerance_m) + 1.5
                        and (float(now_s) - self._nav_last_progress_s)
                        >= max(5.0, float(self.config.stagnation_timeout_s))
                    ):
                        self._nav_last_progress_s = float(now_s)
                        self._nav_best_goal_dist_m = cur_dist
                        self.flank_sweep_pending = True

                if self.flank_sweep_pending:
                    # Unexpected blockage/stagnation during execution: pause UGV,
                    # flank-sweep ahead of UGV and re-verify a clean detour.
                    self.flank_sweep_pending = False
                    self.verified_streak = 0
                    self.corridor_verified_ready = False
                    self.state = STATE_WAITING_UAV_SCOUT
                    self.scout_wait_started_s = float(now_s)
                    self.scout_wait_start_road_cells = int(self.road_cell_count)
                    self.pending_dispatch = False
                    self.reason = "sequential_reverify_after_blockage"
                    # Aim flank_sweep right over the immediate bottleneck (6 m
                    # ahead of UGV toward goal) so the 3-point sweep re-maps
                    # the exact intersection/obstacle trapping Husky.
                    cand_target = None
                    if pose is not None and self.goal_xy is not None:
                        dx_b = self.goal_xy[0] - pose[0]
                        dy_b = self.goal_xy[1] - pose[1]
                        d_b = math.hypot(dx_b, dy_b)
                        if d_b > 1e-6:
                            step_b = min(6.0, d_b)
                            cand_target = (
                                pose[0] + dx_b / d_b * step_b,
                                pose[1] + dy_b / d_b * step_b,
                            )
                    if cand_target is None:
                        cand_target = (
                            self._default_corridor_target(pose)
                            or (getattr(ca, "scout_target_xy", None) if ca is not None else None)
                            or self.goal_xy
                        )
                    if cand_target is not None:
                        scout_req = self._build_scout_request(
                            cand_target,
                            pose,
                            now_s,
                            "flank_sweep",
                            "sequential_stalled_flank_sweep",
                        )
                        self._reverify_wait_mission_id = int(self.active_scout_mission_id)
                    return self._action(
                        cancel_goal=True,
                        state=STATE_WAITING_UAV_SCOUT,
                        reason=self.reason,
                        scout_request=scout_req,
                    )

        # Demand-driven leapfrog scouting & frontier hold state machine
        if (
            self.config.enable_uav_scout
            and not is_sequential
            and self.corridor_assessment is not None
        ):
            ca = self.corridor_assessment
            target_xy = getattr(ca, "scout_target_xy", None) or self._default_corridor_target(pose)
            needs_scout = bool(getattr(ca, "needs_scout", False))
            should_hold = bool(getattr(ca, "should_hold_ugv", False))
            horizon_unk = float(getattr(ca, "horizon_unknown_ratio", 0.0))
            full_unk = float(getattr(ca, "full_unknown_ratio", 0.0))
            horizon_road = float(getattr(ca, "horizon_road_ratio", 0.0))
            uav_state_now = str(self.uav_scout_status.get("state", "")).upper()
            uav_idle_ready = (
                uav_state_now in ("HOVER_STANDBY", "IDLE", "COMPLETED")
                and bool(self.uav_scout_status.get("bridge_ready", False))
            )
            # Proactive full-corridor advance: if the fast aerial scout is idle
            # while the remaining corridor to the goal still has >= 12% unknown
            # space, immediately keep pushing UAV toward the goal so GlobalPlanner
            # gets full road visibility before the UGV even arrives.
            if (
                not needs_scout
                and uav_idle_ready
                and full_unk >= 0.12
                and getattr(ca, "first_unknown_xy", None) is not None
            ):
                needs_scout = True

            # Guard against transient GlobalPlanner back-flip sending UAV in the
            # opposite direction of a distant goal when the direct corridor is
            # still mostly unmapped.
            if (
                target_xy is not None
                and pose is not None
                and self.goal_xy is not None
                and full_unk >= 0.40
            ):
                gx_v = self.goal_xy[0] - pose[0]
                gy_v = self.goal_xy[1] - pose[1]
                g_dist = math.hypot(gx_v, gy_v)
                tx_v = target_xy[0] - pose[0]
                ty_v = target_xy[1] - pose[1]
                t_dist = math.hypot(tx_v, ty_v)
                if g_dist > 20.0 and t_dist > 2.0:
                    cos_g = (gx_v * tx_v + gy_v * ty_v) / (g_dist * t_dist)
                    if cos_g < -0.15:
                        # Advance forward from UAV (or UGV) directly toward goal.
                        uav_xy_s = self.uav_scout_status.get("uav_xy")
                        anchor = (
                            (float(uav_xy_s[0]), float(uav_xy_s[1]))
                            if isinstance(uav_xy_s, (list, tuple)) and len(uav_xy_s) >= 2
                            else (pose[0], pose[1])
                        )
                        adx = self.goal_xy[0] - anchor[0]
                        ady = self.goal_xy[1] - anchor[1]
                        ad = math.hypot(adx, ady)
                        step = min(16.0, ad)
                        if ad > 1.0:
                            target_xy = (
                                anchor[0] + adx / ad * step,
                                anchor[1] + ady / ad * step,
                            )

            if self.flank_sweep_pending and target_xy is not None:
                self.flank_sweep_pending = False
                scout_req = self._build_scout_request(
                    target_xy, pose, now_s, "flank_sweep", "ugv_blocked_flank_sweep"
                )
            elif needs_scout and target_xy is not None and scout_req is None:
                if self._should_issue_scout(target_xy, now_s, pose=pose):
                    # If the UAV just finished scouting nearly this exact target
                    # and the corridor is still blind/non-road, escalate to a
                    # lateral flank_sweep to uncover parallel streets.
                    repeat_near = (
                        self.last_scout_target_xy is not None
                        and self._distance(target_xy, self.last_scout_target_xy) < 6.0
                        and uav_state_now in ("HOVER_STANDBY", "IDLE", "COMPLETED")
                    )
                    req_mode = "flank_sweep" if repeat_near else "corridor"
                    scout_req = self._build_scout_request(
                        target_xy,
                        pose,
                        now_s,
                        req_mode,
                        str(getattr(ca, "reason", "corridor_unknown_frontier")),
                    )

            if self.state == STATE_WAITING_UAV_SCOUT:
                if self.scout_wait_started_s is None:
                    self.scout_wait_started_s = float(now_s)
                    self.scout_wait_start_road_cells = int(self.road_cell_count)
                wait_elapsed = float(now_s) - self.scout_wait_started_s
                raw_done_id = self.uav_scout_status.get("last_completed_mission_id", 0)
                try:
                    done_id = int(raw_done_id or 0)
                except (TypeError, ValueError):
                    done_id = 0
                uav_done = (
                    done_id >= self.active_scout_mission_id
                    and self.active_scout_mission_id > 0
                    and str(self.uav_scout_status.get("state", "")).upper() in ("HOVER_STANDBY", "IDLE", "COMPLETED")
                )
                dist_unk = float(getattr(ca, "dist_to_first_unknown_m", 0.0))
                road_grew = (
                    wait_elapsed >= 4.0
                    and (int(self.road_cell_count) - int(self.scout_wait_start_road_cells)) >= 1500
                )
                cleared = (
                    horizon_unk <= float(self.config.resume_unknown_ratio)
                    or (not should_hold and (horizon_road >= 0.25 or dist_unk >= 8.0))
                    or road_grew
                )
                timed_out = wait_elapsed >= max(1.0, float(self.config.scout_wait_timeout_s))
                if cleared or uav_done or timed_out:
                    self.scout_wait_total_s += max(0.0, wait_elapsed)
                    self.scout_wait_started_s = None
                    self.hold_cooldown_until_s = float(now_s) + max(
                        0.0, float(self.config.hold_resume_cooldown_s)
                    )
                    self.state = STATE_NAVIGATING
                    self.pending_dispatch = True
                    self.reason = (
                        "scout_corridor_cleared"
                        if cleared
                        else ("uav_scout_completed" if uav_done else "scout_wait_timeout_resume")
                    )
                else:
                    return self._action(
                        state=STATE_WAITING_UAV_SCOUT,
                        reason="waiting_uav_scout_frontier",
                        scout_request=scout_req,
                    )
            elif (
                self.state == STATE_NAVIGATING
                and should_hold
                and float(now_s) >= self.hold_cooldown_until_s
            ):
                self.state = STATE_WAITING_UAV_SCOUT
                self.scout_wait_started_s = float(now_s)
                self.scout_wait_start_road_cells = int(self.road_cell_count)
                self.pending_dispatch = False
                self.reason = "holding_for_uav_scout"
                uav_state = str(self.uav_scout_status.get("state", "")).upper()
                uav_idle = uav_state in ("", "HOVER_STANDBY", "IDLE", "COMPLETED")
                if scout_req is None and target_xy is not None and (
                    uav_idle or self._should_issue_scout(target_xy, now_s, pose=pose)
                ):
                    repeat_near = (
                        self.last_scout_target_xy is not None
                        and self._distance(target_xy, self.last_scout_target_xy) < 6.0
                        and uav_state in ("HOVER_STANDBY", "IDLE", "COMPLETED")
                    )
                    scout_req = self._build_scout_request(
                        target_xy,
                        pose,
                        now_s,
                        "flank_sweep" if repeat_near else "corridor",
                        "frontier_hold_flank_sweep" if repeat_near else "frontier_hold_scout",
                    )
                return self._action(
                    cancel_goal=True,
                    state=STATE_WAITING_UAV_SCOUT,
                    reason=self.reason,
                    scout_request=scout_req,
                )

        if self.retry_at_s is not None:
            if float(now_s) < self.retry_at_s:
                return self._action(
                    state=STATE_NAVIGATING,
                    reason="retry_backoff",
                    scout_request=scout_req,
                )
            self.retry_at_s = None
            self.pending_dispatch = True
            self.reason = "retry_ready"

        if pose is not None and self.state == STATE_NAVIGATING:
            distance = self._distance((pose[0], pose[1]), self.goal_xy)
            if distance <= max(0.0, float(self.config.goal_tolerance_m)):
                self.arrived = True
                self.pending_dispatch = False
                self.retry_at_s = None
                self.state = STATE_ARRIVED
                self.reason = "goal_reached"
                if (
                    self.config.enable_uav_scout
                    and not self._standby_sent_for_arrival
                ):
                    self._standby_sent_for_arrival = True
                    scout_req = self._build_scout_request(
                        (pose[0], pose[1]), pose, now_s, "standby", "ugv_arrived_standby"
                    )
                return self._action(state=STATE_ARRIVED, scout_request=scout_req)

        if (
            not self.pending_dispatch
            and self.last_dispatched_goal_xy is not None
            and self._distance(self.goal_xy, self.last_dispatched_goal_xy)
            > max(0.0, float(self.config.goal_redispatch_dist_m))
        ):
            self.pending_dispatch = True
            self.reason = "goal_redispatch"

        if self.pending_dispatch:
            reason = self.reason
            if reason in ("goal_set_ready", ""):
                reason = "goal_dispatched"
            elif reason == "retry_ready":
                reason = "retry_dispatched"
            elif reason == "map_revision_recovery":
                reason = "map_revision_redispatch"
            send = self._dispatch(pose, now_s, reason)
            return self._action(send_goal_xyyaw=send, scout_request=scout_req)

        return self._action(state=STATE_NAVIGATING, scout_request=scout_req)

    def get_status(
        self,
        pose_xyyaw: Optional[_XYYAW] = None,
    ) -> Dict[str, Any]:
        """Return a JSON-safe telemetry dict for the current bridge state."""
        pose = self._coerce_pose(pose_xyyaw)
        if pose is None:
            pose = self.last_pose_xyyaw

        goal_dist_m: Optional[float] = None
        if pose is not None and self.goal_xy is not None:
            goal_dist_m = self._distance((pose[0], pose[1]), self.goal_xy)

        return {
            "state": self.state,
            "mode": self.mode,
            "goal_xy": list(self.goal_xy) if self.goal_xy is not None else None,
            "goal_dist_m": goal_dist_m,
            "start_xy": list(self.start_xy) if self.start_xy is not None else None,
            "retries": int(self.retries),
            "road_cell_count": int(self.road_cell_count),
            "map_revision": int(self.map_revision),
            "arrived": bool(self.arrived),
            "reason": self.reason,
            "backend": "move_base",
            # Extra fields are useful to telemetry and remain JSON-safe.
            "goal_description": self.goal_description,
            "pending_dispatch": bool(self.pending_dispatch),
            "stopped": bool(self.stopped),
            "static_map_loaded": bool(self.static_map_loaded),
            "map_frame": self.config.map_frame,
            "goal_tolerance_m": float(self.config.goal_tolerance_m),
            "total_known_cells": int(self.total_known_cells),
            "dispatch_count": int(self.dispatch_count),
            "last_status_code": self.last_status_code,
            "retry_at_s": self.retry_at_s,
            "enable_uav_scout": bool(self.config.enable_uav_scout),
            "scout_policy": str(self.config.scout_policy),
            "corridor_verified": bool(
                getattr(self.corridor_assessment, "corridor_verified", False)
                if self.corridor_assessment is not None
                else False
            ),
            "verified_streak": int(self.verified_streak),
            "scout_requests_sent": int(self.scout_requests_sent),
            "active_scout_mission_id": int(self.active_scout_mission_id),
            "last_scout_target_xy": (
                list(self.last_scout_target_xy)
                if self.last_scout_target_xy is not None
                else None
            ),
            "scout_wait_total_s": round(float(self.scout_wait_total_s), 2),
            "path_road_ratio": (
                round(float(getattr(self.corridor_assessment, "full_road_ratio", 0.0)), 4)
                if self.corridor_assessment is not None
                else None
            ),
            "path_unknown_ratio": (
                round(float(getattr(self.corridor_assessment, "full_unknown_ratio", 0.0)), 4)
                if self.corridor_assessment is not None
                else None
            ),
        }


def map_semantic_cell_to_cost(
    occ_val: int,
    lethal_threshold: int = 95,
    mark_lethal: bool = True,
    max_soft_cost: int = 220,
    unknown_cost_value: int = 140,
    traversable_scale: float = 1.8,
) -> int:
    """Mirror C++ ``SemanticCostmapLayer::mapSemanticCellToCost`` bit-for-bit.

    * unknown (``occ_val < 0``) -> ``255`` (``NO_INFORMATION`` sentinel) when
      ``unknown_cost_value < 0``, else clamped ``[0, 255]``;
    * lethal (``occ_val >= lethal_threshold``) -> ``254`` (``LETHAL_OBSTACLE``)
      when ``mark_lethal`` else ``soft_cap = clamp(max_soft_cost, 1, 252)``;
    * paved road / free (``occ_val <= 1``) -> ``0`` (``FREE_SPACE``);
    * otherwise ``clamp(lround(occ_val * traversable_scale), 0, soft_cap)``.
    """
    soft_cap = max(1, min(252, int(max_soft_cost)))
    occ = int(occ_val)
    if occ < 0:
        if int(unknown_cost_value) < 0:
            return 255
        return max(0, min(255, int(unknown_cost_value)))
    if occ >= int(lethal_threshold):
        return 254 if mark_lethal else soft_cap
    if occ <= 1:
        return 0

    scaled = float(occ) * float(traversable_scale)
    if not math.isfinite(scaled) or scaled <= 0.0:
        return 0
    if scaled >= float(soft_cap):
        return soft_cap
    return max(0, min(soft_cap, int(math.floor(scaled + 0.5))))