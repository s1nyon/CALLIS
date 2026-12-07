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
    scout_request_cooldown_s: float = 8.0
    scout_wait_timeout_s: float = 40.0
    scout_retarget_dist_m: float = 6.0
    resume_unknown_ratio: float = 0.22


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
        self.scout_wait_total_s: float = 0.0
        self.flank_sweep_pending: bool = False
        self._standby_sent_for_arrival: bool = False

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
    ) -> bool:
        if force or self.last_scout_target_xy is None:
            return True
        moved = self._distance(target_xy, self.last_scout_target_xy)
        if moved >= max(0.5, float(self.config.scout_retarget_dist_m)):
            return True
        uav_state = str(self.uav_scout_status.get("state", "")).upper()
        if uav_state == "WAIT_BRIDGE" and self.scout_requests_sent > 0:
            return False
        uav_idle = uav_state in ("", "HOVER_STANDBY", "IDLE", "COMPLETED")
        elapsed = float(now_s) - self.last_scout_request_s
        if uav_idle and elapsed >= max(1.0, float(self.config.scout_request_cooldown_s)):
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
        self.flank_sweep_pending = False
        self.last_scout_target_xy = None
        self.corridor_assessment = None
        self._standby_sent_for_arrival = False
        self.last_status_code = None

        if self._road_ready():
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

        # Demand-driven leapfrog scouting & frontier hold state machine
        if self.config.enable_uav_scout and self.corridor_assessment is not None:
            ca = self.corridor_assessment
            target_xy = getattr(ca, "scout_target_xy", None) or self._default_corridor_target(pose)
            needs_scout = bool(getattr(ca, "needs_scout", False))
            should_hold = bool(getattr(ca, "should_hold_ugv", False))
            horizon_unk = float(getattr(ca, "horizon_unknown_ratio", 0.0))
            horizon_road = float(getattr(ca, "horizon_road_ratio", 0.0))

            if self.flank_sweep_pending and target_xy is not None:
                self.flank_sweep_pending = False
                scout_req = self._build_scout_request(
                    target_xy, pose, now_s, "flank_sweep", "ugv_blocked_flank_sweep"
                )
            elif needs_scout and target_xy is not None and scout_req is None:
                if self._should_issue_scout(target_xy, now_s):
                    scout_req = self._build_scout_request(
                        target_xy,
                        pose,
                        now_s,
                        "corridor",
                        str(getattr(ca, "reason", "corridor_unknown_frontier")),
                    )

            if self.state == STATE_WAITING_UAV_SCOUT:
                if self.scout_wait_started_s is None:
                    self.scout_wait_started_s = float(now_s)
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
                cleared = (
                    horizon_unk <= float(self.config.resume_unknown_ratio)
                    or (not should_hold and horizon_road >= 0.25)
                )
                timed_out = wait_elapsed >= max(1.0, float(self.config.scout_wait_timeout_s))
                if cleared or uav_done or timed_out:
                    self.scout_wait_total_s += max(0.0, wait_elapsed)
                    self.scout_wait_started_s = None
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
            elif self.state == STATE_NAVIGATING and should_hold:
                self.state = STATE_WAITING_UAV_SCOUT
                self.scout_wait_started_s = float(now_s)
                self.pending_dispatch = False
                self.reason = "holding_for_uav_scout"
                if scout_req is None and target_xy is not None:
                    scout_req = self._build_scout_request(
                        target_xy, pose, now_s, "corridor", "frontier_hold_scout"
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