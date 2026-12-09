#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Corridor semantic blind-spot analyser + UAV scout waypoint planner.

Pure Python 3.8+ (NumPy only).  No ``rospy`` / ROS message imports live here so
the logic can be unit-tested and replayed offline.

This module implements the UGV side of a demand-driven leapfrog air-ground
collaboration (zero VLM):

1. :func:`analyze_corridor` walks the global path ahead of the UGV, samples the
   2.5D semantic grid (0 = Unknown, 1 = Road) and decides whether the UGV may
   keep rolling, must hold before a blind spot, and where the UAV should look.
2. :func:`plan_uav_scout_waypoints` turns that decision into a short list of
   camera-aware waypoints for a 30 deg forward-down payload: a standoff
   approach point, an overflight point past the blind spot, or a two-sided
   flank sweep when the road itself is blocked.

Frames / conventions
--------------------
* XY coordinates are metres in the semantic grid world frame (REP-103).
* ``yaw_rad`` is a ROS yaw (CCW about +Z, 0 along +X).
* ``world_to_grid(x, y) -> (gx, gy)``: ``gx`` selects the column (X), ``gy``
  selects the row (Y); masks are indexed ``[gy, gx]`` and shaped ``[H, W]``.
* Out-of-bounds samples are deliberately treated as *Unknown*: the map holds no
  evidence there, which is exactly what the scout flight is meant to resolve.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

__all__ = [
    "CorridorScoutConfig",
    "CorridorAssessment",
    "analyze_corridor",
    "plan_uav_scout_waypoints",
]

_EPS = 1e-9
#: How far past the near edge of an unknown cluster the UAV should aim, so the
#: camera looks at the *centre* of the blind spot rather than its first cell.
_SCOUT_CLUSTER_DEPTH_M = 4.0
#: Lateral tolerance used when deciding whether a UAV is already "facing" the
#: target along the corridor (heading is not available in this pure module).
_FACING_CONE_RAD = math.radians(60.0)
#: Extra overflight distance for the flank-sweep centre waypoint.
_FLANK_CENTER_PAST_M = 4.0


# ---------------------------------------------------------------------------
# Configuration / result containers
# ---------------------------------------------------------------------------
@dataclass
class CorridorScoutConfig:
    """Tunables for corridor assessment and scout waypoint generation."""

    sample_step_m: float = 0.5
    lookahead_m: float = 20.0
    unknown_trigger_ratio: float = 0.35
    hold_dist_to_unknown_m: float = 5.5
    hold_unknown_ratio: float = 0.40
    resume_unknown_ratio: float = 0.22
    safe_advance_margin_m: float = 3.0
    uav_cruise_alt_m: float = 7.0
    camera_standoff_m: float = 10.0  # 7m / tan(30deg) ~ 12m forward camera center
    overflight_past_m: float = 6.0
    flank_sweep_offset_m: float = 12.0
    min_retarget_dist_m: float = 6.0
    corridor_half_width_m: float = 1.6  # lateral sample check around path centerline
    verified_max_unknown_ratio: float = 0.04
    verified_max_unknown_run_m: float = 1.0
    verified_min_road_ratio: float = 0.20


@dataclass
class CorridorAssessment:
    """Result of :func:`analyze_corridor`."""

    horizon_unknown_ratio: float = 0.0
    full_unknown_ratio: float = 0.0
    horizon_road_ratio: float = 0.0
    full_road_ratio: float = 0.0
    dist_to_first_unknown_m: float = math.inf
    first_unknown_xy: Optional[tuple] = None
    safe_advance_xy: Optional[tuple] = None
    needs_scout: bool = False
    should_hold_ugv: bool = False
    scout_target_xy: Optional[tuple] = None
    sample_count: int = 0
    reason: str = ""
    max_unknown_run_m: float = 0.0
    goal_known: bool = False
    corridor_verified: bool = False


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------
def _as_point(point) -> tuple:
    """Coerce ``point`` to a plain ``(x, y)`` float tuple."""
    return (float(point[0]), float(point[1]))


def _finite(point) -> bool:
    return math.isfinite(point[0]) and math.isfinite(point[1])


def _dist(a, b) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _unit(vec, fallback=None) -> Optional[tuple]:
    """Normalise ``vec``; return ``fallback`` (or ``None``) when degenerate."""
    norm = math.hypot(float(vec[0]), float(vec[1]))
    if norm <= _EPS or not math.isfinite(norm):
        return fallback
    return (float(vec[0]) / norm, float(vec[1]) / norm)


def _angle_between(a, b) -> float:
    """Unsigned angle between two vectors; 0.0 for degenerate input."""
    ua = _unit(a)
    ub = _unit(b)
    if ua is None or ub is None:
        return 0.0
    dot = max(-1.0, min(1.0, ua[0] * ub[0] + ua[1] * ub[1]))
    return math.acos(dot)


def _yaw_to(a, b) -> float:
    """Yaw looking from point ``a`` towards point ``b``."""
    return math.atan2(float(b[1]) - float(a[1]), float(b[0]) - float(a[0]))


def _point_at_distance(points, s: float) -> tuple:
    """Point at arc length ``s`` along a polyline (clamped to both ends)."""
    if not points:
        return (0.0, 0.0)
    if s <= _EPS or len(points) == 1:
        return points[0]
    travelled = 0.0
    for i in range(len(points) - 1):
        a, b = points[i], points[i + 1]
        seg = _dist(a, b)
        if seg <= _EPS:
            continue
        if travelled + seg >= s - _EPS:
            t = max(0.0, min(1.0, (s - travelled) / seg))
            return (
                a[0] + t * (b[0] - a[0]),
                a[1] + t * (b[1] - a[1]),
            )
        travelled += seg
    return points[-1]


def _tangent(points, index: int) -> tuple:
    """Local unit tangent of the sampled polyline at ``index``."""
    if len(points) < 2:
        return (1.0, 0.0)
    a = points[max(0, index - 1)]
    b = points[min(len(points) - 1, index + 1)]
    return _unit((b[0] - a[0], b[1] - a[1]), (1.0, 0.0))


# ---------------------------------------------------------------------------
# Path construction / resampling
# ---------------------------------------------------------------------------
def _clean_path(global_path_xy) -> list:
    """Keep only finite ``(x, y)`` points from an arbitrary path container."""
    cleaned = []
    if global_path_xy is None:
        return cleaned
    try:
        raw = list(global_path_xy)
    except TypeError:
        return cleaned
    for point in raw:
        try:
            if len(point) < 2:
                continue
            x = float(point[0])
            y = float(point[1])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            cleaned.append((x, y))
    return cleaned


def _project_onto_polyline(points, query):
    """Closest point on ``points`` to ``query``.

    Returns ``(distance, segment_index, t, projected_xy)`` or ``None``.
    """
    best = None
    for i in range(len(points) - 1):
        a, b = points[i], points[i + 1]
        abx = b[0] - a[0]
        aby = b[1] - a[1]
        denom = abx * abx + aby * aby
        if denom <= _EPS:
            t = 0.0
        else:
            t = ((query[0] - a[0]) * abx + (query[1] - a[1]) * aby) / denom
            t = max(0.0, min(1.0, t))
        px = a[0] + t * abx
        py = a[1] + t * aby
        d = _dist(query, (px, py))
        if best is None or d < best[0]:
            best = (d, i, t, (px, py))
    return best


def _build_path(ugv, goal, global_path_xy) -> list:
    """Remaining path from ``ugv`` to the end of the global path (or goal)."""
    pts = _clean_path(global_path_xy)
    if len(pts) >= 2:
        best = _project_onto_polyline(pts, ugv)
        if best is not None:
            _, seg_idx, _t, projected = best
            path = [ugv]
            if _dist(ugv, projected) > 1e-6:
                path.append(projected)
            path.extend(pts[seg_idx + 1:])
            if len(path) >= 2:
                return path
    if _dist(ugv, goal) <= _EPS:
        return [ugv]
    return [ugv, goal]


def _resample(points, step_m: float) -> tuple:
    """Resample a polyline every ``step_m`` along arc length.

    Returns ``(samples, arc_lengths)``; the final vertex is always included.
    """
    pts = []
    for point in points:
        if not pts or _dist(point, pts[-1]) > 1e-9:
            pts.append((float(point[0]), float(point[1])))
    if not pts:
        return [], []
    if len(pts) == 1:
        return [pts[0]], [0.0]

    segments = [_dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    total = sum(segments)
    if total <= _EPS:
        return [pts[0]], [0.0]

    step = max(float(step_m), 1e-3)
    samples = []
    distances = []
    s = 0.0
    while s < total - _EPS:
        samples.append(_point_at_distance(pts, s))
        distances.append(s)
        s += step
    samples.append(pts[-1])
    distances.append(total)
    return samples, distances


# ---------------------------------------------------------------------------
# Grid sampling
# ---------------------------------------------------------------------------
def _cell_sample(grid, x: float, y: float) -> tuple:
    """Classify a world point as ``(is_unknown, is_road, is_lethal)``.

    Out-of-bounds points are reported as unknown.  A cell is *road* only when
    it is in bounds, labelled 1 and not lethal.
    """
    if grid is None:
        return True, False, False
    try:
        gx, gy = grid.world_to_grid(float(x), float(y))
        gx = int(gx)
        gy = int(gy)
        if not bool(grid.in_bounds(gx, gy)):
            return True, False, False
        semantic = int(grid.semantic_id[gy, gx])
        unknown = bool(grid.unknown_mask[gy, gx]) or semantic == 0
        lethal = bool(grid.lethal_mask[gy, gx])
        road = semantic == 1 and not lethal
        return unknown, road, lethal
    except (IndexError, TypeError, ValueError, AttributeError):
        # A malformed / partially built grid must never let the UGV roll blind.
        return True, False, False


def _laterally_lethal(grid, point, tangent, half_width: float) -> bool:
    """True when a lethal cell sits within ``half_width`` of the centerline."""
    if grid is None or half_width <= 0.0:
        return False
    nx, ny = -tangent[1], tangent[0]
    for frac in (-1.0, -0.5, 0.0, 0.5, 1.0):
        offset = frac * half_width
        _unknown, _road, lethal = _cell_sample(
            grid, point[0] + nx * offset, point[1] + ny * offset
        )
        if lethal:
            return True
    return False


# ---------------------------------------------------------------------------
# Corridor assessment
# ---------------------------------------------------------------------------
def analyze_corridor(
    grid,
    ugv_xy: Sequence[float],
    goal_xy: Sequence[float],
    global_path_xy=None,
    cfg: Optional[CorridorScoutConfig] = None,
) -> CorridorAssessment:
    """Assess the semantic corridor ahead of the UGV and pick a scout target.

    Parameters
    ----------
    grid:
        Anything exposing ``width``, ``height``, ``resolution_m``, ``origin_x``,
        ``origin_y``, ``semantic_id`` ``[H, W]`` (uint8, 0=Unknown, 1=Road),
        ``unknown_mask`` ``[H, W]``, ``lethal_mask`` ``[H, W]``,
        ``world_to_grid(x, y)`` and ``in_bounds(gx, gy)``.  ``None`` means no
        map at all and is handled as a fully unknown corridor.
    ugv_xy, goal_xy:
        World-frame XY tuples in metres.
    global_path_xy:
        Optional path polyline.  When it holds at least two finite points the
        UGV position is projected onto it and only the remaining part is used.
    cfg:
        Optional :class:`CorridorScoutConfig` override.
    """
    cfg = cfg or CorridorScoutConfig()
    ugv = _as_point(ugv_xy)
    goal = _as_point(goal_xy)
    if not _finite(ugv):
        ugv = (0.0, 0.0)
    if not _finite(goal):
        goal = ugv

    path = _build_path(ugv, goal, global_path_xy)
    samples, distances = _resample(path, cfg.sample_step_m)
    if not samples:
        samples, distances = [ugv], [0.0]
    sample_count = len(samples)

    statuses = [_cell_sample(grid, p[0], p[1]) for p in samples]
    unknown = [status[0] for status in statuses]
    road = [status[1] for status in statuses]
    lethal = [status[2] for status in statuses]

    # --- No map at all: whole corridor is blind by definition. ------------
    if grid is None:
        d_goal = _dist(ugv, goal)
        if d_goal <= _EPS:
            first_xy = goal
        else:
            ux = (goal[0] - ugv[0]) / d_goal
            uy = (goal[1] - ugv[1]) / d_goal
            travel = min(10.0, d_goal)
            first_xy = (ugv[0] + ux * travel, ugv[1] + uy * travel)
        return CorridorAssessment(
            horizon_unknown_ratio=1.0,
            full_unknown_ratio=1.0,
            horizon_road_ratio=0.0,
            full_road_ratio=0.0,
            dist_to_first_unknown_m=0.0,
            first_unknown_xy=first_xy,
            safe_advance_xy=None,
            needs_scout=True,
            should_hold_ugv=True,
            scout_target_xy=first_xy,
            sample_count=sample_count,
            reason=(
                "no semantic grid: corridor treated as 100% unknown; "
                "hold UGV and launch scout immediately"
            ),
            max_unknown_run_m=float(distances[-1]) if distances else 0.0,
            goal_known=False,
            corridor_verified=False,
        )

    full_unknown_ratio = sum(unknown) / float(sample_count)
    full_road_ratio = sum(road) / float(sample_count)

    horizon_idx = [
        i for i, s in enumerate(distances) if s <= cfg.lookahead_m + 1e-9
    ]
    if not horizon_idx:
        horizon_idx = list(range(sample_count))
    horizon_unknown_ratio = (
        sum(unknown[i] for i in horizon_idx) / float(len(horizon_idx))
    )
    horizon_road_ratio = (
        sum(road[i] for i in horizon_idx) / float(len(horizon_idx))
    )

    # Find first *real* unknown frontier (at least 2 contiguous unknown samples
    # = ~1.0 m) so isolated 1-cell LiDAR holes or a shadow speck under the UGV's
    # own chassis do not trigger false 0 m frontier holds.
    min_run = 2 if sample_count >= 2 else 1
    first_idx = None
    run_len = 0
    for i, flag in enumerate(unknown):
        if flag:
            run_len += 1
            if run_len >= min_run:
                first_idx = i - run_len + 1
                break
        else:
            run_len = 0
    if first_idx is None:
        # Fallback if only the final single sample at the goal is unknown.
        if sample_count > 0 and unknown[-1]:
            first_idx = sample_count - 1
    if first_idx is None:
        dist_to_first_unknown = math.inf
        first_unknown_xy = None
    else:
        dist_to_first_unknown = float(distances[first_idx])
        first_unknown_xy = (float(samples[first_idx][0]), float(samples[first_idx][1]))

    # --- Safe advance: stop short of the blind spot with a margin. --------
    safe_advance_xy = None
    if (
        first_idx is not None
        and dist_to_first_unknown > cfg.safe_advance_margin_m + 1e-9
    ):
        limit = dist_to_first_unknown - cfg.safe_advance_margin_m
        candidates = [
            i
            for i in range(sample_count)
            if distances[i] <= limit + 1e-9 and not unknown[i] and not lethal[i]
        ]
        candidates.sort(key=lambda i: distances[i])
        if candidates:
            clearance_ok = [
                i
                for i in candidates
                if not _laterally_lethal(
                    grid,
                    samples[i],
                    _tangent(samples, i),
                    cfg.corridor_half_width_m,
                )
            ]
            chosen = clearance_ok[-1] if clearance_ok else candidates[-1]
            safe_advance_xy = (float(samples[chosen][0]), float(samples[chosen][1]))

    # --- Scout target: go ~4 m deeper than the near edge of the cluster. --
    scout_target_xy = None
    if first_idx is not None:
        target_s = min(
            dist_to_first_unknown + _SCOUT_CLUSTER_DEPTH_M, distances[-1]
        )
        target = _point_at_distance(path, target_s)
        # Never send the UAV beyond the goal the UGV is trying to reach.
        if _dist(ugv, target) > _dist(ugv, goal) + 1e-9:
            target = goal
        scout_target_xy = (float(target[0]), float(target[1]))

    needs_scout = bool(
        horizon_unknown_ratio >= cfg.unknown_trigger_ratio
        or (
            first_unknown_xy is not None
            and dist_to_first_unknown <= cfg.lookahead_m * 0.75
        )
    )
    should_hold_ugv = bool(
        (
            dist_to_first_unknown <= cfg.hold_dist_to_unknown_m
            and horizon_unknown_ratio >= cfg.hold_unknown_ratio
        )
        or (horizon_road_ratio < 0.05 and horizon_unknown_ratio >= 0.70)
    )

    # Compute longest contiguous unknown gap along the full corridor so
    # sequential Scout-then-Execute verifies true end-to-end connectivity while
    # ignoring isolated 1-cell LiDAR pinholes.
    max_run_samples = 0
    cur_run = 0
    for flag in unknown:
        if flag:
            cur_run += 1
            if cur_run > max_run_samples:
                max_run_samples = cur_run
        else:
            cur_run = 0
    max_unknown_run_m = float(max_run_samples) * float(cfg.sample_step_m)
    lethal_ratio = sum(lethal) / float(sample_count)
    goal_known = bool(sample_count > 0 and (not unknown[-1]) and (not lethal[-1]))
    corridor_verified = bool(
        goal_known
        and full_unknown_ratio <= float(cfg.verified_max_unknown_ratio)
        and max_unknown_run_m <= float(cfg.verified_max_unknown_run_m) + 1e-9
        and lethal_ratio <= 0.02
        and (
            full_road_ratio >= float(cfg.verified_min_road_ratio)
            or (lethal_ratio == 0.0 and full_unknown_ratio == 0.0)
        )
    )

    if first_unknown_xy is None:
        frontier_txt = "no unknown ahead"
    else:
        frontier_txt = "first unknown {:.1f} m at ({:.1f}, {:.1f})".format(
            dist_to_first_unknown, first_unknown_xy[0], first_unknown_xy[1]
        )
    safe_txt = (
        "safe advance ({:.1f}, {:.1f})".format(safe_advance_xy[0], safe_advance_xy[1])
        if safe_advance_xy is not None
        else "no safe advance point"
    )
    reason = (
        "horizon unknown={:.2f} road={:.2f}; full unknown={:.2f} road={:.2f} "
        "max_gap={:.1f}m; {}; {}; scout={}; hold={}; verified={}".format(
            horizon_unknown_ratio,
            horizon_road_ratio,
            full_unknown_ratio,
            full_road_ratio,
            max_unknown_run_m,
            frontier_txt,
            safe_txt,
            "yes" if needs_scout else "no",
            "yes" if should_hold_ugv else "no",
            "yes" if corridor_verified else "no",
        )
    )

    return CorridorAssessment(
        horizon_unknown_ratio=float(horizon_unknown_ratio),
        full_unknown_ratio=float(full_unknown_ratio),
        horizon_road_ratio=float(horizon_road_ratio),
        full_road_ratio=float(full_road_ratio),
        dist_to_first_unknown_m=float(dist_to_first_unknown),
        first_unknown_xy=first_unknown_xy,
        safe_advance_xy=safe_advance_xy,
        needs_scout=needs_scout,
        should_hold_ugv=should_hold_ugv,
        scout_target_xy=scout_target_xy,
        sample_count=int(sample_count),
        reason=reason,
        max_unknown_run_m=float(max_unknown_run_m),
        goal_known=bool(goal_known),
        corridor_verified=bool(corridor_verified),
    )


# ---------------------------------------------------------------------------
# UAV scout waypoints
# ---------------------------------------------------------------------------
def plan_uav_scout_waypoints(
    uav_xy: Sequence[float],
    ugv_xy: Sequence[float],
    target_xy: Sequence[float],
    goal_xy: Optional[Sequence[float]] = None,
    mode: str = "corridor",
    cfg: Optional[CorridorScoutConfig] = None,
) -> list:
    """Plan camera-aware scout waypoints as ``(x, y, z, yaw_rad)`` tuples.

    Modes
    -----
    ``corridor``
        Standoff approach point (camera sees the blind spot from 10 m back)
        followed by an overflight past the target along the next direction.
        The approach is skipped when the UAV is already right in front of the
        target and flying back would be a >4 m detour.
    ``flank_sweep``
        Left / right flank points 12 m abeam of the target (camera looking in),
        nearest flank first, then a centre overflight.  Used when the UGV road
        is blocked / the mission aborted.
    ``standby``
        Single hover point above the UGV, yaw towards the goal.
    """
    cfg = cfg or CorridorScoutConfig()
    uav = _as_point(uav_xy)
    ugv = _as_point(ugv_xy)
    target = _as_point(target_xy)
    goal = _as_point(goal_xy) if goal_xy is not None else None
    if goal is not None and not _finite(goal):
        goal = None
    z = float(cfg.uav_cruise_alt_m)
    mode_key = str(mode or "corridor").strip().lower()

    # Corridor direction: UGV -> target, then target -> goal, then +X.
    u_dir = _unit((target[0] - ugv[0], target[1] - ugv[1]))
    if u_dir is None and goal is not None:
        u_dir = _unit((goal[0] - target[0], goal[1] - target[1]))
    if u_dir is None:
        u_dir = (1.0, 0.0)

    g_dir = u_dir
    if goal is not None and _dist(target, goal) > 2.0:
        maybe = _unit((goal[0] - target[0], goal[1] - target[1]))
        if maybe is not None:
            g_dir = maybe

    if mode_key == "standby":
        yaw = 0.0
        if goal is not None and _dist(ugv, goal) > _EPS:
            yaw = _yaw_to(ugv, goal)
        return [(float(ugv[0]), float(ugv[1]), z, float(yaw))]

    if mode_key == "overwatch":
        yaw = _yaw_to(target, ugv) if _dist(target, ugv) > _EPS else 0.0
        return [(float(target[0]), float(target[1]), z, float(yaw))]

    standoff = max(0.0, float(cfg.camera_standoff_m))
    overflight = max(0.0, float(cfg.overflight_past_m))

    if mode_key in ("flank_sweep", "flank", "sweep"):
        n_dir = (-u_dir[1], u_dir[0])
        offset = float(cfg.flank_sweep_offset_m)
        left = (target[0] + offset * n_dir[0], target[1] + offset * n_dir[1])
        right = (target[0] - offset * n_dir[0], target[1] - offset * n_dir[1])
        center = (
            target[0] + _FLANK_CENTER_PAST_M * g_dir[0],
            target[1] + _FLANK_CENTER_PAST_M * g_dir[1],
        )
        yaw_left = _yaw_to(left, target)
        yaw_right = _yaw_to(right, target)
        yaw_center = math.atan2(g_dir[1], g_dir[0])
        # Nearest flank first: a clean S-sweep with no doubling back.
        if _dist(uav, left) <= _dist(uav, right):
            return [
                (float(left[0]), float(left[1]), z, float(yaw_left)),
                (float(right[0]), float(right[1]), z, float(yaw_right)),
                (float(center[0]), float(center[1]), z, float(yaw_center)),
            ]
        return [
            (float(right[0]), float(right[1]), z, float(yaw_right)),
            (float(left[0]), float(left[1]), z, float(yaw_left)),
            (float(center[0]), float(center[1]), z, float(yaw_center)),
        ]

    # Default / unknown mode: corridor behaviour.
    approach = (
        target[0] - standoff * u_dir[0],
        target[1] - standoff * u_dir[1],
    )
    overflight_xy = (
        target[0] + overflight * g_dir[0],
        target[1] + overflight * g_dir[1],
    )
    approach_yaw = _yaw_to(approach, target)
    overflight_yaw = math.atan2(g_dir[1], g_dir[0])

    d_uav_target = _dist(uav, target)
    # How far the UAV already sits *ahead* of the standoff point along the
    # corridor: flying to ``approach`` would give up that much progress.
    backtrack_m = (
        (uav[0] - approach[0]) * u_dir[0] + (uav[1] - approach[1]) * u_dir[1]
    )
    low = float(cfg.min_retarget_dist_m)
    high = low + standoff
    # Heading is unknown here, so "facing it" is approximated by the UAV being
    # out ahead on the UGV -> target bearing (within 60 deg).
    facing = (
        _angle_between(
            (uav[0] - ugv[0], uav[1] - ugv[1]),
            (target[0] - ugv[0], target[1] - ugv[1]),
        )
        <= _FACING_CONE_RAD
    )

    skip_approach = bool(
        backtrack_m > 3.0
        and d_uav_target <= high
        and facing
    )

    waypoints = []
    if not skip_approach:
        waypoints.append(
            (float(approach[0]), float(approach[1]), z, float(approach_yaw))
        )
    # Never emit a single zero-distance no-op waypoint that the UAV is already
    # hovering on top of (which would finish in 0.1 s without mapping new area).
    if not waypoints and _dist(uav, overflight_xy) <= 3.5:
        if goal is not None and _dist(uav, goal) > 4.0:
            advance = min(_dist(uav, goal), max(overflight + 10.0, 14.0))
            step_dir = _unit((goal[0] - uav[0], goal[1] - uav[1]), g_dir)
            overflight_xy = (
                uav[0] + advance * step_dir[0],
                uav[1] + advance * step_dir[1],
            )
            overflight_yaw = math.atan2(step_dir[1], step_dir[0])
        else:
            n_dir = (-g_dir[1], g_dir[0])
            overflight_xy = (
                target[0] + float(cfg.flank_sweep_offset_m) * n_dir[0],
                target[1] + float(cfg.flank_sweep_offset_m) * n_dir[1],
            )
            overflight_yaw = _yaw_to(overflight_xy, target)
    waypoints.append(
        (float(overflight_xy[0]), float(overflight_xy[1]), z, float(overflight_yaw))
    )
    return waypoints