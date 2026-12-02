"""Sample smooth, closed UAV waypoint routes from ordered road segments.

The module is intentionally dependency-free (standard library only) and uses
duck typing for segments, so it can be imported by graph/route-order code
without creating circular imports.  A segment only needs a
``points_xy_m`` sequence of ``(x, y)`` world-metre pairs and an
``is_deadhead`` boolean.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

Point = Tuple[float, float]

_MIN_GAP_M = 1e-3


def unwrap_yaw_deg(prev_yaw_deg: float, target_yaw_deg: float) -> float:
    """Return *target_yaw_deg* shifted by multiples of 360 deg.

    The result is the representation of *target* that is closest to
    *prev_yaw_deg*, so ``abs(result - prev_yaw_deg) <= 180.0`` always holds.
    """
    prev = float(prev_yaw_deg)
    yaw = prev + math.fmod(float(target_yaw_deg) - prev, 360.0)
    if yaw - prev > 180.0:
        yaw -= 360.0
    elif yaw - prev < -180.0:
        yaw += 360.0
    return yaw


def _distance(a: Point, b: Point) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _heading_deg(a: Point, b: Point) -> float:
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def _heading_change_deg(a_deg: float, b_deg: float) -> float:
    """Smallest absolute difference between two headings, in [0, 180]."""
    return abs((a_deg - b_deg + 180.0) % 360.0 - 180.0)


def _positive_zero(value: float) -> float:
    """Normalise ``-0.0`` to ``0.0`` so exported JSON stays tidy."""
    return 0.0 if value == 0.0 else value


def _world_path(segments: Sequence[Any], takeoff: Point) -> List[Point]:
    """Concatenate every segment after *takeoff* and close the loop."""
    path: List[Point] = [takeoff]
    for segment in segments:
        points = getattr(segment, "points_xy_m", None) or ()
        for point in points:
            candidate = (float(point[0]), float(point[1]))
            if _distance(candidate, path[-1]) > 1e-9:
                path.append(candidate)

    if _distance(takeoff, path[-1]) > 1e-9:
        path.append(takeoff)
    else:
        path[-1] = takeoff
    return path


def _filter_path(path: Sequence[Point], min_leg_m: float) -> List[Point]:
    """Thin the path while preserving the exact start and exact end."""
    if len(path) <= 1:
        return list(path)

    threshold = max(float(min_leg_m), _MIN_GAP_M)
    kept: List[Point] = [path[0]]
    for point in path[1:-1]:
        if _distance(point, kept[-1]) > threshold:
            kept.append(point)

    end = path[-1]
    if _distance(end, kept[-1]) <= _MIN_GAP_M:
        kept[-1] = end
    else:
        kept.append(end)

    # Snapping the final point can leave a near-duplicate interior point.
    pruned: List[Point] = [kept[0]]
    for point in kept[1:-1]:
        if _distance(point, pruned[-1]) > _MIN_GAP_M:
            pruned.append(point)
    pruned.append(kept[-1])
    while len(pruned) > 2 and _distance(pruned[-2], pruned[-1]) <= _MIN_GAP_M:
        pruned.pop(-2)
    if len(pruned) == 2 and _distance(pruned[0], pruned[1]) <= _MIN_GAP_M:
        pruned = [pruned[0]]
    return pruned


def _build_route_sequence(
    points: Sequence[Point],
    turn_lead_in_m: float,
    turn_angle_threshold_deg: float,
) -> Tuple[List[Point], List[bool], List[bool]]:
    """Insert alignment lead-ins and flag corners / lead-in waypoints.

    The returned flags are indexed by waypoint: ``corner_flags[i]`` marks a
    waypoint where the outgoing leg starts a substantial turn, and
    ``lead_in_flags[i]`` marks an inserted alignment waypoint.
    """
    lead_in = max(float(turn_lead_in_m), 0.0)
    headings = [_heading_deg(a, b) for a, b in zip(points, points[1:])]
    lengths = [_distance(a, b) for a, b in zip(points, points[1:])]

    sequence: List[Point] = [points[0]]
    is_lead_in: List[bool] = [False]
    is_corner: List[bool] = [False]

    for index, length in enumerate(lengths):
        corner_index = len(sequence) - 1  # points[index] was appended last
        turned = (
            index > 0
            and _heading_change_deg(headings[index], headings[index - 1])
            > float(turn_angle_threshold_deg)
        )
        is_corner[corner_index] = turned

        if turned and lead_in > 0.0 and length > 3.0 * lead_in:
            ratio = lead_in / length
            start, end = points[index], points[index + 1]
            sequence.append(
                (
                    start[0] + ratio * (end[0] - start[0]),
                    start[1] + ratio * (end[1] - start[1]),
                )
            )
            is_lead_in.append(True)
            is_corner.append(False)

        sequence.append(points[index + 1])
        is_lead_in.append(False)
        is_corner.append(False)

    return sequence, is_lead_in, is_corner


def _route_yaws_deg(
    points: Sequence[Point], takeoff_yaw_deg: float
) -> List[float]:
    """Assign each waypoint the heading of its incoming leg, unwrapped from 0."""
    yaws = [0.0]
    for index in range(1, len(points)):
        relative = _heading_deg(points[index - 1], points[index]) - float(
            takeoff_yaw_deg
        )
        yaws.append(unwrap_yaw_deg(yaws[-1], relative))

    rounded = [round(yaw, 3) for yaw in yaws]
    rounded[0] = 0.0
    for index in range(1, len(rounded)):
        # Guard against a 180-deg boundary becoming 180.001 after rounding.
        while rounded[index] - rounded[index - 1] > 180.0:
            rounded[index] -= 360.0
        while rounded[index] - rounded[index - 1] < -180.0:
            rounded[index] += 360.0
        rounded[index] = _positive_zero(rounded[index])
    return rounded


def _segment_lengths(segments: Sequence[Any]) -> Tuple[float, float]:
    """Return ``(total_length, deadhead_length)`` for the raw input segments."""
    total = 0.0
    deadhead = 0.0
    for segment in segments:
        points = [
            (float(point[0]), float(point[1]))
            for point in (getattr(segment, "points_xy_m", None) or ())
        ]
        length = sum(_distance(a, b) for a, b in zip(points, points[1:]))
        total += length
        if bool(getattr(segment, "is_deadhead", False)):
            deadhead += length
    return total, deadhead


def sample_network_waypoints(
    segments: Sequence[Any],
    takeoff_xy_m: Tuple[float, float] = (3.0, 0.0),
    takeoff_yaw_deg: float = 0.0,
    min_leg_m: float = 1.5,
    turn_lead_in_m: float = 2.5,
    turn_angle_threshold_deg: float = 30.0,
    corner_settle_s: float = 1.5,
    straight_settle_s: float = 0.0,
    speed_mps: float = 1.5,
) -> Tuple[List[Dict[str, float]], List[float], Dict[str, Any]]:
    """Build a closed route from ordered coverage segments.

    Waypoint 0 is the exact takeoff point with yaw ``0.0``; the final waypoint
    is the exact takeoff point with the unwrapped closing-leg heading.  Yaw is
    the heading of the leg *arriving* at each waypoint, so a corner keeps the
    incoming heading and the inserted 2.5 m alignment waypoint introduces the
    new road heading while the UAV is already moving down the road.

    Returns ``(waypoints, waypoint_settle_seconds, metrics)``.  Waypoint
    coordinates are takeoff-relative and rounded to 6 decimals; the returned
    ``expected_length_m`` is the exact sum of hypot over those rounded values.
    """
    takeoff = (float(takeoff_xy_m[0]), float(takeoff_xy_m[1]))
    segment_list = list(segments or ())

    path = _world_path(segment_list, takeoff)
    points = _filter_path(path, min_leg_m)
    sequence, lead_in_flags, corner_flags = _build_route_sequence(
        points, turn_lead_in_m, turn_angle_threshold_deg
    )
    yaws = _route_yaws_deg(sequence, takeoff_yaw_deg)

    waypoints: List[Dict[str, float]] = []
    for index, (x_m, y_m) in enumerate(sequence):
        dx = x_m - takeoff[0]
        dy = y_m - takeoff[1]
        if index == 0 or index == len(sequence) - 1:
            dx = 0.0
            dy = 0.0
        waypoints.append(
            {
                "x_m": _positive_zero(round(dx, 6)),
                "y_m": _positive_zero(round(dy, 6)),
                "yaw_deg": yaws[index],
            }
        )

    settles: List[float] = []
    for index in range(max(len(waypoints) - 1, 0)):
        if corner_flags[index]:
            settle = corner_settle_s
        elif lead_in_flags[index]:
            settle = straight_settle_s
        else:
            settle = 0.0
        settles.append(round(float(settle), 3))

    leg_distances = [
        math.hypot(b["x_m"] - a["x_m"], b["y_m"] - a["y_m"])
        for a, b in zip(waypoints, waypoints[1:])
    ]
    expected_length_m = sum(leg_distances)

    speed = float(speed_mps)
    if speed <= 0.0:
        raise ValueError("speed_mps must be positive")
    leg_durations_s = [
        max(6, int(math.ceil(1.5 * distance / speed)))
        for distance in leg_distances
    ]
    route_execution_s = round(
        float(sum(leg_durations_s)) + float(sum(settles)), 3
    )

    raw_length_m, deadhead_length_m = _segment_lengths(segment_list)
    metrics: Dict[str, Any] = {
        "waypoint_count": len(waypoints),
        "leg_count": len(leg_distances),
        "segment_count": len(segment_list),
        "corner_count": sum(1 for flag in corner_flags if flag),
        "lead_in_count": sum(1 for flag in lead_in_flags if flag),
        "expected_length_m": expected_length_m,
        "raw_segment_length_m": round(raw_length_m, 6),
        "deadhead_length_m": round(deadhead_length_m, 6),
        "coverage_length_m": round(raw_length_m - deadhead_length_m, 6),
        "settle_total_s": round(float(sum(settles)), 3),
        "route_execution_s": route_execution_s,
        "mission_s": route_execution_s,
        "estimated_flight": {
            "route_execution_s": route_execution_s,
            # Takeoff hover is added by the exporter, which owns that setting.
            "mission_s": route_execution_s,
            "leg_durations_s": leg_durations_s,
        },
    }
    return waypoints, settles, metrics