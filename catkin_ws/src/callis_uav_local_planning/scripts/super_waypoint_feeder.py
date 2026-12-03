#!/usr/bin/env python3
"""Feed survey_route JSON waypoints sequentially to SUPER (/callis/super/goal)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple


def load_route_waypoints(
    route_path: Path,
    default_altitude_m: float = 7.0,
    origin_xy: Tuple[float, float] = (0.0, 0.0),
) -> List[Tuple[float, float, float, float]]:
    """Parse a survey route JSON into ``[(x, y, z, yaw_rad), ...]`` in ``callis_map``."""
    data = json.loads(Path(route_path).read_text(encoding="utf-8"))
    alt = float(data.get("altitude_m", default_altitude_m))
    coords_hint = str(data.get("coordinates", "")).lower()
    is_relative = "offset" in coords_hint or "takeoff" in coords_hint
    ox, oy = (float(origin_xy[0]), float(origin_xy[1])) if is_relative else (0.0, 0.0)

    waypoints: List[Tuple[float, float, float, float]] = []
    for wp in data.get("waypoints", []):
        if "x_m" in wp and "y_m" in wp:
            x = ox + float(wp["x_m"])
            y = oy + float(wp["y_m"])
            z = float(wp.get("z_m", alt))
        else:
            x = ox + float(wp["x"])
            y = oy + float(wp["y"])
            z = float(wp.get("z", alt))
        if "yaw_rad" in wp:
            yaw = float(wp["yaw_rad"])
        elif "yaw_deg" in wp:
            yaw = math.radians(float(wp["yaw_deg"]))
        else:
            yaw = 0.0
        waypoints.append((x, y, z, yaw))
    return waypoints


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--route", required=True, type=Path, help="Survey route JSON path")
    p.add_argument("--altitude", type=float, default=7.0, help="Fallback cruise altitude (m)")
    p.add_argument("--reach-radius", type=float, default=2.2, help="Waypoint arrival radius (m)")
    p.add_argument("--goal-timeout", type=float, default=90.0, help="Per-waypoint timeout (s)")
    p.add_argument("--resend-interval", type=float, default=3.5, help="Goal republish period (s)")
    p.add_argument("--no-land", action="store_true", help="Do not trigger landing after final waypoint (handoff to active_recon)")
    p.add_argument("--map-frame", default="callis_map")
    p.add_argument("--goal-topic", default="/callis/super/goal")
    p.add_argument("--odom-topic", default="/callis/super/odom")
    p.add_argument("--bridge-state-topic", default="/callis/super/bridge_state")
    p.add_argument("--land-topic", default="/callis/super/land_trigger")
    return p


def main() -> int:
    args = build_parser().parse_args()
    import rospy
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry
    from std_msgs.msg import Bool, String

    rospy.init_node("callis_super_waypoint_feeder", anonymous=False)
    lock = threading.Lock()
    state: Dict[str, Any] = {
        "ready": False,
        "odom_xyz": None,
        "origin_xy": None,
    }

    def on_bridge_state(msg: String) -> None:
        try:
            payload = json.loads(msg.data)
            ready = bool(payload.get("ready_for_goals", False))
        except Exception:
            ready = msg.data.strip().upper() in ("HOVER_READY", "TRACKING_SUPER", "READY")
        with lock:
            state["ready"] = ready

    def on_odom(msg: Odometry) -> None:
        p = msg.pose.pose.position
        xyz = (float(p.x), float(p.y), float(p.z))
        with lock:
            state["odom_xyz"] = xyz
            if state["origin_xy"] is None:
                state["origin_xy"] = (xyz[0], xyz[1])

    goal_pub = rospy.Publisher(args.goal_topic, PoseStamped, queue_size=10)
    land_pub = rospy.Publisher(args.land_topic, Bool, queue_size=1, latch=True)
    rospy.Subscriber(args.bridge_state_topic, String, on_bridge_state, queue_size=10)
    rospy.Subscriber(args.odom_topic, Odometry, on_odom, queue_size=10, tcp_nodelay=True)

    # Wait for SUPER bridge ready
    while not rospy.is_shutdown():
        with lock:
            ready = state["ready"] and state["odom_xyz"] is not None
            origin_xy = state["origin_xy"] or (0.0, 0.0)
        if ready:
            break
        time.sleep(0.2)

    if rospy.is_shutdown():
        return 1

    waypoints = load_route_waypoints(args.route, default_altitude_m=args.altitude, origin_xy=origin_xy)
    for idx, (gx, gy, gz, gyaw) in enumerate(waypoints):
        if rospy.is_shutdown():
            return 1
        print(
            json.dumps(
                {"event": "GOAL_SENT", "index": idx, "x": round(gx, 3), "y": round(gy, 3), "z": round(gz, 3), "yaw_rad": round(gyaw, 4)},
                separators=(",", ":"),
            ),
            flush=True,
        )
        t_start = time.monotonic()
        last_send = 0.0
        while not rospy.is_shutdown():
            now = time.monotonic()
            if now - last_send >= args.resend_interval:
                msg = PoseStamped()
                msg.header.stamp = rospy.Time.now()
                msg.header.frame_id = args.map_frame
                msg.pose.position.x = gx
                msg.pose.position.y = gy
                msg.pose.position.z = gz
                msg.pose.orientation.z = math.sin(0.5 * gyaw)
                msg.pose.orientation.w = math.cos(0.5 * gyaw)
                goal_pub.publish(msg)
                last_send = now

            with lock:
                cur = state["odom_xyz"]
            if cur is not None:
                dist = math.sqrt((cur[0] - gx) ** 2 + (cur[1] - gy) ** 2 + (cur[2] - gz) ** 2)
                if dist <= args.reach_radius:
                    print(json.dumps({"event": "GOAL_REACHED", "index": idx}, separators=(",", ":")), flush=True)
                    break
            if now - t_start >= args.goal_timeout:
                print(json.dumps({"event": "GOAL_TIMEOUT", "index": idx}, separators=(",", ":")), flush=True)
                break
            time.sleep(0.1)

    print(json.dumps({"event": "MISSION_COMPLETE", "waypoints": len(waypoints)}, separators=(",", ":")), flush=True)
    if not args.no_land:
        land_pub.publish(Bool(data=True))
        time.sleep(1.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
