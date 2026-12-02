#!/usr/bin/env python3
"""Fly and record a repeatable CALLIS mapping route in Gazebo SITL."""

import argparse
from collections import deque
import json
import math
from pathlib import Path
import signal
import subprocess
from threading import Lock
import time

import rosgraph
import rospy
from gazebo_msgs.msg import LinkStates
from gazebo_msgs.srv import DeleteModel, GetLinkState, SpawnModel
from geometry_msgs.msg import Pose, PoseStamped
from mavros_msgs.msg import ExtendedState, State
from mavros_msgs.srv import CommandBool, SetMode
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, CompressedImage, PointCloud2
from std_msgs.msg import String

EVENT_TOPIC = "/callis/mapping/events"
RGB_TOPIC = "/uav/rgb/image_raw/compressed"
CAMERA_INFO_TOPIC = "/uav/rgb/camera_info"
# Keep the short square south of takeoff; the north-east patch contains a parked car.
SHORT_ROUTE = ((0, 0, 0), (2, 0, 60), (2, -2, -60), (0, -2, 60), (0, 0, 0))
# A 20 m rectangle stays over the open road and clear of the nearby power pole.
LONG_ROUTE = ((0, 0, 0), (8, 0, 45), (8, -2, -90), (0, -2, 45), (0, 0, 0))
LIO_WINDOW_NS = 5_000_000_000
LIO_MAX_GAP_NS = 500_000_000
LIO_MAX_DISPLACEMENT_M = 0.10
LIO_MAX_STEP_M = 0.05


def stable_lio_window(samples, now_ns):
    if not samples or not 0 <= now_ns - samples[-1][0] <= LIO_MAX_GAP_NS:
        return None
    cutoff = samples[-1][0] - LIO_WINDOW_NS
    start = next((i for i in range(len(samples) - 1, -1, -1)
                  if samples[i][0] <= cutoff), None)
    if start is None:
        return None
    window = samples[start:]
    max_gap = max(b[0] - a[0] for a, b in zip(window, window[1:]))
    if max_gap > LIO_MAX_GAP_NS:
        return None
    displacement = max(math.dist(window[0][1], point) for _, point in window)
    step = max(math.dist(a[1], b[1]) for a, b in zip(window, window[1:]))
    if displacement > LIO_MAX_DISPLACEMENT_M or step > LIO_MAX_STEP_M:
        return None
    return {"window_start_ns": window[0][0], "window_end_ns": window[-1][0],
            "samples": len(window), "max_displacement_m": displacement,
            "max_step_m": step, "max_gap_s": max_gap / 1e9}


class MappingRun:
    def __init__(self, rgb_only=False, wait_lio_stable=False):
        self.rgb_only = rgb_only
        self.lio_samples = deque(maxlen=1024) if wait_lio_stable else None
        self.lio_lock = Lock()
        self.latest = {}
        self.target = None
        self.setpoint_stamps = []
        self.arm_requested = False
        self.wall_name = None
        self.setpoints = rospy.Publisher("/mavros/setpoint_position/local", PoseStamped, queue_size=1)
        self.events = rospy.Publisher(EVENT_TOPIC, String, queue_size=20)
        topics = [
            rospy.Subscriber(topic, kind, self.receive(key), queue_size=1, buff_size=2**22)
            for key, topic, kind in (
                ("state", "/mavros/state", State),
                ("landed", "/mavros/extended_state", ExtendedState),
                ("pose", "/mavros/local_position/pose", PoseStamped),
                ("rgb", RGB_TOPIC, CompressedImage),
                ("camera_info", CAMERA_INFO_TOPIC, CameraInfo),
                ("truth", "/gazebo/link_states", LinkStates),
            )
        ]
        if not self.rgb_only:
            topics.extend((
                rospy.Subscriber("/Odometry", Odometry, self.receive("lio"), queue_size=1),
                rospy.Subscriber("/cloud_registered", PointCloud2, self.receive("cloud"),
                                 queue_size=1, buff_size=2**22),
            ))
        self.subscribers = topics
        rospy.wait_for_service("/mavros/set_mode", timeout=20)
        rospy.wait_for_service("/mavros/cmd/arming", timeout=20)
        rospy.wait_for_service("/gazebo/get_link_state", timeout=20)
        self.set_mode = rospy.ServiceProxy("/mavros/set_mode", SetMode)
        self.arm = rospy.ServiceProxy("/mavros/cmd/arming", CommandBool)
        self.timer = rospy.Timer(rospy.Duration(0.05), self.send_setpoint)

    def receive(self, key):
        def callback(msg):
            self.latest[key] = (rospy.get_time(), msg)
            if key == "lio" and self.lio_samples is not None:
                stamp = msg.header.stamp.to_nsec()
                p = msg.pose.pose.position
                point = (p.x, p.y, p.z)
                with self.lio_lock:
                    if (self.lio_samples and stamp <= self.lio_samples[-1][0]
                            or not all(map(math.isfinite, point))):
                        self.lio_samples.clear()
                        return
                    self.lio_samples.append((stamp, point))
        return callback

    def lio_stable_on_ground(self):
        with self.lio_lock:
            if not self.stationary():
                self.lio_samples.clear()
                return None
            samples = list(self.lio_samples)
        return stable_lio_window(samples, rospy.Time.now().to_nsec())

    def fresh(self, key, max_age=2.5):
        entry = self.latest.get(key)
        if entry and 0 <= rospy.get_time() - entry[0] <= max_age:
            return entry[1]
        return None

    def wait(self, label, predicate, seconds):
        start = rospy.get_time()
        deadline = time.monotonic() + max(30, 4 * seconds)
        while not rospy.is_shutdown():
            if predicate():
                return
            if (start > 0 and rospy.get_time() - start > seconds) or time.monotonic() > deadline:
                raise RuntimeError(f"{label} timed out at {rospy.get_time():.3f} s")
            time.sleep(0.025)
        raise RuntimeError(f"ROS stopped during {label}")

    def duration(self, label, seconds, guard, update=None):
        start = rospy.get_time()

        def advance():
            if not guard():
                raise RuntimeError(f"{label} lost its required state")
            elapsed = rospy.get_time() - start
            if update:
                update(min(1., elapsed / seconds))
            return elapsed >= seconds

        self.wait(label, advance, seconds + 3)

    def send_setpoint(self, _event):
        goal = self.target
        if goal is not None:
            goal.header.stamp = rospy.Time.now()
            self.setpoints.publish(goal)
            self.setpoint_stamps.append(goal.header.stamp.to_nsec())

    def status(self, mode=None, armed=None, landed=None):
        state = self.fresh("state")
        extended = self.fresh("landed")
        return (state is not None and state.connected
                and (mode is None or state.mode == mode)
                and (armed is None or state.armed == armed)
                and (landed is None or extended is not None and extended.landed_state == landed))

    def stationary(self):
        links = self.fresh("truth", 1.)
        if not self.status(armed=False, landed=1) or links is None or "callis::base_link" not in links.name:
            return False
        motion = links.twist[links.name.index("callis::base_link")].linear
        return math.sqrt(motion.x**2 + motion.y**2 + motion.z**2) < 0.10

    def ready(self):
        required = ("pose", "rgb", "camera_info")
        if not self.rgb_only:
            required += ("lio", "cloud")
        return (self.stationary() and self.setpoints.get_num_connections() > 0
                and all(self.fresh(key, 1.) is not None for key in required))

    def event(self, name, **data):
        event = {"event": name, "stamp_ns": rospy.Time.now().to_nsec(), **data}
        line = json.dumps(event, separators=(",", ":"))
        self.events.publish(String(data=line))
        print(line, flush=True)

    def add_reference_wall(self):
        get_link = rospy.ServiceProxy("/gazebo/get_link_state", GetLinkState)
        result = get_link("callis::lidar_link", "world")
        if not result.success:
            raise RuntimeError(result.status_message)
        lidar = result.link_state.pose.position
        name = "callis_mapping_reference_wall"
        pose = Pose()
        # Keep the panel on the south half of the road, clear of the parked cars.
        pose.position.x, pose.position.y, pose.position.z = lidar.x + 5, lidar.y - 1.65, 2.49
        pose.orientation.w = 1.
        sdf = f"""<sdf version="1.6"><model name="{name}"><static>true</static>
        <link name="panel">
          <collision name="surface"><laser_retro>173</laser_retro>
            <geometry><box><size>0.10 3.40 4.90</size></box></geometry>
          </collision>
          <visual name="surface"><geometry><box><size>0.10 3.40 4.90</size></box></geometry>
            <material><ambient>0.57 0.66 0.73 1</ambient><diffuse>0.68 0.77 0.84 1</diffuse></material>
          </visual>
        </link></model></sdf>"""
        rospy.wait_for_service("/gazebo/spawn_sdf_model", timeout=15)
        result = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)(name, sdf, "/", pose, "world")
        if not result.success:
            raise RuntimeError(result.status_message)
        self.wall_name = name
        return {"face_x": pose.position.x - .05, "center_y": pose.position.y, "intensity": 173}

    def land(self):
        if not self.status(mode="AUTO.LAND"):
            if not self.set_mode(base_mode=0, custom_mode="AUTO.LAND").mode_sent:
                raise RuntimeError("PX4 did not receive the AUTO.LAND request")
            self.wait("AUTO.LAND", lambda: self.status(mode="AUTO.LAND"), 8)
        self.target = None
        self.event("LAND_MODE")
        self.wait("touchdown", lambda: self.status(landed=1), 45)
        self.event("TOUCHDOWN")
        self.wait("automatic disarm", lambda: self.status(armed=False, landed=1), 30)
        self.event("DISARMED")

    def fly(self, reference_wall, flight_altitude, route, route_name,
            speed_mps=0.5, waypoint_settle_seconds=2.0, initial_hover_seconds=10.0,
            waypoint_settles=None):
        route_length = sum(math.hypot(b[0]-a[0], b[1]-a[1]) for a, b in zip(route, route[1:]))
        self.event("GROUND_START", reference_wall=reference_wall, flight_altitude_m=flight_altitude,
                   route=route_name, route_length_m=route_length,
                   lio_self_return_min_range_m=rospy.get_param("/callis/lio_self_return_min_range_m", 0.0))
        self.duration("ground baseline", 5, self.stationary)
        if self.lio_samples is not None:
            with self.lio_lock:
                self.lio_samples.clear()
            self.event("LIO_STABILITY_WAIT")
            result = None

            def stable():
                nonlocal result
                result = self.lio_stable_on_ground()
                return result is not None

            self.wait("FAST-LIO preflight stability", stable, 90)
            self.event("LIO_STABLE", **result)
        origin = self.fresh("pose")
        if origin is None:
            raise RuntimeError("MAVROS local pose became stale")
        p, q = origin.pose.position, origin.pose.orientation
        yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))

        def target_at(dx, dy, yaw_degrees):
            goal = PoseStamped()
            goal.header.frame_id = origin.header.frame_id
            goal.pose.position.x, goal.pose.position.y, goal.pose.position.z = p.x + dx, p.y + dy, p.z + flight_altitude
            angle = yaw + math.radians(yaw_degrees)
            goal.pose.orientation.z, goal.pose.orientation.w = math.sin(angle/2), math.cos(angle/2)
            self.target = goal

        self.event("PRESTREAM_START")
        target_at(*route[0])
        self.wait("20 Hz setpoint prestream", lambda: len(self.setpoint_stamps) >= 41 and
                  self.setpoint_stamps[-1] - self.setpoint_stamps[0] >= 2_000_000_000, 7)
        if not self.set_mode(base_mode=0, custom_mode="OFFBOARD").mode_sent:
            raise RuntimeError("PX4 did not receive the OFFBOARD request")
        self.wait("OFFBOARD", lambda: self.status(mode="OFFBOARD", armed=False), 8)
        if self.lio_samples is not None and self.lio_stable_on_ground() is None:
            raise RuntimeError("FAST-LIO lost ground stability before arming")
        self.arm_requested = True
        if not self.arm(True).success:
            raise RuntimeError("PX4 rejected the arm request")
        self.wait("arming", lambda: self.status(mode="OFFBOARD", armed=True), 8)
        self.event("ARMED")

        def airborne():
            # FAST-LIO is an observed mapping output, not the flight controller's
            # state source. Its registered odometry can arrive at ~2 Hz with
            # occasional longer gaps; a delayed packet must not initiate landing.
            return self.status(mode="OFFBOARD", armed=True)

        def at_height():
            pose = self.fresh("pose")
            return airborne() and pose is not None and abs(pose.pose.position.z - self.target.pose.position.z) <= .10

        climb_timeout = max(20, math.ceil(flight_altitude * 2.0))
        self.wait("climb to target", at_height, climb_timeout)
        self.event("HOVER_START", duration_s=initial_hover_seconds)
        self.duration("hover", initial_hover_seconds, airborne)
        self.event("HOVER_END")
        for leg, (previous, destination) in enumerate(zip(route, route[1:]), start=1):
            self.event(f"LEG_{leg}_START", setpoint=list(destination))

            def move(progress):
                eased = progress**2 * (3 - 2*progress)
                target_at(*(a + eased*(b-a) for a, b in zip(previous, destination)))

            leg_distance = math.hypot(destination[0] - previous[0], destination[1] - previous[1])
            leg_duration = max(6, math.ceil(1.5 * leg_distance / speed_mps))
            self.duration(f"route leg {leg}", leg_duration, airborne, move)
            settle_seconds = (waypoint_settles[leg - 1]
                              if waypoint_settles is not None else waypoint_settle_seconds)
            if settle_seconds > 0:
                self.duration(f"settle at waypoint {leg}", settle_seconds, airborne)
            self.event(f"LEG_{leg}_END")
        self.land()
        self.duration("post-landing recording", 5, self.stationary)

    def run(self, bag, add_wall, flight_altitude, route, route_name,
            speed_mps=0.5, waypoint_settle_seconds=2.0, initial_hover_seconds=10.0,
            lio_warmup_seconds=0.0, waypoint_settles=None):
        topics = ["/clock", "/tf", "/tf_static", "/gazebo/link_states", RGB_TOPIC, CAMERA_INFO_TOPIC,
                  "/mavros/state", "/mavros/extended_state", "/mavros/local_position/odom",
                  "/mavros/local_position/pose", "/mavros/setpoint_position/local", EVENT_TOPIC]
        if not self.rgb_only:
            topics.extend(("/Odometry", "/cloud_registered", "/uav/lidar/points",
                           "/uav/lidar/points_livox",
                           "/uav/lidar/imu"))
        recorder = None
        try:
            self.wait("stable Gazebo, LiDAR and RGB", self.ready, 40)
            if lio_warmup_seconds:
                rospy.loginfo("FAST-LIO fixed ground warmup: %.3f s from %.3f",
                              lio_warmup_seconds, rospy.get_time())
                self.duration("FAST-LIO fixed ground warmup", lio_warmup_seconds, self.stationary)
                rospy.loginfo("FAST-LIO fixed ground warmup finished at %.3f", rospy.get_time())
            reference_wall = self.add_reference_wall() if add_wall else None
            if bag is not None:
                recorder = subprocess.Popen(
                    ["rosbag", "record", "__name:=callis_mapping_recorder", "--lz4", "-b", "256", "-O", str(bag), *topics],
                    start_new_session=True,
                )
                master = rosgraph.Master(rospy.get_name())

                def recording():
                    if recorder.poll() is not None:
                        raise RuntimeError(f"rosbag exited with status {recorder.returncode}")
                    subscribers = dict(master.getSystemState()[1])
                    return self.events.get_num_connections() > 0 and all(
                        "/callis_mapping_recorder" in subscribers.get(topic, []) for topic in topics)

                self.wait("rosbag subscriptions", recording, 15)
            self.fly(reference_wall, flight_altitude, route, route_name, speed_mps,
                     waypoint_settle_seconds, initial_hover_seconds, waypoint_settles)
            self.event("RECORDING_END" if bag is not None else "FLIGHT_END")
            if bag is not None:
                # Give the TCPROS subscriber and rosbag writer time to persist the terminal event.
                time.sleep(1.0)
        except (Exception, KeyboardInterrupt):
            if self.arm_requested and self.status(armed=True):
                self.land()
            raise
        finally:
            try:
                if recorder is not None:
                    if recorder.poll() is None:
                        recorder.send_signal(signal.SIGINT)
                    if recorder.wait(timeout=25) != 0 or not bag.is_file():
                        raise RuntimeError(f"rosbag did not finish writing {bag}")
            finally:
                if self.wall_name is not None:
                    reply = rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)(self.wall_name)
                    if not reply.success:
                        rospy.logwarn("Reference wall cleanup failed: %s", reply.status_message)


def interrupt(_sig, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", nargs="?", type=Path, help="output ROS bag path in the mounted workspace")
    parser.add_argument("--no-record", action="store_true", help="fly the route without recording a bag")
    parser.add_argument("--wait-lio-stable", action="store_true",
                        help="wait on the ground for a stable five-second FAST-LIO window before takeoff")
    parser.add_argument("--lio-warmup-seconds", type=float, default=0.0,
                        help="fixed ground wait after FAST-LIO outputs are ready and before recording")
    parser.add_argument("--reference-wall", action="store_true", help="spawn a measurable Gazebo wall during this run")
    parser.add_argument("--altitude", type=float, default=None,
                        help="flight height above takeoff in metres (route-config default: configured preference)")
    parser.add_argument("--speed", type=float, default=None,
                        help="peak route speed in metres per second (default: route preference or 0.5)")
    parser.add_argument("--hover-seconds", type=float, default=10.0,
                        help="stable pre-route hover duration for the scan window (default: 10 s)")
    parser.add_argument("--long-route", action="store_true",
                        help="fly a 20 m rectangular route instead of the 8 m short square")
    parser.add_argument("--semantic-route", action="store_true",
                        help="fly the 20 m route at 12 m by default for downward RGB semantic coverage")
    parser.add_argument("--route-config", type=Path,
                        help="load an independent JSON route with relative x/y offsets and yaw angles")
    parser.add_argument("--straight-distance", type=float, default=None,
                        help="fly one fixed-heading straight leg of this horizontal length in metres")
    args = parser.parse_args(rospy.myargv()[1:])
    if (args.bag is not None) == args.no_record:
        parser.error("specify a new bag path or --no-record")
    if args.altitude is None and args.route_config is None:
        args.altitude = 12.0 if args.semantic_route else 6.0 if args.long_route else 3.0
    if args.altitude is not None and (not math.isfinite(args.altitude) or not 1.0 <= args.altitude <= 30.0):
        parser.error("--altitude must be between 1 and 30 metres")
    if args.speed is not None and (not math.isfinite(args.speed) or not 0.1 <= args.speed <= 2.0):
        parser.error("--speed must be between 0.1 and 2 metres per second")
    if not math.isfinite(args.hover_seconds) or not 1.0 <= args.hover_seconds <= 60.0:
        parser.error("--hover-seconds must be between 1 and 60 seconds")
    if not math.isfinite(args.lio_warmup_seconds) or args.lio_warmup_seconds < 0:
        parser.error("--lio-warmup-seconds must be finite and nonnegative")
    if args.straight_distance is not None:
        if not math.isfinite(args.straight_distance) or not 1.0 <= args.straight_distance <= 100.0:
            parser.error("--straight-distance must be between 1 and 100 metres")
        if args.long_route or args.semantic_route or args.route_config:
            parser.error("--straight-distance cannot be combined with another route option")
    if args.route_config is not None and (args.long_route or args.semantic_route):
        parser.error("--route-config cannot be combined with --long-route or --semantic-route")
    route_settles = None
    if args.bag is not None:
        if args.bag.suffix != ".bag" or args.bag.exists() or Path(f"{args.bag}.active").exists():
            parser.error("the recording path must be a new .bag file")
        args.bag.parent.mkdir(parents=True, exist_ok=True)
    rospy.init_node("callis_mapping_run", disable_signals=True)
    if not rospy.get_param("/use_sim_time", False):
        parser.error("the short-route driver requires Gazebo simulation time")
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    if args.straight_distance is not None:
        route = ((0, 0, 0), (args.straight_distance, 0, 0))
        route_name = f"fixed_heading_straight_{args.straight_distance:g}m"
    elif args.route_config is not None:
        try:
            route_spec = json.loads(args.route_config.read_text(encoding="utf-8"))
            points = route_spec["waypoints"]
            route_name = str(route_spec["route_name"])
            route = tuple((float(point["x_m"]), float(point["y_m"]),
                           float(point.get("yaw_deg", 0.0))) for point in points)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            parser.error(f"cannot read route config {args.route_config}: {error}")
        if len(route) < 4 or not all(math.isfinite(value) for point in route for value in point):
            parser.error("route config must contain at least four finite waypoints")
        if math.dist(route[0][:2], (0.0, 0.0)) > 1e-6:
            parser.error("route config must start at the takeoff point [0, 0]")
        if math.dist(route[0][:2], route[-1][:2]) > 1e-6:
            parser.error("route config must close at its first waypoint")
        if any(math.dist(a[:2], b[:2]) <= 1e-6 for a, b in zip(route, route[1:])):
            parser.error("route config must not contain consecutive duplicate positions")
        route_length = sum(math.dist(a[:2], b[:2]) for a, b in zip(route, route[1:]))
        declared_length = route_spec.get("expected_length_m")
        if declared_length is not None and abs(route_length - float(declared_length)) > 1e-6:
            parser.error(f"route config length is {route_length:.3f} m, expected {declared_length} m")
        allowed = route_spec.get("allowed_length_m", [90.0, 110.0])
        if not isinstance(allowed, list) or len(allowed) != 2 or not float(allowed[0]) <= route_length <= float(allowed[1]):
            parser.error(f"route config length {route_length:.3f} m is outside allowed range {allowed}")
        if "waypoint_settle_seconds" in route_spec:
            try:
                route_settles = [float(value) for value in route_spec["waypoint_settle_seconds"]]
            except (TypeError, ValueError):
                parser.error("route waypoint_settle_seconds must be a list of finite durations")
            if (len(route_settles) != len(route) - 1
                    or not all(math.isfinite(value) and 0.0 <= value <= 60.0 for value in route_settles)):
                parser.error("route waypoint_settle_seconds must have one 0..60 s duration per leg")
        if args.altitude is None:
            args.altitude = float(route_spec.get("preferred_altitude_m", 7.0))
        if args.speed is None:
            args.speed = float(route_spec.get("preferred_speed_mps", 0.5))
        if not math.isfinite(args.speed) or not 0.1 <= args.speed <= 2.0:
            parser.error("route-config speed must be between 0.1 and 2 metres per second")
        if not args.altitude == float(route_spec.get("preferred_altitude_m", args.altitude)):
            parser.error("--altitude differs from the route config preferred altitude")
        if not math.isfinite(args.altitude) or not 1.0 <= args.altitude <= 30.0:
            parser.error("route-config altitude must be between 1 and 30 metres")
    else:
        route = LONG_ROUTE if args.long_route or args.semantic_route else SHORT_ROUTE
        route_name = ("semantic_long_rectangle" if args.semantic_route else
                      "long_rectangle" if args.long_route else "short_square")
    if args.speed is None:
        args.speed = 0.5
    MappingRun(wait_lio_stable=args.wait_lio_stable).run(args.bag, args.reference_wall, args.altitude, route, route_name,
                     speed_mps=args.speed, initial_hover_seconds=args.hover_seconds,
                     lio_warmup_seconds=args.lio_warmup_seconds,
                     waypoint_settles=route_settles)


if __name__ == "__main__":
    main()
