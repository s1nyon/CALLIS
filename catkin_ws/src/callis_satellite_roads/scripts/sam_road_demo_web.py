#!/usr/bin/env python3
"""Interactive SAM-Road global mission window for CALLIS.

The console is intentionally built from the Python standard library only.  It
serves the real Gazebo satellite image, SAM-Road road probability/mask outputs,
the vector road graph and a clickable global mission canvas.  ROS is optional:
``rospy`` is imported lazily inside a background thread only when
``--ros-bridge`` is explicitly requested.

Backward compatibility
----------------------
``SamRoadDemoServer`` and ``load_route_bundle`` keep their original public
signatures and HTTP endpoints.  The new interactive arguments and JSON APIs are
purely additive, so existing launch scripts keep working.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import signal
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from urllib.parse import urlsplit

_SCRIPT_DIR = Path(__file__).resolve().parent
_PACKAGE_SRC = _SCRIPT_DIR.parent / "src"
if _PACKAGE_SRC.is_dir() and str(_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_SRC))

from callis_satellite_roads.route_planner import SamRoadRoutePlanner  # noqa: E402
from callis_satellite_roads.sam_road_demo_assets import (  # noqa: E402
    REPO_ROOT,
    _DEFAULT_ROAD_GRAPH,
    _DEFAULT_ROUTE_CONFIG,
    _REPO_ROOT,
    _ROUTE_PAGE_HTML,
    _read_json_mapping,
    _resolve_repo_path,
    load_route_bundle,
)

__all__ = ["SamRoadDemoServer", "load_route_bundle", "SamRoadRoutePlanner"]


class _DemoHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class _RouteRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        return

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
        self.close_connection = True

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status)

    def _read_json_body(self) -> Dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            length = 0
        if length <= 0:
            return {}
        if length > 2 * 1024 * 1024:
            raise ValueError("request body too large")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError("invalid JSON body") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        srv: "SamRoadDemoServer" = self.server.demo_server  # type: ignore[attr-defined]
        if path in ("/", "/index.html"):
            self._send_bytes(_ROUTE_PAGE_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/route-data":
            payload = dict(srv.bundle)
            payload["map_origin_xy"] = [srv.map_origin_x, srv.map_origin_y]
            self._send_json(payload)
            return
        if path == "/api/status":
            self._send_json(srv.read_stage_status())
            return
        if path == "/api/live":
            self._send_json(srv.read_live_state())
            return
        if path == "/assets/satellite.png":
            self._serve_asset(srv.assets.get("satellite"))
            return
        if path == "/assets/road_prob.png":
            self._serve_asset(srv.assets.get("road_prob"))
            return
        if path == "/assets/road_mask.png":
            self._serve_asset(srv.assets.get("road_mask"))
            return
        if path == "/favicon.ico":
            self._send_bytes(b"", "image/x-icon", 204)
            return
        self._send_json({"ok": False, "error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        srv: "SamRoadDemoServer" = self.server.demo_server  # type: ignore[attr-defined]
        if path == "/api/plan-goal":
            try:
                payload = self._read_json_body()
                result = srv.plan_goal(payload)
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
                return
            except Exception as exc:  # pragma: no cover - defensive web boundary
                self._send_json({"ok": False, "error": "planning failed: {}".format(exc)}, 500)
                return
            self._send_json(result)
            return
        if path == "/api/preview-goal":
            try:
                payload = self._read_json_body()
                result = srv.preview_goal(payload)
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
                return
            except Exception as exc:  # pragma: no cover - defensive web boundary
                self._send_json({"ok": False, "error": "preview failed: {}".format(exc)}, 500)
                return
            self._send_json(result)
            return
        if path == "/api/cancel":
            try:
                payload = self._read_json_body()
                result = srv.cancel(payload.get("reason", "web_stop") if payload else "web_stop")
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
                return
            except Exception as exc:  # pragma: no cover - defensive web boundary
                self._send_json({"ok": False, "error": "cancel failed: {}".format(exc)}, 500)
                return
            self._send_json(result)
            return
        self._send_json({"ok": False, "error": "not found"}, 404)

    def _serve_asset(self, asset_path: Optional[Path]) -> None:
        if asset_path is None or not asset_path.is_file():
            self._send_json({"ok": False, "error": "asset not available"}, 404)
            return
        self._send_bytes(asset_path.read_bytes(), "image/png", 200)


class _RosBridge:
    """Lazy rospy bridge living entirely in a background thread."""

    def __init__(self, server: "SamRoadDemoServer") -> None:
        self._server = server
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
        self._ready = threading.Event()
        self._connected = False
        self._error: Optional[str] = None
        self._rospy: Any = None
        self._publishers: Dict[str, Any] = {}
        self._message_types: Dict[str, Any] = {}

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def error(self) -> Optional[str]:
        with self._lock:
            return self._error

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        thread = threading.Thread(target=self._run, name="callis-sam-road-ros", daemon=True)
        self._thread = thread
        thread.start()

    def stop(self) -> None:
        with self._lock:
            rospy = self._rospy
        if rospy is not None:
            try:
                rospy.signal_shutdown("callis sam road web stopped")
            except Exception:
                pass
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

    def _run(self) -> None:
        try:
            # Deliberately lazy: importing rospy is deferred until --ros-bridge.
            import rospy
            from geometry_msgs.msg import Point, PoseStamped
            from nav_msgs.msg import Path
            from std_msgs.msg import String
            from visualization_msgs.msg import Marker, MarkerArray
        except Exception as exc:  # pragma: no cover - depends on ROS install
            with self._lock:
                self._error = "ROS imports unavailable: {}".format(exc)
            self._ready.set()
            return

        try:
            rospy.init_node("callis_sam_road_web", anonymous=True, disable_signals=True)
            with self._lock:
                self._rospy = rospy
                self._message_types = {
                    "Point": Point,
                    "PoseStamped": PoseStamped,
                    "Path": Path,
                    "String": String,
                    "Marker": Marker,
                    "MarkerArray": MarkerArray,
                }
                self._publishers = {
                    "ugv_goal": rospy.Publisher(
                        "/callis/ugv/goal", PoseStamped, queue_size=10
                    ),
                    "uav_route": rospy.Publisher(
                        "/callis/sam_road/uav_global_route", Path, queue_size=10, latch=True
                    ),
                    "graph_markers": rospy.Publisher(
                        "/callis/sam_road/road_graph_markers",
                        MarkerArray,
                        queue_size=2,
                        latch=True,
                    ),
                    "ugv_command": rospy.Publisher(
                        "/callis/ugv/command", String, queue_size=10
                    ),
                    "uav_mission": rospy.Publisher(
                        "/callis/active_recon/mission", String, queue_size=10, latch=True
                    ),
                }
                self._connected = True
                self._error = None

            rospy.Subscriber(
                "/callis/live/uav_pose", PoseStamped, self._on_uav_pose, queue_size=10
            )
            rospy.Subscriber(
                "/callis/ugv/pose", PoseStamped, self._on_ugv_pose, queue_size=10
            )
            rospy.Subscriber(
                "/callis/ugv/status", String, self._on_ugv_status, queue_size=10
            )
            rospy.Subscriber(
                "/callis/active_recon/status",
                String,
                self._on_recon_status,
                queue_size=10,
            )
            rospy.Subscriber(
                "/callis/ugv/goal", PoseStamped, self._on_ugv_goal, queue_size=10
            )
            self._publish_road_graph_markers()
            self._ready.set()
            rospy.spin()
        except Exception as exc:  # pragma: no cover - depends on ROS runtime
            with self._lock:
                self._error = str(exc)
                self._connected = False
            self._ready.set()
        finally:
            with self._lock:
                self._connected = False

    # ------------------------------------------------------------------
    # Message helpers
    # ------------------------------------------------------------------
    def _stamp(self) -> Any:
        with self._lock:
            rospy = self._rospy
        if rospy is None:
            return None
        try:
            return rospy.Time.now()
        except Exception:
            return rospy.Time(0)

    def _pose_stamped(self, x: float, y: float, z: float, yaw: float) -> Any:
        with self._lock:
            pose_type = self._message_types.get("PoseStamped")
        msg = pose_type()
        stamp = self._stamp()
        if stamp is not None:
            msg.header.stamp = stamp
        msg.header.frame_id = "callis_map"
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.position.z = float(z)
        msg.pose.orientation.z = math.sin(yaw * 0.5)
        msg.pose.orientation.w = math.cos(yaw * 0.5)
        return msg

    def _string_msg(self, text: str) -> Any:
        with self._lock:
            string_type = self._message_types.get("String")
        msg = string_type()
        msg.data = text
        return msg

    def _path_msg(self, route: Mapping[str, Any]) -> Any:
        with self._lock:
            path_type = self._message_types.get("Path")
            pose_type = self._message_types.get("PoseStamped")
        msg = path_type()
        stamp = self._stamp()
        if stamp is not None:
            msg.header.stamp = stamp
        msg.header.frame_id = "callis_map"
        for wp in route.get("waypoints_map") or []:
            pose = pose_type()
            if stamp is not None:
                pose.header.stamp = stamp
            pose.header.frame_id = "callis_map"
            pose.pose.position.x = float(wp.get("x_m", 0.0))
            pose.pose.position.y = float(wp.get("y_m", 0.0))
            pose.pose.position.z = float(wp.get("z_m", route.get("altitude_m", 0.0)))
            yaw = float(wp.get("yaw_rad", 0.0))
            pose.pose.orientation.z = math.sin(yaw * 0.5)
            pose.pose.orientation.w = math.cos(yaw * 0.5)
            msg.poses.append(pose)
        return msg

    # ------------------------------------------------------------------
    # Subscribers
    # ------------------------------------------------------------------
    @staticmethod
    def _yaw_from_quaternion(q: Any) -> float:
        siny = 2.0 * (float(q.w) * float(q.z) + float(q.x) * float(q.y))
        cosy = 1.0 - 2.0 * (float(q.y) * float(q.y) + float(q.z) * float(q.z))
        return math.degrees(math.atan2(siny, cosy))

    def _on_uav_pose(self, msg: Any) -> None:
        pose = msg.pose
        frame = str(getattr(msg.header, "frame_id", "") or "")
        self._server.set_ros_pose(
            "uav",
            float(pose.position.x),
            float(pose.position.y),
            self._yaw_from_quaternion(pose.orientation),
            frame,
        )

    def _on_ugv_pose(self, msg: Any) -> None:
        pose = msg.pose
        frame = str(getattr(msg.header, "frame_id", "") or "")
        self._server.set_ros_pose(
            "ugv",
            float(pose.position.x),
            float(pose.position.y),
            self._yaw_from_quaternion(pose.orientation),
            frame,
        )

    def _on_ugv_status(self, msg: Any) -> None:
        self._server.set_ros_status("ugv", str(msg.data))

    def _on_recon_status(self, msg: Any) -> None:
        self._server.set_ros_status("recon", str(msg.data))

    def _on_ugv_goal(self, msg: Any) -> None:
        pose = msg.pose
        yaw = self._yaw_from_quaternion(pose.orientation)
        self._server.set_ros_ugv_goal(
            float(pose.position.x), float(pose.position.y), yaw
        )

    # ------------------------------------------------------------------
    # Publishers
    # ------------------------------------------------------------------
    def _publish_road_graph_markers(self) -> None:
        with self._lock:
            marker_type = self._message_types.get("Marker")
            array_type = self._message_types.get("MarkerArray")
            point_type = self._message_types.get("Point")
            publisher = self._publishers.get("graph_markers")
        if not all((marker_type, array_type, point_type, publisher)):
            return
        stamp = self._stamp()
        array = array_type()
        for edge_index, edge in enumerate(self._server.road_graph.get("edges") or []):
            points = edge.get("polyline_xy_m") or edge.get("points") or []
            if len(points) < 2:
                continue
            marker = marker_type()
            if stamp is not None:
                marker.header.stamp = stamp
            marker.header.frame_id = "callis_map"
            marker.ns = "sam_road_graph"
            marker.id = int(edge_index)
            marker.type = marker_type.LINE_STRIP
            marker.action = marker_type.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.45
            marker.color.r = 0.15
            marker.color.g = 0.39
            marker.color.b = 0.95
            marker.color.a = 0.95
            for point in points:
                if not isinstance(point, (list, tuple)) or len(point) < 2:
                    continue
                mx, my = self._server.world_to_map(float(point[0]), float(point[1]))
                p = point_type()
                p.x = mx
                p.y = my
                p.z = 0.08
                marker.points.append(p)
            if len(marker.points) >= 2:
                array.markers.append(marker)
        publisher.publish(array)

    def publish_plan(self, route: Mapping[str, Any], mode: str, target_map_xy: Sequence[float]) -> None:
        with self._lock:
            publishers = dict(self._publishers)
        route_pub = publishers.get("uav_route")
        if route_pub is not None:
            route_pub.publish(self._path_msg(route))

        if mode == "coop":
            goal_pub = publishers.get("ugv_goal")
            if goal_pub is not None:
                yaw = 0.0
                waypoints = route.get("waypoints_map") or []
                if waypoints:
                    yaw = float(waypoints[-1].get("yaw_rad", 0.0))
                goal_pub.publish(
                    self._pose_stamped(
                        float(target_map_xy[0]),
                        float(target_map_xy[1]),
                        0.0,
                        yaw,
                    )
                )
        else:
            mission_pub = publishers.get("uav_mission")
            if mission_pub is not None:
                waypoints = [
                    [
                        float(wp.get("x_m", 0.0)),
                        float(wp.get("y_m", 0.0)),
                        float(wp.get("z_m", 0.0)),
                        float(wp.get("yaw_rad", 0.0)),
                    ]
                    for wp in (route.get("waypoints_map") or [])
                ]
                mission = {
                    "mission_id": route.get("mission_id", ""),
                    "mode": "sam_road_global",
                    "target_xy": [float(target_map_xy[0]), float(target_map_xy[1])],
                    "waypoints": waypoints,
                    "reason": "sam_road_web_interactive",
                }
                mission_pub.publish(
                    self._string_msg(json.dumps(mission, ensure_ascii=False))
                )

    def cancel(self, current_map_xy: Optional[Sequence[float]]) -> None:
        with self._lock:
            publishers = dict(self._publishers)
        command_pub = publishers.get("ugv_command")
        if command_pub is not None:
            command_pub.publish(self._string_msg("stop"))
        mission_pub = publishers.get("uav_mission")
        if mission_pub is not None:
            target = list(current_map_xy) if current_map_xy else [0.0, 0.0]
            alt = float(self._server.altitude)
            mission = {
                "mission_id": "sam-road-cancel-{}".format(uuid.uuid4().hex[:8]),
                "mode": "standby",
                "target_xy": [float(target[0]), float(target[1])],
                "waypoints": [[float(target[0]), float(target[1]), alt, 0.0]],
                "reason": "sam_road_web_cancel",
            }
            mission_pub.publish(self._string_msg(json.dumps(mission, ensure_ascii=False)))


class SamRoadDemoServer:
    """HTTP server presenting SAM-Road segmentation and the planned UAV route."""

    def __init__(
        self,
        route_config: Union[str, Path] = _DEFAULT_ROUTE_CONFIG,
        host: str = "127.0.0.1",
        port: int = 8087,
        road_graph: Optional[Union[str, Path]] = None,
        satellite_image: Optional[Union[str, Path]] = None,
        road_prob: Optional[Union[str, Path]] = None,
        road_mask: Optional[Union[str, Path]] = None,
        status_file: Optional[Union[str, Path]] = None,
        repo_root: Optional[Path] = None,
        interactive: bool = False,
        map_origin_x: float = 3.0,
        map_origin_y: float = 0.0,
        altitude: float = 7.0,
        ros_bridge: bool = False,
        on_plan_goal: Optional[Callable[..., Any]] = None,
        on_cancel: Optional[Callable[..., Any]] = None,
        state_provider: Optional[Callable[[], Dict[str, Any]]] = None,
    ) -> None:
        self.repo_root = Path(repo_root) if repo_root is not None else _REPO_ROOT
        route_path = Path(route_config)
        if not route_path.is_absolute():
            route_path = (self.repo_root / route_path).resolve()
        self.route_config_path = route_path
        self.interactive = bool(interactive)
        self.map_origin_x = float(map_origin_x)
        self.map_origin_y = float(map_origin_y)
        self.altitude = float(altitude)
        self.on_plan_goal = on_plan_goal
        self.on_cancel = on_cancel
        self.state_provider = state_provider

        graph_path = self._resolve_road_graph_path(route_path, road_graph)
        self.road_graph = _read_json_mapping(graph_path)
        self.bundle, self.assets = load_route_bundle(
            route_config_path=route_path,
            road_graph_path=graph_path,
            satellite_image_path=satellite_image,
            road_prob_path=road_prob,
            road_mask_path=road_mask,
            repo_root=self.repo_root,
        )

        self.host = str(host)
        self.port = int(port)
        self.status_file = Path(status_file) if status_file else None
        self.server_port = self.port
        self.url = "http://127.0.0.1:%d" % self.server_port
        self._httpd: Optional[_DemoHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._state_lock = threading.RLock()
        self.active_route: Optional[Dict[str, Any]] = None
        self.target_map_xy: Optional[List[float]] = None
        self.mission_id: Optional[str] = None
        self._ros_state: Dict[str, Any] = {
            "uav_map_xy": None,
            "uav_world_xy": None,
            "uav_yaw_deg": 0.0,
            "uav_valid": False,
            "ugv_map_xy": None,
            "ugv_world_xy": None,
            "ugv_yaw_deg": 0.0,
            "ugv_valid": False,
            "ugv_goal_map_xy": None,
            "ugv_status_raw": None,
            "ugv_status": None,
            "recon_status_raw": None,
            "recon_status": None,
            "ros_connected": False,
            "ros_error": None,
        }
        self._planner = SamRoadRoutePlanner(
            self.road_graph,
            map_origin_xy=(self.map_origin_x, self.map_origin_y),
        )
        self._ros_bridge: Optional[_RosBridge] = _RosBridge(self) if ros_bridge else None
        self.ros_bridge = bool(ros_bridge)

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------
    def _resolve_road_graph_path(
        self, route_path: Path, explicit_graph: Optional[Union[str, Path]]
    ) -> Optional[Path]:
        route_graph: Optional[Path] = None
        if route_path.is_file():
            route_data = _read_json_mapping(route_path)
            route_graph = _resolve_repo_path(route_data.get("road_graph_path"), self.repo_root)

        explicit = _resolve_repo_path(explicit_graph, self.repo_root) if explicit_graph else None
        default = _DEFAULT_ROAD_GRAPH if _DEFAULT_ROAD_GRAPH.is_file() else None
        if explicit is not None:
            return explicit
        if self.interactive and default is not None:
            return default
        if route_graph is not None:
            return route_graph
        return default

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------
    def world_to_map(self, x: float, y: float) -> Tuple[float, float]:
        return float(x) - self.map_origin_x, float(y) - self.map_origin_y

    def map_to_world(self, x: float, y: float) -> Tuple[float, float]:
        return float(x) + self.map_origin_x, float(y) + self.map_origin_y

    def read_stage_status(self) -> Dict[str, Any]:
        if self.status_file is not None and self.status_file.is_file():
            try:
                data = json.loads(self.status_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                pass
        return {"stage": "READY", "label": "等待任务 · 在卫星地图上点击目标点"}

    def set_ros_connection(self, connected: bool, error: Optional[str] = None) -> None:
        with self._state_lock:
            self._ros_state["ros_connected"] = bool(connected)
            self._ros_state["ros_error"] = error

    def set_ros_pose(
        self, kind: str, x: float, y: float, yaw_deg: float, frame_id: str = ""
    ) -> None:
        frame = (frame_id or "").lower()
        if "map" in frame and "world" not in frame:
            map_xy = [float(x), float(y)]
            world_xy = list(self.map_to_world(x, y))
        else:
            world_xy = [float(x), float(y)]
            map_xy = list(self.world_to_map(x, y))
        with self._state_lock:
            self._ros_state[kind + "_map_xy"] = map_xy
            self._ros_state[kind + "_world_xy"] = world_xy
            self._ros_state[kind + "_yaw_deg"] = float(yaw_deg)
            self._ros_state[kind + "_valid"] = True

    def set_ros_status(self, kind: str, raw: str) -> None:
        parsed: Any = raw
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            parsed = raw
        with self._state_lock:
            if kind == "ugv":
                self._ros_state["ugv_status_raw"] = raw
                self._ros_state["ugv_status"] = parsed
            else:
                self._ros_state["recon_status_raw"] = raw
                self._ros_state["recon_status"] = parsed

    def _route_result_to_web_dict(
        self,
        res: Any,
        mode: str,
        altitude_m: float,
        target_map_xy: Sequence[float],
    ) -> Dict[str, Any]:
        """Convert SamRoadRouteResult into the JSON shape used by Web UI and ROS bridge."""
        wps_map = [
            {
                "index": idx,
                "x_m": round(float(wp[0]), 3),
                "y_m": round(float(wp[1]), 3),
                "z_m": round(float(wp[2]), 3),
                "yaw_rad": round(float(wp[3]), 4),
                "yaw_deg": round(math.degrees(float(wp[3])), 1),
            }
            for idx, wp in enumerate(res.waypoints_map)
        ]
        wps_world = [
            {
                "index": idx,
                "x_m": round(float(wp[0]), 3),
                "y_m": round(float(wp[1]), 3),
                "z_m": round(float(wp[2]), 3),
                "yaw_rad": round(float(wp[3]), 4),
                "yaw_deg": round(math.degrees(float(wp[3])), 1),
            }
            for idx, wp in enumerate(res.waypoints_world)
        ]
        poly_world = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in res.polyline_world]
        poly_map = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in res.polyline_map]
        gx, gy = float(target_map_xy[0]), float(target_map_xy[1])
        wx, wy = self.map_to_world(gx, gy)
        return {
            "ok": bool(res.ok),
            "mode": str(mode),
            "altitude_m": float(altitude_m),
            "used_graph": bool(res.used_graph),
            "reason": str(res.reason),
            "total_length_m": round(float(res.total_length_m), 2),
            "road_length_m": round(float(res.road_length_m), 2),
            "goal_map_xy": [round(gx, 3), round(gy, 3)],
            "goal_world_xy": [round(wx, 3), round(wy, 3)],
            "snapped_start_world": [round(float(res.snapped_start_world[0]), 3), round(float(res.snapped_start_world[1]), 3)],
            "snapped_goal_world": [round(float(res.snapped_goal_world[0]), 3), round(float(res.snapped_goal_world[1]), 3)],
            "polyline_world": poly_world,
            "polyline_map": poly_map,
            "waypoints_map": wps_map,
            "waypoints_world": wps_world,
        }

    def set_ros_ugv_goal(self, x: float, y: float, yaw_deg: float = 0.0) -> None:
        gx, gy = float(x), float(y)
        with self._state_lock:
            self._ros_state["ugv_goal_map_xy"] = [gx, gy]
            self._ros_state["ugv_goal_yaw_deg"] = float(yaw_deg)
            self.target_map_xy = [gx, gy]
            existing = self.active_route
            same_goal = (
                existing is not None
                and isinstance(existing.get("goal_map_xy"), (list, tuple))
                and len(existing["goal_map_xy"]) >= 2
                and math.hypot(
                    float(existing["goal_map_xy"][0]) - gx,
                    float(existing["goal_map_xy"][1]) - gy,
                )
                <= 0.35
            )
        if not same_goal:
            start = self._current_uav_map_xy()
            res = self._planner.plan_map(start, (gx, gy), altitude_m=self.altitude)
            if res.ok:
                route = self._route_result_to_web_dict(res, "coop", self.altitude, (gx, gy))
                route["mission_id"] = "rviz-goal-{}".format(uuid.uuid4().hex[:8])
                route["reason"] = "rviz_ugv_goal"
                with self._state_lock:
                    self.active_route = route
                    self.mission_id = route["mission_id"]
                if self._ros_bridge is not None and self._ros_bridge.connected:
                    try:
                        with self._ros_bridge._lock:
                            route_pub = self._ros_bridge._publishers.get("uav_route")
                        if route_pub is not None:
                            route_pub.publish(self._ros_bridge._path_msg(route))
                    except Exception:
                        pass

    def _provider_state(self) -> Dict[str, Any]:
        if self.state_provider is None:
            return {}
        try:
            data = self.state_provider()
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _pose_view(
        world_xy: Optional[Sequence[float]],
        map_xy: Optional[Sequence[float]],
        yaw_deg: Any,
        origin: Tuple[float, float],
    ) -> Dict[str, Any]:
        world: Optional[List[float]] = None
        mapped: Optional[List[float]] = None
        if world_xy is not None:
            try:
                world = [round(float(world_xy[0]), 3), round(float(world_xy[1]), 3)]
            except (TypeError, ValueError, IndexError):
                world = None
        if map_xy is not None:
            try:
                mapped = [round(float(map_xy[0]), 3), round(float(map_xy[1]), 3)]
            except (TypeError, ValueError, IndexError):
                mapped = None
        if mapped is None and world is not None:
            mapped = [round(world[0] - origin[0], 3), round(world[1] - origin[1], 3)]
        if world is None and mapped is not None:
            world = [round(mapped[0] + origin[0], 3), round(mapped[1] + origin[1], 3)]
        try:
            yaw = round(float(yaw_deg or 0.0), 1)
        except (TypeError, ValueError):
            yaw = 0.0
        return {
            "valid": world is not None,
            "world_xy": world,
            "map_xy": mapped,
            "x_world": world[0] if world else None,
            "y_world": world[1] if world else None,
            "x_map": mapped[0] if mapped else None,
            "y_map": mapped[1] if mapped else None,
            "yaw_deg": yaw,
        }

    def read_live_state(self) -> Dict[str, Any]:
        origin = (self.map_origin_x, self.map_origin_y)
        with self._state_lock:
            state = dict(self._ros_state)
            route = dict(self.active_route) if self.active_route else None
            target = list(self.target_map_xy) if self.target_map_xy else None
            mission_id = self.mission_id

        provider = self._provider_state()
        if provider:
            if isinstance(provider.get("uav"), dict):
                state.update(
                    {
                        "uav_world_xy": provider["uav"].get("world_xy", state.get("uav_world_xy")),
                        "uav_map_xy": provider["uav"].get("map_xy", state.get("uav_map_xy")),
                        "uav_yaw_deg": provider["uav"].get("yaw_deg", state.get("uav_yaw_deg")),
                        "uav_valid": provider["uav"].get("valid", state.get("uav_valid")),
                    }
                )
            if isinstance(provider.get("ugv"), dict):
                state.update(
                    {
                        "ugv_world_xy": provider["ugv"].get("world_xy", state.get("ugv_world_xy")),
                        "ugv_map_xy": provider["ugv"].get("map_xy", state.get("ugv_map_xy")),
                        "ugv_yaw_deg": provider["ugv"].get("yaw_deg", state.get("ugv_yaw_deg")),
                        "ugv_valid": provider["ugv"].get("valid", state.get("ugv_valid")),
                    }
                )
            for key in (
                "uav_world_xy",
                "uav_map_xy",
                "uav_yaw_deg",
                "uav_valid",
                "ugv_world_xy",
                "ugv_map_xy",
                "ugv_yaw_deg",
                "ugv_valid",
                "ugv_goal_map_xy",
                "ugv_status",
                "ugv_status_raw",
                "recon_status",
                "recon_status_raw",
                "ros_connected",
                "ros_error",
            ):
                if key in provider:
                    state[key] = provider[key]
            if "target_map_xy" in provider:
                target = provider["target_map_xy"]
            if "active_route" in provider:
                route = provider["active_route"]
            if "mission_id" in provider:
                mission_id = provider["mission_id"]

        uav = self._pose_view(
            state.get("uav_world_xy"), state.get("uav_map_xy"), state.get("uav_yaw_deg"), origin
        )
        ugv = self._pose_view(
            state.get("ugv_world_xy"), state.get("ugv_map_xy"), state.get("ugv_yaw_deg"), origin
        )
        ugv_goal = state.get("ugv_goal_map_xy")
        if ugv_goal is not None:
            try:
                ugv_goal = [round(float(ugv_goal[0]), 3), round(float(ugv_goal[1]), 3)]
            except (TypeError, ValueError, IndexError):
                ugv_goal = None

        if route is not None:
            mission_status = "已规划 · {}".format(
                "双机协同" if route.get("mode") == "coop" else "仅UAV沿路网飞往"
            )
        else:
            mission_status = "等待任务"
        if state.get("recon_status") is not None:
            mission_status = "UAV: {}".format(
                state.get("recon_status")
                if isinstance(state.get("recon_status"), str)
                else json.dumps(state.get("recon_status"), ensure_ascii=False)
            )

        ros_connected = bool(state.get("ros_connected"))
        ros_error = state.get("ros_error")
        if self._ros_bridge is not None:
            ros_connected = bool(self._ros_bridge.connected)
            if self._ros_bridge.error is not None:
                ros_error = self._ros_bridge.error

        live: Dict[str, Any] = {
            "ok": True,
            "map_origin_xy": [self.map_origin_x, self.map_origin_y],
            "ros_bridge": bool(self.ros_bridge),
            "ros_connected": ros_connected,
            "ros_error": ros_error,
            "uav": uav,
            "ugv": ugv,
            "ugv_goal_map_xy": ugv_goal,
            "target_map_xy": target,
            "active_route": route,
            "route": route,
            "mission_id": mission_id,
            "mission_status": mission_status,
            "ugv_status": state.get("ugv_status"),
            "ugv_status_text": state.get("ugv_status_raw"),
            "active_recon_status": state.get("recon_status"),
            "active_recon_status_text": state.get("recon_status_raw"),
        }
        route_keys = (
            "polyline_world",
            "waypoints_world",
            "waypoints_map",
            "total_length_m",
            "mode",
            "goal_map_xy",
            "goal_world_xy",
        )
        for key in route_keys:
            live[key] = route.get(key) if route else None
        return live

    # ------------------------------------------------------------------
    # Planning / dispatch
    # ------------------------------------------------------------------
    @staticmethod
    def _normalise_mode(raw: Any) -> str:
        value = str(raw or "coop").strip().lower()
        if value in ("coop", "dual", "双机协同", "collaborative"):
            return "coop"
        if value in ("uav_only", "uav", "仅uav", "仅uav沿路网飞往", "uav-only"):
            return "uav_only"
        raise ValueError("mode must be 'coop' or 'uav_only'")

    def _current_uav_map_xy(self) -> List[float]:
        with self._state_lock:
            map_xy = self._ros_state.get("uav_map_xy")
        if map_xy is None:
            provider = self._provider_state()
            uav = provider.get("uav") if isinstance(provider.get("uav"), dict) else {}
            map_xy = uav.get("map_xy") or provider.get("uav_map_xy")
        if map_xy is not None:
            try:
                return [float(map_xy[0]), float(map_xy[1])]
            except (TypeError, ValueError, IndexError):
                pass
        takeoff = self.bundle.get("takeoff_xy_m") or [0.0, 0.0]
        try:
            return [float(takeoff[0]), float(takeoff[1])]
        except (TypeError, ValueError, IndexError):
            return [0.0, 0.0]

    @staticmethod
    def _call_hook(hook: Callable[..., Any], *args: Any) -> Any:
        """Call a user hook with as many positional arguments as it accepts."""
        try:
            signature = inspect.signature(hook)
        except (TypeError, ValueError):
            return hook(*args)
        positionals = [
            parameter
            for parameter in signature.parameters.values()
            if parameter.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if any(
            parameter.kind == inspect.Parameter.VAR_POSITIONAL
            for parameter in signature.parameters.values()
        ):
            return hook(*args)
        return hook(*args[: len(positionals)])

    def _parse_target(self, payload: Mapping[str, Any]) -> List[float]:
        def _number(value: Any) -> Optional[float]:
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            return number if math.isfinite(number) else None

        if payload.get("x_map") is not None or payload.get("y_map") is not None:
            x = _number(payload.get("x_map"))
            y = _number(payload.get("y_map"))
            if x is None or y is None:
                raise ValueError("x_map and y_map must be finite numbers")
            return [x, y]
        if payload.get("x_world") is not None or payload.get("y_world") is not None:
            x = _number(payload.get("x_world"))
            y = _number(payload.get("y_world"))
            if x is None or y is None:
                raise ValueError("x_world and y_world must be finite numbers")
            return list(self.world_to_map(x, y))
        # Friendly fallback for simple {x, y} payloads: treat as callis_map.
        x = _number(payload.get("x"))
        y = _number(payload.get("y"))
        if x is not None and y is not None:
            return [x, y]
        raise ValueError("provide x_world/y_world or x_map/y_map")

    def _parse_goal_request(
        self,
        payload: Mapping[str, Any],
        mode: Optional[str],
        altitude_m: Optional[float],
    ) -> Tuple[List[float], str, float]:
        """Parse a goal request exactly the same way for preview and dispatch."""
        if not isinstance(payload, Mapping):
            raise ValueError("payload must be an object")
        target = self._parse_target(payload)
        selected_mode = self._normalise_mode(
            mode if mode is not None else payload.get("mode", "coop")
        )
        raw_altitude = altitude_m if altitude_m is not None else payload.get("altitude_m")
        if raw_altitude is not None:
            try:
                flight_altitude = float(raw_altitude)
            except (TypeError, ValueError) as exc:
                raise ValueError("altitude_m must be a finite number") from exc
            if not math.isfinite(flight_altitude) or flight_altitude <= 0:
                raise ValueError("altitude_m must be > 0")
        else:
            flight_altitude = self.altitude
        return target, selected_mode, flight_altitude

    def _resolve_goal_plan(
        self,
        target: Sequence[float],
        selected_mode: str,
        flight_altitude: float,
    ) -> Tuple[List[float], List[float], Any, bool, float, str]:
        """Plan a route and apply the shared coop road-snapping guard.

        Returns ``(requested_goal, effective_goal, result, snapped_to_road,
        snap_distance_m, notice)``.  Never mutates server state, so the exact
        same guard backs both the preview API and plan_goal() dispatch.
        """
        start = self._current_uav_map_xy()
        requested = [float(target[0]), float(target[1])]
        goal_world = self.map_to_world(*requested)
        res = self._planner.plan_map(start, requested, altitude_m=flight_altitude)
        snapped_world = getattr(res, "snapped_goal_world", None) or goal_world
        try:
            snap_distance_m = math.hypot(
                float(goal_world[0]) - float(snapped_world[0]),
                float(goal_world[1]) - float(snapped_world[1]),
            )
        except (TypeError, ValueError, IndexError):
            snap_distance_m = 0.0

        effective = list(requested)
        snapped_to_road = False
        notice = ""
        if selected_mode == "coop" and snap_distance_m > 4.0 and bool(res.ok):
            snapped_map = self.world_to_map(
                float(snapped_world[0]), float(snapped_world[1])
            )
            snapped_res = self._planner.plan_map(
                start, snapped_map, altitude_m=flight_altitude
            )
            if snapped_res.ok:
                res = snapped_res
                effective = [
                    round(float(snapped_map[0]), 3),
                    round(float(snapped_map[1]), 3),
                ]
                snapped_to_road = True
                notice = (
                    "所选点距道路 {:.1f} m（可能位于建筑/封闭庭院内），"
                    "双机协同已自动将终点吸附至最近道路 ({:.1f}, {:.1f})"
                ).format(snap_distance_m, snapped_map[0], snapped_map[1])
        elif selected_mode == "uav_only" and snap_distance_m > 4.0:
            notice = "空中目标距道路 {:.1f} m（仅UAV模式直飞）".format(snap_distance_m)
        return requested, effective, res, snapped_to_road, snap_distance_m, notice

    def preview_goal(
        self,
        payload: Mapping[str, Any],
        mode: Optional[str] = None,
        altitude_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Preview a route without touching active_route/mission_id or ROS."""
        target, selected_mode, flight_altitude = self._parse_goal_request(
            payload, mode, altitude_m
        )
        requested, effective, res, snapped_to_road, snap_distance_m, notice = (
            self._resolve_goal_plan(target, selected_mode, flight_altitude)
        )
        if not res.ok:
            raise ValueError(res.reason or "route planning failed")
        route = self._route_result_to_web_dict(
            res, selected_mode, flight_altitude, effective
        )
        route["preview"] = True
        route["requested_goal_map_xy"] = [
            round(requested[0], 3),
            round(requested[1], 3),
        ]
        route["snapped_to_road"] = bool(snapped_to_road)
        route["snap_distance_m"] = round(float(snap_distance_m), 3)
        return {
            "ok": True,
            "preview": True,
            "route": route,
            "mode": selected_mode,
            "requested_goal_map_xy": [
                round(requested[0], 3),
                round(requested[1], 3),
            ],
            "effective_goal_map_xy": list(effective),
            "snapped_to_road": bool(snapped_to_road),
            "snap_distance_m": round(float(snap_distance_m), 3),
            "notice": notice,
        }

    def plan_goal(
        self,
        payload: Mapping[str, Any],
        mode: Optional[str] = None,
        altitude_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        target, selected_mode, flight_altitude = self._parse_goal_request(
            payload, mode, altitude_m
        )
        requested, effective, res, snapped_to_road, snap_distance_m, notice = (
            self._resolve_goal_plan(target, selected_mode, flight_altitude)
        )
        if not res.ok:
            raise ValueError(res.reason or "route planning failed")
        route = self._route_result_to_web_dict(
            res, selected_mode, flight_altitude, effective
        )
        route["mission_id"] = "sam-road-web-{}".format(uuid.uuid4().hex[:10])
        route["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        route["reason"] = "sam_road_web_interactive"
        route["requested_goal_map_xy"] = [round(requested[0], 3), round(requested[1], 3)]
        route["requested_goal_world_xy"] = [
            round(requested[0] + self.map_origin_x, 3),
            round(requested[1] + self.map_origin_y, 3),
        ]
        route["effective_goal_map_xy"] = list(effective)
        route["snapped_to_road"] = bool(snapped_to_road)
        route["snap_distance_m"] = round(float(snap_distance_m), 3)

        dispatch_goal = [float(effective[0]), float(effective[1])]
        with self._state_lock:
            self.active_route = route
            self.target_map_xy = list(dispatch_goal)
            self.mission_id = route["mission_id"]

        dispatched, dispatch_detail = self._dispatch_plan(
            route, selected_mode, dispatch_goal
        )
        target_world = self.map_to_world(*dispatch_goal)
        return {
            "ok": True,
            "route": route,
            "mode": selected_mode,
            "dispatched": bool(dispatched),
            "dispatch": dispatch_detail,
            "target_map_xy": list(dispatch_goal),
            "target_world_xy": [
                round(float(target_world[0]), 3),
                round(float(target_world[1]), 3),
            ],
            "requested_goal_map_xy": [
                round(requested[0], 3),
                round(requested[1], 3),
            ],
            "effective_goal_map_xy": list(effective),
            "snapped_to_road": bool(snapped_to_road),
            "snap_distance_m": round(float(snap_distance_m), 3),
            "notice": notice,
        }

    def _dispatch_plan(
        self, route: Dict[str, Any], mode: str, target_map_xy: Sequence[float]
    ) -> Tuple[bool, str]:
        if self.on_plan_goal is not None:
            try:
                self._call_hook(self.on_plan_goal, route, mode, list(target_map_xy))
                return True, "callback"
            except Exception as exc:
                return False, "callback_error: {}".format(exc)
        if self._ros_bridge is not None:
            if self._ros_bridge.connected:
                try:
                    self._ros_bridge.publish_plan(route, mode, target_map_xy)
                    return True, "ros"
                except Exception as exc:
                    return False, "ros_publish_error: {}".format(exc)
            return False, "ros_not_connected: {}".format(self._ros_bridge.error or "initializing")
        return False, "dry_run"

    def cancel(self, reason: str = "web_stop") -> Dict[str, Any]:
        with self._state_lock:
            had_route = self.active_route is not None
            self.active_route = None
            self.target_map_xy = None
            self.mission_id = None
            uav_map = self._ros_state.get("uav_map_xy")
        current = list(uav_map) if uav_map else None
        dispatched = False
        detail = "dry_run"
        if self.on_cancel is not None:
            try:
                self._call_hook(
                    self.on_cancel,
                    {
                        "reason": str(reason or "web_stop"),
                        "uav_map_xy": current,
                        "cancelled": had_route,
                    },
                )
                dispatched, detail = True, "callback"
            except Exception as exc:
                dispatched, detail = False, "callback_error: {}".format(exc)
        elif self._ros_bridge is not None:
            if self._ros_bridge.connected:
                try:
                    self._ros_bridge.cancel(current)
                    dispatched, detail = True, "ros"
                except Exception as exc:
                    dispatched, detail = False, "ros_publish_error: {}".format(exc)
            else:
                detail = "ros_not_connected: {}".format(self._ros_bridge.error or "initializing")
        return {
            "ok": True,
            "cancelled": bool(had_route),
            "dispatched": bool(dispatched),
            "dispatch": detail,
            "reason": str(reason or "web_stop"),
        }

    # ------------------------------------------------------------------
    # HTTP lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._httpd is not None:
            return
        httpd = _DemoHTTPServer((self.host, self.port), _RouteRequestHandler)
        httpd.demo_server = self  # type: ignore[attr-defined]
        self._httpd = httpd
        self.server_port = int(httpd.server_address[1])
        display_host = "127.0.0.1" if self.host in ("", "0.0.0.0") else self.host
        self.url = "http://%s:%d" % (display_host, self.server_port)
        thread = threading.Thread(
            target=httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="callis-sam-road-demo",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        if self._ros_bridge is not None:
            self._ros_bridge.start()

    def stop(self) -> None:
        if self._ros_bridge is not None:
            self._ros_bridge.stop()
        httpd = self._httpd
        thread = self._thread
        self._httpd = None
        self._thread = None
        if httpd is None:
            return
        try:
            httpd.shutdown()
        finally:
            httpd.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve interactive SAM-Road global mission web console."
    )
    parser.add_argument("--route-config", type=Path, default=_DEFAULT_ROUTE_CONFIG)
    parser.add_argument("--road-graph", type=Path, default=None)
    parser.add_argument("--satellite-image", type=Path, default=None)
    parser.add_argument("--road-prob", type=Path, default=None)
    parser.add_argument("--road-mask", type=Path, default=None)
    parser.add_argument("--status-file", type=Path, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8087)
    parser.add_argument("--interactive", action="store_true", default=False)
    parser.add_argument("--map-origin-x", type=float, default=3.0)
    parser.add_argument("--map-origin-y", type=float, default=0.0)
    parser.add_argument("--altitude", type=float, default=7.0)
    parser.add_argument("--ros-bridge", action="store_true", default=False)
    args = parser.parse_args(argv)

    route_config = Path(args.route_config)
    if args.road_graph is None and (not route_config.is_file() or args.interactive):
        args.road_graph = _DEFAULT_ROAD_GRAPH

    server = SamRoadDemoServer(
        route_config=args.route_config,
        host=args.host,
        port=args.port,
        road_graph=args.road_graph,
        satellite_image=args.satellite_image,
        road_prob=args.road_prob,
        road_mask=args.road_mask,
        status_file=args.status_file,
        interactive=args.interactive,
        map_origin_x=args.map_origin_x,
        map_origin_y=args.map_origin_y,
        altitude=args.altitude,
        ros_bridge=args.ros_bridge,
    )
    stop_event = threading.Event()

    def _on_signal(signum, frame):
        stop_event.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    server.start()
    print("SAM-Road global mission web server listening on {}".format(server.url), flush=True)
    if args.ros_bridge:
        print("ROS bridge enabled (lazy rospy init in background thread).", flush=True)
    try:
        while not stop_event.is_set():
            stop_event.wait(0.5)
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())