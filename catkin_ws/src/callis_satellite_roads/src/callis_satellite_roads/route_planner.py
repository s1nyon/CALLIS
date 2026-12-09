"""Point-to-point shortest-path planning on a SAM-Road road graph.

This module is deliberately dependency-free (Python standard library only) and
contains no ROS imports.  It consumes the JSON payload exported by the
``extract_road_graph`` / SAM-Road pipeline::

    {
      "nodes": [{"node_id": 0, "x_m": 1.0, "y_m": 2.0}, ...],
      "edges": [{"edge_id": 0, "start_node": 0, "end_node": 1,
                 "polyline_xy_m": [[x, y], ...]}, ...]
    }

The planner snaps arbitrary start/goal points onto the closest road edge,
temporarily splits those edges at the projections, runs Dijkstra, and returns
the road-following route in both the Gazebo/satellite world frame (the native
frame of ``road_graph.json``) and ``callis_map`` (``world - map_origin_xy``).
"""

from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Hashable, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = ["SamRoadRouteResult", "SamRoadRoutePlanner"]

Point = Tuple[float, float]
Waypoint = Tuple[float, float, float, float]

_EPS = 1e-9
_MERGE_EPS = 1e-7
_START_NODE: Hashable = ("__sam_road_planner_start__",)
_GOAL_NODE: Hashable = ("__sam_road_planner_goal__",)


@dataclass
class SamRoadRouteResult:
    """Result of a single point-to-point route plan.

    ``waypoints_*`` entries are ``(x, y, z, yaw_rad)`` tuples.  ``polyline_*``
    entries are ``(x, y)`` tuples.  ``total_length_m`` is the length of the
    complete returned polyline (including any start/goal connector) whereas
    ``road_length_m`` is the length of the portion actually travelled on the
    road graph.
    """

    ok: bool
    reason: str
    waypoints_map: List[Waypoint]
    waypoints_world: List[Waypoint]
    polyline_world: List[Point]
    polyline_map: List[Point]
    snapped_start_world: Point
    snapped_goal_world: Point
    total_length_m: float
    road_length_m: float
    used_graph: bool

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain dictionary suitable for JSON serialisation."""
        return {
            "ok": self.ok,
            "reason": self.reason,
            "waypoints_map": self.waypoints_map,
            "waypoints_world": self.waypoints_world,
            "polyline_world": self.polyline_world,
            "polyline_map": self.polyline_map,
            "snapped_start_world": self.snapped_start_world,
            "snapped_goal_world": self.snapped_goal_world,
            "total_length_m": self.total_length_m,
            "road_length_m": self.road_length_m,
            "used_graph": self.used_graph,
        }


def _dist(a: Point, b: Point) -> float:
    return math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))


def _coerce_xy(value: Any) -> Optional[Point]:
    """Convert a tuple/list/mapping to a finite ``(x, y)`` point."""
    try:
        if isinstance(value, Mapping):
            if "x" in value and "y" in value:
                x, y = float(value["x"]), float(value["y"])
            elif "x_m" in value and "y_m" in value:
                x, y = float(value["x_m"]), float(value["y_m"])
            else:
                return None
        else:
            if len(value) < 2:  # type: ignore[arg-type]
                return None
            x, y = float(value[0]), float(value[1])  # type: ignore[index]
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return x, y


def _clean_points(raw: Any) -> List[Point]:
    """Parse a polyline, dropping malformed entries and duplicate vertices."""
    points: List[Point] = []
    if not isinstance(raw, (list, tuple)):
        return points
    for item in raw:
        xy = _coerce_xy(item)
        if xy is None:
            continue
        if points and _dist(points[-1], xy) <= _MERGE_EPS:
            continue
        points.append(xy)
    return points


def _project_on_segment(a: Point, b: Point, p: Point) -> Tuple[Point, float, float]:
    """Project ``p`` onto segment ``a-b``.

    Returns ``(projected_point, t, distance)`` where ``t`` is clipped to [0, 1].
    """
    ax, ay = a
    bx, by = b
    px, py = p
    dx = bx - ax
    dy = by - ay
    den = dx * dx + dy * dy
    if den <= _EPS:
        return a, 0.0, _dist(a, p)
    t = ((px - ax) * dx + (py - ay) * dy) / den
    t = max(0.0, min(1.0, t))
    q = (ax + t * dx, ay + t * dy)
    return q, t, _dist(q, p)


def _dedupe_points(points: Iterable[Point], tolerance: float = _MERGE_EPS) -> List[Point]:
    out: List[Point] = []
    for point in points:
        if out and _dist(out[-1], point) <= tolerance:
            continue
        out.append((float(point[0]), float(point[1])))
    return out


def _heading(a: Point, b: Point) -> float:
    return math.atan2(float(b[1]) - float(a[1]), float(b[0]) - float(a[0]))


class SamRoadRoutePlanner:
    """Shortest-path UAV global planner over a SAM-Road ``road_graph.json``.

    Parameters
    ----------
    road_graph_data:
        Parsed road-graph dictionary with ``nodes`` and ``edges``.
    map_origin_xy:
        Offset of the ``callis_map`` frame inside the Gazebo world frame.
        ``world = map + origin`` and ``map = world - origin``.
    """

    def __init__(
        self,
        road_graph_data: dict,
        map_origin_xy: Tuple[float, float] = (3.0, 0.0),
    ) -> None:
        self.road_graph_data: Mapping[str, Any] = (
            road_graph_data if isinstance(road_graph_data, Mapping) else {}
        )
        try:
            ox = float(map_origin_xy[0])
            oy = float(map_origin_xy[1])
        except (TypeError, ValueError, IndexError):
            ox, oy = 3.0, 0.0
        if not (math.isfinite(ox) and math.isfinite(oy)):
            ox, oy = 3.0, 0.0
        self.map_origin_xy: Point = (ox, oy)

        # Node values are coordinates in callis_map.  Edge endpoints refer to
        # those canonical node keys.
        self._nodes: Dict[Hashable, Point] = {}
        # Each edge stores the exact arc-length prefix sums so a projection can
        # be converted to an exact along-edge split.
        self._edges: List[Dict[str, Any]] = []
        self._load_graph()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def from_json(
        cls,
        path: Any,
        map_origin_xy: Tuple[float, float] = (3.0, 0.0),
    ) -> "SamRoadRoutePlanner":
        graph_path = Path(path)
        with graph_path.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
        if not isinstance(data, dict):
            raise ValueError("road_graph.json root must be a JSON object")
        return cls(data, map_origin_xy=map_origin_xy)

    @property
    def num_nodes(self) -> int:
        return len(self._nodes)

    @property
    def num_edges(self) -> int:
        return len(self._edges)

    @staticmethod
    def _node_key(value: Any) -> Hashable:
        if value is None:
            return ("__missing_node__",)
        try:
            hash(value)
        except TypeError:
            return ("__unhashable_node__", repr(value))
        return value

    def _load_graph(self) -> None:
        raw_nodes = self.road_graph_data.get("nodes") or []
        if isinstance(raw_nodes, Mapping):
            node_items: Iterable[Any] = raw_nodes.values()
        else:
            node_items = raw_nodes
        for index, node in enumerate(node_items):
            if not isinstance(node, Mapping):
                continue
            raw_id = node.get("node_id", node.get("id", index))
            key = self._node_key(raw_id)
            xy = _coerce_xy([node.get("x_m"), node.get("y_m")])
            if xy is None or key in self._nodes:
                continue
            self._nodes[key] = xy

        raw_edges = self.road_graph_data.get("edges") or []
        if isinstance(raw_edges, Mapping):
            edge_items: Iterable[Any] = raw_edges.values()
        else:
            edge_items = raw_edges

        for index, edge in enumerate(edge_items):
            if not isinstance(edge, Mapping):
                continue

            u = self._node_key(edge.get("start_node", edge.get("u", edge.get("source"))))
            v = self._node_key(edge.get("end_node", edge.get("v", edge.get("target"))))
            if u == ("__missing_node__",):
                u = ("__edge_u__", index)
            if v == ("__missing_node__",):
                v = ("__edge_v__", index)

            start_xy = self._nodes.get(u)
            end_xy = self._nodes.get(v)
            points = _clean_points(
                edge.get("polyline_xy_m", edge.get("points", edge.get("polyline")))
            )

            # Requirement: an unusable/missing polyline falls back to the two
            # endpoint node coordinates.
            if len(points) < 2:
                if start_xy is not None and end_xy is not None:
                    points = [start_xy, end_xy]
                else:
                    continue

            points = _dedupe_points(points)
            if len(points) < 2:
                continue

            # Keep topology usable even if the node list omitted a referenced
            # endpoint: infer it from the polyline ends.
            if u not in self._nodes:
                self._nodes[u] = points[0]
                start_xy = points[0]
            if v not in self._nodes:
                self._nodes[v] = points[-1]
                end_xy = points[-1]

            cumulative = [0.0]
            for point_index in range(1, len(points)):
                cumulative.append(cumulative[-1] + _dist(points[point_index - 1], points[point_index]))
            length = cumulative[-1]
            if length <= _EPS:
                continue

            self._edges.append(
                {
                    "edge_id": edge.get("edge_id", index),
                    "u": u,
                    "v": v,
                    "points": points,
                    "cumulative": cumulative,
                    "length": length,
                    "start_xy": start_xy,
                    "end_xy": end_xy,
                }
            )

    # ------------------------------------------------------------------
    # Coordinate conversions
    # ------------------------------------------------------------------
    def world_to_map(self, x: float, y: float) -> Tuple[float, float]:
        return float(x) - self.map_origin_xy[0], float(y) - self.map_origin_xy[1]

    def map_to_world(self, x: float, y: float) -> Tuple[float, float]:
        return float(x) + self.map_origin_xy[0], float(y) + self.map_origin_xy[1]

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _point_at(edge: Mapping[str, Any], along: float) -> Point:
        points: Sequence[Point] = edge["points"]
        cumulative: Sequence[float] = edge["cumulative"]
        length = float(edge["length"])
        if along <= _EPS:
            return points[0]
        if along >= length - _EPS:
            return points[-1]
        for index in range(len(points) - 1):
            c0 = cumulative[index]
            c1 = cumulative[index + 1]
            if c0 - _EPS <= along <= c1 + _EPS:
                span = c1 - c0
                t = 0.0 if span <= _EPS else (along - c0) / span
                return (
                    points[index][0] + (points[index + 1][0] - points[index][0]) * t,
                    points[index][1] + (points[index + 1][1] - points[index][1]) * t,
                )
        return points[-1]

    @classmethod
    def _slice_edge(cls, edge: Mapping[str, Any], c0: float, c1: float) -> List[Point]:
        """Return the polyline between two arc-length positions on an edge."""
        if c0 > c1:
            c0, c1 = c1, c0
        points: Sequence[Point] = edge["points"]
        cumulative: Sequence[float] = edge["cumulative"]
        sliced: List[Point] = [cls._point_at(edge, c0)]
        for point, along in zip(points, cumulative):
            if c0 + _MERGE_EPS < along < c1 - _MERGE_EPS:
                sliced.append(point)
        sliced.append(cls._point_at(edge, c1))
        return _dedupe_points(sliced)

    def _nearest_snap(self, point: Point) -> Optional[Dict[str, Any]]:
        """Project ``point`` onto the closest segment of every road edge."""
        best: Optional[Dict[str, Any]] = None
        for edge_index, edge in enumerate(self._edges):
            points: Sequence[Point] = edge["points"]
            cumulative: Sequence[float] = edge["cumulative"]
            for seg_index in range(len(points) - 1):
                q, t, distance = _project_on_segment(points[seg_index], points[seg_index + 1], point)
                if best is not None and distance >= best["distance"] - _EPS:
                    continue
                seg_length = cumulative[seg_index + 1] - cumulative[seg_index]
                along = cumulative[seg_index] + t * seg_length
                if along <= _MERGE_EPS:
                    at_node, node = True, edge["u"]
                elif along >= edge["length"] - _MERGE_EPS:
                    at_node, node = True, edge["v"]
                else:
                    at_node, node = False, _START_NODE
                best = {
                    "edge_index": edge_index,
                    "segment_index": seg_index,
                    "t": t,
                    "point": q,
                    "along": along,
                    "distance": distance,
                    "at_node": at_node,
                    "node": node,
                }
        return best

    # ------------------------------------------------------------------
    # Temporary augmented graph + Dijkstra
    # ------------------------------------------------------------------
    @staticmethod
    def _add_bidirectional(
        adjacency: Dict[Hashable, List[Tuple[Hashable, float, List[Point]]]],
        a: Hashable,
        b: Hashable,
        points: List[Point],
        cost: Optional[float] = None,
    ) -> None:
        if len(points) < 2:
            return
        if cost is None:
            cost = sum(_dist(points[i], points[i + 1]) for i in range(len(points) - 1))
        if cost <= _EPS and a != b:
            # A zero-length connector is still useful for a snap that lands
            # exactly on an existing graph node.
            cost = 0.0
        adjacency.setdefault(a, []).append((b, cost, points))
        adjacency.setdefault(b, []).append((a, cost, list(reversed(points))))

    @staticmethod
    def _add_zero_connector(
        adjacency: Dict[Hashable, List[Tuple[Hashable, float, List[Point]]]],
        a: Hashable,
        b: Hashable,
        point: Point,
    ) -> None:
        if a == b:
            return
        connector = [point, point]
        adjacency.setdefault(a, []).append((b, 0.0, connector))
        adjacency.setdefault(b, []).append((a, 0.0, list(reversed(connector))))

    def _build_augmented_graph(
        self,
        start_snap: Mapping[str, Any],
        goal_snap: Mapping[str, Any],
    ) -> Tuple[Dict[Hashable, List[Tuple[Hashable, float, List[Point]]]], Hashable, Hashable]:
        """Split the snapped edges and return an undirected adjacency list."""
        adjacency: Dict[Hashable, List[Tuple[Hashable, float, List[Point]]]] = {}
        start_edge = int(start_snap["edge_index"])
        goal_edge = int(goal_snap["edge_index"])

        for edge_index, edge in enumerate(self._edges):
            length = float(edge["length"])
            stations: List[Tuple[float, List[Hashable]]] = [
                (0.0, [edge["u"]]),
                (length, [edge["v"]]),
            ]

            def add_station(along: float, node: Hashable) -> None:
                if along <= _MERGE_EPS:
                    along = 0.0
                elif along >= length - _MERGE_EPS:
                    along = length
                stations.append((along, [node]))

            if edge_index == start_edge:
                add_station(float(start_snap["along"]), _START_NODE)
            if edge_index == goal_edge:
                add_station(float(goal_snap["along"]), _GOAL_NODE)

            # Merge coincident stations (a projection can land exactly on an
            # endpoint) and remember all virtual/real nodes at that position.
            stations.sort(key=lambda item: item[0])
            groups: List[Tuple[float, List[Hashable]]] = []
            for along, nodes in stations:
                if groups and abs(along - groups[-1][0]) <= _MERGE_EPS:
                    groups[-1][1].extend(nodes)
                else:
                    groups.append((along, list(nodes)))

            # All nodes at one position must be freely interchangeable.
            for along, nodes in groups:
                point = self._point_at(edge, along)
                first = nodes[0]
                for node in nodes[1:]:
                    self._add_zero_connector(adjacency, first, node, point)

            # Connect consecutive positions with the exact edge sub-polyline.
            for station_index in range(len(groups) - 1):
                c0, nodes0 = groups[station_index]
                c1, nodes1 = groups[station_index + 1]
                if c1 - c0 <= _MERGE_EPS:
                    continue
                self._add_bidirectional(
                    adjacency,
                    nodes0[0],
                    nodes1[0],
                    self._slice_edge(edge, c0, c1),
                    cost=c1 - c0,
                )

            # When both projections lie on this edge, the sorted station chain
            # already contains the direct sub-polyline between them.  Also add
            # an explicit direct link (it is a no-op if it is already adjacent)
            # so the same-edge case never depends on endpoint connectivity.
            if edge_index == start_edge and edge_index == goal_edge:
                s_along = float(start_snap["along"])
                g_along = float(goal_snap["along"])
                if abs(s_along - g_along) > _MERGE_EPS:
                    self._add_bidirectional(
                        adjacency,
                        _START_NODE,
                        _GOAL_NODE,
                        self._slice_edge(edge, s_along, g_along),
                        cost=abs(s_along - g_along),
                    )

        return adjacency, _START_NODE, _GOAL_NODE

    @staticmethod
    def _dijkstra(
        adjacency: Mapping[Hashable, Sequence[Tuple[Hashable, float, List[Point]]]],
        start: Hashable,
        goal: Hashable,
    ) -> Optional[Tuple[List[Point], float]]:
        if start == goal:
            return [], 0.0

        distances: Dict[Hashable, float] = {start: 0.0}
        previous: Dict[Hashable, Tuple[Hashable, List[Point]]] = {}
        heap: List[Tuple[float, int, Hashable]] = [(0.0, 0, start)]
        counter = 1
        found = False

        while heap:
            cost, _, node = heapq.heappop(heap)
            if cost > distances.get(node, math.inf) + _EPS:
                continue
            if node == goal:
                found = True
                break
            for neighbor, step, segment in adjacency.get(node, ()):
                new_cost = cost + float(step)
                if new_cost + _EPS < distances.get(neighbor, math.inf):
                    distances[neighbor] = new_cost
                    previous[neighbor] = (node, segment)
                    heapq.heappush(heap, (new_cost, counter, neighbor))
                    counter += 1

        if not found:
            return None

        segments: List[List[Point]] = []
        cursor = goal
        guard = 0
        while cursor != start:
            if cursor not in previous or guard > len(adjacency) + 4:
                return None
            parent, segment = previous[cursor]
            segments.append(segment)
            cursor = parent
            guard += 1
        segments.reverse()

        merged: List[Point] = []
        for segment in segments:
            if not merged:
                merged.extend(segment)
            elif _dist(merged[-1], segment[0]) <= _MERGE_EPS:
                merged.extend(segment[1:])
            else:
                merged.extend(segment)
        return _dedupe_points(merged), distances[goal]

    # ------------------------------------------------------------------
    # Waypoint post-processing
    # ------------------------------------------------------------------
    @staticmethod
    def _simplify_collinear(points: Sequence[Point], min_turn_deg: float = 12.0) -> List[Point]:
        """Drop interior vertices whose direction change is below 12 degrees."""
        if len(points) <= 2:
            return [(float(p[0]), float(p[1])) for p in points]
        out: List[Point] = [(float(points[0][0]), float(points[0][1]))]
        threshold = math.radians(max(0.0, float(min_turn_deg)))
        for index in range(1, len(points) - 1):
            prev = points[index - 1]
            current = points[index]
            nxt = points[index + 1]
            ax, ay = current[0] - prev[0], current[1] - prev[1]
            bx, by = nxt[0] - current[0], nxt[1] - current[1]
            na = math.hypot(ax, ay)
            nb = math.hypot(bx, by)
            if na <= _MERGE_EPS or nb <= _MERGE_EPS:
                continue
            turn = abs(math.atan2(ax * by - ay * bx, ax * bx + ay * by))
            if turn + 1e-12 >= threshold:
                out.append((float(current[0]), float(current[1])))
        out.append((float(points[-1][0]), float(points[-1][1])))
        return out

    @staticmethod
    def _subdivide(points: Sequence[Point], max_segment_m: float) -> List[Point]:
        if len(points) <= 1:
            return [(float(p[0]), float(p[1])) for p in points]
        max_segment = float(max_segment_m)
        if not math.isfinite(max_segment) or max_segment <= _MERGE_EPS:
            max_segment = 16.0
        out: List[Point] = [(float(points[0][0]), float(points[0][1]))]
        for index in range(len(points) - 1):
            a = points[index]
            b = points[index + 1]
            leg = _dist(a, b)
            pieces = max(1, int(math.ceil((leg - _MERGE_EPS) / max_segment)))
            for piece in range(1, pieces + 1):
                t = float(piece) / float(pieces)
                point = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
                if _dist(out[-1], point) > _MERGE_EPS:
                    out.append(point)
        return out

    @staticmethod
    def _enforce_spacing(points: Sequence[Point], min_spacing_m: float) -> List[Point]:
        if not points:
            return []
        if len(points) == 1:
            return [(float(points[0][0]), float(points[0][1]))]
        spacing = float(min_spacing_m)
        if not math.isfinite(spacing) or spacing < 0.0:
            spacing = 0.0
        out: List[Point] = [(float(points[0][0]), float(points[0][1]))]
        for point in points[1:-1]:
            if _dist(out[-1], point) + _EPS >= spacing:
                out.append((float(point[0]), float(point[1])))
        final = (float(points[-1][0]), float(points[-1][1]))
        if _dist(out[-1], final) > _MERGE_EPS:
            # The terminal point is always retained; a short final leg is fine.
            out.append(final)
        return out

    # ------------------------------------------------------------------
    # Result assembly
    # ------------------------------------------------------------------
    def _result(
        self,
        ok: bool,
        reason: str,
        route_world: Sequence[Point],
        snapped_start_world: Point,
        snapped_goal_world: Point,
        request_start_world: Point,
        altitude_m: float,
        max_segment_m: float,
        min_waypoint_spacing_m: float,
        road_length_m: float,
        used_graph: bool,
    ) -> SamRoadRouteResult:
        polyline_world = _dedupe_points(route_world)
        if len(polyline_world) < 2:
            polyline_world = [polyline_world[0], polyline_world[0]] if polyline_world else []

        total_length = sum(
            _dist(polyline_world[i], polyline_world[i + 1])
            for i in range(len(polyline_world) - 1)
        )

        waypoint_points = self._simplify_collinear(polyline_world)
        waypoint_points = self._subdivide(waypoint_points, max_segment_m)
        if len(waypoint_points) >= 2 and _dist(waypoint_points[0], request_start_world) <= 2.0:
            waypoint_points = waypoint_points[1:]
        waypoint_points = self._enforce_spacing(waypoint_points, min_waypoint_spacing_m)
        if not waypoint_points and polyline_world:
            waypoint_points = [polyline_world[-1]]

        waypoints_world: List[Waypoint] = []
        for index, point in enumerate(waypoint_points):
            if index + 1 < len(waypoint_points):
                yaw = _heading(point, waypoint_points[index + 1])
            elif len(waypoint_points) >= 2:
                yaw = _heading(waypoint_points[index - 1], point)
            else:
                yaw = 0.0
            waypoints_world.append(
                (
                    float(point[0]),
                    float(point[1]),
                    float(altitude_m),
                    float(yaw),
                )
            )

        polyline_map = [self.world_to_map(point[0], point[1]) for point in polyline_world]
        waypoints_map = [
            (
                self.world_to_map(point[0], point[1])[0],
                self.world_to_map(point[0], point[1])[1],
                point[2],
                point[3],
            )
            for point in waypoints_world
        ]

        return SamRoadRouteResult(
            ok=bool(ok),
            reason=str(reason),
            waypoints_map=waypoints_map,
            waypoints_world=waypoints_world,
            polyline_world=polyline_world,
            polyline_map=polyline_map,
            snapped_start_world=(float(snapped_start_world[0]), float(snapped_start_world[1])),
            snapped_goal_world=(float(snapped_goal_world[0]), float(snapped_goal_world[1])),
            total_length_m=float(total_length),
            road_length_m=float(road_length_m),
            used_graph=bool(used_graph),
        )

    def _failed_result(self, reason: str, point_world: Optional[Point] = None) -> SamRoadRouteResult:
        start = point_world if point_world is not None else self.map_origin_xy
        return SamRoadRouteResult(
            ok=False,
            reason=reason,
            waypoints_map=[],
            waypoints_world=[],
            polyline_world=[],
            polyline_map=[],
            snapped_start_world=(float(start[0]), float(start[1])),
            snapped_goal_world=(float(start[0]), float(start[1])),
            total_length_m=0.0,
            road_length_m=0.0,
            used_graph=False,
        )

    @staticmethod
    def _coerce_positive(value: float, default: float) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(result) or result <= 0.0:
            return default
        return result

    # ------------------------------------------------------------------
    # Public planning API
    # ------------------------------------------------------------------
    def plan_map(
        self,
        start_map_xy: Any,
        goal_map_xy: Any,
        altitude_m: float = 7.0,
        max_segment_m: float = 16.0,
        min_waypoint_spacing_m: float = 4.0,
        direct_fallback_dist_m: float = 12.0,
    ) -> SamRoadRouteResult:
        start_map = _coerce_xy(start_map_xy)
        goal_map = _coerce_xy(goal_map_xy)
        if start_map is None:
            return self._failed_result("invalid_start_coordinate")
        if goal_map is None:
            return self._failed_result("invalid_goal_coordinate", self.map_to_world(*start_map))
        return self.plan_world(
            self.map_to_world(*start_map),
            self.map_to_world(*goal_map),
            altitude_m=altitude_m,
            max_segment_m=max_segment_m,
            min_waypoint_spacing_m=min_waypoint_spacing_m,
            direct_fallback_dist_m=direct_fallback_dist_m,
        )

    def plan_world(
        self,
        start_world_xy: Any,
        goal_world_xy: Any,
        altitude_m: float = 7.0,
        max_segment_m: float = 16.0,
        min_waypoint_spacing_m: float = 4.0,
        direct_fallback_dist_m: float = 12.0,
    ) -> SamRoadRouteResult:
        start_world = _coerce_xy(start_world_xy)
        goal_world = _coerce_xy(goal_world_xy)
        if start_world is None:
            return self._failed_result("invalid_start_coordinate")
        if goal_world is None:
            return self._failed_result("invalid_goal_coordinate", start_world)

        try:
            altitude = float(altitude_m)
        except (TypeError, ValueError):
            altitude = 7.0
        if not math.isfinite(altitude):
            altitude = 7.0
        max_segment = self._coerce_positive(max_segment_m, 16.0)
        try:
            min_spacing = float(min_waypoint_spacing_m)
        except (TypeError, ValueError):
            min_spacing = 4.0
        if not math.isfinite(min_spacing) or min_spacing < 0.0:
            min_spacing = 4.0
        try:
            fallback_dist = float(direct_fallback_dist_m)
        except (TypeError, ValueError):
            fallback_dist = 12.0
        if not math.isfinite(fallback_dist) or fallback_dist < 0.0:
            fallback_dist = 12.0

        straight_dist = _dist(start_world, goal_world)

        # Degenerate start == goal: return a valid, zero-length hold route.
        if straight_dist <= _MERGE_EPS:
            snaps = self._nearest_snap(start_world)
            snap_world = snaps["point"] if snaps is not None else start_world
            return self._result(
                ok=True,
                reason="degenerate_start_equals_goal",
                route_world=[start_world, start_world],
                snapped_start_world=snap_world,
                snapped_goal_world=snap_world,
                request_start_world=start_world,
                altitude_m=altitude,
                max_segment_m=max_segment,
                min_waypoint_spacing_m=min_spacing,
                road_length_m=0.0,
                used_graph=False,
            )

        if not self._edges:
            return self._result(
                ok=True,
                reason="direct_fallback_no_edges",
                route_world=[start_world, goal_world],
                snapped_start_world=start_world,
                snapped_goal_world=goal_world,
                request_start_world=start_world,
                altitude_m=altitude,
                max_segment_m=max_segment,
                min_waypoint_spacing_m=min_spacing,
                road_length_m=0.0,
                used_graph=False,
            )

        start_snap = self._nearest_snap(start_world)
        goal_snap = self._nearest_snap(goal_world)
        if start_snap is None or goal_snap is None:
            return self._result(
                ok=True,
                reason="direct_fallback_no_snap",
                route_world=[start_world, goal_world],
                snapped_start_world=start_world,
                snapped_goal_world=goal_world,
                request_start_world=start_world,
                altitude_m=altitude,
                max_segment_m=max_segment,
                min_waypoint_spacing_m=min_spacing,
                road_length_m=0.0,
                used_graph=False,
            )

        snapped_start_world: Point = start_snap["point"]
        snapped_goal_world: Point = goal_snap["point"]

        fallback_reason: Optional[str] = None
        if straight_dist <= fallback_dist + _EPS:
            fallback_reason = "direct_fallback_short_distance"
        elif (
            float(start_snap["distance"]) + float(goal_snap["distance"])
            > 1.5 * straight_dist + 20.0
        ):
            fallback_reason = "direct_fallback_snap_distance_too_large"

        if fallback_reason is not None:
            return self._result(
                ok=True,
                reason=fallback_reason,
                route_world=[start_world, goal_world],
                snapped_start_world=snapped_start_world,
                snapped_goal_world=snapped_goal_world,
                request_start_world=start_world,
                altitude_m=altitude,
                max_segment_m=max_segment,
                min_waypoint_spacing_m=min_spacing,
                road_length_m=0.0,
                used_graph=False,
            )

        adjacency, search_start, search_goal = self._build_augmented_graph(start_snap, goal_snap)
        dijkstra_result = self._dijkstra(adjacency, search_start, search_goal)
        if dijkstra_result is None:
            return self._result(
                ok=True,
                reason="direct_fallback_no_path",
                route_world=[start_world, goal_world],
                snapped_start_world=snapped_start_world,
                snapped_goal_world=snapped_goal_world,
                request_start_world=start_world,
                altitude_m=altitude,
                max_segment_m=max_segment,
                min_waypoint_spacing_m=min_spacing,
                road_length_m=0.0,
                used_graph=False,
            )

        road_points, road_length = dijkstra_result
        if not road_points:
            road_points = [snapped_start_world, snapped_goal_world]

        route_world: List[Point] = []
        if _dist(road_points[0], snapped_start_world) > _MERGE_EPS:
            route_world.append(snapped_start_world)
        route_world.extend(road_points)
        if _dist(route_world[-1], snapped_goal_world) > _MERGE_EPS:
            route_world.append(snapped_goal_world)

        if _dist(start_world, snapped_start_world) > 1.5:
            route_world.insert(0, start_world)
        if _dist(goal_world, snapped_goal_world) > 1.5:
            route_world.append(goal_world)

        return self._result(
            ok=True,
            reason="graph_shortest_path",
            route_world=route_world,
            snapped_start_world=snapped_start_world,
            snapped_goal_world=snapped_goal_world,
            request_start_world=start_world,
            altitude_m=altitude,
            max_segment_m=max_segment,
            min_waypoint_spacing_m=min_spacing,
            road_length_m=road_length,
            used_graph=True,
        )