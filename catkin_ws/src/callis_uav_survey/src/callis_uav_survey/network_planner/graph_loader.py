"""Load and normalise a road-network graph exported by the satellite-road extractor.

The JSON contract is intentionally small::

    {"schema_version": 1, "frame_id": "callis_map", "extractor": "sam_road",
     "metadata": {...},
     "nodes": [{"node_id", "x_m", "y_m", "kind", "confidence"}, ...],
     "edges": [{"edge_id", "start_node", "end_node", "polyline_xy_m",
                "length_m", "width_m", "confidence"}, ...]}

This module is ROS-free: only the standard library is used.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

Point = tuple[float, float]


@dataclass
class PlannerNode:
    """A road-graph vertex in the map frame."""

    node_id: int
    x_m: float
    y_m: float
    kind: str
    confidence: float

    @property
    def xy_m(self) -> Point:
        return (self.x_m, self.y_m)


@dataclass
class PlannerEdge:
    """An undirected road segment with its (simplified) centreline."""

    edge_id: int
    start_node: int
    end_node: int
    polyline_xy_m: list[Point]
    width_m: float
    confidence: float
    length_m: float


@dataclass
class NetworkGraph:
    """A filtered, optionally simplified road network."""

    nodes: dict[int, PlannerNode]
    edges: list[PlannerEdge]
    frame_id: str
    extractor: str
    metadata: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def polyline_length(points: Sequence[Point]) -> float:
    """Euclidean length of an open polyline."""
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))


def segment_distance(point: Point, a: Point, b: Point) -> float:
    """Shortest distance from ``point`` to the segment ``a -> b``."""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom <= 1e-18:
        return math.hypot(point[0] - ax, point[1] - ay)
    t = ((point[0] - ax) * dx + (point[1] - ay) * dy) / denom
    t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
    return math.hypot(point[0] - (ax + t * dx), point[1] - (ay + t * dy))


def _rdp(points: list[Point], tolerance_m: float) -> list[Point]:
    """Ramer-Douglas-Peucker, keeping the first and last vertices verbatim."""
    if len(points) <= 2 or tolerance_m <= 0.0:
        return list(points)

    keep = [False] * len(points)
    keep[0] = keep[-1] = True
    stack: list[tuple[int, int]] = [(0, len(points) - 1)]

    while stack:
        first, last = stack.pop()
        if last <= first + 1:
            continue
        a, b = points[first], points[last]
        worst_idx, worst_dist = -1, -1.0
        for idx in range(first + 1, last):
            dist = segment_distance(points[idx], a, b)
            if dist > worst_dist:
                worst_idx, worst_dist = idx, dist
        if worst_dist > tolerance_m:
            keep[worst_idx] = True
            stack.append((first, worst_idx))
            stack.append((worst_idx, last))

    return [p for p, kept in zip(points, keep) if kept]


def simplify_polyline(points: Sequence[Point], tolerance_m: float = 2.5) -> list[Point]:
    """Simplify a polyline with RDP while preserving its exact endpoints."""
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) <= 2:
        return pts
    return _rdp(pts, float(tolerance_m))


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def _parse_nodes(raw_nodes: Iterable[dict]) -> dict[int, PlannerNode]:
    nodes: dict[int, PlannerNode] = {}
    for item in raw_nodes:
        try:
            node = PlannerNode(
                node_id=int(item["node_id"]),
                x_m=float(item["x_m"]),
                y_m=float(item["y_m"]),
                kind=str(item.get("kind", "unknown")),
                confidence=float(item.get("confidence", 1.0)),
            )
        except (KeyError, TypeError, ValueError):
            continue
        if node.node_id not in nodes:
            nodes[node.node_id] = node
    return nodes


def _parse_edges(
    raw_edges: Iterable[dict],
    nodes: dict[int, PlannerNode],
    min_edge_confidence: float,
    simplify_tolerance_m: float,
) -> list[PlannerEdge]:
    edges: list[PlannerEdge] = []
    for item in raw_edges:
        try:
            edge_id = int(item["edge_id"])
            start = int(item["start_node"])
            end = int(item["end_node"])
            confidence = float(item.get("confidence", 1.0))
        except (KeyError, TypeError, ValueError):
            continue
        if confidence < min_edge_confidence:
            continue
        if start not in nodes or end not in nodes or start == end:
            continue

        raw_points = item.get("polyline_xy_m") or []
        points: list[Point] = []
        for xy in raw_points:
            try:
                points.append((float(xy[0]), float(xy[1])))
            except (IndexError, TypeError, ValueError):
                continue

        # Endpoints are authoritative: snap the truncated polyline onto them.
        if len(points) < 2:
            points = [nodes[start].xy_m, nodes[end].xy_m]
        else:
            points[0] = nodes[start].xy_m
            points[-1] = nodes[end].xy_m

        points = simplify_polyline(points, simplify_tolerance_m)
        length_m = polyline_length(points)
        if length_m <= 1e-6:
            continue

        edges.append(
            PlannerEdge(
                edge_id=edge_id,
                start_node=start,
                end_node=end,
                polyline_xy_m=points,
                width_m=float(item.get("width_m", 0.0) or 0.0),
                confidence=confidence,
                length_m=length_m,
            )
        )
    return edges


# --------------------------------------------------------------------------- #
# Connected components
# --------------------------------------------------------------------------- #
class _UnionFind:
    def __init__(self) -> None:
        self._parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        parent = self._parent.setdefault(x, x)
        while parent != x:
            self._parent[x] = self._parent[parent]
            x = parent
            parent = self._parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[rb] = ra


def _components(nodes: dict[int, PlannerNode], edges: Sequence[PlannerEdge]) -> list[dict]:
    """Group edges into connected components (isolated nodes are ignored)."""
    uf = _UnionFind()
    for node_id in nodes:
        uf.find(node_id)
    for edge in edges:
        uf.union(edge.start_node, edge.end_node)

    groups: dict[int, dict] = {}
    for edge in edges:
        root = uf.find(edge.start_node)
        groups.setdefault(
            root,
            {"node_ids": set(), "edges": [], "length_m": 0.0, "distance_m": math.inf},
        )
        group = groups[root]
        group["edges"].append(edge)
        group["node_ids"].update((edge.start_node, edge.end_node))
        group["length_m"] += edge.length_m
    return list(groups.values())


def _component_distance(group: dict, point: Point) -> float:
    """Minimum distance from ``point`` to any segment of a component's edges."""
    best = math.inf
    for edge in group["edges"]:
        pts = edge.polyline_xy_m
        for a, b in zip(pts, pts[1:]):
            best = min(best, segment_distance(point, a, b))
    return best


# --------------------------------------------------------------------------- #
# Public loader
# --------------------------------------------------------------------------- #
def load_road_graph(
    path: Path,
    min_edge_confidence: float = 0.0,
    simplify_tolerance_m: float = 2.5,
    takeoff_xy_m: tuple[float, float] = (3.0, 0.0),
    keep_connected_component: bool = True,
) -> NetworkGraph:
    """Load ``path`` and return a filtered, simplified, length-consistent graph.

    Edges below ``min_edge_confidence`` are dropped, interior polyline vertices
    are simplified with RDP while the exact endpoints are preserved, and
    ``length_m`` is recomputed from the resulting polyline.

    When ``keep_connected_component`` is true and the network has several
    components, the one whose edges pass closest to ``takeoff_xy_m`` is kept
    (ties are broken by preferring the component with the greater total road
    length). Nodes left without edges are pruned from the result.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    nodes = _parse_nodes(raw.get("nodes") or [])
    edges = _parse_edges(
        raw.get("edges") or [],
        nodes,
        float(min_edge_confidence),
        float(simplify_tolerance_m),
    )

    metadata = dict(raw.get("metadata") or {})
    metadata.setdefault("schema_version", raw.get("schema_version"))
    summary = raw.get("summary")
    if isinstance(summary, dict):
        metadata.setdefault("source_summary", summary)

    if keep_connected_component and edges:
        groups = _components(nodes, edges)
        if len(groups) > 1:
            takeoff = (float(takeoff_xy_m[0]), float(takeoff_xy_m[1]))
            for group in groups:
                group["distance_m"] = _component_distance(group, takeoff)
            keep = min(groups, key=lambda g: (g["distance_m"], -g["length_m"]))
            edges = keep["edges"]
            nodes = {nid: nodes[nid] for nid in keep["node_ids"]}

    if not keep_connected_component and edges:
        used = {nid for edge in edges for nid in (edge.start_node, edge.end_node)}
        nodes = {nid: node for nid, node in nodes.items() if nid in used}

    metadata["num_input_nodes"] = len(raw.get("nodes") or [])
    metadata["num_input_edges"] = len(raw.get("edges") or [])
    metadata["num_nodes"] = len(nodes)
    metadata["num_edges"] = len(edges)
    metadata["min_edge_confidence"] = float(min_edge_confidence)
    metadata["simplify_tolerance_m"] = float(simplify_tolerance_m)

    return NetworkGraph(
        nodes=nodes,
        edges=edges,
        frame_id=str(raw.get("frame_id", "")),
        extractor=str(raw.get("extractor", "")),
        metadata=metadata,
    )