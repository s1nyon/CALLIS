"""Chinese-Postman coverage ordering over an undirected road network.

Given a :class:`~.graph_loader.NetworkGraph` in which every road edge must be
flown at least once, :func:`plan_eulerian_coverage` returns a closed tour that
starts and ends at the node closest to the takeoff point.  Odd-degree vertices
are paired with a minimum-weight perfect matching over shortest-path distances
and the connecting paths are flown as ``is_deadhead`` segments.

ROS-free: only the standard library is used.
"""

from __future__ import annotations

import heapq
import math
import warnings
from dataclasses import dataclass
from typing import Sequence

from .graph_loader import NetworkGraph, PlannerEdge, Point, segment_distance

_INF = math.inf


@dataclass
class TraversalSegment:
    """One directed flight leg of the closed coverage tour."""

    edge_id: int
    start_node: int
    end_node: int
    points_xy_m: list[Point]
    is_deadhead: bool
    length_m: float


@dataclass
class _EdgeInstance:
    """An edge occurrence in the Eulerian multigraph (unique or duplicated)."""

    edge_id: int
    u: int
    v: int
    points: list[Point]
    length_m: float
    is_deadhead: bool


# --------------------------------------------------------------------------- #
# Start-node selection
# --------------------------------------------------------------------------- #
def _nearest_node(graph: NetworkGraph, point: Point) -> tuple[int, float]:
    best_id, best_dist = -1, _INF
    for node in graph.nodes.values():
        dist = math.hypot(node.x_m - point[0], node.y_m - point[1])
        if dist < best_dist:
            best_id, best_dist = node.node_id, dist
    if best_id < 0:
        raise ValueError("graph contains no nodes")
    return best_id, best_dist


def _closest_edge_projection(
    graph: NetworkGraph, point: Point
) -> tuple[float, int, int, int] | None:
    """Return ``(distance, edge_id, start_node, end_node)`` for the nearest edge."""
    best: tuple[float, int, int, int] | None = None
    for edge in graph.edges:
        pts = edge.polyline_xy_m
        for a, b in zip(pts, pts[1:]):
            dist = segment_distance(point, a, b)
            if best is None or dist < best[0]:
                best = (dist, edge.edge_id, edge.start_node, edge.end_node)
    return best


def _select_start_node(graph: NetworkGraph, takeoff_xy_m: Point) -> int:
    start_id, node_dist = _nearest_node(graph, takeoff_xy_m)
    projection = _closest_edge_projection(graph, takeoff_xy_m)
    # Only override the node choice when the takeoff is much closer to an edge
    # interior than to any node (e.g. the vehicle sits mid-block).
    if projection is not None and projection[0] < 0.5 * node_dist:
        _, _, start_node, end_node = projection
        node = graph.nodes[start_node]
        other = graph.nodes[end_node]
        d_start = math.hypot(node.x_m - takeoff_xy_m[0], node.y_m - takeoff_xy_m[1])
        d_end = math.hypot(other.x_m - takeoff_xy_m[0], other.y_m - takeoff_xy_m[1])
        return start_node if d_start <= d_end else end_node
    return start_id


# --------------------------------------------------------------------------- #
# Connectivity and shortest paths
# --------------------------------------------------------------------------- #
def _adjacency(graph: NetworkGraph) -> dict[int, list[tuple[int, int, float]]]:
    """``node -> [(neighbour, edge_id, length_m), ...]`` for the unique edges."""
    adj: dict[int, list[tuple[int, int, float]]] = {nid: [] for nid in graph.nodes}
    for edge in graph.edges:
        adj.setdefault(edge.start_node, []).append((edge.end_node, edge.edge_id, edge.length_m))
        adj.setdefault(edge.end_node, []).append((edge.start_node, edge.edge_id, edge.length_m))
    return adj


def _reachable_component(
    adj: dict[int, list[tuple[int, int, float]]], start: int
) -> set[int]:
    seen = {start}
    stack = [start]
    while stack:
        node = stack.pop()
        for neighbour, _, _ in adj.get(node, ()):
            if neighbour not in seen:
                seen.add(neighbour)
                stack.append(neighbour)
    return seen


def _dijkstra(
    adj: dict[int, list[tuple[int, int, float]]], source: int
) -> tuple[dict[int, float], dict[int, tuple[int, int]]]:
    """Shortest distances and ``node -> (predecessor, edge_id)`` from ``source``."""
    dist: dict[int, float] = {source: 0.0}
    prev: dict[int, tuple[int, int]] = {}
    heap: list[tuple[float, int]] = [(0.0, source)]
    settled: set[int] = set()

    while heap:
        cost, node = heapq.heappop(heap)
        if node in settled:
            continue
        settled.add(node)
        for neighbour, edge_id, weight in adj.get(node, ()):
            new_cost = cost + weight
            if new_cost < dist.get(neighbour, _INF) - 1e-12:
                dist[neighbour] = new_cost
                prev[neighbour] = (node, edge_id)
                heapq.heappush(heap, (new_cost, neighbour))
    return dist, prev


def _path_edges(
    prev: dict[int, tuple[int, int]], source: int, target: int
) -> list[tuple[int, int, int]]:
    """Reconstruct ``[(edge_id, from_node, to_node), ...]`` for source -> target."""
    nodes = [target]
    while nodes[-1] != source:
        nodes.append(prev[nodes[-1]][0])
    nodes.reverse()
    return [
        (prev[b][1], a, b) for a, b in zip(nodes, nodes[1:])
    ]


# --------------------------------------------------------------------------- #
# Minimum-weight perfect matching on odd vertices
# --------------------------------------------------------------------------- #
def _match_odd_vertices(
    odd: Sequence[int], dist: dict[int, dict[int, float]]
) -> list[tuple[int, int]]:
    """Pair up odd-degree vertices, minimising total shortest-path distance."""
    n = len(odd)
    if n == 0:
        return []
    if n == 1:  # cannot happen for an undirected graph, but stay defensive
        return []

    if n <= 16:
        size = 1 << n
        dp = [_INF] * size
        dp[0] = 0.0
        choice: list[tuple[int, int] | None] = [None] * size
        for mask in range(size):
            if dp[mask] == _INF or mask == size - 1:
                continue
            i = 0
            while mask & (1 << i):
                i += 1
            for j in range(i + 1, n):
                if mask & (1 << j):
                    continue
                new_mask = mask | (1 << i) | (1 << j)
                cost = dp[mask] + dist[odd[i]][odd[j]]
                if cost < dp[new_mask] - 1e-12:
                    dp[new_mask] = cost
                    choice[new_mask] = (i, j)
        pairs: list[tuple[int, int]] = []
        mask = size - 1
        while mask:
            picked = choice[mask]
            if picked is None:  # pragma: no cover - guards a malformed graph
                raise ValueError("failed to match odd-degree vertices")
            i, j = picked
            pairs.append((odd[i], odd[j]))
            mask &= ~((1 << i) | (1 << j))
        return pairs

    # Greedy fallback for very large odd sets: shortest links first.
    candidates = sorted(
        (dist[a][b], i, j)
        for i, a in enumerate(odd)
        for j, b in enumerate(odd)
        if i < j
    )
    used: set[int] = set()
    pairs = []
    for _, i, j in candidates:
        if i in used or j in used:
            continue
        used.update((i, j))
        pairs.append((odd[i], odd[j]))
    return pairs


# --------------------------------------------------------------------------- #
# Hierholzer
# --------------------------------------------------------------------------- #
def _hierholzer(
    start_node: int, instances: Sequence[_EdgeInstance]
) -> list[int]:
    """Return edge-instance indices forming a closed Eulerian tour."""
    adj: dict[int, list[int]] = {}
    for index, inst in enumerate(instances):
        adj.setdefault(inst.u, []).append(index)
        if inst.v != inst.u:
            adj.setdefault(inst.v, []).append(index)

    used = [False] * len(instances)
    pointer: dict[int, int] = {}
    stack_nodes = [start_node]
    stack_edges: list[int] = []
    circuit: list[int] = []

    while stack_nodes:
        node = stack_nodes[-1]
        edges = adj.get(node, [])
        i = pointer.get(node, 0)
        while i < len(edges) and used[edges[i]]:
            i += 1
        pointer[node] = i
        if i < len(edges):
            index = edges[i]
            used[index] = True
            pointer[node] = i + 1
            stack_edges.append(index)
            inst = instances[index]
            stack_nodes.append(inst.v if inst.u == node else inst.u)
        else:
            stack_nodes.pop()
            if stack_edges:
                circuit.append(stack_edges.pop())

    if len(circuit) != len(instances):
        raise ValueError("Eulerian tour did not cover every edge instance")
    circuit.reverse()
    return circuit


# --------------------------------------------------------------------------- #
# Public planner
# --------------------------------------------------------------------------- #
def plan_eulerian_coverage(
    graph: NetworkGraph,
    takeoff_xy_m: tuple[float, float] = (3.0, 0.0),
) -> tuple[int, list[TraversalSegment], dict]:
    """Build a closed Chinese-Postman tour covering every graph edge once or more.

    The start node is the graph node nearest ``takeoff_xy_m``; if the takeoff
    projects onto an edge interior much closer than any node, the nearer
    endpoint of that edge is used instead.

    Returns ``(start_node_id, segments, stats)`` where ``stats`` contains
    ``unique_road_length_m``, ``total_tour_length_m``, ``deadhead_length_m``,
    ``deadhead_ratio``, ``num_segments`` and ``num_unique_edges_covered``.
    """
    if not graph.nodes:
        raise ValueError("graph contains no nodes")
    if not graph.edges:
        raise ValueError("graph contains no edges")

    takeoff = (float(takeoff_xy_m[0]), float(takeoff_xy_m[1]))
    start_node = _select_start_node(graph, takeoff)

    adj = _adjacency(graph)
    component = _reachable_component(adj, start_node)
    edges: list[PlannerEdge] = [
        edge
        for edge in graph.edges
        if edge.start_node in component and edge.end_node in component
    ]
    if len(edges) < len(graph.edges):
        warnings.warn(
            "road graph is disconnected; planning coverage for the "
            f"component containing node {start_node} only",
            RuntimeWarning,
        )
    if not edges:
        raise ValueError("start node has no incident edges")

    # Base instances: one per unique edge, oriented start_node -> end_node.
    instances: list[_EdgeInstance] = [
        _EdgeInstance(
            edge_id=edge.edge_id,
            u=edge.start_node,
            v=edge.end_node,
            points=list(edge.polyline_xy_m),
            length_m=edge.length_m,
            is_deadhead=False,
        )
        for edge in edges
    ]

    degree: dict[int, int] = {}
    for inst in instances:
        degree[inst.u] = degree.get(inst.u, 0) + 1
        degree[inst.v] = degree.get(inst.v, 0) + 1
    odd = sorted(node for node, deg in degree.items() if deg % 2 == 1)

    if odd:
        dist: dict[int, dict[int, float]] = {}
        prev: dict[int, dict[int, tuple[int, int]]] = {}
        for node in odd:
            dist[node], prev[node] = _dijkstra(adj, node)
        for a in odd:
            for b in odd:
                if a != b and dist[a].get(b, _INF) == _INF:
                    raise ValueError("odd-degree vertices are not mutually reachable")

        for src, dst in _match_odd_vertices(odd, dist):
            for edge_id, u, v in _path_edges(prev[src], src, dst):
                base = next(e for e in edges if e.edge_id == edge_id)
                points = (
                    list(base.polyline_xy_m)
                    if base.start_node == u
                    else list(reversed(base.polyline_xy_m))
                )
                instances.append(
                    _EdgeInstance(
                        edge_id=edge_id,
                        u=u,
                        v=v,
                        points=points,
                        length_m=base.length_m,
                        is_deadhead=True,
                    )
                )

    tour = _hierholzer(start_node, instances)

    segments: list[TraversalSegment] = []
    current = start_node
    for index in tour:
        inst = instances[index]
        if inst.u == current:
            nxt, points = inst.v, inst.points
        elif inst.v == current:
            nxt, points = inst.u, list(reversed(inst.points))
        else:  # pragma: no cover - defensive: tour must chain
            raise ValueError(f"tour discontinuity at node {current}")
        segments.append(
            TraversalSegment(
                edge_id=inst.edge_id,
                start_node=current,
                end_node=nxt,
                points_xy_m=points,
                is_deadhead=inst.is_deadhead,
                length_m=inst.length_m,
            )
        )
        current = nxt

    if segments and current != start_node:  # pragma: no cover - defensive
        raise ValueError("Eulerian tour is not closed")

    unique_length = sum(edge.length_m for edge in edges)
    total_length = sum(segment.length_m for segment in segments)
    deadhead_length = sum(s.length_m for s in segments if s.is_deadhead)

    stats = {
        "unique_road_length_m": unique_length,
        "total_tour_length_m": total_length,
        "deadhead_length_m": deadhead_length,
        "deadhead_ratio": deadhead_length / total_length if total_length > 0 else 0.0,
        "num_segments": len(segments),
        "num_unique_edges_covered": len({segment.edge_id for segment in segments}),
    }
    return start_node, segments, stats