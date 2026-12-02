"""Build a clean RoadGraph from native topology or a road-mask skeleton."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .schema import ExtractionResult, GeoTransform, RoadEdge, RoadGraph, RoadNode

def build_road_graph(
    result: ExtractionResult, geotransform: GeoTransform, min_component_length_m: float = 15.0,
    simplify_tolerance_m: float = 1.0, merge_node_radius_m: float = 4.0,
    bridge_gap_max_m: float = 12.0, default_road_width_m: float = 8.0,
) -> RoadGraph:
    """Vectorize an ExtractionResult into a metre-space, undirected RoadGraph."""
    mask = np.asarray(result.road_mask, bool)
    if mask.ndim != 2:
        raise ValueError("road_mask must be a 2-D array")
    nodes_uv, edges_uv = _native_graph(result)
    source = "native_topology" if edges_uv else "mask_skeleton"
    if not edges_uv:
        nodes_uv, edges_uv = _skeleton_graph(mask)
    geo = geotransform
    nodes = geo.pixels_to_world_array(np.asarray(nodes_uv, float).reshape(-1, 2))
    edges = [(a, b, geo.pixels_to_world_array(np.asarray(p, float))) for a, b, p in edges_uv]
    nodes, edges = _merge(nodes, edges, merge_node_radius_m)
    edges = _contract(_bridge(nodes, edges, bridge_gap_max_m, result.road_prob, geo), simplify_tolerance_m)
    nodes, edges = _filter(nodes, edges, min_component_length_m)
    remap = {o: n for n, o in enumerate(sorted({i for a, b, _ in edges for i in (a, b)}))}
    nodes = np.asarray([nodes[o] for o in sorted(remap)], float).reshape(-1, 2)
    edges = [(remap[a], remap[b], p) for a, b, p in edges]
    objs = _make_edges(edges, mask, result.road_prob, geo, default_road_width_m)
    meta = {"source": source, "min_component_length_m": min_component_length_m,
            "simplify_tolerance_m": simplify_tolerance_m, "merge_node_radius_m": merge_node_radius_m,
            "bridge_gap_max_m": bridge_gap_max_m, "default_road_width_m": default_road_width_m}
    return RoadGraph(_make_nodes(nodes, objs), objs, geo.frame_id, result.extractor_name, meta)

def _native_graph(result):
    nodes = np.asarray(result.raw_nodes_uv, float) if result.raw_nodes_uv is not None else np.zeros((0, 2))
    edges = np.asarray(result.raw_edges) if result.raw_edges is not None else np.zeros((0, 2))
    if nodes.ndim != 2 or nodes.shape[1] < 2 or edges.size == 0:
        return np.zeros((0, 2)), []
    out = [(a, b, nodes[[a, b], :2]) for a, b in edges.astype(int)
           if 0 <= a < len(nodes) and 0 <= b < len(nodes) and a != b]
    return nodes[:, :2], out

def _skeletonize(mask):
    try:
        from skimage.morphology import skeletonize
        return skeletonize(mask)
    except Exception:  # pragma: no cover - only without scikit-image
        return _thin(mask)


def _thin(mask):
    """Zhang-Suen thinning used when scikit-image is unavailable."""
    img = np.pad(mask.astype(np.uint8), 1)
    while True:
        before = int(img.sum())
        for step in (0, 1):
            p = img
            q = [np.roll(np.roll(p, dy, 0), dx, 1) for dy, dx in ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]
            b = sum(x.astype(int) for x in q)
            a = sum(((1 - q[k]) * q[(k + 1) % 8]).astype(int) for k in range(8))
            r = (p == 1) & (b >= 2) & (b <= 6) & (a == 1)
            r &= ((q[0] * q[2] * q[4] == 0) & (q[2] * q[4] * q[6] == 0)) if step == 0 else ((q[0] * q[2] * q[6] == 0) & (q[0] * q[4] * q[6] == 0))
            img[r] = 0
        if int(img.sum()) == before:
            return img[1:-1, 1:-1].astype(bool)

def _skeleton_graph(mask):
    if not mask.any():
        return np.zeros((0, 2)), []
    pixels = {(int(v), int(u)) for v, u in np.argwhere(_skeletonize(mask))}
    off = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    nbrs = {p: [q for q in ((p[0] + i, p[1] + j) for i, j in off) if q in pixels] for p in pixels}
    nodes = [p for p in sorted(pixels) if len(nbrs[p]) not in (0, 2)] or [min(pixels)]
    index, used, edges = {p: i for i, p in enumerate(nodes)}, set(), []
    key = lambda p, q: (p, q) if p <= q else (q, p)
    for start in nodes:
        for nb in nbrs[start]:
            if key(start, nb) in used:
                continue
            used.add(key(start, nb)); pts, prev, cur = [start, nb], start, nb
            while cur not in index and len(nbrs[cur]) == 2:
                nxt = [q for q in nbrs[cur] if q != prev]
                if not nxt or key(cur, nxt[0]) in used:
                    break
                used.add(key(cur, nxt[0])); pts.append(nxt[0]); prev, cur = cur, nxt[0]
            if cur in index:
                edges.append((index[pts[0]], index[cur], np.array([[p[1], p[0]] for p in pts], float)))
    return np.array([[p[1], p[0]] for p in nodes], float), edges

def _finder(n):
    parent = list(range(n))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    return parent, find

def _merge(nodes, edges, radius):
    parent, find = _finder(len(nodes))
    for i, j in cKDTree(nodes).query_pairs(radius):
        i, j = find(int(i)), find(int(j))
        if i != j:
            parent[j] = i
    groups = defaultdict(list)
    for i in range(len(nodes)):
        groups[find(i)].append(i)
    merged, remap = [], np.empty(len(nodes), int)
    for members in groups.values():
        remap[members] = len(merged); merged.append(nodes[members].mean(0))
    merged, best = np.asarray(merged, float).reshape(-1, 2), {}
    for a, b, poly in edges:
        a, b = int(remap[a]), int(remap[b])
        if a == b:
            continue
        poly = np.array(poly, float, copy=True); poly[0], poly[-1] = merged[a], merged[b]
        pair, length = ((a, b) if a <= b else (b, a)), _length(poly)
        if pair not in best or length > best[pair][0]:
            best[pair] = (length, a, b, poly)
    return merged, [item[1:] for item in best.values()]

def _heading(node, poly):
    p = np.asarray(poly, float)
    vec = p[0] - p[1] if np.allclose(p[0], node) else p[-1] - p[-2]
    return vec / np.linalg.norm(vec) if np.linalg.norm(vec) > 1e-9 else np.zeros(2)

def _bridge(nodes, edges, max_gap, road_prob, geo):
    incident = defaultdict(list)
    for a, b, poly in edges:
        incident[a].append(poly); incident[b].append(poly)
    ends = [n for n in incident if len(incident[n]) == 1]
    parent, find = _finder(len(nodes))
    for a, b, _ in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    pairs = sorted((float(np.linalg.norm(nodes[b] - nodes[a])), a, b)
                   for i, a in enumerate(ends) for b in ends[i + 1:])
    prob = np.asarray(road_prob, float); valid = prob.shape == (geo.height_px, geo.width_px)
    used, out = set(), list(edges)
    for gap, a, b in pairs:
        if gap > max_gap or a in used or b in used or find(a) == find(b):
            continue
        d = (nodes[b] - nodes[a]) / gap
        ha, hb = _heading(nodes[a], incident[a][0]), _heading(nodes[b], incident[b][0])
        p = float(np.mean(_values(prob, _sample(np.stack([nodes[a], nodes[b]])), geo))) if valid else 0.0
        if 0.5 * (float(ha @ d) + float(hb @ -d)) > 0.5 or p >= 0.2:
            out.append((a, b, np.stack([nodes[a], nodes[b]]))); used.update((a, b))
            parent[find(a)] = find(b)
    return out

def _contract(edges, tolerance):
    adj, used = defaultdict(list), set()
    for ei, (a, b, _) in enumerate(edges):
        adj[a].append((ei, b)); adj[b].append((ei, a))
    def walk(start, ei, nxt):
        used.add(ei); a, b, poly = edges[ei]
        pts = list(map(tuple, poly if a == start else poly[::-1])); prev_ei, cur = ei, nxt
        while len(adj[cur]) == 2:
            step = [(e, q) for e, q in adj[cur] if e != prev_ei and e not in used]
            if not step:
                break
            ei, nxt = step[0]; used.add(ei); a, b, poly = edges[ei]
            pts += list(map(tuple, poly[1:] if a == cur else poly[-2::-1])); prev_ei, cur = ei, nxt
        return start, cur, np.asarray(pts, float)
    chains = []
    for start in [n for n in adj if len(adj[n]) != 2]:
        for ei, nxt in adj[start]:
            if ei not in used:
                chains.append(walk(start, ei, nxt))
    for ei, (a, b, _) in enumerate(edges):
        if ei not in used:
            chains.append(walk(a, ei, b))
    return [(a, b, _rdp(pts, tolerance)) for a, b, pts in chains]

def _filter(nodes, edges, min_length):
    parent, find = _finder(len(nodes))
    for a, b, _ in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    totals = defaultdict(float)
    for a, _, poly in edges:
        totals[find(a)] += _length(poly)
    return nodes, [(a, b, p) for a, b, p in edges if totals[find(a)] >= min_length]

def _make_edges(edges, mask, road_prob, geo, default_width):
    edt = distance_transform_edt(mask) if mask.any() else None
    pixel = 0.5 * (geo.pixel_size_x_m + geo.pixel_size_y_m)
    prob, out = np.asarray(road_prob, float), []
    for i, (a, b, poly) in enumerate(edges):
        pts, width, confidence = _sample(poly), float(default_width), 1.0
        if edt is not None and len(pts):
            dist = _values(edt, pts, geo); dist = dist[dist > 0]
            if len(dist):
                width = float(np.clip(2 * np.median(dist) * pixel, 3.0, 20.0))
        if prob.shape == mask.shape and len(pts):
            confidence = float(np.mean(_values(prob, pts, geo)))
        out.append(RoadEdge(i, a, b, [tuple(map(float, p)) for p in poly], width, confidence))
    return out

def _make_nodes(nodes, edges):
    degree, conf = defaultdict(int), defaultdict(list)
    for e in edges:
        for n in (e.start_node, e.end_node):
            degree[n] += 1; conf[n].append(e.confidence)
    kinds = {1: "endpoint", 2: "corner"}
    return [RoadNode(i, float(x), float(y), kinds.get(degree[i], "junction"),
                     float(np.mean(conf[i])) if conf[i] else 1.0) for i, (x, y) in enumerate(nodes)]

def _sample(points, step=0.5):
    pts = np.asarray(points, float)
    if len(pts) < 2:
        return pts.reshape(-1, 2)
    lengths = np.hypot(*np.diff(pts, axis=0).T); total = float(lengths.sum())
    if total <= 1e-9:
        return pts[:1].copy()
    cum = np.concatenate(([0.0], np.cumsum(lengths)))
    s = np.linspace(0.0, total, max(2, int(math.ceil(total / step)) + 1))
    return np.column_stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])])

def _values(values, points, geo):
    uv, (h, w) = geo.world_to_pixels_array(points), values.shape[:2]
    u = np.clip(np.rint(uv[:, 0]).astype(int), 0, w - 1)
    v = np.clip(np.rint(uv[:, 1]).astype(int), 0, h - 1)
    return np.asarray(values, float)[v, u]

def _length(poly):
    pts = np.asarray(poly, float)
    return float(np.hypot(*np.diff(pts, axis=0).T).sum()) if len(pts) > 1 else 0.0

def _rdp(points, tolerance):
    pts = np.asarray(points, float)
    if len(pts) <= 2 or tolerance <= 0:
        return pts
    keep, stack = np.zeros(len(pts), bool), [(0, len(pts) - 1)]
    keep[0] = keep[-1] = True
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        seg, rel = pts[j] - pts[i], pts[i + 1:j] - pts[i]
        norm = float(np.hypot(seg[0], seg[1]))
        dist = np.abs(seg[0] * rel[:, 1] - seg[1] * rel[:, 0]) / norm if norm > 1e-12 else np.hypot(rel[:, 0], rel[:, 1])
        k = int(np.argmax(dist))
        if dist[k] > tolerance:
            keep[i + 1 + k] = True; stack.extend([(i, i + 1 + k), (i + 1 + k, j)])
    return pts[keep]