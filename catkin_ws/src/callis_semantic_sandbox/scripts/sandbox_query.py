#!/usr/bin/env python3
"""Pure NumPy + Pillow 3D semantic sandbox query and local rendering.

The module is intentionally self contained and uses only NumPy and Pillow.
It accepts a fused semantic point cloud, de-duplicates it on the configured
``voxel_m`` grid, and exposes small query/render helpers that are convenient
for an interactive sandbox.

Python 3.8+ / NumPy 1.17+ compatible.
"""

from __future__ import annotations

import io
import math
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

__all__ = ["SemanticSandbox", "DEFAULT_CLASS_NAMES", "DEFAULT_PALETTE"]


DEFAULT_CLASS_NAMES: Dict[int, str] = {
    0: "Unknown",
    1: "Road",
    2: "Building",
    3: "Vegetation",
    5: "Sidewalk",
    6: "Terrain",
    7: "Vehicle",
    8: "Other",
}

# Colours are RGB triples, kept in a 256-entry palette so that labels can be
# used directly as palette indices.
_DEFAULT_RGB: Dict[int, Tuple[int, int, int]] = {
    0: (0x64, 0x74, 0x8B),  # #64748B
    1: (0x3B, 0x82, 0xF6),  # #3B82F6
    2: (0xE9, 0xA2, 0x3B),  # #E9A23B
    3: (0x16, 0x86, 0x5D),  # #16865D
    4: (0x94, 0xA3, 0xB8),  # unused default slot, neutral slate
    5: (0xA7, 0x8B, 0xFA),  # #A78BFA
    6: (0xA4, 0x83, 0x65),  # #A48365
    7: (0xEF, 0x64, 0x61),  # #EF6461
    8: (0xCB, 0xD5, 0xE1),  # #CBD5E1
}

DEFAULT_PALETTE = np.zeros((256, 3), dtype=np.uint8)
for _cid, _rgb in _DEFAULT_RGB.items():
    DEFAULT_PALETTE[_cid] = _rgb

_BACKGROUND = (0x0F, 0x17, 0x2A)  # #0F172A
_PANEL = (0x1E, 0x29, 0x3B)
_PANEL_OUTLINE = (0x33, 0x41, 0x55)
_TEXT = (0xE2, 0xE8, 0xF0)
_TEXT_DIM = (0x94, 0xA3, 0xB8)
_ACCENT = (0x22, 0xD3, 0xEE)
_WARN = (0xEF, 0x44, 0x44)
_WARN_ALT = (0xFA, 0xCC, 0x15)


class SemanticSandbox:
    """Query and render a fused 3D semantic point cloud.

    Parameters
    ----------
    xyz:
        ``[N, 3]`` float point coordinates in metres.
    labels:
        ``[N]`` uint8 semantic class ids.
    voxel_m:
        Voxel edge used to de-duplicate the input cloud.
    palette_256x3:
        Optional ``(256, 3)`` uint8 RGB palette.
    class_names:
        Optional mapping ``class_id -> display name`` replacing the defaults.
    uav_xyz:
        Optional UAV position used by the renderer.
    """

    GROUND_CELL_M = 10.0
    GROUND_PERCENTILE = 5.0
    GROUND_MIN_POINTS = 3
    MAX_RENDER_VOXELS = 60000
    LOW_OBSTACLE_CELL_M = 1.0
    LOW_OBSTACLE_MIN_VOXELS = 15
    LOW_OBSTACLE_MAX_CLUSTERS = 6
    LOW_OBSTACLE_MAX_HEIGHT = 3.0
    NEAR_ROAD_RADIUS_M = 3.0

    def __init__(
        self,
        xyz: np.ndarray,
        labels: np.ndarray,
        voxel_m: float = 0.10,
        palette_256x3: Optional[np.ndarray] = None,
        class_names: Optional[Dict[int, str]] = None,
        uav_xyz: Optional[Sequence[float]] = None,
    ) -> None:
        xyz_arr = np.asarray(xyz, dtype=np.float64)
        if xyz_arr.ndim != 2 or xyz_arr.shape[1] != 3:
            raise ValueError("xyz must have shape [N, 3]")
        if not np.all(np.isfinite(xyz_arr)):
            raise ValueError("xyz must contain only finite values")

        labels_arr = np.asarray(labels)
        if labels_arr.ndim != 1:
            raise ValueError("labels must have shape [N]")
        if labels_arr.shape[0] != xyz_arr.shape[0]:
            raise ValueError("xyz and labels must contain the same number of points")
        if labels_arr.size > 0 and labels_arr.dtype != np.uint8:
            raise TypeError("labels must have dtype uint8")
        if labels_arr.size == 0:
            labels_arr = labels_arr.astype(np.uint8)

        if not math.isfinite(float(voxel_m)) or float(voxel_m) <= 0.0:
            raise ValueError("voxel_m must be a positive finite number")

        if palette_256x3 is None:
            palette = DEFAULT_PALETTE.copy()
        else:
            palette = np.asarray(palette_256x3)
            if palette.shape != (256, 3):
                raise ValueError("palette_256x3 must have shape (256, 3)")
            palette = np.clip(palette, 0, 255).astype(np.uint8)

        if class_names is None:
            names = dict(DEFAULT_CLASS_NAMES)
        else:
            names = {int(k): str(v) for k, v in class_names.items()}
        self._names: List[str] = [
            names.get(i, "Unknown" if i == 0 else "Class_%d" % i) for i in range(256)
        ]

        self.voxel_m = float(voxel_m)
        self.palette = palette
        self.class_names = names

        if uav_xyz is None:
            self.uav_xyz: Optional[np.ndarray] = None
        else:
            uav = np.asarray(uav_xyz, dtype=np.float64).reshape(-1)
            if uav.size != 3 or not np.all(np.isfinite(uav)):
                raise ValueError("uav_xyz must be a finite sequence of length 3")
            self.uav_xyz = uav

        # Per-point local ground estimate, then de-duplicate into voxels.
        point_ground = self._estimate_ground(xyz_arr)
        self.xyz, self.labels, self.h_ag = self._voxelise(
            xyz_arr, labels_arr, xyz_arr[:, 2] - point_ground
        )
        # Road voxels are kept globally for the near_road test.
        self._road_xyz = self.xyz[self.labels == 1]

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    def _estimate_ground(self, xyz: np.ndarray) -> np.ndarray:
        """Local relative ground height via a 10 m XY 5th percentile."""
        n = xyz.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        cells = np.floor(xyz[:, :2] / self.GROUND_CELL_M).astype(np.int64)
        _, inverse = np.unique(cells, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        global_ground = float(np.percentile(xyz[:, 2], self.GROUND_PERCENTILE))

        ground = np.full(n, global_ground, dtype=np.float64)
        order = np.argsort(inverse, kind="stable")
        sorted_inv = inverse[order]
        boundaries = np.flatnonzero(np.diff(sorted_inv) != 0) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [n]))
        for start, end in zip(starts, ends):
            members = order[start:end]
            if members.size >= self.GROUND_MIN_POINTS:
                ground[members] = np.percentile(
                    xyz[members, 2], self.GROUND_PERCENTILE
                )
        return ground

    def _voxelise(
        self, xyz: np.ndarray, labels: np.ndarray, h_ag: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = xyz.shape[0]
        if n == 0:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros(0, dtype=np.uint8),
                np.zeros(0, dtype=np.float64),
            )

        keys = np.floor(xyz / self.voxel_m).astype(np.int64)
        _, inverse = np.unique(keys, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        n_voxels = int(inverse.max()) + 1
        counts = np.bincount(inverse, minlength=n_voxels).astype(np.float64)

        vx = np.bincount(inverse, weights=xyz[:, 0], minlength=n_voxels) / counts
        vy = np.bincount(inverse, weights=xyz[:, 1], minlength=n_voxels) / counts
        vz = np.bincount(inverse, weights=xyz[:, 2], minlength=n_voxels) / counts
        vh = np.bincount(inverse, weights=h_ag, minlength=n_voxels) / counts

        # First observation in a voxel wins, matching ordinary voxel maps.
        first = np.empty(n_voxels, dtype=np.int64)
        first[inverse[::-1]] = np.arange(n - 1, -1, -1)
        vlabels = labels[first].astype(np.uint8, copy=True)
        voxels = np.column_stack((vx, vy, vz)).astype(np.float64, copy=False)
        return voxels, vlabels, vh.astype(np.float64, copy=False)

    # ------------------------------------------------------------------
    # Small shared helpers
    # ------------------------------------------------------------------
    def _class_name(self, class_id: int) -> str:
        cid = int(class_id)
        if 0 <= cid < len(self._names):
            return self._names[cid]
        return "Unknown"

    def _select_region(
        self,
        center_x: float,
        center_y: float,
        radius_m: float,
        z_min: Optional[float] = None,
        z_max: Optional[float] = None,
    ) -> np.ndarray:
        for value, name in ((center_x, "center_x"), (center_y, "center_y")):
            if not math.isfinite(float(value)):
                raise ValueError("%s must be finite" % name)
        radius = float(radius_m)
        if not math.isfinite(radius) or radius < 0.0:
            raise ValueError("radius_m must be a non-negative finite number")
        if z_min is not None and not math.isfinite(float(z_min)):
            raise ValueError("z_min must be finite")
        if z_max is not None and not math.isfinite(float(z_max)):
            raise ValueError("z_max must be finite")
        if z_min is not None and z_max is not None and float(z_min) > float(z_max):
            raise ValueError("z_min must not be greater than z_max")

        n = self.xyz.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.int64)

        dx = self.xyz[:, 0] - float(center_x)
        dy = self.xyz[:, 1] - float(center_y)
        mask = (dx * dx + dy * dy) <= (radius * radius + 1e-12)
        if z_min is not None:
            mask &= self.xyz[:, 2] >= float(z_min)
        if z_max is not None:
            mask &= self.xyz[:, 2] <= float(z_max)
        return np.flatnonzero(mask).astype(np.int64, copy=False)

    def _cluster_2d(
        self, xs: np.ndarray, ys: np.ndarray, cell_m: float
    ) -> List[np.ndarray]:
        """8-neighbour connected components on a regular XY cell grid."""
        n = xs.shape[0]
        if n == 0:
            return []
        if not math.isfinite(float(cell_m)) or float(cell_m) <= 0.0:
            raise ValueError("cell_m must be a positive finite number")

        cx = np.floor(xs / float(cell_m)).astype(np.int64)
        cy = np.floor(ys / float(cell_m)).astype(np.int64)
        cells, inverse = np.unique(
            np.column_stack((cx, cy)), axis=0, return_inverse=True
        )
        inverse = np.asarray(inverse).reshape(-1)
        n_cells = cells.shape[0]

        order = np.argsort(inverse, kind="stable")
        sorted_inv = inverse[order]
        boundaries = np.flatnonzero(np.diff(sorted_inv) != 0) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [n]))

        cell_index = {
            (int(cells[i, 0]), int(cells[i, 1])): i for i in range(n_cells)
        }
        visited = np.zeros(n_cells, dtype=bool)
        components: List[np.ndarray] = []
        neighbours = [
            (dx, dy)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            if not (dx == 0 and dy == 0)
        ]

        for seed in range(n_cells):
            if visited[seed]:
                continue
            visited[seed] = True
            queue = deque([seed])
            members: List[int] = []
            while queue:
                current = queue.popleft()
                members.append(current)
                base_x = int(cells[current, 0])
                base_y = int(cells[current, 1])
                for dx, dy in neighbours:
                    nxt = cell_index.get((base_x + dx, base_y + dy))
                    if nxt is not None and not visited[nxt]:
                        visited[nxt] = True
                        queue.append(nxt)
            point_parts = [order[starts[g]:ends[g]] for g in members]
            components.append(np.concatenate(point_parts))
        return components

    def _has_road_within(
        self, cluster_xyz: np.ndarray, radius_m: float = 3.0
    ) -> bool:
        road = self._road_xyz
        if road.shape[0] == 0 or cluster_xyz.shape[0] == 0:
            return False

        # Restrict to road cells inside a +/-3 cell box around the cluster.
        road_gx = np.floor(road[:, 0]).astype(np.int64)
        road_gy = np.floor(road[:, 1]).astype(np.int64)
        road_key = road_gx * np.int64(1000003) + road_gy

        cluster_gx = np.floor(cluster_xyz[:, 0]).astype(np.int64)
        cluster_gy = np.floor(cluster_xyz[:, 1]).astype(np.int64)
        base = np.unique(np.column_stack((cluster_gx, cluster_gy)), axis=0)
        offsets = np.arange(-3, 4, dtype=np.int64)
        neighbour_x = (base[:, 0][:, None] + offsets[None, :])[:, :, None]
        neighbour_y = (base[:, 1][:, None] + offsets[None, :])[:, None, :]
        neighbour_x = np.broadcast_to(neighbour_x, (base.shape[0], 7, 7)).reshape(-1)
        neighbour_y = np.broadcast_to(neighbour_y, (base.shape[0], 7, 7)).reshape(-1)
        neighbour_key = neighbour_x * np.int64(1000003) + neighbour_y
        candidate = road[np.isin(road_key, neighbour_key)]
        if candidate.shape[0] == 0:
            return False

        threshold = float(radius_m) * float(radius_m)
        # Chunk the cluster side to bound temporary memory on dense maps.
        chunk = 512
        for start in range(0, cluster_xyz.shape[0], chunk):
            part = cluster_xyz[start:start + chunk, :2]
            diff = part[:, None, :] - candidate[None, :, :2]
            dist2 = np.einsum("ijk,ijk->ij", diff, diff)
            if np.any(dist2 <= threshold):
                return True
        return False

    # ------------------------------------------------------------------
    # Public queries
    # ------------------------------------------------------------------
    def query_semantic_stats(
        self,
        center_x: float,
        center_y: float,
        radius_m: float = 20.0,
        z_min: Optional[float] = None,
        z_max: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Semantic statistics for every voxel inside the query cylinder."""
        idx = self._select_region(center_x, center_y, radius_m, z_min, z_max)
        total = int(idx.size)
        labels = self.labels[idx]
        heights = self.h_ag[idx]

        unknown = int(np.count_nonzero(labels == 0))
        known = total - unknown
        known_pct = (100.0 * known / total) if total else 0.0

        raw_counts = np.bincount(labels, minlength=256)
        class_counts: Dict[str, int] = {}
        for cid in range(256):
            count = int(raw_counts[cid])
            if count:
                name = self._class_name(cid)
                class_counts[name] = class_counts.get(name, 0) + count
        class_pcts = {
            name: (100.0 * count / total) if total else 0.0
            for name, count in class_counts.items()
        }

        def layer(mask: np.ndarray) -> Dict[str, Any]:
            layer_total = int(np.count_nonzero(mask))
            layer_unknown = int(np.count_nonzero(mask & (labels == 0)))
            layer_known = layer_total - layer_unknown
            return {
                "total": layer_total,
                "known": layer_known,
                "unknown": layer_unknown,
                "known_pct": (100.0 * layer_known / layer_total)
                if layer_total
                else 0.0,
            }

        ground_mask = heights <= 1.5
        facade_mask = (heights > 1.5) & (heights <= 5.5)
        roof_mask = heights > 5.5

        building_z = None
        building_mask = labels == 2
        if np.any(building_mask):
            building_z = float(np.max(self.xyz[idx[building_mask], 2]))

        low_obstacles = self._low_obstacles(idx)

        return {
            "center_xy": [float(center_x), float(center_y)],
            "radius_m": float(radius_m),
            "total_voxels": total,
            "known_voxels": known,
            "unknown_voxels": unknown,
            "known_pct": known_pct,
            "class_counts": class_counts,
            "class_pcts": class_pcts,
            "layers": {
                "ground": layer(ground_mask),
                "facade": layer(facade_mask),
                "roof": layer(roof_mask),
            },
            "building_z_max_m": building_z,
            "low_obstacles": low_obstacles,
        }

    def _low_obstacles(self, idx: np.ndarray) -> List[Dict[str, Any]]:
        if idx.size == 0:
            return []
        labels = self.labels[idx]
        heights = self.h_ag[idx]
        mask = (
            (heights <= self.LOW_OBSTACLE_MAX_HEIGHT)
            & ((labels == 7) | (labels == 8))
        )
        obstacle_idx = idx[mask]
        if obstacle_idx.size == 0:
            return []

        points = self.xyz[obstacle_idx]
        components = self._cluster_2d(
            points[:, 0], points[:, 1], self.LOW_OBSTACLE_CELL_M
        )
        obstacles: List[Dict[str, Any]] = []
        for component in components:
            if component.size < self.LOW_OBSTACLE_MIN_VOXELS:
                continue
            comp_points = points[component]
            comp_labels = labels[mask][component]
            counts = np.bincount(comp_labels, minlength=256)
            dominant_id = int(np.argmax(counts))
            size = np.max(comp_points, axis=0) - np.min(comp_points, axis=0)
            centroid = np.mean(comp_points, axis=0)
            obstacles.append(
                {
                    "class_name": self._class_name(dominant_id),
                    "voxel_count": int(component.size),
                    "centroid_xyz": [float(centroid[0]), float(centroid[1]), float(centroid[2])],
                    "size_xyz": [float(size[0]), float(size[1]), float(size[2])],
                    "near_road": bool(
                        self._has_road_within(comp_points, self.NEAR_ROAD_RADIUS_M)
                    ),
                }
            )

        obstacles.sort(
            key=lambda item: (
                -item["voxel_count"],
                item["centroid_xyz"][0],
                item["centroid_xyz"][1],
                item["centroid_xyz"][2],
            )
        )
        return obstacles[: self.LOW_OBSTACLE_MAX_CLUSTERS]

    def find_semantic_hotspots(
        self,
        target_classes: Sequence[int],
        max_clusters: int = 8,
        min_voxels: int = 25,
        z_min: Optional[float] = None,
        z_max: Optional[float] = None,
        cell_m: float = 2.0,
    ) -> List[Dict[str, Any]]:
        """Return the largest 8-connected clusters of the target classes."""
        targets = [int(c) for c in target_classes]
        if any(c < 0 or c > 255 for c in targets):
            raise ValueError("target_classes must contain values in [0, 255]")
        if int(max_clusters) < 0:
            raise ValueError("max_clusters must be non-negative")
        if int(min_voxels) < 0:
            raise ValueError("min_voxels must be non-negative")
        if not math.isfinite(float(cell_m)) or float(cell_m) <= 0.0:
            raise ValueError("cell_m must be a positive finite number")
        if z_min is not None and not math.isfinite(float(z_min)):
            raise ValueError("z_min must be finite")
        if z_max is not None and not math.isfinite(float(z_max)):
            raise ValueError("z_max must be finite")
        if z_min is not None and z_max is not None and float(z_min) > float(z_max):
            raise ValueError("z_min must not be greater than z_max")

        if not targets or self.xyz.shape[0] == 0 or int(max_clusters) == 0:
            return []

        mask = np.isin(self.labels, np.asarray(targets, dtype=np.uint8))
        if z_min is not None:
            mask &= self.xyz[:, 2] >= float(z_min)
        if z_max is not None:
            mask &= self.xyz[:, 2] <= float(z_max)
        selected = np.flatnonzero(mask)
        if selected.size == 0:
            return []

        points = self.xyz[selected]
        selected_labels = self.labels[selected]
        components = self._cluster_2d(points[:, 0], points[:, 1], float(cell_m))

        hotspots: List[Dict[str, Any]] = []
        for component in components:
            if component.size < int(min_voxels):
                continue
            comp_points = points[component]
            comp_labels = selected_labels[component]
            counts = np.bincount(comp_labels, minlength=256)
            dominant_id = int(np.argmax(counts))
            centroid = np.mean(comp_points, axis=0)
            mins = np.min(comp_points[:, :2], axis=0)
            maxs = np.max(comp_points[:, :2], axis=0)
            hotspots.append(
                {
                    "centroid_xyz": [float(centroid[0]), float(centroid[1]), float(centroid[2])],
                    "voxel_count": int(component.size),
                    "bbox_xy": [float(mins[0]), float(mins[1]), float(maxs[0]), float(maxs[1])],
                    "dominant_class_id": dominant_id,
                    "dominant_class_name": self._class_name(dominant_id),
                }
            )

        hotspots.sort(
            key=lambda item: (
                -item["voxel_count"],
                item["centroid_xyz"][0],
                item["centroid_xyz"][1],
                item["centroid_xyz"][2],
            )
        )
        return hotspots[: int(max_clusters)]

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def query_3d_view(
        self,
        center_x: float,
        center_y: float,
        radius_m: float = 22.0,
        view: str = "oblique",
        z_band: str = "all",
        azim_deg: float = -45.0,
        elev_deg: float = 38.0,
        size_px: int = 512,
    ) -> Tuple[bytes, Dict[str, Any]]:
        """Render a local orthographic view and return ``(png_bytes, stats)``."""
        if view not in ("oblique", "topdown", "slice"):
            raise ValueError("view must be one of 'oblique', 'topdown', 'slice'")
        if z_band not in ("all", "ground", "facade", "roof"):
            raise ValueError("z_band must be one of 'all', 'ground', 'facade', 'roof'")
        if int(size_px) < 64:
            raise ValueError("size_px must be at least 64")
        if not math.isfinite(float(radius_m)) or float(radius_m) <= 0.0:
            raise ValueError("radius_m must be a positive finite number")
        if not math.isfinite(float(azim_deg)) or not math.isfinite(float(elev_deg)):
            raise ValueError("azim_deg and elev_deg must be finite")

        stats = self.query_semantic_stats(center_x, center_y, radius_m)
        idx = self._select_region(center_x, center_y, radius_m)

        heights = self.h_ag[idx]
        if z_band == "ground":
            band_mask = heights <= 1.5
        elif z_band == "facade":
            band_mask = (heights > 1.5) & (heights <= 5.5)
        elif z_band == "roof":
            band_mask = heights > 5.5
        else:
            band_mask = np.ones(idx.size, dtype=bool)

        selected = idx[band_mask]
        render_xyz = self.xyz[selected]
        render_labels = self.labels[selected]

        size = int(size_px)
        background = np.empty((size, size, 3), dtype=np.uint8)
        background[:, :] = np.asarray(_BACKGROUND, dtype=np.uint8)

        title_h = max(34, int(round(size * 0.095)))
        map_left = 6
        map_right = size - 6
        map_top = title_h + 4
        map_bottom = size - 5
        avail_w = max(map_right - map_left, 1)
        avail_h = max(map_bottom - map_top, 1)
        centre_px = (0.5 * (map_left + map_right), 0.5 * (map_top + map_bottom))

        if render_xyz.shape[0]:
            z_min = float(np.percentile(render_xyz[:, 2], 1.0))
            z_max = float(np.percentile(render_xyz[:, 2], 99.0))
            z_ref = 0.5 * (z_min + z_max)
        else:
            z_min = z_max = z_ref = 0.0
        z_span = max(z_max - z_min, 2.0)

        azim = math.radians(float(azim_deg))
        if view == "topdown":
            elev = math.pi / 2.0
        elif view == "slice":
            elev = 0.0
        else:
            elev = math.radians(min(max(float(elev_deg), 0.0), 90.0))

        if view == "slice":
            projected_span_v = z_span * 1.15
        else:
            projected_span_v = (
                2.0 * float(radius_m) * math.sin(elev) + z_span * math.cos(elev)
            ) * 1.08
        scale = min(
            avail_w / max(2.15 * float(radius_m), 1e-9),
            avail_h / max(projected_span_v, 1e-9),
        )
        cx_f = float(center_x)
        cy_f = float(center_y)

        def project(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            if points.shape[0] == 0:
                empty = np.zeros(0, dtype=np.float64)
                return empty, empty
            px = points[:, 0] - cx_f
            py = points[:, 1] - cy_f
            pz = points[:, 2]
            xr = math.cos(azim) * px + math.sin(azim) * py
            yr = -math.sin(azim) * px + math.cos(azim) * py
            u = xr
            if view == "slice":
                v = -(pz - z_ref)
            else:
                v = -yr * math.sin(elev) - (pz - z_ref) * math.cos(elev)
            return u, v

        if render_xyz.shape[0]:
            dx = render_xyz[:, 0] - cx_f
            dy = render_xyz[:, 1] - cy_f
            yr_all = -math.sin(azim) * dx + math.cos(azim) * dy
            # Painter order: smaller value is farther from the viewer, larger is nearer.
            depth = -yr_all * math.cos(elev) + (render_xyz[:, 2] - z_ref) * math.sin(elev)
            order = np.argsort(depth, kind="stable")
            if order.size > self.MAX_RENDER_VOXELS:
                step = int(math.ceil(order.size / float(self.MAX_RENDER_VOXELS)))
                sampled = order[::step][: self.MAX_RENDER_VOXELS]
            else:
                sampled = order
        else:
            sampled = np.empty(0, dtype=np.int64)

        if sampled.size:
            u, v = project(render_xyz[sampled])
            screen_x = np.rint(centre_px[0] + u * scale).astype(np.int64)
            screen_y = np.rint(centre_px[1] + v * scale).astype(np.int64)
            valid = (
                (screen_x >= map_left)
                & (screen_x <= map_right - 2)
                & (screen_y >= map_top)
                & (screen_y <= map_bottom - 2)
            )
            valid &= (screen_x >= 0) & (screen_y >= 0)
            if np.any(valid):
                sel = sampled[valid]
                sx = screen_x[valid]
                sy = screen_y[valid]
                colors = self.palette[render_labels[sel]]
                unknown = render_labels[sel] == 0
                # Unknown first, then known semantics, always far to near.
                for group_mask in (unknown, ~unknown):
                    gx = sx[group_mask]
                    gy = sy[group_mask]
                    if gx.size == 0:
                        continue
                    gc = colors[group_mask]
                    for ox in (0, 1):
                        for oy in (0, 1):
                            background[gy + oy, gx + ox] = gc

        image = Image.fromarray(background)
        draw = ImageDraw.Draw(image)

        draw.rectangle([0, 0, size - 1, title_h - 1], fill=_PANEL)
        draw.line([0, title_h - 1, size - 1, title_h - 1], fill=_PANEL_OUTLINE)
        draw.text(
            (9, 5),
            "SEMANTIC SANDBOX  center=(%.1f, %.1f) m  r=%.0f m"
            % (float(center_x), float(center_y), float(radius_m)),
            fill=_TEXT,
        )
        draw.text(
            (9, 19),
            "view=%s  z_band=%s  known=%.1f%%  voxels=%d"
            % (view, z_band, stats["known_pct"], stats["total_voxels"]),
            fill=_TEXT_DIM,
        )

        self._draw_legend(draw, stats, size, map_top)
        self._draw_scale_bar(draw, scale, size)
        self._draw_ne_arrow(draw, view, azim, elev, size)
        self._draw_uav(draw, project, scale, centre_px, view, z_ref, size,
                       map_left, map_right, map_top, map_bottom)
        if z_band in ("all", "ground"):
            self._draw_obstacles(
                draw, stats, project, scale, centre_px, view, z_ref,
                map_left, map_right, map_top, map_bottom,
            )

        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=False)
        return buffer.getvalue(), stats

    # -- rendering overlays --------------------------------------------
    def _draw_legend(
        self, draw: ImageDraw.ImageDraw, stats: Dict[str, Any], size: int, top: int
    ) -> None:
        counts = stats.get("class_counts", {})
        if not counts:
            return
        name_to_cid: Dict[str, int] = {}
        for cid in range(256):
            name_to_cid.setdefault(self._name_for_id(cid), cid)
        entries = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
        line_h = 13
        panel_w = 150
        panel_h = 8 + line_h * len(entries)
        x0 = 8
        y0 = top + 6
        if y0 + panel_h > size - 8:
            y0 = max(top + 2, size - 8 - panel_h)
        draw.rectangle(
            [x0, y0, x0 + panel_w, y0 + panel_h], fill=_PANEL, outline=_PANEL_OUTLINE
        )
        y = y0 + 4
        for name, count in entries:
            cid = name_to_cid.get(name, 0)
            color = tuple(int(v) for v in self.palette[cid])
            draw.rectangle([x0 + 5, y + 3, x0 + 11, y + 9], fill=color)
            pct = stats.get("class_pcts", {}).get(name, 0.0)
            draw.text(
                (x0 + 15, y),
                "%s %d (%.0f%%)" % (name[:10], int(count), float(pct)),
                fill=_TEXT,
            )
            y += line_h

    def _name_for_id(self, cid: int) -> str:
        return self._names[cid] if 0 <= cid < 256 else "Unknown"

    def _draw_scale_bar(
        self, draw: ImageDraw.ImageDraw, scale: float, size: int
    ) -> None:
        target_px = 90.0
        raw_m = target_px / max(scale, 1e-9)
        exponent = math.floor(math.log10(max(raw_m, 1e-9)))
        base = 10.0 ** exponent
        nice = min((1.0, 2.0, 5.0, 10.0), key=lambda m: abs(m * base - raw_m)) * base
        bar_px = max(int(round(nice * scale)), 4)
        bar_px = min(bar_px, 140)
        x0 = 12
        y0 = size - 22
        draw.rectangle([8, y0 - 8, x0 + bar_px + 60, y0 + 10], fill=_PANEL)
        draw.line([x0, y0, x0 + bar_px, y0], fill=_TEXT, width=3)
        draw.line([x0, y0 - 4, x0, y0 + 4], fill=_TEXT, width=2)
        draw.line([x0 + bar_px, y0 - 4, x0 + bar_px, y0 + 4], fill=_TEXT, width=2)
        draw.text((x0 + bar_px + 4, y0 - 6), "%g m" % nice, fill=_TEXT)

    def _draw_ne_arrow(
        self,
        draw: ImageDraw.ImageDraw,
        view: str,
        azim: float,
        elev: float,
        size: int,
    ) -> None:
        u = math.cos(azim) + math.sin(azim)
        yr = -math.sin(azim) + math.cos(azim)
        v = 0.0 if view == "slice" else -yr * math.sin(elev)
        norm = math.hypot(u, v)
        if norm < 1e-9:
            u, v, norm = 1.0, 0.0, 1.0
        u /= norm
        v /= norm
        origin = (size - 48, size - 38)
        tip = (origin[0] + 22 * u, origin[1] + 22 * v)
        draw.line([origin, tip], fill=_TEXT, width=2)
        perp = (-v, u)
        head = 6.0
        draw.line(
            [
                tip,
                (tip[0] - head * u + head * perp[0],
                 tip[1] - head * v + head * perp[1]),
            ],
            fill=_TEXT,
            width=2,
        )
        draw.line(
            [
                tip,
                (tip[0] - head * u - head * perp[0],
                 tip[1] - head * v - head * perp[1]),
            ],
            fill=_TEXT,
            width=2,
        )
        draw.text((tip[0] - 8, tip[1] - 15), "NE", fill=_TEXT_DIM)

    def _draw_uav(
        self,
        draw: ImageDraw.ImageDraw,
        project: Any,
        scale: float,
        centre_px: Tuple[float, float],
        view: str,
        z_ref: float,
        size: int,
        map_left: int,
        map_right: int,
        map_top: int,
        map_bottom: int,
    ) -> None:
        if self.uav_xyz is None:
            return
        u, v = project(self.uav_xyz.reshape(1, 3))
        x = int(round(centre_px[0] + float(u[0]) * scale))
        y = int(round(centre_px[1] + float(v[0]) * scale))
        if not (map_left <= x <= map_right and map_top <= y <= map_bottom):
            return
        draw.line([(x - 7, y), (x + 7, y)], fill=_ACCENT, width=2)
        draw.line([(x, y - 7), (x, y + 7)], fill=_ACCENT, width=2)
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], outline=_ACCENT, width=2)
        draw.text((x + 8, y - 6), "UAV", fill=_ACCENT)

    def _draw_obstacles(
        self,
        draw: ImageDraw.ImageDraw,
        stats: Dict[str, Any],
        project: Any,
        scale: float,
        centre_px: Tuple[float, float],
        view: str,
        z_ref: float,
        map_left: int,
        map_right: int,
        map_top: int,
        map_bottom: int,
    ) -> None:
        for number, obstacle in enumerate(stats.get("low_obstacles", []), start=1):
            centroid = np.asarray(obstacle["centroid_xyz"], dtype=np.float64).reshape(1, 3)
            u, v = project(centroid)
            x = int(round(centre_px[0] + float(u[0]) * scale))
            y = int(round(centre_px[1] + float(v[0]) * scale))
            size_xy = obstacle.get("size_xyz", [1.0, 1.0, 1.0])
            radius_px = int(
                round(0.5 * max(float(size_xy[0]), float(size_xy[1]), 1.0) * scale)
            ) + 5
            radius_px = min(max(radius_px, 10), 34)
            if not (map_left - radius_px <= x <= map_right + radius_px):
                continue
            if not (map_top - radius_px <= y <= map_bottom + radius_px):
                continue
            color = _WARN if number % 2 else _WARN_ALT
            draw.ellipse(
                [x - radius_px, y - radius_px, x + radius_px, y + radius_px],
                outline=color,
                width=2,
            )
            draw.text((x + radius_px + 2, y - 6), "O%d" % number, fill=color)