"""Core data structures for V1-01 satellite imagery and RoadGraph exchange."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class GeoTransform:
    """Affine top-down mapping between image pixels (u=col, v=row) and world (x, y) metres.

    Convention (standard north-up / world +Y up, +X right):
      x_world = origin_x_m + (u + 0.5) * pixel_size_x_m
      y_world = origin_y_m - (v + 0.5) * pixel_size_y_m
    where (origin_x_m, origin_y_m) is the top-left corner (u=0, v=0) of the raster.
    """

    origin_x_m: float
    origin_y_m: float
    pixel_size_x_m: float
    pixel_size_y_m: float
    width_px: int
    height_px: int
    frame_id: str = "callis_map"

    @property
    def bounds_m(self) -> Tuple[float, float, float, float]:
        """Return (x_min, x_max, y_min, y_max) in world metres."""
        x_min = self.origin_x_m
        x_max = self.origin_x_m + self.width_px * self.pixel_size_x_m
        y_max = self.origin_y_m
        y_min = self.origin_y_m - self.height_px * self.pixel_size_y_m
        return (x_min, x_max, y_min, y_max)

    def pixel_to_world(self, u: float, v: float) -> Tuple[float, float]:
        x = self.origin_x_m + (float(u) + 0.5) * self.pixel_size_x_m
        y = self.origin_y_m - (float(v) + 0.5) * self.pixel_size_y_m
        return (x, y)

    def world_to_pixel(self, x: float, y: float) -> Tuple[float, float]:
        u = (float(x) - self.origin_x_m) / self.pixel_size_x_m - 0.5
        v = (self.origin_y_m - float(y)) / self.pixel_size_y_m - 0.5
        return (u, v)

    def pixels_to_world_array(self, uv: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, dtype=np.float64)
        out = np.empty_like(uv, dtype=np.float64)
        out[..., 0] = self.origin_x_m + (uv[..., 0] + 0.5) * self.pixel_size_x_m
        out[..., 1] = self.origin_y_m - (uv[..., 1] + 0.5) * self.pixel_size_y_m
        return out

    def world_to_pixels_array(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64)
        out = np.empty_like(xy, dtype=np.float64)
        out[..., 0] = (xy[..., 0] - self.origin_x_m) / self.pixel_size_x_m - 0.5
        out[..., 1] = (self.origin_y_m - xy[..., 1]) / self.pixel_size_y_m - 0.5
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "origin_x_m": float(self.origin_x_m),
            "origin_y_m": float(self.origin_y_m),
            "pixel_size_x_m": float(self.pixel_size_x_m),
            "pixel_size_y_m": float(self.pixel_size_y_m),
            "width_px": int(self.width_px),
            "height_px": int(self.height_px),
            "frame_id": self.frame_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GeoTransform":
        return cls(
            origin_x_m=float(data["origin_x_m"]),
            origin_y_m=float(data["origin_y_m"]),
            pixel_size_x_m=float(data["pixel_size_x_m"]),
            pixel_size_y_m=float(data["pixel_size_y_m"]),
            width_px=int(data["width_px"]),
            height_px=int(data["height_px"]),
            frame_id=str(data.get("frame_id", "callis_map")),
        )


@dataclass
class RoadNode:
    """Topological node in a RoadGraph (endpoint, junction, or corner)."""

    node_id: int
    x_m: float
    y_m: float
    kind: str = "junction"  # endpoint | junction | corner
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": int(self.node_id),
            "x_m": round(float(self.x_m), 4),
            "y_m": round(float(self.y_m), 4),
            "kind": str(self.kind),
            "confidence": round(float(self.confidence), 4),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RoadNode":
        return cls(
            node_id=int(data["node_id"]),
            x_m=float(data["x_m"]),
            y_m=float(data["y_m"]),
            kind=str(data.get("kind", "junction")),
            confidence=float(data.get("confidence", 1.0)),
        )


@dataclass
class RoadEdge:
    """Undirected road segment polyline connecting two RoadNodes."""

    edge_id: int
    start_node: int
    end_node: int
    polyline_xy_m: List[Tuple[float, float]]
    width_m: float = 8.0
    confidence: float = 1.0

    @property
    def length_m(self) -> float:
        pts = self.polyline_xy_m
        if len(pts) < 2:
            return 0.0
        return float(
            sum(
                math.hypot(b[0] - a[0], b[1] - a[1])
                for a, b in zip(pts[:-1], pts[1:])
            )
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "edge_id": int(self.edge_id),
            "start_node": int(self.start_node),
            "end_node": int(self.end_node),
            "polyline_xy_m": [
                [round(float(x), 4), round(float(y), 4)]
                for x, y in self.polyline_xy_m
            ],
            "length_m": round(self.length_m, 3),
            "width_m": round(float(self.width_m), 3),
            "confidence": round(float(self.confidence), 4),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RoadEdge":
        return cls(
            edge_id=int(data["edge_id"]),
            start_node=int(data["start_node"]),
            end_node=int(data["end_node"]),
            polyline_xy_m=[(float(p[0]), float(p[1])) for p in data["polyline_xy_m"]],
            width_m=float(data.get("width_m", 8.0)),
            confidence=float(data.get("confidence", 1.0)),
        )


@dataclass
class RoadGraph:
    """Vectorized road network extracted from satellite/top-down imagery."""

    nodes: List[RoadNode]
    edges: List[RoadEdge]
    frame_id: str = "callis_map"
    extractor: str = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def total_length_m(self) -> float:
        return float(sum(e.length_m for e in self.edges))

    def node_map(self) -> Dict[int, RoadNode]:
        return {n.node_id: n for n in self.nodes}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "frame_id": self.frame_id,
            "extractor": self.extractor,
            "summary": {
                "num_nodes": len(self.nodes),
                "num_edges": len(self.edges),
                "total_length_m": round(self.total_length_m, 3),
            },
            "metadata": self.metadata,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RoadGraph":
        return cls(
            nodes=[RoadNode.from_dict(n) for n in data.get("nodes", [])],
            edges=[RoadEdge.from_dict(e) for e in data.get("edges", [])],
            frame_id=str(data.get("frame_id", "callis_map")),
            extractor=str(data.get("extractor", "unknown")),
            metadata=dict(data.get("metadata", {})),
        )

    def save_json(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "RoadGraph":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class ExtractionResult:
    """Unified output returned by any BaseRoadExtractor implementation."""

    extractor_name: str
    road_prob: np.ndarray  # float32 [H, W] in [0, 1]
    road_mask: np.ndarray  # bool [H, W]
    keypoint_prob: Optional[np.ndarray] = None  # float32 [H, W] in [0, 1]
    raw_nodes_uv: Optional[np.ndarray] = None  # float64 [N, 2] (u, v) in source image px
    raw_edges: Optional[np.ndarray] = None  # int32 [E, 2] index pairs into raw_nodes_uv
    metadata: Dict[str, Any] = field(default_factory=dict)
