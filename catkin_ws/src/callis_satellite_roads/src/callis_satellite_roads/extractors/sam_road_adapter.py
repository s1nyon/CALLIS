"""Callis adapter for the external SAM-Road road-network extractor."""

from __future__ import annotations

import builtins
import hashlib
import importlib
import io
import sys
import time
import types
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import numpy as np
from PIL import Image

from ..imagery import resample_to_gsd
from ..schema import ExtractionResult, GeoTransform
from .base import BaseRoadExtractor

_CHECKPOINT_SUFFIXES = {".pth", ".pt", ".ckpt", ".bin"}


def _import_first(candidates: Tuple[str, ...], attr: str | None = None) -> Any:
    for name in candidates:
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        value = module if attr is None else getattr(module, attr, None)
        if value is not None:
            return value
    raise ImportError(f"Could not import {attr or 'module'} from any of {candidates}")


@contextmanager
def _patched_checkpoint_open(buffer: io.BytesIO) -> Iterator[None]:
    """Serve binary checkpoint reads from memory while SAMRoad(cfg) initializes."""
    real_open = builtins.open

    def fake_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if "b" in mode and Path(str(file)).suffix.lower() in _CHECKPOINT_SUFFIXES:
            return io.BytesIO(buffer.getvalue())
        return real_open(file, mode, *args, **kwargs)

    builtins.open = fake_open
    try:
        yield
    finally:
        builtins.open = real_open


def _patch_windows(height: int, width: int, patch_size: int, overlap: int) -> List[Tuple[int, Tuple[int, int], Tuple[int, int]]]:
    step = max(1, patch_size - overlap)
    xs = sorted(set(range(0, max(width - patch_size, 0) + 1, step)) | {width - patch_size})
    ys = sorted(set(range(0, max(height - patch_size, 0) + 1, step)) | {height - patch_size})
    return [(index, (x, y), (x + patch_size, y + patch_size))
            for index, (y, x) in enumerate((y, x) for y in ys for x in xs)]


def _resize_float(prob: np.ndarray, width: int, height: int) -> np.ndarray:
    image = Image.fromarray(np.asarray(prob, dtype=np.float32), mode="F")
    return np.asarray(image.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32)


def _collate(items: List[np.ndarray]) -> np.ndarray:
    max_points = max(item.shape[0] for item in items)
    return np.stack(
        [
            np.pad(item, [(0, max_points - item.shape[0])] + [(0, 0)] * (item.ndim - 1))
            for item in items
        ],
        axis=0,
    )


class SAMRoadExtractor(BaseRoadExtractor):
    """Run SAM-Road with overlapping patches and its two-pass topology network."""

    name = "sam_road"

    def __init__(self, repo_dir: Path | str, config_path: Path | str, checkpoint_path: Path | str,
                 checkpoint_sha256: str = "", device: str = "cuda", target_gsd_m: float = 1.0,
                 road_threshold: float = 0.364, itsc_threshold: float = 0.248,
                 topo_threshold: float = 0.500, patch_size: int = 512, overlap_px: int = 128,
                 tta_d4: bool = False) -> None:
        self.repo_dir, self.config_path = Path(repo_dir), Path(config_path)
        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint_sha256 = checkpoint_sha256.strip().lower()
        self.device, self.target_gsd_m = str(device), float(target_gsd_m)
        self.road_threshold, self.itsc_threshold = float(road_threshold), float(itsc_threshold)
        self.topo_threshold = float(topo_threshold)
        self.patch_size, self.overlap_px = int(patch_size), int(overlap_px)
        self.tta_d4 = bool(tta_d4)
        if self.overlap_px >= self.patch_size:
            raise ValueError("overlap_px must be smaller than patch_size")
        self._net = self._cfg = self._graph_extraction = self._device = None

    def _ensure_runtime(self) -> None:
        for entry in (str(self.repo_dir), str(self.repo_dir / "sam")):
            if entry not in sys.path: sys.path.insert(0, entry)
        sys.modules.setdefault("wandb", types.ModuleType("wandb"))
        sys.modules.setdefault("tcod", types.ModuleType("tcod"))

    def _verify_checkpoint(self) -> None:
        if not self.checkpoint_sha256: return
        digest = hashlib.sha256()
        with self.checkpoint_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""): digest.update(chunk)
        if digest.hexdigest() != self.checkpoint_sha256:
            raise ValueError(f"checkpoint SHA-256 mismatch: expected {self.checkpoint_sha256}, got {digest.hexdigest()}")

    def _load_config(self) -> Any:
        load_config_fn = _import_first(("utils",), "load_config")
        cfg = load_config_fn(str(self.config_path))
        cfg.PATCH_SIZE = self.patch_size
        cfg.TOPO_THRESHOLD = self.topo_threshold
        cfg.ROAD_THRESHOLD = self.road_threshold
        cfg.ITSC_THRESHOLD = self.itsc_threshold
        return cfg

    def _load_model(self) -> None:
        self._ensure_runtime()
        import torch
        self._verify_checkpoint()
        raw_ckpt = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=False)
        state = raw_ckpt["state_dict"] if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt else raw_ckpt
        if "image_encoder.pos_embed" not in state:
            raise ValueError("checkpoint is missing image_encoder.pos_embed")
        self._cfg = self._load_config()
        model_cls = _import_first(("model",), "SAMRoad")
        buffer = io.BytesIO()
        torch.save({"image_encoder.pos_embed": state["image_encoder.pos_embed"]}, buffer)
        with _patched_checkpoint_open(buffer):
            import contextlib
            with contextlib.redirect_stdout(io.StringIO()):
                net = model_cls(self._cfg)
        net.load_state_dict(state, strict=True)
        self._device = torch.device(self.device)
        self._net = net.eval().to(self._device)
        self._graph_extraction = _import_first(("graph_extraction",))

    def extract(self, rgb: np.ndarray, geotransform: GeoTransform) -> ExtractionResult:
        if rgb.ndim != 3 or rgb.shape[2] != 3: raise ValueError("rgb must have shape [H, W, 3]")
        if self._net is None: self._load_model()
        if self.tta_d4:
            return self._extract_tta_d4(rgb, geotransform)
        return self._extract_single(rgb, geotransform)

    def _extract_tta_d4(self, rgb: np.ndarray, geotransform: GeoTransform) -> ExtractionResult:
        """Run 8-way dihedral TTA (4 rotations x flip) and fuse road probability via max-pool."""
        started = time.perf_counter()
        road_probs: List[np.ndarray] = []
        kp_probs: List[np.ndarray] = []
        total_patches = 0
        for flip in (False, True):
            for k in range(4):
                aug = np.fliplr(rgb) if flip else rgb
                aug = np.rot90(aug, k).copy()
                single = self._extract_single(aug, geotransform, run_toponet=False)
                total_patches += int(single.metadata.get("num_patches", 0))
                rp = np.rot90(single.road_prob, -k)
                kp = np.rot90(single.keypoint_prob, -k)
                if flip:
                    rp = np.fliplr(rp)
                    kp = np.fliplr(kp)
                road_probs.append(rp)
                kp_probs.append(kp)
        road_prob = np.max(road_probs, axis=0).clip(0.0, 1.0).astype(np.float32)
        keypoint_prob = np.max(kp_probs, axis=0).clip(0.0, 1.0).astype(np.float32)
        metadata = {
            "target_gsd_m": self.target_gsd_m,
            "tta_d4": True,
            "num_patches": total_patches,
            "num_raw_nodes": 0,
            "num_raw_edges": 0,
            "inference_ms": round((time.perf_counter() - started) * 1000.0, 1),
        }
        return ExtractionResult(
            self.name,
            road_prob,
            road_prob >= self.road_threshold,
            keypoint_prob,
            None,
            None,
            metadata,
        )

    def _extract_single(self, rgb: np.ndarray, geotransform: GeoTransform, run_toponet: bool = True) -> ExtractionResult:
        import torch

        started = time.perf_counter()
        orig_h, orig_w = rgb.shape[:2]
        resized, _ = resample_to_gsd(rgb, geotransform, self.target_gsd_m)
        res_h, res_w = resized.shape[:2]
        pad_y, pad_x = max(0, self.patch_size - res_h), max(0, self.patch_size - res_w)
        top, left = pad_y // 2, pad_x // 2
        padded = np.pad(resized, ((top, pad_y - top), (left, pad_x - left), (0, 0)), mode="edge")
        padded_h, padded_w = padded.shape[:2]
        patches = _patch_windows(padded_h, padded_w, self.patch_size, self.overlap_px)
        cfg = self._cfg
        batch_size = min(8, max(1, int(getattr(cfg, "INFER_BATCH_SIZE", 1))))
        batches = [patches[i : i + batch_size] for i in range(0, len(patches), batch_size)]

        kp_sum = torch.zeros((padded_h, padded_w), dtype=torch.float32, device=self._device)
        road_sum, counter = torch.zeros_like(kp_sum), torch.zeros_like(kp_sum)
        features = []
        for batch_info in batches:
            batch_img = np.stack([padded[y0:y1, x0:x1] for _, (x0, y0), (x1, y1) in batch_info])
            with torch.no_grad():
                scores, patch_features = self._net.infer_masks_and_img_features(
                    torch.from_numpy(batch_img.astype(np.float32)).to(self._device))
            if run_toponet:
                features.append(patch_features)
            for index, (_, (x0, y0), (x1, y1)) in enumerate(batch_info):
                kp_sum[y0:y1, x0:x1] += scores[index, :, :, 0]
                road_sum[y0:y1, x0:x1] += scores[index, :, :, 1]
                counter[y0:y1, x0:x1] += 1.0

        kp_prob, road_prob_pad = (kp_sum / counter).clamp(0.0, 1.0), (road_sum / counter).clamp(0.0, 1.0)
        graph_points = np.zeros((0, 2), dtype=np.float32)
        raw_edges_pad = np.zeros((0, 2), dtype=np.int32)
        if run_toponet:
            kp_u8 = (kp_prob * 255.0).round().to(torch.uint8).cpu().numpy()
            road_u8 = (road_prob_pad * 255.0).round().to(torch.uint8).cpu().numpy()
            graph_points = np.asarray(self._graph_extraction.extract_graph_points(kp_u8, road_u8, cfg))
        if run_toponet and graph_points.shape[0]:
            import rtree, scipy.spatial

            tree = rtree.index.Index()
            for index, (x, y) in enumerate(graph_points): tree.insert(index, (x, y, x, y))
            edge_scores: Dict[Tuple[int, int], float] = defaultdict(float)
            edge_counts: Dict[Tuple[int, int], float] = defaultdict(float)
            n_neighbors = int(cfg.MAX_NEIGHBOR_QUERIES)
            for batch_index, batch_info in enumerate(batches):
                points_list, pairs_list, valid_list, maps = [], [], [], []
                for _, (x0, y0), (x1, y1) in batch_info:
                    point_ids = list(tree.intersection((x0, y0, x1, y1)))
                    maps.append({local: global_id for local, global_id in enumerate(point_ids)})
                    if point_ids:
                        points = graph_points[point_ids, :].astype(np.float32) - np.array([x0, y0], dtype=np.float32)
                        _, knn = scipy.spatial.KDTree(points).query(
                            points, k=n_neighbors + 1, distance_upper_bound=cfg.NEIGHBOR_RADIUS)
                        knn = np.atleast_2d(knn)[:, 1:]
                    else:  # empty patches cannot build a KDTree or query neighbors
                        points, knn = np.zeros((0, 2), dtype=np.float32), np.zeros((0, n_neighbors), dtype=np.int64)
                    src = np.tile(np.arange(points.shape[0])[:, None], (1, n_neighbors))
                    valid = knn < points.shape[0]
                    points_list.append(points)
                    pairs_list.append(np.stack([src, np.where(valid, knn, src)], axis=-1))
                    valid_list.append(valid)
                if max((item.shape[0] for item in points_list), default=0) == 0:
                    continue
                with torch.no_grad():
                    topo = self._net.infer_toponet(
                        features[batch_index], torch.as_tensor(_collate(points_list), device=self._device),
                        torch.as_tensor(_collate(pairs_list), device=self._device),
                        torch.as_tensor(_collate(valid_list), device=self._device))
                topo = torch.where(torch.isnan(topo), -100.0, topo).squeeze(-1).cpu().numpy()
                valid, pairs = _collate(valid_list).astype(bool), _collate(pairs_list)
                for bi in range(len(batch_info)):
                    rows = pairs[bi, :, :, 0][valid[bi]], pairs[bi, :, :, 1][valid[bi]], topo[bi][valid[bi]]
                    for src_local, tgt_local, score in zip(*rows):
                        edge = (maps[bi][src_local], maps[bi][tgt_local])
                        edge_scores[edge] += float(score)
                        edge_counts[edge] += 1.0
            kept = [e for e, s in edge_scores.items() if s / edge_counts[e] > self.topo_threshold]
            raw_edges_pad = np.asarray(kept, dtype=np.int32).reshape(-1, 2)

        crop = (slice(top, top + res_h), slice(left, left + res_w))
        road_prob = _resize_float(road_prob_pad[crop].cpu().numpy(), orig_w, orig_h).clip(0.0, 1.0).astype(np.float32)
        keypoint_prob = _resize_float(kp_prob[crop].cpu().numpy(), orig_w, orig_h).clip(0.0, 1.0).astype(np.float32)
        raw_nodes, raw_edges = np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.int32)
        if graph_points.shape[0]:
            scale_x, scale_y = orig_w / float(res_w), orig_h / float(res_h)
            uv = np.column_stack(((graph_points[:, 0] - left) * scale_x, (graph_points[:, 1] - top) * scale_y))
            keep = (uv[:, 0] >= 0) & (uv[:, 0] < orig_w) & (uv[:, 1] >= 0) & (uv[:, 1] < orig_h)
            remap = np.full(len(uv), -1, dtype=np.int32)
            remap[keep] = np.arange(int(keep.sum()), dtype=np.int32)
            raw_nodes = uv[keep]
            if raw_edges_pad.size:
                inside = keep[raw_edges_pad[:, 0]] & keep[raw_edges_pad[:, 1]]
                raw_edges = remap[raw_edges_pad[inside]].astype(np.int32).reshape(-1, 2)
        metadata = {"target_gsd_m": self.target_gsd_m, "num_patches": len(patches),
                    "num_raw_nodes": int(raw_nodes.shape[0]), "num_raw_edges": int(raw_edges.shape[0]),
                    "inference_ms": round((time.perf_counter() - started) * 1000.0, 1)}
        return ExtractionResult(self.name, road_prob, road_prob >= self.road_threshold,
                                keypoint_prob, raw_nodes, raw_edges, metadata)