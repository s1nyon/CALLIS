#!/usr/bin/env python3
"""Render occlusion-aware 105 m high-altitude semantic ground truth masks.

Reuses SceneBuilder & Renderer from `build_semantic_ground_truth.py`, reading
pre-extracted Gazebo truth poses + static TF from a JSON file so it runs on host
GPU VTK 9 without needing rosbag/tf in the host Python environment.
"""

from __future__ import annotations

import argparse
import bisect
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

# Provide lightweight pure-NumPy stubs for rosbag & tf.transformations if host lacks ROS
if "rosbag" not in sys.modules:
    import types

    sys.modules["rosbag"] = types.ModuleType("rosbag")

if "tf.transformations" not in sys.modules:
    import types

    tf_mod = types.ModuleType("tf")
    tf_trans = types.ModuleType("tf.transformations")

    def _euler_matrix(r: float, p: float, y: float) -> np.ndarray:
        cr, sr = math.cos(r), math.sin(r)
        cp, sp = math.cos(p), math.sin(p)
        cy, sy = math.cos(y), math.sin(y)
        M = np.eye(4, dtype=np.float64)
        M[0, 0] = cy * cp
        M[0, 1] = cy * sp * sr - sy * cr
        M[0, 2] = cy * sp * cr + sy * sr
        M[1, 0] = sy * cp
        M[1, 1] = sy * sp * sr + cy * cr
        M[1, 2] = sy * sp * cr - cy * sr
        M[2, 0] = -sp
        M[2, 1] = cp * sr
        M[2, 2] = cp * cr
        return M

    def _quaternion_matrix(q) -> np.ndarray:
        x, y, z, w = [float(v) for v in q]
        n = math.sqrt(x * x + y * y + z * z + w * w)
        if n > 1e-12:
            x, y, z, w = x / n, y / n, z / n, w / n
        M = np.eye(4, dtype=np.float64)
        M[0, 0] = 1.0 - 2.0 * (y * y + z * z)
        M[0, 1] = 2.0 * (x * y - z * w)
        M[0, 2] = 2.0 * (x * z + y * w)
        M[1, 0] = 2.0 * (x * y + z * w)
        M[1, 1] = 1.0 - 2.0 * (x * x + z * z)
        M[1, 2] = 2.0 * (y * z - x * w)
        M[2, 0] = 2.0 * (x * z - y * w)
        M[2, 1] = 2.0 * (y * z + x * w)
        M[2, 2] = 1.0 - 2.0 * (x * x + y * y)
        return M

    def _quaternion_slerp(q0, q1, u: float) -> np.ndarray:
        a = np.asarray(q0, dtype=np.float64)
        b = np.asarray(q1, dtype=np.float64)
        a = a / max(1e-12, float(np.linalg.norm(a)))
        b = b / max(1e-12, float(np.linalg.norm(b)))
        dot = float(np.dot(a, b))
        if dot < 0.0:
            dot = -dot
            b = -b
        dot = min(1.0, max(-1.0, dot))
        if dot > 0.9995:
            out = (1.0 - u) * a + u * b
            return out / max(1e-12, float(np.linalg.norm(out)))
        th = math.acos(dot)
        s = math.sin(th)
        out = (math.sin((1.0 - u) * th) / s) * a + (math.sin(u * th) / s) * b
        return out / max(1e-12, float(np.linalg.norm(out)))

    tf_trans.euler_matrix = _euler_matrix  # type: ignore[attr-defined]
    tf_trans.quaternion_matrix = _quaternion_matrix  # type: ignore[attr-defined]
    tf_trans.quaternion_slerp = _quaternion_slerp  # type: ignore[attr-defined]
    tf_mod.transformations = tf_trans  # type: ignore[attr-defined]
    sys.modules["tf"] = tf_mod
    sys.modules["tf.transformations"] = tf_trans

from tf.transformations import quaternion_matrix, quaternion_slerp  # noqa: E402

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from build_semantic_ground_truth import (  # noqa: E402
    Renderer,
    SceneBuilder,
    overlay_image,
)


def _interp_pose(stamps: List[int], poses: List[Tuple[np.ndarray, List[float]]], target_ns: int) -> Tuple[np.ndarray, float]:
    pos = bisect.bisect_left(stamps, target_ns)
    if pos == 0:
        p0, q0 = poses[0]
        mat = quaternion_matrix(q0)
        mat[:3, 3] = p0
        return mat, abs(stamps[0] - target_ns) / 1e6
    if pos >= len(stamps):
        p0, q0 = poses[-1]
        mat = quaternion_matrix(q0)
        mat[:3, 3] = p0
        return mat, abs(stamps[-1] - target_ns) / 1e6

    t0, t1 = stamps[pos - 1], stamps[pos]
    p0, q0 = poses[pos - 1]
    p1, q1 = poses[pos]
    u = float(target_ns - t0) / max(1.0, float(t1 - t0))
    p = (1.0 - u) * p0 + u * p1
    q = quaternion_slerp(q0, q1, u)
    mat = quaternion_matrix(q)
    mat[:3, 3] = p
    return mat, (t1 - t0) / 1e6


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-truth-json", type=Path, required=True)
    parser.add_argument("--frames-manifest", type=Path, required=True)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-roots", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--far-clip", type=float, default=500.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    fman = json.loads(args.frames_manifest.read_text(encoding="utf-8"))
    ct = json.loads(args.camera_truth_json.read_text(encoding="utf-8"))

    camera_info = ct["camera_info"]
    T_base_cam = np.asarray(ct["T_base_cam"], dtype=np.float64)
    stamps = [int(r[0]) for r in ct["truth_poses"]]
    poses = [(np.asarray(r[1:4], dtype=np.float64), [float(v) for v in r[4:8]]) for r in ct["truth_poses"]]

    frames = fman["frames"][:: max(1, args.stride)]
    if args.limit is not None:
        frames = frames[: args.limit]

    t0 = time.perf_counter()
    scene = SceneBuilder(args.world, args.model_roots, config).build()
    print(
        f"[HighAlt-GT] Scene built: {sum(v[1] for v in scene.counts.values()):,} triangles "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    renderer = Renderer(scene, config, camera_info, args.far_clip)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "masks").mkdir(exist_ok=True)
    (args.output / "overlays").mkdir(exist_ok=True)

    rows = []
    totals = defaultdict(int)
    for idx, rec in enumerate(frames):
        stamp_s = float(rec["stamp_s"])
        stamp_ns = int(round(stamp_s * 1e9))
        rgb_path = Path(rec["image_path"])
        if not rgb_path.is_file():
            rgb_path = args.frames_manifest.parent / rgb_path.name
        world_from_base, gap_ms = _interp_pose(stamps, poses, stamp_ns)
        world_from_cam = world_from_base @ T_base_cam
        labels, _ = renderer.render(world_from_cam)

        name = rgb_path.stem
        mask_path = args.output / "masks" / f"{name}.png"
        Image.fromarray(labels, mode="L").save(mask_path)

        if idx % 20 == 0 or args.limit is not None:
            rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
            ov = overlay_image(rgb, labels, config)
            Image.fromarray(ov, mode="RGB").save(args.output / "overlays" / f"{name}.jpg", quality=90)

        vals, cnts = np.unique(labels, return_counts=True)
        cpix = {str(int(v)): int(c) for v, c in zip(vals, cnts)}
        for v, c in zip(vals, cnts):
            totals[int(v)] += int(c)

        rows.append(
            {
                "index": idx,
                "stamp_s": stamp_s,
                "image_path": str(rgb_path.resolve()),
                "mask_path": str(mask_path.resolve()),
                "uav_xyz": [float(v) for v in world_from_base[:3, 3]],
                "truth_gap_ms": round(gap_ms, 3),
                "class_pixels": cpix,
            }
        )
        if (idx + 1) % 25 == 0 or idx + 1 == len(frames):
            print(f"[HighAlt-GT] Rendered {idx + 1}/{len(frames)} frames (z={world_from_base[2,3]:.1f}m)", flush=True)

    manifest = {
        "schema_version": 2,
        "world": str(args.world.resolve()),
        "camera_info": camera_info,
        "frame_count": len(rows),
        "class_pixel_totals": {str(k): int(v) for k, v in sorted(totals.items())},
        "frames": rows,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[HighAlt-GT] Done. Totals:", json.dumps(manifest["class_pixel_totals"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
