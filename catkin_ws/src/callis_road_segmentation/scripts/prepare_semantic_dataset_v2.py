#!/usr/bin/env python3
"""Build the leakage-free multi-route semantic split for U-Net v2.

The four SDF ground-truth sources do not store per-frame world coordinates in
their ``manifest.json`` rows.  This script first looks for explicit
``world_x_m`` / ``world_y_m`` (and a few equivalent pose layouts) and, when
they are absent, resolves the frame pose from the source bag's
``/gazebo/link_states`` ``callis::base_link`` track at ``rgb_stamp_ns``.  The
resolved table is cached so later runs are fast and deterministic.

Outputs (inside ``--output-dir``):
  * ``split_manifest_v2.json`` -- v1 row schema plus world/route metadata.
  * ``dataset_summary.json``   -- counts, class pixels, spatial verification.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CLASSES = REPO_ROOT / "catkin_ws/src/callis_road_segmentation/config/semantic_classes_v1.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts/sitl/callis_semantic_unet_v2_20261128/dataset"
DEFAULT_POSE_CACHE = REPO_ROOT / "artifacts/sitl/callis_semantic_unet_v2_20261128/pose_cache"

DEFAULT_SOURCES = {
    "7m_20m": {
        "path": REPO_ROOT / "artifacts/sitl/callis_semantic_unet_v1_20261126_144800/dataset/source_7m_v2",
        "route_group": "7m",
    },
    "10m_18m": {
        "path": REPO_ROOT / "artifacts/sitl/callis_semantic_unet_v1_20261126_144800/dataset/source_10m_v3",
        "route_group": "10m",
    },
    "7m_100m": {
        "path": REPO_ROOT / "artifacts/sitl/callis_7m_100m_loop_20261126_170832/evaluation/sdf_ground_truth_1hz",
        "route_group": "7m",
    },
    "7m_62m": {
        "path": REPO_ROOT / "artifacts/sitl/callis_7m_gap_rescan_20261126_200420/evaluation/sdf_ground_truth_1hz",
        "route_group": "7m",
    },
}

# Half-open x intervals used by the route-level split policy, in metres.
SPATIAL_POLICY = {
    "test_10m_cross_route": {"route_group": "10m", "note": "all 10m_18m frames (y ~= -45 m)"},
    "test_7m_far": {"route_group": "7m", "x_min": 38.0, "x_max": None},
    "buffer_1": {"route_group": "7m", "x_min": 34.0, "x_max": 38.0},
    "validation": {"route_group": "7m", "x_min": 20.0, "x_max": 24.0},
    "buffer_2": {"route_group": "7m", "x_min": 18.5, "x_max": 20.0,
                 "extra_intervals": [[24.0, 25.5]]},
    "train": {"route_group": "7m", "x_min": None, "x_max": 18.5,
              "extra_intervals": [[25.5, 34.0]]},
}
SEVEN_M_SPLITS = ("train", "validation", "test_7m_far", "buffer_1", "buffer_2")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _pair_from_mapping(value):
    """Extract ``(x, y)`` from common pose/coordinate field layouts."""
    if not isinstance(value, dict):
        return None
    for x_key, y_key in (
        ("world_x_m", "world_y_m"),
        ("world_x", "world_y"),
        ("x_m", "y_m"),
        ("x", "y"),
    ):
        if _finite(value.get(x_key)) and _finite(value.get(y_key)):
            return float(value[x_key]), float(value[y_key])
    for key in ("world_xy_m", "position_world_xy_m", "xy_world_m", "world_xy"):
        pair = value.get(key)
        if isinstance(pair, (list, tuple)) and len(pair) >= 2 and _finite(pair[0]) and _finite(pair[1]):
            return float(pair[0]), float(pair[1])
        if isinstance(pair, dict) and _finite(pair.get("x")) and _finite(pair.get("y")):
            return float(pair["x"]), float(pair["y"])
    for key in ("camera_position_world_xyz", "position_world_xyz", "world_position_xyz"):
        pair = value.get(key)
        if isinstance(pair, (list, tuple)) and len(pair) >= 2 and _finite(pair[0]) and _finite(pair[1]):
            return float(pair[0]), float(pair[1])
    for key in ("pose", "camera_pose", "world_pose", "base_link_pose"):
        pose = value.get(key)
        if isinstance(pose, dict):
            for position_key in ("position", "translation", "position_world_xyz"):
                position = pose.get(position_key)
                if isinstance(position, dict) and _finite(position.get("x")) and _finite(position.get("y")):
                    return float(position["x"]), float(position["y"])
                if isinstance(position, (list, tuple)) and len(position) >= 2:
                    if _finite(position[0]) and _finite(position[1]):
                        return float(position[0]), float(position[1])
            pair = _pair_from_mapping(pose)
            if pair is not None:
                return pair
        if isinstance(pose, (list, tuple)) and len(pose) >= 2 and _finite(pose[0]) and _finite(pose[1]):
            return float(pose[0]), float(pose[1])
    return None


def frame_world_xy(frame, manifest=None):
    """Return explicit ``(x, y)`` for a frame, or ``None`` if absent."""
    pair = _pair_from_mapping(frame)
    if pair is not None:
        return pair
    if not isinstance(manifest, dict):
        return None
    index = frame.get("index")
    for key in ("frame_world_xy", "world_xy_by_index", "world_xy_m_by_index"):
        table = manifest.get(key)
        if isinstance(table, dict):
            pair = table.get(str(index), table.get(index))
            if isinstance(pair, (list, tuple)) and len(pair) >= 2 and _finite(pair[0]) and _finite(pair[1]):
                return float(pair[0]), float(pair[1])
            if isinstance(pair, dict) and _finite(pair.get("x")) and _finite(pair.get("y")):
                return float(pair["x"]), float(pair["y"])
    return None


def resolve_source_path(value, source_dir):
    """Resolve relative paths and remap stale ``/workspace`` container paths."""
    path = Path(str(value))
    if path.is_absolute():
        if path.exists():
            return path.resolve()
        parts = path.parts
        if len(parts) > 2 and parts[1] == "workspace":
            remapped = REPO_ROOT.joinpath(*parts[2:])
            if remapped.exists():
                return remapped.resolve()
        return path
    return (Path(source_dir) / path).resolve()


def _pose_values(values):
    if isinstance(values, dict):
        if _finite(values.get("x")) and _finite(values.get("y")):
            return [float(values["x"]), float(values["y"])]
        return None
    if isinstance(values, (list, tuple)) and len(values) >= 2:
        return [float(value) for value in values]
    return None


class PoseTable:
    """Linear-interpolation lookup for one bag's base-link world track."""

    def __init__(self, poses, max_gap_ns=500_000_000):
        normalised = {}
        for stamp, values in poses.items():
            pair = _pose_values(values)
            if pair is not None:
                normalised[int(stamp)] = pair
        self.values = normalised
        if not self.values:
            raise ValueError("empty pose table")
        self.stamps = sorted(self.values)
        self.max_gap_ns = int(max_gap_ns)

    def at(self, stamp_ns):
        target = int(stamp_ns)
        index = bisect.bisect_left(self.stamps, target)
        if index < len(self.stamps) and self.stamps[index] == target:
            value = self.values[target]
            return value[0], value[1], [target, target]
        if index == 0 or index == len(self.stamps):
            raise ValueError(f"no pose bracket for {target} ns")
        before, after = self.stamps[index - 1], self.stamps[index]
        if after - before > self.max_gap_ns:
            raise ValueError(
                f"pose gap {(after - before) / 1e6:.1f} ms exceeds limit at {target} ns")
        ratio = (target - before) / (after - before)
        p0, p1 = self.values[before], self.values[after]
        x = (1.0 - ratio) * p0[0] + ratio * p1[0]
        y = (1.0 - ratio) * p0[1] + ratio * p1[1]
        return x, y, [before, after]


def _pose_dict_from_json(document):
    if isinstance(document, dict) and isinstance(document.get("poses"), dict):
        return {int(stamp): values for stamp, values in document["poses"].items()}
    if isinstance(document, dict) and "frames" in document:
        poses = {}
        for row in document["frames"]:
            stamp = row.get("rgb_stamp_ns", row.get("stamp_ns"))
            pair = _pair_from_mapping(row)
            if stamp is not None and pair is not None:
                poses[int(stamp)] = pair
        return poses
    if isinstance(document, dict):
        poses = {}
        for stamp, values in document.items():
            if str(stamp).lstrip("-").isdigit() and isinstance(values, (list, tuple)) and len(values) >= 2:
                poses[int(stamp)] = values
        return poses
    if isinstance(document, list):
        poses = {}
        for row in document:
            stamp = row.get("rgb_stamp_ns", row.get("stamp_ns"))
            pair = _pair_from_mapping(row)
            if stamp is not None and pair is not None:
                poses[int(stamp)] = pair
        return poses
    return {}


def load_pose_file(path):
    return PoseTable(_pose_dict_from_json(json.loads(Path(path).read_text(encoding="utf-8"))))


def _base_link_index(names):
    names = list(names)
    for candidate in ("callis::base_link", "callis/base_link", "base_link"):
        if candidate in names:
            return names.index(candidate)
    for index, name in enumerate(names):
        if str(name).endswith("base_link"):
            return index
    raise ValueError(f"no base_link in /gazebo/link_states names: {names[:8]}")


def extract_poses_from_bag(bag_path):
    """Read ``/gazebo/link_states`` with ROS rosbag or pure-Python rosbags."""
    bag_path = Path(bag_path)
    poses = {}
    errors = []
    try:
        import rosbag  # type: ignore

        with rosbag.Bag(str(bag_path), "r") as bag:
            for topic, message, stamp in bag.read_messages(topics=["/gazebo/link_states"]):
                index = _base_link_index(message.name)
                pose = message.pose[index]
                p, q = pose.position, pose.orientation
                poses[int(stamp.to_nsec())] = [
                    float(p.x), float(p.y), float(p.z),
                    float(q.x), float(q.y), float(q.z), float(q.w),
                ]
        if poses:
            return poses
    except Exception as error:  # lz4/ROS Python mismatch is common on Python 3.10
        errors.append(f"rosbag: {error}")

    try:
        from rosbags.rosbag1 import Reader
        from rosbags.typesys import Stores, get_typestore
        from rosbags.typesys.msg import get_types_from_msg

        with Reader(str(bag_path)) as reader:
            connections = [c for c in reader.connections if c.topic == "/gazebo/link_states"]
            if not connections:
                raise ValueError("bag has no /gazebo/link_states")
            typestore = get_typestore(Stores.ROS1_NOETIC)
            for connection in connections:
                msgdef = connection.msgdef
                if hasattr(msgdef, "data"):
                    msgdef = msgdef.data
                typestore.register(get_types_from_msg(str(msgdef), connection.msgtype))
            for connection, stamp, raw in reader.messages(connections=connections):
                message = typestore.deserialize_ros1(raw, connection.msgtype)
                index = _base_link_index(message.name)
                pose = message.pose[index]
                p, q = pose.position, pose.orientation
                poses[int(stamp)] = [
                    float(p.x), float(p.y), float(p.z),
                    float(q.x), float(q.y), float(q.z), float(q.w),
                ]
        if poses:
            return poses
    except Exception as error:
        errors.append(f"rosbags: {error}")
    raise RuntimeError(
        "could not read /gazebo/link_states from "
        f"{bag_path}; install ROS rosbag or `pip install rosbags`, or provide a "
        f"pose cache (errors: {'; '.join(errors)})")


class PoseResolver:
    """Lazy per-route pose table loader with JSON caching."""

    def __init__(self, cache_dir=None, tables=None, max_gap_ns=500_000_000):
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else None
        self.tables = dict(tables or {})
        self.max_gap_ns = int(max_gap_ns)

    def _cached_path(self, run_id):
        return self.cache_dir / f"{run_id}.json" if self.cache_dir else None

    def get(self, run_id, manifest, source_dir):
        if run_id in self.tables:
            return self.tables[run_id]
        cached = self._cached_path(run_id)
        if cached is not None and cached.is_file():
            table = load_pose_file(cached)
            self.tables[run_id] = table
            return table
        bag_value = manifest.get("bag")
        if not bag_value:
            raise ValueError(
                f"{run_id}: manifest has no per-frame world_x_m/world_y_m and no bag path")
        bag_path = resolve_source_path(bag_value, source_dir)
        poses = extract_poses_from_bag(bag_path)
        table = PoseTable(poses, self.max_gap_ns)
        self.tables[run_id] = table
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps({
                "schema_version": 1,
                "run_id": run_id,
                "bag": str(bag_path),
                "pose_source": "/gazebo/link_states callis::base_link; linear interpolation at rgb_stamp_ns",
                "poses": {str(stamp): list(values) for stamp, values in sorted(poses.items())},
            }, indent=2) + "\n", encoding="utf-8")
        return table


def read_source_records(source_dir, run_id, route_group, pose_resolver=None,
                        verify_files=True):
    source_dir = Path(source_dir)
    manifest_path = source_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing source manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = manifest.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"source manifest has no frames: {manifest_path}")
    records = []
    table = None
    for frame in frames:
        stamp = int(frame["rgb_stamp_ns"])
        pair = frame_world_xy(frame, manifest)
        bracket = frame.get("truth_bracket_ns")
        if pair is None:
            if pose_resolver is None:
                raise ValueError(
                    f"{run_id} frame {frame.get('index')}: no world x/y in the source "
                    "manifest and no pose resolver was provided")
            if table is None:
                table = pose_resolver.get(run_id, manifest, source_dir)
            x, y, pose_bracket = table.at(stamp)
            if bracket is None:
                bracket = pose_bracket
        else:
            x, y = pair
        if bracket is None:
            bracket = [stamp, stamp]
        bracket = [int(bracket[0]), int(bracket[1])]
        image = resolve_source_path(frame["source_image"], source_dir)
        mask = resolve_source_path(frame["mask"], source_dir)
        if verify_files:
            for path in (image, mask):
                if not path.is_file():
                    raise FileNotFoundError(f"{run_id} frame {frame.get('index')}: missing {path}")
        gap_ms = frame.get("truth_gap_ms")
        if gap_ms is None:
            gap_ms = (bracket[1] - bracket[0]) / 1e6
        class_pixels = {int(key): int(value) for key, value in frame.get("class_pixels", {}).items()}
        records.append({
            "run_id": run_id,
            "index": int(frame["index"]),
            "rgb_stamp_ns": stamp,
            "image": str(image),
            "image_sha256": frame["source_image_sha256"],
            "mask": str(mask),
            "mask_sha256": frame["mask_sha256"],
            "class_pixels": class_pixels,
            "pose_bracket_ns": bracket,
            "truth_gap_ms": float(gap_ms),
            "world_x_m": float(x),
            "world_y_m": float(y),
            "route_group": route_group,
        })
    return manifest_path, manifest, records


def assign_split(run_id, route_group, world_x_m):
    """Assign one frame to a split using the documented spatial policy."""
    x = float(world_x_m)
    if not math.isfinite(x):
        raise ValueError(f"{run_id}: non-finite world_x_m {world_x_m!r}")
    if route_group == "10m":
        return "test_10m_cross_route"
    if route_group != "7m":
        raise ValueError(f"{run_id}: unsupported route_group {route_group!r}")
    if run_id == "7m_100m" and x >= 38.0:
        return "test_7m_far"
    if 34.0 <= x < 38.0:
        return "buffer_1"
    if 20.0 <= x < 24.0:
        return "validation"
    if 18.5 <= x < 20.0 or 24.0 <= x < 25.5:
        return "buffer_2"
    if x < 18.5 or 25.5 <= x < 34.0:
        return "train"
    raise ValueError(
        f"{run_id}: x={x:.3f} m is outside the 7m policy; only 7m_100m may enter "
        "test_7m_far (x >= 38 m)")


def split_intervals(split):
    if split == "train":
        return [(None, 18.5), (25.5, 34.0)]
    if split == "buffer_2":
        return [(18.5, 20.0), (24.0, 25.5)]
    if split == "validation":
        return [(20.0, 24.0)]
    if split == "buffer_1":
        return [(34.0, 38.0)]
    if split == "test_7m_far":
        return [(38.0, None)]
    return []


def interval_length(interval):
    low, high = interval
    if high is None or low is None:
        return math.inf
    return max(0.0, high - low)


def interval_overlap(first, second):
    low = max(-math.inf if first[0] is None else first[0],
              -math.inf if second[0] is None else second[0])
    high = min(math.inf if first[1] is None else first[1],
               math.inf if second[1] is None else second[1])
    return max(0.0, high - low) if high > low else 0.0


def spatial_overlap(first_split, second_split):
    total = 0.0
    for first in split_intervals(first_split):
        for second in split_intervals(second_split):
            total += interval_overlap(first, second)
    return total


def _bounds(rows):
    if not rows:
        return {"frame_count": 0, "x_min_m": None, "x_max_m": None,
                "y_min_m": None, "y_max_m": None}
    return {
        "frame_count": len(rows),
        "x_min_m": min(row["world_x_m"] for row in rows),
        "x_max_m": max(row["world_x_m"] for row in rows),
        "y_min_m": min(row["world_y_m"] for row in rows),
        "y_max_m": max(row["world_y_m"] for row in rows),
    }


def _class_totals(rows, class_ids):
    totals = Counter({int(class_id): 0 for class_id in class_ids})
    totals[255] = 0
    frame_counts = Counter({255: 0})
    for row in rows:
        for class_id, pixels in row["class_pixels"].items():
            totals[int(class_id)] += int(pixels)
        for class_id in list(class_ids) + [255]:
            if row["class_pixels"].get(class_id, 0) > 0:
                frame_counts[class_id] += 1
    total = sum(totals.values())
    return {
        "frame_count": len(rows),
        "frames_by_run": dict(Counter(row["run_id"] for row in rows)),
        "frames_by_route_group": dict(Counter(row["route_group"] for row in rows)),
        "pixel_count_by_semantic_id": {str(key): int(totals[key]) for key in sorted(totals)},
        "pixel_fraction_by_semantic_id": {
            str(key): (float(totals[key]) / total if total else 0.0) for key in sorted(totals)},
        "frames_with_class_by_semantic_id": {
            str(key): int(frame_counts[key]) for key in sorted(list(class_ids) + [255])},
    }


def _validate_split_policy(splits, records):
    problems = []
    assignment = {}
    for split, rows in splits.items():
        for row in rows:
            key = (row["run_id"], row["index"])
            if key in assignment:
                problems.append(f"frame assigned twice: {key} ({assignment[key]} and {split})")
            assignment[key] = split
    if len(assignment) != len(records):
        problems.append(f"{len(records) - len(assignment)} frame(s) were not assigned")
    for split in ("train", "validation", "test_7m_far"):
        for row in splits.get(split, []):
            intervals = split_intervals(split)
            if not any((low is None or row["world_x_m"] >= low) and
                       (high is None or row["world_x_m"] < high) for low, high in intervals):
                problems.append(
                    f"{split} frame {row['run_id']}/{row['index']} x={row['world_x_m']:.3f} "
                    "is outside the split interval")
    for split in ("buffer_1", "buffer_2"):
        for row in splits.get(split, []):
            intervals = split_intervals(split)
            if not any((low is None or row["world_x_m"] >= low) and
                       (high is None or row["world_x_m"] < high) for low, high in intervals):
                problems.append(
                    f"{split} frame {row['run_id']}/{row['index']} x={row['world_x_m']:.3f} "
                    "is outside the buffer interval")
    for row in splits.get("test_7m_far", []):
        if row["run_id"] != "7m_100m":
            problems.append(
                f"test_7m_far contains non-7m_100m frame {row['run_id']}/{row['index']}")
    for row in splits.get("test_10m_cross_route", []):
        if row["route_group"] != "10m":
            problems.append(
                f"test_10m_cross_route contains non-10m frame {row['run_id']}/{row['index']}")
    return problems


def _duplicate_hashes(splits):
    seen = {}
    duplicates = []
    for split, rows in splits.items():
        for row in rows:
            digest = row["image_sha256"]
            if digest in seen and seen[digest][0] != split:
                duplicates.append({
                    "sha256": digest,
                    "first": {"split": seen[digest][0], "run_id": seen[digest][1],
                              "index": seen[digest][2]},
                    "second": {"split": split, "run_id": row["run_id"], "index": row["index"]},
                })
            seen[digest] = (split, row["run_id"], row["index"])
    return duplicates


def _exact_xy_duplicates(splits):
    seen = {}
    duplicates = []
    for split in ("train", "validation", "test_7m_far", "test_10m_cross_route"):
        for row in splits.get(split, []):
            key = (round(row["world_x_m"], 3), round(row["world_y_m"], 3))
            if key in seen and seen[key][0] != split:
                duplicates.append({
                    "world_xy_m": list(key),
                    "first": {"split": seen[key][0], "run_id": seen[key][1],
                              "index": seen[key][2]},
                    "second": {"split": split, "run_id": row["run_id"],
                               "index": row["index"]},
                })
            seen[key] = (split, row["run_id"], row["index"])
    return duplicates


def _spatial_verification(splits, records, duplicate_hashes):
    bounds = {name: _bounds(rows) for name, rows in splits.items()}
    for name in ("buffer_1", "buffer_2"):
        bounds[name] = _bounds(splits.get(name, []))
    pairwise = {}
    for first in SEVEN_M_SPLITS:
        for second in SEVEN_M_SPLITS:
            if first >= second:
                continue
            pairwise[f"{first}__{second}"] = spatial_overlap(first, second)
    overlap_zero = all(value == 0.0 for value in pairwise.values())

    ten_rows = splits.get("test_10m_cross_route", [])
    exact_xy_duplicates = _exact_xy_duplicates(splits)
    seven_rows = [row for row in records if row["route_group"] == "7m"]
    ten_y = [row["world_y_m"] for row in ten_rows]
    seven_y = [row["world_y_m"] for row in seven_rows]
    y_gap = None
    if ten_y and seven_y:
        y_gap = min(abs(a - b) for a in ten_y for b in seven_y)
    x_gap = None
    if ten_rows and seven_rows:
        x_gap = min(seven_rows, key=lambda row: row["world_x_m"])["world_x_m"] - \
            max(row["world_x_m"] for row in ten_rows)

    seven_assigned = {key for split in SEVEN_M_SPLITS for key in
                      ((row["run_id"], row["index"]) for row in splits.get(split, []))}
    seven_total = {(row["run_id"], row["index"]) for row in seven_rows}
    buffers = {key for split in ("buffer_1", "buffer_2")
               for key in ((row["run_id"], row["index"]) for row in splits.get(split, []))}
    split_members = {key for split in ("train", "validation", "test_7m_far")
                     for key in ((row["run_id"], row["index"]) for row in splits.get(split, []))}

    checks = {
        "all_7m_frames_assigned": seven_assigned == seven_total,
        "buffers_excluded_from_train_validation_test": not (buffers & split_members),
        "all_split_frames_accounted_for": (split_members | buffers) == seven_total,
        "pairwise_7m_x_interval_overlap_zero": overlap_zero,
        "test_7m_far_min_x_ge_38m": all(row["world_x_m"] >= 38.0
                                       for row in splits.get("test_7m_far", [])),
        "buffer_1_within_34_38m": all(34.0 <= row["world_x_m"] < 38.0
                                      for row in splits.get("buffer_1", [])),
        "validation_within_20_24m": all(20.0 <= row["world_x_m"] < 24.0
                                        for row in splits.get("validation", [])),
        "buffer_2_within_18_5_20_or_24_25_5m": all(
            18.5 <= row["world_x_m"] < 20.0 or 24.0 <= row["world_x_m"] < 25.5
            for row in splits.get("buffer_2", [])),
        "train_avoids_buffers": all(
            row["world_x_m"] < 18.5 or 25.5 <= row["world_x_m"] < 34.0
            for row in splits.get("train", [])),
        "cross_route_10m_x_disjoint": x_gap is not None and x_gap > 0.0,
        "cross_route_10m_y_disjoint": y_gap is not None and y_gap > 1.0,
        "duplicate_rgb_hash_across_splits_zero": not duplicate_hashes,
        "exact_world_xy_duplicates_across_splits_zero": not exact_xy_duplicates,
    }
    return {
        "policy": SPATIAL_POLICY,
        "split_bounds": bounds,
        "pairwise_x_interval_overlap_m": pairwise,
        "cross_route": {
            "seven_m_x_range_m": [min((row["world_x_m"] for row in seven_rows), default=None),
                                  max((row["world_x_m"] for row in seven_rows), default=None)],
            "ten_m_x_range_m": [min((row["world_x_m"] for row in ten_rows), default=None),
                                max((row["world_x_m"] for row in ten_rows), default=None)],
            "ten_m_y_range_m": [min(ten_y, default=None), max(ten_y, default=None)],
            "seven_m_y_range_m": [min(seven_y, default=None), max(seven_y, default=None)],
            "x_gap_m": x_gap,
            "minimum_abs_y_gap_m": y_gap,
        },
        "duplicate_rgb_hashes_across_splits": duplicate_hashes,
        "exact_world_xy_duplicates_across_splits": exact_xy_duplicates,
        "checks": checks,
        "passed": all(checks.values()),
    }


def _route_summary(records, splits):
    summary = {}
    for run_id in sorted({row["run_id"] for row in records}):
        rows = [row for row in records if row["run_id"] == run_id]
        entry = {
            "route_group": rows[0]["route_group"],
            "frame_count": len(rows),
            "splits": dict(Counter(
                split for split, split_rows in splits.items() for row in split_rows
                if row["run_id"] == run_id)),
            "x_min_m": min(row["world_x_m"] for row in rows),
            "x_max_m": max(row["world_x_m"] for row in rows),
            "y_min_m": min(row["world_y_m"] for row in rows),
            "y_max_m": max(row["world_y_m"] for row in rows),
        }
        summary[run_id] = entry
    return summary


def prepare_dataset(source_specs, classes_path, output_dir, pose_cache_dir=None,
                    pose_tables=None, random_seed=42, overwrite=False,
                    verify_files=False):
    """Build and write ``split_manifest_v2.json`` + ``dataset_summary.json``.

    Returns ``(split_document, summary_document)``.
    """
    classes_path = Path(classes_path).resolve()
    classes_cfg = json.loads(classes_path.read_text(encoding="utf-8"))
    all_class_ids = sorted(int(item["id"]) for item in classes_cfg["classes"])
    trainable_ids = sorted(int(item["id"]) for item in classes_cfg["classes"]
                           if item.get("trainable"))
    output_dir = Path(output_dir).resolve()
    split_path = output_dir / "split_manifest_v2.json"
    summary_path = output_dir / "dataset_summary.json"
    if not overwrite and (split_path.exists() or summary_path.exists()):
        raise FileExistsError(f"refusing to overwrite outputs in {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    resolver = PoseResolver(pose_cache_dir, tables=pose_tables)
    records = []
    source_manifests = {}
    camera_info_by_run = {}
    for run_id, spec in source_specs.items():
        source_dir = Path(spec["path"]).resolve()
        manifest_path, manifest, rows = read_source_records(
            source_dir, run_id, spec.get("route_group", "7m"),
            pose_resolver=resolver, verify_files=verify_files)
        records.extend(rows)
        source_manifests[run_id] = {
            "path": str(manifest_path),
            "sha256": sha256(manifest_path),
            "route_group": spec.get("route_group", "7m"),
            "frame_count": len(rows),
            "bag": (str(resolve_source_path(manifest["bag"], source_dir))
                    if manifest.get("bag") else None),
        }
        if manifest.get("camera_info"):
            camera_info_by_run[run_id] = manifest["camera_info"]

    splits = defaultdict(list)
    for row in records:
        splits[assign_split(row["run_id"], row["route_group"], row["world_x_m"])].append(row)
    for split in splits:
        splits[split].sort(key=lambda row: (row["run_id"], row["index"]))
    splits = dict(splits)
    splits["test"] = list(splits.get("test_10m_cross_route", []))
    ordered_splits = {
        "train": splits.get("train", []),
        "validation": splits.get("validation", []),
        "test": splits.get("test", []),
        "test_10m_cross_route": splits.get("test_10m_cross_route", []),
        "test_7m_far": splits.get("test_7m_far", []),
    }
    if "test_7m_far" in splits:
        ordered_splits["test_7m_far"] = splits["test_7m_far"]
    buffers = {
        "buffer_1": splits.get("buffer_1", []),
        "buffer_2": splits.get("buffer_2", []),
    }
    # ``test`` is a compatibility alias of test_10m_cross_route.  Validate the
    # canonical split names only so the alias is not counted as a second
    # assignment or a duplicate RGB hash.
    canonical_splits = {name: rows for name, rows in ordered_splits.items() if name != "test"}
    validation_splits = {**canonical_splits, **buffers}
    problems = _validate_split_policy(validation_splits, records)
    if problems:
        raise ValueError("split policy validation failed:\n- " + "\n- ".join(problems))
    duplicate_hashes = _duplicate_hashes(canonical_splits)
    if duplicate_hashes:
        raise ValueError(f"duplicate RGB content across splits: {duplicate_hashes[:3]}")
    verification = _spatial_verification(validation_splits, records, duplicate_hashes)
    if not verification["passed"]:
        raise ValueError(f"spatial leakage verification failed: {verification['checks']}")

    split_counts = {name: _class_totals(rows, all_class_ids)
                    for name, rows in ordered_splits.items()}
    buffer_counts = {name: _class_totals(rows, all_class_ids)
                     for name, rows in buffers.items()}
    split_document = {
        "schema_version": 2,
        "dataset_version": "callis_multiroute_semantic_v2",
        "random_seed": int(random_seed),
        "split_policy": (
            "Spatial multi-route split. test/test_10m_cross_route = all 57 independent "
            "10m_18m frames (y ~= -45 m). test_7m_far = 7m_100m x >= 38 m. Buffer 1 "
            "[34,38) m is excluded. validation = all 7m x in [20,24) m. Buffer 2 "
            "[18.5,20) and [24,25.5) m is excluded. train = remaining 7m x < 18.5 m "
            "or [25.5,34) m. No RGB hash duplicates across splits."),
        "source_manifests": source_manifests,
        "class_config": {"path": str(classes_path), "sha256": sha256(classes_path),
                         "trainable_semantic_ids": trainable_ids},
        "camera_info_by_run": camera_info_by_run,
        "heldout_test_runs": {
            "test": "10m_18m (spatially disjoint cross-altitude route, y ~= -45 m)",
            "test_7m_far": "7m_100m far corridor x >= 38 m beyond the 7m_62m rescan",
        },
        "spatial_policy": SPATIAL_POLICY,
        "split_counts": split_counts,
        "excluded_buffer_counts": buffer_counts,
        "excluded_buffer_indices": {
            name: [{"run_id": row["run_id"], "index": row["index"],
                    "world_x_m": row["world_x_m"]} for row in rows]
            for name, rows in buffers.items()
        },
        "splits": ordered_splits,
    }
    split_sha = None
    split_path.write_text(json.dumps(split_document, indent=2) + "\n", encoding="utf-8")
    split_sha = sha256(split_path)

    summary_document = {
        "schema_version": 2,
        "dataset_version": "callis_multiroute_semantic_v2",
        "created_utc": utc_now(),
        "random_seed": int(random_seed),
        "split_policy": split_document["split_policy"],
        "split_manifest": {"path": str(split_path), "sha256": split_sha},
        "classes": {"path": str(classes_path), "sha256": sha256(classes_path),
                    "all_semantic_ids": all_class_ids,
                    "trainable_semantic_ids": trainable_ids},
        "sources": source_manifests,
        "route_summary": _route_summary(records, validation_splits),
        "split_counts": split_counts,
        "excluded_buffer_counts": buffer_counts,
        "pixel_class_distribution_by_split": {
            name: {
                "pixel_count_by_semantic_id": counts["pixel_count_by_semantic_id"],
                "pixel_fraction_by_semantic_id": counts["pixel_fraction_by_semantic_id"],
            } for name, counts in split_counts.items()
        },
        "pixel_class_distribution": {
            name: counts["pixel_count_by_semantic_id"]
            for name, counts in split_counts.items()
        },
        "spatial_bounds": {
            **verification["split_bounds"],
            "test": verification["split_bounds"]["test_10m_cross_route"],
        },
        "spatial_leakage_verification": verification,
        "spatial_bounds_verification": verification,
        "total_frames": len(records),
        "notes": (
            "The four SDF source manifests carry bag paths, frame stamps, masks and "
            "class_pixels but no per-frame world coordinates. world_x_m/world_y_m are "
            "read from explicit manifest fields when present, otherwise resolved from "
            "/gazebo/link_states callis::base_link at rgb_stamp_ns (linear interpolation) "
            "and cached. /workspace container paths are remapped to the repository root."),
    }
    if not verification["passed"]:
        raise ValueError("spatial verification failed before writing summary")
    summary_path.write_text(json.dumps(summary_document, indent=2) + "\n", encoding="utf-8")
    return split_document, summary_document


def _parse_source_overrides(values):
    specs = {run_id: dict(spec) for run_id, spec in DEFAULT_SOURCES.items()}
    for value in values:
        if "=" not in value:
            raise argparse.ArgumentTypeError(f"--source expects RUN_ID=PATH, got {value!r}")
        run_id, path = value.split("=", 1)
        if run_id not in specs:
            raise argparse.ArgumentTypeError(
                f"unknown source {run_id!r}; choose from {sorted(specs)}")
        specs[run_id]["path"] = Path(path).expanduser()
    return specs


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="directory for split_manifest_v2.json and dataset_summary.json")
    parser.add_argument("--classes", type=Path, default=DEFAULT_CLASSES)
    parser.add_argument("--source", action="append", default=[], metavar="RUN_ID=PATH",
                        help="override one of the four default source directories")
    parser.add_argument("--pose-cache-dir", type=Path, default=DEFAULT_POSE_CACHE,
                        help="JSON pose-table cache (also accepts precomputed tables)")
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true",
                        help="replace existing split_manifest_v2.json/dataset_summary.json")
    parser.add_argument("--verify-files", action="store_true",
                        help="require every source image/mask path to exist")
    args = parser.parse_args()
    source_specs = _parse_source_overrides(args.source)
    split_document, summary_document = prepare_dataset(
        source_specs, args.classes, args.output_dir,
        pose_cache_dir=args.pose_cache_dir, random_seed=args.random_seed,
        overwrite=args.overwrite, verify_files=args.verify_files)
    print(json.dumps({
        "split_manifest": summary_document["split_manifest"],
        "total_frames": summary_document["total_frames"],
        "split_counts": {name: counts["frame_count"]
                         for name, counts in split_document["split_counts"].items()},
        "excluded_buffer_counts": {name: counts["frame_count"]
                                   for name, counts in split_document["excluded_buffer_counts"].items()},
        "spatial_verification_passed": summary_document["spatial_leakage_verification"]["passed"],
    }, indent=2))


if __name__ == "__main__":
    main()