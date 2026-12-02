#!/usr/bin/env python3
"""Causally fuse timestamped multi-class predictions into a FAST-LIO 3-D map.

The existing fuse_road_semantics.py remains the legacy binary interface. This
entry point uses the same route-start alignment, pose interpolation, camera
calibration and pixel z-buffer visibility helpers, with stable Callis class IDs.

Phase 3 additions (all default-off so the historical CLI stays compatible):
``--projection-mode global`` projects every accepted frame onto the complete
full-bag map; ``--z-buffer-tolerance-m`` retains same-pixel surfaces within a
depth slab while rejecting occluded background; ``--camera-max-depth-m``
replaces the hard-coded 30 m clip; ``--probs-dir`` accumulates full per-class
softmax vectors (``probs_u8 / 255``) instead of single-class votes; and
``--single-view-min-confidence`` gates one-observation voxels explicitly.

``--anchor`` selects how ``camera_init`` poses enter the map frame:

``route-start`` (default)
    The historical single rigid alignment at ``LEG_1_START``; requires Gazebo
    truth in the bag and is byte-for-byte the old regression path.
``camera-init``
    ``T_world_lio = I``; the map stays in the pure FAST-LIO frame and the bag
    does not need ``/gazebo/link_states``.
``fixed``
    A rigid 4x4 anchor loaded from ``--anchor-file``; also truth-free.
"""
import argparse
import bisect
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import semantic_fusion_utils as fusion_utils

#: Defaults kept identical to the legacy ``fuse_road_semantics`` constants and
#: the historical ``fuse_semantic_classes`` CLI.
DEFAULT_CAMERA_MAX_DEPTH_M = 30.0
DEFAULT_GROUND_Z = 0.0125
DEFAULT_VOXEL_M = 0.10
ANCHOR_MODES = ("route-start", "camera-init", "fixed")

# ``fuse_road_semantics`` and ``pose_alignment`` import ROS (rosbag, tf,
# sensor_msgs).  Import them lazily so this module remains importable in host
# unit tests; every CLI path still requires the real ROS environment and fails
# with a clear message when it is missing.
legacy = None
pose_alignment = None


def _import_legacy():
    global legacy
    if legacy is not None:
        return legacy
    try:
        import fuse_road_semantics as module
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "fuse_semantic_classes requires the Callis ROS environment "
            "(rosbag, tf, sensor_msgs); missing module: "
            f"{error.name}") from error
    legacy = module
    return legacy


def _import_pose_alignment():
    global pose_alignment
    if pose_alignment is not None:
        return pose_alignment
    try:
        import pose_alignment as module
    except ImportError:
        module_dir = Path(__file__).resolve().parents[2] / "callis_lio_mapping" / "scripts"
        if str(module_dir) not in sys.path:
            sys.path.insert(0, str(module_dir))
        try:
            import pose_alignment as module
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "fuse_semantic_classes requires the Callis ROS environment "
                "(tf); missing module: "
                f"{error.name}") from error
    pose_alignment = module
    return pose_alignment


# Preserve the historical import surface when ROS is available, but keep the
# module importable on a host machine without rosbag/tf.
try:
    _import_legacy()
except RuntimeError:
    pass
try:
    _import_pose_alignment()
except RuntimeError:
    pass


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nearest(stamps, target):
    index = bisect.bisect_left(stamps, target)
    if index == 0:
        return stamps[0]
    if index == len(stamps):
        return stamps[-1]
    return min((stamps[index - 1], stamps[index]), key=lambda stamp: abs(stamp - target))


def project_visible_pixels(points, world_camera, calibration,
                           camera_max_depth_m=DEFAULT_CAMERA_MAX_DEPTH_M,
                           z_buffer_tolerance_m=0.0):
    """Project points and return visibility observations.

    Returns ``(indexes, pixels, u, v, depth)`` where ``pixels = v * width + u``
    and ``indexes`` index the input ``points`` array.

    ``z_buffer_tolerance_m == 0`` is the exact legacy nearest-point-per-pixel
    z-buffer.  When positive, every point at a pixel whose camera depth is
    ``z <= min_depth(u, v) + tolerance`` is kept.  Points behind
    ``min_depth + tolerance`` are strictly rejected, so an occluded background
    surface cannot leak into a frame.
    """
    if camera_max_depth_m <= 0:
        raise ValueError("camera_max_depth_m must be positive")
    if z_buffer_tolerance_m < 0:
        raise ValueError("z_buffer_tolerance_m must be non-negative")
    if not len(points):
        empty_i = np.empty(0, dtype=np.int64)
        return empty_i, empty_i, empty_i, empty_i, np.empty(0, dtype=np.float32)
    if calibration.distortion_model != "plumb_bob" or any(abs(v) > 1e-8 for v in calibration.D):
        raise ValueError("projector requires the undistorted Gazebo plumb_bob camera")
    rotation = world_camera[:3, :3]
    camera = (points[:, :3] - world_camera[:3, 3]) @ rotation
    depth = camera[:, 2]
    distance = np.linalg.norm(camera, axis=1)
    max_depth = float(camera_max_depth_m)
    valid = (depth > 0.02) & (depth < max_depth) & (distance >= 0.02) & (distance <= max_depth)
    indexes = np.flatnonzero(valid)
    if not len(indexes):
        empty_i = np.empty(0, dtype=np.int64)
        return empty_i, empty_i, empty_i, empty_i, np.empty(0, dtype=np.float32)
    cam = camera[valid]
    k = calibration.K
    u = np.rint(k[0] * cam[:, 0] / cam[:, 2] + k[2]).astype(np.int32)
    v = np.rint(k[4] * cam[:, 1] / cam[:, 2] + k[5]).astype(np.int32)
    inside = (u >= 0) & (u < calibration.width) & (v >= 0) & (v < calibration.height)
    indexes, u, v, z = indexes[inside], u[inside], v[inside], cam[inside, 2]
    if not len(indexes):
        empty_i = np.empty(0, dtype=np.int64)
        return empty_i, empty_i, empty_i, empty_i, np.empty(0, dtype=np.float32)
    pixels = v * calibration.width + u
    if z_buffer_tolerance_m == 0.0:
        # Byte-for-byte legacy policy: stable z-sort, first observation per pixel.
        order = np.argsort(z, kind="stable")
        _, first = np.unique(pixels[order], return_index=True)
        visible = order[first]
        return indexes[visible], pixels[visible], u[visible], v[visible], z[visible]
    # Tolerance mode: keep the nearest surface plus all points within the
    # tolerance slab at the same pixel; everything behind the slab is occluded.
    min_depth = np.full(calibration.width * calibration.height, np.inf, dtype=np.float64)
    np.minimum.at(min_depth, pixels, z)
    keep = z <= min_depth[pixels] + float(z_buffer_tolerance_m)
    return (indexes[keep], pixels[keep], u[keep], v[keep], z[keep])


def project_visible_classes(points, world_camera, ids, confidence, calibration,
                            camera_max_depth_m=DEFAULT_CAMERA_MAX_DEPTH_M,
                            z_buffer_tolerance_m=0.0):
    """Return visible pixel observations with their class map and confidence."""
    idx, pix, u, v, _ = project_visible_pixels(
        points, world_camera, calibration, camera_max_depth_m=camera_max_depth_m,
        z_buffer_tolerance_m=z_buffer_tolerance_m)
    return idx, pix, ids[v, u], confidence[v, u].astype(np.float32)


def map_points_for_projection(projection_mode, full_xyz, causal_xyz):
    """Select the map geometry a frame projects onto.

    ``causal`` keeps the historical behaviour: only registered scans at or
    before the RGB timestamp.  ``global`` projects the complete final map built
    from the whole bag.  No synthetic points or hole filling are involved in
    either mode.
    """
    if projection_mode == "global":
        return full_xyz
    if projection_mode == "causal":
        return causal_xyz
    raise ValueError(f"unknown projection mode {projection_mode!r}")


def best_observation_per_voxel(global_ids, class_ids, confidence, trainable_ids):
    """Deduplicate repeated image pixels so each voxel casts at most one vote/frame."""
    if not len(global_ids):
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float32)
        empty_b = np.empty(0, dtype=bool)
        return empty_i, np.empty(0, dtype=np.int64), empty_f, empty_b, np.empty(0, dtype=np.uint8)
    order = np.lexsort((-confidence, global_ids))
    sorted_ids = global_ids[order]
    first = np.r_[True, sorted_ids[1:] != sorted_ids[:-1]]
    selected = order[first]
    selected_classes = class_ids[selected]
    class_to_column = {int(cid): i for i, cid in enumerate(trainable_ids)}
    valid = np.fromiter((int(cid) in class_to_column for cid in selected_classes),
                        dtype=bool, count=len(selected))
    return (global_ids[selected],
            np.fromiter((class_to_column.get(int(cid), -1) for cid in selected_classes),
                        dtype=np.int64, count=len(selected)),
            confidence[selected].astype(np.float32), valid,
            selected_classes.astype(np.uint8))


def class_palette(classes):
    palette = {}
    for row in classes:
        cid = int(row["id"])
        color = row["color"].lstrip("#")
        palette[cid] = [int(color[i:i + 2], 16) for i in (0, 2, 4)]
    return palette


def lidar_camera_transform(t_base_lidar, t_base_camera):
    """Return ``T_lidar_camera`` from the static base_link transforms.

    ``T_base_lidar`` maps LiDAR coordinates into ``uav/base_link`` and
    ``T_base_camera`` maps the RGB optical frame into the same base.  The
    offline fusion and the live incremental node share this exact convention.
    """
    return (np.linalg.inv(np.asarray(t_base_lidar, dtype=np.float64))
            @ np.asarray(t_base_camera, dtype=np.float64))


def resolve_probs_path(probs_dir, frame):
    """Resolve ``<stem>.npz`` for a prediction frame in ``--probs-dir``.

    The canonical producer (``infer_semantic_unet.py --save-probs``) names the
    archive after the semantic-ID image stem, e.g. ``000123.npz``.  We also
    accept the confidence/source-RGB stem and the zero-padded frame index so
    existing exports with equivalent naming work unchanged.
    """
    probs_dir = Path(probs_dir)
    declared = frame.get("probs_npz")
    if declared:
        declared_path = Path(str(declared))
        for candidate in (probs_dir / declared_path.name,
                          probs_dir / declared_path):
            if candidate.is_file():
                return candidate
    stems = []
    for key in ("semantic_ids", "confidence_8bit_0_255", "probs_npz"):
        value = frame.get(key)
        if value:
            stems.append(Path(str(value)).stem)
    index = frame.get("index")
    if index is not None:
        try:
            stems.extend((f"{int(index):06d}", str(int(index))))
        except (TypeError, ValueError):
            pass
    stems.append(str(frame.get("rgb_stamp_ns", "")))
    seen = set()
    for stem in stems:
        if not stem or stem in seen:
            continue
        seen.add(stem)
        candidate = probs_dir / f"{stem}.npz"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"no <stem>.npz probability archive for frame {frame.get('index')} in {probs_dir}")


def _metadata_semantic_ids(archive):
    """Read ``semantic_ids_by_channel`` from NPZ data or JSON metadata."""
    value = None
    if "semantic_ids_by_channel" in archive.files:
        value = archive["semantic_ids_by_channel"]
        array = np.asarray(value)
        if array.dtype.kind in "USO":
            text = str(array.item() if array.shape == () else array.tolist())
            try:
                value = json.loads(text)
            except json.JSONDecodeError:
                value = None
        else:
            value = array.reshape(-1).tolist()
    if value is None and "metadata_json" in archive.files:
        metadata = json.loads(str(archive["metadata_json"]))
        value = metadata.get("semantic_ids_by_channel")
    if value is None:
        raise ValueError("probs archive lacks semantic_ids_by_channel metadata")
    return [int(item) for item in value]


def load_frame_probabilities(path, expected_ids, height, width):
    """Load and validate one ``probs_u8`` archive."""
    with np.load(path, allow_pickle=False) as archive:
        if "probs_u8" not in archive.files:
            raise ValueError(f"{path}: missing probs_u8")
        probs = np.asarray(archive["probs_u8"])
        ids = _metadata_semantic_ids(archive)
    if probs.dtype != np.uint8:
        if not np.issubdtype(probs.dtype, np.integer):
            raise ValueError(f"{path}: probs_u8 must be an integer array")
        if probs.min() < 0 or probs.max() > 255:
            raise ValueError(f"{path}: probs_u8 values must be within [0, 255]")
        probs = probs.astype(np.uint8)
    if probs.shape != (len(expected_ids), height, width):
        raise ValueError(
            f"{path}: probs_u8 shape {probs.shape} != "
            f"{(len(expected_ids), height, width)}")
    if ids != [int(cid) for cid in expected_ids]:
        raise ValueError(
            f"{path}: semantic_ids_by_channel {ids} differs from prediction "
            f"channel order {list(expected_ids)}")
    return probs


def best_probability_observation_per_voxel(global_ids, pixels, depth):
    """Keep the closest-depth pixel observation per voxel in one RGB frame.

    A toleranced z-buffer can project several pixels of the same voxel.  For
    full-softmax accumulation we take one observation per distinct frame, using
    the closest pixel (then the lowest pixel index for a deterministic tie).
    """
    if not len(global_ids):
        return (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float32))
    order = np.lexsort((pixels, depth, global_ids))
    sorted_ids = global_ids[order]
    first = np.r_[True, sorted_ids[1:] != sorted_ids[:-1]]
    selected = order[first]
    return global_ids[selected], pixels[selected], depth[selected].astype(np.float32)


def probability_observations(probs, pixels, min_confidence):
    """Return per-pixel class probability rows and their max-prob gate.

    ``probs`` has shape ``[C, H, W]``.  ``pixels`` are flat ``v * W + u``
    indices.  Probabilities are used as ``probs_u8 / 255.0`` without
    renormalisation so the stored uint8 quantisation is the actual evidence.
    """
    probs = np.asarray(probs)
    if probs.ndim != 3:
        raise ValueError("probs must have shape [C, H, W]")
    flat = probs.reshape(probs.shape[0], -1)
    rows = flat[:, np.asarray(pixels, dtype=np.int64)].T.astype(np.float32) / 255.0
    if not len(rows):
        return rows, np.empty(0, dtype=bool), np.empty(0, dtype=np.float32)
    max_prob = rows.max(axis=1)
    valid = (max_prob > 0.0) & (max_prob >= float(min_confidence))
    return rows, valid, max_prob


def accumulate_probability_observations(class_scores, vote_count, observations,
                                        selected_ids, prob_rows, depths,
                                        distance_weight=False,
                                        legacy_confidence_sum=None):
    """Accumulate one full softmax vector per voxel and frame.

    ``legacy_confidence_sum`` optionally receives the legacy-compatible
    per-class sum of the winning (possibly distance-weighted) probability.  It
    keeps ``class_confidence_sum`` meaningful for older downstream tools while
    ``class_scores`` retains the full vector for exact probability merging.
    """
    if not len(selected_ids):
        return 0
    if prob_rows.ndim != 2 or prob_rows.shape[1] != class_scores.shape[1]:
        raise ValueError("probability rows and class score columns differ")
    if len(prob_rows) != len(selected_ids):
        raise ValueError("probability rows and voxel ids differ")
    if distance_weight:
        weight = 1.0 / (1.0 + (np.asarray(depths, dtype=np.float64) / 20.0) ** 2)
        weighted = prob_rows.astype(np.float64) * weight[:, None]
    else:
        weighted = prob_rows.astype(np.float64)
    np.add.at(class_scores, selected_ids, weighted)
    winning = np.argmax(weighted, axis=1)
    np.add.at(vote_count, (selected_ids, winning), 1)
    if legacy_confidence_sum is not None:
        winning_probability = weighted[np.arange(len(weighted)), winning]
        np.add.at(legacy_confidence_sum, (selected_ids, winning), winning_probability)
    np.add.at(observations, selected_ids, 1)
    return len(selected_ids)


def choose_labels(vote_count, confidence_sum, observation_count, min_views, class_ids):
    """Legacy label chooser retained as a public, byte-compatible helper."""
    labels, confidence, _ = fusion_utils.finalize_vote_labels(
        vote_count, confidence_sum, observation_count, class_ids, min_views)
    return labels, confidence


def write_ply(path, geometry, labels, confidence, observations, palette):
    colors = np.zeros((len(labels), 3), dtype=np.uint8)
    for cid, rgb in palette.items():
        colors[labels == cid] = rgb
    with path.open("w", encoding="ascii") as out:
        out.write("ply\nformat ascii 1.0\n")
        out.write("comment semantic_schema=callis_semantic_classes_v1\n")
        out.write("comment geometry_pose=FAST-LIO route-start fixed alignment\n")
        out.write(f"element vertex {len(labels)}\n")
        out.write("property float x\nproperty float y\nproperty float z\n")
        out.write("property float intensity\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n")
        out.write("property uint label\nproperty float confidence\n")
        out.write("property uint observation_count\nproperty uint geometry_point_count\n")
        out.write("end_header\n")
        for row in zip(geometry["xyz"], geometry["intensity"], colors,
                       labels, confidence, observations, geometry["point_count"]):
            xyz, intensity, rgb, label, conf, obs, point_count = row
            out.write(f"{xyz[0]:.5f} {xyz[1]:.5f} {xyz[2]:.5f} {intensity:.2f} "
                      f"{int(rgb[0])} {int(rgb[1])} {int(rgb[2])} {int(label)} "
                      f"{float(conf):.6f} {int(obs)} {int(point_count)}\n")


def read_lio_map_inputs(bag):
    """Read map inputs for camera-init/fixed anchors without Gazebo truth."""
    events, lio, registered, cameras, images, transforms = {}, {}, [], {}, {}, {}
    lio_frame = cloud_frame = None
    topics = [legacy.EVENT, "/tf_static", legacy.POSE, legacy.REGISTERED,
              legacy.INFO, legacy.RGB]
    for topic, message, bag_stamp in bag.read_messages(topics=topics):
        if topic == legacy.EVENT:
            event = json.loads(message.data)
            events[event["event"]] = event
        elif topic == "/tf_static":
            for stamped in message.transforms:
                transforms[(stamped.header.frame_id, stamped.child_frame_id)] = \
                    legacy.transform_parts(stamped.transform)
        elif topic == legacy.POSE:
            stamp = int(message.header.stamp.to_nsec())
            if lio_frame is None:
                lio_frame = message.header.frame_id
            if not message.header.frame_id or lio_frame != message.header.frame_id:
                raise ValueError("FAST-LIO header frame changed within the bag")
            if message.child_frame_id != "body":
                raise ValueError(
                    f"expected FAST-LIO child frame 'body'; got {message.child_frame_id!r}")
            lio[stamp] = legacy.pose_parts(message.pose.pose)
        elif topic == legacy.REGISTERED:
            stamp = int(message.header.stamp.to_nsec())
            if cloud_frame is None:
                cloud_frame = message.header.frame_id
            if not message.header.frame_id or cloud_frame != message.header.frame_id:
                raise ValueError("registered-cloud frame changed within the bag")
            registered.append((stamp, message.header.frame_id, legacy.cloud_xyz(message)))
        elif topic == legacy.INFO:
            cameras[int(message.header.stamp.to_nsec())] = message
        elif topic == legacy.RGB:
            images[int(message.header.stamp.to_nsec())] = message
    for name in ("GROUND_START", "LEG_1_START", "TOUCHDOWN", "DISARMED", "RECORDING_END"):
        if name not in events:
            raise ValueError(f"completed route is missing {name}")
    legacy.final_leg_end_event(events)
    if not lio or not registered or not cameras:
        raise ValueError("bag lacks FAST-LIO poses, registered cloud or CameraInfo")
    if len(lio) < 3:
        raise ValueError("bag has too few FAST-LIO poses")
    if lio_frame != cloud_frame:
        raise ValueError(
            f"/cloud_registered frame {cloud_frame!r} != /Odometry frame {lio_frame!r}")
    return {
        "events": events, "truth": {}, "lio": lio, "registered": registered,
        "raw": [], "cameras": cameras, "images": images, "transforms": transforms,
        "lio_frame": lio_frame, "cloud_frame": cloud_frame,
    }


def rewrite_ply_pose_comment(path, description):
    """Replace the legacy PLY pose comment without rewriting the point body.

    ``fuse_road_semantics.write_ply`` hard-codes a route-start comment.  The
    camera-init/fixed anchors need an accurate header, but the PLY can contain
    millions of vertices, so only the fixed-width header line is patched.
    """
    old = b"comment geometry_pose=FAST-LIO route-start fixed alignment\n"
    new = ("comment geometry_pose=FAST-LIO " + description).encode("ascii")
    if len(new) + 1 > len(old):
        return
    new = new.ljust(len(old) - 1) + b"\n"
    with path.open("r+b") as stream:
        header = stream.read(256)
        if old not in header:
            return
        offset = header.index(old)
        stream.seek(offset)
        stream.write(new)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("prediction_manifest", type=Path)
    parser.add_argument("classes", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--association-ms", type=float, default=120.0)
    parser.add_argument("--lio-gap-ms", type=float, default=220.0)
    parser.add_argument("--ground-z", type=float, default=DEFAULT_GROUND_Z)
    parser.add_argument("--voxel-m", type=float, default=DEFAULT_VOXEL_M)
    parser.add_argument("--min-views", type=int, default=2)
    parser.add_argument("--min-confidence", type=float, default=None,
                        help="minimum maximum-softmax confidence per pixel; default "
                             "0.35 for legacy voting and 0.0 (all probabilities) with "
                             "--probs-dir; set explicitly to gate either mode")
    parser.add_argument("--projection-mode", choices=("causal", "global"), default="causal",
                        help="causal: scans at or before each RGB stamp (legacy); "
                             "global: full-bag map projected by every accepted frame")
    parser.add_argument("--z-buffer-tolerance-m", type=float, default=0.0,
                        help="keep same-pixel voxels within min_depth + tolerance; "
                             "0.0 is the exact legacy nearest-pixel behaviour")
    parser.add_argument("--camera-max-depth-m", type=float, default=DEFAULT_CAMERA_MAX_DEPTH_M,
                        help="camera depth clip replacing the historical hard-coded 30 m")
    parser.add_argument("--probs-dir", type=Path, default=None,
                        help="directory of <stem>.npz probs_u8 [C,H,W] archives "
                             "saved by infer_semantic_unet.py --save-probs")
    parser.add_argument("--distance-weight", action="store_true",
                        help="multiply softmax vectors by 1/(1+(depth/20)^2); "
                             "requires --probs-dir")
    parser.add_argument("--single-view-min-confidence", type=float, default=None,
                        help="accept one-observation voxels only at or above this "
                             "winning confidence; disabled by default")
    parser.add_argument("--anchor", choices=ANCHOR_MODES, default="route-start",
                        help="explicit FAST-LIO anchor (default: route-start, legacy behaviour)")
    parser.add_argument("--anchor-file", type=Path, default=None,
                        help="JSON 4x4 T_world_lio + matrix SHA-256 for --anchor fixed")
    return parser


def _validate_args(parser, args):
    if not args.bag.is_file() or not args.prediction_manifest.is_file() or not args.classes.is_file():
        parser.error("bag, prediction manifest and class config must exist")
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    if args.association_ms <= 0 or args.lio_gap_ms <= 0 or args.voxel_m <= 0 or args.min_views < 1:
        parser.error("association, interpolation, voxel and view limits must be positive")
    if args.min_confidence is not None and not 0.0 <= args.min_confidence <= 1.0:
        parser.error("--min-confidence must be within [0,1]")
    if args.projection_mode not in ("causal", "global"):
        parser.error("--projection-mode must be causal or global")
    if args.z_buffer_tolerance_m < 0:
        parser.error("--z-buffer-tolerance-m must be non-negative")
    if args.camera_max_depth_m <= 0:
        parser.error("--camera-max-depth-m must be positive")
    if args.single_view_min_confidence is not None and not (
            0.0 <= args.single_view_min_confidence <= 1.0):
        parser.error("--single-view-min-confidence must be within [0,1]")
    if args.distance_weight and args.probs_dir is None:
        parser.error("--distance-weight requires --probs-dir")
    if args.probs_dir is not None and not args.probs_dir.is_dir():
        parser.error(f"--probs-dir does not exist: {args.probs_dir}")
    if args.anchor == "fixed" and args.anchor_file is None:
        parser.error("--anchor fixed requires --anchor-file")
    if args.anchor != "fixed" and args.anchor_file is not None:
        parser.error("--anchor-file is only valid with --anchor fixed")


def effective_min_confidence(args):
    """Resolve the legacy 0.35 default and the all-probability 0.0 default.

    An explicit ``--min-confidence`` always wins.  Without it, legacy voting
    keeps the historical 0.35 gate, while ``--probs-dir`` accumulates every
    non-zero softmax vector (the full-distribution policy).
    """
    if args.min_confidence is not None:
        return float(args.min_confidence)
    return 0.0 if args.probs_dir is not None else 0.35


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    min_confidence = effective_min_confidence(args)
    legacy = _import_legacy()
    alignment = _import_pose_alignment()

    cfg, class_ids = fusion_utils.load_class_config(args.classes)
    pred = json.loads(args.prediction_manifest.read_text(encoding="utf-8"))
    if [int(cid) for cid in pred["semantic_ids_by_output_channel"]] != class_ids:
        raise ValueError("prediction channel mapping does not match semantic_classes_v1.json")
    if pred.get("class_config_sha256") != sha256(args.classes):
        raise ValueError("prediction class-config hash differs from the supplied stable taxonomy")
    if any(cid > 255 or cid < 0 for cid in class_ids):
        raise ValueError("semantic IDs must fit uint8")
    frames = pred.get("frames", [])
    if not frames:
        raise ValueError("prediction manifest has no frame records")
    for frame in frames:
        for key in ("semantic_ids", "confidence_8bit_0_255"):
            if not (args.prediction_manifest.parent / frame[key]).is_file():
                raise ValueError(f"missing {key} image for prediction frame {frame.get('index')}")

    probs_path_by_index = {}
    if args.probs_dir is not None:
        for frame in frames:
            try:
                probs_path_by_index[int(frame["index"])] = resolve_probs_path(
                    args.probs_dir, frame)
            except FileNotFoundError as error:
                parser.error(str(error))

    import rosbag
    with rosbag.Bag(str(args.bag)) as bag:
        if args.anchor == "route-start":
            data = legacy.read_world_poses(bag, include_raw=False)
        else:
            data = read_lio_map_inputs(bag)
        bag_digest = sha256(args.bag)

    events = data["events"]
    end_event = legacy.final_leg_end_event(events)
    start_ns = int(events["LEG_1_START"]["stamp_ns"])
    end_ns = int(events[end_event]["stamp_ns"])
    association_ns = int(args.association_ms * 1e6)
    lio_stamps = sorted(data["lio"])
    tfs = data["transforms"]
    t_base_lidar = tfs[("uav/base_link", "uav/lidar_link")]
    t_base_camera = (tfs[("uav/base_link", "uav/rgb_camera_link")]
                     @ tfs[("uav/rgb_camera_link", "uav/rgb_optical_frame")])
    lio_track = alignment.PoseTrack.from_samples(data["lio"], label="FAST-LIO")
    if args.anchor == "route-start":
        truth_track = alignment.PoseTrack.from_samples(data["truth"], label="Gazebo truth")
        anchor = alignment.resolve_anchor(
            "route-start", lio_track=lio_track, truth_track=truth_track,
            t_base_lidar=t_base_lidar, anchor_stamp_ns=start_ns,
            anchor_event="LEG_1_START", lio_max_gap_ns=int(args.lio_gap_ms * 1e6),
            truth_max_gap_ns=association_ns)
        anchor_source = "Gazebo truth route-start anchor"
    elif args.anchor == "camera-init":
        anchor = alignment.resolve_anchor("camera-init", lio_track=lio_track)
        anchor_source = "pure FAST-LIO camera_init frame; no Gazebo truth"
    else:
        anchor = alignment.resolve_anchor(
            "fixed", lio_track=lio_track, anchor_file=args.anchor_file)
        anchor_source = f"fixed anchor file {anchor.anchor_file_sha256}"
    t_world_lio = anchor.t_world_lio
    t_lidar_camera = lidar_camera_transform(t_base_lidar, t_base_camera)

    lidar_scans = []
    for stamp, frame_id, cloud in data["registered"]:
        if not start_ns <= stamp <= end_ns:
            continue
        if frame_id != data["lio_frame"]:
            raise ValueError("/cloud_registered frame changed inside route")
        xyz = legacy.transform_points(cloud, t_world_lio)
        shaped = np.column_stack((xyz, cloud[:, 3])).astype(np.float32)
        lidar_scans.append((stamp, shaped))
    lidar_scans.sort(key=lambda row: row[0])
    if not lidar_scans:
        raise ValueError("no /cloud_registered scans inside the route")
    all_points = np.concatenate([row[1] for row in lidar_scans], axis=0)
    all_stamps = np.concatenate([np.repeat(row[0], len(row[1])) for row in lidar_scans]).astype(np.int64)
    geometry = legacy.make_voxels(all_points, all_stamps, args.voxel_m)
    key_to_index = {tuple(key): index for index, key in enumerate(geometry["keys"])}

    images, cameras = data["images"], data["cameras"]
    image_stamps, camera_stamps = sorted(images), sorted(cameras)
    accepted, rejected = [], {}
    for frame in frames:
        stamp = int(frame["rgb_stamp_ns"])
        if not start_ns <= stamp <= end_ns:
            rejected["outside route interval"] = rejected.get("outside route interval", 0) + 1
            continue
        image_stamp = nearest(image_stamps, stamp)
        camera_stamp = nearest(camera_stamps, stamp)
        if abs(image_stamp - stamp) > association_ns or abs(camera_stamp - stamp) > association_ns:
            rejected["RGB/CameraInfo time association exceeded limit"] = rejected.get("RGB/CameraInfo time association exceeded limit", 0) + 1
            continue
        image = images[image_stamp]
        info = cameras[camera_stamp]
        if image.header.frame_id != "uav/rgb_optical_frame" or info.header.frame_id != "uav/rgb_optical_frame":
            rejected["optical frame mismatch"] = rejected.get("optical frame mismatch", 0) + 1
            continue
        if frame.get("frame_id") != info.header.frame_id:
            rejected["prediction optical frame differs from CameraInfo"] = rejected.get("prediction optical frame differs from CameraInfo", 0) + 1
            continue
        mask = np.asarray(Image.open(args.prediction_manifest.parent / frame["semantic_ids"]).convert("L"), dtype=np.uint8)
        conf = np.asarray(Image.open(args.prediction_manifest.parent / frame["confidence_8bit_0_255"]).convert("L"), dtype=np.float32) / 255.0
        if mask.shape != (info.height, info.width) or conf.shape != mask.shape:
            rejected["prediction image and CameraInfo dimensions differ"] = rejected.get("prediction image and CameraInfo dimensions differ", 0) + 1
            continue
        try:
            lio_pose, lio_bracket = legacy.interp(data["lio"], lio_stamps, stamp,
                                                  int(args.lio_gap_ms * 1e6), "FAST-LIO camera pose")
        except ValueError as error:
            rejected[str(error)] = rejected.get(str(error), 0) + 1
            continue
        accepted.append({
            "stamp": stamp, "index": int(frame["index"]), "mask": mask,
            "confidence": conf, "camera": info,
            "world_camera": t_world_lio @ lio_pose @ t_lidar_camera,
            "rgb_age_ms": (image_stamp - stamp) / 1e6,
            "camera_info_age_ms": (camera_stamp - stamp) / 1e6,
            "lio_bracket_ns": lio_bracket,
            "probs_path": probs_path_by_index.get(int(frame["index"])),
        })
    if len(accepted) < 3:
        raise ValueError(f"only {len(accepted)} prediction frames passed timing and pose checks")
    # Causal projection uses one monotonic scan cursor.  Sort accepted frames by
    # their true RGB timestamp so an out-of-order manifest cannot expose scans
    # from the future to an earlier frame.
    accepted.sort(key=lambda frame: frame["stamp"])

    n_voxels = len(geometry["xyz"])
    n_classes = len(class_ids)
    votes = np.zeros((n_voxels, n_classes), dtype=np.uint16)
    confidence_sum = np.zeros((n_voxels, n_classes), dtype=np.float32)
    class_scores = (np.zeros((n_voxels, n_classes), dtype=np.float64)
                    if args.probs_dir is not None else None)
    observations = np.zeros(n_voxels, dtype=np.uint16)
    unknown_observations = np.zeros(n_voxels, dtype=np.uint16)
    ignore_observations = np.zeros(n_voxels, dtype=np.uint16)
    low_confidence_observations = np.zeros(n_voxels, dtype=np.uint16)
    unsupported_observations = np.zeros(n_voxels, dtype=np.uint16)
    sum_xyz = np.zeros((n_voxels, 3), dtype=np.float64)
    point_count = np.zeros(n_voxels, dtype=np.uint32)
    scan_cursor = 0
    rows = []
    trainable_set = np.asarray(class_ids, dtype=np.uint8)
    ignore_id = int(cfg["ignore_id"])
    ground_z = args.ground_z
    ground_half = legacy.GROUND_HALF_WIDTH

    for frame_number, frame in enumerate(accepted, 1):
        stamp = frame["stamp"]
        if args.projection_mode == "causal":
            while scan_cursor < len(lidar_scans) and lidar_scans[scan_cursor][0] <= stamp:
                _, points = lidar_scans[scan_cursor]
                if len(points):
                    keys = np.floor(points[:, :3] / args.voxel_m).astype(np.int32)
                    ids = np.fromiter((key_to_index[tuple(key)] for key in keys),
                                      dtype=np.int64, count=len(keys))
                    np.add.at(sum_xyz, ids, points[:, :3])
                    np.add.at(point_count, ids, 1)
                scan_cursor += 1
            active_ids = np.flatnonzero(point_count)
            frame_xyz = sum_xyz[active_ids] / point_count[active_ids, None]
        else:
            active_ids = np.arange(n_voxels, dtype=np.int64)
            frame_xyz = geometry["xyz"]
        projection_points = map_points_for_projection(
            args.projection_mode, geometry["xyz"], frame_xyz)
        visible, pixels, vis_u, vis_v, vis_depth = project_visible_pixels(
            projection_points, frame["world_camera"], frame["camera"],
            camera_max_depth_m=args.camera_max_depth_m,
            z_buffer_tolerance_m=args.z_buffer_tolerance_m)
        predicted = (frame["mask"][vis_v, vis_u] if len(visible)
                     else np.empty(0, dtype=np.uint8))
        pixel_conf = (frame["confidence"][vis_v, vis_u].astype(np.float32) if len(visible)
                      else np.empty(0, dtype=np.float32))
        global_ids = visible if args.projection_mode == "global" else active_ids[visible]

        if args.probs_dir is None:
            chosen_ids, chosen_columns, chosen_conf, chosen_valid, chosen_classes = best_observation_per_voxel(
                global_ids, predicted, pixel_conf, class_ids)
            accepted_ids = chosen_ids[chosen_valid]
            accepted_columns = chosen_columns[chosen_valid]
            accepted_conf = chosen_conf[chosen_valid]
            enough_confidence = accepted_conf >= min_confidence
            accepted_ids = accepted_ids[enough_confidence]
            accepted_columns = accepted_columns[enough_confidence]
            accepted_conf = accepted_conf[enough_confidence]
            if len(accepted_ids):
                np.add.at(votes, (accepted_ids, accepted_columns), 1)
                np.add.at(confidence_sum, (accepted_ids, accepted_columns), accepted_conf)
                np.add.at(observations, accepted_ids, 1)

            invalid_ids = chosen_ids[~chosen_valid]
            invalid_classes = chosen_classes[~chosen_valid]
            if len(invalid_ids):
                np.add.at(unknown_observations, invalid_ids[invalid_classes == 0], 1)
                np.add.at(ignore_observations, invalid_ids[invalid_classes == ignore_id], 1)
                supported = np.isin(invalid_classes, np.r_[trainable_set, 0, ignore_id])
                np.add.at(unsupported_observations, invalid_ids[~supported], 1)
            low_ids = chosen_ids[chosen_valid & (chosen_conf < min_confidence)]
            if len(low_ids):
                np.add.at(low_confidence_observations, low_ids, 1)
            accepted_semantic = len(accepted_ids)
            low_confidence_count = len(low_ids)
            unknown_count = int(np.count_nonzero(invalid_classes == 0))
            ignore_count = int(np.count_nonzero(invalid_classes == ignore_id))
            unsupported_count = int(np.count_nonzero(
                ~np.isin(invalid_classes, np.r_[trainable_set, 0, ignore_id])))
            mean_accepted_confidence = (float(np.mean(accepted_conf))
                                        if len(accepted_conf) else None)
        else:
            probs = load_frame_probabilities(
                frame["probs_path"], class_ids, frame["camera"].height,
                frame["camera"].width)
            chosen_ids, prob_pixels, prob_depth = best_probability_observation_per_voxel(
                global_ids, pixels, vis_depth)
            prob_rows, prob_valid, max_prob = probability_observations(
                probs, prob_pixels, min_confidence)
            accepted_ids = chosen_ids[prob_valid] if len(prob_valid) else np.empty(0, dtype=np.int64)
            accepted_rows = prob_rows[prob_valid]
            accepted_depth = prob_depth[prob_valid]
            if len(accepted_ids):
                accumulate_probability_observations(
                    class_scores, votes, observations, accepted_ids,
                    accepted_rows, accepted_depth, distance_weight=args.distance_weight,
                    legacy_confidence_sum=confidence_sum)
            low_ids = chosen_ids[~prob_valid]
            if len(low_ids):
                np.add.at(low_confidence_observations, low_ids, 1)
            accepted_semantic = len(accepted_ids)
            low_confidence_count = len(low_ids)
            unknown_count = ignore_count = unsupported_count = 0
            mean_accepted_confidence = (float(np.mean(max_prob[prob_valid]))
                                        if np.any(prob_valid) else None)

        ground_visible = np.abs(frame_xyz[visible, 2] - ground_z) <= ground_half
        row = {
            "frame": frame_number, "index": frame["index"], "rgb_stamp_ns": stamp,
            "rgb_age_ms": frame["rgb_age_ms"], "camera_info_age_ms": frame["camera_info_age_ms"],
            "lio_interpolation_span_ms": (frame["lio_bracket_ns"][1] - frame["lio_bracket_ns"][0]) / 1e6,
            "historical_voxels": int(len(active_ids)), "visible_voxels": int(len(visible)),
            "visible_ground_voxels": int(ground_visible.sum()),
            "accepted_semantic_voxel_observations": int(accepted_semantic),
            "unknown_voxel_observations": unknown_count,
            "ignore_voxel_observations": ignore_count,
            "low_confidence_voxel_observations": int(low_confidence_count),
            "mean_accepted_pixel_confidence": mean_accepted_confidence,
        }

        # Same-frame RGB/MID-360 overlap diagnostic: nearest registered scan,
        # transformed with the fixed map alignment and tested with the same
        # camera model and z-buffer projection.
        nearest_scan_stamp = nearest([item[0] for item in lidar_scans], stamp)
        nearest_scan = next(points for scan_stamp, points in lidar_scans if scan_stamp == nearest_scan_stamp)
        if abs(nearest_scan_stamp - stamp) <= association_ns:
            same_idx, _, same_labels, same_conf = project_visible_classes(
                nearest_scan[:, :3], frame["world_camera"], frame["mask"],
                frame["confidence"], frame["camera"],
                camera_max_depth_m=args.camera_max_depth_m,
                z_buffer_tolerance_m=args.z_buffer_tolerance_m)
            same_ground = np.abs(nearest_scan[same_idx, 2] - ground_z) <= ground_half
            row.update({
                "same_scan_delta_ms": abs(nearest_scan_stamp - stamp) / 1e6,
                "same_scan_projected_points": int(len(same_idx)),
                "same_scan_ground_points": int(same_ground.sum()),
                "same_scan_ground_predicted_road": int(np.count_nonzero(same_ground & (same_labels == 1))),
                "same_scan_ground_with_valid_class": int(np.count_nonzero(
                    same_ground & np.isin(same_labels, trainable_set) & (same_conf >= min_confidence))),
            })
        else:
            row.update({"same_scan_delta_ms": abs(nearest_scan_stamp - stamp) / 1e6,
                        "same_scan_projected_points": None, "same_scan_ground_points": None,
                        "same_scan_ground_predicted_road": None, "same_scan_ground_with_valid_class": None})
        rows.append(row)
        print(f"Frame {frame_number}/{len(accepted)} stamp={stamp} visible={len(visible)} "
              f"ground={row['visible_ground_voxels']} semantic={accepted_semantic}", flush=True)

    if class_scores is not None:
        labels, map_confidence, gate_stats = fusion_utils.finalize_probability_labels(
            class_scores, observations, class_ids, args.min_views,
            single_view_min_confidence=args.single_view_min_confidence)
    else:
        labels, map_confidence, gate_stats = fusion_utils.finalize_vote_labels(
            votes, confidence_sum, observations, class_ids, args.min_views,
            single_view_min_confidence=args.single_view_min_confidence)

    diagnostics = fusion_utils.height_stratified_unknown_diagnostics(
        geometry["xyz"], labels, class_ids)
    total = diagnostics["total"]
    palette = class_palette(cfg["classes"])
    args.output.mkdir(parents=True)
    ply_path = args.output / "semantic_unet_v1.ply"
    write_ply(ply_path, geometry, labels, map_confidence, observations, palette)
    rewrite_ply_pose_comment(ply_path, {
        "route-start": "route-start fixed alignment",
        "camera-init": "camera-init no truth",
        "fixed": "fixed anchor file",
    }[args.anchor])
    if args.anchor == "route-start":
        map_frame = "Gazebo world / CALLIS map after fixed route-start alignment"
        map_source = ("/cloud_registered in FAST-LIO frame, one fixed route-start "
                      "alignment into Gazebo world coordinates")
        camera_pose_source = ("/Odometry interpolated at the RGB timestamp and "
                              "transformed with the same fixed alignment")
        alignment_anchor_event = "LEG_1_START"
    else:
        map_frame = (anchor.world_frame_id if args.anchor == "fixed"
                     else "FAST-LIO camera_init frame (no Gazebo alignment)")
        map_source = (f"/cloud_registered in FAST-LIO camera_init frame, transformed by "
                      f"the explicit {args.anchor} anchor ({anchor_source})")
        camera_pose_source = (f"/Odometry interpolated at the RGB timestamp and transformed "
                              f"by the explicit {args.anchor} anchor")
        alignment_anchor_event = None

    if args.probs_dir is not None:
        label_source = ("Semantic U-Net v1 stable-ID per-channel softmax probabilities "
                        "from probs_u8/255; no Gazebo semantic truth is used in map labels")
        visibility = (
            f"per-frame {args.projection_mode} projection; per-pixel depth tolerance "
            f"{args.z_buffer_tolerance_m:.3f} m; one closest-depth pixel per voxel per "
            "RGB frame; opaque background behind min_depth + tolerance is rejected")
        confidence_encoding = (
            "per-voxel accumulated softmax class scores; map confidence = winning class "
            "score divided by the sum of all class scores (normalized posterior)")
        observation_definition = (
            "number of distinct RGB frames with a visible supported softmax vector above "
            "the per-pixel maximum-probability gate")
        probability_metadata = {
            "probs_dir": str(args.probs_dir.resolve()),
            "probability_encoding": "probs_u8 / 255.0 without renormalisation",
            "distance_weight": bool(args.distance_weight),
            "distance_weight_formula": ("1.0 / (1.0 + (depth/20.0)^2)"
                                        if args.distance_weight else None),
            "class_score_columns": list(class_ids),
            "winning_confidence": "winning_score / total_score_sum (normalized posterior)",
            "class_confidence_sum_encoding": (
                "legacy-compatible per-class sum of the winning per-frame "
                "(possibly distance-weighted) probability"),
            "class_scores_encoding": "sum of full per-frame softmax vectors",
            "tie_tolerance": fusion_utils.TIE_ATOL,
        }
    else:
        label_source = ("Semantic U-Net v1 stable-ID prediction and per-pixel maximum-softmax "
                        "confidence; no Gazebo semantic truth is used in map labels")
        visibility = (
            "per-frame nearest-LiDAR-point-per-image-pixel z-buffer; only scans at or before "
            "each RGB timestamp are accumulated" if args.projection_mode == "causal"
            else "per-frame nearest-LiDAR-point-per-image-pixel z-buffer over the complete "
                 "full-bag map")
        if args.z_buffer_tolerance_m > 0:
            visibility += (f"; same-pixel points within {args.z_buffer_tolerance_m:.3f} m of "
                           "the nearest depth are retained")
        confidence_encoding = ("pixel max-softmax confidence from uint8 image divided by 255; "
                               "map confidence is winning-class mean over accepted frame observations")
        observation_definition = (
            "number of distinct RGB frames with a visible supported class prediction above "
            "the confidence threshold")
        probability_metadata = None

    metadata = {
        "schema_version": 1,
        "phase3_fusion_schema_version": 2,
        "semantic_classes": "Callis semantic classes v1",
        "semantic_classes_sha256": sha256(args.classes),
        "model": pred.get("model"), "checkpoint_sha256": pred.get("checkpoint_sha256"),
        "prediction_manifest_sha256": sha256(args.prediction_manifest),
        "source_bag": str(args.bag.resolve()), "source_bag_sha256": bag_digest,
        "pose_source": "fast_lio",
        "anchor_mode": args.anchor,
        "anchor": anchor.to_manifest(),
        "map_source": map_source,
        "camera_pose_source": camera_pose_source,
        "point_label_source": label_source,
        "visibility": visibility,
        "projection_mode": args.projection_mode,
        "z_buffer_tolerance_m": float(args.z_buffer_tolerance_m),
        "camera_max_depth_m": float(args.camera_max_depth_m),
        "single_view_min_confidence": args.single_view_min_confidence,
        "probability_accumulation": probability_metadata,
        "matrix_convention": "T_parent_child maps child coordinates into parent; column vectors; quaternions xyzw",
        "voxel_m": args.voxel_m, "minimum_distinct_rgb_frame_observations": args.min_views,
        "minimum_pixel_confidence": min_confidence,
        "minimum_pixel_confidence_explicit": args.min_confidence,
        "confidence_encoding": confidence_encoding,
        "unknown_id": 0, "ignore_id": ignore_id,
        "unsupported_grass_id": 4,
        "unsupported_grass_handling": "ID 4 is not emitted by this checkpoint; any unexpected ID 4 prediction is excluded from semantic voting and counted as unsupported.",
        "observation_count_definition": observation_definition,
        "geometry_point_count_definition": "number of registered LiDAR returns assigned to the voxel in the route interval",
        "map_frame": map_frame,
        "alignment_anchor_event": alignment_anchor_event,
        "route_start_ns": start_ns, "route_end_ns": end_ns, "route_end_event": end_event,
        "point_fields": ["x", "y", "z", "rgb", "label", "confidence", "observation_count"],
        "class_ids": {str(row["id"]): row["name_en"] for row in cfg["classes"]},
    }
    arrays = {
        "xyz": geometry["xyz"].astype(np.float32),
        "intensity": geometry["intensity"].astype(np.float32),
        "voxel_key": geometry["keys"],
        "first_observation_stamp_ns": geometry["first"],
        "last_observation_stamp_ns": geometry["last"],
        "geometry_point_count": geometry["point_count"],
        "label": labels, "confidence": map_confidence,
        "observation_count": observations,
        "class_vote_count": votes, "class_confidence_sum": confidence_sum,
        "unknown_observation_count": unknown_observations,
        "ignore_observation_count": ignore_observations,
        "low_confidence_observation_count": low_confidence_observations,
        "unsupported_observation_count": unsupported_observations,
        "class_ids": np.asarray(class_ids, dtype=np.uint8),
        "semantic_ids_by_channel": np.asarray(class_ids, dtype=np.uint8),
        # Backward-compatible aliases used by newer downstream tooling.
        "positions": geometry["xyz"].astype(np.float32),
        "semantic_ids": labels,
        "confidences": map_confidence,
        "observation_counts": observations,
        "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True)),
    }
    if class_scores is not None:
        arrays["class_scores"] = class_scores.astype(np.float32)
    npz_path = args.output / "semantic_unet_v1.npz"
    np.savez_compressed(npz_path, **arrays)
    # Canonical Phase 3 name; kept byte-identical to the legacy filename.
    canonical_npz = args.output / "semantic_voxels.npz"
    shutil.copyfile(npz_path, canonical_npz)

    with (args.output / "frame_coverage.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    counts = {str(cid): int(np.count_nonzero(labels == cid)) for cid in [0] + class_ids}
    result = {
        "schema_version": 1, "output_ply": str(ply_path),
        "output_npz": str(npz_path),
        "source_bag_sha256": bag_digest,
        "pose_source": "fast_lio",
        "anchor_mode": args.anchor,
        "anchor": anchor.to_manifest(),
        "route": {"start_ns": start_ns, "end_ns": end_ns, "end_event": end_event,
                  "registered_scans": len(lidar_scans), "geometry_voxels": n_voxels},
        "frames": {"requested": len(frames), "accepted": len(accepted),
                   "rejected": len(frames) - len(accepted), "reasons": rejected},
        "semantic_map": {"voxel_count_by_label": counts,
                         "known_voxel_fraction": float(np.count_nonzero(labels) / max(1, len(labels))),
                         "unknown_voxel_fraction": float(np.count_nonzero(labels == 0) / max(1, len(labels))),
                         "mean_confidence_on_labeled_voxels": float(map_confidence[labels != 0].mean()) if np.any(labels != 0) else None,
                         "observation_count_median_on_labeled_voxels": float(np.median(observations[labels != 0])) if np.any(labels != 0) else None,
                         "minimum_distinct_frame_observations": args.min_views,
                         "minimum_pixel_confidence": min_confidence},
        "projection": {
            "mode": args.projection_mode,
            "z_buffer_tolerance_m": float(args.z_buffer_tolerance_m),
            "camera_max_depth_m": float(args.camera_max_depth_m),
            "single_view_min_confidence": args.single_view_min_confidence,
            "probability_accumulation": probability_metadata is not None,
            "distance_weight": bool(args.distance_weight),
        },
        "single_view_accepted_voxels": int(gate_stats["single_view_accepted"]),
        "single_view_gating": gate_stats,
        "height_stratified_unknown": diagnostics,
        "total_voxels": int(total["voxel_count"]),
        "unknown_voxels": int(total["unknown_voxels"]),
        "unknown_fraction": float(total["unknown_fraction"]),
        "class_voxel_count": total["class_voxel_count"],
        "class_counts": total["class_voxel_count"],
        "same_frame_sensor_overlap": {
            "frames_with_scan_within_association_limit": sum(row["same_scan_ground_points"] is not None for row in rows),
            "mean_same_scan_projected_points": float(np.mean([row["same_scan_projected_points"] for row in rows if row["same_scan_projected_points"] is not None])) if any(row["same_scan_projected_points"] is not None for row in rows) else None,
            "mean_same_scan_ground_points": float(np.mean([row["same_scan_ground_points"] for row in rows if row["same_scan_ground_points"] is not None])) if any(row["same_scan_ground_points"] is not None for row in rows) else None,
        },
        "rejected_visible_observations": {
            "unknown": int(unknown_observations.sum()), "ignore": int(ignore_observations.sum()),
            "below_confidence_threshold": int(low_confidence_observations.sum()),
            "unsupported_class": int(unsupported_observations.sum()),
        },
        "metadata": metadata,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n")
    summary = dict(result)
    summary.update({
        "schema_version": 2,
        "output_npz": str(canonical_npz),
        "output_npz_canonical": str(canonical_npz),
        "legacy_output_npz": str(npz_path),
        "class_scores_available": class_scores is not None,
        "semantic_ids_by_channel": list(class_ids),
    })
    (args.output / "fusion_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "frames": result["frames"],
                      "semantic_map": result["semantic_map"],
                      "single_view_accepted_voxels": result["single_view_accepted_voxels"],
                      "unknown_by_height": {
                          name: diagnostics[name]["unknown_fraction"]
                          for name in (
                              "ground_and_low_z_le_2_5m",
                              "mid_facade_2_5_to_6_9m",
                              "above_uav_roof_z_gt_6_9m")}},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
