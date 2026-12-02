#!/usr/bin/env python3
"""Fuse timestamped U-Net masks into truth and FAST-LIO 3-D route submaps."""

import argparse
import bisect
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # Registers the 3-D projection on older Matplotlib builds.
import numpy as np
import rosbag
from PIL import Image
from sensor_msgs.msg import PointField
from tf.transformations import quaternion_matrix, quaternion_slerp

SECOND = 1_000_000_000
EVENT = "/callis/mapping/events"
RGB = "/uav/rgb/image_raw/compressed"
INFO = "/uav/rgb/camera_info"
POSE = "/Odometry"
REGISTERED = "/cloud_registered"
RAW_LIVOX = "/uav/lidar/points_livox"
TRUTH = "/gazebo/link_states"
GROUND_Z = 0.0125
GROUND_HALF_WIDTH = 0.20
VOXEL_M = 0.10
EVAL_CELL_M = 0.25
MIN_VIEWS = 2


def rigid(position, quaternion):
    transform = quaternion_matrix(quaternion)
    transform[:3, 3] = position
    return transform


def pose_parts(pose):
    p, q = pose.position, pose.orientation
    return np.asarray([p.x, p.y, p.z], dtype=np.float64), np.asarray(
        [q.x, q.y, q.z, q.w], dtype=np.float64)


def final_leg_end_event(events):
    ends = [(int(name[4:-4]), name) for name in events
            if name.startswith("LEG_") and name.endswith("_END")
            and name[4:-4].isdigit()]
    if not ends:
        raise ValueError("completed route has no LEG_n_END event")
    return max(ends)[1]


def transform_parts(transform):
    p, q = transform.translation, transform.rotation
    return rigid([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])


def interp(samples, stamps, target, max_gap_ns, name):
    index = bisect.bisect_left(stamps, target)
    if index < len(stamps) and stamps[index] == target:
        p, q = samples[target]
        return rigid(p, q), [target, target]
    if not 0 < index < len(stamps):
        raise ValueError(f"{name}: no pose bracket for {target}")
    before, after = stamps[index - 1], stamps[index]
    if after - before > max_gap_ns:
        raise ValueError(f"{name}: interpolation gap {(after-before)/1e6:.1f} ms")
    p0, q0 = samples[before]
    p1, q1 = samples[after]
    fraction = (target - before) / (after - before)
    p = p0 + fraction * (p1 - p0)
    return rigid(p, quaternion_slerp(q0, q1, fraction)), [before, after]


def cloud_view(message, names):
    by_name = {field.name: field for field in message.fields}
    missing = [name for name in names if name not in by_name]
    if missing:
        raise ValueError(f"{message.header.frame_id}: missing PointCloud2 fields {missing}")
    formats = {PointField.FLOAT32: "f4", PointField.UINT32: "u4", PointField.INT32: "i4"}
    dtype_formats, offsets = [], []
    for name in names:
        field = by_name[name]
        if field.datatype not in formats or field.count != 1:
            raise ValueError(f"unsupported PointCloud2 field {name}: type={field.datatype}, count={field.count}")
        endian = ">" if message.is_bigendian else "<"
        dtype_formats.append(endian + formats[field.datatype])
        offsets.append(field.offset)
    dtype = np.dtype({"names": list(names), "formats": dtype_formats,
                      "offsets": offsets, "itemsize": message.point_step})
    view = np.ndarray((message.height, message.width), dtype=dtype, buffer=message.data,
                      strides=(message.row_step, message.point_step))
    return {name: view[name].ravel() for name in names}


def cloud_xyz(message):
    fields = cloud_view(message, ("x", "y", "z", "intensity"))
    points = np.column_stack([fields[name].astype(np.float32, copy=False)
                              for name in ("x", "y", "z", "intensity")])
    return points[np.isfinite(points).all(axis=1)]


def transform_points(points, transform):
    if not len(points):
        return points[:, :3].astype(np.float64, copy=True)
    return points[:, :3].astype(np.float64) @ transform[:3, :3].T + transform[:3, 3]


def make_voxels(points, stamps, size=VOXEL_M):
    if not len(points):
        return {"xyz": np.empty((0, 3)), "intensity": np.empty(0),
                "first": np.empty(0, dtype=np.int64), "last": np.empty(0, dtype=np.int64),
                "point_count": np.empty(0, dtype=np.uint32),
                "keys": np.empty((0, 3), dtype=np.int32)}
    keys = np.floor(points[:, :3] / size).astype(np.int32)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    xyz = np.column_stack([np.bincount(inverse, weights=points[:, i]) / counts for i in range(3)])
    intensity = np.bincount(inverse, weights=points[:, 3]) / counts
    first = np.full(len(unique), np.iinfo(np.int64).max, dtype=np.int64)
    last = np.full(len(unique), 0, dtype=np.int64)
    np.minimum.at(first, inverse, stamps)
    np.maximum.at(last, inverse, stamps)
    return {"xyz": xyz, "intensity": intensity, "first": first, "last": last,
            "point_count": counts.astype(np.uint32), "keys": unique}


def associate_frame_records(mask_manifest, bag_path):
    manifest = json.loads(mask_manifest.read_text(encoding="utf-8"))
    frames = manifest.get("frames", [])
    if not frames:
        raise ValueError("mask manifest has no frames")
    for frame in frames:
        if not (mask_manifest.parent / frame["mask"]).is_file():
            raise ValueError(f"missing mask {frame['mask']}")
        if frame.get("frame_id") != "uav/rgb_optical_frame":
            raise ValueError(f"unexpected RGB frame_id {frame.get('frame_id')!r}")
    return manifest, frames


def read_world_poses(bag, include_raw=True):
    events, truth, lio, registered, raw, cameras, images, transforms = {}, {}, {}, [], [], {}, {}, {}
    lio_frame = cloud_frame = None
    topic_counts = {topic: info.message_count
                    for topic, info in bag.get_type_and_topic_info().topics.items()}
    route_topics = [EVENT, "/tf_static", TRUTH, POSE, REGISTERED, INFO, RGB]
    if include_raw:
        route_topics.append(RAW_LIVOX)
    for topic, message, bag_stamp in bag.read_messages(topics=route_topics):
        if topic == EVENT:
            event = json.loads(message.data)
            events[event["event"]] = event
        elif topic == "/tf_static":
            for stamped in message.transforms:
                transforms[(stamped.header.frame_id, stamped.child_frame_id)] = transform_parts(stamped.transform)
        elif topic == TRUTH:
            try:
                index = message.name.index("callis::base_link")
            except ValueError:
                continue
            truth[bag_stamp.to_nsec()] = pose_parts(message.pose[index])
        elif topic == POSE:
            stamp = message.header.stamp.to_nsec()
            if lio_frame is None:
                lio_frame = message.header.frame_id
            if not message.header.frame_id or lio_frame != message.header.frame_id:
                raise ValueError("FAST-LIO header frame changed within the bag")
            if message.child_frame_id != "body":
                raise ValueError(f"expected FAST-LIO child frame 'body'; got {message.child_frame_id!r}")
            lio[stamp] = pose_parts(message.pose.pose)
        elif topic == REGISTERED:
            stamp = message.header.stamp.to_nsec()
            if cloud_frame is None:
                cloud_frame = message.header.frame_id
            if not message.header.frame_id or cloud_frame != message.header.frame_id:
                raise ValueError("registered-cloud frame changed within the bag")
            registered.append((stamp, message.header.frame_id, cloud_xyz(message)))
        elif topic == RAW_LIVOX:
            stamp = message.header.stamp.to_nsec()
            points = np.asarray([(p.x, p.y, p.z, float(p.reflectivity)) for p in message.points],
                                dtype=np.float32)
            offsets = np.asarray([int(p.offset_time) for p in message.points], dtype=np.int64)
            keep = np.isfinite(points).all(axis=1)
            raw.append((stamp, points[keep], offsets[keep], message.header.frame_id))
        elif topic == INFO:
            cameras[message.header.stamp.to_nsec()] = message
        elif topic == RGB:
            images[message.header.stamp.to_nsec()] = message
    for name in ("GROUND_START", "LEG_1_START", "TOUCHDOWN", "DISARMED", "RECORDING_END"):
        if name not in events:
            raise ValueError(f"completed route is missing {name}")
    final_leg_end_event(events)
    if not truth or not lio or not registered or (include_raw and not raw) or not cameras:
        raise ValueError("bag lacks Gazebo truth, FAST-LIO, registered cloud, required raw timed Livox, or CameraInfo")
    if len(truth) < 3 or len(lio) < 3:
        raise ValueError("bag has too few truth/FAST-LIO poses")
    if lio_frame != cloud_frame:
        raise ValueError(f"/cloud_registered frame {cloud_frame!r} != /Odometry frame {lio_frame!r}")
    return {
        "events": events, "truth": truth, "lio": lio, "registered": registered,
        "raw": raw, "cameras": cameras, "images": images, "transforms": transforms,
        "lio_frame": lio_frame, "cloud_frame": cloud_frame, "topic_counts": topic_counts,
    }


def project_visible(points, t_world_camera, mask, calibration):
    if not len(points):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=bool)
    if calibration.distortion_model != "plumb_bob" or any(abs(v) > 1e-8 for v in calibration.D):
        raise ValueError("projector currently requires the undistorted Gazebo plumb_bob camera")
    rotation = t_world_camera[:3, :3]
    camera = (points[:, :3] - t_world_camera[:3, 3]) @ rotation
    depth = camera[:, 2]
    distance = np.linalg.norm(camera, axis=1)
    valid = (depth > 0.02) & (depth < 30.0) & (distance >= 0.02) & (distance <= 30.0)
    indexes = np.flatnonzero(valid)
    cam = camera[valid]
    if not len(indexes):
        return indexes, indexes, np.empty(0, dtype=bool)
    k = calibration.K
    u = np.rint(k[0] * cam[:, 0] / cam[:, 2] + k[2]).astype(np.int32)
    v = np.rint(k[4] * cam[:, 1] / cam[:, 2] + k[5]).astype(np.int32)
    inside = (u >= 0) & (u < calibration.width) & (v >= 0) & (v < calibration.height)
    indexes, u, v, z = indexes[inside], u[inside], v[inside], cam[inside, 2]
    if not len(indexes):
        return indexes, indexes, np.empty(0, dtype=bool)
    pixels = v * calibration.width + u
    order = np.argsort(z, kind="stable")
    _, first = np.unique(pixels[order], return_index=True)
    visible_order = order[first]
    idx = indexes[visible_order]
    # Binary masks use zero for non-road and a nonzero value for road.
    road = np.asarray(mask)[v[visible_order], u[visible_order]] > 0
    return idx, pixels[visible_order], road


def consensus(road_votes, nonroad_votes):
    observations = road_votes + nonroad_votes
    labels = np.zeros(len(observations), dtype=np.uint8)
    good = observations >= MIN_VIEWS
    labels[good & (road_votes > nonroad_votes)] = 1
    labels[good & (nonroad_votes > road_votes)] = 2
    return labels, observations


def write_ply(path, geometry, road_votes, nonroad_votes):
    labels, observations = consensus(road_votes, nonroad_votes)
    colors = np.zeros((len(labels), 3), dtype=np.uint8)
    colors[labels == 0] = [135, 145, 155]  # unknown
    colors[labels == 1] = [45, 220, 128]   # road
    colors[labels == 2] = [236, 122, 74]   # non-road
    with path.open("w", encoding="ascii") as out:
        out.write("ply\nformat ascii 1.0\n")
        out.write(f"element vertex {len(labels)}\n")
        out.write("property float x\nproperty float y\nproperty float z\n")
        out.write("property float intensity\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n")
        out.write("property uchar label\nproperty uint road_votes\nproperty uint non_road_votes\n")
        out.write("property uint observations\nproperty uint point_count\n")
        out.write("end_header\n")
        for index, (xyz, intensity, color, label, rv, nv, obs) in enumerate(zip(
                geometry["xyz"], geometry["intensity"], colors, labels,
                road_votes, nonroad_votes, observations)):
            out.write(f"{xyz[0]:.5f} {xyz[1]:.5f} {xyz[2]:.5f} {intensity:.1f} "
                      f"{int(color[0])} {int(color[1])} {int(color[2])} {int(label)} "
                      f"{int(rv)} {int(nv)} {int(obs)} {int(geometry['point_count'][index])}\n")


def write_map_bundle(output, name, geometry, votes, metadata):
    road_votes, nonroad_votes = votes
    labels, observations = consensus(road_votes, nonroad_votes)
    write_ply(output / f"{name}.ply", geometry, road_votes, nonroad_votes)
    np.savez_compressed(
        output / f"{name}.npz", xyz=geometry["xyz"].astype(np.float32),
        intensity=geometry["intensity"].astype(np.float32), voxel_key=geometry["keys"],
        first_observation_stamp_ns=geometry["first"], last_observation_stamp_ns=geometry["last"],
        point_count=geometry["point_count"], road_votes=road_votes,
        non_road_votes=nonroad_votes, observation_count=observations,
        label_code=labels, metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )


def read_road_segments(world_path):
    root = ET.parse(world_path).getroot()
    wanted = {"road_x_1", "road_y_1"}
    segments = []
    for road in root.iter("road"):
        if road.get("name") not in wanted:
            continue
        points = [np.fromstring(item.text, sep=" ", dtype=np.float64) for item in road.findall("point")]
        if len(points) < 2:
            continue
        width = float(road.findtext("width"))
        segments.append((road.get("name"), points[0][:2], points[-1][:2], width))
    if {item[0] for item in segments} != wanted:
        raise ValueError("could not derive the road_x_1 and road_y_1 evaluation reference from the SDF")
    return segments


def distance_segment(x, y, a, b):
    dx, dy = b - a
    den = dx*dx + dy*dy
    t = np.clip(((x-a[0])*dx + (y-a[1])*dy) / den, 0, 1)
    return np.sqrt((x - (a[0] + t*dx))**2 + (y - (a[1] + t*dy))**2)


def reference_cells(segments, bounds, resolution=EVAL_CELL_M):
    xmin, xmax, ymin, ymax = bounds
    xs = np.arange(math.floor(xmin/resolution)*resolution,
                   math.ceil(xmax/resolution)*resolution + resolution/2, resolution)
    ys = np.arange(math.floor(ymin/resolution)*resolution,
                   math.ceil(ymax/resolution)*resolution + resolution/2, resolution)
    xx, yy = np.meshgrid(xs, ys)
    road = np.zeros(xx.shape, dtype=bool)
    for _, a, b, width in segments:
        road |= distance_segment(xx, yy, a, b) <= width/2
    return xs, ys, road


def point_cells(points, labels):
    ground = np.abs(points[:, 2] - GROUND_Z) <= GROUND_HALF_WIDTH
    xy = np.floor(points[ground, :2] / EVAL_CELL_M).astype(np.int32)
    return xy, labels[ground], ground


def branch_report(points, labels, segments):
    if not len(points):
        return {}
    xy, ground_labels, ground = point_cells(points, labels)
    cells = {}
    for key, label in zip(xy, ground_labels):
        k = (int(key[0]), int(key[1]))
        old = cells.get(k, 0)
        # A road vote occupies a cell if any supported point is road.
        if label == 1 or (label == 2 and old == 0):
            cells[k] = int(label)

    def cell(x, y):
        return (int(math.floor(x/EVAL_CELL_M)), int(math.floor(y/EVAL_CELL_M)))

    starts = {cell(x, y) for x in np.arange(-45.5, -44.0, EVAL_CELL_M)
              for y in np.arange(-45.5, -44.0, EVAL_CELL_M)}
    probes = {
        "north": [cell(-45.0, -37.5)],
        "south": [cell(-45.0, -52.5)],
        "east": [cell(-37.5, -45.0)],
    }
    result = {}
    for name, ends in probes.items():
        seen = set(k for k in starts if cells.get(k) == 1)
        queue = list(seen)
        cursor = 0
        while cursor < len(queue):
            x, y = queue[cursor]
            cursor += 1
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == dy == 0:
                        continue
                    neighbor = (x+dx, y+dy)
                    if neighbor not in seen and cells.get(neighbor) == 1:
                        seen.add(neighbor)
                        queue.append(neighbor)
        end_road = any(cells.get(k) == 1 for k in ends)
        end_reachable = any(k in seen for k in ends)
        result[name] = {"road_point_at_probe": bool(end_road),
                        "connected_from_junction_under_8_connectivity": bool(end_reachable)}

    boundaries = {}
    probes_y = {"north": -37.5, "south": -52.5}
    probes_x = {"east": -37.5}
    for branch, yprobe in probes_y.items():
        selected = [k for k, label in cells.items() if label == 1
                    and abs(k[1]*EVAL_CELL_M - yprobe) <= 1.0
                    and -53 < k[0]*EVAL_CELL_M < -37]
        observed = [k[0]*EVAL_CELL_M for k in selected]
        boundaries[branch] = ({"expected_edges_m": [-48.7, -41.3],
                              "observed_edges_m": [min(observed), max(observed)],
                              "absolute_edge_errors_m": [abs(min(observed)+48.7), abs(max(observed)+41.3)]}
                             if observed else {"expected_edges_m": [-48.7, -41.3], "observed_edges_m": None})
    for branch, xprobe in probes_x.items():
        selected = [k for k, label in cells.items() if label == 1
                    and abs(k[0]*EVAL_CELL_M - xprobe) <= 1.0
                    and -53 < k[1]*EVAL_CELL_M < -37]
        observed = [k[1]*EVAL_CELL_M for k in selected]
        boundaries[branch] = ({"expected_edges_m": [-49.2, -40.8],
                              "observed_edges_m": [min(observed), max(observed)],
                              "absolute_edge_errors_m": [abs(min(observed)+49.2), abs(max(observed)+40.8)]}
                             if observed else {"expected_edges_m": [-49.2, -40.8], "observed_edges_m": None})
    result["cross_section_boundary_estimates"] = boundaries
    return result


def map_metrics(geometry, votes, segments):
    road_votes, nonroad_votes = votes
    labels, observations = consensus(road_votes, nonroad_votes)
    points = geometry["xyz"]
    ground_xy, ground_labels, ground_mask = point_cells(points, labels)
    if len(ground_xy):
        actual = set(map(tuple, ground_xy.tolist()))
        road_actual = {tuple(key) for key, label in zip(ground_xy, ground_labels) if label == 1}
        xs, ys, ref = reference_cells(segments, (-55, -35, -55, -35))
        yids, xids = np.nonzero(ref)
        expected = {(int(math.floor(xs[x]/EVAL_CELL_M)), int(math.floor(ys[y]/EVAL_CELL_M)))
                    for y, x in zip(yids, xids)}
        observed_on_road = actual & expected
        labeled_on_road = road_actual & expected
        false_road = road_actual - expected
        unknown_ground = int(np.count_nonzero(ground_labels == 0))
        precision_denominator = len(road_actual)
        metrics = {
            "ground_voxel_count": int(ground_mask.sum()), "ground_xy_cells_0p25m": len(actual),
            "road_reference_cells_0p25m": len(expected),
            "road_reference_geometry_coverage": len(observed_on_road)/len(expected) if expected else None,
            "road_reference_semantic_coverage": len(labeled_on_road)/len(expected) if expected else None,
            "predicted_road_cells_in_reference": len(labeled_on_road),
            "predicted_road_cells_outside_reference": len(false_road),
            "predicted_road_cell_precision_vs_sdf": len(road_actual & expected)/precision_denominator if precision_denominator else None,
            "unknown_ground_voxel_fraction": unknown_ground/int(ground_mask.sum()) if ground_mask.any() else None,
            "road_reference_denominator_note": "0.25 m grid cells inside the road_x_1 or road_y_1 SDF ribbons, clipped to the probe bounds; geometry/semantic coverage uses this full reference denominator.",
        }
    else:
        metrics = {"ground_voxel_count": 0, "ground_xy_cells_0p25m": 0,
                   "road_reference_cells_0p25m": 0, "road_reference_geometry_coverage": None,
                   "road_reference_semantic_coverage": None, "predicted_road_cells_in_reference": 0,
                   "predicted_road_cells_outside_reference": 0, "predicted_road_cell_precision_vs_sdf": None,
                   "unknown_ground_voxel_fraction": None}
    bounds = ([float(points[:, 0].min()), float(points[:, 0].max()),
               float(points[:, 1].min()), float(points[:, 1].max())] if len(points) else None)
    return {
        "voxel_count": int(len(points)), "voxel_size_m": VOXEL_M,
        "semantic_known_voxel_fraction": float(np.count_nonzero(labels)/len(labels)) if len(labels) else 0.0,
        "unknown_voxel_fraction": float(np.count_nonzero(labels == 0)/len(labels)) if len(labels) else 1.0,
        "road_voxel_count": int(np.count_nonzero(labels == 1)),
        "non_road_voxel_count": int(np.count_nonzero(labels == 2)),
        "ground": metrics, "branch_probes": branch_report(points, labels, segments),
        "xy_bounds_m": bounds,
        "label_codes": {"0": "unknown", "1": "road", "2": "non_road"},
        "minimum_distinct_camera_frames_for_label": MIN_VIEWS,
        "colors_rgb": {"unknown": [135,145,155], "road": [45,220,128], "non_road": [236,122,74]},
    }


def render_maps(output, maps, segments):
    for name, (geometry, votes) in maps.items():
        labels, _ = consensus(*votes)
        points = geometry["xyz"]
        colors = np.zeros((len(labels), 3), dtype=np.float32)
        colors[labels == 0] = np.asarray([135, 145, 155])/255
        colors[labels == 1] = np.asarray([45, 220, 128])/255
        colors[labels == 2] = np.asarray([236, 122, 74])/255
        if len(points) > 100000:
            step = math.ceil(len(points)/100000)
            points, labels, colors = points[::step], labels[::step], colors[::step]
        fig, ax = plt.subplots(figsize=(9, 8), dpi=160)
        ax.scatter(points[:, 0], points[:, 1], c=colors, s=3, linewidths=0, alpha=.86)
        for road_name, a, b, width in segments:
            if road_name == "road_y_1":
                for x_edge in (a[0]-width/2, a[0]+width/2):
                    ax.plot([x_edge, x_edge], [a[1], b[1]], color="#ffffff", lw=.8, alpha=.9)
            else:
                for y_edge in (a[1]-width/2, a[1]+width/2):
                    ax.plot([a[0], b[0]], [y_edge, y_edge], color="#ffffff", lw=.8, alpha=.9)
        ax.set_xlim(-55, -35); ax.set_ylim(-55, -35); ax.set_aspect("equal")
        ax.set_xlabel("CALLIS world X (m)"); ax.set_ylabel("CALLIS world Y (m)")
        ax.set_title(f"{name}: semantic ground and structure voxels\nSDF road ribbons outlined in white")
        ax.grid(alpha=.15); fig.tight_layout(); fig.savefig(output / f"{name}_topdown.png"); plt.close(fig)

        fig = plt.figure(figsize=(10, 8), dpi=150)
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors, s=1.3, alpha=.70, linewidths=0)
        ax.set_xlim(-55, -35); ax.set_ylim(-55, -35)
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
        ax.view_init(elev=32, azim=-120)
        ax.set_title(f"{name}: 3-D semantic submap")
        fig.tight_layout(); fig.savefig(output / f"{name}_oblique.png"); plt.close(fig)


def main():
    global GROUND_Z, VOXEL_M, MIN_VIEWS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("mask_manifest", type=Path)
    parser.add_argument("world_sdf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--association-ms", type=float, default=120.0)
    parser.add_argument("--lio-gap-ms", type=float, default=220.0)
    parser.add_argument("--ground-z", type=float, default=GROUND_Z)
    parser.add_argument("--voxel-m", type=float, default=VOXEL_M)
    parser.add_argument("--min-views", type=int, default=MIN_VIEWS)
    parser.add_argument("--fast-lio-only", action="store_true",
                        help="emit only the registered FAST-LIO map; use causal scan-time voxel centroids")
    args = parser.parse_args()
    if not args.bag.is_file() or not args.mask_manifest.is_file() or not args.world_sdf.is_file() or args.output.exists():
        parser.error("bag, mask manifest, world SDF must exist and output directory must be new")
    if args.association_ms <= 0 or args.lio_gap_ms <= 0 or args.voxel_m <= 0 or args.min_views < 1:
        parser.error("association, interpolation, voxel, and vote limits must be positive")
    GROUND_Z, VOXEL_M, MIN_VIEWS = args.ground_z, args.voxel_m, args.min_views
    mask_manifest, mask_frames = associate_frame_records(args.mask_manifest, args.bag)
    mask_model = mask_manifest.get("model", "Callis U-Net v0")
    mask_rule = mask_manifest.get("prediction_rule")
    if mask_rule is None and mask_manifest.get("threshold") is not None:
        mask_rule = f"binary threshold {mask_manifest['threshold']}"
    output = args.output
    output.mkdir(parents=True)
    data = {}
    with rosbag.Bag(str(args.bag)) as bag:
        data = read_world_poses(bag, include_raw=not args.fast_lio_only)
        source_digest = hashlib.sha256()
        with args.bag.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                source_digest.update(chunk)

    events = data["events"]
    route_end_event = final_leg_end_event(events)
    self_filter_min_range = float(events["GROUND_START"].get("lio_self_return_min_range_m", 0.0))
    route_start = int(events["LEG_1_START"]["stamp_ns"])
    route_end = int(events[route_end_event]["stamp_ns"])
    association_limit = int(args.association_ms * 1e6)
    truth_stamps, lio_stamps = sorted(data["truth"]), sorted(data["lio"])
    tfs = data["transforms"]
    t_base_lidar = tfs[("uav/base_link", "uav/lidar_link")]
    t_base_camera = (tfs[("uav/base_link", "uav/rgb_camera_link")]
                     @ tfs[("uav/rgb_camera_link", "uav/rgb_optical_frame")])
    lio_at_start, _ = interp(data["lio"], lio_stamps, route_start,
                             int(args.lio_gap_ms*1e6), "FAST-LIO route anchor")
    truth_at_start, _ = interp(data["truth"], truth_stamps, route_start,
                               int(args.association_ms*1e6), "Gazebo route anchor")
    # One fixed route-start alignment places the LIO map in the Gazebo world for evaluation.
    t_world_lio_map = truth_at_start @ t_base_lidar @ np.linalg.inv(lio_at_start)
    t_lidar_camera = np.linalg.inv(t_base_lidar) @ t_base_camera

    truth_points, truth_times = [], []
    truth_scans = []
    raw_frame_ids, offset_values, point_time_rejected = set(), [], 0
    for scan_stamp, scan, offsets, frame_id in data["raw"]:
        if not route_start <= scan_stamp <= route_end:
            continue
        if frame_id != "uav/lidar_link":
            raise ValueError(f"raw Livox points are in {frame_id!r}, expected uav/lidar_link")
        raw_frame_ids.add(frame_id)
        if len(offsets):
            offset_values.extend((int(np.min(offsets)), int(np.max(offsets))))
        transformed = np.empty((len(scan), 4), dtype=np.float32)
        keep = np.ones(len(scan), dtype=bool)
        for offset in np.unique(offsets):
            selection = offsets == offset
            try:
                t_world_base, _ = interp(data["truth"], truth_stamps,
                                         scan_stamp + int(offset), int(args.association_ms*1e6),
                                         "per-point Gazebo truth")
            except ValueError:
                keep[selection] = False
                point_time_rejected += int(selection.sum())
                continue
            t_world_lidar = t_world_base @ t_base_lidar
            transformed[selection, :3] = transform_points(scan[selection], t_world_lidar).astype(np.float32)
            transformed[selection, 3] = scan[selection, 3]
        transformed = transformed[keep]
        used_stamps = (scan_stamp + offsets[keep]).astype(np.int64)
        if len(transformed):
            truth_points.append(transformed)
            truth_times.append(used_stamps)
            truth_scans.append((scan_stamp, transformed))

    lio_points, lio_times, lio_scans = [], [], []
    lio_alignment_rejected = 0
    for stamp, frame_id, scan in data["registered"]:
        if not route_start <= stamp <= route_end:
            continue
        if frame_id != data["lio_frame"]:
            raise ValueError("registered points are not expressed in their FAST-LIO Odometry frame")
        try:
            transformed = transform_points(scan, t_world_lio_map)
        except Exception:
            lio_alignment_rejected += 1
            continue
        shaped = np.column_stack((transformed, scan[:, 3])).astype(np.float32)
        lio_points.append(shaped)
        lio_times.append(np.repeat(stamp, len(shaped)).astype(np.int64))
        lio_scans.append((stamp, shaped))
    if (not args.fast_lio_only and not truth_points) or not lio_points:
        raise ValueError("no required LiDAR points inside route events")

    truth_all = np.concatenate(truth_points) if truth_points else np.empty((0, 4), dtype=np.float32)
    truth_all_times = np.concatenate(truth_times) if truth_times else np.empty(0, dtype=np.int64)
    lio_all = np.concatenate(lio_points)
    lio_all_times = np.concatenate(lio_times)
    geometry_truth = make_voxels(truth_all, truth_all_times, VOXEL_M)
    geometry_lio = make_voxels(lio_all, lio_all_times, VOXEL_M)

    # Associate each timestamped RGB mask with image, CameraInfo, truth and FAST-LIO poses.
    accepted, rejected = [], {}
    image_stamps, camera_stamps = sorted(data["images"]), sorted(data["cameras"])
    for frame in mask_frames:
        stamp = int(frame["rgb_stamp_ns"])
        if not route_start <= stamp <= route_end:
            rejected["mask frame outside route interval"] = rejected.get("mask frame outside route interval", 0) + 1
            continue
        image_idx = min(range(len(image_stamps)), key=lambda i: abs(image_stamps[i]-stamp))
        image_stamp = image_stamps[image_idx]
        info_idx = min(range(len(camera_stamps)), key=lambda i: abs(camera_stamps[i]-stamp))
        info_stamp = camera_stamps[info_idx]
        if abs(image_stamp-stamp) > association_limit or abs(info_stamp-stamp) > association_limit:
            rejected["RGB or CameraInfo timestamp mismatch"] = rejected.get("RGB or CameraInfo timestamp mismatch", 0) + 1
            continue
        image = data["images"][image_stamp]
        info = data["cameras"][info_stamp]
        if image.header.frame_id != "uav/rgb_optical_frame" or info.header.frame_id != "uav/rgb_optical_frame":
            rejected["RGB or CameraInfo optical frame mismatch"] = rejected.get("RGB or CameraInfo optical frame mismatch", 0) + 1
            continue
        mask = np.asarray(Image.open(args.mask_manifest.parent / frame["mask"]).convert("L"))
        if (mask.shape[1], mask.shape[0]) != (info.width, info.height):
            rejected["mask and CameraInfo dimensions differ"] = rejected.get("mask and CameraInfo dimensions differ", 0) + 1
            continue
        truth_pose = truth_bracket = None
        if not args.fast_lio_only:
            try:
                truth_pose, truth_bracket = interp(data["truth"], truth_stamps, stamp,
                                                   int(args.association_ms*1e6), "Gazebo truth")
            except ValueError as error:
                rejected[str(error)] = rejected.get(str(error), 0) + 1
                continue
        lio_pose = None
        lio_bracket = None
        lio_error = None
        try:
            lio_pose, lio_bracket = interp(data["lio"], lio_stamps, stamp,
                                           int(args.lio_gap_ms*1e6), "FAST-LIO")
        except ValueError as error:
            lio_error = str(error)
        record = {
            "stamp": stamp, "target_stamp_ns": int(frame["target_stamp_ns"]),
            "rgb_age_ms": (image_stamp-stamp)/1e6,
            "camera_info_age_ms": (info_stamp-stamp)/1e6,
            "truth_bracket_ns": truth_bracket, "lio_bracket_ns": lio_bracket,
            "lio_rejection": lio_error, "mask": mask, "calibration": info,
            "t_world_camera_truth": (truth_pose @ t_base_camera) if truth_pose is not None else None,
            "t_world_camera_lio": (t_world_lio_map @ lio_pose @ t_lidar_camera) if lio_pose is not None else None,
        }
        accepted.append(record)
    if len(accepted) < 3:
        raise ValueError(f"only {len(accepted)} mask/keyframe pairs passed timing and pose checks")

    route_stamps = [frame["stamp"] for frame in accepted]
    lio_map_name = "fast_lio_estimated_camera"
    maps = {lio_map_name: (geometry_lio, [np.zeros(len(geometry_lio["xyz"]), dtype=np.uint32),
                                          np.zeros(len(geometry_lio["xyz"]), dtype=np.uint32)])}
    if not args.fast_lio_only:
        maps = {
            "truth_raw": (geometry_truth, [np.zeros(len(geometry_truth["xyz"]), dtype=np.uint32),
                                           np.zeros(len(geometry_truth["xyz"]), dtype=np.uint32)]),
            lio_map_name: maps[lio_map_name],
            "fast_lio_truth_camera_fixed_geometry": (geometry_lio, [np.zeros(len(geometry_lio["xyz"]), dtype=np.uint32),
                                                                     np.zeros(len(geometry_lio["xyz"]), dtype=np.uint32)]),
        }
    history_rows = []
    same_raw_stamps = [item[0] for item in truth_scans]
    lio_scans.sort(key=lambda item: item[0])
    same_lio_stamps = [item[0] for item in lio_scans]
    lio_scan_cursor = 0
    lio_key_index = {tuple(key): index for index, key in enumerate(geometry_lio["keys"])}
    lio_sum_xyz = np.zeros_like(geometry_lio["xyz"], dtype=np.float64)
    lio_sum_intensity = np.zeros(len(geometry_lio["xyz"]), dtype=np.float64)
    lio_point_count = np.zeros(len(geometry_lio["xyz"]), dtype=np.uint32)
    for frame_number, frame in enumerate(accepted, 1):
        stamp = frame["stamp"]
        mask, info = frame["mask"], frame["calibration"]
        lio_geom, lio_votes = maps["fast_lio_estimated_camera"]
        if args.fast_lio_only:
            # Advance the registered map only through scans at or before this RGB timestamp.
            while lio_scan_cursor < len(lio_scans) and lio_scans[lio_scan_cursor][0] <= stamp:
                _, scan_points = lio_scans[lio_scan_cursor]
                if len(scan_points):
                    keys = np.floor(scan_points[:, :3] / VOXEL_M).astype(np.int32)
                    ids = np.fromiter((lio_key_index[tuple(key)] for key in keys),
                                      dtype=np.int64, count=len(keys))
                    np.add.at(lio_sum_xyz, ids, scan_points[:, :3])
                    np.add.at(lio_sum_intensity, ids, scan_points[:, 3])
                    np.add.at(lio_point_count, ids, 1)
                lio_scan_cursor += 1
            lio_active_ids = np.flatnonzero(lio_point_count)
            lio_current_xyz = lio_sum_xyz[lio_active_ids] / lio_point_count[lio_active_ids, None]
            if frame["t_world_camera_lio"] is not None:
                lio_idx, _, lio_road = project_visible(lio_current_xyz,
                                                       frame["t_world_camera_lio"], mask, info)
            else:
                lio_idx, lio_road = np.empty(0, dtype=np.int64), np.empty(0, dtype=bool)
            lio_global = lio_active_ids[lio_idx]
            np.add.at(lio_votes[0], lio_global[lio_road], 1)
            np.add.at(lio_votes[1], lio_global[~lio_road], 1)
        else:
            truth_history = geometry_truth["first"] <= stamp
            tr_geom, tr_votes = maps["truth_raw"]
            tr_idx, _, tr_road = project_visible(tr_geom["xyz"][truth_history],
                                                 frame["t_world_camera_truth"], mask, info)
            tr_active_ids = np.flatnonzero(truth_history)
            tr_global = tr_active_ids[tr_idx]
            np.add.at(tr_votes[0], tr_global[tr_road], 1)
            np.add.at(tr_votes[1], tr_global[~tr_road], 1)

            lio_history = lio_geom["first"] <= stamp
            if frame["t_world_camera_lio"] is not None:
                lio_idx, _, lio_road = project_visible(lio_geom["xyz"][lio_history],
                                                       frame["t_world_camera_lio"], mask, info)
            else:
                lio_idx, lio_road = np.empty(0, dtype=np.int64), np.empty(0, dtype=bool)
            lio_active_ids = np.flatnonzero(lio_history)
            lio_global = lio_active_ids[lio_idx]
            np.add.at(lio_votes[0], lio_global[lio_road], 1)
            np.add.at(lio_votes[1], lio_global[~lio_road], 1)

            fixed_geom, fixed_votes = maps["fast_lio_truth_camera_fixed_geometry"]
            fixed_idx, _, fixed_road = project_visible(fixed_geom["xyz"][lio_history],
                                                       frame["t_world_camera_truth"], mask, info)
            fixed_global = lio_active_ids[fixed_idx]
            np.add.at(fixed_votes[0], fixed_global[fixed_road], 1)
            np.add.at(fixed_votes[1], fixed_global[~fixed_road], 1)

        row = {"frame": frame_number, "rgb_stamp_ns": stamp,
               "rgb_age_ms": frame["rgb_age_ms"], "camera_info_age_ms": frame["camera_info_age_ms"],
               "truth_interpolation_span_ms": ((frame["truth_bracket_ns"][1]-frame["truth_bracket_ns"][0])/1e6
                                                  if frame["truth_bracket_ns"] else None),
               "lio_interpolation_span_ms": ((frame["lio_bracket_ns"][1]-frame["lio_bracket_ns"][0])/1e6
                                               if frame["lio_bracket_ns"] else None),
               "lio_pose_rejection": frame["lio_rejection"]}

        if args.fast_lio_only:
            current_ground = np.abs(lio_current_xyz[:, 2] - GROUND_Z) <= GROUND_HALF_WIDTH
            row["fast_lio_causal_projected_voxels"] = int(len(lio_idx))
            row["fast_lio_historical_ground_voxels_in_image"] = int(np.count_nonzero(current_ground[lio_idx]))
            row["fast_lio_historical_ground_road_mask_voxels"] = int(
                np.count_nonzero(current_ground[lio_idx] & lio_road))
        else:
            for map_name, map_geometry, cam in (
                ("truth_raw", geometry_truth, frame["t_world_camera_truth"]),
                ("fast_lio", geometry_lio, frame["t_world_camera_lio"]),
            ):
                if cam is None:
                    row[f"{map_name}_full_route_projected_voxels"] = None
                    row[f"{map_name}_historical_projected_voxels"] = None
                    row[f"{map_name}_historical_ground_voxels_in_image"] = None
                    row[f"{map_name}_historical_ground_road_mask_voxels"] = None
                    row[f"{map_name}_same_frame_scan_ground_projected"] = None
                    continue
                all_idx, _, _ = project_visible(map_geometry["xyz"], cam, mask, info)
                past = map_geometry["first"] <= stamp
                past_idx, _, past_road = project_visible(map_geometry["xyz"][past], cam, mask, info)
                past_ids = np.flatnonzero(past)[past_idx]
                ground = np.abs(map_geometry["xyz"][:, 2] - GROUND_Z) <= GROUND_HALF_WIDTH
                row[f"{map_name}_full_route_projected_voxels"] = int(len(all_idx))
                row[f"{map_name}_historical_projected_voxels"] = int(len(past_idx))
                row[f"{map_name}_historical_ground_voxels_in_image"] = int(np.count_nonzero(ground[past_ids]))
                row[f"{map_name}_historical_ground_road_mask_voxels"] = int(
                    np.count_nonzero(ground[past_ids[past_road]]))
                row[f"{map_name}_same_frame_scan_ground_projected"] = None

        scan_modes = [("fast_lio", lio_scans, same_lio_stamps, frame["t_world_camera_lio"])]
        if not args.fast_lio_only:
            scan_modes.insert(0, ("truth_raw", truth_scans, same_raw_stamps, frame["t_world_camera_truth"]))
        for mode, scans, scan_stamps, pose in scan_modes:
            if pose is None:
                row[f"{mode}_same_scan_delta_ms"] = None
                row[f"{mode}_same_scan_projected_points"] = None
                row[f"{mode}_same_scan_ground_points"] = None
                row[f"{mode}_same_scan_ground_road_mask_points"] = None
                continue
            si = min(range(len(scan_stamps)), key=lambda i: abs(scan_stamps[i]-stamp))
            scan_stamp, scan_points = scans[si]
            delta_ms = abs(scan_stamp-stamp)/1e6
            same_count = same_ground = same_road_ground = None
            if delta_ms <= args.association_ms:
                idx, _, road_bits = project_visible(scan_points[:, :3], pose, mask, info)
                scan_ground = np.abs(scan_points[idx, 2] - GROUND_Z) <= GROUND_HALF_WIDTH
                same_count = int(len(idx))
                same_ground = int(scan_ground.sum())
                same_road_ground = int(np.count_nonzero(scan_ground & road_bits))
            row[f"{mode}_same_scan_delta_ms"] = delta_ms
            row[f"{mode}_same_scan_projected_points"] = same_count
            row[f"{mode}_same_scan_ground_points"] = same_ground
            row[f"{mode}_same_scan_ground_road_mask_points"] = same_road_ground
        history_rows.append(row)
        if args.fast_lio_only:
            print(f"Frame {frame_number}/{len(accepted)} stamp={stamp} accepted; "
                  f"causal-lio={row['fast_lio_causal_projected_voxels']}", flush=True)
        else:
            print(f"Frame {frame_number}/{len(accepted)} stamp={stamp} accepted; "
                  f"truth-history={row['truth_raw_historical_projected_voxels']} "
                  f"lio-history={row['fast_lio_historical_projected_voxels']}", flush=True)

    segments = read_road_segments(args.world_sdf)
    metrics = {}
    for name, (geometry, votes) in maps.items():
        metadata = {
            "source_bag": str(args.bag), "source_bag_sha256": source_digest.hexdigest(),
            "map_source": ("finite timed /uav/lidar/points_livox FAST-LIO input points transformed point-by-point with Gazebo truth"
                           if name == "truth_raw" else "/cloud_registered points in FAST-LIO map frame, transformed once by a fixed route-start alignment"),
            "bridge_self_return_min_range_m": self_filter_min_range,
            "camera_pose_source": ("Gazebo truth /gazebo/link_states interpolated at RGB stamp" if name != "fast_lio_estimated_camera"
                                   else "FAST-LIO /Odometry interpolated at RGB stamp, then one fixed route-start alignment"),
            "submap_coordinate_frame": "Gazebo world / CALLIS map; xyz metres",
            "matrix_convention": "T_parent_child maps child coordinates into parent; column vectors; quaternions xyzw.",
            "point_semantics": "Each voxel is a centroid of real LiDAR returns. Labels come only from binary road mask pixels with nearest-LiDAR-per-pixel visibility.",
            "voxel_m": VOXEL_M, "minimum_views": MIN_VIEWS,
            "mask_checkpoint_sha256": mask_manifest.get("checkpoint_sha256"),
            "mask_threshold": mask_manifest.get("threshold"),
            "mask_model": mask_model,
            "mask_prediction_rule": mask_rule,
            "mask_classes": mask_manifest.get("class_mapping"),
        }
        write_map_bundle(output, name, geometry, votes, metadata)
        metrics[name] = map_metrics(geometry, votes, segments)

    # A sample-by-sample camera-pose comparison on exactly the same registered point geometry.
    pose_comparison = []
    if not args.fast_lio_only:
        for frame in accepted:
            if frame["t_world_camera_lio"] is None:
                continue
            truth_idx, _, truth_road = project_visible(geometry_lio["xyz"][geometry_lio["first"] <= frame["stamp"]],
                                                      frame["t_world_camera_truth"], frame["mask"], frame["calibration"])
            lio_idx, _, lio_road = project_visible(geometry_lio["xyz"][geometry_lio["first"] <= frame["stamp"]],
                                                   frame["t_world_camera_lio"], frame["mask"], frame["calibration"])
            pose_comparison.append({"stamp_ns": frame["stamp"],
                                    "fixed_fast_lio_geometry_truth_camera_visible": int(len(truth_idx)),
                                    "fixed_fast_lio_geometry_lio_camera_visible": int(len(lio_idx)),
                                    "visible_count_delta_lio_minus_truth": int(len(lio_idx)-len(truth_idx)),
                                    "road_mask_votes_truth_camera": int(truth_road.sum()),
                                    "road_mask_votes_lio_camera": int(lio_road.sum()),
                                    "road_vote_delta_lio_minus_truth": int(lio_road.sum()-truth_road.sum()),
                                    "camera_translation_difference_m": float(np.linalg.norm(
                                        frame["t_world_camera_lio"][:3, 3]-frame["t_world_camera_truth"][:3, 3]))})

    with (output / "frame_coverage.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = list(history_rows[0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(history_rows)
    if not args.fast_lio_only:
        (output / "pose_switch_diagnostics.json").write_text(json.dumps({
            "note": "Same FAST-LIO geometry and same road masks; only T_world_camera switches between fixed-start-aligned FAST-LIO and Gazebo truth.",
            "frames": pose_comparison,
            "summary": {
                "accepted_frames": len(pose_comparison),
                "median_camera_translation_difference_m": float(np.median([x["camera_translation_difference_m"] for x in pose_comparison])) if pose_comparison else None,
                "p90_camera_translation_difference_m": float(np.percentile([x["camera_translation_difference_m"] for x in pose_comparison], 90)) if pose_comparison else None,
                "mean_visible_count_delta": float(np.mean([x["visible_count_delta_lio_minus_truth"] for x in pose_comparison])) if pose_comparison else None,
                "mean_road_vote_delta": float(np.mean([x["road_vote_delta_lio_minus_truth"] for x in pose_comparison])) if pose_comparison else None,
            },
        }, indent=2) + "\n")
    render_maps(output, maps, segments)

    frame_metrics = ({
        "accepted_keyframes": len(accepted), "requested_mask_frames": len(mask_frames),
        "rejected_keyframes": len(mask_frames)-len(accepted), "rejection_reasons": rejected,
        "frames_with_ground_road_projection": int(sum(
            row["fast_lio_historical_ground_road_mask_voxels"] > 0 for row in history_rows)),
        "mean_causal_ground_voxels_in_image": float(np.mean([
            row["fast_lio_historical_ground_voxels_in_image"] for row in history_rows])),
        "mean_causal_ground_road_mask_voxels": float(np.mean([
            row["fast_lio_historical_ground_road_mask_voxels"] for row in history_rows])),
        "note": "At every RGB timestamp, only registered scans with header stamps no later than that RGB are accumulated; voxel centroids use all points accumulated by then.",
    } if args.fast_lio_only else {
        "accepted_keyframes": len(accepted), "requested_mask_frames": len(mask_frames),
        "rejected_keyframes": len(mask_frames)-len(accepted), "rejection_reasons": rejected,
        "mean_same_frame_ground_points": {
            name: float(np.mean([r[f"{name}_same_scan_ground_points"] for r in history_rows
                                 if r.get(f"{name}_same_scan_ground_points") is not None]))
            if any(r.get(f"{name}_same_scan_ground_points") is not None for r in history_rows) else None
            for name in ("truth_raw", "fast_lio")},
        "mean_historical_ground_voxels_in_image": {
            name: float(np.mean([r[f"{name}_historical_ground_voxels_in_image"] for r in history_rows]))
            for name in ("truth_raw", "fast_lio")},
        "mean_historical_ground_road_mask_voxels": {
            name: float(np.mean([r[f"{name}_historical_ground_road_mask_voxels"] for r in history_rows]))
            for name in ("truth_raw", "fast_lio")},
        "note": "Same-frame count uses the nearest single LiDAR scan within 120 ms; historical counts use the accumulated submap points first observed no later than the RGB timestamp. Full-route-projected counts include all route geometry and are marked noncausal in the CSV column name.",
    })
    result = {
        "schema_version": 1,
        "bag": str(args.bag), "bag_sha256": source_digest.hexdigest(),
        "checkpoint_sha256": mask_manifest.get("checkpoint_sha256"),
        "route_events": {key: events[key] for key in ("GROUND_START", "LEG_1_START", route_end_event, "TOUCHDOWN", "DISARMED", "RECORDING_END")},
        "frames": frame_metrics,
        "point_cloud_sources": ({
            "fast_lio": {"topic": REGISTERED, "frame_id": data["cloud_frame"], "points": int(len(lio_all)),
                         "pose_applied_again": False,
                         "alignment": "T_world_lio_map = T_world_lidar_truth(route_start) * inverse(T_lio_pose(route_start)); fixed once for world-coordinate export and visualization."},
        } if args.fast_lio_only else {
            "truth_raw": {"topic": RAW_LIVOX, "frame_id": "uav/lidar_link", "points": int(len(truth_all)),
                          "per_point_time_used": True, "offset_time_unit": "nanoseconds relative to header stamp",
                          "configured_self_return_min_range_m": self_filter_min_range,
                          "point_time_rejected": point_time_rejected,
                          "offset_min_ns": min(offset_values) if offset_values else None,
                          "offset_max_ns": max(offset_values) if offset_values else None},
            "fast_lio": {"topic": REGISTERED, "frame_id": data["cloud_frame"], "points": int(len(lio_all)),
                         "pose_applied_again": False,
            "alignment": ("T_world_lio_map = T_world_lidar_truth(route_start) * inverse(T_lio_pose(route_start)); fixed once for world-coordinate export and visualization."
                          if args.fast_lio_only else
                          "T_world_lio_map = T_world_lidar_truth(route_start) * inverse(T_lio_pose(route_start)); fixed once; used for comparison only.")},
        }),
        "clock_and_association": {
            "clock": "Gazebo ROS simulation time; /gazebo/link_states has no Header and uses rosbag record time.",
            "rgb_info_association_limit_ms": args.association_ms,
            "gazebo_truth_interpolation_limit_ms": args.association_ms,
            "fast_lio_interpolation_limit_ms": args.lio_gap_ms,
            "frame_association_rejected": rejected,
            "point_pose_interpolation_rejected_points": point_time_rejected,
        },
        "reference": {"source": str(args.world_sdf), "road_segments": [
            {"name": name, "start_xy_m": a.tolist(), "end_xy_m": b.tolist(), "width_m": width}
            for name, a, b, width in segments],
            "usage": "Independent evaluation only; never fed to the road masks or final semantic labels."},
        "maps": metrics,
        "semantic_label_source": (
            f"{mask_model} masks ({mask_rule or 'binary road labels'}); "
            f"minimum {MIN_VIEWS} distinct RGB keyframes per labeled voxel; "
            "nearest LiDAR point per pixel and at most one vote per voxel per frame."
        ),
        "limitations": ([
            "No camera depth image is recorded, so nearest-point z-buffer handles LiDAR self-occlusion only; sparse LiDAR can miss a nearer surface.",
            "FAST-LIO registered scans are offline-replayed from the recorded bag; the fixed route-start truth alignment is only a visualization/export coordinate transform.",
            "Reference road ribbons evaluate local ground coverage and false-road cells; they are not a substitute for manual curb annotations or drivable-surface semantics.",
        ] if args.fast_lio_only else [
            "No camera depth image is recorded, so nearest-point z-buffer handles LiDAR self-occlusion only; sparse LiDAR can miss a nearer surface.",
            "Truth map uses raw timed LiDAR rays and per-batch offset_time. FAST-LIO map uses /cloud_registered and its own internal deskew/mapping; raw-vs-registered differences include that processing.",
            "Reference road ribbons evaluate local ground coverage and false-road cells; they are not a substitute for manual curb annotations or drivable-surface semantics.",
            "Full-route geometry projection columns include future route geometry and are offline-only; historical coverage columns are causal at each RGB timestamp.",
        ]),
        "outputs": ({"fast_lio_estimated_camera": "fast_lio_estimated_camera.ply + .npz",
                     "coverage": "frame_coverage.csv", "views": "*_topdown.png and *_oblique.png"}
                    if args.fast_lio_only else {"truth_raw": "truth_raw.ply + truth_raw.npz",
                    "fast_lio_estimated_camera": "fast_lio_estimated_camera.ply + .npz",
                    "fixed_geometry_pose_switch": "fast_lio_truth_camera_fixed_geometry.ply + .npz",
                    "coverage": "frame_coverage.csv", "views": "*_topdown.png and *_oblique.png"}),
        "topics_recorded": sorted(topic for topic, count in data["topic_counts"].items() if count),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (output / "summary.md").open("w", encoding="utf-8") as stream:
        stream.write("# 3-D road semantics\n\n")
        stream.write(f"Accepted {len(accepted)}/{len(mask_frames)} one-second route keyframes. "
                     f"LiDAR voxel size {VOXEL_M:.2f} m; a semantic label needs at least {MIN_VIEWS} views.\n\n")
        stream.write("| Map | Voxels | Road | Non-road | Unknown | Road geometry coverage | Road semantic coverage | Outside-road false cells |\n")
        stream.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for name, item in metrics.items():
            ground = item["ground"]
            def pct(v): return "n/a" if v is None else f"{100*v:.1f}%"
            stream.write(f"| {name} | {item['voxel_count']} | {item['road_voxel_count']} | {item['non_road_voxel_count']} | {pct(item['unknown_voxel_fraction'])} | {pct(ground.get('road_reference_geometry_coverage'))} | {pct(ground.get('road_reference_semantic_coverage'))} | {ground.get('predicted_road_cells_outside_reference', 0)} |\n")
        if args.fast_lio_only:
            stream.write("\nUnknown cells are gray in PLY; road green; non-road orange. "
                         "Registered scans are accumulated causally at each RGB timestamp. "
                         "See `metrics.json` and `frame_coverage.csv` for timing and coverage.\n")
        else:
            stream.write("\nUnknown cells are gray in PLY; road green; non-road orange. SDF is independent evaluation only. See `metrics.json` and `pose_switch_diagnostics.json` for denominators and timing rejections.\n")
    description = "FAST-LIO" if args.fast_lio_only else "truth and FAST-LIO"
    print(f"Wrote {description} semantic submap(s) to {output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, rosbag.bag.ROSBagException) as error:
        print(f"fuse_road_semantics.py: error: {error}", file=sys.stderr)
        raise SystemExit(2)
