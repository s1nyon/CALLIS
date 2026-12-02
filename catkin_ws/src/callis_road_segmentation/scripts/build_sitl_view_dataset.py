#!/usr/bin/env python3
"""Build visible-road review masks by projecting Callis SDF roads into SITL RGB.

This is an annotation aid, not an automatic occlusion solution. Roads are projected
from the exact world SDF and per-frame Gazebo truth camera pose. Annotators must
review overlays and add foreground occluders/ambiguous regions in a corrections
JSON; no segmentation-model predictions are used as labels.
"""
import argparse
import bisect
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import rosbag
from tf.transformations import quaternion_matrix, quaternion_slerp


TRUTH_TOPIC = "/gazebo/link_states"
STATIC_TF_TOPIC = "/tf_static"
CAMERA_INFO_TOPIC = "/uav/rgb/camera_info"
RGB_FRAME = "uav/rgb_optical_frame"
BASE_FRAME = "uav/base_link"
CAMERA_LINK = "uav/rgb_camera_link"
GROUND_LINK = "callis::base_link"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rigid(position, quaternion):
    transform = quaternion_matrix(quaternion)
    transform[:3, 3] = position
    return transform


def read_truth_and_camera(bag_path):
    truth = {}
    transforms = {}
    camera_info = None
    with rosbag.Bag(str(bag_path)) as bag:
        for topic, message, bag_stamp in bag.read_messages(
                topics=[TRUTH_TOPIC, STATIC_TF_TOPIC, CAMERA_INFO_TOPIC]):
            if topic == TRUTH_TOPIC:
                try:
                    index = message.name.index(GROUND_LINK)
                except ValueError:
                    continue
                pose = message.pose[index]
                truth[bag_stamp.to_nsec()] = (
                    [pose.position.x, pose.position.y, pose.position.z],
                    [pose.orientation.x, pose.orientation.y,
                     pose.orientation.z, pose.orientation.w],
                )
            elif topic == STATIC_TF_TOPIC:
                for stamped in message.transforms:
                    parent = stamped.header.frame_id.lstrip("/")
                    child = stamped.child_frame_id.lstrip("/")
                    p = stamped.transform.translation
                    q = stamped.transform.rotation
                    transforms[(parent, child)] = rigid(
                        [p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
            elif topic == CAMERA_INFO_TOPIC and camera_info is None:
                if message.header.frame_id.lstrip("/") != RGB_FRAME:
                    raise ValueError(f"Unexpected CameraInfo frame {message.header.frame_id!r}")
                camera_info = {
                    "stamp_ns": message.header.stamp.to_nsec(),
                    "frame_id": message.header.frame_id,
                    "width": int(message.width), "height": int(message.height),
                    "K": [float(value) for value in message.K],
                    "D": [float(value) for value in message.D],
                    "distortion_model": message.distortion_model,
                }
    if not truth or camera_info is None:
        raise ValueError("bag is missing Gazebo truth or CameraInfo")
    if (BASE_FRAME, CAMERA_LINK) not in transforms:
        raise ValueError(f"/tf_static is missing {BASE_FRAME} -> {CAMERA_LINK}")
    if (CAMERA_LINK, RGB_FRAME) not in transforms:
        raise ValueError(f"/tf_static is missing {CAMERA_LINK} -> {RGB_FRAME}")
    stamps = sorted(truth)
    return truth, stamps, transforms, camera_info


def interpolate_pose(poses, stamps, target_ns, max_gap_ns=200_000_000):
    index = bisect.bisect_left(stamps, target_ns)
    if index < len(stamps) and stamps[index] == target_ns:
        p, q = poses[target_ns]
        return rigid(p, q), [target_ns, target_ns]
    if not 0 < index < len(stamps):
        raise ValueError(f"No Gazebo truth bracket for RGB stamp {target_ns}")
    before, after = stamps[index - 1], stamps[index]
    if after - before > max_gap_ns:
        raise ValueError(f"Gazebo truth gap {(after-before)/1e6:.1f} ms at {target_ns}")
    p0, q0 = poses[before]
    p1, q1 = poses[after]
    ratio = (target_ns - before) / (after - before)
    p = (1.0 - ratio) * np.asarray(p0) + ratio * np.asarray(p1)
    q = quaternion_slerp(q0, q1, ratio)
    return rigid(p, q), [before, after]


def sdf_roads(world_path):
    world = ET.parse(world_path).getroot().find("world")
    roads = []
    for road in world.findall("road"):
        name = road.get("name", "unnamed")
        width = float(road.findtext("width"))
        points = [list(map(float, node.text.split())) for node in road.findall("point")]
        for segment, (start, end) in enumerate(zip(points, points[1:])):
            dx, dy = end[0] - start[0], end[1] - start[1]
            length = math.hypot(dx, dy)
            if length <= 0:
                continue
            nx, ny = -dy / length * width / 2.0, dx / length * width / 2.0
            z = max(start[2], end[2])
            roads.append({
                "name": name, "segment": segment, "width_m": width,
                "polygon_world_xyz": [
                    [start[0]+nx, start[1]+ny, z],
                    [end[0]+nx, end[1]+ny, z],
                    [end[0]-nx, end[1]-ny, z],
                    [start[0]-nx, start[1]-ny, z],
                ],
            })
    return roads


def clip_plane(poly, normal, offset):
    """Clip a camera-space polygon to dot(normal, p) + offset >= 0."""
    result = []
    normal = np.asarray(normal, dtype=float)
    for current, following in zip(poly, poly[1:] + poly[:1]):
        current_value = float(np.dot(normal, current) + offset)
        next_value = float(np.dot(normal, following) + offset)
        current_inside = current_value >= 0.0
        next_inside = next_value >= 0.0
        if current_inside:
            result.append(current)
        if current_inside != next_inside:
            fraction = current_value / (current_value - next_value)
            result.append(current + fraction * (following - current))
    return result


def project_road_shapes(roads, world_from_camera, camera_info, far_clip):
    width, height = camera_info["width"], camera_info["height"]
    fx, fy = camera_info["K"][0], camera_info["K"][4]
    cx, cy = camera_info["K"][2], camera_info["K"][5]
    camera_from_world = np.linalg.inv(world_from_camera)
    projected = []
    road = np.zeros((height, width), dtype=np.uint8)
    margin = 2.0
    # Clip in 3-D to near/far and the four calibrated image planes before the
    # pinhole divide. This prevents huge/overflowing image coordinates when a
    # road edge crosses the near plane.
    frustum_planes = [
        ([1.0, 0.0, 0.0], -0.03),
        ([-1.0, 0.0, 0.0], far_clip),
        ([(cx + margin) / fx, -1.0, 0.0], 0.0),
        ([(width + margin - cx) / fx, 1.0, 0.0], 0.0),
        ([(cy + margin) / fy, 0.0, -1.0], 0.0),
        ([(height + margin - cy) / fy, 0.0, 1.0], 0.0),
    ]
    for item in roads:
        world = np.c_[np.asarray(item["polygon_world_xyz"], dtype=float), np.ones(4)]
        local = (camera_from_world @ world.T).T[:, :3]
        poly = [point for point in local]
        for normal, offset in frustum_planes:
            if len(poly) < 3:
                break
            poly = clip_plane(poly, normal, offset)
        if len(poly) < 3:
            continue
        poly = np.asarray(poly)
        uv = np.column_stack([
            cx - fx * poly[:, 1] / poly[:, 0],
            cy - fy * poly[:, 2] / poly[:, 0],
        ])
        if not np.isfinite(uv).all():
            continue
        if uv[:, 0].max() < -10 or uv[:, 0].min() > width + 10 or \
                uv[:, 1].max() < -10 or uv[:, 1].min() > height + 10:
            continue
        polygon = np.rint(uv).astype(np.int32)
        cv2.fillPoly(road, [polygon], 1)
        projected.append({**item, "polygon_px": polygon.tolist()})
    return road, projected


def apply_polygons(label, patches):
    height, width = label.shape
    if not patches:
        return
    for key, value in (("background", 0), ("road", 1), ("ignore", 255)):
        for polygon in patches.get(key, []):
            coords = np.asarray(polygon, dtype=np.int32)
            if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 3:
                raise ValueError(f"Invalid {key} correction polygon")
            if ((coords[:, 0] < -width).any() or (coords[:, 0] > 2*width).any() or
                    (coords[:, 1] < -height).any() or (coords[:, 1] > 2*height).any()):
                raise ValueError(f"Correction polygon is far outside image bounds: {coords.tolist()}")
            cv2.fillPoly(label, [coords], value)


def render_overlay(rgb, label, output):
    overlay = rgb.astype(np.float32).copy()
    road = label == 1
    ignore = label == 255
    overlay[road] = overlay[road] * 0.62 + np.array([20, 225, 115]) * 0.38
    overlay[ignore] = overlay[ignore] * 0.5 + np.array([245, 185, 35]) * 0.5
    Image.fromarray(overlay.astype(np.uint8)).save(output, quality=93)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True,
                        help="extract_semantic_keyframes.py frames_1hz directory")
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="new output directory; refuses to overwrite")
    parser.add_argument("--run-name", required=True,
                        help="stable source-group name used by split and correction manifests")
    parser.add_argument("--corrections", type=Path,
                        help="optional JSON with per-frame background/road/ignore polygons")
    parser.add_argument("--boundary-ignore-px", type=int, default=3)
    parser.add_argument("--far-clip-m", type=float, default=30.0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if args.boundary_ignore_px < 0:
        parser.error("--boundary-ignore-px must be nonnegative")
    source_manifest = json.loads((args.frames / "frames.json").read_text())
    correction_data = json.loads(args.corrections.read_text()) if args.corrections else {"frames": {}}
    corrections = correction_data.get("frames", {})
    poses, truth_stamps, transforms, camera_info = read_truth_and_camera(args.bag)
    world_from_base_camera = transforms[(BASE_FRAME, CAMERA_LINK)]
    camera_link_from_optical = transforms[(CAMERA_LINK, RGB_FRAME)]
    if camera_info["width"] != 640 or camera_info["height"] != 480:
        raise ValueError(f"Unexpected input camera size: {camera_info['width']}x{camera_info['height']}")
    if camera_info["D"] and any(abs(value) > 1e-12 for value in camera_info["D"]):
        raise ValueError("Nonzero distortion is not supported; rectify RGB before annotation")
    roads = sdf_roads(args.world)
    args.output.mkdir(parents=True)
    (args.output / "masks").mkdir()
    (args.output / "overlays").mkdir()
    frames = []
    for record in source_manifest["frames"]:
        rgb_path = args.frames / record["image"]
        stamp = int(record["rgb_stamp_ns"])
        truth_pose, bracket = interpolate_pose(poses, truth_stamps, stamp)
        world_from_camera_link = truth_pose @ world_from_base_camera
        # The Gazebo camera link uses +X forward, +Y left, +Z up; keep its pose
        # for the explicit K projection convention used by the existing label tool.
        rgb_world_pose = world_from_camera_link
        camera_pose, projected_roads = project_road_shapes(
            roads, rgb_world_pose, camera_info, args.far_clip_m)
        label = camera_pose.copy()
        edge_px = args.boundary_ignore_px
        if edge_px:
            size = edge_px * 2 + 1
            eroded = cv2.erode(camera_pose, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
            label[(camera_pose == 1) & (eroded == 0)] = 255
        frame_key = f"{args.run_name}/{int(record['index']):06d}"
        patches = corrections.get(frame_key, {})
        apply_polygons(label, patches)
        with Image.open(rgb_path) as image:
            rgb = np.asarray(image.convert("RGB"))
        mask_name = f"{int(record['index']):06d}.png"
        overlay_name = f"{int(record['index']):06d}.jpg"
        Image.fromarray(label, mode="L").save(args.output / "masks" / mask_name)
        render_overlay(rgb, label, args.output / "overlays" / overlay_name)
        frames.append({
            **record,
            "key": frame_key,
            "source_image": str(rgb_path),
            "source_image_sha256": digest(rgb_path),
            "mask": f"masks/{mask_name}",
            "mask_sha256": digest(args.output / "masks" / mask_name),
            "overlay": f"overlays/{overlay_name}",
            "road_pixels": int(np.sum(label == 1)),
            "background_pixels": int(np.sum(label == 0)),
            "ignore_pixels": int(np.sum(label == 255)),
            "projected_road_polygons": projected_roads,
            "truth_interpolation_bracket_ns": bracket,
            "truth_interpolation_span_ms": (bracket[1] - bracket[0]) / 1e6,
            "pose_source": "Gazebo /gazebo/link_states callis::base_link; per-frame interpolation",
            "label_source": "SDF road geometry projected through Gazebo truth pose and bag CameraInfo",
            "manual_corrections": patches,
            "review_status": "needs_manual_occlusion_review" if not patches else "corrected; visual QA required",
        })
    manifest = {
        "schema_version": 1,
        "run_name": args.run_name,
        "source_bag": str(args.bag.resolve()),
        "source_bag_sha256": digest(args.bag),
        "source_frames_manifest": str((args.frames / "frames.json").resolve()),
        "source_frames_manifest_sha256": digest(args.frames / "frames.json"),
        "world": str(args.world.resolve()),
        "world_sha256": digest(args.world),
        "camera_info": camera_info,
        "camera_extrinsics": {
            "base_to_rgb_camera_link": world_from_base_camera.tolist(),
            "rgb_camera_link_to_optical": camera_link_from_optical.tolist(),
        },
        "projection": {
            "camera_axes": "+X forward, +Y left, +Z up",
            "u": "cx - fx * camera_y / camera_x",
            "v": "cy - fy * camera_z / camera_x",
            "camera_far_clip_m": args.far_clip_m,
            "road_boundary_ignore_px": edge_px,
            "label_values": {"0": "non-road", "1": "visible paved roadway before manual occlusion edits", "255": "ignore/uncertain boundary"},
            "warning": "Planar SDF projection does not model foreground occlusion. Review every selected frame and correct visible occluders using RGB. No model prediction is used as a label.",
        },
        "corrections_file": str(args.corrections.resolve()) if args.corrections else None,
        "frames": frames,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "run_name": args.run_name,
        "frames": len(frames),
        "all_truth_gaps_ms_max": max(x["truth_interpolation_span_ms"] for x in frames),
        "frames_with_manual_corrections": sum(bool(x["manual_corrections"]) for x in frames),
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
