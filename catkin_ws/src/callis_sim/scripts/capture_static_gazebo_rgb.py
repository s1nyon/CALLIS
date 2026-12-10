#!/usr/bin/env python3
"""Recreate recorded Callis camera views with fixed Gazebo Classic sensors."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET


def camera_pose(optical):
    # Gazebo looks along +X, with +Y left and +Z up.
    # Optical coordinates instead use +Z forward, +X right, +Y down.
    rotation = [[row[2], -row[0], -row[1]] for row in optical[:3]]
    horizontal = math.hypot(rotation[0][0], rotation[1][0])
    pitch = math.atan2(-rotation[2][0], horizontal)
    if horizontal > 1e-10:
        roll = math.atan2(rotation[2][1], rotation[2][2])
        yaw = math.atan2(rotation[1][0], rotation[0][0])
    else:
        roll = 0.0
        yaw = math.atan2(-rotation[0][1], rotation[1][1])
    return [row[3] for row in optical[:3]] + [roll, pitch, yaw]


def add_camera(world, camera_config, name, pose, capture_dir):
    model = ET.SubElement(world, "model", name=f"fixed_camera_{name}")
    ET.SubElement(model, "static").text = "true"
    ET.SubElement(model, "pose").text = " ".join(map(str, pose))
    link = ET.SubElement(model, "link", name="camera_link")
    sensor = ET.SubElement(link, "sensor", name="rgb", type="camera")
    ET.SubElement(sensor, "always_on").text = "true"
    ET.SubElement(sensor, "update_rate").text = "2"
    camera = ET.fromstring(ET.tostring(camera_config))
    sensor.append(camera)
    ET.SubElement(ET.SubElement(camera, "save", enabled="true"), "path").text = str(capture_dir)


def configure_camera(camera_config, width, height, horizontal_fov, near_clip, far_clip):
    camera_config.find("horizontal_fov").text = str(horizontal_fov)
    camera_config.find("image/width").text = str(width)
    camera_config.find("image/height").text = str(height)
    camera_config.find("clip/near").text = str(near_clip)
    camera_config.find("clip/far").text = str(far_clip)


def rotation_matrix_rpy(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def render(world_path, captures, output, repo, timeout, sample_frame_index, update_rate_hz):
    gazebo = shutil.which("gzserver")
    if gazebo is None:
        raise SystemExit("gzserver (Gazebo Classic) is unavailable. The generated world is ready.")
    paths = [
        repo / "catkin_ws/src/callis_sim/models",
        repo / "maps/gazebo_models_worlds_collection/models",
        repo / "maps/osrf_gazebo_models",
    ]
    env = os.environ.copy()
    env["GAZEBO_MODEL_PATH"] = os.pathsep.join(
        [str(path) for path in paths] + env.get("GAZEBO_MODEL_PATH", "").split(os.pathsep)
    ).rstrip(os.pathsep)
    frames = []
    started = time.monotonic()
    with (output / "gzserver.log").open("wb") as log:
        with subprocess.Popen([gazebo, "--verbose", str(world_path)], env=env,
                              stdout=log, stderr=subprocess.STDOUT) as server:
            try:
                deadline = time.monotonic() + timeout
                pending = dict(captures)
                while pending:
                    for name, folder in list(pending.items()):
                        # The first file has finished writing once a later frame exists.
                        saved = sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.png"))
                        if len(saved) >= sample_frame_index + 2:
                            image = saved[sample_frame_index]
                            rgb = Path("rgb") / f"{name}{image.suffix}"
                            shutil.copyfile(image, output / rgb)
                            digits = "".join(ch for ch in image.stem.rsplit("-", 1)[-1]
                                             if ch.isdigit())
                            frames.append({
                                "frame": name,
                                "rgb": rgb.as_posix(),
                                "capture_file": image.relative_to(output).as_posix(),
                                "capture_frame_index": int(digits) if digits else None,
                                "capture_elapsed_wall_seconds": time.monotonic() - started,
                                "observed_capture_count": len(saved),
                                "update_rate_hz": update_rate_hz,
                                "selection_rule": (
                                    f"saved frame index {sample_frame_index}; wait for the following frame to finish writing"
                                ),
                            })
                            del pending[name]
                    if not pending:
                        break
                    if server.poll() is not None or time.monotonic() >= deadline:
                        raise SystemExit(f"Missing frames: {', '.join(pending)}. See {log.name}.")
                    time.sleep(0.2)
            finally:
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait()
    (output / "manifest.json").write_text(json.dumps({
        "world_file": str(world_path),
        "world_sha256": hashlib.sha256(world_path.read_bytes()).hexdigest(),
        "sampling_rule": f"camera update {update_rate_hz:g} Hz; select saved frame {sample_frame_index} and wait for its successor to finish",
        "sample_frame_index": sample_frame_index,
        "nominal_sample_time_seconds": sample_frame_index / update_rate_hz,
        "sample_time_basis": "Nominal index/update-rate estimate; Gazebo image save filenames do not include a simulation timestamp.",
        "frames": frames,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, help="Existing Callis 18/25 m survey directory")
    parser.add_argument("output", type=Path, help="New directory for the static-camera experiment")
    parser.add_argument("--frames", nargs="+", default=["18m_010", "25m_010", "25m_188", "25m_228"])
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--sample-frame-index", type=int, default=0,
                        help="Choose this saved sensor frame and wait for its successor to finish")
    parser.add_argument(
        "--world-file", type=Path,
        help="Base SDF world to render; defaults to the package Callis small city world",
    )
    parser.add_argument(
        "--camera-spec", type=Path,
        help="JSON with cameras [{name, pose_xyz_rpy, target_world_xyz}]; overrides survey poses",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--horizontal-fov", type=float, default=1.047)
    parser.add_argument("--near-clip", type=float, default=0.02)
    parser.add_argument("--far-clip", type=float, default=30.0)
    parser.add_argument("--update-rate", type=float, default=2.0)
    args = parser.parse_args()
    if args.sample_frame_index < 0:
        parser.error("--sample-frame-index must be nonnegative")

    package = Path(__file__).resolve().parents[1]
    repo = package.parents[2]
    world_source = (args.world_file or package / "worlds/callis_small_city.world").resolve(strict=True)
    world_tree = ET.parse(world_source)
    world = world_tree.getroot().find("world")
    template = (package / "models/callis_m400/callis.sdf.jinja").read_text()
    # The camera element contains no Jinja substitutions.
    config = ET.fromstring("<camera>" + template.split("<camera>", 1)[1].split("</camera>", 1)[0]
                           + "</camera>")
    if args.width <= 0 or args.height <= 0 or args.horizontal_fov <= 0:
        parser.error("image dimensions and horizontal FOV must be positive")
    if args.near_clip <= 0 or args.far_clip <= args.near_clip or args.update_rate <= 0:
        parser.error("clip distances and update rate must be positive and ordered")
    configure_camera(config, args.width, args.height, args.horizontal_fov,
                     args.near_clip, args.far_clip)

    experiment = args.experiment.resolve(strict=True)
    frames = {}
    custom_cameras = None
    if args.camera_spec:
        custom_cameras = json.loads(args.camera_spec.read_text()).get("cameras", [])
        if not custom_cameras:
            parser.error("camera spec must contain at least one camera")
        frames = {camera["name"]: camera for camera in custom_cameras}
        args.frames = list(frames)
    else:
        for altitude in ("18m", "25m"):
            export = experiment / f"run_{altitude}" / "export"
            manifest = json.loads((export / "manifest.json").read_text())
            for frame in manifest["keyframes"]:
                frames[f"{altitude}_{frame['id']:03d}"] = (export, frame)
    for name in args.frames:
        if name not in frames:
            parser.error(f"Unknown frame: {name}")
    if len(set(args.frames)) != len(args.frames):
        parser.error("Frame names must be unique")

    output = args.output.resolve()
    output.mkdir(parents=True)
    (output / "rgb").mkdir()
    captures = {}
    metadata = []
    for name in args.frames:
        if custom_cameras is not None:
            camera = frames[name]
            pose = camera["pose_xyz_rpy"]
            source_meta = {
                "frame": name,
                "gazebo_pose_xyz_rpy": pose,
                "camera_position_world_xyz": pose[:3],
                "camera_to_world_rotation_matrix": rotation_matrix_rpy(*pose[3:]),
                "pose_matrix_world_from_gazebo_camera": [
                    [*rotation_matrix_rpy(*pose[3:])[0], pose[0]],
                    [*rotation_matrix_rpy(*pose[3:])[1], pose[1]],
                    [*rotation_matrix_rpy(*pose[3:])[2], pose[2]],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                "target_world_xyz": camera.get("target_world_xyz"),
                "camera_intrinsics": {
                    "width": args.width, "height": args.height,
                    "horizontal_fov_rad": args.horizontal_fov,
                    "vertical_fov_rad": 2 * math.atan(args.height / (2 * (
                        args.width / (2 * math.tan(args.horizontal_fov / 2))))),
                    "fx_px": args.width / (2 * math.tan(args.horizontal_fov / 2)),
                    "fy_px": args.width / (2 * math.tan(args.horizontal_fov / 2)),
                    "cx_px": args.width / 2,
                    "cy_px": args.height / 2,
                    "projection_convention": "Gazebo horizontal FOV with square pixels; principal point at image center",
                    "near_clip_m": args.near_clip, "far_clip_m": args.far_clip,
                },
                "update_rate_hz": args.update_rate,
                "camera_spec": camera,
            }
        else:
            export, frame = frames[name]
            pose = camera_pose(frame["T_callis_camera_truth"])
            source_meta = {
                "frame": name,
                "flight_reference": str(export / frame["image"]),
                "gazebo_pose_xyz_rpy": pose,
                "T_callis_camera_truth": frame["T_callis_camera_truth"],
                "camera_info": frame["camera_info"],
            }
        captures[name] = output / "capture" / name
        captures[name].mkdir(parents=True)
        add_camera(world, config, name, pose, captures[name])
        world.find(f"model[@name='fixed_camera_{name}']/link/sensor/update_rate").text = str(args.update_rate)
        metadata.append(source_meta)
    world_path = output / "static_camera.world"
    world_tree.write(world_path, encoding="utf-8", xml_declaration=True)
    (output / "camera_poses.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(world_path, flush=True)
    if args.render:
        render(world_path, captures, output, repo, args.timeout, args.sample_frame_index,
               args.update_rate)
        manifest_path = output / "manifest.json"
        run_manifest = json.loads(manifest_path.read_text())
        run_manifest["base_world_file"] = str(world_source)
        run_manifest["base_world_sha256"] = hashlib.sha256(world_source.read_bytes()).hexdigest()
        run_manifest["sample_frame_index"] = args.sample_frame_index
        run_manifest["camera_spec"] = str(args.camera_spec.resolve()) if args.camera_spec else None
        run_manifest["camera_intrinsics"] = {
            "width": args.width, "height": args.height,
            "horizontal_fov_rad": args.horizontal_fov,
            "vertical_fov_rad": 2 * math.atan(args.height / (2 * (
                args.width / (2 * math.tan(args.horizontal_fov / 2))))),
            "fx_px": args.width / (2 * math.tan(args.horizontal_fov / 2)),
            "fy_px": args.width / (2 * math.tan(args.horizontal_fov / 2)),
            "cx_px": args.width / 2,
            "cy_px": args.height / 2,
            "projection_convention": "Gazebo horizontal FOV with square pixels; principal point at image center",
            "near_clip_m": args.near_clip, "far_clip_m": args.far_clip,
            "update_rate_hz": args.update_rate,
        }
        manifest_path.write_text(json.dumps(run_manifest, indent=2) + "\n")
        print(f"Saved {len(captures)} fixed-camera images to {output / 'rgb'}")


if __name__ == "__main__":
    main()
