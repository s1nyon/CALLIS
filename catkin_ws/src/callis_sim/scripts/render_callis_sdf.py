#!/usr/bin/env python3
"""Render a CALLIS UAV SDF from its Jinja template for the selected hardware profile.

Supported profiles:
- high_alt (default): M400-class heavy quadrotor + 260 m 70 deg LiDAR + 1024x1024 RGB + 250 Hz IMU + RTK
- low_alt:            280 mm quadrotor + Livox MID-360 + forward-down 30 deg 640x480 RGB
"""

import argparse
import json
from math import acos, atan2, hypot, sqrt
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from typing import Dict, Optional, Tuple

from jinja2 import Environment, FileSystemLoader, StrictUndefined, TemplateError


def package_dir() -> Path:
    candidate = Path(__file__).resolve().parents[1]
    if (candidate / "models" / "callis").is_dir() or (candidate / "models" / "callis_m400").is_dir():
        return candidate
    try:
        import rospkg

        return Path(rospkg.RosPack().get_path("callis_sim"))
    except Exception as error:
        raise RuntimeError(f"cannot locate the callis_sim package assets: {error}") from error


PACKAGE_DIR = package_dir()
GPS_MODEL = PACKAGE_DIR / "models" / "gps" / "gps.sdf"

PROFILE_ASSETS: Dict[str, Tuple[Path, Path]] = {
    "high_alt": (
        PACKAGE_DIR / "models" / "callis_m400",
        PACKAGE_DIR / "config" / "sensor_frames_high_alt.json",
    ),
    "low_alt": (
        PACKAGE_DIR / "models" / "callis_low_alt",
        PACKAGE_DIR / "config" / "sensor_frames_low_alt.json",
    ),
}

# Backwards-compatible module-level defaults (high_alt)
MODEL_DIR = PROFILE_ASSETS["high_alt"][0]
SENSOR_FRAMES_PATH = PROFILE_ASSETS["high_alt"][1]


def normalize_profile(name: str) -> str:
    canonical = name.strip().lower().replace("-", "_")
    if canonical not in PROFILE_ASSETS:
        raise ValueError(f"unknown profile {name!r}; choose from {', '.join(sorted(PROFILE_ASSETS))}")
    return canonical


def resolve_profile_paths(profile: str) -> Tuple[Path, Path]:
    canonical = normalize_profile(profile)
    model_dir, frames_path = PROFILE_ASSETS[canonical]
    if not model_dir.is_dir():
        fallback_model = PACKAGE_DIR / "models" / "callis"
        if canonical == "high_alt" and fallback_model.is_dir():
            model_dir = fallback_model
    if not frames_path.is_file():
        fallback_frames = PACKAGE_DIR / "config" / "sensor_frames.json"
        if canonical == "high_alt" and fallback_frames.is_file():
            frames_path = fallback_frames
    return model_dir, frames_path


def _strut_between(p1: Tuple[float, float, float], p2: Tuple[float, float, float]) -> dict:
    """Compute exact SDF cylinder pose & length connecting p1 to p2 with +Z along (p2 - p1)."""
    dx, dy, dz = p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]
    length = sqrt(dx * dx + dy * dy + dz * dz)
    if length < 1e-9:
        raise ValueError("zero-length strut")
    mx, my, mz = 0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]), 0.5 * (p1[2] + p2[2])
    ux, uy, uz = dx / length, dy / length, dz / length
    pitch = acos(max(-1.0, min(1.0, uz)))
    yaw = atan2(uy, ux) if hypot(ux, uy) > 1e-9 else 0.0
    return {
        "pose": f"{mx:.6f} {my:.6f} {mz:.6f} 0.000000 {pitch:.6f} {yaw:.6f}",
        "mid_pose": f"{mx:.6f} {my:.6f} {mz:.6f} 0.000000 {pitch:.6f} {yaw:.6f}",
        "end_pose": f"{p2[0]:.6f} {p2[1]:.6f} {p2[2]:.6f} 0 0 0",
        "length": f"{length:.6f}",
    }


def load_sensor_frames(frames_path: Optional[Path] = None) -> dict:
    path = frames_path or SENSOR_FRAMES_PATH
    return json.loads(path.read_text(encoding="utf-8"))


def lidar_profile(frames: dict, name: Optional[str]) -> dict:
    lidar = frames["lidar"]
    selected = name or lidar.get("default_installation", "nadir_repetitive")
    installations = lidar.get("installations", {})
    if selected not in installations:
        raise ValueError(
            f"unknown LiDAR installation {selected!r}; choose from {', '.join(sorted(installations))}"
        )
    return {**lidar, **installations[selected], "installation": selected}


def rgb_profile(frames: dict, name: Optional[str]) -> dict:
    rgb = frames["rgb"]
    selected = name or rgb.get("default_installation", "nadir_1024")
    installations = rgb.get("installations", {})
    if selected not in installations:
        raise ValueError(
            f"unknown RGB installation {selected!r}; choose from {', '.join(sorted(installations))}"
        )
    return {**rgb, **installations[selected], "installation": selected}


def parse_bool(value: str) -> bool:
    if value not in {"true", "false"}:
        raise argparse.ArgumentTypeError("expected exactly 'true' or 'false'")
    return value == "true"


def find_plugin(filename: str) -> Optional[Path]:
    search_dirs = [Path(path) for path in os.environ.get("GAZEBO_PLUGIN_PATH", "").split(os.pathsep) if path]
    search_dirs += [Path(path) for path in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if path]
    search_dirs += [Path(path) / "lib" for path in os.environ.get("CMAKE_PREFIX_PATH", "").split(os.pathsep) if path]
    search_dirs += [Path("/opt/ros/noetic/lib"), Path("/usr/lib/x86_64-linux-gnu/gazebo-11/plugins")]
    for directory in search_dirs:
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    return None


def require_sensor_assets(args: argparse.Namespace, lidar_csv: Path) -> None:
    if args.gps and not GPS_MODEL.is_file():
        raise ValueError(f"GPS requested, but model asset is missing: {GPS_MODEL}")
    if args.skip_plugin_check:
        return
    if args.rgb and find_plugin("libgazebo_ros_camera.so") is None:
        raise ValueError("rgb requested, but libgazebo_ros_camera.so was not found")
    if args.lidar:
        if find_plugin("liblivox_laser_simulation.so") is None:
            raise ValueError(
                "lidar requested, but liblivox_laser_simulation.so was not found; build catkin_ws first"
            )
        if not lidar_csv.is_file():
            raise ValueError(f"lidar requested, but scan pattern CSV is missing: {lidar_csv}")


def build_high_alt_context(
    args: argparse.Namespace,
    frames: dict,
    selected_lidar: dict,
    selected_rgb: dict,
    lidar_csv: Path,
) -> dict:
    platform = frames["platform"]
    imu = frames["imu"]
    gnss = frames["gnss"]

    arm_xy = float(platform["rotor_xy_m"])
    rotor_z = float(platform["rotor_z_m"])
    rotor_radius = float(platform["rotor_radius_m"])
    pod_z = rotor_z - 0.030
    led_z = pod_z - 0.025
    rotors = [
        {"index": 0, "x": arm_xy, "y": -arm_xy, "direction": "ccw", "pod_z": f"{pod_z:.4f}", "led_z": f"{led_z:.4f}"},
        {"index": 1, "x": -arm_xy, "y": arm_xy, "direction": "ccw", "pod_z": f"{pod_z:.4f}", "led_z": f"{led_z:.4f}"},
        {"index": 2, "x": arm_xy, "y": arm_xy, "direction": "cw", "pod_z": f"{pod_z:.4f}", "led_z": f"{led_z:.4f}"},
        {"index": 3, "x": -arm_xy, "y": -arm_xy, "direction": "cw", "pod_z": f"{pod_z:.4f}", "led_z": f"{led_z:.4f}"},
    ]

    arm_struts = []
    for r in rotors:
        sx = 0.11 if r["x"] > 0 else -0.11
        sy = 0.09 if r["y"] > 0 else -0.09
        arm_struts.append(_strut_between((sx, sy, 0.025), (r["x"], r["y"], pod_z)))

    landing_legs = []
    for side in (-1, 1):
        for end in (-1, 1):
            top = (end * 0.10, side * 0.10, -0.025)
            bot = (end * 0.15, side * 0.22, -0.312)
            landing_legs.append(_strut_between(top, bot))

    rtk_masts = [
        _strut_between((-0.18, 0.09, 0.075), (-0.18, 0.14, 0.155)),
        _strut_between((-0.18, -0.09, 0.075), (-0.18, -0.14, 0.155)),
    ]

    lidar_mass = float(selected_lidar["mass_kg"])
    rgb_mass = float(selected_rgb["mass_kg"])
    airframe_mass = float(platform["airframe_mass_kg"])
    avionics_and_ballast = (
        float(platform["payload_ballast_and_avionics_kg"])
        + float(platform["manifold3_mass_kg"])
        + float(platform["uhx_radio_and_antennas_mass_kg"])
    )
    base_mass = airframe_mass + avionics_and_ballast
    total_mass = base_mass + lidar_mass + (rgb_mass if args.rgb else 0.0) + 4 * 0.055 + 0.02 + (0.015 if args.gps else 0.0)
    motor_constant = (total_mass * 9.8066 / 4.0) / (550.0 ** 2)

    dim_x, dim_y, dim_z = [float(v) for v in platform["unfolded_dimensions_m"]]
    base_ixx = base_mass * (dim_y ** 2 + dim_z ** 2) / 12.0 * 0.55
    base_iyy = base_mass * (dim_x ** 2 + dim_z ** 2) / 12.0 * 0.55
    base_izz = base_mass * (dim_x ** 2 + dim_y ** 2) / 12.0 * 0.65

    lidar_xyz = selected_lidar["xyz"]
    lidar_rpy = selected_lidar["rpy"]
    rgb_xyz = selected_rgb["xyz"]
    rgb_rpy = selected_rgb["rpy"]
    gnss_primary = gnss["primary_antenna_base_xyz"]

    component_masses_and_positions = [
        (0.02, (0.0, 0.0, 0.02)),
        (4 * 0.055, (0.0, 0.0, rotor_z)),
        (lidar_mass, tuple(lidar_xyz)),
    ]
    if args.gps:
        component_masses_and_positions.append((0.015, tuple(gnss_primary)))
    if args.rgb:
        component_masses_and_positions.append((rgb_mass, tuple(rgb_xyz)))
    base_center = [
        -sum(m * pos[axis] for m, pos in component_masses_and_positions) / base_mass
        for axis in range(3)
    ]
    base_center_pose = " ".join(f"{v:.6f}" for v in [*base_center, 0.0, 0.0, 0.0])

    lidar_samples = int(args.lidar_samples or selected_lidar["points_per_scan"])
    lidar_range_max = float(args.lidar_range_max or selected_lidar["range_max_m"])

    return dict(
        base_mass=f"{base_mass:.6f}",
        base_center_pose=base_center_pose,
        base_ixx=f"{base_ixx:.6f}",
        base_iyy=f"{base_iyy:.6f}",
        base_izz=f"{base_izz:.6f}",
        gps=args.gps,
        lidar=args.lidar,
        rgb=args.rgb,
        gnss_primary_pose=" ".join(f"{v:.6f}" for v in [*gnss_primary, 0.0, 0.0, 0.0]),
        lidar_mass=f"{lidar_mass:.6f}",
        lidar_ixx=f"{lidar_mass * (0.11**2 + 0.14**2) / 12:.6f}",
        lidar_iyy=f"{lidar_mass * (0.12**2 + 0.14**2) / 12:.6f}",
        lidar_izz=f"{lidar_mass * (0.12**2 + 0.11**2) / 12:.6f}",
        lidar_pose=" ".join(f"{v:.6f}" for v in [*lidar_xyz, *lidar_rpy]),
        lidar_rate_hz=f"{float(selected_lidar['update_rate_hz']):.1f}",
        lidar_range_min=f"{float(selected_lidar['range_min_m']):.2f}",
        lidar_range_max=f"{lidar_range_max:.2f}",
        lidar_range_noise=f"{float(selected_lidar['range_noise_stddev_m']):.4f}",
        lidar_multi_return="true" if selected_lidar.get("multi_return_en", True) else "false",
        lidar_samples=lidar_samples,
        lidar_csv_path=str(lidar_csv.resolve()),
        payload_imu_pose=" ".join(f"{v:.6f}" for v in [*imu["xyz"], *imu["rpy"]]),
        payload_imu_rate_hz=f"{float(imu['update_rate_hz']):.1f}",
        payload_imu_noise=f"{float(imu['gaussian_noise']):.6f}",
        rgb_mass=f"{rgb_mass:.6f}",
        rgb_pose=" ".join(f"{v:.6f}" for v in [*rgb_xyz, *rgb_rpy]),
        rgb_rate_hz=f"{float(args.rgb_rate_hz or selected_rgb['update_rate_hz']):.1f}",
        rgb_hfov_rad=f"{float(selected_rgb['horizontal_fov_rad']):.8f}",
        rgb_width=int(selected_rgb["width"]),
        rgb_height=int(selected_rgb["height"]),
        rgb_clip_near=f"{float(selected_rgb['clip_near_m']):.2f}",
        rgb_clip_far=f"{float(selected_rgb['clip_far_m']):.2f}",
        rotors=rotors,
        arm_struts=arm_struts,
        landing_legs=landing_legs,
        rtk_masts=rtk_masts,
        rotor_z=f"{rotor_z:.4f}",
        rotor_radius=f"{rotor_radius:.4f}",
        rotor_diameter=f"{rotor_radius * 2.0:.4f}",
        rotor_blade_core_len=f"{(rotor_radius - 0.032) * 2.0:.4f}",
        rotor_tip_x=f"{rotor_radius - 0.016:.4f}",
        motor_constant=f"{motor_constant:.8e}",
        mavlink_tcp_port=4560,
        mavlink_udp_port=14560,
    )


def build_low_alt_context(
    args: argparse.Namespace,
    frames: dict,
    selected_lidar: dict,
    selected_rgb: dict,
    lidar_csv: Path,
) -> dict:
    platform = frames["platform"]
    imu = frames["imu"]
    gnss = frames["gnss"]

    arm_xy = float(platform["rotor_xy_m"])
    rotor_z = float(platform["rotor_z_m"])
    rotor_radius = float(platform["rotor_radius_m"])
    pod_z = rotor_z + 0.015
    rotors = [
        {"index": 0, "x": arm_xy, "y": -arm_xy, "direction": "ccw", "pod_z": f"{pod_z:.4f}"},
        {"index": 1, "x": -arm_xy, "y": arm_xy, "direction": "ccw", "pod_z": f"{pod_z:.4f}"},
        {"index": 2, "x": arm_xy, "y": arm_xy, "direction": "cw", "pod_z": f"{pod_z:.4f}"},
        {"index": 3, "x": -arm_xy, "y": -arm_xy, "direction": "cw", "pod_z": f"{pod_z:.4f}"},
    ]

    arm_struts = []
    for r in rotors:
        sx = 0.045 if r["x"] > 0 else -0.045
        sy = 0.035 if r["y"] > 0 else -0.035
        arm_struts.append(_strut_between((sx, sy, 0.005), (r["x"], r["y"], pod_z)))

    landing_legs = []
    for side in (-1, 1):
        for end in (-1, 1):
            top = (end * 0.055, side * 0.045, -0.015)
            bot = (end * 0.075, side * 0.075, -0.095)
            landing_legs.append(_strut_between(top, bot))

    target_mass = float(platform.get("total_takeoff_mass_kg", 1.50))
    lidar_mass = float(selected_lidar["mass_kg"])
    rgb_mass = float(selected_rgb["mass_kg"]) if args.rgb else 0.0
    gps_mass = 0.015 if args.gps else 0.0
    rotor_total_mass = 4 * 0.005
    imu_mass = 0.015
    base_mass = max(0.5, target_mass - lidar_mass - rgb_mass - gps_mass - rotor_total_mass - imu_mass)

    dim_x, dim_y, dim_z = [float(v) for v in platform["unfolded_dimensions_m"]]
    base_ixx = base_mass * (dim_y ** 2 + dim_z ** 2) / 12.0
    base_iyy = base_mass * (dim_x ** 2 + dim_z ** 2) / 12.0
    base_izz = base_mass * (dim_x ** 2 + dim_y ** 2) / 12.0

    lidar_xyz = selected_lidar["xyz"]
    lidar_rpy = selected_lidar["rpy"]
    rgb_xyz = selected_rgb["xyz"]
    rgb_rpy = selected_rgb["rpy"]
    gnss_primary = gnss["primary_antenna_base_xyz"]

    component_masses_and_positions = [
        (imu_mass, (0.0, 0.0, 0.01)),
        (rotor_total_mass, (0.0, 0.0, rotor_z)),
        (lidar_mass, tuple(lidar_xyz)),
    ]
    if args.gps:
        component_masses_and_positions.append((gps_mass, tuple(gnss_primary)))
    if args.rgb:
        component_masses_and_positions.append((rgb_mass, tuple(rgb_xyz)))
    base_center = [
        -sum(m * pos[axis] for m, pos in component_masses_and_positions) / base_mass
        for axis in range(3)
    ]
    base_center_pose = " ".join(f"{v:.6f}" for v in [*base_center, 0.0, 0.0, 0.0])

    lidar_samples = int(args.lidar_samples or selected_lidar["points_per_scan"])
    lidar_range_max = float(args.lidar_range_max or selected_lidar["range_max_m"])

    return dict(
        base_mass=f"{base_mass:.6f}",
        base_center_pose=base_center_pose,
        base_ixx=f"{base_ixx:.6f}",
        base_iyy=f"{base_iyy:.6f}",
        base_izz=f"{base_izz:.6f}",
        gps=args.gps,
        lidar=args.lidar,
        rgb=args.rgb,
        gnss_primary_pose=" ".join(f"{v:.6f}" for v in [*gnss_primary, 0.0, 0.0, 0.0]),
        lidar_mass=f"{lidar_mass:.6f}",
        lidar_ixx=f"{lidar_mass * (0.065**2 + 0.060**2) / 12:.6f}",
        lidar_iyy=f"{lidar_mass * (0.065**2 + 0.060**2) / 12:.6f}",
        lidar_izz=f"{lidar_mass * (0.065**2 + 0.065**2) / 12:.6f}",
        lidar_pose=" ".join(f"{v:.6f}" for v in [*lidar_xyz, *lidar_rpy]),
        lidar_rate_hz=f"{float(selected_lidar['update_rate_hz']):.1f}",
        lidar_range_min=f"{float(selected_lidar['range_min_m']):.2f}",
        lidar_range_max=f"{lidar_range_max:.2f}",
        lidar_range_noise=f"{float(selected_lidar['range_noise_stddev_m']):.4f}",
        lidar_multi_return="true" if selected_lidar.get("multi_return_en", False) else "false",
        lidar_samples=lidar_samples,
        lidar_csv_path=str(lidar_csv.resolve()),
        lidar_imu_rate_hz=f"{float(imu['update_rate_hz']):.1f}",
        lidar_imu_noise=f"{float(imu['gaussian_noise']):.6f}",
        rgb_mass=f"{rgb_mass:.6f}",
        rgb_pose=" ".join(f"{v:.6f}" for v in [*rgb_xyz, *rgb_rpy]),
        rgb_rate_hz=f"{float(args.rgb_rate_hz or selected_rgb['update_rate_hz']):.1f}",
        rgb_hfov_rad=f"{float(selected_rgb['horizontal_fov_rad']):.8f}",
        rgb_width=int(selected_rgb["width"]),
        rgb_height=int(selected_rgb["height"]),
        rgb_clip_near=f"{float(selected_rgb['clip_near_m']):.2f}",
        rgb_clip_far=f"{float(selected_rgb['clip_far_m']):.2f}",
        rotors=rotors,
        arm_struts=arm_struts,
        landing_legs=landing_legs,
        rotor_z=f"{rotor_z:.4f}",
        rotor_radius=f"{rotor_radius:.4f}",
        rotor_diameter=f"{rotor_radius * 2.0:.4f}",
        motor_constant="5.84000000e-06",
        mavlink_tcp_port=4560,
        mavlink_udp_port=14560,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        default="high_alt",
        help="Hardware profile: high_alt (M400 100 m survey) or low_alt (280 mm MID-360 low-alt coop)",
    )
    parser.add_argument("--output", required=True, type=Path, help="path for the rendered SDF")
    parser.add_argument("--gps", type=parse_bool, default=True)
    parser.add_argument("--lidar", type=parse_bool, default=True)
    parser.add_argument("--rgb", type=parse_bool, default=True)
    parser.add_argument("--lidar-installation", default=None, help="LiDAR installation from sensor_frames_<profile>.json")
    parser.add_argument("--rgb-installation", default=None, help="RGB installation from sensor_frames_<profile>.json")
    parser.add_argument("--lidar-samples", type=int, default=None, help="Override points_per_scan")
    parser.add_argument("--lidar-range-max", type=float, default=None, help="Override LiDAR max range (m)")
    parser.add_argument("--rgb-rate-hz", type=float, default=None, help="Override RGB camera update rate (Hz)")
    parser.add_argument("--skip-plugin-check", action="store_true", help="Skip plugin .so discovery (unit tests)")
    args = parser.parse_args()

    try:
        profile = normalize_profile(args.profile)
        model_dir, frames_path = resolve_profile_paths(profile)
        frames = load_sensor_frames(frames_path)
        selected_lidar = lidar_profile(frames, args.lidar_installation)
        selected_rgb = rgb_profile(frames, args.rgb_installation)

        lidar_csv = model_dir / "lidar" / selected_lidar["pattern_csv"]
        require_sensor_assets(args, lidar_csv)

        env = Environment(
            loader=FileSystemLoader(str(model_dir)),
            undefined=StrictUndefined,
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=True,
        )
        template = env.get_template("callis.sdf.jinja")

        if profile == "high_alt":
            context = build_high_alt_context(args, frames, selected_lidar, selected_rgb, lidar_csv)
        else:
            context = build_low_alt_context(args, frames, selected_lidar, selected_rgb, lidar_csv)

        rendered = template.render(**context)
        ET.fromstring(rendered)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    except (OSError, ValueError, KeyError, ET.ParseError, TemplateError, RuntimeError) as error:
        print(f"render_callis_sdf.py: error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
