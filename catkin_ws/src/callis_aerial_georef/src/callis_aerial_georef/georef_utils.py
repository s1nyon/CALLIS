"""Shared SO(3) math, sensor measurement dataclasses, and LiDAR georeferencing utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

GRAVITY_ENU = np.array([0.0, 0.0, -9.80665], dtype=np.float64)


def skew(v: np.ndarray) -> np.ndarray:
    """Return 3x3 skew-symmetric matrix [v]_x."""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )


def exp_so3(phi: np.ndarray) -> np.ndarray:
    """Rodrigues exponential map so(3) -> SO(3)."""
    phi = np.asarray(phi, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(phi))
    K = skew(phi)
    if theta < 1e-8:
        return np.eye(3, dtype=np.float64) + K + 0.5 * (K @ K)
    return (
        np.eye(3, dtype=np.float64)
        + (math.sin(theta) / theta) * K
        + ((1.0 - math.cos(theta)) / (theta * theta)) * (K @ K)
    )


def log_so3(R: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> so(3)."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    cos_theta = 0.5 * (float(np.trace(R)) - 1.0)
    cos_theta = min(1.0, max(-1.0, cos_theta))
    theta = math.acos(cos_theta)
    if theta < 1e-7:
        return 0.5 * np.array(
            [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
            dtype=np.float64,
        )
    if abs(math.pi - theta) < 1e-4:
        # Near pi: extract rotation axis from diagonal of (R + I)/2
        diag = np.maximum(0.0, 0.5 * (np.diag(R) + 1.0))
        axis = np.sqrt(diag)
        if R[2, 1] - R[1, 2] < 0.0:
            axis[0] = -axis[0]
        if R[0, 2] - R[2, 0] < 0.0:
            axis[1] = -axis[1]
        if R[1, 0] - R[0, 1] < 0.0:
            axis[2] = -axis[2]
        n = float(np.linalg.norm(axis))
        if n > 1e-12:
            axis /= n
        return theta * axis
    scale = theta / (2.0 * math.sin(theta))
    return scale * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float64,
    )


def wrap_angle(angle_rad: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return float((angle_rad + math.pi) % (2.0 * math.pi) - math.pi)


def quat_to_rot(q_xyzw: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [x, y, z, w] to 3x3 rotation matrix R (body->world)."""
    q = np.asarray(q_xyzw, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [x, y, z, w] with w >= 0."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    q /= n
    if q[3] < 0.0:
        q = -q
    return q


def rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """ZYX Euler (roll, pitch, yaw) -> 3x3 rotation matrix."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def rot_to_rpy(R: np.ndarray) -> Tuple[float, float, float]:
    """3x3 rotation matrix -> ZYX Euler (roll, pitch, yaw) in radians."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    sp = max(-1.0, min(1.0, -float(R[2, 0])))
    pitch = math.asin(sp)
    roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return roll, pitch, yaw


def yaw_from_rot(R: np.ndarray) -> float:
    """Extract ENU yaw (heading around +Z) from rotation matrix."""
    return math.atan2(float(R[1, 0]), float(R[0, 0]))


@dataclass
class ImuMeasurement:
    stamp_s: float
    ang_vel: np.ndarray  # (3,) rad/s in body/IMU frame
    lin_acc: np.ndarray  # (3,) m/s^2 specific force in body/IMU frame
    quat_xyzw: Optional[np.ndarray] = None  # optional onboard AHRS attitude
    orient_std_rad: Optional[np.ndarray] = None  # (3,) roll/pitch/yaw std


@dataclass
class GnssMeasurement:
    stamp_s: float
    pos_enu: Optional[np.ndarray] = None  # (3,) primary antenna ENU position [m]
    pos_std: Optional[np.ndarray] = None  # (3,) std [m]
    vel_enu: Optional[np.ndarray] = None  # (3,) antenna ENU velocity [m/s]
    vel_std: Optional[np.ndarray] = None  # (3,) std [m/s]
    heading_rad: Optional[float] = None  # dual-antenna yaw in ENU [rad]
    heading_std_rad: float = math.radians(0.15)
    fix_status: int = 2  # 2=RTK_FIX, 1=RTK_FLOAT, 0=SPP, -1=OUTAGE


@dataclass
class PoseEstimate:
    stamp_s: float
    pos_enu: np.ndarray  # (3,) base_link ENU position [m]
    vel_enu: np.ndarray  # (3,) base_link ENU velocity [m/s]
    rot_eb: np.ndarray  # (3, 3) R_enu_base
    gyro_bias: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    accel_bias: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    pos_cov: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64) * 1e-2)
    rot_cov: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64) * 1e-4)
    gnss_rejected: bool = False
    refinement_applied: bool = False
    refinement_delta_z_m: float = 0.0
    refinement_delta_rp_deg: float = 0.0

    @property
    def quat_xyzw(self) -> np.ndarray:
        return rot_to_quat(self.rot_eb)


@dataclass
class GeorefConfig:
    t_base_lidar: np.ndarray = field(default_factory=lambda: np.array([0.02, 0.0, -0.18], dtype=np.float64))
    R_base_lidar: np.ndarray = field(default_factory=lambda: rpy_to_rot(0.0, math.pi / 2.0, 0.0))
    lever_arm_gnss: np.ndarray = field(default_factory=lambda: np.array([-0.18, 0.14, 0.15], dtype=np.float64))
    # IMU noise parameters (aligned with 3.3.3.2 L2 surveying-grade IMU)
    gyro_noise_std: float = 0.0025  # rad/s/sqrt(Hz)
    accel_noise_std: float = 0.05  # m/s^2/sqrt(Hz)
    gyro_bias_rw: float = 1e-4  # rad/s/sqrt(s)
    accel_bias_rw: float = 5e-3  # m/s^2/sqrt(s)
    # Measurement gating & fusion
    gnss_pos_gate_chi2: float = 16.27  # 3-DOF p=0.999
    gnss_vel_gate_chi2: float = 16.27
    gnss_hdg_gate_chi2: float = 10.83  # 1-DOF p=0.999
    use_imu_attitude_prior: bool = True
    imu_att_roll_pitch_std_rad: float = math.radians(0.08)
    imu_att_yaw_std_rad: float = math.radians(0.30)
    imu_att_update_interval_s: float = 0.05  # 20 Hz AHRS roll/pitch aiding
    # Scheme B local refinement parameters
    refine_voxel_m: float = 0.35
    refine_max_submap_points: int = 40000
    refine_correspondence_radius_m: float = 0.90
    refine_max_delta_z_m: float = 0.25
    refine_max_delta_rp_deg: float = 0.40
    refine_prior_weight_z: float = 40.0
    refine_prior_weight_rp: float = 4000.0
    refine_min_correspondences: int = 80
    # Scheme C fixed-lag factor graph parameters
    fg_window_size: int = 20
    fg_gnss_huber_m: float = 0.35
    fg_vel_huber_mps: float = 0.50
    fg_hdg_huber_rad: float = math.radians(0.6)
    fg_max_iters: int = 4

    @classmethod
    def from_sensor_frames(cls, path: Path) -> "GeorefConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        lidar = data["lidar"]
        gnss = data["gnss"]
        return cls(
            t_base_lidar=np.asarray(lidar["xyz"], dtype=np.float64),
            R_base_lidar=rpy_to_rot(*[float(v) for v in lidar["rpy"]]),
            lever_arm_gnss=np.asarray(gnss["primary_antenna_base_xyz"], dtype=np.float64),
        )


def project_scan_to_world(
    pts_lidar: np.ndarray,
    pose: PoseEstimate,
    cfg: GeorefConfig,
    min_range_m: float = 1.5,
    max_range_m: float = 255.0,
) -> np.ndarray:
    """Project LiDAR-frame points (N, 3) into ENU world frame using base_link pose."""
    if pts_lidar.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    ranges = np.linalg.norm(pts_lidar, axis=1)
    mask = (ranges >= min_range_m) & (ranges <= max_range_m)
    pts = pts_lidar[mask]
    if pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    pts_base = pts @ cfg.R_base_lidar.T + cfg.t_base_lidar
    return pts_base @ pose.rot_eb.T + pose.pos_enu


def voxel_downsample(xyz: np.ndarray, voxel_m: float) -> np.ndarray:
    """Fast grid-centroid / first-point voxel downsampling."""
    if xyz.shape[0] == 0 or voxel_m <= 0.0:
        return xyz
    keys = np.floor(xyz / voxel_m).astype(np.int64)
    _, unique_idx = np.unique(keys, axis=0, return_index=True)
    return xyz[np.sort(unique_idx)]
