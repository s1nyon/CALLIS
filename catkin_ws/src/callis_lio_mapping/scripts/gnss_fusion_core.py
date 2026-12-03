#!/usr/bin/env python3
"""Pure-NumPy/SciPy asynchronous LIO + GNSS pose-graph fusion core.

Maintains keyframe poses ``T_map_lidar`` in a level ENU ``callis_map`` frame
anchored at takeoff, aligns FAST-LIO's ``camera_init`` trajectory against local
GNSS ENU observations, and eliminates long-horizon XY/Z drift with a robust
keyframe pose-graph optimizer.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def lla_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> np.ndarray:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_lon = math.sin(lon)
    cos_lon = math.cos(lon)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    x = (n + alt_m) * cos_lat * cos_lon
    y = (n + alt_m) * cos_lat * sin_lon
    z = (n * (1.0 - WGS84_E2) + alt_m) * sin_lat
    return np.array([x, y, z], dtype=np.float64)


def lla_to_enu(
    lat_deg: float,
    lon_deg: float,
    alt_m: float,
    ref_lat_deg: float,
    ref_lon_deg: float,
    ref_alt_m: float,
) -> np.ndarray:
    p = lla_to_ecef(lat_deg, lon_deg, alt_m)
    p0 = lla_to_ecef(ref_lat_deg, ref_lon_deg, ref_alt_m)
    dp = p - p0
    lat0 = math.radians(ref_lat_deg)
    lon0 = math.radians(ref_lon_deg)
    sin_lat, cos_lat = math.sin(lat0), math.cos(lat0)
    sin_lon, cos_lon = math.sin(lon0), math.cos(lon0)
    rot = np.array(
        [
            [-sin_lon, cos_lon, 0.0],
            [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
            [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
        ],
        dtype=np.float64,
    )
    return rot @ dp


def quat_xyzw_to_rot(q_xyzw: Sequence[float]) -> np.ndarray:
    q = np.asarray(q_xyzw, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = q / norm
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rot_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    m = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if q[3] < 0.0:
        q = -q
    return q / n


def rot_z(yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def make_se3(rot: np.ndarray, pos: Sequence[float]) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    t[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    return t


def invert_se3(t: np.ndarray) -> np.ndarray:
    rot = t[:3, :3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot.T
    out[:3, 3] = -rot.T @ t[:3, 3]
    return out


def rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def fit_yaw_translation_2d(
    src_xyz: np.ndarray, dst_xyz: np.ndarray
) -> Tuple[float, np.ndarray, float]:
    """Fit a yaw-only 3D rigid transform (Rz(yaw), t) minimizing ||Rz*src + t - dst||."""
    src = np.asarray(src_xyz, dtype=np.float64)
    dst = np.asarray(dst_xyz, dtype=np.float64)
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    a = src[:, :2] - src_mean[:2]
    b = dst[:, :2] - dst_mean[:2]
    c = float(np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]))
    s = float(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]))
    yaw = math.atan2(s, c)
    rot = rot_z(yaw)
    trans = dst_mean - rot @ src_mean
    pred = (src @ rot.T) + trans
    rmse = float(np.sqrt(np.mean(np.sum((pred - dst) ** 2, axis=1))))
    return yaw, trans, rmse


@dataclass
class SyntheticGnssNoiseConfig:
    enabled: bool = False
    seed: int = 42
    xy_std_m: float = 1.2
    z_std_m: float = 2.0
    xy_rw_std_m_per_sqrt_s: float = 0.08
    z_rw_std_m_per_sqrt_s: float = 0.12
    max_rw_xy_m: float = 1.5
    max_rw_z_m: float = 2.5
    outlier_prob: float = 0.02
    outlier_std_m: float = 12.0


@dataclass
class Keyframe:
    kf_id: int
    stamp_ns: int
    t_lio: np.ndarray        # Raw FAST-LIO T_camera_init_lidar (4x4)
    t_level: np.ndarray      # Leveled T_level_lidar = T_base_lidar @ t_lio (4x4)
    p_map: np.ndarray        # Optimized position in callis_map (3,)
    q_map: np.ndarray        # Optimized xyzw quaternion of T_map_lidar (4,)
    gnss_enu: Optional[np.ndarray] = None  # Matched GNSS ENU position (3,)
    gnss_sigma_xy: float = 0.45
    gnss_sigma_z: float = 0.70


class LioGnssPoseGraph:
    """Asynchronous LIO + GNSS 3D translation & heading pose-graph optimizer."""

    def __init__(
        self,
        t_base_lidar: Optional[np.ndarray] = None,
        map_frame: str = "callis_map",
        keyframe_dist_m: float = 1.8,
        keyframe_time_s: float = 1.0,
        min_align_baseline_m: float = 5.0,
        min_align_pairs: int = 6,
        max_gnss_gap_s: float = 0.6,
        odom_sigma_xy_m: float = 0.08,
        odom_sigma_z_m: float = 0.08,
        odom_sigma_yaw_rad: float = 0.01,
        gnss_sigma_xy_m: float = 0.35,
        gnss_sigma_z_m: float = 0.45,
        gnss_huber_m: float = 2.5,
        gnss_hard_gate_m: float = 12.0,
        synthetic_noise: Optional[SyntheticGnssNoiseConfig] = None,
    ) -> None:
        self.t_base_lidar = (
            np.eye(4, dtype=np.float64)
            if t_base_lidar is None
            else np.asarray(t_base_lidar, dtype=np.float64).copy()
        )
        self.map_frame = str(map_frame)
        self.keyframe_dist_m = float(keyframe_dist_m)
        self.keyframe_time_s = float(keyframe_time_s)
        self.min_align_baseline_m = float(min_align_baseline_m)
        self.min_align_pairs = int(min_align_pairs)
        self.max_gnss_gap_ns = int(float(max_gnss_gap_s) * 1e9)
        self.odom_sigma_xy_m = float(odom_sigma_xy_m)
        self.odom_sigma_z_m = float(odom_sigma_z_m)
        self.odom_sigma_yaw_rad = float(odom_sigma_yaw_rad)
        self.gnss_sigma_xy_m = float(gnss_sigma_xy_m)
        self.gnss_sigma_z_m = float(gnss_sigma_z_m)
        self.gnss_huber_m = float(gnss_huber_m)
        self.gnss_hard_gate_m = float(gnss_hard_gate_m)

        self.noise_cfg = synthetic_noise or SyntheticGnssNoiseConfig(enabled=False)
        self._rng = np.random.default_rng(self.noise_cfg.seed)
        self._rw_bias = np.zeros(3, dtype=np.float64)
        self._last_noise_stamp_ns: Optional[int] = None

        self.anchor_lla: Optional[Tuple[float, float, float]] = None
        self.gnss_buffer: List[Tuple[int, np.ndarray, float, float]] = []
        self.keyframes: List[Keyframe] = []
        self.keyframe_version: int = 0

        self.aligned: bool = False
        self.alignment_yaw_rad: float = 0.0
        self.alignment_trans: np.ndarray = np.zeros(3, dtype=np.float64)
        self.alignment_rmse_m: float = 0.0

        self.lio_received: int = 0
        self.gnss_received: int = 0
        self.gnss_rejected: int = 0
        self.last_opt: Dict[str, Any] = {}
        self.lio_degraded: bool = False
        self.lio_degraded_reason: Optional[str] = None
        self._last_lio_pose: Optional[Tuple[int, np.ndarray]] = None

    def add_gnss_lla(
        self,
        stamp_ns: int,
        lat_deg: float,
        lon_deg: float,
        alt_m: float,
        sigma_xy_m: Optional[float] = None,
        sigma_z_m: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        if not (math.isfinite(lat_deg) and math.isfinite(lon_deg) and math.isfinite(alt_m)):
            self.gnss_rejected += 1
            return None
        if self.anchor_lla is None:
            self.anchor_lla = (float(lat_deg), float(lon_deg), float(alt_m))
        enu = lla_to_enu(
            lat_deg,
            lon_deg,
            alt_m,
            self.anchor_lla[0],
            self.anchor_lla[1],
            self.anchor_lla[2],
        )
        return self.add_gnss_enu(
            stamp_ns,
            enu,
            sigma_xy_m=sigma_xy_m,
            sigma_z_m=sigma_z_m,
        )

    def add_gnss_enu(
        self,
        stamp_ns: int,
        enu_xyz: Sequence[float],
        sigma_xy_m: Optional[float] = None,
        sigma_z_m: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        enu = np.asarray(enu_xyz, dtype=np.float64).reshape(3).copy()
        if not np.all(np.isfinite(enu)):
            self.gnss_rejected += 1
            return None
        if self.noise_cfg.enabled:
            enu = self._apply_synthetic_noise(stamp_ns, enu)
        s_xy = float(sigma_xy_m) if sigma_xy_m is not None else self.gnss_sigma_xy_m
        s_z = float(sigma_z_m) if sigma_z_m is not None else self.gnss_sigma_z_m
        self.gnss_received += 1
        self.gnss_buffer.append((int(stamp_ns), enu, max(0.05, s_xy), max(0.05, s_z)))
        if len(self.gnss_buffer) > 4000:
            self.gnss_buffer = self.gnss_buffer[-2000:]
        return enu

    def _apply_synthetic_noise(self, stamp_ns: int, enu: np.ndarray) -> np.ndarray:
        if self._last_noise_stamp_ns is not None and stamp_ns > self._last_noise_stamp_ns:
            dt = min(5.0, (stamp_ns - self._last_noise_stamp_ns) * 1e-9)
            sq = math.sqrt(max(dt, 0.0))
            self._rw_bias[0] += float(self._rng.normal(0.0, self.noise_cfg.xy_rw_std_m_per_sqrt_s * sq))
            self._rw_bias[1] += float(self._rng.normal(0.0, self.noise_cfg.xy_rw_std_m_per_sqrt_s * sq))
            self._rw_bias[2] += float(self._rng.normal(0.0, self.noise_cfg.z_rw_std_m_per_sqrt_s * sq))
            self._rw_bias[0] = float(np.clip(self._rw_bias[0], -self.noise_cfg.max_rw_xy_m, self.noise_cfg.max_rw_xy_m))
            self._rw_bias[1] = float(np.clip(self._rw_bias[1], -self.noise_cfg.max_rw_xy_m, self.noise_cfg.max_rw_xy_m))
            self._rw_bias[2] = float(np.clip(self._rw_bias[2], -self.noise_cfg.max_rw_z_m, self.noise_cfg.max_rw_z_m))
        self._last_noise_stamp_ns = int(stamp_ns)
        noisy = enu + self._rw_bias + np.array(
            [
                self._rng.normal(0.0, self.noise_cfg.xy_std_m),
                self._rng.normal(0.0, self.noise_cfg.xy_std_m),
                self._rng.normal(0.0, self.noise_cfg.z_std_m),
            ],
            dtype=np.float64,
        )
        if self._rng.random() < self.noise_cfg.outlier_prob:
            noisy += self._rng.normal(0.0, self.noise_cfg.outlier_std_m, size=3)
        return noisy

    def _lookup_gnss(self, stamp_ns: int) -> Optional[Tuple[np.ndarray, float, float]]:
        if not self.gnss_buffer:
            return None
        stamps = [item[0] for item in self.gnss_buffer]
        idx = int(np.searchsorted(stamps, stamp_ns))
        if idx == 0:
            dt = abs(stamps[0] - stamp_ns)
            if dt <= self.max_gnss_gap_ns:
                _, enu, sx, sz = self.gnss_buffer[0]
                return enu.copy(), sx, sz
            return None
        if idx >= len(stamps):
            dt = abs(stamp_ns - stamps[-1])
            if dt <= self.max_gnss_gap_ns:
                _, enu, sx, sz = self.gnss_buffer[-1]
                return enu.copy(), sx, sz
            return None
        t0, p0, sx0, sz0 = self.gnss_buffer[idx - 1]
        t1, p1, sx1, sz1 = self.gnss_buffer[idx]
        if (stamp_ns - t0) > self.max_gnss_gap_ns or (t1 - stamp_ns) > self.max_gnss_gap_ns:
            return None
        denom = max(t1 - t0, 1)
        alpha = float(stamp_ns - t0) / float(denom)
        return (1.0 - alpha) * p0 + alpha * p1, max(sx0, sx1), max(sz0, sz1)

    def _level_pose(self, t_lio: np.ndarray) -> np.ndarray:
        return self.t_base_lidar @ t_lio

    def _apply_initial_transform(self, t_level: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rot = rot_z(self.alignment_yaw_rad)
        p_map = rot @ t_level[:3, 3] + self.alignment_trans
        r_map = rot @ t_level[:3, :3]
        return p_map, rot_to_quat_xyzw(r_map)

    def _check_lio_degeneracy(self, stamp_ns: int, p_level: np.ndarray) -> bool:
        if not np.all(np.isfinite(p_level)):
            self.lio_degraded = True
            self.lio_degraded_reason = "non_finite_lio_pose"
            return True
        if abs(float(p_level[2])) > 200.0 or float(np.linalg.norm(p_level[:2])) > 2000.0:
            self.lio_degraded = True
            self.lio_degraded_reason = f"out_of_bounds_lio_pose({p_level[0]:.1f},{p_level[1]:.1f},{p_level[2]:.1f})"
            return True
        if self._last_lio_pose is not None:
            prev_t, prev_p = self._last_lio_pose
            dt = (stamp_ns - prev_t) * 1e-9
            if dt > 1e-4:
                step = float(np.linalg.norm(p_level - prev_p))
                if step > max(3.5, 25.0 * dt):
                    self.lio_degraded = True
                    self.lio_degraded_reason = f"lio_jump({step:.2f}m_in_{dt:.2f}s)"
                    return True
        self.lio_degraded = False
        self.lio_degraded_reason = None
        return False

    def add_lio_odom(
        self,
        stamp_ns: int,
        p_lio: Sequence[float],
        q_lio_xyzw: Sequence[float],
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Ingest raw FAST-LIO /Odometry and return fused (p_map, q_map, optimized)."""
        self.lio_received += 1
        t_lio = make_se3(quat_xyzw_to_rot(q_lio_xyzw), p_lio)
        t_level = self._level_pose(t_lio)
        p_level = t_level[:3, 3]
        if self._check_lio_degeneracy(stamp_ns, p_level):
            p_cur, q_cur = self._predict_current_pose(t_lio, t_level)
            return p_cur, q_cur, False
        self._last_lio_pose = (int(stamp_ns), p_level.copy())

        need_kf = False
        if not self.keyframes:
            need_kf = True
        else:
            last = self.keyframes[-1]
            dist = float(np.linalg.norm(t_level[:3, 3] - last.t_level[:3, 3]))
            dt_s = (stamp_ns - last.stamp_ns) * 1e-9
            if dist >= self.keyframe_dist_m or dt_s >= self.keyframe_time_s:
                need_kf = True

        optimized = False
        if need_kf:
            p_pred, q_pred = self._predict_current_pose(t_lio, t_level)
            gnss_match = self._lookup_gnss(stamp_ns)
            gnss_enu = None
            sx, sz = self.gnss_sigma_xy_m, self.gnss_sigma_z_m
            if gnss_match is not None:
                cand_enu, sx, sz = gnss_match
                if self.aligned:
                    err = float(np.linalg.norm(cand_enu - p_pred))
                    if err > self.gnss_hard_gate_m:
                        self.gnss_rejected += 1
                    else:
                        gnss_enu = cand_enu
                else:
                    gnss_enu = cand_enu

            kf = Keyframe(
                kf_id=len(self.keyframes),
                stamp_ns=int(stamp_ns),
                t_lio=t_lio,
                t_level=t_level,
                p_map=p_pred,
                q_map=q_pred,
                gnss_enu=gnss_enu,
                gnss_sigma_xy=sx,
                gnss_sigma_z=sz,
            )
            self.keyframes.append(kf)

            if not self.aligned:
                self._try_initial_alignment()
            if self.aligned:
                self.optimize()
                optimized = True

        p_out, q_out = self._predict_current_pose(t_lio, t_level)
        return p_out, q_out, optimized

    def _predict_current_pose(
        self, t_lio: np.ndarray, t_level: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not self.keyframes:
            return self._apply_initial_transform(t_level)
        last = self.keyframes[-1]
        t_map_last = make_se3(quat_xyzw_to_rot(last.q_map), last.p_map)
        t_delta = invert_se3(last.t_lio) @ t_lio
        t_map_cur = t_map_last @ t_delta
        return t_map_cur[:3, 3].copy(), rot_to_quat_xyzw(t_map_cur[:3, :3])

    def _try_initial_alignment(self) -> bool:
        pairs = [kf for kf in self.keyframes if kf.gnss_enu is not None]
        if len(pairs) < self.min_align_pairs:
            return False
        gnss_pts = np.asarray([kf.gnss_enu for kf in pairs], dtype=np.float64)
        lio_pts = np.asarray([kf.t_level[:3, 3] for kf in pairs], dtype=np.float64)
        diffs = gnss_pts[:, :2] - gnss_pts[0, :2]
        baseline = float(np.max(np.linalg.norm(diffs, axis=1)))
        if baseline < self.min_align_baseline_m:
            return False

        # Reject gross single-point GNSS outliers before yaw fit using median-offset check
        yaw, trans, rmse = fit_yaw_translation_2d(lio_pts, gnss_pts)
        pred = (lio_pts @ rot_z(yaw).T) + trans
        res = np.linalg.norm(pred - gnss_pts, axis=1)
        inliers = res <= max(3.5, 2.5 * float(np.median(res)))
        if int(np.sum(inliers)) >= self.min_align_pairs:
            yaw, trans, rmse = fit_yaw_translation_2d(lio_pts[inliers], gnss_pts[inliers])

        self.alignment_yaw_rad = float(yaw)
        self.alignment_trans = trans
        self.alignment_rmse_m = float(rmse)
        self.aligned = True
        for kf in self.keyframes:
            kf.p_map, kf.q_map = self._apply_initial_transform(kf.t_level)
        return True

    def optimize(self, max_iters: int = 8) -> Dict[str, Any]:
        """Optimize keyframe positions (x, y, z) and yaw corrections with IRLS Huber loss."""
        t0 = time.perf_counter()
        n = len(self.keyframes)
        if n < 2:
            return {"converged": True, "iterations": 0, "solve_ms": 0.0}

        # State vector per keyframe: [x, y, z, dyaw] where dyaw is yaw correction
        # applied on top of initial leveled+aligned rotation.
        state = np.zeros((n, 4), dtype=np.float64)
        base_rots: List[np.ndarray] = []
        r_align = rot_z(self.alignment_yaw_rad)
        for i, kf in enumerate(self.keyframes):
            state[i, :3] = kf.p_map
            r0 = r_align @ kf.t_level[:3, :3]
            base_rots.append(r0)
            r_cur = quat_xyzw_to_rot(kf.q_map)
            r_diff = r_cur @ r0.T
            state[i, 3] = math.atan2(r_diff[1, 0], r_diff[0, 0])

        # Precompute relative odometry measurements in leveled+aligned frame
        rel_dp = []
        rel_dyaw = []
        for i in range(n - 1):
            p0 = self.keyframes[i].t_level[:3, 3]
            p1 = self.keyframes[i + 1].t_level[:3, 3]
            # Delta expressed in keyframe i's base horizontal heading frame
            dp_world0 = r_align @ (p1 - p0)
            rel_dp.append(dp_world0)
            rel_dyaw.append(0.0)

        w_odom_xy = 1.0 / (self.odom_sigma_xy_m ** 2)
        w_odom_z = 1.0 / (self.odom_sigma_z_m ** 2)
        w_odom_yaw = 1.0 / (self.odom_sigma_yaw_rad ** 2)
        w_yaw_prior = 1.0 / (0.35 ** 2)

        def eval_cost(st: np.ndarray) -> Tuple[float, float, int]:
            cost = 0.0
            for i in range(n - 1):
                c, s = math.cos(st[i, 3]), math.sin(st[i, 3])
                dp = rel_dp[i]
                pred_dx = c * dp[0] - s * dp[1]
                pred_dy = s * dp[0] + c * dp[1]
                rx = (st[i + 1, 0] - st[i, 0]) - pred_dx
                ry = (st[i + 1, 1] - st[i, 1]) - pred_dy
                rz = (st[i + 1, 2] - st[i, 2]) - dp[2]
                ryaw = wrap_angle((st[i + 1, 3] - st[i, 3]) - rel_dyaw[i])
                cost += 0.5 * (w_odom_xy * (rx * rx + ry * ry) + w_odom_z * rz * rz + w_odom_yaw * ryaw * ryaw)
            gnss_sq = 0.0
            gnss_n = 0
            for i, kf in enumerate(self.keyframes):
                if kf.gnss_enu is None:
                    continue
                err = st[i, :3] - kf.gnss_enu
                gnss_sq += float(np.dot(err, err))
                gnss_n += 1
                dist = float(np.linalg.norm(err))
                w_scale = 1.0 if dist <= self.gnss_huber_m else (self.gnss_huber_m / max(dist, 1e-6))
                w_xy = w_scale / (kf.gnss_sigma_xy ** 2)
                w_z = w_scale / (kf.gnss_sigma_z ** 2)
                cost += 0.5 * (w_xy * (err[0] ** 2 + err[1] ** 2) + w_z * (err[2] ** 2))
            return cost, math.sqrt(gnss_sq / max(gnss_n, 1)) if gnss_n else 0.0, gnss_n

        initial_cost, _, _ = eval_cost(state)
        dim = 4 * n
        iters_done = 0
        converged = False

        for it in range(max_iters):
            iters_done = it + 1
            h = np.zeros((dim, dim), dtype=np.float64)
            b = np.zeros(dim, dtype=np.float64)

            # Weak prior on first keyframe yaw to prevent gauge freedom if GNSS is collinear
            h[3, 3] += w_yaw_prior
            b[3] -= w_yaw_prior * state[0, 3]

            # Odometry factors
            for i in range(n - 1):
                c, s = math.cos(state[i, 3]), math.sin(state[i, 3])
                dp = rel_dp[i]
                pred_dx = c * dp[0] - s * dp[1]
                pred_dy = s * dp[0] + c * dp[1]
                d_pred_dx_dyaw = -s * dp[0] - c * dp[1]
                d_pred_dy_dyaw = c * dp[0] - s * dp[1]

                r = np.array(
                    [
                        (state[i + 1, 0] - state[i, 0]) - pred_dx,
                        (state[i + 1, 1] - state[i, 1]) - pred_dy,
                        (state[i + 1, 2] - state[i, 2]) - dp[2],
                        wrap_angle((state[i + 1, 3] - state[i, 3]) - rel_dyaw[i]),
                    ],
                    dtype=np.float64,
                )
                j_i = np.array(
                    [
                        [-1.0, 0.0, 0.0, -d_pred_dx_dyaw],
                        [0.0, -1.0, 0.0, -d_pred_dy_dyaw],
                        [0.0, 0.0, -1.0, 0.0],
                        [0.0, 0.0, 0.0, -1.0],
                    ],
                    dtype=np.float64,
                )
                j_j = np.eye(4, dtype=np.float64)
                w = np.array([w_odom_xy, w_odom_xy, w_odom_z, w_odom_yaw], dtype=np.float64)
                wi = w[:, None]
                idx_i = slice(4 * i, 4 * i + 4)
                idx_j = slice(4 * (i + 1), 4 * (i + 1) + 4)
                h[idx_i, idx_i] += j_i.T @ (wi * j_i)
                h[idx_i, idx_j] += j_i.T @ (wi * j_j)
                h[idx_j, idx_i] += j_j.T @ (wi * j_i)
                h[idx_j, idx_j] += j_j.T @ (wi * j_j)
                b[idx_i] -= j_i.T @ (w * r)
                b[idx_j] -= j_j.T @ (w * r)

            # Robust GNSS position factors
            for i, kf in enumerate(self.keyframes):
                if kf.gnss_enu is None:
                    continue
                err = state[i, :3] - kf.gnss_enu
                dist = float(np.linalg.norm(err))
                if dist > self.gnss_hard_gate_m:
                    continue
                w_scale = 1.0 if dist <= self.gnss_huber_m else (self.gnss_huber_m / max(dist, 1e-6))
                w_xy = w_scale / (kf.gnss_sigma_xy ** 2)
                w_z = w_scale / (kf.gnss_sigma_z ** 2)
                idx = 4 * i
                h[idx, idx] += w_xy
                h[idx + 1, idx + 1] += w_xy
                h[idx + 2, idx + 2] += w_z
                b[idx] -= w_xy * err[0]
                b[idx + 1] -= w_xy * err[1]
                b[idx + 2] -= w_z * err[2]

            # Damping (Levenberg-Marquardt regularization)
            h[np.arange(dim), np.arange(dim)] += 1e-4
            try:
                dx = np.linalg.solve(h, b)
            except np.linalg.LinAlgError:
                break
            state += dx.reshape(n, 4)
            state[:, 3] = np.array([wrap_angle(a) for a in state[:, 3]], dtype=np.float64)
            if float(np.max(np.abs(dx))) < 1e-4:
                converged = True
                break

        for i, kf in enumerate(self.keyframes):
            kf.p_map = state[i, :3].copy()
            r_opt = rot_z(float(state[i, 3])) @ base_rots[i]
            kf.q_map = rot_to_quat_xyzw(r_opt)

        self.keyframe_version += 1
        final_cost, gnss_rmse, gnss_n = eval_cost(state)
        solve_ms = (time.perf_counter() - t0) * 1000.0
        self.last_opt = {
            "converged": bool(converged or iters_done > 0),
            "initial_cost": float(initial_cost),
            "final_cost": float(final_cost),
            "gnss_count": int(gnss_n),
            "gnss_rmse_m": float(gnss_rmse),
            "iterations": int(iters_done),
            "solve_ms": float(solve_ms),
        }
        return self.last_opt

    def keyframe_poses_payload(self) -> Dict[str, Any]:
        return {
            "aligned": bool(self.aligned),
            "version": int(self.keyframe_version),
            "map_frame": self.map_frame,
            "frames": [
                {
                    "kf_id": int(kf.kf_id),
                    "stamp_ns": int(kf.stamp_ns),
                    "p_map": [float(v) for v in kf.p_map],
                    "q_map": [float(v) for v in kf.q_map],
                }
                for kf in self.keyframes
            ],
        }

    def stats_dict(self) -> Dict[str, Any]:
        start_end_horiz = 0.0
        start_end_z = 0.0
        if len(self.keyframes) >= 2:
            dp = self.keyframes[-1].p_map - self.keyframes[0].p_map
            start_end_horiz = float(math.hypot(dp[0], dp[1]))
            start_end_z = float(abs(dp[2]))
        return {
            "aligned": bool(self.aligned),
            "alignment_rmse_m": round(float(self.alignment_rmse_m), 4),
            "alignment_yaw_deg": round(math.degrees(self.alignment_yaw_rad), 3),
            "anchor_initialized": self.anchor_lla is not None,
            "anchor_lla": list(self.anchor_lla) if self.anchor_lla is not None else None,
            "gnss_keyframe_count": int(sum(1 for kf in self.keyframes if kf.gnss_enu is not None)),
            "gnss_received": int(self.gnss_received),
            "gnss_rejected": int(self.gnss_rejected),
            "keyframe_count": int(len(self.keyframes)),
            "keyframe_version": int(self.keyframe_version),
            "last_opt": dict(self.last_opt),
            "lio_received": int(self.lio_received),
            "lio_degraded": bool(self.lio_degraded),
            "lio_degraded_reason": self.lio_degraded_reason,
            "start_end_horiz_m": round(start_end_horiz, 4),
            "start_end_z_m": round(start_end_z, 4),
            "synthetic_noise_enabled": bool(self.noise_cfg.enabled),
        }
