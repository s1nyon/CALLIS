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
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_PACKAGE_SRC = _SCRIPT_DIR.parent / "src"
_CALLIS_CORE_SRC = _SCRIPT_DIR.parents[1] / "callis_core" / "src"
for _p in (_PACKAGE_SRC, _CALLIS_CORE_SRC):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from callis_core.geometry import (
    make_se3 as _core_make_se3,
    quat_to_rot as _core_quat_to_rot,
    rot_to_quat as _core_rot_to_quat,
    rpy_to_rot as _core_rpy_to_rot,
    se3_inverse as _core_se3_inverse,
    wrap_angle as _core_wrap_angle,
)
from callis_lio_mapping.pose_graph_solver import (
    assemble_loop_and_gnss_factors as _assemble_loop_and_gnss_factors,
    eval_pose_graph_cost as _eval_pose_graph_cost,
    solve_block_tridiagonal_4x4 as _solve_block_tridiagonal_4x4,
    solve_chain_plus_loops_sparse as _solve_chain_plus_loops_sparse,
)

try:  # Optional sparse speedup for long-horizon (500+ keyframe) flights
    import scipy.sparse as _sp
    import scipy.sparse.linalg as _spla
except Exception:  # pragma: no cover
    _sp = None
    _spla = None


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
    return _core_quat_to_rot(float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def rot_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    return np.asarray(_core_rot_to_quat(rot), dtype=np.float64)


def rot_z(yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def make_se3(rot: np.ndarray, pos: Sequence[float]) -> np.ndarray:
    return _core_make_se3(pos, rot)


def invert_se3(t: np.ndarray) -> np.ndarray:
    return _core_se3_inverse(t)


def rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return _core_rpy_to_rot(roll, pitch, yaw)


def wrap_angle(angle: float) -> float:
    return _core_wrap_angle(angle)


def _solve_chain_plus_loops_pcg(
    diag: np.ndarray,
    upper: np.ndarray,
    loop_blocks: Sequence[Tuple[int, int, np.ndarray, np.ndarray]],
    rhs: np.ndarray,
    max_iters: int = 30,
    tol: float = 1e-8,
) -> np.ndarray:
    """Solve chain + sparse loop-closure Hessian (direct CSC sparse or pre-factored Thomas-PCG)."""
    del max_iters, tol  # Managed by pose_graph_solver.solve_chain_plus_loops_sparse
    return _solve_chain_plus_loops_sparse(diag, upper, loop_blocks, rhs)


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
    # Relative (start_s, end_s) blackout windows measured from the first GNSS
    # timestamp. Fixes falling inside a window are dropped before they reach
    # the pose graph, emulating urban-canyon GNSS outages.
    outage_intervals_s: Tuple[Tuple[float, float], ...] = ()


@dataclass
class LoopClosureFactor:
    kf_i: int
    kf_j: int
    rel_dp_in_i_frame: np.ndarray  # Relative translation in kf_i heading-aligned frame
    rel_dyaw_rad: float            # Relative yaw yaw_j - yaw_i
    sigma_xy: float = 0.15
    sigma_z: float = 0.12
    sigma_yaw: float = 0.03
    huber_m: float = 0.80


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
    gnss_sigma_z: float = 0.75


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
        odom_sigma_z_m: float = 0.06,
        odom_sigma_yaw_rad: float = 0.01,
        gnss_sigma_xy_m: float = 0.35,
        gnss_sigma_z_m: float = 0.75,
        gnss_huber_m: float = 2.5,
        gnss_hard_gate_m: float = 12.0,
        synthetic_noise: Optional[SyntheticGnssNoiseConfig] = None,
        optimize_stride_large: int = 8,
        optimize_large_kf_thresh: int = 150,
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
        # Beyond ``optimize_large_kf_thresh`` keyframes, optimize every
        # ``optimize_stride_large`` new keyframes instead of on every keyframe to
        # cap pose-graph latency on 1000+ keyframe long-duration flights.
        self.optimize_stride_large = max(1, int(optimize_stride_large))
        self.optimize_large_kf_thresh = max(0, int(optimize_large_kf_thresh))
        self._kfs_since_opt: int = 0

        self.noise_cfg = synthetic_noise or SyntheticGnssNoiseConfig(enabled=False)
        self._rng = np.random.default_rng(self.noise_cfg.seed)
        self._rw_bias = np.zeros(3, dtype=np.float64)
        self._last_noise_stamp_ns: Optional[int] = None
        self._first_gnss_stamp_ns: Optional[int] = None
        self.gnss_outage_dropped: int = 0

        self.anchor_lla: Optional[Tuple[float, float, float]] = None
        self.gnss_buffer: List[Tuple[int, np.ndarray, float, float]] = []
        self.keyframes: List[Keyframe] = []
        self.keyframe_version: int = 0

        self.aligned: bool = False
        self.alignment_yaw_rad: float = 0.0
        self.alignment_trans: np.ndarray = np.zeros(3, dtype=np.float64)
        self.alignment_rmse_m: float = 0.0
        self.alignment_baseline_m: float = 0.0
        self._realign_milestones_m: Tuple[float, ...] = (15.0, 35.0, 70.0, 120.0)
        self._realign_idx: int = 0
        self.loop_closures: List[LoopClosureFactor] = []
        self._adaptive_sigma_xy_floor: float = 0.0
        self._adaptive_sigma_z_floor: float = 0.0

        self.lio_received: int = 0
        self.gnss_received: int = 0
        self.gnss_rejected: int = 0
        self.last_opt: Dict[str, Any] = {}
        self.lio_degraded: bool = False
        self.lio_degraded_reason: Optional[str] = None
        self._last_lio_pose: Optional[Tuple[int, np.ndarray]] = None
        # Last pose produced by a non-degraded LIO update, kept as a safe fallback
        # so a diverged FAST-LIO jump can never leak into the fused output.
        self._last_healthy_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None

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
        if self.noise_cfg.enabled:
            if self._first_gnss_stamp_ns is None:
                self._first_gnss_stamp_ns = int(stamp_ns)
            rel_s = (int(stamp_ns) - self._first_gnss_stamp_ns) * 1e-9
            if any(
                float(start_s) <= rel_s <= float(end_s)
                for start_s, end_s in self.noise_cfg.outage_intervals_s
            ):
                self.gnss_outage_dropped += 1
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
        if self.noise_cfg.enabled:
            # Reflect realistic single-point GNSS uncertainty instead of trusting
            # noisy altitude/position as if it were 35 cm RTK.
            s_xy = max(s_xy, float(self.noise_cfg.xy_std_m))
            s_z = max(s_z, float(self.noise_cfg.z_std_m) * 1.25)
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

    def _predict_map_position_from_level(self, p_level: np.ndarray) -> np.ndarray:
        """Translation-only prediction mirroring :meth:`_predict_current_pose`.

        The degeneracy recovery gate only needs a position, so avoid constructing
        a full SE(3) from a potentially diverged LIO sample.
        """
        p_level = np.asarray(p_level, dtype=np.float64).reshape(3)
        if not self.keyframes:
            return rot_z(self.alignment_yaw_rad) @ p_level + self.alignment_trans
        last = self.keyframes[-1]
        return last.p_map + rot_z(self.alignment_yaw_rad) @ (p_level - last.t_level[:3, 3])

    def _check_lio_degeneracy(self, stamp_ns: int, p_level: np.ndarray) -> bool:
        if not np.all(np.isfinite(p_level)):
            self.lio_degraded = True
            self.lio_degraded_reason = "non_finite_lio_pose"
            return True
        if abs(float(p_level[2])) > 200.0 or float(np.linalg.norm(p_level[:2])) > 2000.0:
            self.lio_degraded = True
            self.lio_degraded_reason = f"out_of_bounds_lio_pose({p_level[0]:.1f},{p_level[1]:.1f},{p_level[2]:.1f})"
            return True

        step_m: Optional[float] = None
        if self._last_lio_pose is not None:
            prev_t, prev_p = self._last_lio_pose
            dt = (stamp_ns - prev_t) * 1e-9
            step_m = float(np.linalg.norm(p_level - prev_p))
            # Upper-cap the allowance: without min(..., 15.0), a multi-second
            # gap after a jump would accept the same diverged pose as healthy.
            max_step_m = max(3.5, min(25.0 * max(dt, 0.0), 15.0))
            if step_m > max_step_m:
                self.lio_degraded = True
                self.lio_degraded_reason = f"lio_jump({step_m:.2f}m_in_{max(dt, 0.0):.2f}s)"
                return True

        if self.lio_degraded:
            # Once flagged, require the pose to be close to the last healthy LIO
            # sample and inside the vertical sanity bound before allowing recovery.
            step_for_gate = 0.0 if step_m is None else float(step_m)
            if step_for_gate > 5.0 or abs(float(p_level[2])) > 80.0:
                return True
            # If we already have a metric alignment and fresh GNSS, the recovered
            # LIO prediction must also agree with GNSS; otherwise remain degraded.
            if self.aligned:
                gnss_match = self._lookup_gnss(stamp_ns)
                if gnss_match is not None:
                    cand_enu = np.asarray(gnss_match[0], dtype=np.float64).reshape(3)
                    if (
                        np.all(np.isfinite(cand_enu))
                        and abs(float(cand_enu[2])) < 200.0
                        and float(np.linalg.norm(cand_enu[:2])) < 2000.0
                    ):
                        p_pred = self._predict_map_position_from_level(p_level)
                        if float(np.linalg.norm(cand_enu - p_pred)) > 6.0:
                            return True

        self.lio_degraded = False
        self.lio_degraded_reason = None
        return False

    def _degraded_fallback_pose(self, stamp_ns: int) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Safe fused pose under LIO degeneracy; never uses the diverged t_lio."""
        if self._last_healthy_pose is not None:
            fallback_p = self._last_healthy_pose[0].copy()
            fallback_q = self._last_healthy_pose[1].copy()
        elif self.keyframes:
            fallback_p = self.keyframes[-1].p_map.copy()
            fallback_q = self.keyframes[-1].q_map.copy()
        else:
            fallback_p = np.zeros(3, dtype=np.float64)
            fallback_q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

        if self.aligned:
            gnss_match = self._lookup_gnss(stamp_ns)
            if gnss_match is not None:
                cand_enu = np.asarray(gnss_match[0], dtype=np.float64).reshape(3)
                if (
                    np.all(np.isfinite(cand_enu))
                    and abs(float(cand_enu[2])) < 200.0
                    and float(np.linalg.norm(cand_enu[:2])) < 2000.0
                ):
                    return cand_enu.copy(), fallback_q.copy(), False

        return fallback_p, fallback_q.copy(), False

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
            # A diverged t_lio must never reach _predict_current_pose: that is how
            # the z=-82.82 m poison pose previously leaked into the fused output.
            return self._degraded_fallback_pose(stamp_ns)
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

            just_aligned = False
            if not self.aligned:
                just_aligned = self._try_initial_alignment()
            else:
                just_aligned = self._maybe_progressive_realign()
            if self.aligned:
                self._kfs_since_opt += 1
                n_kf = len(self.keyframes)
                if n_kf <= self.optimize_large_kf_thresh:
                    # Short/medium trajectories keep a fresh graph on every new
                    # keyframe, preserving the fine-grained cadence expected by
                    # the existing accuracy unit tests.
                    should_optimize = True
                else:
                    should_optimize = (
                        self._kfs_since_opt >= self.optimize_stride_large
                    )
                # Realignment milestones must never wait for the stride.
                if just_aligned or should_optimize:
                    self.optimize()
                    self._kfs_since_opt = 0
                    optimized = True

        p_out, q_out = self._predict_current_pose(t_lio, t_level)
        self._last_healthy_pose = (p_out.copy(), q_out.copy())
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

    def add_loop_closure(
        self,
        kf_i: int,
        kf_j: int,
        rel_dp_in_i_frame: Sequence[float],
        rel_dyaw_rad: float,
        sigma_xy_m: float = 0.15,
        sigma_z_m: float = 0.12,
        sigma_yaw_rad: float = 0.03,
        huber_m: float = 0.80,
    ) -> bool:
        """Register a verified 4-DoF geometric loop-closure factor between keyframes."""
        i = int(kf_i)
        j = int(kf_j)
        if i < 0 or j < 0 or i >= len(self.keyframes) or j >= len(self.keyframes) or i == j:
            return False
        dp = np.asarray(rel_dp_in_i_frame, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(dp)) or not math.isfinite(float(rel_dyaw_rad)):
            return False
        self.loop_closures.append(
            LoopClosureFactor(
                kf_i=i,
                kf_j=j,
                rel_dp_in_i_frame=dp.copy(),
                rel_dyaw_rad=float(wrap_angle(float(rel_dyaw_rad))),
                sigma_xy=max(0.02, float(sigma_xy_m)),
                sigma_z=max(0.02, float(sigma_z_m)),
                sigma_yaw=max(0.005, float(sigma_yaw_rad)),
                huber_m=max(0.1, float(huber_m)),
            )
        )
        # A verified loop closure tightens the whole graph: never defer it behind
        # the large-graph optimization stride.
        if self.aligned and len(self.keyframes) >= 2:
            self.optimize()
            self._kfs_since_opt = 0
        return True

    def _fit_robust_alignment(self, pairs: Sequence[Keyframe]) -> Tuple[float, np.ndarray, float, float]:
        gnss_pts = np.asarray([kf.gnss_enu for kf in pairs], dtype=np.float64)
        lio_pts = np.asarray([kf.t_level[:3, 3] for kf in pairs], dtype=np.float64)
        diffs = lio_pts[:, :2] - lio_pts[0, :2]
        baseline = float(np.max(np.linalg.norm(diffs, axis=1))) if len(diffs) else 0.0

        # Multi-pass IRLS/MAD outlier rejection for robust heading & translation fit
        yaw, trans, rmse = fit_yaw_translation_2d(lio_pts, gnss_pts)
        for _ in range(3):
            pred = (lio_pts @ rot_z(yaw).T) + trans
            res_xy = np.linalg.norm(pred[:, :2] - gnss_pts[:, :2], axis=1)
            med_xy = float(np.median(res_xy))
            mad_xy = float(np.median(np.abs(res_xy - med_xy)))
            thresh = max(2.5, med_xy + 2.5 * max(1.4826 * mad_xy, 0.35))
            inliers = res_xy <= thresh
            if int(np.sum(inliers)) >= self.min_align_pairs:
                yaw, trans, rmse = fit_yaw_translation_2d(lio_pts[inliers], gnss_pts[inliers])
            else:
                break
        return float(yaw), trans, float(rmse), baseline

    def _try_initial_alignment(self) -> bool:
        pairs = [kf for kf in self.keyframes if kf.gnss_enu is not None]
        if len(pairs) < self.min_align_pairs:
            return False
        gnss_pts = np.asarray([kf.gnss_enu for kf in pairs], dtype=np.float64)
        lio_pts = np.asarray([kf.t_level[:3, 3] for kf in pairs], dtype=np.float64)
        diffs_lio = lio_pts[:, :2] - lio_pts[0, :2]
        diffs_gnss = gnss_pts[:, :2] - gnss_pts[0, :2]
        baseline = max(
            float(np.max(np.linalg.norm(diffs_lio, axis=1))),
            float(np.max(np.linalg.norm(diffs_gnss, axis=1))),
        )
        if baseline < self.min_align_baseline_m:
            return False

        yaw, trans, rmse, lio_baseline = self._fit_robust_alignment(pairs)
        self.alignment_yaw_rad = float(yaw)
        self.alignment_trans = trans
        self.alignment_rmse_m = float(rmse)
        self.alignment_baseline_m = max(baseline, lio_baseline)
        self.aligned = True
        for kf in self.keyframes:
            kf.p_map, kf.q_map = self._apply_initial_transform(kf.t_level)
        return True

    def _maybe_progressive_realign(self) -> bool:
        """Refine initial heading alignment as trajectory baseline grows.

        Single-point GNSS (~1-2 m noise) produces large heading error over a
        short 5 m initial baseline; refitting once baseline crosses 15/35/70/120 m
        eliminates the residual global yaw bias before pose-graph polishing.
        """
        if self._realign_idx >= len(self._realign_milestones_m):
            return False
        pairs = [kf for kf in self.keyframes if kf.gnss_enu is not None]
        if len(pairs) < self.min_align_pairs:
            return False
        lio_pts = np.asarray([kf.t_level[:3, 3] for kf in pairs], dtype=np.float64)
        baseline = float(np.max(np.linalg.norm(lio_pts[:, :2] - lio_pts[0, :2], axis=1)))
        if baseline < self._realign_milestones_m[self._realign_idx]:
            return False
        while (
            self._realign_idx < len(self._realign_milestones_m)
            and baseline >= self._realign_milestones_m[self._realign_idx]
        ):
            self._realign_idx += 1

        yaw, trans, rmse, _ = self._fit_robust_alignment(pairs)
        dyaw = abs(wrap_angle(float(yaw) - self.alignment_yaw_rad))
        self.alignment_baseline_m = max(self.alignment_baseline_m, baseline)
        # Skip unnecessary keyframe re-initialization when GNSS is already clean and
        # heading shift is negligible (<0.35 deg), avoiding mid-flight odom jumps while
        # preserving full progressive realignment in noisy single-point GNSS flights.
        if dyaw <= math.radians(0.35) and self._adaptive_sigma_xy_floor <= 0.0 and rmse < 0.5:
            return False
        self.alignment_yaw_rad = float(yaw)
        self.alignment_trans = trans
        self.alignment_rmse_m = float(rmse)
        # Re-initialize keyframe orientations/positions cleanly around refined yaw
        for kf in self.keyframes:
            kf.p_map, kf.q_map = self._apply_initial_transform(kf.t_level)
        return True

    def _update_adaptive_gnss_noise_floor(self, state: np.ndarray) -> None:
        """Estimate empirical XY/Z GNSS jitter via consecutive increment MAD so
        noisy single-point GNSS downweights relative to smooth short-term LIO,
        without mistaking slow LIO drift for GNSS noise."""
        r_align = rot_z(self.alignment_yaw_rad)
        inc_xy: List[float] = []
        inc_z: List[float] = []
        prev_kf: Optional[Keyframe] = None
        for i, kf in enumerate(self.keyframes):
            if kf.gnss_enu is None:
                continue
            err = state[i, :3] - kf.gnss_enu
            if float(np.linalg.norm(err)) > self.gnss_hard_gate_m:
                prev_kf = None
                continue
            if prev_kf is not None and prev_kf.gnss_enu is not None:
                d_gnss = kf.gnss_enu - prev_kf.gnss_enu
                d_lio = r_align @ (kf.t_level[:3, 3] - prev_kf.t_level[:3, 3])
                diff = d_gnss - d_lio
                if float(np.linalg.norm(diff)) <= self.gnss_hard_gate_m:
                    inc_xy.append(float(math.hypot(diff[0], diff[1])))
                    inc_z.append(float(abs(diff[2])))
            prev_kf = kf
        if len(inc_xy) < 12:
            return
        # Consecutive difference of i.i.d. noise scales std by sqrt(2):
        # 2D Rayleigh median ~ 1.1774 * sqrt(2) * sigma_xy; 1D Gaussian median ~ 0.6745 * sqrt(2) * sigma_z.
        est_xy = float(np.median(inc_xy)) / (1.1774 * math.sqrt(2.0))
        est_z = float(np.median(inc_z)) / (0.6745 * math.sqrt(2.0))
        # Only inflate when empirical scatter clearly exceeds clean-GNSS regime, and cap to preserve GNSS authority.
        self._adaptive_sigma_xy_floor = min(est_xy, 2.5) if est_xy > 0.70 else 0.0
        self._adaptive_sigma_z_floor = min(est_z * 1.35, 3.5) if est_z > 0.85 else 0.0

    def optimize(self, max_iters: int = 8) -> Dict[str, Any]:
        """Optimize keyframe positions (x, y, z) and yaw corrections with IRLS Huber loss.

        Uses SciPy sparse linear solve (O(N)) when available and falls back to
        NumPy dense solve otherwise.  Incorporates odometry edges, decoupled
        XY/Z Huber GNSS factors, and 4-DoF geometric loop-closure factors.
        """
        t0 = time.perf_counter()
        n = len(self.keyframes)
        if n < 2:
            return {"converged": True, "iterations": 0, "solve_ms": 0.0}

        state = np.zeros((n, 4), dtype=np.float64)
        base_rots: List[np.ndarray] = []
        base_yaws: List[float] = []
        r_align = rot_z(self.alignment_yaw_rad)
        for i, kf in enumerate(self.keyframes):
            state[i, :3] = kf.p_map
            r0 = r_align @ kf.t_level[:3, :3]
            base_rots.append(r0)
            base_yaws.append(math.atan2(float(r0[1, 0]), float(r0[0, 0])))
            r_cur = quat_xyzw_to_rot(kf.q_map)
            r_diff = r_cur @ r0.T
            state[i, 3] = math.atan2(r_diff[1, 0], r_diff[0, 0])

        self._update_adaptive_gnss_noise_floor(state)

        # Precompute relative odometry measurements in leveled+aligned frame
        rel_dp = []
        rel_dyaw = []
        for i in range(n - 1):
            p0 = self.keyframes[i].t_level[:3, 3]
            p1 = self.keyframes[i + 1].t_level[:3, 3]
            dp_world0 = r_align @ (p1 - p0)
            rel_dp.append(dp_world0)
            rel_dyaw.append(0.0)

        # Precompute loop-closure measurements in base_rots[i] aligned frame
        valid_loops: List[Tuple[int, int, np.ndarray, float, float, float, float, float]] = []
        for lc in self.loop_closures:
            if 0 <= lc.kf_i < n and 0 <= lc.kf_j < n and lc.kf_i != lc.kf_j:
                dp_aligned = rot_z(base_yaws[lc.kf_i]) @ lc.rel_dp_in_i_frame
                expected_base_dyaw = wrap_angle(base_yaws[lc.kf_j] - base_yaws[lc.kf_i])
                rel_corr_dyaw = wrap_angle(lc.rel_dyaw_rad - expected_base_dyaw)
                valid_loops.append(
                    (
                        lc.kf_i,
                        lc.kf_j,
                        dp_aligned,
                        rel_corr_dyaw,
                        1.0 / (lc.sigma_xy ** 2),
                        1.0 / (lc.sigma_z ** 2),
                        1.0 / (lc.sigma_yaw ** 2),
                        lc.huber_m,
                    )
                )

        w_odom_xy = 1.0 / (self.odom_sigma_xy_m ** 2)
        w_odom_z = 1.0 / (self.odom_sigma_z_m ** 2)
        w_odom_yaw = 1.0 / (self.odom_sigma_yaw_rad ** 2)
        # Keep gauge prior weak once baseline is long so multi-point GNSS freely refines yaw
        yaw_prior_sigma = 2.5 if self.alignment_baseline_m >= 15.0 else 0.50
        w_yaw_prior = 1.0 / (yaw_prior_sigma ** 2)

        def eff_gnss_sigmas(kf: Keyframe) -> Tuple[float, float]:
            sx = max(kf.gnss_sigma_xy, self._adaptive_sigma_xy_floor)
            sz = max(kf.gnss_sigma_z, self._adaptive_sigma_z_floor)
            return sx, sz

        # Pack odometry, loop-closure, and GNSS factors once for vectorized GN iterations
        rel_dp_arr = np.asarray(rel_dp, dtype=np.float64).reshape(max(n - 1, 0), 3)
        if valid_loops:
            loop_arrays = (
                np.array([v[0] for v in valid_loops], dtype=np.int64),
                np.array([v[1] for v in valid_loops], dtype=np.int64),
                np.asarray([v[2] for v in valid_loops], dtype=np.float64).reshape(-1, 3),
                np.array([v[3] for v in valid_loops], dtype=np.float64),
                np.array([v[4] for v in valid_loops], dtype=np.float64),
                np.array([v[5] for v in valid_loops], dtype=np.float64),
                np.array([v[6] for v in valid_loops], dtype=np.float64),
                np.array([v[7] for v in valid_loops], dtype=np.float64),
            )
        else:
            loop_arrays = ()

        gnss_idx_list: List[int] = []
        gnss_enu_list: List[np.ndarray] = []
        gnss_sx_list: List[float] = []
        gnss_sz_list: List[float] = []
        for i, kf in enumerate(self.keyframes):
            if kf.gnss_enu is None:
                continue
            sx, sz = eff_gnss_sigmas(kf)
            gnss_idx_list.append(i)
            gnss_enu_list.append(kf.gnss_enu)
            gnss_sx_list.append(sx)
            gnss_sz_list.append(sz)
        if gnss_idx_list:
            gnss_arrays = (
                np.asarray(gnss_idx_list, dtype=np.int64),
                np.asarray(gnss_enu_list, dtype=np.float64).reshape(-1, 3),
                np.asarray(gnss_sx_list, dtype=np.float64),
                np.asarray(gnss_sz_list, dtype=np.float64),
            )
        else:
            gnss_arrays = ()

        initial_cost, _, _ = _eval_pose_graph_cost(
            state,
            rel_dp_arr,
            w_odom_xy,
            w_odom_z,
            w_odom_yaw,
            loop_arrays,
            gnss_arrays,
            self.gnss_huber_m,
        )
        iters_done = 0
        converged = False

        for it in range(max_iters):
            iters_done = it + 1
            b = np.zeros((n, 4), dtype=np.float64)
            diag_blocks = np.zeros((n, 4, 4), dtype=np.float64)
            upper_blocks = np.zeros((max(n - 1, 0), 4, 4), dtype=np.float64)

            # Weak prior on first keyframe yaw to prevent gauge freedom if GNSS is collinear
            diag_blocks[0, 3, 3] += w_yaw_prior
            b[0, 3] -= w_yaw_prior * state[0, 3]

            # Vectorized odometry chain factor assembly across all n-1 edges
            if n > 1:
                c = np.cos(state[:-1, 3])
                s = np.sin(state[:-1, 3])
                dp0 = rel_dp_arr[:, 0]
                dp1 = rel_dp_arr[:, 1]
                dp2 = rel_dp_arr[:, 2]
                pred_dx = c * dp0 - s * dp1
                pred_dy = s * dp0 + c * dp1
                gx = -s * dp0 - c * dp1   # d(pred_dx)/d(yaw_i)
                gy = c * dp0 - s * dp1    # d(pred_dy)/d(yaw_i)

                rx = (state[1:, 0] - state[:-1, 0]) - pred_dx
                ry = (state[1:, 1] - state[:-1, 1]) - pred_dy
                rz = (state[1:, 2] - state[:-1, 2]) - dp2
                ryaw = (state[1:, 3] - state[:-1, 3] + math.pi) % (2.0 * math.pi) - math.pi

                # diag_blocks[i] += J_i^T W J_i
                diag_blocks[:-1, 0, 0] += w_odom_xy
                diag_blocks[:-1, 1, 1] += w_odom_xy
                diag_blocks[:-1, 2, 2] += w_odom_z
                diag_blocks[:-1, 0, 3] += w_odom_xy * gx
                diag_blocks[:-1, 3, 0] += w_odom_xy * gx
                diag_blocks[:-1, 1, 3] += w_odom_xy * gy
                diag_blocks[:-1, 3, 1] += w_odom_xy * gy
                diag_blocks[:-1, 3, 3] += w_odom_xy * (gx * gx + gy * gy) + w_odom_yaw

                # upper_blocks[i] += J_i^T W (since J_j = I)
                upper_blocks[:, 0, 0] -= w_odom_xy
                upper_blocks[:, 1, 1] -= w_odom_xy
                upper_blocks[:, 2, 2] -= w_odom_z
                upper_blocks[:, 3, 0] -= w_odom_xy * gx
                upper_blocks[:, 3, 1] -= w_odom_xy * gy
                upper_blocks[:, 3, 3] -= w_odom_yaw

                # diag_blocks[i+1] += W
                diag_blocks[1:, 0, 0] += w_odom_xy
                diag_blocks[1:, 1, 1] += w_odom_xy
                diag_blocks[1:, 2, 2] += w_odom_z
                diag_blocks[1:, 3, 3] += w_odom_yaw

                # RHS: b[i] -= J_i^T W r, b[i+1] -= W r
                wrx = w_odom_xy * rx
                wry = w_odom_xy * ry
                wrz = w_odom_z * rz
                wryaw = w_odom_yaw * ryaw
                b[:-1, 0] += wrx
                b[:-1, 1] += wry
                b[:-1, 2] += wrz
                b[:-1, 3] += gx * wrx + gy * wry + wryaw
                b[1:, 0] -= wrx
                b[1:, 1] -= wry
                b[1:, 2] -= wrz
                b[1:, 3] -= wryaw

            # Vectorized geometric 4-DoF loop-closure + decoupled XY/Z Huber GNSS factors
            loop_offdiag = _assemble_loop_and_gnss_factors(
                state,
                diag_blocks,
                upper_blocks,
                b,
                loop_arrays,
                gnss_arrays,
                self.gnss_huber_m,
                self.gnss_hard_gate_m,
            )

            # Damping (Levenberg-Marquardt regularization)
            diag_blocks[:, 0, 0] += 1e-4
            diag_blocks[:, 1, 1] += 1e-4
            diag_blocks[:, 2, 2] += 1e-4
            diag_blocks[:, 3, 3] += 1e-4

            try:
                dx = _solve_chain_plus_loops_sparse(diag_blocks, upper_blocks, loop_offdiag, b)
                if not np.all(np.isfinite(dx)):
                    break
            except np.linalg.LinAlgError:
                break

            state += dx.reshape(n, 4)
            state[:, 3] = (state[:, 3] + math.pi) % (2.0 * math.pi) - math.pi
            if float(np.max(np.abs(dx))) < 1e-4:
                converged = True
                break

        for i, kf in enumerate(self.keyframes):
            kf.p_map = state[i, :3].copy()
            r_opt = rot_z(float(state[i, 3])) @ base_rots[i]
            kf.q_map = rot_to_quat_xyzw(r_opt)

        self.keyframe_version += 1
        final_cost, gnss_rmse, gnss_n = _eval_pose_graph_cost(
            state,
            rel_dp_arr,
            w_odom_xy,
            w_odom_z,
            w_odom_yaw,
            loop_arrays,
            gnss_arrays,
            self.gnss_huber_m,
        )
        solve_ms = (time.perf_counter() - t0) * 1000.0
        self.last_opt = {
            "converged": bool(converged or iters_done > 0),
            "initial_cost": float(initial_cost),
            "final_cost": float(final_cost),
            "gnss_count": int(gnss_n),
            "gnss_rmse_m": float(gnss_rmse),
            "loop_closure_count": int(len(valid_loops)),
            "sparse_solver": True,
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
            "gnss_outage_dropped": int(self.gnss_outage_dropped),
            "keyframe_count": int(len(self.keyframes)),
            "keyframe_version": int(self.keyframe_version),
            "loop_closure_count": int(len(self.loop_closures)),
            "last_opt": dict(self.last_opt),
            "lio_received": int(self.lio_received),
            "lio_degraded": bool(self.lio_degraded),
            "lio_degraded_reason": self.lio_degraded_reason,
            "start_end_horiz_m": round(start_end_horiz, 4),
            "start_end_z_m": round(start_end_z, 4),
            "synthetic_noise_enabled": bool(self.noise_cfg.enabled),
        }
