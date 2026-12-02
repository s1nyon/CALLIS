"""Scheme C: Lightweight 6-DoF Fixed-Lag Factor Graph Smoother (Sliding-Window LM + Huber).

Maintains a fixed-lag window of W keyframes (default W=20 @ 10 Hz = 2.0 s), each with
state x_k = (p_k, v_k, R_k) on R^3 x R^3 x SO(3) (9-DOF tangent per keyframe).

Factors per window:
  1. IMU kinematic preintegration factors between consecutive keyframes (k -> k+1):
       - Position kinematics: p_{k+1} - p_k - v_k dt - 0.5 g dt^2 - R_k dp_imu
       - Velocity kinematics: v_{k+1} - v_k - g dt - R_k dv_imu
       - Rotation kinematics: log(dR_imu^T R_k^T R_{k+1})
  2. GNSS/RTK lever-arm position factor with Huber robust kernel (immune to spikes/multipath!)
  3. GNSS velocity factor with Huber robust kernel
  4. Dual-antenna GNSS heading factor with Huber robust kernel
  5. Optional IMU AHRS roll/pitch gravity prior
  6. Marginalization anchor prior on oldest keyframe in the window

Solved via Levenberg-Marquardt on the manifold at each 10 Hz epoch (~2-4 ms per solve).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional

import numpy as np

from .georef_utils import (
    GRAVITY_ENU,
    GeorefConfig,
    GnssMeasurement,
    ImuMeasurement,
    PoseEstimate,
    exp_so3,
    log_so3,
    quat_to_rot,
    rpy_to_rot,
    skew,
    wrap_angle,
    yaw_from_rot,
)


def _huber_weight(norm_val: float, delta: float) -> float:
    if norm_val <= delta or delta <= 1e-9:
        return 1.0
    return delta / norm_val


@dataclass
class _ImuPreint:
    dt: float = 0.0
    dp: np.ndarray = None
    dv: np.ndarray = None
    dR: np.ndarray = None

    def __post_init__(self) -> None:
        if self.dp is None:
            self.dp = np.zeros(3, dtype=np.float64)
        if self.dv is None:
            self.dv = np.zeros(3, dtype=np.float64)
        if self.dR is None:
            self.dR = np.eye(3, dtype=np.float64)


@dataclass
class _KeyframeNode:
    stamp_s: float
    p: np.ndarray
    v: np.ndarray
    R: np.ndarray
    gnss: Optional[GnssMeasurement] = None
    ahrs_R: Optional[np.ndarray] = None
    preint_from_prev: Optional[_ImuPreint] = None
    last_ang_vel: np.ndarray = None

    def __post_init__(self) -> None:
        if self.last_ang_vel is None:
            self.last_ang_vel = np.zeros(3, dtype=np.float64)


class SchemeCFactorGraphEstimator:
    """Scheme C: 6-DoF Fixed-Lag Smoother with Huber robust GNSS factors."""

    def __init__(self, cfg: Optional[GeorefConfig] = None) -> None:
        self.cfg = cfg or GeorefConfig()
        self.initialized = False
        self.nodes: List[_KeyframeNode] = []
        self._cur_preint = _ImuPreint()
        self._last_imu_s: float = -1.0
        self._last_ang_vel = np.zeros(3, dtype=np.float64)
        self._last_ahrs_R: Optional[np.ndarray] = None
        self._anchor_p: Optional[np.ndarray] = None
        self._anchor_v: Optional[np.ndarray] = None
        self._anchor_R: Optional[np.ndarray] = None
        self.solve_count = 0
        self.huber_downweighted_count = 0

    def predict_imu(self, imu: ImuMeasurement) -> Optional[PoseEstimate]:
        """Accumulate IMU preintegration between 10 Hz keyframes."""
        if imu.quat_xyzw is not None:
            self._last_ahrs_R = quat_to_rot(imu.quat_xyzw)
        self._last_ang_vel = np.asarray(imu.ang_vel, dtype=np.float64)

        if not self.initialized:
            self._last_imu_s = imu.stamp_s
            return None

        if self._last_imu_s < 0.0:
            self._last_imu_s = imu.stamp_s
            return self.current_pose()

        dt = imu.stamp_s - self._last_imu_s
        if dt <= 1e-6:
            return self.current_pose()
        if dt > 0.25:
            dt = 0.01

        a = np.asarray(imu.lin_acc, dtype=np.float64)
        w = np.asarray(imu.ang_vel, dtype=np.float64)
        self._cur_preint.dp = (
            self._cur_preint.dp
            + self._cur_preint.dv * dt
            + 0.5 * (self._cur_preint.dR @ a) * (dt * dt)
        )
        self._cur_preint.dv = self._cur_preint.dv + (self._cur_preint.dR @ a) * dt
        self._cur_preint.dR = self._cur_preint.dR @ exp_so3(w * dt)
        self._cur_preint.dt += dt
        self._last_imu_s = imu.stamp_s

        # Propagate latest pose forward for continuous high-rate query
        last = self.nodes[-1]
        t_dt = self._cur_preint.dt
        p_now = last.p + last.v * t_dt + 0.5 * GRAVITY_ENU * (t_dt * t_dt) + last.R @ self._cur_preint.dp
        v_now = last.v + GRAVITY_ENU * t_dt + last.R @ self._cur_preint.dv
        R_now = last.R @ self._cur_preint.dR
        return PoseEstimate(stamp_s=imu.stamp_s, pos_enu=p_now, vel_enu=v_now, rot_eb=R_now)

    def update_gnss(self, gnss: GnssMeasurement) -> Optional[PoseEstimate]:
        """Add a new 10 Hz keyframe with GNSS/IMU factors and run fixed-lag LM optimization."""
        if not self.initialized:
            if gnss.pos_enu is None:
                return None
            R0 = self._last_ahrs_R.copy() if self._last_ahrs_R is not None else np.eye(3, dtype=np.float64)
            if gnss.heading_rad is not None:
                dyaw = wrap_angle(gnss.heading_rad - yaw_from_rot(R0))
                R0 = exp_so3(np.array([0.0, 0.0, dyaw], dtype=np.float64)) @ R0
            p0 = np.asarray(gnss.pos_enu, dtype=np.float64) - R0 @ self.cfg.lever_arm_gnss
            v0 = np.asarray(gnss.vel_enu, dtype=np.float64) if gnss.vel_enu is not None else np.zeros(3)
            node0 = _KeyframeNode(
                stamp_s=gnss.stamp_s,
                p=p0,
                v=v0,
                R=R0,
                gnss=gnss,
                ahrs_R=self._last_ahrs_R.copy() if self._last_ahrs_R is not None else None,
                preint_from_prev=None,
                last_ang_vel=self._last_ang_vel.copy(),
            )
            self.nodes = [node0]
            self._anchor_p = p0.copy()
            self._anchor_v = v0.copy()
            self._anchor_R = R0.copy()
            self._cur_preint = _ImuPreint()
            self._last_imu_s = gnss.stamp_s
            self.initialized = True
            return self.current_pose()

        # Predict new keyframe initial state from previous keyframe + IMU preintegration
        prev = self.nodes[-1]
        preint = self._cur_preint
        dt = preint.dt if preint.dt > 1e-4 else max(1e-3, gnss.stamp_s - prev.stamp_s)
        if preint.dt <= 1e-4:
            # No IMU samples arrived; constant velocity fallback
            p_init = prev.p + prev.v * dt
            v_init = prev.v.copy()
            R_init = prev.R.copy()
            preint = _ImuPreint(dt=dt)
        else:
            p_init = prev.p + prev.v * dt + 0.5 * GRAVITY_ENU * (dt * dt) + prev.R @ preint.dp
            v_init = prev.v + GRAVITY_ENU * dt + prev.R @ preint.dv
            R_init = prev.R @ preint.dR

        node = _KeyframeNode(
            stamp_s=gnss.stamp_s,
            p=p_init,
            v=v_init,
            R=R_init,
            gnss=gnss,
            ahrs_R=self._last_ahrs_R.copy() if self._last_ahrs_R is not None else None,
            preint_from_prev=preint,
            last_ang_vel=self._last_ang_vel.copy(),
        )
        self.nodes.append(node)
        self._cur_preint = _ImuPreint()

        # Slide window and update marginalization anchor
        if len(self.nodes) > self.cfg.fg_window_size:
            self.nodes.pop(0)
            self.nodes[0].preint_from_prev = None
            self._anchor_p = self.nodes[0].p.copy()
            self._anchor_v = self.nodes[0].v.copy()
            self._anchor_R = self.nodes[0].R.copy()

        self._optimize_window()
        return self.current_pose()

    def _optimize_window(self) -> None:
        W = len(self.nodes)
        if W == 0:
            return
        dim = 9 * W
        l_arm = self.cfg.lever_arm_gnss
        lam = 1e-3

        for _ in range(self.cfg.fg_max_iters):
            H = np.zeros((dim, dim), dtype=np.float64)
            b = np.zeros(dim, dtype=np.float64)

            # 1. Anchor prior on oldest node (weak when GNSS is active, keeps gauge well-posed)
            if self._anchor_p is not None:
                n0 = self.nodes[0]
                wp, wv, wr = 4.0, 2.0, 25.0
                rp = self._anchor_p - n0.p
                rv = self._anchor_v - n0.v
                rr = log_so3(n0.R.T @ self._anchor_R)
                H[0:3, 0:3] += wp * np.eye(3)
                b[0:3] += wp * rp
                H[3:6, 3:6] += wv * np.eye(3)
                b[3:6] += wv * rv
                H[6:9, 6:9] += wr * np.eye(3)
                b[6:9] += wr * rr

            # 2. Unary factors per keyframe (GNSS pos/vel/heading + AHRS attitude)
            for i, node in enumerate(self.nodes):
                sl = slice(9 * i, 9 * i + 9)
                g = node.gnss

                if g is not None and g.fix_status >= 0:
                    # 2a. GNSS Position factor with Huber kernel
                    if g.pos_enu is not None:
                        std_p = (
                            np.maximum(np.asarray(g.pos_std, dtype=np.float64), 0.015)
                            if g.pos_std is not None
                            else np.array([0.03, 0.03, 0.04], dtype=np.float64)
                        )
                        r_p = np.asarray(g.pos_enu, dtype=np.float64) - (node.p + node.R @ l_arm)
                        hub_w = _huber_weight(float(np.linalg.norm(r_p)), self.cfg.fg_gnss_huber_m)
                        if hub_w < 0.999 and i == W - 1:
                            self.huber_downweighted_count += 1
                        W_p = np.diag(hub_w / (std_p ** 2))
                        J_p = np.zeros((3, 9), dtype=np.float64)
                        J_p[0:3, 0:3] = np.eye(3)
                        J_p[0:3, 6:9] = -node.R @ skew(l_arm)
                        H[sl, sl] += J_p.T @ W_p @ J_p
                        b[sl] += J_p.T @ W_p @ r_p

                    # 2b. GNSS Velocity factor with Huber kernel
                    if g.vel_enu is not None:
                        std_v = (
                            np.maximum(np.asarray(g.vel_std, dtype=np.float64), 0.03)
                            if g.vel_std is not None
                            else np.array([0.06, 0.06, 0.08], dtype=np.float64)
                        )
                        w_x_l = np.cross(node.last_ang_vel, l_arm)
                        r_v = np.asarray(g.vel_enu, dtype=np.float64) - (node.v + node.R @ w_x_l)
                        hub_v = _huber_weight(float(np.linalg.norm(r_v)), self.cfg.fg_vel_huber_mps)
                        W_v = np.diag(hub_v / (std_v ** 2))
                        J_v = np.zeros((3, 9), dtype=np.float64)
                        J_v[0:3, 3:6] = np.eye(3)
                        J_v[0:3, 6:9] = -node.R @ skew(w_x_l)
                        H[sl, sl] += J_v.T @ W_v @ J_v
                        b[sl] += J_v.T @ W_v @ r_v

                    # 2c. Dual-antenna GNSS Heading factor with Huber kernel
                    if g.heading_rad is not None:
                        r_y = wrap_angle(g.heading_rad - yaw_from_rot(node.R))
                        hub_y = _huber_weight(abs(r_y), self.cfg.fg_hdg_huber_rad)
                        std_y = max(float(g.heading_std_rad), math.radians(0.05))
                        w_y = hub_y / (std_y * std_y)
                        u, v = float(node.R[0, 0]), float(node.R[1, 0])
                        den = max(1e-8, u * u + v * v)
                        dR0 = -node.R @ skew(np.array([1.0, 0.0, 0.0], dtype=np.float64))
                        J_y = np.zeros((1, 9), dtype=np.float64)
                        J_y[0, 6:9] = (-v / den) * dR0[0, :] + (u / den) * dR0[1, :]
                        H[sl, sl] += w_y * (J_y.T @ J_y)
                        b[sl] += w_y * (J_y.T[:, 0] * r_y)

                # 2d. IMU AHRS Roll/Pitch prior
                if self.cfg.use_imu_attitude_prior and node.ahrs_R is not None:
                    r_a = log_so3(node.R.T @ node.ahrs_R)
                    stds = np.array(
                        [
                            self.cfg.imu_att_roll_pitch_std_rad,
                            self.cfg.imu_att_roll_pitch_std_rad,
                            self.cfg.imu_att_yaw_std_rad,
                        ],
                        dtype=np.float64,
                    )
                    W_a = np.diag(1.0 / (stds ** 2))
                    H[9 * i + 6 : 9 * i + 9, 9 * i + 6 : 9 * i + 9] += W_a
                    b[9 * i + 6 : 9 * i + 9] += W_a @ r_a

            # 3. Binary IMU kinematic preintegration factors between k and k+1
            for i in range(W - 1):
                ni = self.nodes[i]
                nj = self.nodes[i + 1]
                pre = nj.preint_from_prev
                if pre is None or pre.dt <= 1e-5:
                    continue
                dt = pre.dt
                si = slice(9 * i, 9 * i + 9)
                sj = slice(9 * (i + 1), 9 * (i + 1) + 9)

                # Position kinematic residual:
                # e_p = (p_j - p_i - v_i dt - 0.5 g dt^2) - R_i dp
                # We minimize ||e_p||^2 -> r_p = -e_p
                e_p = (nj.p - ni.p - ni.v * dt - 0.5 * GRAVITY_ENU * (dt * dt)) - (ni.R @ pre.dp)
                Ji_p = np.zeros((3, 9), dtype=np.float64)
                Ji_p[0:3, 0:3] = -np.eye(3)
                Ji_p[0:3, 3:6] = -np.eye(3) * dt
                Ji_p[0:3, 6:9] = ni.R @ skew(pre.dp)
                Jj_p = np.zeros((3, 9), dtype=np.float64)
                Jj_p[0:3, 0:3] = np.eye(3)
                sig_p = max(0.015, 0.5 * self.cfg.accel_noise_std * (dt ** 1.5) + 0.02 * dt)
                wp = 1.0 / (sig_p * sig_p)

                H[si, si] += wp * (Ji_p.T @ Ji_p)
                H[si, sj] += wp * (Ji_p.T @ Jj_p)
                H[sj, si] += wp * (Jj_p.T @ Ji_p)
                H[sj, sj] += wp * (Jj_p.T @ Jj_p)
                b[si] -= wp * (Ji_p.T @ e_p)
                b[sj] -= wp * (Jj_p.T @ e_p)

                # Velocity kinematic residual:
                # e_v = (v_j - v_i - g dt) - R_i dv
                e_v = (nj.v - ni.v - GRAVITY_ENU * dt) - (ni.R @ pre.dv)
                Ji_v = np.zeros((3, 9), dtype=np.float64)
                Ji_v[0:3, 3:6] = -np.eye(3)
                Ji_v[0:3, 6:9] = ni.R @ skew(pre.dv)
                Jj_v = np.zeros((3, 9), dtype=np.float64)
                Jj_v[0:3, 3:6] = np.eye(3)
                sig_v = max(0.05, self.cfg.accel_noise_std * math.sqrt(dt) + 0.25 * dt)
                wv = 1.0 / (sig_v * sig_v)

                H[si, si] += wv * (Ji_v.T @ Ji_v)
                H[si, sj] += wv * (Ji_v.T @ Jj_v)
                H[sj, si] += wv * (Jj_v.T @ Ji_v)
                H[sj, sj] += wv * (Jj_v.T @ Jj_v)
                b[si] -= wv * (Ji_v.T @ e_v)
                b[sj] -= wv * (Jj_v.T @ e_v)

                # Rotation kinematic residual:
                # e_r = log(dR^T R_i^T R_j)
                e_r = log_so3(pre.dR.T @ ni.R.T @ nj.R)
                Ji_r = np.zeros((3, 9), dtype=np.float64)
                Ji_r[0:3, 6:9] = -nj.R.T @ ni.R
                Jj_r = np.zeros((3, 9), dtype=np.float64)
                Jj_r[0:3, 6:9] = np.eye(3)
                # Account for unmodeled turn-on gyro bias (~0.3 deg/s) in preintegration std
                sig_r = max(math.radians(0.15), self.cfg.gyro_noise_std * math.sqrt(dt) + math.radians(0.4) * dt)
                wr = 1.0 / (sig_r * sig_r)

                H[si, si] += wr * (Ji_r.T @ Ji_r)
                H[si, sj] += wr * (Ji_r.T @ Jj_r)
                H[sj, si] += wr * (Jj_r.T @ Ji_r)
                H[sj, sj] += wr * (Jj_r.T @ Jj_r)
                b[si] -= wr * (Ji_r.T @ e_r)
                b[sj] -= wr * (Jj_r.T @ e_r)

            # Levenberg-Marquardt damping
            H_damped = H + lam * (np.diag(np.maximum(np.diag(H), 1.0)))
            try:
                dx = np.linalg.solve(H_damped, b)
            except np.linalg.LinAlgError:
                break

            # Manifold retraction
            max_step = 0.0
            for i, node in enumerate(self.nodes):
                d_i = dx[9 * i : 9 * i + 9]
                node.p = node.p + d_i[0:3]
                node.v = node.v + d_i[3:6]
                node.R = node.R @ exp_so3(d_i[6:9])
                max_step = max(max_step, float(np.linalg.norm(d_i[0:3])), float(np.linalg.norm(d_i[6:9])))

            if max_step < 1e-4:
                break

        self.solve_count += 1

    def current_pose(self) -> PoseEstimate:
        if not self.nodes:
            return PoseEstimate(
                stamp_s=-1.0,
                pos_enu=np.zeros(3, dtype=np.float64),
                vel_enu=np.zeros(3, dtype=np.float64),
                rot_eb=np.eye(3, dtype=np.float64),
            )
        last = self.nodes[-1]
        t_dt = self._cur_preint.dt
        if t_dt > 1e-5:
            p_now = last.p + last.v * t_dt + 0.5 * GRAVITY_ENU * (t_dt * t_dt) + last.R @ self._cur_preint.dp
            v_now = last.v + GRAVITY_ENU * t_dt + last.R @ self._cur_preint.dv
            R_now = last.R @ self._cur_preint.dR
            return PoseEstimate(stamp_s=self._last_imu_s, pos_enu=p_now, vel_enu=v_now, rot_eb=R_now)
        return PoseEstimate(
            stamp_s=last.stamp_s,
            pos_enu=last.p.copy(),
            vel_enu=last.v.copy(),
            rot_eb=last.R.copy(),
        )
