"""Scheme A: Tightly-Coupled GNSS/RTK + IMU Error-State Kalman Filter (ESKF / POS).

15-state Error-State Kalman Filter in ENU frame:
  Nominal state: p (3), v (3), R_eb (SO(3)), b_g (3), b_a (3)
  Error state:   [dp, dv, dtheta, db_g, db_a] (15) with R_true = R_eb @ exp(dtheta)

Features:
  - 200-250 Hz IMU kinematic propagation with gravity compensation
  - Lever-arm compensated GNSS/RTK position and velocity updates
  - Exact SO(3) dual-antenna GNSS heading update
  - Optional onboard surveying-grade IMU attitude prior fusion
  - Chi-squared Mahalanobis gating for GNSS multipath/spike rejection
  - Joseph-form covariance update for numerical stability
"""

from __future__ import annotations

import math
from typing import Optional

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


class SchemeAEskfEstimator:
    """Scheme A: Pure GNSS/RTK + IMU ESKF for high-altitude direct georeferencing."""

    def __init__(self, cfg: Optional[GeorefConfig] = None) -> None:
        self.cfg = cfg or GeorefConfig()
        self.initialized = False
        self.last_stamp_s: float = -1.0
        self.last_imu_att_update_s: float = -1.0
        self.last_gnss_s: float = -1.0
        self.last_ang_vel = np.zeros(3, dtype=np.float64)

        # Nominal state
        self.p = np.zeros(3, dtype=np.float64)
        self.v = np.zeros(3, dtype=np.float64)
        self.R = np.eye(3, dtype=np.float64)
        self.b_g = np.zeros(3, dtype=np.float64)
        self.b_a = np.zeros(3, dtype=np.float64)

        # 15x15 error covariance
        self.P = np.eye(15, dtype=np.float64)
        self._reset_covariance()

        # Diagnostics
        self.gnss_total_updates = 0
        self.gnss_rejected_updates = 0
        self._consecutive_rejects = 0
        self._last_gnss_rejected = False
        self._pending_quat: Optional[np.ndarray] = None

    def _reset_covariance(self) -> None:
        self.P = np.diag(
            [
                1.0, 1.0, 2.0,  # pos (m^2)
                1.0, 1.0, 1.0,  # vel ((m/s)^2)
                0.05, 0.05, 0.10,  # att (rad^2)
                1e-4, 1e-4, 1e-4,  # gyro bias ((rad/s)^2)
                0.04, 0.04, 0.04,  # accel bias ((m/s^2)^2)
            ]
        ).astype(np.float64)

    def _try_initialize(self, gnss: GnssMeasurement) -> bool:
        if gnss.pos_enu is None:
            return False
        if self._pending_quat is not None:
            self.R = quat_to_rot(self._pending_quat)
        elif gnss.heading_rad is not None:
            self.R = rpy_to_rot(0.0, 0.0, gnss.heading_rad)
        else:
            self.R = np.eye(3, dtype=np.float64)

        if gnss.heading_rad is not None:
            # Align initial yaw with dual-antenna heading
            dyaw = wrap_angle(gnss.heading_rad - yaw_from_rot(self.R))
            self.R = exp_so3(np.array([0.0, 0.0, dyaw], dtype=np.float64)) @ self.R

        self.p = np.asarray(gnss.pos_enu, dtype=np.float64) - self.R @ self.cfg.lever_arm_gnss
        if gnss.vel_enu is not None:
            self.v = np.asarray(gnss.vel_enu, dtype=np.float64)
        else:
            self.v = np.zeros(3, dtype=np.float64)
        self.b_g = np.zeros(3, dtype=np.float64)
        self.b_a = np.zeros(3, dtype=np.float64)
        self._reset_covariance()
        if gnss.pos_std is not None:
            self.P[0:3, 0:3] = np.diag(np.maximum(gnss.pos_std, 0.02) ** 2)
        self.last_stamp_s = gnss.stamp_s
        self.last_gnss_s = gnss.stamp_s
        self.initialized = True
        return True

    def predict_imu(self, imu: ImuMeasurement) -> Optional[PoseEstimate]:
        """Propagate ESKF state with a high-rate IMU sample."""
        if imu.quat_xyzw is not None:
            self._pending_quat = np.asarray(imu.quat_xyzw, dtype=np.float64)

        if not self.initialized:
            return None

        dt = imu.stamp_s - self.last_stamp_s
        if dt <= 1e-6:
            return self.current_pose()
        if dt > 0.25:
            dt = 0.01

        w = np.asarray(imu.ang_vel, dtype=np.float64) - self.b_g
        a = np.asarray(imu.lin_acc, dtype=np.float64) - self.b_a
        self.last_ang_vel = w

        a_enu = self.R @ a + GRAVITY_ENU
        R_prev = self.R.copy()
        dR = exp_so3(w * dt)

        # Nominal kinematics
        self.p = self.p + self.v * dt + 0.5 * a_enu * (dt * dt)
        self.v = self.v + a_enu * dt
        self.R = self.R @ dR

        # Error-state transition Jacobian F (15x15)
        F = np.eye(15, dtype=np.float64)
        F[0:3, 3:6] = np.eye(3, dtype=np.float64) * dt
        F[3:6, 6:9] = -R_prev @ skew(a) * dt
        F[3:6, 12:15] = -R_prev * dt
        F[6:9, 6:9] = dR.T
        F[6:9, 9:12] = -np.eye(3, dtype=np.float64) * dt

        # Discrete process noise Q
        Q = np.zeros((15, 15), dtype=np.float64)
        sa2 = self.cfg.accel_noise_std ** 2
        sg2 = self.cfg.gyro_noise_std ** 2
        sbg2 = self.cfg.gyro_bias_rw ** 2
        sba2 = self.cfg.accel_bias_rw ** 2

        Q[0:3, 0:3] = np.eye(3) * (0.25 * sa2 * (dt ** 3))
        Q[3:6, 3:6] = np.eye(3) * (sa2 * dt)
        Q[6:9, 6:9] = np.eye(3) * (sg2 * dt)
        Q[9:12, 9:12] = np.eye(3) * (sbg2 * dt)
        Q[12:15, 12:15] = np.eye(3) * (sba2 * dt)

        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        self.last_stamp_s = imu.stamp_s

        # Optional onboard IMU AHRS attitude aiding (stabilizes roll/pitch at 20 Hz)
        if (
            self.cfg.use_imu_attitude_prior
            and imu.quat_xyzw is not None
            and (imu.stamp_s - self.last_imu_att_update_s) >= self.cfg.imu_att_update_interval_s
        ):
            self._update_imu_attitude(imu.quat_xyzw, imu.orient_std_rad)
            self.last_imu_att_update_s = imu.stamp_s

        return self.current_pose()

    def _apply_eskf_update(
        self,
        residual: np.ndarray,
        H: np.ndarray,
        R_meas: np.ndarray,
        gate_chi2: Optional[float] = None,
    ) -> bool:
        """Apply Joseph-form ESKF measurement update with optional chi-squared gate."""
        S = H @ self.P @ H.T + R_meas
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return False

        if gate_chi2 is not None:
            mahal2 = float(residual.T @ S_inv @ residual)
            if mahal2 > gate_chi2 and self._consecutive_rejects < 12:
                return False

        K = self.P @ H.T @ S_inv
        dx = K @ residual

        # Inject error state into nominal state
        self.p = self.p + dx[0:3]
        self.v = self.v + dx[3:6]
        self.R = self.R @ exp_so3(dx[6:9])
        self.b_g = np.clip(self.b_g + dx[9:12], -0.05, 0.05)
        self.b_a = np.clip(self.b_a + dx[12:15], -1.0, 1.0)

        # Joseph-form covariance update
        I_KH = np.eye(15, dtype=np.float64) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_meas @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return True

    def _update_imu_attitude(
        self,
        quat_xyzw: np.ndarray,
        orient_std_rad: Optional[np.ndarray] = None,
    ) -> None:
        R_meas = quat_to_rot(quat_xyzw)
        residual = log_so3(self.R.T @ R_meas)
        H = np.zeros((3, 15), dtype=np.float64)
        H[0:3, 6:9] = np.eye(3, dtype=np.float64)

        if orient_std_rad is not None and np.all(np.asarray(orient_std_rad) > 1e-6):
            stds = np.asarray(orient_std_rad, dtype=np.float64).reshape(3)
            # Keep yaw looser than dual-antenna GNSS heading
            stds = np.array(
                [
                    max(stds[0], self.cfg.imu_att_roll_pitch_std_rad),
                    max(stds[1], self.cfg.imu_att_roll_pitch_std_rad),
                    max(stds[2], self.cfg.imu_att_yaw_std_rad),
                ],
                dtype=np.float64,
            )
        else:
            stds = np.array(
                [
                    self.cfg.imu_att_roll_pitch_std_rad,
                    self.cfg.imu_att_roll_pitch_std_rad,
                    self.cfg.imu_att_yaw_std_rad,
                ],
                dtype=np.float64,
            )
        R_cov = np.diag(stds ** 2)
        self._apply_eskf_update(residual, H, R_cov, gate_chi2=None)

    def update_gnss(self, gnss: GnssMeasurement) -> Optional[PoseEstimate]:
        """Fuse GNSS/RTK position, velocity, and dual-antenna heading."""
        if not self.initialized:
            if not self._try_initialize(gnss):
                return None
            return self.current_pose()

        self._last_gnss_rejected = False
        if gnss.fix_status < 0:
            # Explicit GNSS outage
            return self.current_pose()

        l_arm = self.cfg.lever_arm_gnss

        # 1. Lever-arm compensated GNSS position update
        if gnss.pos_enu is not None:
            self.gnss_total_updates += 1
            z_p = np.asarray(gnss.pos_enu, dtype=np.float64)
            p_pred = self.p + self.R @ l_arm
            r_p = z_p - p_pred
            H_p = np.zeros((3, 15), dtype=np.float64)
            H_p[0:3, 0:3] = np.eye(3, dtype=np.float64)
            H_p[0:3, 6:9] = -self.R @ skew(l_arm)

            std_p = (
                np.asarray(gnss.pos_std, dtype=np.float64)
                if gnss.pos_std is not None
                else np.array([0.03, 0.03, 0.04], dtype=np.float64)
            )
            std_p = np.maximum(std_p, 0.015)
            R_p = np.diag(std_p ** 2)

            accepted = self._apply_eskf_update(r_p, H_p, R_p, gate_chi2=self.cfg.gnss_pos_gate_chi2)
            if accepted:
                self._consecutive_rejects = 0
                self.last_gnss_s = gnss.stamp_s
            else:
                self.gnss_rejected_updates += 1
                self._consecutive_rejects += 1
                self._last_gnss_rejected = True

        # 2. Lever-arm compensated GNSS velocity update
        if gnss.vel_enu is not None and not self._last_gnss_rejected:
            z_v = np.asarray(gnss.vel_enu, dtype=np.float64)
            w_x_l = np.cross(self.last_ang_vel, l_arm)
            v_pred = self.v + self.R @ w_x_l
            r_v = z_v - v_pred
            H_v = np.zeros((3, 15), dtype=np.float64)
            H_v[0:3, 3:6] = np.eye(3, dtype=np.float64)
            H_v[0:3, 6:9] = -self.R @ skew(w_x_l)
            std_v = (
                np.asarray(gnss.vel_std, dtype=np.float64)
                if gnss.vel_std is not None
                else np.array([0.05, 0.05, 0.08], dtype=np.float64)
            )
            std_v = np.maximum(std_v, 0.02)
            self._apply_eskf_update(r_v, H_v, np.diag(std_v ** 2), gate_chi2=self.cfg.gnss_vel_gate_chi2)

        # 3. Dual-antenna GNSS heading update (exact SO(3) Jacobian)
        if gnss.heading_rad is not None:
            yaw_pred = yaw_from_rot(self.R)
            r_y = np.array([wrap_angle(gnss.heading_rad - yaw_pred)], dtype=np.float64)
            u, v = float(self.R[0, 0]), float(self.R[1, 0])
            den = max(1e-8, u * u + v * v)
            dR0_dtheta = -self.R @ skew(np.array([1.0, 0.0, 0.0], dtype=np.float64))
            dyaw_dtheta = (-v / den) * dR0_dtheta[0, :] + (u / den) * dR0_dtheta[1, :]

            H_y = np.zeros((1, 15), dtype=np.float64)
            H_y[0, 6:9] = dyaw_dtheta
            std_y = max(float(gnss.heading_std_rad), math.radians(0.05))
            self._apply_eskf_update(r_y, H_y, np.array([[std_y * std_y]], dtype=np.float64), gate_chi2=self.cfg.gnss_hdg_gate_chi2)

        return self.current_pose()

    def current_pose(self) -> PoseEstimate:
        return PoseEstimate(
            stamp_s=self.last_stamp_s,
            pos_enu=self.p.copy(),
            vel_enu=self.v.copy(),
            rot_eb=self.R.copy(),
            gyro_bias=self.b_g.copy(),
            accel_bias=self.b_a.copy(),
            pos_cov=self.P[0:3, 0:3].copy(),
            rot_cov=self.P[6:9, 6:9].copy(),
            gnss_rejected=self._last_gnss_rejected,
        )
