"""Payload IMU error model aligned with procurement section 3.3.3.2.

The model is intentionally dependency-light (standard library + NumPy) so that it
can be reused by Stage H1 algorithm comparisons inside and outside ROS.  It
covers the non-ideal effects that matter for a Zenmuse L2-class real-time
attitude source:

* constant turn-on gyro / accelerometer biases,
* per-sample white noise,
* bias random walk,
* a first-order Gauss-Markov attitude-output error whose correlation time
  produces smooth drift instead of frame-to-frame white noise.

All quaternions use the ``(x, y, z, w)`` ordering.  Covariances are returned as
row-major 3x3 matrices flattened to nine elements, matching the
``sensor_msgs/Imu`` covariance convention.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Mapping, Optional, Tuple, Union

import numpy as np

# 1 mg expressed in m/s^2.  The model uses this exact conversion so that the
# procurement limits in mg can be reproduced without rounding surprises.
MG_TO_M_S2 = 9.80665e-3

# Procurement 3.3.3.2 limits.
MAX_GYRO_BIAS_DEG_S = 1.0
MAX_ACCEL_BIAS_MG = 20.0

_QUAT_EPS = 1.0e-12


def _as_finite_triplet(value: Any, field: str) -> Tuple[float, float, float]:
    """Coerce *value* to a finite three-element tuple of floats."""

    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a three-element numeric sequence") from exc
    if array.shape != (3,):
        raise ValueError(f"{field} must have exactly three elements, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{field} must contain only finite values")
    return float(array[0]), float(array[1]), float(array[2])


def _as_finite_scalar(value: Any, field: str) -> float:
    try:
        scalar = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite scalar") from exc
    if not math.isfinite(scalar):
        raise ValueError(f"{field} must be a finite scalar")
    return scalar


@dataclass
class PayloadImuProfile:
    """Parameters of one payload IMU / attitude-output error profile.

    ``allow_out_of_spec`` is an explicit escape hatch for deliberately
    adversarial custom profiles.  Presets always keep it ``False`` and are
    checked against the procurement limits by :class:`PayloadImuSimulator`.
    """

    name: str
    rate_hz: float = 250.0
    gyro_bias_deg_s: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    accel_bias_mg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    gyro_noise_rad_s: float = 0.0
    accel_noise_m_s2: float = 0.0
    gyro_rw_rad_s_per_sqrt_s: float = 0.0
    accel_rw_m_s2_per_sqrt_s: float = 0.0
    roll_pitch_err_std_deg: float = 0.0
    yaw_err_std_deg: float = 0.0
    att_corr_time_s: float = 30.0
    allow_out_of_spec: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")

        object.__setattr__(
            self, "gyro_bias_deg_s", _as_finite_triplet(self.gyro_bias_deg_s, "gyro_bias_deg_s")
        )
        object.__setattr__(
            self, "accel_bias_mg", _as_finite_triplet(self.accel_bias_mg, "accel_bias_mg")
        )

        scalar_fields = (
            "rate_hz",
            "gyro_noise_rad_s",
            "accel_noise_m_s2",
            "gyro_rw_rad_s_per_sqrt_s",
            "accel_rw_m_s2_per_sqrt_s",
            "roll_pitch_err_std_deg",
            "yaw_err_std_deg",
            "att_corr_time_s",
        )
        for field in scalar_fields:
            object.__setattr__(self, field, _as_finite_scalar(getattr(self, field), field))

        if self.rate_hz <= 0.0:
            raise ValueError("rate_hz must be positive")
        if self.att_corr_time_s <= 0.0:
            raise ValueError("att_corr_time_s must be positive")
        for field in (
            "gyro_noise_rad_s",
            "accel_noise_m_s2",
            "gyro_rw_rad_s_per_sqrt_s",
            "accel_rw_m_s2_per_sqrt_s",
            "roll_pitch_err_std_deg",
            "yaw_err_std_deg",
        ):
            if getattr(self, field) < 0.0:
                raise ValueError(f"{field} must be non-negative")

        object.__setattr__(self, "allow_out_of_spec", bool(self.allow_out_of_spec))

    @property
    def accel_bias_m_s2(self) -> Tuple[float, float, float]:
        """Accelerometer bias converted from mg to m/s^2."""

        return tuple(component * MG_TO_M_S2 for component in self.accel_bias_mg)  # type: ignore[return-value]


PRESET_IMU_PROFILES = {
    "l2_realtime": PayloadImuProfile(
        name="l2_realtime",
        rate_hz=250.0,
        gyro_bias_deg_s=(0.08, -0.06, 0.10),
        accel_bias_mg=(3.0, -2.5, 4.0),
        gyro_noise_rad_s=0.0005,
        accel_noise_m_s2=0.004,
        gyro_rw_rad_s_per_sqrt_s=1.0e-5,
        accel_rw_m_s2_per_sqrt_s=1.0e-4,
        roll_pitch_err_std_deg=0.05,
        yaw_err_std_deg=0.20,
        att_corr_time_s=25.0,
    ),
    "l2_post": PayloadImuProfile(
        name="l2_post",
        rate_hz=250.0,
        gyro_bias_deg_s=(0.02, -0.02, 0.03),
        accel_bias_mg=(1.0, -1.0, 1.5),
        gyro_noise_rad_s=0.0005,
        accel_noise_m_s2=0.004,
        gyro_rw_rad_s_per_sqrt_s=1.0e-5,
        accel_rw_m_s2_per_sqrt_s=1.0e-4,
        roll_pitch_err_std_deg=0.025,
        yaw_err_std_deg=0.05,
        att_corr_time_s=40.0,
    ),
    "spec_boundary": PayloadImuProfile(
        name="spec_boundary",
        rate_hz=250.0,
        gyro_bias_deg_s=(0.85, -0.75, 0.90),
        accel_bias_mg=(16.0, -15.0, 18.0),
        gyro_noise_rad_s=0.0005,
        accel_noise_m_s2=0.004,
        gyro_rw_rad_s_per_sqrt_s=1.0e-5,
        accel_rw_m_s2_per_sqrt_s=1.0e-4,
        roll_pitch_err_std_deg=0.10,
        yaw_err_std_deg=0.25,
        att_corr_time_s=30.0,
    ),
    "ideal": PayloadImuProfile(
        name="ideal",
        rate_hz=250.0,
        gyro_bias_deg_s=(0.0, 0.0, 0.0),
        accel_bias_mg=(0.0, 0.0, 0.0),
        gyro_noise_rad_s=0.0,
        accel_noise_m_s2=0.0,
        gyro_rw_rad_s_per_sqrt_s=0.0,
        accel_rw_m_s2_per_sqrt_s=0.0,
        roll_pitch_err_std_deg=0.0,
        yaw_err_std_deg=0.0,
        att_corr_time_s=30.0,
    ),
}


def _normalize_quat(quat_xyzw: np.ndarray, field: str = "true_quat_xyzw") -> np.ndarray:
    quat = np.asarray(quat_xyzw, dtype=np.float64)
    if quat.shape != (4,):
        raise ValueError(f"{field} must have shape (4,) in xyzw order")
    if not np.all(np.isfinite(quat)):
        raise ValueError(f"{field} must contain only finite values")
    norm = float(np.linalg.norm(quat))
    if norm <= _QUAT_EPS:
        raise ValueError(f"{field} must be non-zero")
    return quat / norm


def _quat_multiply_xyzw(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Hamilton product for ``(x, y, z, w)`` quaternions."""

    x1, y1, z1, w1 = left
    x2, y2, z2, w2 = right
    return np.array(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ),
        dtype=np.float64,
    )


def _euler_zyx_to_quat_xyzw(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """Convert a small ZYX Euler perturbation to an xyzw quaternion."""

    cr = math.cos(0.5 * roll_rad)
    sr = math.sin(0.5 * roll_rad)
    cp = math.cos(0.5 * pitch_rad)
    sp = math.sin(0.5 * pitch_rad)
    cy = math.cos(0.5 * yaw_rad)
    sy = math.sin(0.5 * yaw_rad)
    return np.array(
        (
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ),
        dtype=np.float64,
    )


def _diag_cov_9(variances: np.ndarray) -> np.ndarray:
    """Return a diagonal 3x3 covariance as the ROS-style flattened 9-vector."""

    variances = np.asarray(variances, dtype=np.float64)
    covariance = np.zeros((3, 3), dtype=np.float64)
    covariance[0, 0] = variances[0]
    covariance[1, 1] = variances[1]
    covariance[2, 2] = variances[2]
    return covariance.reshape(9)


def _coerce_profile(custom_profile: Union[PayloadImuProfile, Mapping[str, Any]]) -> PayloadImuProfile:
    if isinstance(custom_profile, PayloadImuProfile):
        return custom_profile
    if isinstance(custom_profile, Mapping):
        data = dict(custom_profile)
        data.setdefault("name", "custom")
        try:
            return PayloadImuProfile(**data)
        except TypeError as exc:
            raise ValueError(f"custom_profile contains unsupported fields: {exc}") from exc
    raise TypeError("custom_profile must be a PayloadImuProfile or a mapping")


def _check_3_3_3_2_limits(profile: PayloadImuProfile, allow_out_of_spec: bool) -> None:
    if allow_out_of_spec:
        return

    gyro_violations = [
        (axis, value)
        for axis, value in zip(("x", "y", "z"), profile.gyro_bias_deg_s)
        if abs(value) > MAX_GYRO_BIAS_DEG_S
    ]
    accel_violations = [
        (axis, value)
        for axis, value in zip(("x", "y", "z"), profile.accel_bias_mg)
        if abs(value) > MAX_ACCEL_BIAS_MG
    ]
    if gyro_violations or accel_violations:
        details = []
        if gyro_violations:
            details.append(f"gyro bias {gyro_violations} deg/s (limit +/-1.0)")
        if accel_violations:
            details.append(f"accel bias {accel_violations} mg (limit +/-20.0)")
        raise ValueError(
            "profile violates procurement 3.3.3.2 limits: "
            + "; ".join(details)
            + "; set allow_out_of_spec=True only for an explicit adversarial profile"
        )


class PayloadImuSimulator:
    """Deterministic simulator for a payload IMU and real-time attitude output.

    Parameters
    ----------
    profile_name:
        Key in :data:`PRESET_IMU_PROFILES`.
    seed:
        Seed used to initialise NumPy's PCG64 generator.
    custom_profile:
        Optional :class:`PayloadImuProfile` or mapping.  It overrides
        ``profile_name``.  A custom profile may exceed the 3.3.3.2 bias limits
        only when it carries ``allow_out_of_spec=True`` (or the constructor
        keyword of the same name is passed explicitly).
    """

    def __init__(
        self,
        profile_name: str = "l2_realtime",
        seed: int = 42,
        custom_profile: Optional[Union[PayloadImuProfile, Mapping[str, Any]]] = None,
        *,
        allow_out_of_spec: Optional[bool] = None,
    ) -> None:
        if custom_profile is None:
            try:
                base_profile = PRESET_IMU_PROFILES[profile_name]
            except KeyError as exc:
                available = ", ".join(sorted(PRESET_IMU_PROFILES))
                raise ValueError(
                    f"unknown IMU profile {profile_name!r}; available: {available}"
                ) from exc
        else:
            base_profile = _coerce_profile(custom_profile)

        profile = replace(base_profile)
        effective_allow = (
            profile.allow_out_of_spec if allow_out_of_spec is None else bool(allow_out_of_spec)
        )
        _check_3_3_3_2_limits(profile, effective_allow)

        self.profile = profile
        self.allow_out_of_spec = effective_allow
        self._within_spec = self._compute_spec_compliance(profile)
        self._nominal_dt = 1.0 / profile.rate_hz
        self._initial_seed = seed
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._gyro_bias_rad_s = np.zeros(3, dtype=np.float64)
        self._accel_bias_m_s2 = np.zeros(3, dtype=np.float64)
        self._att_err_rad = np.zeros(3, dtype=np.float64)
        self._last_stamp_s: Optional[float] = None
        self.reset(seed=seed)

    @staticmethod
    def _compute_spec_compliance(profile: PayloadImuProfile) -> bool:
        return all(abs(value) <= MAX_GYRO_BIAS_DEG_S for value in profile.gyro_bias_deg_s) and all(
            abs(value) <= MAX_ACCEL_BIAS_MG for value in profile.accel_bias_mg
        )

    def is_within_3_3_3_2_spec(self) -> bool:
        """Whether the configured turn-on biases meet procurement 3.3.3.2."""

        return self._within_spec

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset all time-varying state.

        ``reset()`` restores the seed supplied at construction, so repeating a
        run after ``reset()`` is bit-for-bit deterministic.  Passing *seed*
        reconfigures the simulator for subsequent resets as well.
        """

        if seed is not None:
            self._initial_seed = seed
        self._seed = self._initial_seed if seed is None else seed
        self._rng = np.random.default_rng(self._seed)

        self._gyro_bias_rad_s = np.radians(
            np.asarray(self.profile.gyro_bias_deg_s, dtype=np.float64)
        )
        self._accel_bias_m_s2 = (
            np.asarray(self.profile.accel_bias_mg, dtype=np.float64) * MG_TO_M_S2
        )
        self._att_err_rad = np.zeros(3, dtype=np.float64)
        self._last_stamp_s = None

    @staticmethod
    def _as_vec3(value: Any, field: str) -> np.ndarray:
        try:
            array = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} must be a three-element numeric sequence") from exc
        if array.shape != (3,):
            raise ValueError(f"{field} must have shape (3,)")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{field} must contain only finite values")
        return array

    def simulate_sample(
        self,
        stamp_s: float,
        true_quat_xyzw: np.ndarray,
        true_ang_vel_rad_s: np.ndarray,
        true_lin_acc_m_s2: np.ndarray,
    ) -> dict:
        """Simulate one non-ideal IMU / attitude sample.

        Parameters
        ----------
        stamp_s:
            Monotonically increasing sample time in seconds.
        true_quat_xyzw:
            Ideal body-to-world quaternion in xyzw order.
        true_ang_vel_rad_s:
            Ideal angular velocity in rad/s.
        true_lin_acc_m_s2:
            Ideal specific force / linear acceleration in m/s^2.

        Returns
        -------
        dict
            Keys ``quat_xyzw``, ``ang_vel_rad_s``, ``lin_acc_m_s2``,
            ``orient_cov_9``, ``ang_vel_cov_9``, ``lin_acc_cov_9``,
            ``att_err_deg``, ``gyro_bias_rad_s`` and ``accel_bias_m_s2``.
        """

        stamp = _as_finite_scalar(stamp_s, "stamp_s")
        true_quat = _normalize_quat(true_quat_xyzw)
        true_ang_vel = self._as_vec3(true_ang_vel_rad_s, "true_ang_vel_rad_s")
        true_lin_acc = self._as_vec3(true_lin_acc_m_s2, "true_lin_acc_m_s2")

        if self._last_stamp_s is None:
            dt = self._nominal_dt
        else:
            dt = stamp - self._last_stamp_s
            if dt <= 0.0:
                raise ValueError(
                    f"stamp_s must increase strictly; got {stamp} after {self._last_stamp_s}"
                )

        profile = self.profile

        # Bias random walk: one independent increment per sample interval.
        if profile.gyro_rw_rad_s_per_sqrt_s > 0.0:
            self._gyro_bias_rad_s = self._gyro_bias_rad_s + (
                profile.gyro_rw_rad_s_per_sqrt_s
                * math.sqrt(dt)
                * self._rng.standard_normal(3)
            )
        if profile.accel_rw_m_s2_per_sqrt_s > 0.0:
            self._accel_bias_m_s2 = self._accel_bias_m_s2 + (
                profile.accel_rw_m_s2_per_sqrt_s
                * math.sqrt(dt)
                * self._rng.standard_normal(3)
            )

        # First-order Gauss-Markov attitude-output error.  This is a smooth
        # Ornstein-Uhlenbeck-like process with stationary standard deviation
        # equal to the configured roll/pitch/yaw values.
        sigma_rad = np.radians(
            np.array(
                (
                    profile.roll_pitch_err_std_deg,
                    profile.roll_pitch_err_std_deg,
                    profile.yaw_err_std_deg,
                ),
                dtype=np.float64,
            )
        )
        phi = math.exp(-dt / profile.att_corr_time_s)
        sigma_drive = sigma_rad * math.sqrt(max(0.0, 1.0 - phi * phi))
        self._att_err_rad = phi * self._att_err_rad + sigma_drive * self._rng.standard_normal(3)

        # Measurement = truth + turn-on bias + current bias walk + white noise.
        gyro_measurement = (
            true_ang_vel
            + self._gyro_bias_rad_s
            + profile.gyro_noise_rad_s * self._rng.standard_normal(3)
        )
        accel_measurement = (
            true_lin_acc
            + self._accel_bias_m_s2
            + profile.accel_noise_m_s2 * self._rng.standard_normal(3)
        )

        # Right-multiply the attitude perturbation: R_meas = R_true * dR.
        att_quat = _euler_zyx_to_quat_xyzw(
            float(self._att_err_rad[0]),
            float(self._att_err_rad[1]),
            float(self._att_err_rad[2]),
        )
        measured_quat = _normalize_quat(
            _quat_multiply_xyzw(true_quat, att_quat), field="measured_quat_xyzw"
        )

        orient_variances = sigma_rad * sigma_rad
        ang_vel_variances = np.full(3, profile.gyro_noise_rad_s**2, dtype=np.float64)
        lin_acc_variances = np.full(3, profile.accel_noise_m_s2**2, dtype=np.float64)

        output = {
            "quat_xyzw": measured_quat,
            "ang_vel_rad_s": gyro_measurement,
            "lin_acc_m_s2": accel_measurement,
            "orient_cov_9": _diag_cov_9(orient_variances),
            "ang_vel_cov_9": _diag_cov_9(ang_vel_variances),
            "lin_acc_cov_9": _diag_cov_9(lin_acc_variances),
            "att_err_deg": np.degrees(self._att_err_rad),
            "gyro_bias_rad_s": self._gyro_bias_rad_s.copy(),
            "accel_bias_m_s2": self._accel_bias_m_s2.copy(),
        }

        self._last_stamp_s = stamp
        return output


__all__ = [
    "MG_TO_M_S2",
    "MAX_ACCEL_BIAS_MG",
    "MAX_GYRO_BIAS_DEG_S",
    "PRESET_IMU_PROFILES",
    "PayloadImuProfile",
    "PayloadImuSimulator",
]