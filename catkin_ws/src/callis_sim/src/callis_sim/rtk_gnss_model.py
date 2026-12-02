"""RTK / GNSS position and dual-antenna heading simulator.

This module is intentionally self-contained: it depends only on the Python
standard library and NumPy.  All poses use the following conventions:

* ENU axes are ``(east, north, up)`` in metres, relative to ``origin_lla``.
* Quaternions are ``[x, y, z, w]`` and rotate body-frame vectors into ENU.
* Yaw follows the ENU rotation-matrix convention:
  ``yaw = atan2(R[1, 0], R[0, 0])`` (radians).
* Lever arms are expressed in the body frame, in metres.

The simulator models white measurement noise, a bounded random walk, optional
position fly-points/outliers, and time-windowed profile degradation.  It is
deterministic for a fixed seed and call sequence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# WGS84 constants
# ---------------------------------------------------------------------------
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_B = WGS84_A * (1.0 - WGS84_F)
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def _wrap_angle(angle_rad: float) -> float:
    """Wrap an angle to ``[-pi, pi)``."""
    return (float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi


def _as_vector3(value: Any, name: str) -> np.ndarray:
    """Return a finite float64 vector with exactly three elements."""
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size != 3:
        raise ValueError(f"{name} must contain exactly 3 values")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr.copy()


def _geodetic_to_ecef(
    lat_deg: float, lon_deg: float, alt_m: float
) -> np.ndarray:
    """Convert WGS84 geodetic coordinates to ECEF metres."""
    lat = math.radians(float(lat_deg))
    lon = math.radians(float(lon_deg))
    alt = float(alt_m)

    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_lon = math.sin(lon)
    cos_lon = math.cos(lon)

    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    x = (n + alt) * cos_lat * cos_lon
    y = (n + alt) * cos_lat * sin_lon
    z = (n * (1.0 - WGS84_E2) + alt) * sin_lat
    return np.array([x, y, z], dtype=np.float64)


def _ecef_to_geodetic(ecef_xyz: np.ndarray) -> Tuple[float, float, float]:
    """Convert ECEF metres to WGS84 geodetic coordinates.

    The latitude iteration uses the ellipsoid normal and converges to machine
    precision for terrestrial altitudes.  A polar fallback avoids division by
    ``cos(latitude)`` on the Earth's rotation axis.
    """
    x, y, z = (float(v) for v in _as_vector3(ecef_xyz, "ecef_xyz"))
    lon = math.atan2(y, x)
    p = math.hypot(x, y)

    if p < 1.0e-12:
        lat = math.copysign(0.5 * math.pi, z)
        alt = abs(z) - WGS84_B
        return math.degrees(lat), math.degrees(lon), alt

    # A good initial latitude for the iterative solution.
    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    for _ in range(15):
        sin_lat = math.sin(lat)
        cos_lat = math.cos(lat)
        n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
        # Height above the ellipsoid, projected on the ellipsoid normal.
        alt = (
            p * cos_lat
            + z * sin_lat
            - WGS84_A * math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
        )
        lat_new = math.atan2(
            z, p * (1.0 - WGS84_E2 * n / (n + alt))
        )
        if abs(lat_new - lat) < 1.0e-15:
            lat = lat_new
            break
        lat = lat_new

    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    if abs(cos_lat) > 1.0e-10:
        alt = p / cos_lat - n
    else:  # pragma: no cover - only reachable very close to a pole
        alt = abs(z) / max(abs(sin_lat), 1.0e-15) - n * (1.0 - WGS84_E2)
    return math.degrees(lat), math.degrees(lon), float(alt)


def _enu_to_ecef(
    e: float,
    n: float,
    u: float,
    origin_lat_deg: float,
    origin_lon_deg: float,
    origin_alt_m: float,
) -> np.ndarray:
    """Rotate a local ENU offset into ECEF and add the origin ECEF."""
    lat0 = math.radians(float(origin_lat_deg))
    lon0 = math.radians(float(origin_lon_deg))
    sin_lat = math.sin(lat0)
    cos_lat = math.cos(lat0)
    sin_lon = math.sin(lon0)
    cos_lon = math.cos(lon0)

    e = float(e)
    n = float(n)
    u = float(u)
    dx = -sin_lon * e - sin_lat * cos_lon * n + cos_lat * cos_lon * u
    dy = cos_lon * e - sin_lat * sin_lon * n + cos_lat * sin_lon * u
    dz = cos_lat * n + sin_lat * u
    return _geodetic_to_ecef(
        origin_lat_deg, origin_lon_deg, origin_alt_m
    ) + np.array([dx, dy, dz], dtype=np.float64)


def enu_to_wgs84(
    e: float,
    n: float,
    u: float,
    origin_lat_deg: float,
    origin_lon_deg: float,
    origin_alt_m: float,
) -> Tuple[float, float, float]:
    """Convert an ENU offset to WGS84 ``(lat_deg, lon_deg, alt_m)``.

    The conversion is exact for the WGS84 ellipsoid in the sense that it uses
    full ECEF geodetic/ENU rotations; the only approximation is floating-point
    arithmetic.
    """
    ecef = _enu_to_ecef(
        e, n, u, origin_lat_deg, origin_lon_deg, origin_alt_m
    )
    return _ecef_to_geodetic(ecef)


def wgs84_to_enu(
    lat_deg: float,
    lon_deg: float,
    alt_m: float,
    origin_lat_deg: float,
    origin_lon_deg: float,
    origin_alt_m: float,
) -> np.ndarray:
    """Convert WGS84 coordinates to an ENU offset from the given origin."""
    lat0 = math.radians(float(origin_lat_deg))
    lon0 = math.radians(float(origin_lon_deg))
    origin_ecef = _geodetic_to_ecef(
        origin_lat_deg, origin_lon_deg, origin_alt_m
    )
    target_ecef = _geodetic_to_ecef(lat_deg, lon_deg, alt_m)
    dx, dy, dz = target_ecef - origin_ecef

    sin_lat = math.sin(lat0)
    cos_lat = math.cos(lat0)
    sin_lon = math.sin(lon0)
    cos_lon = math.cos(lon0)

    east = -sin_lon * dx + cos_lon * dy
    north = (
        -sin_lat * cos_lon * dx
        - sin_lat * sin_lon * dy
        + cos_lat * dz
    )
    up = (
        cos_lat * cos_lon * dx
        + cos_lat * sin_lon * dy
        + sin_lat * dz
    )
    return np.array([east, north, up], dtype=np.float64)


# ---------------------------------------------------------------------------
# GNSS profiles
# ---------------------------------------------------------------------------
@dataclass
class RtkGnssProfile:
    """Noise and status configuration for one RTK/GNSS operating mode.

    Standard deviations are per ENU axis.  ``rw_*`` are random-walk diffusion
    coefficients in ``m / sqrt(s)`` and are clipped by ``max_rw_*``.

    ``degradation_windows`` is an optional sequence of
    ``(start_s, end_s, replacement)`` tuples.  The window is half-open
    ``[start_s, end_s)``.  ``replacement`` may be a preset name, a profile
    instance, or a mapping of field overrides.  This is what allows the
    ``degraded_test`` profile to fall back to ``rtk_float`` for a short time
    window without changing the rest of the simulation API.
    """

    name: str
    rate_hz: float = 10.0
    xy_std_m: float = 0.015
    z_std_m: float = 0.025
    heading_std_deg: float = 0.15
    vel_std_mps: float = 0.02
    rw_xy_m_per_sqrt_s: float = 0.002
    rw_z_m_per_sqrt_s: float = 0.004
    max_rw_xy_m: float = 0.02
    max_rw_z_m: float = 0.03
    outlier_prob: float = 0.0
    outlier_std_m: float = 0.0
    fix_status: int = 2
    satellites_visible: int = 18
    degradation_windows: Tuple[Tuple[float, float, Any], ...] = field(
        default_factory=tuple
    )

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        scalar_nonnegative = (
            "rate_hz",
            "xy_std_m",
            "z_std_m",
            "heading_std_deg",
            "vel_std_mps",
            "rw_xy_m_per_sqrt_s",
            "rw_z_m_per_sqrt_s",
            "max_rw_xy_m",
            "max_rw_z_m",
            "outlier_std_m",
        )
        for attr in scalar_nonnegative:
            value = float(getattr(self, attr))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{attr} must be finite and non-negative")
        if float(self.rate_hz) <= 0.0:
            raise ValueError("rate_hz must be positive")
        if not (0.0 <= float(self.outlier_prob) <= 1.0):
            raise ValueError("outlier_prob must be within [0, 1]")
        if int(self.fix_status) not in (-1, 0, 1, 2):
            raise ValueError("fix_status must be one of -1, 0, 1, 2")
        if int(self.satellites_visible) < 0:
            raise ValueError("satellites_visible must be non-negative")

        windows = tuple(self.degradation_windows)
        normalized = []
        for window in windows:
            if len(window) < 2:
                raise ValueError(
                    "degradation window must be (start_s, end_s, replacement)"
                )
            start, end = float(window[0]), float(window[1])
            if not math.isfinite(start) or not math.isfinite(end):
                raise ValueError("degradation window bounds must be finite")
            if end < start:
                raise ValueError("degradation window end must be >= start")
            replacement_spec = window[2] if len(window) > 2 else "rtk_float"
            normalized.append((start, end, replacement_spec))
        self.degradation_windows = tuple(normalized)


PRESET_PROFILES: Dict[str, RtkGnssProfile] = {
    "rtk_fix": RtkGnssProfile(
        name="rtk_fix",
        rate_hz=10.0,
        xy_std_m=0.015,
        z_std_m=0.025,
        heading_std_deg=0.15,
        vel_std_mps=0.02,
        rw_xy_m_per_sqrt_s=0.002,
        rw_z_m_per_sqrt_s=0.004,
        max_rw_xy_m=0.02,
        max_rw_z_m=0.03,
        outlier_prob=0.0,
        outlier_std_m=0.0,
        fix_status=2,
        satellites_visible=18,
    ),
    "rtk_float": RtkGnssProfile(
        name="rtk_float",
        rate_hz=10.0,
        xy_std_m=0.25,
        z_std_m=0.40,
        heading_std_deg=0.45,
        vel_std_mps=0.08,
        rw_xy_m_per_sqrt_s=0.03,
        rw_z_m_per_sqrt_s=0.05,
        max_rw_xy_m=0.5,
        max_rw_z_m=0.8,
        outlier_prob=0.005,
        outlier_std_m=2.0,
        fix_status=1,
        satellites_visible=14,
    ),
    "standalone": RtkGnssProfile(
        name="standalone",
        rate_hz=5.0,
        xy_std_m=1.2,
        z_std_m=2.0,
        heading_std_deg=1.0,
        vel_std_mps=0.15,
        rw_xy_m_per_sqrt_s=0.08,
        rw_z_m_per_sqrt_s=0.12,
        max_rw_xy_m=1.8,
        max_rw_z_m=3.0,
        outlier_prob=0.01,
        outlier_std_m=8.0,
        fix_status=0,
        satellites_visible=13,
    ),
    # Same nominal accuracy as rtk_fix, with a short scheduled float window and
    # a 1 % position fly-point probability for robustness tests.
    "degraded_test": RtkGnssProfile(
        name="degraded_test",
        rate_hz=10.0,
        xy_std_m=0.015,
        z_std_m=0.025,
        heading_std_deg=0.15,
        vel_std_mps=0.02,
        rw_xy_m_per_sqrt_s=0.002,
        rw_z_m_per_sqrt_s=0.004,
        max_rw_xy_m=0.02,
        max_rw_z_m=0.03,
        outlier_prob=0.01,
        outlier_std_m=2.0,
        fix_status=2,
        satellites_visible=18,
        degradation_windows=((5.0, 7.0, "rtk_float"),),
    ),
}


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------
def quaternion_to_rotation_matrix(q_xyzw: Any) -> np.ndarray:
    """Return the body-to-world rotation matrix for ``[x, y, z, w]``."""
    q = np.asarray(q_xyzw, dtype=np.float64).reshape(-1)
    if q.size != 4:
        raise ValueError("q_xyzw must contain exactly 4 values")
    if not np.all(np.isfinite(q)):
        raise ValueError("q_xyzw must contain only finite values")
    norm = float(np.linalg.norm(q))
    if norm < 1.0e-15:
        raise ValueError("q_xyzw must not be the zero quaternion")
    x, y, z, w = (float(v) / norm for v in q)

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


def rotation_matrix_to_yaw(rotation_matrix: Any) -> float:
    """Extract ENU yaw from a 3x3 body-to-world rotation matrix."""
    rot = np.asarray(rotation_matrix, dtype=np.float64)
    if rot.shape != (3, 3):
        raise ValueError("rotation_matrix must have shape (3, 3)")
    return float(math.atan2(rot[1, 0], rot[0, 0]))


class RtkGnssSimulator:
    """Simulate an RTK/GNSS receiver with a primary and secondary antenna.

    Parameters
    ----------
    profile_name:
        Key in :data:`PRESET_PROFILES`, or the name used when
        ``custom_profile`` is supplied as a mapping.
    origin_lla:
        WGS84 origin ``(lat_deg, lon_deg, alt_m)`` for the ENU frame.
    lever_arm_base_xyz:
        Primary antenna position in the base body frame (metres).
    secondary_antenna_base_xyz:
        Secondary antenna position in the base body frame (metres).
    seed:
        Seed for the NumPy ``Generator``; equal seeds and call sequences give
        identical measurements.
    custom_profile:
        Optional :class:`RtkGnssProfile` or mapping of profile fields.

    The output of :meth:`simulate_measurement` includes aliases intended to
    make downstream integration straightforward; the required keys are
    ``wgs84``, ``enu_pos``, ``enu_vel``, ``pos_cov_9``, ``heading_rad``,
    ``heading_quat_xyzw``, ``heading_var_rad2``, ``fix_status``,
    ``satellites_visible``, and ``true_ant_enu``.
    """

    @staticmethod
    def quaternion_to_rotation_matrix(q_xyzw: Any) -> np.ndarray:
        """Class-level access to :func:`quaternion_to_rotation_matrix`."""
        return quaternion_to_rotation_matrix(q_xyzw)

    @staticmethod
    def rotation_matrix_to_yaw(rotation_matrix: Any) -> float:
        """Class-level access to :func:`rotation_matrix_to_yaw`."""
        return rotation_matrix_to_yaw(rotation_matrix)

    def __init__(
        self,
        profile_name: str = "rtk_fix",
        origin_lla: Sequence[float] = (34.265, 108.954, 410.0),
        lever_arm_base_xyz: Sequence[float] = (-0.18, 0.14, 0.14),
        secondary_antenna_base_xyz: Sequence[float] = (-0.18, -0.14, 0.14),
        seed: Optional[int] = 42,
        custom_profile: Optional[Any] = None,
    ) -> None:
        self.profile_name = str(profile_name)
        if custom_profile is None:
            if self.profile_name not in PRESET_PROFILES:
                raise ValueError(
                    f"unknown profile {self.profile_name!r}; "
                    f"available: {sorted(PRESET_PROFILES)}"
                )
            self.profile = PRESET_PROFILES[self.profile_name]
        elif isinstance(custom_profile, RtkGnssProfile):
            self.profile = custom_profile
        elif isinstance(custom_profile, Mapping):
            custom_fields = dict(custom_profile)
            custom_fields.setdefault("name", self.profile_name)
            self.profile = RtkGnssProfile(**custom_fields)
        else:
            raise TypeError(
                "custom_profile must be an RtkGnssProfile or a mapping"
            )

        origin = np.asarray(origin_lla, dtype=np.float64).reshape(-1)
        if origin.size != 3 or not np.all(np.isfinite(origin)):
            raise ValueError("origin_lla must contain 3 finite values")
        self.origin_lla = tuple(float(v) for v in origin)
        self.origin_ecef = _geodetic_to_ecef(*self.origin_lla)

        self.lever_arm_base_xyz = _as_vector3(
            lever_arm_base_xyz, "lever_arm_base_xyz"
        )
        self.secondary_antenna_base_xyz = _as_vector3(
            secondary_antenna_base_xyz, "secondary_antenna_base_xyz"
        )

        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._last_stamp_s: Optional[float] = None
        self._rw_enu = np.zeros(3, dtype=np.float64)

    # -- state management -------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> "RtkGnssSimulator":
        """Reset RNG and random-walk state, optionally changing the seed."""
        if seed is not None:
            self.seed = seed
        self._rng = np.random.default_rng(self.seed)
        self._last_stamp_s = None
        self._rw_enu = np.zeros(3, dtype=np.float64)
        return self

    def _active_profile(self, stamp_s: float) -> RtkGnssProfile:
        """Return the profile in effect at ``stamp_s``."""
        active = self.profile
        for start, end, replacement_spec in active.degradation_windows:
            if not (start <= stamp_s < end):
                continue
            if isinstance(replacement_spec, RtkGnssProfile):
                active = replacement_spec
            elif isinstance(replacement_spec, Mapping):
                active = replace(active, **dict(replacement_spec))
            elif isinstance(replacement_spec, str):
                if replacement_spec not in PRESET_PROFILES:
                    raise ValueError(
                        f"unknown degradation profile {replacement_spec!r}"
                    )
                active = PRESET_PROFILES[replacement_spec]
            else:
                raise TypeError(
                    "degradation replacement must be a profile, mapping, "
                    "or preset name"
                )
            break
        return active

    # -- measurement generation ------------------------------------------
    def simulate_measurement(
        self,
        stamp_s: float,
        base_pos_enu: np.ndarray,
        base_quat_xyzw: np.ndarray,
        base_vel_enu: np.ndarray,
        base_ang_vel_body: Optional[np.ndarray] = None,
    ) -> dict:
        """Generate one RTK/GNSS measurement.

        Parameters
        ----------
        stamp_s:
            Measurement timestamp in seconds.
        base_pos_enu:
            Base origin position in ENU metres.
        base_quat_xyzw:
            Body-to-ENU quaternion ``[x, y, z, w]``.
        base_vel_enu:
            Base linear velocity in ENU metres/second.
        base_ang_vel_body:
            Optional body-frame angular velocity in rad/s.  When supplied it
            corrects antenna velocity for rigid-body lever-arm rotation.
        """
        stamp = float(stamp_s)
        if not math.isfinite(stamp):
            raise ValueError("stamp_s must be finite")
        base_pos = _as_vector3(base_pos_enu, "base_pos_enu")
        base_vel = _as_vector3(base_vel_enu, "base_vel_enu")
        rot = quaternion_to_rotation_matrix(base_quat_xyzw)

        if base_ang_vel_body is None:
            omega = None
            lever_velocity = np.zeros(3, dtype=np.float64)
        else:
            omega = _as_vector3(base_ang_vel_body, "base_ang_vel_body")
            lever_velocity = rot @ np.cross(omega, self.lever_arm_base_xyz)

        # Rigid lever-arm geometry (exact, in the current attitude).
        lever_offset_enu = rot @ self.lever_arm_base_xyz
        true_ant_enu = base_pos + lever_offset_enu
        true_ant_vel_enu = base_vel + lever_velocity

        secondary_offset_enu = rot @ self.secondary_antenna_base_xyz
        secondary_ant_enu = base_pos + secondary_offset_enu
        antenna_baseline_enu = true_ant_enu - secondary_ant_enu

        # True heading is the body x-axis azimuth.  Using the full attitude
        # matrix is equivalent to projecting the dual-antenna baseline when the
        # installed baseline is horizontal and avoids pitch/roll ambiguity.
        heading_true = rotation_matrix_to_yaw(rot)

        active = self._active_profile(stamp)
        dt = 0.0
        if self._last_stamp_s is not None:
            dt = max(0.0, stamp - self._last_stamp_s)

        # Bounded random walk, advanced by the actual elapsed time.  The first
        # sample establishes the state at that time and does not integrate a
        # fictitious prior interval.
        rw_sigma_xy = float(active.rw_xy_m_per_sqrt_s) * math.sqrt(dt)
        rw_sigma_z = float(active.rw_z_m_per_sqrt_s) * math.sqrt(dt)
        if rw_sigma_xy > 0.0:
            self._rw_enu[:2] += self._rng.normal(0.0, rw_sigma_xy, 2)
        if rw_sigma_z > 0.0:
            self._rw_enu[2] += float(self._rng.normal(0.0, rw_sigma_z))
        if active.max_rw_xy_m > 0.0:
            xy_norm = float(np.linalg.norm(self._rw_enu[:2]))
            if xy_norm > active.max_rw_xy_m:
                self._rw_enu[:2] *= active.max_rw_xy_m / xy_norm
        else:
            self._rw_enu[:2] = 0.0
        if active.max_rw_z_m > 0.0:
            self._rw_enu[2] = float(
                np.clip(
                    self._rw_enu[2],
                    -active.max_rw_z_m,
                    active.max_rw_z_m,
                )
            )
        else:
            self._rw_enu[2] = 0.0

        # White measurement noise plus the current random-walk state.
        xy_std = float(active.xy_std_m)
        z_std = float(active.z_std_m)
        noise_pos = np.array(
            [
                self._rng.normal(0.0, xy_std),
                self._rng.normal(0.0, xy_std),
                self._rng.normal(0.0, z_std),
            ],
            dtype=np.float64,
        )
        measured_enu = true_ant_enu + self._rw_enu + noise_pos

        is_outlier = bool(
            active.outlier_prob > 0.0
            and self._rng.random() < float(active.outlier_prob)
        )
        if is_outlier and active.outlier_std_m > 0.0:
            measured_enu = measured_enu + self._rng.normal(
                0.0, float(active.outlier_std_m), 3
            )

        vel_std = float(active.vel_std_mps)
        measured_vel = true_ant_vel_enu + np.array(
            [
                self._rng.normal(0.0, vel_std),
                self._rng.normal(0.0, vel_std),
                self._rng.normal(0.0, vel_std),
            ],
            dtype=np.float64,
        )

        heading_std_rad = math.radians(float(active.heading_std_deg))
        heading_measured = _wrap_angle(
            heading_true + float(self._rng.normal(0.0, heading_std_rad))
        )
        heading_quat = np.array(
            [
                0.0,
                0.0,
                math.sin(0.5 * heading_measured),
                math.cos(0.5 * heading_measured),
            ],
            dtype=np.float64,
        )

        lat, lon, alt = enu_to_wgs84(
            float(measured_enu[0]),
            float(measured_enu[1]),
            float(measured_enu[2]),
            *self.origin_lla,
        )

        cov = np.diag([xy_std * xy_std, xy_std * xy_std, z_std * z_std])

        # Only advance time after a successful measurement.
        if self._last_stamp_s is None:
            self._last_stamp_s = stamp
        else:
            self._last_stamp_s = max(self._last_stamp_s, stamp)

        return {
            "stamp_s": stamp,
            "profile_name": active.name,
            "rate_hz": float(active.rate_hz),
            "wgs84": (float(lat), float(lon), float(alt)),
            "lat_deg": float(lat),
            "lon_deg": float(lon),
            "alt_m": float(alt),
            "enu_pos": measured_enu,
            "enu_vel": measured_vel,
            "pos_cov_9": cov.reshape(9).copy(),
            "heading_rad": float(heading_measured),
            "heading_quat_xyzw": heading_quat,
            "heading_var_rad2": float(heading_std_rad * heading_std_rad),
            "heading_std_deg": float(active.heading_std_deg),
            "heading_true_rad": float(heading_true),
            "fix_status": int(active.fix_status),
            "satellites_visible": int(active.satellites_visible),
            "true_ant_enu": true_ant_enu,
            "true_ant_vel_enu": true_ant_vel_enu,
            "secondary_ant_enu": secondary_ant_enu,
            "antenna_baseline_enu": antenna_baseline_enu,
            "lever_arm_enu": lever_offset_enu,
            "lever_arm_velocity_enu": lever_velocity,
            "random_walk_enu": self._rw_enu.copy(),
            "is_outlier": is_outlier,
        }


__all__ = [
    "PRESET_PROFILES",
    "RtkGnssProfile",
    "RtkGnssSimulator",
    "enu_to_wgs84",
    "quaternion_to_rotation_matrix",
    "rotation_matrix_to_yaw",
    "wgs84_to_enu",
]
