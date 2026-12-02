#!/usr/bin/env python3
"""Unit tests for the self-contained RTK/GNSS model.

Run from this directory with::

    python3 -m unittest -v test_rtk_gnss_model
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

# Make the sibling package importable without requiring a catkin build.
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from callis_sim.rtk_gnss_model import (  # noqa: E402
    PRESET_PROFILES,
    RtkGnssProfile,
    RtkGnssSimulator,
    enu_to_wgs84,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_yaw,
    wgs84_to_enu,
)


IDENTITY_QUAT = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
ORIGIN_LLA = (34.265, 108.954, 410.0)


def quaternion_from_euler_zyx(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return the body-to-ENU quaternion for ZYX Euler angles."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ],
        dtype=np.float64,
    )


def quiet_profile(**overrides) -> RtkGnssProfile:
    """A profile with every noise source disabled by default."""
    values = dict(
        name="quiet",
        rate_hz=10.0,
        xy_std_m=0.0,
        z_std_m=0.0,
        heading_std_deg=0.0,
        vel_std_mps=0.0,
        rw_xy_m_per_sqrt_s=0.0,
        rw_z_m_per_sqrt_s=0.0,
        max_rw_xy_m=0.0,
        max_rw_z_m=0.0,
        outlier_prob=0.0,
        outlier_std_m=0.0,
        fix_status=2,
        satellites_visible=18,
    )
    values.update(overrides)
    return RtkGnssProfile(**values)


def wrap_angle(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


class Wgs84EnuConversionTest(unittest.TestCase):
    def test_enu_wgs84_round_trip_is_sub_micrometre(self):
        origins = [
            ORIGIN_LLA,
            (0.0, 0.0, 0.0),
            (89.9, 179.9, 1000.0),
            (-45.0, -120.0, 8500.0),
        ]
        offsets = [
            np.array([0.0, 0.0, 0.0]),
            np.array([1234.5, -678.9, 321.0]),
            np.array([-3000.0, 2000.0, -400.0]),
            np.array([0.05, -0.07, 0.11]),
        ]

        for origin in origins:
            for offset in offsets:
                with self.subTest(origin=origin, offset=offset):
                    lat, lon, alt = enu_to_wgs84(*offset, *origin)
                    recovered = wgs84_to_enu(lat, lon, alt, *origin)
                    error_m = float(np.linalg.norm(recovered - offset))
                    self.assertLess(error_m, 1.0e-6)

    def test_wgs84_enu_wgs84_round_trip_is_sub_micrometre(self):
        origin = (34.265, 108.954, 410.0)
        target = (34.2912345, 108.9812345, 927.5)
        enu = wgs84_to_enu(*target, *origin)
        lat, lon, alt = enu_to_wgs84(*enu, *origin)
        recovered_enu = wgs84_to_enu(lat, lon, alt, *origin)

        self.assertGreater(np.linalg.norm(enu), 1000.0)
        self.assertLess(np.linalg.norm(recovered_enu - enu), 1.0e-6)
        self.assertAlmostEqual(lat, target[0], places=12)
        self.assertAlmostEqual(lon, target[1], places=12)
        self.assertAlmostEqual(alt, target[2], places=6)

    def test_origin_maps_to_zero(self):
        np.testing.assert_allclose(
            wgs84_to_enu(*ORIGIN_LLA, *ORIGIN_LLA), np.zeros(3), atol=1.0e-9
        )


class LeverArmAndAttitudeTest(unittest.TestCase):
    def test_large_attitude_lever_arm_position_and_velocity(self):
        lever = np.array([-0.18, 0.14, 0.14])
        secondary = np.array([-0.18, -0.14, 0.14])
        simulator = RtkGnssSimulator(
            lever_arm_base_xyz=lever,
            secondary_antenna_base_xyz=secondary,
            seed=7,
            custom_profile=quiet_profile(),
        )

        roll = math.radians(35.0)
        pitch = math.radians(-27.0)
        yaw = math.radians(137.0)
        quat = quaternion_from_euler_zyx(roll, pitch, yaw)
        rotation = quaternion_to_rotation_matrix(quat)

        base_pos = np.array([1234.5, -678.9, 321.0])
        base_vel = np.array([4.2, -2.1, 0.8])
        omega_body = np.array([0.31, -0.47, 0.82])
        expected_ant = base_pos + rotation @ lever
        expected_vel = base_vel + rotation @ np.cross(omega_body, lever)
        expected_secondary = base_pos + rotation @ secondary

        measurement = simulator.simulate_measurement(
            0.0, base_pos, quat, base_vel, omega_body
        )

        np.testing.assert_allclose(
            measurement["true_ant_enu"], expected_ant, atol=1.0e-10
        )
        np.testing.assert_allclose(
            measurement["true_ant_vel_enu"], expected_vel, atol=1.0e-10
        )
        np.testing.assert_allclose(
            measurement["secondary_ant_enu"], expected_secondary, atol=1.0e-10
        )
        np.testing.assert_allclose(
            measurement["enu_pos"], expected_ant, atol=1.0e-10
        )
        np.testing.assert_allclose(
            measurement["enu_vel"], expected_vel, atol=1.0e-10
        )
        self.assertAlmostEqual(
            wrap_angle(measurement["heading_true_rad"] - yaw), 0.0, places=12
        )
        self.assertAlmostEqual(
            rotation_matrix_to_yaw(rotation), yaw, places=12
        )
        self.assertAlmostEqual(
            RtkGnssSimulator.rotation_matrix_to_yaw(rotation), yaw, places=12
        )
        np.testing.assert_allclose(
            RtkGnssSimulator.quaternion_to_rotation_matrix(quat),
            rotation,
            atol=1.0e-15,
        )

    def test_heading_quaternion_contains_only_yaw(self):
        yaw = math.radians(-152.0)
        quat = quaternion_from_euler_zyx(
            math.radians(18.0), math.radians(22.0), yaw
        )
        simulator = RtkGnssSimulator(
            seed=1, custom_profile=quiet_profile()
        )
        measurement = simulator.simulate_measurement(
            0.0, np.zeros(3), quat, np.zeros(3)
        )
        heading_quat = measurement["heading_quat_xyzw"]

        np.testing.assert_allclose(heading_quat[:2], 0.0, atol=1.0e-15)
        reconstructed = 2.0 * math.atan2(
            float(heading_quat[2]), float(heading_quat[3])
        )
        self.assertAlmostEqual(
            wrap_angle(reconstructed - measurement["heading_rad"]),
            0.0,
            places=12,
        )
        self.assertAlmostEqual(
            wrap_angle(reconstructed - yaw), 0.0, places=12
        )


class HeadingAccuracyTest(unittest.TestCase):
    def test_dual_antenna_heading_noise_matches_profile(self):
        heading_std_deg = 0.20
        base_yaw = math.radians(20.0)
        profile = quiet_profile(heading_std_deg=heading_std_deg)
        simulator = RtkGnssSimulator(
            seed=2024, custom_profile=profile
        )
        base_quat = quaternion_from_euler_zyx(0.0, 0.0, base_yaw)

        residuals = []
        for _ in range(5000):
            measurement = simulator.simulate_measurement(
                0.0, np.zeros(3), base_quat, np.zeros(3)
            )
            residuals.append(
                wrap_angle(
                    measurement["heading_rad"]
                    - measurement["heading_true_rad"]
                )
            )
            quat = measurement["heading_quat_xyzw"]
            reconstructed = 2.0 * math.atan2(
                float(quat[2]), float(quat[3])
            )
            self.assertAlmostEqual(
                wrap_angle(reconstructed - measurement["heading_rad"]),
                0.0,
                places=12,
            )

        measured_std = float(np.std(residuals, ddof=1))
        expected_std = math.radians(heading_std_deg)
        self.assertLess(abs(measured_std / expected_std - 1.0), 0.05)
        self.assertAlmostEqual(
            float(np.mean(residuals)), 0.0, delta=0.25 * expected_std
        )


class ProfileStatisticsTest(unittest.TestCase):
    def test_preset_position_velocity_and_heading_statistics(self):
        sample_count = 4500
        for index, profile_name in enumerate(
            ("rtk_fix", "rtk_float", "standalone")
        ):
            preset = PRESET_PROFILES[profile_name]
            simulator = RtkGnssSimulator(
                profile_name=profile_name,
                seed=100 + index,
            )

            pos_errors = []
            vel_errors = []
            heading_errors = []
            for sample in range(sample_count):
                stamp = sample / preset.rate_hz
                measurement = simulator.simulate_measurement(
                    stamp, np.zeros(3), IDENTITY_QUAT, np.zeros(3)
                )
                # Remove the (deliberately included) fly-points and the
                # simulator's published random-walk state so that the
                # remaining error is exactly the white measurement noise.
                if measurement["is_outlier"]:
                    continue
                pos_errors.append(
                    measurement["enu_pos"]
                    - measurement["true_ant_enu"]
                    - measurement["random_walk_enu"]
                )
                vel_errors.append(
                    measurement["enu_vel"]
                    - measurement["true_ant_vel_enu"]
                )
                heading_errors.append(
                    wrap_angle(
                        measurement["heading_rad"]
                        - measurement["heading_true_rad"]
                    )
                )

            pos_errors = np.asarray(pos_errors)
            vel_errors = np.asarray(vel_errors)
            heading_errors = np.asarray(heading_errors)
            expected_std = np.array(
                [preset.xy_std_m, preset.xy_std_m, preset.z_std_m]
            )
            measured_std = np.std(pos_errors, axis=0, ddof=1)
            vel_std = np.std(vel_errors, axis=0, ddof=1)
            heading_std = float(np.std(heading_errors, ddof=1))
            expected_heading_std = math.radians(preset.heading_std_deg)

            with self.subTest(profile=profile_name):
                np.testing.assert_allclose(
                    measured_std / expected_std,
                    np.ones(3),
                    rtol=0.07,
                    atol=0.0,
                )
                np.testing.assert_allclose(
                    vel_std / preset.vel_std_mps,
                    np.ones(3),
                    rtol=0.07,
                    atol=0.0,
                )
                self.assertLess(
                    abs(heading_std / expected_heading_std - 1.0), 0.07
                )

                measurement = simulator.simulate_measurement(
                    0.0, np.zeros(3), IDENTITY_QUAT, np.zeros(3)
                )
                expected_cov = np.diag(
                    [
                        preset.xy_std_m ** 2,
                        preset.xy_std_m ** 2,
                        preset.z_std_m ** 2,
                    ]
                )
                np.testing.assert_allclose(
                    measurement["pos_cov_9"].reshape(3, 3),
                    expected_cov,
                    atol=0.0,
                )
                self.assertAlmostEqual(
                    measurement["heading_var_rad2"],
                    expected_heading_std ** 2,
                    places=15,
                )
                self.assertEqual(
                    measurement["fix_status"], preset.fix_status
                )
                self.assertEqual(
                    measurement["satellites_visible"],
                    preset.satellites_visible,
                )

    def test_random_walk_is_bounded(self):
        profile = quiet_profile(
            rw_xy_m_per_sqrt_s=2.0,
            rw_z_m_per_sqrt_s=3.0,
            max_rw_xy_m=0.02,
            max_rw_z_m=0.03,
        )
        simulator = RtkGnssSimulator(seed=11, custom_profile=profile)
        max_xy = 0.0
        max_z = 0.0
        for index in range(500):
            measurement = simulator.simulate_measurement(
                float(index), np.zeros(3), IDENTITY_QUAT, np.zeros(3)
            )
            random_walk = measurement["random_walk_enu"]
            max_xy = max(max_xy, float(np.linalg.norm(random_walk[:2])))
            max_z = max(max_z, abs(float(random_walk[2])))

        self.assertLessEqual(max_xy, profile.max_rw_xy_m + 1.0e-12)
        self.assertLessEqual(max_z, profile.max_rw_z_m + 1.0e-12)
        self.assertGreater(max_xy, 0.0)
        self.assertGreater(max_z, 0.0)


class DeterminismAndDegradationTest(unittest.TestCase):
    @staticmethod
    def _run_sequence(seed: int):
        simulator = RtkGnssSimulator(profile_name="rtk_float", seed=seed)
        outputs = []
        for index in range(40):
            stamp = 0.1 * index
            quat = quaternion_from_euler_zyx(
                math.radians(3.0),
                math.radians(-4.0),
                math.radians(0.5 * index),
            )
            outputs.append(
                simulator.simulate_measurement(
                    stamp,
                    np.array([10.0, -20.0, 30.0]),
                    quat,
                    np.array([1.0, 2.0, 0.1]),
                    np.array([0.01, -0.02, 0.03]),
                )
            )
        return outputs

    def test_same_seed_is_bitwise_reproducible(self):
        first = self._run_sequence(12345)
        second = self._run_sequence(12345)
        self.assertEqual(len(first), len(second))
        for left, right in zip(first, second):
            for key in (
                "enu_pos",
                "enu_vel",
                "pos_cov_9",
                "heading_quat_xyzw",
                "true_ant_enu",
                "true_ant_vel_enu",
                "random_walk_enu",
            ):
                np.testing.assert_array_equal(left[key], right[key])
            self.assertEqual(left["wgs84"], right["wgs84"])
            self.assertEqual(left["heading_rad"], right["heading_rad"])
            self.assertEqual(left["fix_status"], right["fix_status"])
            self.assertEqual(left["is_outlier"], right["is_outlier"])

    def test_different_seed_changes_measurements(self):
        first = self._run_sequence(1)
        second = self._run_sequence(2)
        differences = [
            abs(a["heading_rad"] - b["heading_rad"])
            for a, b in zip(first, second)
        ]
        self.assertGreater(max(differences), 1.0e-8)

    def test_degraded_profile_switches_to_float_only_in_window(self):
        profile = PRESET_PROFILES["degraded_test"]
        self.assertTrue(profile.degradation_windows)
        start, end, replacement = profile.degradation_windows[0]
        self.assertEqual(replacement, "rtk_float")

        simulator = RtkGnssSimulator(
            profile_name="degraded_test", seed=9
        )
        before = simulator.simulate_measurement(
            max(0.0, start - 0.2),
            np.zeros(3),
            IDENTITY_QUAT,
            np.zeros(3),
        )
        during = simulator.simulate_measurement(
            0.5 * (start + end),
            np.zeros(3),
            IDENTITY_QUAT,
            np.zeros(3),
        )
        after = simulator.simulate_measurement(
            end,
            np.zeros(3),
            IDENTITY_QUAT,
            np.zeros(3),
        )

        self.assertEqual(before["fix_status"], 2)
        self.assertEqual(before["satellites_visible"], 18)
        self.assertEqual(during["fix_status"], 1)
        self.assertEqual(during["satellites_visible"], 14)
        self.assertEqual(during["profile_name"], "rtk_float")
        self.assertAlmostEqual(
            during["heading_var_rad2"],
            math.radians(0.45) ** 2,
            places=15,
        )
        self.assertEqual(after["fix_status"], 2)
        self.assertEqual(after["profile_name"], "degraded_test")

    def test_fly_points_are_injected_when_configured(self):
        profile = quiet_profile(
            outlier_prob=1.0, outlier_std_m=2.5
        )
        simulator = RtkGnssSimulator(seed=77, custom_profile=profile)
        errors = []
        for _ in range(300):
            measurement = simulator.simulate_measurement(
                0.0, np.zeros(3), IDENTITY_QUAT, np.zeros(3)
            )
            self.assertTrue(measurement["is_outlier"])
            errors.append(
                float(
                    np.linalg.norm(
                        measurement["enu_pos"]
                        - measurement["true_ant_enu"]
                    )
                )
            )
        median_error = float(np.median(errors))
        self.assertGreater(median_error, 2.0)
        self.assertLess(median_error, 8.0)


class PresetDefinitionTest(unittest.TestCase):
    def test_required_presets_and_rates(self):
        for name in ("rtk_fix", "rtk_float", "standalone", "degraded_test"):
            self.assertIn(name, PRESET_PROFILES)
            self.assertGreater(PRESET_PROFILES[name].rate_hz, 1.0)
            self.assertEqual(PRESET_PROFILES[name].name, name)

    def test_rtk_fix_values(self):
        profile = PRESET_PROFILES["rtk_fix"]
        self.assertEqual(profile.rate_hz, 10.0)
        self.assertEqual(profile.xy_std_m, 0.015)
        self.assertEqual(profile.z_std_m, 0.025)
        self.assertEqual(profile.heading_std_deg, 0.15)
        self.assertEqual(profile.vel_std_mps, 0.02)
        self.assertEqual(profile.rw_xy_m_per_sqrt_s, 0.002)
        self.assertEqual(profile.rw_z_m_per_sqrt_s, 0.004)
        self.assertEqual(profile.max_rw_xy_m, 0.02)
        self.assertEqual(profile.max_rw_z_m, 0.03)
        self.assertEqual(profile.outlier_prob, 0.0)
        self.assertEqual(profile.fix_status, 2)
        self.assertEqual(profile.satellites_visible, 18)


if __name__ == "__main__":
    unittest.main(verbosity=2)
