#!/usr/bin/env python3
"""Unit tests for the Stage H1 payload IMU / attitude error model.

Run from this directory with::

    python3 -m unittest -v test_payload_imu_model
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest

import numpy as np

# Make the sibling catkin package importable without requiring a sourced
# ROS/workspace environment.  This test file intentionally has no ROS deps.
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from callis_sim.payload_imu_model import (  # noqa: E402
    MG_TO_M_S2,
    PRESET_IMU_PROFILES,
    PayloadImuProfile,
    PayloadImuSimulator,
)


def _quat_from_euler_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Small helper for test truth quaternions (ZYX / xyzw convention)."""

    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    quat = np.array(
        (
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ),
        dtype=np.float64,
    )
    return quat / np.linalg.norm(quat)


class TestPresetCompliance(unittest.TestCase):
    def test_required_presets_exist(self) -> None:
        self.assertEqual(
            set(PRESET_IMU_PROFILES),
            {"l2_realtime", "l2_post", "spec_boundary", "ideal"},
        )

    def test_l2_realtime_values(self) -> None:
        profile = PRESET_IMU_PROFILES["l2_realtime"]
        self.assertEqual(profile.rate_hz, 250.0)
        self.assertEqual(profile.gyro_bias_deg_s, (0.08, -0.06, 0.10))
        self.assertEqual(profile.accel_bias_mg, (3.0, -2.5, 4.0))
        self.assertEqual(profile.gyro_noise_rad_s, 0.0005)
        self.assertEqual(profile.accel_noise_m_s2, 0.004)
        self.assertEqual(profile.gyro_rw_rad_s_per_sqrt_s, 1.0e-5)
        self.assertEqual(profile.accel_rw_m_s2_per_sqrt_s, 1.0e-4)
        self.assertEqual(profile.roll_pitch_err_std_deg, 0.05)
        self.assertEqual(profile.yaw_err_std_deg, 0.20)
        self.assertEqual(profile.att_corr_time_s, 25.0)

    def test_post_and_boundary_values(self) -> None:
        post = PRESET_IMU_PROFILES["l2_post"]
        self.assertEqual(post.gyro_bias_deg_s, (0.02, -0.02, 0.03))
        self.assertEqual(post.accel_bias_mg, (1.0, -1.0, 1.5))
        self.assertEqual(post.roll_pitch_err_std_deg, 0.025)
        self.assertEqual(post.yaw_err_std_deg, 0.05)
        self.assertEqual(post.att_corr_time_s, 40.0)

        boundary = PRESET_IMU_PROFILES["spec_boundary"]
        self.assertEqual(boundary.gyro_bias_deg_s, (0.85, -0.75, 0.90))
        self.assertEqual(boundary.accel_bias_mg, (16.0, -15.0, 18.0))
        self.assertEqual(boundary.roll_pitch_err_std_deg, 0.10)
        self.assertEqual(boundary.yaw_err_std_deg, 0.25)

    def test_ideal_is_all_zero(self) -> None:
        ideal = PRESET_IMU_PROFILES["ideal"]
        self.assertEqual(ideal.gyro_bias_deg_s, (0.0, 0.0, 0.0))
        self.assertEqual(ideal.accel_bias_mg, (0.0, 0.0, 0.0))
        self.assertEqual(ideal.gyro_noise_rad_s, 0.0)
        self.assertEqual(ideal.accel_noise_m_s2, 0.0)
        self.assertEqual(ideal.gyro_rw_rad_s_per_sqrt_s, 0.0)
        self.assertEqual(ideal.accel_rw_m_s2_per_sqrt_s, 0.0)
        self.assertEqual(ideal.roll_pitch_err_std_deg, 0.0)
        self.assertEqual(ideal.yaw_err_std_deg, 0.0)

    def test_presets_are_within_procurement_limits(self) -> None:
        for name in PRESET_IMU_PROFILES:
            sim = PayloadImuSimulator(profile_name=name)
            self.assertTrue(sim.is_within_3_3_3_2_spec(), msg=name)

    def test_out_of_spec_profile_requires_explicit_allow(self) -> None:
        bad = PayloadImuProfile(
            name="over_limit",
            gyro_bias_deg_s=(1.2, 0.0, 0.0),
            accel_bias_mg=(0.0, 0.0, 0.0),
        )
        with self.assertRaises(ValueError):
            PayloadImuSimulator(custom_profile=bad)

        allowed = replace(bad, allow_out_of_spec=True)
        sim = PayloadImuSimulator(custom_profile=allowed)
        self.assertFalse(sim.is_within_3_3_3_2_spec())

        accel_bad = PayloadImuProfile(
            name="accel_over_limit",
            accel_bias_mg=(0.0, -21.0, 0.0),
        )
        with self.assertRaises(ValueError):
            PayloadImuSimulator(custom_profile=accel_bad)


class TestIdealAndBiasBehaviour(unittest.TestCase):
    def test_ideal_profile_has_zero_error(self) -> None:
        sim = PayloadImuSimulator(profile_name="ideal", seed=1)
        true_quat = _quat_from_euler_xyz(0.15, -0.25, 0.70)
        true_ang_vel = np.array((0.20, -0.10, 0.05))
        true_lin_acc = np.array((0.30, -0.20, 9.80665))

        for index in range(200):
            out = sim.simulate_sample(
                stamp_s=index / 250.0,
                true_quat_xyzw=true_quat,
                true_ang_vel_rad_s=true_ang_vel,
                true_lin_acc_m_s2=true_lin_acc,
            )
            np.testing.assert_allclose(out["quat_xyzw"], true_quat, atol=1.0e-14)
            np.testing.assert_allclose(out["ang_vel_rad_s"], true_ang_vel, atol=0.0)
            np.testing.assert_allclose(out["lin_acc_m_s2"], true_lin_acc, atol=0.0)
            np.testing.assert_allclose(out["att_err_deg"], np.zeros(3), atol=0.0)
            np.testing.assert_allclose(out["gyro_bias_rad_s"], np.zeros(3), atol=0.0)
            np.testing.assert_allclose(out["accel_bias_m_s2"], np.zeros(3), atol=0.0)
            np.testing.assert_allclose(out["orient_cov_9"], np.zeros(9), atol=0.0)
            np.testing.assert_allclose(out["ang_vel_cov_9"], np.zeros(9), atol=0.0)
            np.testing.assert_allclose(out["lin_acc_cov_9"], np.zeros(9), atol=0.0)
            self.assertAlmostEqual(float(np.linalg.norm(out["quat_xyzw"])), 1.0, places=14)

    def test_gyro_and_accel_bias_are_added_exactly(self) -> None:
        profile = PayloadImuProfile(
            name="bias_only",
            gyro_bias_deg_s=(0.4, -0.2, 0.1),
            accel_bias_mg=(10.0, -5.0, 2.0),
            gyro_noise_rad_s=0.0,
            accel_noise_m_s2=0.0,
            gyro_rw_rad_s_per_sqrt_s=0.0,
            accel_rw_m_s2_per_sqrt_s=0.0,
            roll_pitch_err_std_deg=0.0,
            yaw_err_std_deg=0.0,
        )
        sim = PayloadImuSimulator(custom_profile=profile, seed=3)
        true_ang_vel = np.array((0.12, -0.07, 0.03))
        true_lin_acc = np.array((0.5, -0.4, 9.7))
        expected_gyro = true_ang_vel + np.radians(profile.gyro_bias_deg_s)
        expected_accel = true_lin_acc + np.asarray(profile.accel_bias_mg) * MG_TO_M_S2

        for index in range(500):
            out = sim.simulate_sample(
                stamp_s=index / 250.0,
                true_quat_xyzw=np.array((0.0, 0.0, 0.0, 1.0)),
                true_ang_vel_rad_s=true_ang_vel,
                true_lin_acc_m_s2=true_lin_acc,
            )
            np.testing.assert_allclose(out["ang_vel_rad_s"], expected_gyro, atol=1.0e-14)
            np.testing.assert_allclose(out["lin_acc_m_s2"], expected_accel, atol=1.0e-14)
            np.testing.assert_allclose(
                out["gyro_bias_rad_s"], np.radians(profile.gyro_bias_deg_s), atol=0.0
            )
            np.testing.assert_allclose(
                out["accel_bias_m_s2"],
                np.asarray(profile.accel_bias_mg) * MG_TO_M_S2,
                atol=0.0,
            )


class TestAttitudeErrorStatistics(unittest.TestCase):
    @staticmethod
    def _run_attitude_errors(
        sim: PayloadImuSimulator, count: int, dt_s: float
    ) -> tuple[np.ndarray, np.ndarray]:
        errors = np.empty((count, 3), dtype=np.float64)
        true_quat = np.array((0.0, 0.0, 0.0, 1.0))
        zero = np.zeros(3)
        for index in range(count):
            out = sim.simulate_sample(
                stamp_s=index * dt_s,
                true_quat_xyzw=true_quat,
                true_ang_vel_rad_s=zero,
                true_lin_acc_m_s2=zero,
            )
            errors[index] = out["att_err_deg"]
        return errors, np.array((0.0, 0.0, 0.0))

    def test_l2_realtime_gauss_markov_std(self) -> None:
        # A long run (6000 s, about 240 correlation times) gives a stable
        # estimate of the stationary Gauss-Markov standard deviation.  The
        # timestamps are decimated to keep the test fast; the discrete update
        # is exact for any dt.
        sim = PayloadImuSimulator(profile_name="l2_realtime", seed=2024)
        errors, _ = self._run_attitude_errors(sim, count=24000, dt_s=0.25)
        std = errors.std(axis=0, ddof=1)
        mean = errors.mean(axis=0)

        self.assertAlmostEqual(float(std[0]), 0.05, delta=0.010)
        self.assertAlmostEqual(float(std[1]), 0.05, delta=0.010)
        self.assertAlmostEqual(float(std[2]), 0.20, delta=0.040)
        self.assertTrue(np.all(np.abs(mean) < 0.02), msg=f"non-zero mean: {mean}")

    def test_l2_realtime_high_rate_is_smooth(self) -> None:
        # At the nominal 250 Hz rate adjacent attitude errors should change by
        # only a few thousandths of a degree; white-noise-like jumps would be
        # tens of times larger.
        sim = PayloadImuSimulator(profile_name="l2_realtime", seed=99)
        errors, _ = self._run_attitude_errors(sim, count=5000, dt_s=1.0 / 250.0)
        steps = np.abs(np.diff(errors, axis=0))
        max_steps = steps.max(axis=0)
        mean_steps = steps.mean(axis=0)

        self.assertLess(float(max_steps[0]), 0.02)
        self.assertLess(float(max_steps[1]), 0.02)
        self.assertLess(float(max_steps[2]), 0.04)
        self.assertTrue(np.all(mean_steps < 0.01), msg=f"mean steps: {mean_steps}")

    def test_attitude_error_perturbs_quaternion_on_the_right(self) -> None:
        sim = PayloadImuSimulator(profile_name="l2_realtime", seed=5)
        true_quat = _quat_from_euler_xyz(0.10, -0.20, 0.30)
        out = None
        for index in range(10):
            out = sim.simulate_sample(
                stamp_s=index / 250.0,
                true_quat_xyzw=true_quat,
                true_ang_vel_rad_s=np.zeros(3),
                true_lin_acc_m_s2=np.zeros(3),
            )
        assert out is not None
        self.assertGreater(float(np.linalg.norm(out["att_err_deg"])), 0.0)
        self.assertAlmostEqual(float(np.linalg.norm(out["quat_xyzw"])), 1.0, places=14)
        self.assertFalse(np.allclose(out["quat_xyzw"], true_quat, atol=1.0e-12))


class TestCovarianceAndDeterminism(unittest.TestCase):
    def test_covariance_shapes_and_values(self) -> None:
        sim = PayloadImuSimulator(profile_name="l2_realtime", seed=11)
        out = sim.simulate_sample(
            stamp_s=0.0,
            true_quat_xyzw=np.array((0.0, 0.0, 0.0, 1.0)),
            true_ang_vel_rad_s=np.zeros(3),
            true_lin_acc_m_s2=np.zeros(3),
        )
        for key in ("orient_cov_9", "ang_vel_cov_9", "lin_acc_cov_9"):
            self.assertEqual(out[key].shape, (9,))

        orient_cov = out["orient_cov_9"].reshape(3, 3)
        self.assertAlmostEqual(float(orient_cov[0, 0]), math.radians(0.05) ** 2, places=14)
        self.assertAlmostEqual(float(orient_cov[1, 1]), math.radians(0.05) ** 2, places=14)
        self.assertAlmostEqual(float(orient_cov[2, 2]), math.radians(0.20) ** 2, places=14)

        ang_cov = out["ang_vel_cov_9"].reshape(3, 3)
        self.assertAlmostEqual(float(ang_cov[0, 0]), 0.0005**2, places=16)
        accel_cov = out["lin_acc_cov_9"].reshape(3, 3)
        self.assertAlmostEqual(float(accel_cov[2, 2]), 0.004**2, places=16)

    @staticmethod
    def _collect_run(sim: PayloadImuSimulator, count: int = 120) -> np.ndarray:
        true_quat = _quat_from_euler_xyz(0.2, 0.1, -0.4)
        true_ang_vel = np.array((0.2, -0.1, 0.05))
        true_lin_acc = np.array((0.1, -0.2, 9.8))
        samples = []
        for index in range(count):
            out = sim.simulate_sample(
                stamp_s=index / 250.0,
                true_quat_xyzw=true_quat,
                true_ang_vel_rad_s=true_ang_vel,
                true_lin_acc_m_s2=true_lin_acc,
            )
            samples.append(
                np.concatenate(
                    (
                        out["quat_xyzw"],
                        out["ang_vel_rad_s"],
                        out["lin_acc_m_s2"],
                        out["att_err_deg"],
                        out["gyro_bias_rad_s"],
                        out["accel_bias_m_s2"],
                    )
                )
            )
        return np.asarray(samples)

    def test_fixed_seed_is_reproducible_and_reset_restores_it(self) -> None:
        first = self._collect_run(PayloadImuSimulator(profile_name="l2_realtime", seed=1234))
        second = self._collect_run(PayloadImuSimulator(profile_name="l2_realtime", seed=1234))
        np.testing.assert_array_equal(first, second)

        sim = PayloadImuSimulator(profile_name="l2_realtime", seed=1234)
        np.testing.assert_array_equal(self._collect_run(sim), first)
        sim.reset()
        np.testing.assert_array_equal(self._collect_run(sim), first)

        sim.reset(seed=999)
        third = self._collect_run(sim)
        self.assertFalse(np.array_equal(first, third))
        sim.reset()
        np.testing.assert_array_equal(self._collect_run(sim), third)

    def test_different_seed_changes_noise(self) -> None:
        first = self._collect_run(PayloadImuSimulator(profile_name="l2_realtime", seed=1))
        second = self._collect_run(PayloadImuSimulator(profile_name="l2_realtime", seed=2))
        self.assertFalse(np.array_equal(first, second))

    def test_strictly_increasing_stamp_is_required(self) -> None:
        sim = PayloadImuSimulator(profile_name="ideal", seed=1)
        sim.simulate_sample(
            stamp_s=0.0,
            true_quat_xyzw=np.array((0.0, 0.0, 0.0, 1.0)),
            true_ang_vel_rad_s=np.zeros(3),
            true_lin_acc_m_s2=np.zeros(3),
        )
        with self.assertRaises(ValueError):
            sim.simulate_sample(
                stamp_s=0.0,
                true_quat_xyzw=np.array((0.0, 0.0, 0.0, 1.0)),
                true_ang_vel_rad_s=np.zeros(3),
                true_lin_acc_m_s2=np.zeros(3),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)