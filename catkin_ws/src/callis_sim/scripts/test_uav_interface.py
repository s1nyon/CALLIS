#!/usr/bin/env python3
"""Unit tests for the hardware-independent UAV interface.

Run from this directory with::

    python3 -m unittest -v test_uav_interface
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

# Make the sibling package importable without requiring a catkin build.
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from callis_sim.uav_interface import (  # noqa: E402
    STANDARD_TOPICS,
    FaultCode,
    FailsafeSupervisor,
    FlightCommand,
    FlightMode,
    SafetyPolicy,
    UavFlightBackend,
    UavTelemetry,
)


NOW_S = 100.0
LAST_CMD_S = 99.0


def make_telemetry(**overrides) -> UavTelemetry:
    """Return a healthy cruising snapshot with targeted overrides."""
    values = {
        "stamp_s": NOW_S,
        "backend_name": "px4_sitl",
        "connected": True,
        "armed": True,
        "mode": FlightMode.CRUISE,
        "position_enu": (10.0, 20.0, 100.0),
        "velocity_enu": (5.0, 0.0, 0.0),
        "yaw_rad": 0.25,
        "altitude_agl_m": 100.0,
        "battery_pct": 80.0,
        "gnss_fix_status": 2,
        "active_faults": (),
    }
    values.update(overrides)
    return UavTelemetry(**values)


class TopicContractTest(unittest.TestCase):
    def test_standard_topics_are_exact(self) -> None:
        self.assertEqual(
            STANDARD_TOPICS,
            {
                "lidar_points": "/uav/lidar/points",
                "rgb_image": "/uav/rgb/image_raw",
                "rgb_info": "/uav/rgb/camera_info",
                "payload_imu": "/uav/payload/imu",
                "gnss_fix": "/uav/gnss/rtk_fix",
                "gnss_enu": "/uav/gnss/enu_pose",
                "gnss_heading": "/uav/gnss/heading",
                "gnss_velocity": "/uav/gnss/velocity",
                "flight_state": "/uav/flight/state",
                "flight_command": "/uav/flight/command",
                "flight_waypoint": "/uav/flight/waypoint_goal",
                "flight_mission": "/uav/flight/mission",
            },
        )

    def test_enum_members_are_complete(self) -> None:
        self.assertEqual(
            [mode.value for mode in FlightMode],
            [
                "IDLE",
                "ARMED",
                "TAKEOFF",
                "CRUISE",
                "HOVER",
                "RTL",
                "LANDING",
                "FAULT_HOLD",
                "MANUAL_OVERRIDE",
            ],
        )
        self.assertEqual(
            [fault.value for fault in FaultCode],
            ["NONE", "COMM_LOSS", "GNSS_LOSS", "LOW_BATTERY", "LANDING_ABORT"],
        )


class UavTelemetrySerializationTest(unittest.TestCase):
    def test_json_round_trip_is_lossless(self) -> None:
        original = UavTelemetry(
            stamp_s=1234.5,
            backend_name="dji_psdk",
            connected=True,
            armed=True,
            mode=FlightMode.RTL,
            position_enu=(-12.25, 8.5, 101.75),
            velocity_enu=(-1.0, 2.0, -0.5),
            yaw_rad=-1.75,
            altitude_agl_m=99.25,
            battery_pct=42.5,
            gnss_fix_status=2,
            active_faults=(FaultCode.COMM_LOSS, FaultCode.GNSS_LOSS),
        )

        restored = UavTelemetry.from_json(original.to_json())

        self.assertEqual(restored, original)
        self.assertIsInstance(restored.mode, FlightMode)
        self.assertIsInstance(restored.position_enu, tuple)
        self.assertIsInstance(restored.velocity_enu, tuple)
        self.assertIsInstance(restored.active_faults, tuple)
        self.assertTrue(
            all(isinstance(fault, FaultCode) for fault in restored.active_faults)
        )

    def test_json_round_trip_with_no_faults(self) -> None:
        original = make_telemetry(active_faults=(FaultCode.NONE,))
        restored = UavTelemetry.from_json(original.to_json())
        self.assertEqual(restored, original)
        self.assertEqual(restored.active_faults, (FaultCode.NONE,))

    def test_json_uses_stable_field_names_and_values(self) -> None:
        payload = json.loads(make_telemetry().to_json())
        self.assertEqual(payload["mode"], "CRUISE")
        self.assertEqual(payload["backend_name"], "px4_sitl")
        self.assertEqual(payload["position_enu"], [10.0, 20.0, 100.0])
        self.assertEqual(payload["active_faults"], [])

    def test_from_json_rejects_missing_and_unknown_fields(self) -> None:
        payload = json.loads(make_telemetry().to_json())
        del payload["battery_pct"]
        with self.assertRaises(ValueError):
            UavTelemetry.from_json(payload)

        payload = json.loads(make_telemetry().to_json())
        payload["unexpected"] = 1
        with self.assertRaises(ValueError):
            UavTelemetry.from_json(payload)

    def test_invalid_backend_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make_telemetry(backend_name="gazebo_truth")

    def test_invalid_mode_and_fault_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make_telemetry(mode="FLYING")
        with self.assertRaises(ValueError):
            make_telemetry(active_faults=("TELEPORT",))


class FlightCommandSerializationTest(unittest.TestCase):
    def test_all_commands_round_trip(self) -> None:
        commands = [
            FlightCommand("TAKEOFF", target_xyz_m=(0.0, 0.0, 100.0), stamp_s=1.0),
            FlightCommand("HOVER", stamp_s=2.0),
            FlightCommand(
                "WAYPOINT",
                target_xyz_m=(100.5, -200.25, 110.0),
                yaw_rad=1.5,
                speed_mps=10.0,
                stamp_s=3.0,
            ),
            FlightCommand("RTL", speed_mps=8.0, stamp_s=4.0),
            FlightCommand("LAND", stamp_s=5.0),
            FlightCommand("ABORT", yaw_rad=0.0, stamp_s=6.0),
        ]

        for original in commands:
            with self.subTest(command=original.command):
                restored = FlightCommand.from_json(original.to_json())
                self.assertEqual(restored, original)
                self.assertIsInstance(restored.target_xyz_m, (tuple, type(None)))

    def test_json_schema_for_waypoint(self) -> None:
        command = FlightCommand(
            "WAYPOINT",
            target_xyz_m=(1.0, 2.0, 3.0),
            yaw_rad=0.5,
            speed_mps=7.5,
            stamp_s=10.0,
        )
        payload = json.loads(command.to_json())
        self.assertEqual(
            payload,
            {
                "command": "WAYPOINT",
                "target_xyz_m": [1.0, 2.0, 3.0],
                "yaw_rad": 0.5,
                "speed_mps": 7.5,
                "stamp_s": 10.0,
            },
        )

    def test_from_json_rejects_bad_payloads(self) -> None:
        with self.assertRaises(ValueError):
            FlightCommand.from_json('{"command": "FLY", "stamp_s": 1.0}')
        with self.assertRaises(ValueError):
            FlightCommand.from_json(
                '{"command": "WAYPOINT", "stamp_s": 1.0}'
            )
        with self.assertRaises(ValueError):
            FlightCommand.from_json(
                '{"command": "LAND", "stamp_s": 1.0, "extra": 2}'
            )
        with self.assertRaises(ValueError):
            FlightCommand.from_json('{"command": "LAND"}')

    def test_validate_rejects_unknown_command(self) -> None:
        for name in ("FLY", "takeoff", "", "WAYPOINT_GOAL"):
            with self.subTest(name=name):
                command = FlightCommand(command=name, stamp_s=1.0)
                with self.assertRaises(ValueError):
                    command.validate()

    def test_validate_rejects_non_string_command(self) -> None:
        command = FlightCommand(command=1, stamp_s=1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            command.validate()

    def test_validate_requires_waypoint_target(self) -> None:
        command = FlightCommand(command="WAYPOINT", stamp_s=1.0)
        with self.assertRaises(ValueError):
            command.validate()

    def test_validate_rejects_malformed_targets(self) -> None:
        bad_targets = [
            (1.0, 2.0),
            (1.0, 2.0, 3.0, 4.0),
            (1.0, 2.0, math.nan),
            (1.0, 2.0, math.inf),
            (1.0, "3.0", 3.0),
            (True, 2.0, 3.0),
        ]
        for target in bad_targets:
            with self.subTest(target=target):
                command = FlightCommand(
                    "WAYPOINT", target_xyz_m=target, stamp_s=1.0  # type: ignore[arg-type]
                )
                with self.assertRaises(ValueError):
                    command.validate()

    def test_validate_rejects_bad_yaw_speed_and_stamp(self) -> None:
        cases = [
            FlightCommand("HOVER", yaw_rad=math.nan, stamp_s=1.0),
            FlightCommand("HOVER", yaw_rad=math.inf, stamp_s=1.0),
            FlightCommand("HOVER", speed_mps=0.0, stamp_s=1.0),
            FlightCommand("HOVER", speed_mps=-1.0, stamp_s=1.0),
            FlightCommand("HOVER", speed_mps=math.nan, stamp_s=1.0),
            FlightCommand("HOVER", stamp_s=-0.1),
            FlightCommand("HOVER", stamp_s=math.nan),
            FlightCommand("HOVER", stamp_s=math.inf),
        ]
        for command in cases:
            with self.subTest(command=command):
                with self.assertRaises(ValueError):
                    command.validate()

    def test_validate_accepts_zero_stamp(self) -> None:
        FlightCommand("HOVER", stamp_s=0.0).validate()


class SafetyPolicyTest(unittest.TestCase):
    def test_defaults_match_procurement_thresholds(self) -> None:
        policy = SafetyPolicy()
        self.assertEqual(policy.comm_timeout_s, 5.0)
        self.assertEqual(policy.low_battery_rtl_pct, 25.0)
        self.assertEqual(policy.critical_battery_land_pct, 15.0)
        self.assertEqual(policy.min_gnss_status, 1)
        self.assertEqual(policy.max_landing_err_m, 0.30)
        self.assertEqual(policy.max_cruise_speed_mps, 20.0)
        self.assertEqual(policy.min_survey_alt_m, 95.0)

    def test_inconsistent_battery_thresholds_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SafetyPolicy(critical_battery_land_pct=30.0, low_battery_rtl_pct=20.0)

    def test_nonpositive_timeout_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SafetyPolicy(comm_timeout_s=0.0)


class FailsafeSupervisorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.supervisor = FailsafeSupervisor(SafetyPolicy())

    def evaluate(self, telemetry: UavTelemetry, **kwargs):
        return self.supervisor.evaluate(
            telemetry, kwargs.get("last_cmd_stamp_s", LAST_CMD_S), NOW_S,
            kwargs.get("landing_offset_m", 0.0),
        )

    def test_normal_flight_has_no_alarm(self) -> None:
        faults, command = self.evaluate(make_telemetry())
        self.assertEqual(faults, [])
        self.assertIsNone(command)

    def test_critical_battery_lands_immediately(self) -> None:
        for battery in (15.0, 5.0, 0.0):
            with self.subTest(battery=battery):
                faults, command = self.evaluate(
                    make_telemetry(battery_pct=battery)
                )
                self.assertEqual(faults, [FaultCode.LOW_BATTERY])
                self.assertIsNotNone(command)
                self.assertEqual(command.command, "LAND")
                self.assertEqual(command.stamp_s, NOW_S)
                command.validate()

    def test_low_battery_returns_to_launch(self) -> None:
        for battery in (25.0, 24.9, 15.1):
            with self.subTest(battery=battery):
                faults, command = self.evaluate(
                    make_telemetry(battery_pct=battery)
                )
                self.assertEqual(faults, [FaultCode.LOW_BATTERY])
                self.assertIsNotNone(command)
                self.assertEqual(command.command, "RTL")

    def test_battery_above_low_threshold_is_normal(self) -> None:
        faults, command = self.evaluate(make_telemetry(battery_pct=25.1))
        self.assertEqual(faults, [])
        self.assertIsNone(command)

    def test_landing_abort_hovers(self) -> None:
        faults, command = self.evaluate(
            make_telemetry(mode=FlightMode.LANDING),
            landing_offset_m=0.31,
        )
        self.assertEqual(faults, [FaultCode.LANDING_ABORT])
        self.assertIsNotNone(command)
        self.assertEqual(command.command, "HOVER")

    def test_landing_offset_at_limit_is_not_aborted(self) -> None:
        faults, command = self.evaluate(
            make_telemetry(mode=FlightMode.LANDING),
            landing_offset_m=0.30,
        )
        self.assertEqual(faults, [])
        self.assertIsNone(command)

    def test_landing_offset_outside_landing_mode_is_ignored(self) -> None:
        faults, command = self.evaluate(
            make_telemetry(mode=FlightMode.CRUISE),
            landing_offset_m=5.0,
        )
        self.assertEqual(faults, [])
        self.assertIsNone(command)

    def test_gnss_loss_hovers_in_flight(self) -> None:
        faults, command = self.evaluate(make_telemetry(gnss_fix_status=0))
        self.assertEqual(faults, [FaultCode.GNSS_LOSS])
        self.assertIsNotNone(command)
        self.assertEqual(command.command, "HOVER")

    def test_gnss_loss_on_ground_is_ignored(self) -> None:
        for mode in (FlightMode.IDLE, FlightMode.ARMED):
            with self.subTest(mode=mode):
                faults, command = self.evaluate(
                    make_telemetry(mode=mode, armed=False, gnss_fix_status=0)
                )
                self.assertEqual(faults, [])
                self.assertIsNone(command)

    def test_gnss_status_at_minimum_is_accepted(self) -> None:
        faults, command = self.evaluate(make_telemetry(gnss_fix_status=1))
        self.assertEqual(faults, [])
        self.assertIsNone(command)

    def test_comm_timeout_returns_to_launch(self) -> None:
        faults, command = self.evaluate(
            make_telemetry(), last_cmd_stamp_s=NOW_S - 5.1
        )
        self.assertEqual(faults, [FaultCode.COMM_LOSS])
        self.assertIsNotNone(command)
        self.assertEqual(command.command, "RTL")

    def test_comm_timeout_at_boundary_is_accepted(self) -> None:
        faults, command = self.evaluate(
            make_telemetry(), last_cmd_stamp_s=NOW_S - 5.0
        )
        self.assertEqual(faults, [])
        self.assertIsNone(command)

    def test_comm_timeout_on_ground_is_ignored(self) -> None:
        faults, command = self.evaluate(
            make_telemetry(mode=FlightMode.ARMED, armed=True),
            last_cmd_stamp_s=NOW_S - 60.0,
        )
        self.assertEqual(faults, [])
        self.assertIsNone(command)

    def test_priority_all_faults_critical_battery_wins(self) -> None:
        telemetry = make_telemetry(
            mode=FlightMode.LANDING,
            battery_pct=10.0,
            gnss_fix_status=0,
        )
        faults, command = self.evaluate(
            telemetry,
            last_cmd_stamp_s=NOW_S - 60.0,
            landing_offset_m=1.0,
        )
        self.assertEqual(
            faults,
            [
                FaultCode.LOW_BATTERY,
                FaultCode.LANDING_ABORT,
                FaultCode.GNSS_LOSS,
                FaultCode.COMM_LOSS,
            ],
        )
        self.assertIsNotNone(command)
        self.assertEqual(command.command, "LAND")

    def test_priority_low_battery_beats_landing_gnss_and_comm(self) -> None:
        telemetry = make_telemetry(
            mode=FlightMode.LANDING,
            battery_pct=20.0,
            gnss_fix_status=0,
        )
        faults, command = self.evaluate(
            telemetry,
            last_cmd_stamp_s=NOW_S - 60.0,
            landing_offset_m=1.0,
        )
        self.assertEqual(
            faults,
            [
                FaultCode.LOW_BATTERY,
                FaultCode.LANDING_ABORT,
                FaultCode.GNSS_LOSS,
                FaultCode.COMM_LOSS,
            ],
        )
        self.assertEqual(command.command, "RTL")

    def test_priority_landing_abort_beats_gnss_and_comm(self) -> None:
        telemetry = make_telemetry(
            mode=FlightMode.LANDING,
            battery_pct=80.0,
            gnss_fix_status=0,
        )
        faults, command = self.evaluate(
            telemetry,
            last_cmd_stamp_s=NOW_S - 60.0,
            landing_offset_m=1.0,
        )
        self.assertEqual(
            faults,
            [FaultCode.LANDING_ABORT, FaultCode.GNSS_LOSS, FaultCode.COMM_LOSS],
        )
        self.assertEqual(command.command, "HOVER")

    def test_priority_gnss_loss_beats_comm_loss(self) -> None:
        telemetry = make_telemetry(gnss_fix_status=0)
        faults, command = self.evaluate(
            telemetry, last_cmd_stamp_s=NOW_S - 60.0
        )
        self.assertEqual(faults, [FaultCode.GNSS_LOSS, FaultCode.COMM_LOSS])
        self.assertEqual(command.command, "HOVER")

    def test_comm_loss_is_reported_alone(self) -> None:
        faults, command = self.evaluate(
            make_telemetry(), last_cmd_stamp_s=NOW_S - 60.0
        )
        self.assertEqual(faults, [FaultCode.COMM_LOSS])
        self.assertEqual(command.command, "RTL")

    def test_invalid_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.supervisor.evaluate(make_telemetry(), LAST_CMD_S, NOW_S, -0.1)
        with self.assertRaises(ValueError):
            self.supervisor.evaluate(make_telemetry(), math.nan, NOW_S)
        with self.assertRaises(ValueError):
            self.supervisor.evaluate("telemetry", LAST_CMD_S, NOW_S)  # type: ignore[arg-type]


class UavFlightBackendTest(unittest.TestCase):
    def test_backend_is_abstract(self) -> None:
        self.assertTrue(issubclass(UavFlightBackend, object))
        with self.assertRaises(TypeError):
            UavFlightBackend()  # type: ignore[abstract]

    def test_minimal_backend_implementation_satisfies_contract(self) -> None:
        class DummyBackend(UavFlightBackend):
            def __init__(self) -> None:
                self.calls = []

            def connect(self) -> bool:
                self.calls.append("connect")
                return True

            def send_takeoff(self, alt_m: float) -> bool:
                self.calls.append(("takeoff", alt_m))
                return True

            def send_waypoint(
                self, x: float, y: float, z: float, yaw_rad: float, speed_mps: float
            ) -> bool:
                self.calls.append(("waypoint", x, y, z, yaw_rad, speed_mps))
                return True

            def send_hover(self) -> bool:
                self.calls.append("hover")
                return True

            def send_rtl(self) -> bool:
                self.calls.append("rtl")
                return True

            def send_land(self) -> bool:
                self.calls.append("land")
                return True

            def get_telemetry(self) -> UavTelemetry:
                return make_telemetry()

        backend = DummyBackend()
        self.assertTrue(backend.connect())
        self.assertTrue(backend.send_takeoff(100.0))
        self.assertTrue(backend.send_waypoint(1.0, 2.0, 100.0, 0.0, 10.0))
        self.assertTrue(backend.send_hover())
        self.assertTrue(backend.send_rtl())
        self.assertTrue(backend.send_land())
        self.assertIsInstance(backend.get_telemetry(), UavTelemetry)
        self.assertEqual(backend.calls[0], "connect")
        self.assertEqual(backend.calls[1], ("takeoff", 100.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)