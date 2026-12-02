#!/usr/bin/env python3
"""Offline unit tests for callis_active_recon core modules."""

import io
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import hole_extractor  # noqa: E402
import active_recon_node  # noqa: E402
import recon_controller  # noqa: E402
import som_renderer  # noqa: E402
import viewpoint_planner  # noqa: E402


class TestHoleExtractor(unittest.TestCase):
    def test_empty_and_all_known(self):
        empty_xyz = np.empty((0, 3), dtype=np.float32)
        empty_lbl = np.empty((0,), dtype=np.uint8)
        holes, summary = hole_extractor.extract_unknown_holes(empty_xyz, empty_lbl)
        self.assertEqual(holes, [])
        self.assertEqual(summary.total_voxels, 0)

        known_xyz = np.array([[0.0, 0.0, 0.2], [1.0, 1.0, 4.0], [2.0, 2.0, 9.0]], dtype=np.float32)
        known_lbl = np.array([1, 2, 2], dtype=np.uint8)
        holes, summary = hole_extractor.extract_unknown_holes(known_xyz, known_lbl)
        self.assertEqual(holes, [])
        self.assertAlmostEqual(summary.overall_known_pct, 100.0)

    def test_layered_clustering_and_oversized_split(self):
        rng = np.random.default_rng(7)
        # Create a 60m long ground unknown strip + a compact roof unknown cluster + nearby building known points.
        strip_x = rng.uniform(0.0, 60.0, 1800)
        strip_y = rng.uniform(0.0, 4.0, 1800)
        strip_z = rng.uniform(0.0, 0.8, 1800)
        strip_xyz = np.column_stack([strip_x, strip_y, strip_z]).astype(np.float32)
        strip_lbl = np.zeros(len(strip_xyz), dtype=np.uint8)

        roof_xyz = rng.uniform([20.0, 25.0, 9.5], [26.0, 31.0, 10.5], size=(900, 3)).astype(np.float32)
        roof_lbl = np.zeros(len(roof_xyz), dtype=np.uint8)

        bldg_xyz = rng.uniform([19.0, 24.0, 7.0], [27.0, 32.0, 9.4], size=(800, 3)).astype(np.float32)
        bldg_lbl = np.full(len(bldg_xyz), 2, dtype=np.uint8)

        xyz = np.vstack([strip_xyz, roof_xyz, bldg_xyz])
        labels = np.concatenate([strip_lbl, roof_lbl, bldg_lbl])

        cfg = hole_extractor.HoleExtractorConfig(
            coarse_res_m=1.5,
            min_unknown_voxels=200,
            max_cluster_span_m=22.0,
            max_holes=10,
        )
        holes, summary = hole_extractor.extract_unknown_holes(xyz, labels, cfg)
        self.assertGreaterEqual(len(holes), 3)
        for h in holes:
            span = max(h.bbox_max[0] - h.bbox_min[0], h.bbox_max[1] - h.bbox_min[1])
            self.assertLessEqual(span, 24.0)
        roof_holes = [h for h in holes if h.layer == "roof"]
        self.assertEqual(len(roof_holes), 1)
        self.assertIn("building", roof_holes[0].context_classes)
        self.assertEqual(summary.layers["roof"]["unknown"], 900)

    def test_from_dict_reads_active_recon_json(self):
        cfg_path = SCRIPTS_DIR.parent / "config" / "active_recon.json"
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg = hole_extractor.HoleExtractorConfig.from_dict(raw)
        self.assertAlmostEqual(cfg.ground_max_z_m, 2.5)
        self.assertAlmostEqual(cfg.facade_max_z_m, 6.9)
        self.assertEqual(cfg.roi_xy, (-65.0, 150.0, -80.0, 80.0))


class TestViewpointPlanner(unittest.TestCase):
    def test_camera_boresight_points_forward_down_30(self):
        cam = viewpoint_planner.CameraModel()
        pos, r_world_opt = cam.camera_pose_from_uav([10.0, 20.0, 10.0], yaw_rad=0.0)
        # Point directly along boresight 10m away
        target = pos + 10.0 * r_world_opt[:, 2]
        p_cam = (target - pos) @ r_world_opt
        self.assertAlmostEqual(p_cam[0], 0.0, places=5)
        self.assertAlmostEqual(p_cam[1], 0.0, places=5)
        self.assertAlmostEqual(p_cam[2], 10.0, places=5)
        # Boresight has +X = cos(30), -Z = sin(30)
        self.assertAlmostEqual(r_world_opt[0, 2], math.cos(math.radians(30.0)), places=4)
        self.assertAlmostEqual(r_world_opt[2, 2], -math.sin(math.radians(30.0)), places=4)

    def test_occlusion_and_far_uav_viewpoint_gain(self):
        # Put a roof hole at (40, 0, 10) while UAV starts far away at (0, 0, 7).
        # This specifically guards against evaluating visibility at uav_xyz instead of viewpoint_xyz.
        rng = np.random.default_rng(11)
        hole_pts = rng.uniform([38.0, -2.0, 9.8], [42.0, 2.0, 10.2], size=(600, 3)).astype(np.float32)
        hole_lbl = np.zeros(len(hole_pts), dtype=np.uint8)
        # Put a tall blocking wall on the -X side (x=34) so viewpoints on -X are occluded, +X are open.
        wall_y = rng.uniform(-6.0, 6.0, 1500)
        wall_z = rng.uniform(0.0, 18.0, 1500)
        wall_x = np.full(1500, 34.0)
        wall_pts = np.column_stack([wall_x, wall_y, wall_z]).astype(np.float32)
        wall_lbl = np.full(len(wall_pts), 2, dtype=np.uint8)

        xyz = np.vstack([hole_pts, wall_pts])
        labels = np.concatenate([hole_lbl, wall_lbl])

        holes, _ = hole_extractor.extract_unknown_holes(
            xyz, labels, hole_extractor.HoleExtractorConfig(min_unknown_voxels=100)
        )
        self.assertEqual(len(holes), 1)

        cfg = viewpoint_planner.ViewpointPlannerConfig(
            min_z_m=4.0,
            max_z_m=20.0,
            min_expected_gain=50,
            safety_clearance_m=2.0,
        )
        cands = viewpoint_planner.plan_viewpoint_candidates(
            xyz, labels, holes, uav_pose=(0.0, 0.0, 7.0, 0.0), config=cfg
        )
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0].candidate_id, "H01")
        self.assertGreater(cands[0].expected_gain, 100)
        self.assertGreaterEqual(cands[0].clearance_m, 2.0)
        # Verify blacklist skips the hole
        cands_bl = viewpoint_planner.plan_viewpoint_candidates(
            xyz, labels, holes, uav_pose=(0.0, 0.0, 7.0, 0.0), config=cfg,
            blacklist=[(40.0, 0.0, 10.0)],
        )
        self.assertEqual(cands_bl, [])

        # Verify visited_regions cooldown suppresses a hole visited >= visited_max_revisits times
        cands_vis = viewpoint_planner.plan_viewpoint_candidates(
            xyz, labels, holes, uav_pose=(0.0, 0.0, 7.0, 0.0), config=cfg,
            visited_regions=[(41.0, 1.0, 10.0), (39.0, -1.0, 10.0)],
        )
        self.assertEqual(cands_vis, [])

        greedy = viewpoint_planner.select_greedy_plan(cands, max_plan_length=3)
        self.assertEqual(greedy["plan"], ["H01"])
        self.assertFalse(greedy["done"])


class TestSomRenderer(unittest.TestCase):
    def test_render_highest_z_and_size_bounds(self):
        xyz = np.array(
            [
                [0.0, 0.0, 0.0],   # Road at bottom
                [0.0, 0.0, 10.0],  # Unknown roof directly above
                [10.0, 10.0, 1.0],
            ],
            dtype=np.float32,
        )
        labels = np.array([1, 0, 2], dtype=np.uint8)
        candidates = [
            {
                "id": "H01",
                "layer": "roof",
                "hole_xyz": [0.0, 0.0, 10.0],
                "view_xyz": [-8.0, 0.0, 14.0],
            }
        ]
        png_bytes, meta = som_renderer.render_som_topdown(
            xyz,
            labels,
            candidates,
            uav_pose=(5.0, 5.0, 7.0, 0.5),
            max_size_px=512,
            title="Test SoM",
        )
        self.assertLessEqual(meta["width"], 512)
        self.assertLessEqual(meta["height"], 512)
        self.assertEqual(meta["candidate_count"], 1)
        img = Image.open(io.BytesIO(png_bytes))
        self.assertEqual(img.size, (meta["width"], meta["height"]))


class _DummyField:
    def __init__(self, name, offset, datatype=7):
        self.name = name
        self.offset = offset
        self.datatype = datatype


class _DummyPointCloud2:
    def __init__(self, xyz, rgb_f32):
        arr = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
        arr["x"] = xyz[:, 0]
        arr["y"] = xyz[:, 1]
        arr["z"] = xyz[:, 2]
        arr["rgb"] = rgb_f32
        self.width = len(xyz)
        self.height = 1
        self.point_step = 16
        self.row_step = 16 * len(xyz)
        self.is_bigendian = False
        self.fields = [
            _DummyField("x", 0, 7),
            _DummyField("y", 4, 7),
            _DummyField("z", 8, 7),
            _DummyField("rgb", 12, 7),
        ]
        self.data = arr.tobytes()


class TestReconControllerAndNodeHelpers(unittest.TestCase):
    def test_rgb_pack_decode_and_pointcloud2_unpack(self):
        # Pack canonical colors from DEFAULT_CLASS_COLORS
        colors = np.array(
            [
                [100, 116, 139],  # 0 Unknown
                [59, 130, 246],   # 1 Road
                [233, 162, 59],   # 2 Building
                [22, 134, 93],    # 3 Vegetation
                [1, 2, 3],        # Unknown fallback -> 0
            ],
            dtype=np.uint8,
        )
        packed = (
            (colors[:, 0].astype(np.uint32) << 16)
            | (colors[:, 1].astype(np.uint32) << 8)
            | colors[:, 2].astype(np.uint32)
        ).view(np.float32)
        decoded = recon_controller.decode_packed_rgb_to_labels(packed)
        self.assertEqual(decoded.tolist(), [0, 1, 2, 3, 0])

        xyz = np.array(
            [[0, 0, 0], [1, 2, 3], [4, 5, 6], [7, 8, 9], [np.nan, 0, 0]],
            dtype=np.float32,
        )
        msg = _DummyPointCloud2(xyz, packed)
        out_xyz, out_lbl = active_recon_node.unpack_semantic_pointcloud2(msg)
        self.assertEqual(out_xyz.shape, (4, 3))
        self.assertEqual(out_lbl.tolist(), [0, 1, 2, 3])

    def test_bridge_state_and_quaternion_helpers(self):
        self.assertEqual(
            active_recon_node.parse_bridge_state_text('{"state":"TRACKING_SUPER","ready_for_goals":true}'),
            (True, False),
        )
        self.assertEqual(
            active_recon_node.parse_bridge_state_text('{"state":"DONE","ready_for_goals":false}'),
            (False, True),
        )
        qx, qy, qz, qw = active_recon_node.quaternion_from_yaw(1.23)
        self.assertAlmostEqual(active_recon_node.yaw_from_quaternion(qx, qy, qz, qw), 1.23, places=5)

    def test_controller_full_lifecycle_and_blacklist(self):
        import time as _time

        cfg_raw = json.loads((SCRIPTS_DIR.parent / "config" / "active_recon.json").read_text(encoding="utf-8"))
        cfg = recon_controller.ActiveReconConfig.from_dict(
            cfg_raw, mode="greedy", budget_override_s=20.0
        )
        cfg.hover_observe_s = 1.0
        cfg.low_yield_strikes = 1

        cand = viewpoint_planner.ViewpointCandidate(
            candidate_id="H01",
            source_hole_id="H01",
            layer="roof",
            hole_centroid=(10.0, 0.0, 10.0),
            unknown_voxels=1000,
            context_classes=["building"],
            viewpoint=(5.0, 0.0, 12.0, 0.0),
            expected_gain=500,
            visible_hole_cells=10,
            visible_total_unk_cells=10,
            cost_m=12.0,
            distance_3d_m=10.0,
            utility=40.0,
            clearance_m=3.0,
        )

        def mock_worker(xyz, labels, uav_pose, traj, time_left_s, history, blacklist, step_idx):
            if blacklist:
                return {"candidates": [], "decision": {"plan": [], "skip": [], "done": True, "reason": "done"}, "source": "greedy"}
            return {"candidates": [cand], "decision": {"plan": ["H01"], "skip": [], "done": False, "reason": "mock"}, "source": "greedy"}

        ctrl = recon_controller.ActiveReconController(cfg_raw, cfg, plan_worker_fn=mock_worker)
        xyz = np.array([[10.0, 0.0, 10.0], [0.0, 0.0, 0.0]], dtype=np.float32)
        labels = np.array([0, 1], dtype=np.uint8)

        # WAITING -> ACTIVE (fast mock worker may finish within step 0 or step 1)
        res0 = ctrl.step(0.0, (0.0, 0.0, 7.0, 0.0), True, False, (xyz, labels))
        self.assertEqual(res0["state"], recon_controller.STATE_ACTIVE)

        published = res0["publish_goal"]
        if published is None:
            for _ in range(50):
                if not ctrl.planning_in_flight:
                    break
                _time.sleep(0.01)
            res1 = ctrl.step(1.0, (0.0, 0.0, 7.0, 0.0), True, False, (xyz, labels))
            published = res1["publish_goal"]
        self.assertIsNotNone(published)
        self.assertAlmostEqual(published[0], 5.0)

        # Arrive at viewpoint -> start hover
        ctrl.step(3.0, (5.0, 0.0, 12.0, 0.0), True, False, (xyz, labels))
        # Finish hover with 0 realized gain -> strike -> blacklisted
        ctrl.step(4.5, (5.0, 0.0, 12.0, 0.0), True, False, (xyz, labels))
        self.assertEqual(len(ctrl.blacklist), 1)
        self.assertEqual(len(ctrl.visit_log), 1)

        # Budget expires -> RETURNING_HOME -> arrive home -> LANDING -> bridge_done -> DONE
        res_ret = ctrl.step(25.0, (5.0, 0.0, 12.0, 0.0), True, False, (xyz, labels))
        self.assertEqual(res_ret["state"], recon_controller.STATE_RETURNING_HOME)
        self.assertIsNotNone(res_ret["publish_goal"])

        res_land = ctrl.step(30.0, (0.0, 0.0, 12.0, 0.0), True, False, (xyz, labels))
        self.assertEqual(res_land["state"], recon_controller.STATE_LANDING)
        self.assertTrue(res_land["trigger_land"])

        res_done = ctrl.step(35.0, (0.0, 0.0, 0.1, 0.0), False, True, (xyz, labels))
        self.assertEqual(res_done["state"], recon_controller.STATE_DONE)
        self.assertTrue(res_done["done"])

        summary = ctrl.export_summary()
        self.assertEqual(summary["blacklist_count"], 1)
        self.assertEqual(summary["mode"], "greedy")
        ctrl.shutdown()

    def test_standby_mission_and_return_home_lifecycle(self):
        import time as _time

        cfg_raw = json.loads((SCRIPTS_DIR.parent / "config" / "active_recon.json").read_text(encoding="utf-8"))
        cfg = recon_controller.ActiveReconConfig.from_dict(
            cfg_raw, mode="vlm", budget_override_s=10.0
        )
        cfg.standby_after_recon = True

        cand = viewpoint_planner.ViewpointCandidate(
            candidate_id="H01",
            source_hole_id="H01",
            layer="roof",
            hole_centroid=(10.0, 0.0, 10.0),
            unknown_voxels=1000,
            context_classes=["building"],
            viewpoint=(5.0, 0.0, 12.0, 0.0),
            expected_gain=500,
            visible_hole_cells=10,
            visible_total_unk_cells=10,
            cost_m=12.0,
            distance_3d_m=10.0,
            utility=40.0,
            clearance_m=3.0,
        )

        def mock_worker(xyz, labels, uav_pose, traj, time_left_s, history, blacklist, step_idx):
            if step_idx == 1:
                return {
                    "candidates": [cand],
                    "decision": {"plan": ["H01"], "skip": [], "done": False, "reason": "初始全城补扫"},
                    "source": "qwen",
                    "phase": "ACTIVE",
                }
            return {
                "candidates": [],
                "decision": {
                    "plan": [],
                    "skip": [],
                    "done": True,
                    "reason": "已查清东侧主干道无阻断",
                    "mission_report": "东侧主干道畅通，未发现低空车辆阻塞。",
                    "mission_progress": "100%",
                },
                "source": "qwen",
                "phase": "MISSION_ACTIVE",
                "mission": "查清东侧主干道",
                "qwen": {"ok": True, "latency_s": 1.2},
            }

        ctrl = recon_controller.ActiveReconController(cfg_raw, cfg, plan_worker_fn=mock_worker)
        xyz = np.array([[10.0, 0.0, 10.0], [0.0, 0.0, 0.0]], dtype=np.float32)
        labels = np.array([0, 1], dtype=np.uint8)

        # WAITING -> ACTIVE -> initial 10s budget expires -> HOVER_STANDBY (does NOT land)
        res0 = ctrl.step(0.0, (0.0, 0.0, 12.0, 0.0), True, False, (xyz, labels))
        self.assertEqual(res0["state"], recon_controller.STATE_ACTIVE)
        res_sb = ctrl.step(12.0, (0.0, 0.0, 12.0, 0.0), True, False, (xyz, labels))
        self.assertEqual(res_sb["state"], recon_controller.STATE_HOVER_STANDBY)
        self.assertFalse(res_sb["trigger_land"])
        self.assertFalse(res_sb["done"])

        # Submit NL mission from Web console -> MISSION_ACTIVE -> Qwen done + report -> HOVER_STANDBY
        ack = ctrl.submit_mission("查清东侧主干道是否有车辆阻断", budget_s=120.0)
        self.assertTrue(ack["ok"])
        res_m = ctrl.step(13.0, (0.0, 0.0, 12.0, 0.0), True, False, (xyz, labels))
        for _ in range(50):
            if not ctrl.planning_in_flight:
                break
            _time.sleep(0.01)
        res_m2 = ctrl.step(14.0, (0.0, 0.0, 12.0, 0.0), True, False, (xyz, labels))
        self.assertEqual(res_m2["state"], recon_controller.STATE_HOVER_STANDBY)
        snap = ctrl.web_state_snapshot()
        self.assertEqual(snap["status"], recon_controller.STATE_HOVER_STANDBY)
        self.assertIsNotNone(snap["mission_report"])
        self.assertIn("东侧主干道畅通", snap["mission_report"]["report"])
        self.assertGreaterEqual(len(snap["rounds"]), 1)

        # Explicit return_home command -> RETURNING_HOME -> LANDING -> DONE
        ret_ack = ctrl.request_return_home()
        self.assertTrue(ret_ack["ok"])
        res_ret = ctrl.step(15.0, (10.0, 0.0, 12.0, 0.0), True, False, (xyz, labels))
        self.assertEqual(res_ret["state"], recon_controller.STATE_RETURNING_HOME)
        res_land = ctrl.step(18.0, (0.0, 0.0, 12.0, 0.0), True, False, (xyz, labels))
        self.assertEqual(res_land["state"], recon_controller.STATE_LANDING)
        self.assertTrue(res_land["trigger_land"])
        res_done = ctrl.step(22.0, (0.0, 0.0, 0.1, 0.0), False, True, (xyz, labels))
        self.assertTrue(res_done["done"])
        ctrl.shutdown()

    def test_viewpoint_safety_overhead_and_facade_clearance(self):
        rng = np.random.default_rng(23)
        # Tall building block at X in [68, 86], Y in [-25, -15], Z in [0, 17.5]
        bldg = rng.uniform([68.0, -25.0, 0.0], [86.0, -15.0, 17.5], size=(2500, 3)).astype(np.float32)
        bldg_lbl = np.full(len(bldg), 2, dtype=np.uint8)
        # Facade hole right on the south wall around (75, -25.5, 5.0)
        hole_pts = rng.uniform([73.0, -26.0, 3.5], [77.0, -25.0, 6.5], size=(500, 3)).astype(np.float32)
        hole_lbl = np.zeros(len(hole_pts), dtype=np.uint8)
        xyz = np.vstack([bldg, hole_pts])
        labels = np.concatenate([bldg_lbl, hole_lbl])

        holes, _ = hole_extractor.extract_unknown_holes(
            xyz, labels, hole_extractor.HoleExtractorConfig(min_unknown_voxels=100)
        )
        cfg = viewpoint_planner.ViewpointPlannerConfig(
            safety_clearance_m=4.0,
            facade_clearance_bonus_m=0.5,
            overhead_clearance_m=2.5,
            min_z_m=4.0,
            max_z_m=20.0,
            min_expected_gain=20,
        )
        cands = viewpoint_planner.plan_viewpoint_candidates(
            xyz, labels, holes, uav_pose=(77.0, 1.0, 19.0, 0.0), config=cfg
        )
        self.assertGreaterEqual(len(cands), 1)
        occ = viewpoint_planner.OccupancyIndex(xyz, res_m=0.5)
        # Straight corridor from north side to south side crosses the 17.5m tall building
        peak = occ.corridor_max_z((77.0, 1.0, 19.0), (75.0, -35.0, 14.0))
        self.assertIsNotNone(peak)
        self.assertGreaterEqual(peak, 16.5)
        for c in cands:
            # Facade candidate must keep >= 4.5m clearance and avoid hovering beside parapet
            self.assertGreaterEqual(c.clearance_m, 4.5)
            local_top = occ.local_max_z((c.viewpoint[0], c.viewpoint[1]), 4.5)
            if local_top is not None and local_top >= 3.0:
                self.assertGreaterEqual(c.viewpoint[2], local_top + 2.5 - 1e-6)

    def test_odom_divergence_fault_halts_goals_and_travel(self):
        cfg_raw = json.loads((SCRIPTS_DIR.parent / "config" / "active_recon.json").read_text(encoding="utf-8"))
        cfg = recon_controller.ActiveReconConfig.from_dict(cfg_raw, mode="greedy", budget_override_s=60.0)
        cand = {
            "id": "H01",
            "layer": "roof",
            "hole_centroid": (30.0, 0.0, 10.0),
            "viewpoint": (25.0, 0.0, 12.0, 0.0),
            "expected_gain": 500,
            "utility": 20.0,
        }
        ctrl = recon_controller.ActiveReconController(
            cfg_raw,
            cfg,
            plan_worker_fn=lambda *a: {
                "candidates": [cand],
                "decision": {"plan": ["H01"], "skip": [], "done": False, "reason": "go"},
                "source": "greedy",
            },
        )
        xyz = np.array([[10.0, 0.0, 10.0], [0.0, 0.0, 0.0]], dtype=np.float32)
        labels = np.array([0, 1], dtype=np.uint8)

        res0 = ctrl.step(0.0, (0.0, 0.0, 12.0, 0.0), True, False, (xyz, labels))
        self.assertEqual(res0["state"], recon_controller.STATE_ACTIVE)
        ctrl.step(1.0, (2.0, 0.0, 12.0, 0.0), True, False, (xyz, labels))
        dist_before = ctrl.travel_distance_m
        self.assertAlmostEqual(dist_before, 2.0, places=3)

        # Trigger z spike divergence -> immediate FAULT_ODOM_DIVERGED
        res_fault = ctrl.step(1.5, (76.0, -21.0, 83.7, 0.0), True, False, (xyz, labels))
        self.assertEqual(res_fault["state"], recon_controller.STATE_FAULT_ODOM_DIVERGED)
        self.assertIsNone(res_fault["publish_goal"])
        self.assertAlmostEqual(ctrl.travel_distance_m, dist_before, places=3)
        self.assertFalse(ctrl.submit_mission("继续探索")["ok"])
        self.assertFalse(ctrl.request_return_home()["ok"])
        snap = ctrl.web_state_snapshot()
        self.assertEqual(snap["status"], recon_controller.STATE_FAULT_ODOM_DIVERGED)
        self.assertIn("odom_z_out_of_bounds", snap["fault_reason"])
        ctrl.shutdown()

    def test_sandbox_round_blocks_early_fallback_and_active_hides_report_card(self):
        import time as _time

        cfg_raw = json.loads((SCRIPTS_DIR.parent / "config" / "active_recon.json").read_text(encoding="utf-8"))
        cfg = recon_controller.ActiveReconConfig.from_dict(cfg_raw, mode="vlm", budget_override_s=60.0)
        cfg.fallback_wait_s = 0.05
        ctrl = recon_controller.ActiveReconController(cfg_raw, cfg)
        ctrl.state = recon_controller.STATE_ACTIVE
        ctrl._plan_in_flight = True
        ctrl._sandbox_round_in_flight = True
        ctrl._preview_candidates = [{"id": "H01", "viewpoint": [5.0, 0.0, 12.0, 0.0], "expected_gain": 200, "utility": 15.0}]
        ctrl._preview_greedy = {"plan": ["H01"], "skip": [], "done": False, "reason": "greedy"}
        ctrl._preview_ready_wall_s = _time.monotonic() - 10.0

        # While Round 2 sandbox inference is in flight, fallback_wait MUST NOT preempt
        ctrl._maybe_use_greedy_fallback(10.0)
        self.assertFalse(ctrl._fallback_used_for_plan)
        self.assertIsNone(ctrl.active_candidate)

        # In default ACTIVE phase, mission_report must NOT pop up the green report card
        ctrl._record_web_trace(
            now_s=12.0,
            result={"phase": recon_controller.STATE_ACTIVE, "mission": "default sweep"},
            candidates=[],
            decision={"plan": ["H01"], "reason": "sweep", "mission_report": "premature"},
            source="qwen",
            plan_ids=["H01"],
            qwen_meta={"latency_s": 2.0},
        )
        self.assertIsNone(ctrl.latest_mission_report)
        self.assertEqual(len(ctrl.mission_reports), 0)
        ctrl.shutdown()

    def test_sandbox_candidate_clearance_and_normalized_gain(self):
        sandbox_scripts = SCRIPTS_DIR.parent.parent / "callis_semantic_sandbox" / "scripts"
        if str(sandbox_scripts) not in sys.path:
            sys.path.insert(0, str(sandbox_scripts))
        import sandbox_query  # noqa: E402

        rng = np.random.default_rng(31)
        # Ground road + unknown cluster around (30, 10)
        road = rng.uniform([15.0, -5.0, 0.0], [45.0, 25.0, 0.3], size=(2000, 3)).astype(np.float32)
        road_lbl = np.ones(len(road), dtype=np.uint8)
        unk = rng.uniform([26.0, 6.0, 0.2], [34.0, 14.0, 1.5], size=(2500, 3)).astype(np.float32)
        unk_lbl = np.zeros(len(unk), dtype=np.uint8)
        xyz = np.vstack([road, unk])
        labels = np.concatenate([road_lbl, unk_lbl])

        cfg_raw = json.loads((SCRIPTS_DIR.parent / "config" / "active_recon.json").read_text(encoding="utf-8"))
        cfg = recon_controller.ActiveReconConfig.from_dict(cfg_raw, mode="vlm")
        ctrl = recon_controller.ActiveReconController(cfg_raw, cfg)
        _, _, _, _, sb_cands = ctrl._execute_sandbox_queries(
            sandbox_query,
            xyz,
            labels,
            (0.0, 0.0, 12.0, 0.0),
            [{"tool": "query_semantic_stats", "center_x": 30.0, "center_y": 10.0, "radius_m": 18.0}],
            step_idx=1,
            existing_candidates=[{"expected_gain": 1200}],
        )
        self.assertEqual(len(sb_cands), 1)
        s01 = sb_cands[0]
        self.assertEqual(s01["id"], "S01")
        self.assertGreaterEqual(s01["clearance_m"], 4.0)
        # Normalized gain must respect the existing candidate scale cap (1.25 * 1200 -> floor 3000)
        self.assertLessEqual(s01["expected_gain"], 3000)
        ctrl.shutdown()


if __name__ == "__main__":
    unittest.main()
