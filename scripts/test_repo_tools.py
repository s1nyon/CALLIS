#!/usr/bin/env python3
"""Unit tests for repository governance tools (export_deliverable & summarize_experiments)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import export_deliverable  # noqa: E402
import summarize_experiments  # noqa: E402


def test_export_deliverable_manifest_records_git_dirty(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("hello", encoding="utf-8")
    orig_root = export_deliverable.REPO_ROOT
    try:
        export_deliverable.REPO_ROOT = tmp_path
        manifest = export_deliverable.build_manifest(
            profile="low_alt",
            description="test",
            files=[sample],
            forbidden_patterns=[],
            compute_hashes=True,
            git_dirty=True,
        )
    finally:
        export_deliverable.REPO_ROOT = orig_root

    assert manifest["git_dirty"] is True
    assert manifest["file_count"] == 1
    assert manifest["files"][0]["path"] == "sample.txt"
    assert "sha256" in manifest["files"][0]


def test_summarize_experiments_honest_reg_failure_and_gt_detection(tmp_path: Path) -> None:
    orig_root = summarize_experiments.REPO_ROOT
    try:
        summarize_experiments.REPO_ROOT = tmp_path

        # 1) reg run that failed to arrive, even if manifest omitted arrived
        reg_dir = tmp_path / "artifacts" / "sitl" / "low_alt" / "reg_run_20261209"
        reg_dir.mkdir(parents=True)
        (reg_dir / "run_manifest.json").write_text(
            json.dumps(
                {
                    "run_id": "reg_run_20261209",
                    "profile": "low_alt",
                    "date": "2026-12-09",
                    "git_dirty": True,
                    "metrics": {"total_voxels": 1000},
                }
            ),
            encoding="utf-8",
        )
        (reg_dir / "ugv_nav_summary.json").write_text(
            json.dumps({"status": {"arrived": False, "state": "WAITING_UAV_SCOUT"}}),
            encoding="utf-8",
        )
        (reg_dir / "sitl_telemetry.json").write_text(
            json.dumps(
                {
                    "loc_series": [
                        {
                            "locked_xy_rmse_m": 0.31,
                            "reg_attempts": 100,
                            "reg_rejected": 28,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

        # 2) gt run with continuous_correction=True in log and no manifest
        gt_dir = tmp_path / "artifacts" / "sitl" / "low_alt" / "gt_run_20261207"
        gt_dir.mkdir(parents=True)
        (gt_dir / "sitl.log").write_text(
            "UGV odometry aligned callis_map -> odom (continuous_correction=True)\n",
            encoding="utf-8",
        )
        (gt_dir / "ugv_nav_summary.json").write_text(
            json.dumps({"status": {"arrived": True}}),
            encoding="utf-8",
        )

        reg_rec = summarize_experiments.load_run_record("low_alt", reg_dir, "structured")
        gt_rec = summarize_experiments.load_run_record("low_alt", gt_dir, "structured")
    finally:
        summarize_experiments.REPO_ROOT = orig_root

    assert reg_rec["arrived"] is False
    assert reg_rec["ugv_localization"] == "reg"
    assert abs(float(reg_rec["loc_xy_rmse_m"]) - 0.31) < 1e-6
    assert abs(float(reg_rec["reg_reject_ratio"]) - 0.28) < 1e-6
    assert reg_rec["git_dirty"] is True
    reg_badge = summarize_experiments.render_status_cell(reg_rec)
    assert "FAIL(未到达)" in reg_badge
    assert "reg" in reg_badge
    assert "DIRTY" in reg_badge

    assert gt_rec["arrived"] is True
    assert gt_rec["ugv_localization"] == "gt_continuous"
    gt_badge = summarize_experiments.render_status_cell(gt_rec)
    assert "NO_MANIFEST" in gt_badge
    assert "PASS" in gt_badge
    assert "gt(真值)" in gt_badge
