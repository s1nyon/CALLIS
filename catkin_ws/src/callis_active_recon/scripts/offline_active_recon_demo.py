#!/usr/bin/env python3
"""Offline prototype for Qwen-directed Unknown-region active mapping.

Runs Steps 1 & 2 on an existing Callis 3-D semantic ``.npz`` map:
  1. Extract Unknown hole clusters and coverage summary.
  2. Plan safe camera viewpoints & expected gains (Top-K <= 10).
  3. Render the Set-of-Mark (SoM) top-down PNG.
  4. Compare deterministic greedy, Qwen Scheme A (LLM text-only), and
     Qwen Scheme B (VLM text + SoM image) on the same candidates.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[3]
VLM_SCRIPTS_DIR = REPO_ROOT / "catkin_ws" / "src" / "callis_vlm" / "scripts"
for _p in (SCRIPTS_DIR, VLM_SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import hole_extractor  # noqa: E402
import qwen_client  # noqa: E402
import recon_prompt  # noqa: E402
import som_renderer  # noqa: E402
import viewpoint_planner  # noqa: E402


DEFAULT_MAP_NPZ = (
    REPO_ROOT
    / "artifacts/sitl/small_city_gnss_fusion_20261129/small_city_semantic_gnss_fused.npz"
)
DEFAULT_TRAJ_CSV = (
    REPO_ROOT
    / "artifacts/sitl/small_city_gnss_fusion_20261129/trajectory_gnss_fused.csv"
)
DEFAULT_RECON_CFG = SCRIPTS_DIR.parent / "config" / "active_recon.json"
DEFAULT_VLM_CFG = REPO_ROOT / "catkin_ws/src/callis_vlm/config/qwen_active_recon.json"
DEFAULT_CLASSES_CFG = (
    REPO_ROOT / "catkin_ws/src/callis_road_segmentation/config/semantic_classes_v1.json"
)
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts/sitl/active_recon_offline_20261129"


def _load_trajectory_xy(csv_path: Optional[Path]) -> Optional[np.ndarray]:
    if csv_path is None or not csv_path.is_file():
        return None
    rows: List[Tuple[float, float]] = []
    with csv_path.open("r", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            x_key = "fused_x_m" if "fused_x_m" in row else "x_m"
            y_key = "fused_y_m" if "fused_y_m" in row else "y_m"
            if x_key in row and y_key in row:
                rows.append((float(row[x_key]), float(row[y_key])))
    if not rows:
        return None
    return np.asarray(rows, dtype=np.float64)


def _build_qwen_payload(
    mission_text: str,
    uav_pose: Tuple[float, float, float, float],
    budget_left_s: float,
    coverage: hole_extractor.CoverageSummary,
    candidates: List[viewpoint_planner.ViewpointCandidate],
    history: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "mission": mission_text,
        "uav": {
            "xyz": [round(float(uav_pose[0]), 1), round(float(uav_pose[1]), 1), round(float(uav_pose[2]), 1)],
            "yaw_deg": round(float(np.degrees(uav_pose[3])) % 360.0, 1),
        },
        "budget": {"time_left_s": round(float(budget_left_s), 1)},
        "coverage": {
            "overall_pct": round(float(coverage.overall_known_pct), 2),
            "ground_pct": round(float(coverage.layers["ground"]["known_pct"]), 2),
            "facade_pct": round(float(coverage.layers["facade"]["known_pct"]), 2),
            "roof_pct": round(float(coverage.layers["roof"]["known_pct"]), 2),
        },
        "candidates": [c.to_prompt_dict() for c in candidates],
        "history": history,
    }


def _run_qwen_mode(
    client: qwen_client.QwenClient,
    payload: Dict[str, Any],
    valid_ids: List[str],
    max_plan_length: int,
    image_png_bytes: Optional[bytes],
) -> Dict[str, Any]:
    include_image = image_png_bytes is not None
    system_prompt, user_text = recon_prompt.build_recon_prompts(
        payload, include_image=include_image, max_plan_length=max_plan_length
    )
    res = client.chat_json(system_prompt, user_text, image_png_bytes=image_png_bytes)
    decision = None
    validation_error = None
    if res.ok:
        decision, validation_error = recon_prompt.validate_recon_decision(
            res.parsed, valid_ids=valid_ids, max_plan_length=max_plan_length
        )
    return {
        "ok": bool(res.ok and decision is not None),
        "mode": res.mode,
        "model": res.model,
        "latency_s": res.latency_s,
        "usage": res.usage,
        "http_status": res.http_status,
        "error": res.error or validation_error,
        "decision": decision,
        "raw_parsed": res.parsed,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run offline Unknown-hole extraction, viewpoint planning, SoM render, and Qwen A/B test."
    )
    parser.add_argument("--map-npz", type=Path, default=DEFAULT_MAP_NPZ)
    parser.add_argument("--trajectory-csv", type=Path, default=DEFAULT_TRAJ_CSV)
    parser.add_argument("--recon-config", type=Path, default=DEFAULT_RECON_CFG)
    parser.add_argument("--vlm-config", type=Path, default=DEFAULT_VLM_CFG)
    parser.add_argument("--classes-config", type=Path, default=DEFAULT_CLASSES_CFG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--uav-xyz", type=float, nargs=3, default=[0.0, 0.0, 7.0])
    parser.add_argument("--uav-yaw-deg", type=float, default=0.0)
    parser.add_argument("--skip-qwen", action="store_true")
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    recon_cfg = json.loads(args.recon_config.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    data = np.load(args.map_npz, allow_pickle=True)
    xyz = np.asarray(data["xyz"], dtype=np.float32)
    labels = np.asarray(data["labels"], dtype=np.uint8)
    load_s = time.monotonic() - t0

    uav_pose = (
        float(args.uav_xyz[0]),
        float(args.uav_xyz[1]),
        float(args.uav_xyz[2]),
        float(np.radians(args.uav_yaw_deg)),
    )

    t1 = time.monotonic()
    hole_cfg = hole_extractor.HoleExtractorConfig.from_dict(recon_cfg)
    holes, coverage = hole_extractor.extract_unknown_holes(xyz, labels, hole_cfg)
    hole_s = time.monotonic() - t1

    t2 = time.monotonic()
    vp_cfg = viewpoint_planner.ViewpointPlannerConfig.from_dict(recon_cfg)
    cam_cfg = viewpoint_planner.CameraModel.from_dict(recon_cfg)
    candidates = viewpoint_planner.plan_viewpoint_candidates(
        xyz, labels, holes, uav_pose=uav_pose, config=vp_cfg, camera=cam_cfg
    )
    vp_s = time.monotonic() - t2

    traj_xy = _load_trajectory_xy(args.trajectory_csv)
    t3 = time.monotonic()
    som_cfg = recon_cfg.get("som_renderer", {})
    roi = recon_cfg.get("roi_bounds_xy_m")
    bounds_xy = None
    if isinstance(roi, dict):
        bounds_xy = (
            float(roi["x_min"]),
            float(roi["y_min"]),
            float(roi["x_max"]),
            float(roi["y_max"]),
        )
    som_path = args.output_dir / "som_topdown_candidates.png"
    png_bytes, render_meta = som_renderer.render_som_topdown(
        xyz,
        labels,
        candidates,
        uav_pose=uav_pose,
        trajectory_xy=traj_xy,
        classes_config_path=args.classes_config,
        max_size_px=int(som_cfg.get("max_size_px", 768)),
        background_hex=str(som_cfg.get("background_hex", "#171d24")),
        unknown_highlight_hex=str(som_cfg.get("unknown_highlight_hex", "#FF3DF0")),
        bounds_xy=bounds_xy,
        title="Callis Active Recon — Unknown Candidates (H01..H{:02d})".format(len(candidates)),
        output_path=som_path,
    )
    render_s = time.monotonic() - t3

    mission_text = str(recon_cfg.get("mission_text", recon_prompt.DEFAULT_MISSION_TEXT))
    budget_s = float(recon_cfg.get("budget_s", 300.0))
    payload = _build_qwen_payload(
        mission_text=mission_text,
        uav_pose=uav_pose,
        budget_left_s=budget_s,
        coverage=coverage,
        candidates=candidates,
        history=[],
    )
    valid_ids = [c.candidate_id for c in candidates]
    greedy_decision = viewpoint_planner.select_greedy_plan(candidates, max_plan_length=3)

    qwen_llm = None
    qwen_vlm = None
    if not args.skip_qwen and candidates:
        client_cfg = qwen_client.load_client_config(
            str(args.vlm_config), model_override=args.model
        )
        client = qwen_client.QwenClient(client_cfg)
        max_plan_len = int(json.loads(args.vlm_config.read_text(encoding="utf-8")).get("max_plan_length", 3))
        qwen_llm = _run_qwen_mode(client, payload, valid_ids, max_plan_len, image_png_bytes=None)
        qwen_vlm = _run_qwen_mode(client, payload, valid_ids, max_plan_len, image_png_bytes=png_bytes)

    report = {
        "map_npz": str(args.map_npz),
        "timings_s": {
            "load_npz": round(load_s, 3),
            "extract_holes": round(hole_s, 3),
            "plan_viewpoints": round(vp_s, 3),
            "render_som": round(render_s, 3),
        },
        "coverage": coverage.to_dict(),
        "hole_count": len(holes),
        "candidate_count": len(candidates),
        "candidates": [c.to_prompt_dict() for c in candidates],
        "render_meta": render_meta,
        "som_image_path": str(som_path),
        "som_image_kb": round(len(png_bytes) / 1024.0, 1),
        "decisions": {
            "greedy": greedy_decision,
            "qwen_llm": qwen_llm,
            "qwen_vlm": qwen_vlm,
        },
    }
    report_path = args.output_dir / "offline_recon_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== Callis Offline Active Recon Demo ===")
    print(f"Map: {args.map_npz.name} ({len(xyz):,} voxels, loaded in {load_s:.2f}s)")
    print(
        f"Coverage: overall={coverage.overall_known_pct:.2f}% "
        f"(ground={coverage.layers['ground']['known_pct']:.1f}%, "
        f"facade={coverage.layers['facade']['known_pct']:.1f}%, "
        f"roof={coverage.layers['roof']['known_pct']:.1f}%)"
    )
    print(
        f"Extracted {len(holes)} holes in {hole_s:.2f}s -> "
        f"{len(candidates)} safe viewpoints in {vp_s:.2f}s -> "
        f"SoM PNG ({render_meta['width']}x{render_meta['height']}, {len(png_bytes)/1024:.1f} KB) in {render_s:.2f}s"
    )
    for c in candidates:
        d = c.to_prompt_dict()
        print(
            f"  {d['id']} [{d['layer']:6s}] hole={d['hole_xyz']} unk={d['unk_vox']:6d} "
            f"view={d['view_xyz']} yaw={d['yaw_deg']:5.1f}deg gain={d['expected_gain']:6d} "
            f"cost={d['cost_m']:5.1f}m util={d['utility']:6.1f} ctx={d['context']}"
        )
    print(f"Greedy   : {greedy_decision}")
    if qwen_llm is not None:
        print(
            f"Qwen LLM : ok={qwen_llm['ok']} t={qwen_llm['latency_s']:.2f}s "
            f"usage={qwen_llm['usage']} decision={qwen_llm['decision']} err={qwen_llm['error']}"
        )
    if qwen_vlm is not None:
        print(
            f"Qwen VLM : ok={qwen_vlm['ok']} t={qwen_vlm['latency_s']:.2f}s "
            f"usage={qwen_vlm['usage']} decision={qwen_vlm['decision']} err={qwen_vlm['error']}"
        )
    print(f"Saved report -> {report_path}")
    print(f"Saved SoM PNG -> {som_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
