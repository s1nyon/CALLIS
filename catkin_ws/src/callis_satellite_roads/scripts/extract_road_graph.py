#!/usr/bin/env python3
"""CLI: Extract vectorized RoadGraph from a georeferenced satellite image (V1-01)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import yaml

PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from callis_satellite_roads.extractors import (  # noqa: E402
    SAMRoadExtractor,
    VisualRoadBaselineExtractor,
)
from callis_satellite_roads.graph_builder import build_road_graph  # noqa: E402
from callis_satellite_roads.imagery import load_satellite_image  # noqa: E402
from callis_satellite_roads.quality_check import evaluate_road_extraction  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config/small_city_satellite.yaml"


def resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, required=True, help="Input satellite RGB PNG")
    p.add_argument("--georef", type=Path, default=None, help="Companion .georef.json")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--extractor", choices=["sam_road", "visual_baseline"], default="sam_road")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--target-gsd", type=float, default=None, help="Override SAM-Road target GSD (m/px)")
    p.add_argument("--road-threshold", type=float, default=None)
    p.add_argument("--topo-threshold", type=float, default=None)
    p.add_argument("--tta-d4", action="store_true", default=None, help="Enable 8-way dihedral TTA for SAM-Road")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--eval-world", type=Path, default=None, help="Optional Gazebo .world for offline GT evaluation ONLY")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rgb, geo, img_meta = load_satellite_image(args.image, args.georef)

    if args.extractor == "sam_road":
        scfg = cfg["sam_road"]
        extractor = SAMRoadExtractor(
            repo_dir=resolve_path(scfg["repo_dir"]),
            config_path=resolve_path(scfg["config_path"]),
            checkpoint_path=resolve_path(scfg["checkpoint_path"]),
            checkpoint_sha256=str(scfg.get("checkpoint_sha256", "")),
            device=args.device or str(scfg.get("device", "cuda")),
            target_gsd_m=float(args.target_gsd if args.target_gsd is not None else scfg.get("target_gsd_m", 1.0)),
            road_threshold=float(args.road_threshold if args.road_threshold is not None else scfg.get("road_threshold", 0.364)),
            itsc_threshold=float(scfg.get("itsc_threshold", 0.248)),
            topo_threshold=float(args.topo_threshold if args.topo_threshold is not None else scfg.get("topo_threshold", 0.500)),
            patch_size=int(scfg.get("patch_size", 512)),
            tta_d4=bool(args.tta_d4 if args.tta_d4 is not None else scfg.get("tta_d4", False)),
        )
    else:
        extractor = VisualRoadBaselineExtractor()

    result = extractor.extract(rgb, geo)
    gcfg = cfg.get("graph_postprocess", {})
    graph = build_road_graph(
        result=result,
        geotransform=geo,
        min_component_length_m=float(gcfg.get("min_component_length_m", 15.0)),
        simplify_tolerance_m=float(gcfg.get("simplify_tolerance_m", 1.0)),
        merge_node_radius_m=float(gcfg.get("merge_node_radius_m", 4.0)),
        bridge_gap_max_m=float(gcfg.get("bridge_gap_max_m", 12.0)),
        default_road_width_m=float(gcfg.get("default_road_width_m", 8.0)),
    )
    graph.metadata.update(
        {
            "source_image": str(args.image),
            "geotransform": geo.to_dict(),
            "extractor_metadata": result.metadata,
        }
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    graph.save_json(out_dir / "road_graph.json")
    Image.fromarray((np.clip(result.road_prob, 0.0, 1.0) * 255).astype(np.uint8), mode="L").save(
        out_dir / "road_prob.png"
    )
    Image.fromarray((result.road_mask.astype(np.uint8) * 255), mode="L").save(
        out_dir / "road_mask.png"
    )
    if result.keypoint_prob is not None:
        Image.fromarray((np.clip(result.keypoint_prob, 0.0, 1.0) * 255).astype(np.uint8), mode="L").save(
            out_dir / "keypoint_prob.png"
        )

    summary = {
        "extractor": result.extractor_name,
        "graph_summary": graph.to_dict()["summary"],
        "extractor_metadata": result.metadata,
    }
    if args.eval_world is not None:
        qc = evaluate_road_extraction(result, graph, args.eval_world, geo)
        (out_dir / "quality_report.json").write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
        summary["quality_check"] = qc

    (out_dir / "extraction_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
