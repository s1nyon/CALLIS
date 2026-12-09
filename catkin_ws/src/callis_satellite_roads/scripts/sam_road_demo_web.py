#!/usr/bin/env python3
"""Interactive SAM-Road global mission window for CALLIS.

The console is intentionally built from the Python standard library only.  It
serves the real Gazebo satellite image, SAM-Road road probability/mask outputs,
the vector road graph and a clickable global mission canvas.  ROS is optional:
``rospy`` is imported lazily inside a background thread only when
``--ros-bridge`` is explicitly requested.

Backward compatibility
----------------------
``SamRoadDemoServer`` and ``load_route_bundle`` keep their original public
signatures and HTTP endpoints.  The new interactive arguments and JSON APIs are
purely additive, so existing launch scripts keep working.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import signal
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union
from urllib.parse import urlsplit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEFAULT_ROUTE_CONFIG = (
    _REPO_ROOT
    / "catkin_ws"
    / "src"
    / "callis_uav_survey"
    / "config"
    / "callis_7m_small_city_sam_road_full.json"
)
_DEFAULT_ROAD_GRAPH = (
    _REPO_ROOT
    / "artifacts"
    / "sitl"
    / "small_city_sam_road_20261129"
    / "sam_road_gsd0p5_tta"
    / "road_graph.json"
)

# Make ``callis_satellite_roads`` importable when the script is run directly
# from a source checkout (without a catkin install / PYTHONPATH).
_PACKAGE_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_SRC))

from callis_satellite_roads.route_planner import SamRoadRoutePlanner  # noqa: E402

__all__ = ["SamRoadDemoServer", "load_route_bundle", "SamRoadRoutePlanner"]


def _resolve_repo_path(raw: Optional[Union[str, Path]], repo_root: Path) -> Optional[Path]:
    """Resolve an absolute or repository-relative path, returning None if absent."""
    if raw is None or str(raw).strip() == "":
        return None
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate if candidate.exists() else None
    joined = (repo_root / candidate).resolve()
    return joined if joined.exists() else None


def _read_json_mapping(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def load_route_bundle(
    route_config_path: Union[str, Path],
    road_graph_path: Optional[Union[str, Path]] = None,
    satellite_image_path: Optional[Union[str, Path]] = None,
    road_prob_path: Optional[Union[str, Path]] = None,
    road_mask_path: Optional[Union[str, Path]] = None,
    repo_root: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Optional[Path]]]:
    """Load route JSON, road graph JSON, and asset paths into a JSON-ready bundle.

    The original behaviour is preserved for existing route configs.  When the
    route config is missing (for example the legacy
    ``callis_7m_small_city_sam_road_full.json``), the function gracefully falls
    back to ``road_graph.json`` and builds a minimal route bundle instead of
    raising ``FileNotFoundError``.
    """
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    route_path = Path(route_config_path).resolve()

    rg_path: Optional[Path] = None
    if road_graph_path:
        rg_path = Path(road_graph_path).resolve()
        if not rg_path.is_file():
            rg_path = None

    route_data: Dict[str, Any] = {}
    route_missing = not route_path.is_file()
    if not route_missing:
        route_data = json.loads(route_path.read_text(encoding="utf-8"))
        if not isinstance(route_data, dict):
            route_data = {}

    if rg_path is None:
        configured_graph = _resolve_repo_path(route_data.get("road_graph_path"), root)
        if configured_graph is not None:
            rg_path = configured_graph
    if rg_path is None and route_missing:
        rg_path = _DEFAULT_ROAD_GRAPH if _DEFAULT_ROAD_GRAPH.is_file() else None

    road_graph: Dict[str, Any] = _read_json_mapping(rg_path)
    if not road_graph and not route_missing:
        # Keep a valid (possibly empty) graph instead of failing the whole page.
        road_graph = {}
    if route_missing:
        route_data = {
            "route_name": rg_path.parent.name if rg_path is not None else route_path.stem,
            "extractor": road_graph.get("extractor", "sam_road"),
            "road_graph_path": str(rg_path) if rg_path is not None else None,
        }

    rg_meta = road_graph.get("metadata") if isinstance(road_graph.get("metadata"), dict) else {}
    sat_path: Optional[Path] = (
        Path(satellite_image_path).resolve() if satellite_image_path else None
    )
    if sat_path is None:
        sat_path = _resolve_repo_path(rg_meta.get("source_image"), root)

    prob_path: Optional[Path] = Path(road_prob_path).resolve() if road_prob_path else None
    mask_path: Optional[Path] = Path(road_mask_path).resolve() if road_mask_path else None
    if rg_path is not None:
        if prob_path is None and (rg_path.parent / "road_prob.png").is_file():
            prob_path = rg_path.parent / "road_prob.png"
        if mask_path is None and (rg_path.parent / "road_mask.png").is_file():
            mask_path = rg_path.parent / "road_mask.png"

    geotransform = rg_meta.get("geotransform") or {
        "origin_x_m": -92.0,
        "origin_y_m": 128.0,
        "pixel_size_x_m": 0.25,
        "pixel_size_y_m": 0.25,
        "width_px": 1024,
        "height_px": 1024,
    }

    takeoff_xy = route_data.get("takeoff_xy_m") or [0.0, 0.0]
    try:
        tx = float(takeoff_xy[0])
        ty = float(takeoff_xy[1])
    except (TypeError, ValueError, IndexError):
        tx, ty = 0.0, 0.0

    waypoints_world: List[Dict[str, float]] = []
    for idx, wp in enumerate(route_data.get("waypoints") or []):
        try:
            waypoints_world.append(
                {
                    "index": idx,
                    "x_m": round(tx + float(wp.get("x_m", 0.0)), 3),
                    "y_m": round(ty + float(wp.get("y_m", 0.0)), 3),
                    "yaw_deg": round(float(wp.get("yaw_deg", 0.0)), 1),
                }
            )
        except (TypeError, ValueError, AttributeError):
            continue

    nodes = []
    for node in road_graph.get("nodes") or []:
        try:
            nodes.append(
                {
                    "id": node.get("node_id"),
                    "x_m": round(float(node.get("x_m", 0.0)), 3),
                    "y_m": round(float(node.get("y_m", 0.0)), 3),
                    "kind": str(node.get("kind", "junction")),
                }
            )
        except (TypeError, ValueError, AttributeError):
            continue

    edges: List[List[List[float]]] = []
    for edge in road_graph.get("edges") or []:
        pts = edge.get("polyline_xy_m") or edge.get("points") or []
        clean_pts = [
            [round(float(p[0]), 3), round(float(p[1]), 3)]
            for p in pts
            if isinstance(p, (list, tuple)) and len(p) >= 2
        ]
        if len(clean_pts) >= 2:
            edges.append(clean_pts)

    xs = [w["x_m"] for w in waypoints_world] + [n["x_m"] for n in nodes]
    ys = [w["y_m"] for w in waypoints_world] + [n["y_m"] for n in nodes]
    if xs and ys:
        pad_x = 34.0
        pad_y = 24.0
        crop_bounds = {
            "x_min": round(min(xs) - pad_x, 1),
            "x_max": round(max(xs) + pad_x, 1),
            "y_min": round(min(ys) - pad_y, 1),
            "y_max": round(max(ys) + pad_y, 1),
        }
    else:
        crop_bounds = {"x_min": -85.0, "x_max": 155.0, "y_min": -68.0, "y_max": 68.0}

    rg_summary = road_graph.get("summary") if isinstance(road_graph.get("summary"), dict) else {}
    ext_meta = (
        rg_meta.get("extractor_metadata")
        if isinstance(rg_meta.get("extractor_metadata"), dict)
        else {}
    )
    est_flight = (
        route_data.get("estimated_flight")
        if isinstance(route_data.get("estimated_flight"), dict)
        else {}
    )

    ext_summary: Dict[str, Any] = {}
    if rg_path is not None and (rg_path.parent / "extraction_summary.json").is_file():
        try:
            ext_summary = json.loads(
                (rg_path.parent / "extraction_summary.json").read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            ext_summary = {}
    qc = ext_summary.get("quality_check") if isinstance(ext_summary.get("quality_check"), dict) else {}

    bundle: Dict[str, Any] = {
        "route_name": str(route_data.get("route_name", rg_path.parent.name if rg_path else route_path.stem)),
        "extractor": str(route_data.get("extractor", road_graph.get("extractor", "sam_road"))),
        "geotransform": geotransform,
        "crop_bounds_m": crop_bounds,
        "takeoff_xy_m": [tx, ty],
        "summary": {
            "num_nodes": int(rg_summary.get("num_nodes", route_data.get("num_nodes", len(nodes)))),
            "num_edges": int(rg_summary.get("num_edges", route_data.get("num_edges", len(edges)))),
            "road_length_m": round(float(rg_summary.get("total_length_m", 0.0)), 1),
            "route_length_m": round(float(route_data.get("expected_length_m", 0.0)), 1),
            "num_waypoints": len(waypoints_world),
            "altitude_m": float(route_data.get("preferred_altitude_m", 7.0)),
            "speed_mps": float(route_data.get("preferred_speed_mps", 2.0)),
            "estimated_min": round(float(est_flight.get("mission_s", 0.0)) / 60.0, 1),
            "inference_ms": round(float(ext_meta.get("inference_ms", 585.0)), 1),
            "tta_d4": bool(ext_meta.get("tta_d4", False)),
            "precision_pct": round(float(qc.get("precision", 1.0)) * 100.0, 1),
            "centreline_err_m": round(float(qc.get("pred_to_gt_mean_m", 0.41)), 2),
        },
        "nodes": nodes,
        "edges": edges,
        "waypoints": waypoints_world,
        "assets": {
            "satellite": sat_path is not None,
            "road_prob": prob_path is not None,
            "road_mask": mask_path is not None,
        },
    }
    assets: Dict[str, Optional[Path]] = {
        "satellite": sat_path,
        "road_prob": prob_path,
        "road_mask": mask_path,
    }
    return bundle, assets


_ROUTE_PAGE_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CALLIS · SAM-Road 全局任务窗口</title>
<style>
:root {
  --bg: #f6f8fa;
  --surface: #ffffff;
  --surface-soft: #f8fafc;
  --border: #e2e8f0;
  --border-strong: #cbd5e1;
  --text: #0f172a;
  --text-2: #475569;
  --muted: #64748b;
  --blue: #2563eb;
  --blue-soft: #eff6ff;
  --emerald: #059669;
  --emerald-soft: #ecfdf5;
  --amber: #d97706;
  --amber-soft: #fffbeb;
  --red: #dc2626;
  --red-soft: #fef2f2;
  --radius: 12px;
  --mono: "JetBrains Mono", "SFMono-Regular", ui-monospace, Menlo, Consolas, monospace;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  min-height: 100vh;
  background: var(--bg);
  color: var(--text);
  font-family: "Inter", "PingFang SC", "Noto Sans SC", "Microsoft YaHei", system-ui, -apple-system, sans-serif;
  font-size: 14px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}
.topbar {
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 14px 28px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.brand { display: flex; align-items: center; gap: 12px; }
.brand-dot { width: 10px; height: 10px; border-radius: 3px; background: var(--blue); }
.brand h1 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: .01em; }
.brand .sub { font-size: 13px; color: var(--muted); border-left: 1px solid var(--border); padding-left: 12px; }
.top-status { display: flex; align-items: center; gap: 9px; flex-wrap: wrap; }
.status-pill {
  display: inline-flex; align-items: center; gap: 8px;
  padding: 6px 14px; border-radius: 999px; font-size: 12.5px; font-weight: 600;
  background: var(--blue-soft); color: var(--blue); border: 1px solid #bfdbfe;
}
.status-pill.flying { background: var(--emerald-soft); color: var(--emerald); border-color: #a7f3d0; }
.status-pill.recon { background: var(--amber-soft); color: var(--amber); border-color: #fde68a; }
.status-pill::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
.ros-badge {
  display: inline-flex; align-items: center; gap: 7px;
  padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
  background: #f1f5f9; color: var(--muted); border: 1px solid var(--border);
}
.ros-badge::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
.ros-badge.online { background: var(--emerald-soft); color: var(--emerald); border-color: #a7f3d0; }
.ros-badge.error { background: var(--red-soft); color: var(--red); border-color: #fecaca; }

main { max-width: 1380px; margin: 0 auto; padding: 18px 28px 32px; }
.kpi-row { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 16px; }
@media (max-width: 900px) { .kpi-row { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.kpi-card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 13px 16px; }
.kpi-label { font-size: 12px; color: var(--muted); margin-bottom: 4px; }
.kpi-value { font-size: 18px; font-weight: 700; font-family: var(--mono); font-variant-numeric: tabular-nums; }
.kpi-sub { margin-top: 3px; font-size: 12px; color: var(--text-2); }

.canvas-card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 16px 18px 18px; }
.toolbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 12px; }
.tabs { display: inline-flex; flex-wrap: wrap; gap: 6px; padding: 4px; background: var(--bg); border: 1px solid var(--border); border-radius: 10px; }
.tab { border: none; background: transparent; color: var(--text-2); padding: 6px 14px; border-radius: 7px; font-size: 13px; font-weight: 500; cursor: pointer; transition: background .15s ease, color .15s ease; }
.tab:hover { color: var(--text); }
.tab.active { background: var(--surface); color: var(--blue); font-weight: 600; box-shadow: 0 1px 2px rgba(15,23,42,.08); }
.foot-note { color: var(--muted); font-size: 12px; }

.control-bar {
  display: flex; flex-wrap: wrap; align-items: center; gap: 10px 14px;
  padding: 11px 12px; margin-bottom: 12px;
  background: var(--surface-soft); border: 1px solid var(--border); border-radius: 10px;
}
.control-group { display: inline-flex; align-items: center; gap: 7px; }
.control-group label { font-size: 12px; color: var(--muted); white-space: nowrap; }
.control-group select, .control-group input {
  height: 32px; border: 1px solid var(--border-strong); border-radius: 7px;
  background: var(--surface); color: var(--text); padding: 0 9px; font-size: 12.5px; outline: none;
}
.control-group select:focus, .control-group input:focus { border-color: var(--blue); box-shadow: 0 0 0 3px rgba(37,99,235,.1); }
.control-group input { width: 84px; font-family: var(--mono); }
.control-group input.alt { width: 66px; }
.btn {
  height: 32px; border-radius: 7px; border: 1px solid transparent; padding: 0 15px;
  font-size: 12.5px; font-weight: 650; cursor: pointer; transition: filter .15s ease, transform .05s ease;
  white-space: nowrap;
}
.btn:active { transform: translateY(1px); }
.btn:disabled { opacity: .55; cursor: not-allowed; }
.btn.primary { background: var(--blue); color: #fff; }
.btn.primary:hover { filter: brightness(1.06); }
.btn.danger { background: #fff; color: var(--red); border-color: #fecaca; }
.btn.danger:hover { background: var(--red-soft); }
.chk { display: inline-flex; align-items: center; gap: 6px; font-size: 12.5px; color: var(--text-2); white-space: nowrap; cursor: pointer; user-select: none; }
.chk input { width: 14px; height: 14px; margin: 0; accent-color: var(--blue); cursor: pointer; }
.live-readout { margin-left: auto; display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 12px; color: var(--text-2); font-family: var(--mono); }
.live-readout span b { color: var(--text); font-weight: 650; }
.live-readout .accent { color: var(--emerald); }

.canvas-stage { position: relative; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; background: #f1f5f9; }
canvas#map-canvas { display: block; width: 100%; height: auto; cursor: crosshair; }
.toast {
  position: absolute; left: 50%; bottom: 18px; transform: translate(-50%, 8px);
  background: rgba(15,23,42,.9); color: #fff; padding: 8px 15px; border-radius: 8px;
  font-size: 12.5px; opacity: 0; pointer-events: none; transition: opacity .18s ease, transform .18s ease;
  max-width: 80%; text-align: center;
}
.toast.show { opacity: 1; transform: translate(-50%, 0); }
.legend { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px 18px; margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--border); font-size: 12.5px; color: var(--text-2); }
.legend-items { display: flex; flex-wrap: wrap; align-items: center; gap: 16px; }
.legend-item { display: inline-flex; align-items: center; gap: 7px; }
.swatch { display: inline-block; width: 14px; height: 4px; border-radius: 99px; }
.swatch.dot { width: 9px; height: 9px; border-radius: 50%; }
.swatch.star { width: 10px; height: 10px; border-radius: 2px; transform: rotate(45deg); }
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <span class="brand-dot" aria-hidden="true"></span>
    <h1>CALLIS · SAM-Road 全局任务窗口</h1>
    <span class="sub">卫星路网 → 点击规划 → UAV / UGV 双机协同</span>
  </div>
  <div class="top-status">
    <span id="ros-badge" class="ros-badge">ROS 未启用（Web 预览）</span>
    <span id="stage-pill" class="status-pill">等待任务 · 在卫星地图上点击目标点</span>
  </div>
</header>

<main>
  <section class="kpi-row">
    <div class="kpi-card">
      <div class="kpi-label">卫星道路提取模型</div>
      <div class="kpi-value">SAM-Road</div>
      <div class="kpi-sub" id="kpi-infer">ViT-B 零样本 · 推理 0.58 s/帧</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">矢量路网拓扑</div>
      <div class="kpi-value" id="kpi-graph">--</div>
      <div class="kpi-sub" id="kpi-graph-sub">像素精度 100% · 中心线误差 0.81 m</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">当前全局任务</div>
      <div class="kpi-value" id="kpi-route">--</div>
      <div class="kpi-sub" id="kpi-route-sub">尚未规划 · 点击地图或输入坐标</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">飞行执行参数</div>
      <div class="kpi-value" id="kpi-alt">--</div>
      <div class="kpi-sub">SUPER 三维局部避障 · 高度可配置</div>
    </div>
  </section>

  <section class="canvas-card">
    <div class="toolbar">
      <div class="tabs" role="tablist">
        <button class="tab active" data-view="combined" type="button">综合视图</button>
        <button class="tab" data-view="sam" type="button">① SAM-Road 分割概率图</button>
        <button class="tab" data-view="graph" type="button">② 矢量路网拓扑</button>
        <button class="tab" data-view="route" type="button">③ CPP 建图航线</button>
      </div>
      <span class="foot-note" id="route-name-label"></span>
    </div>

    <div class="control-bar">
      <div class="control-group">
        <label for="mode-select">任务模式</label>
        <select id="mode-select">
          <option value="coop">双机协同 (UAV沿路网探路 + UGV前往)</option>
          <option value="uav_only">仅UAV沿路网飞往 (SUPER避障)</option>
        </select>
      </div>
      <div class="control-group">
        <label for="target-x">X</label>
        <input id="target-x" class="coord" type="number" step="0.1" placeholder="map X">
        <label for="target-y">Y</label>
        <input id="target-y" class="coord" type="number" step="0.1" placeholder="map Y">
        <label for="target-alt">高度 m</label>
        <input id="target-alt" class="alt" type="number" step="0.5" placeholder="7.0">
        <span class="foot-note">callis_map</span>
      </div>
      <button id="plan-btn" class="btn primary" type="button">规划并出发</button>
      <label class='chk' title="勾选后单击地图会立即规划并下发；默认仅预览，需再点「规划并出发」"><input id='instant-go' type='checkbox'> 单击即出发</label>
      <button id="stop-btn" class="btn danger" type="button">悬停 / 停止</button>
      <div class="live-readout">
        <span>UAV <b id="live-uav">--</b></span>
        <span>UGV <b id="live-ugv">--</b></span>
        <span>航线 <b id="live-route">--</b></span>
        <span>航点 <b id="live-wp">--</b></span>
      </div>
    </div>

    <div class="canvas-stage">
      <canvas id="map-canvas" width="1200" height="640"></canvas>
      <div id="toast" class="toast"></div>
    </div>

    <div class="legend">
      <div class="legend-items">
        <span class="legend-item"><i class="swatch" style="background:#38bdf8;height:8px;opacity:.75;"></i>SAM-Road 道路概率</span>
        <span class="legend-item"><i class="swatch" style="background:#2563eb;"></i>矢量路网边</span>
        <span class="legend-item"><i class="swatch" style="background:linear-gradient(90deg,#10b981,#0284c7);"></i>SAM-Road 全局任务航线</span>
        <span class="legend-item"><i class="swatch" style="background:#f59e0b;"></i>预览航线（未下发）</span>
        <span class="legend-item"><i class="swatch dot" style="background:#0ea5e9;"></i>UAV 实时位姿</span>
        <span class="legend-item"><i class="swatch dot" style="background:#f97316;"></i>UGV 实时位姿</span>
        <span class="legend-item"><i class="swatch dot" style="background:#ef4444;"></i>点击目标</span>
      </div>
      <span class="foot-note">点击卫星图任意位置 · 自动换算 Gazebo world → callis_map 并规划</span>
    </div>
  </section>
</main>

<script>
(function () {
  "use strict";
  var canvas = document.getElementById("map-canvas");
  var ctx = canvas.getContext("2d");
  var bundle = null;
  var satImg = null;
  var probCanvas = null;
  var currentView = "combined";
  var liveState = null;
  var activeRoute = null;
  var targetMap = null;
  var animSeconds = 0;
  var lastFrame = performance.now();
  var lastRender = 0;
  var viewTransform = null;
  var busy = false;
  var previewState = null;
  var previewBusy = false;

  function loadImage(src) {
    return new Promise(function (resolve) {
      var img = new Image();
      img.onload = function () { resolve(img); };
      img.onerror = function () { resolve(null); };
      img.src = src;
    });
  }

  function buildProbOverlay(img) {
    if (!img) return null;
    var off = document.createElement("canvas");
    off.width = img.width;
    off.height = img.height;
    var octx = off.getContext("2d");
    octx.drawImage(img, 0, 0);
    var data = octx.getImageData(0, 0, off.width, off.height);
    var px = data.data;
    for (var i = 0; i < px.length; i += 4) {
      var v = px[i];
      if (v < 28) {
        px[i + 3] = 0;
      } else {
        var norm = Math.min(1, (v - 28) / 227);
        px[i] = 56;
        px[i + 1] = 189;
        px[i + 2] = 248;
        px[i + 3] = Math.round(norm * 190);
      }
    }
    octx.putImageData(data, 0, 0);
    return off;
  }

  function mapOrigin() {
    if (liveState && liveState.map_origin_xy) return liveState.map_origin_xy;
    if (bundle && bundle.map_origin_xy) return bundle.map_origin_xy;
    return [3.0, 0.0];
  }

  function worldToMap(wx, wy) {
    var o = mapOrigin();
    return [wx - o[0], wy - o[1]];
  }

  function mapToWorld(mx, my) {
    var o = mapOrigin();
    return [mx + o[0], my + o[1]];
  }

  function drawArrow(x1, y1, x2, y2, color, size) {
    var dx = x2 - x1;
    var dy = y2 - y1;
    var len = Math.hypot(dx, dy);
    if (len < 24) return;
    var mx = (x1 + x2) * 0.5;
    var my = (y1 + y2) * 0.5;
    var ang = Math.atan2(dy, dx);
    var sz = size || 7;
    ctx.save();
    ctx.translate(mx, my);
    ctx.rotate(ang);
    ctx.beginPath();
    ctx.moveTo(sz, 0);
    ctx.lineTo(-sz * 0.7, -sz * 0.6);
    ctx.lineTo(-sz * 0.7, sz * 0.6);
    ctx.closePath();
    ctx.fillStyle = color;
    ctx.fill();
    ctx.restore();
  }

  function drawStar(x, y, outerR, innerR) {
    ctx.beginPath();
    for (var i = 0; i < 10; i += 1) {
      var r = (i % 2 === 0) ? outerR : innerR;
      var a = -Math.PI / 2 + i * Math.PI / 5;
      var px = x + Math.cos(a) * r;
      var py = y + Math.sin(a) * r;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
  }

  function drawTarget(x, y) {
    var pulse = 1 + 0.16 * Math.sin(animSeconds * 5.2);
    ctx.save();
    ctx.beginPath();
    ctx.arc(x, y, 15 * pulse, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(239, 68, 68, 0.15)";
    ctx.fill();
    ctx.beginPath();
    ctx.arc(x, y, 9.5 * pulse, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(239, 68, 68, 0.7)";
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x, y, 5.5, 0, Math.PI * 2);
    ctx.fillStyle = "#ef4444";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x, y + 8);
    ctx.lineTo(x - 4.5, y + 15);
    ctx.lineTo(x + 4.5, y + 15);
    ctx.closePath();
    ctx.fillStyle = "#ef4444";
    ctx.fill();
    ctx.font = "600 12px Inter, PingFang SC, sans-serif";
    ctx.textAlign = "left";
    ctx.lineWidth = 3.2;
    ctx.strokeStyle = "rgba(255,255,255,.9)";
    ctx.strokeText("目标", x + 13, y - 9);
    ctx.fillStyle = "#b91c1c";
    ctx.fillText("目标", x + 13, y - 9);
    ctx.restore();
  }

  function drawUav(x, y, yawDeg) {
    var yaw = -Number(yawDeg || 0) * Math.PI / 180;
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(yaw);
    ctx.shadowColor = "rgba(14, 165, 233, .55)";
    ctx.shadowBlur = 9;
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(-8, -8); ctx.lineTo(8, 8);
    ctx.moveTo(8, -8); ctx.lineTo(-8, 8);
    ctx.stroke();
    ctx.shadowBlur = 0;
    [[-9, -9], [9, -9], [-9, 9], [9, 9]].forEach(function (p) {
      ctx.beginPath();
      ctx.arc(p[0], p[1], 4.4, 0, Math.PI * 2);
      ctx.fillStyle = "#0ea5e9";
      ctx.fill();
      ctx.lineWidth = 1.4;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();
    });
    ctx.beginPath();
    ctx.arc(0, 0, 4.4, 0, Math.PI * 2);
    ctx.fillStyle = "#0284c7";
    ctx.fill();
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(10, 0);
    ctx.lineTo(3, -3.2);
    ctx.lineTo(3, 3.2);
    ctx.closePath();
    ctx.fillStyle = "#082f49";
    ctx.fill();
    ctx.restore();
    label(x + 13, y - 13, "UAV", "#0369a1");
  }

  function drawUgv(x, y, yawDeg) {
    var yaw = -Number(yawDeg || 0) * Math.PI / 180;
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(yaw);
    ctx.fillStyle = "#111827";
    [[-11, -8], [11, -8], [-11, 8], [11, 8]].forEach(function (p) {
      ctx.beginPath();
      ctx.roundRect ? ctx.roundRect(p[0] - 4, p[1] - 2.5, 8, 5, 1.5) : ctx.rect(p[0] - 4, p[1] - 2.5, 8, 5);
      ctx.fill();
    });
    ctx.beginPath();
    ctx.roundRect ? ctx.roundRect(-11, -6.5, 24, 13, 3) : ctx.rect(-11, -6.5, 24, 13);
    ctx.fillStyle = "#f97316";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(13, 0);
    ctx.lineTo(7, -3.5);
    ctx.lineTo(7, 3.5);
    ctx.closePath();
    ctx.fillStyle = "#7c2d12";
    ctx.fill();
    ctx.restore();
    label(x + 13, y - 13, "UGV", "#c2410c");
  }

  function label(x, y, text, color) {
    ctx.font = "700 11.5px Inter, PingFang SC, sans-serif";
    ctx.textAlign = "left";
    ctx.lineWidth = 3;
    ctx.strokeStyle = "rgba(255,255,255,.92)";
    ctx.strokeText(text, x, y);
    ctx.fillStyle = color;
    ctx.fillText(text, x, y);
  }

  function routePointsMap(route) {
    if (!route) return [];
    var origin = mapOrigin();
    var pts = route.polyline_world;
    if ((!pts || !pts.length) && route.waypoints_world) {
      pts = route.waypoints_world.map(function (w) { return [w.x_m, w.y_m]; });
    }
    if (!pts || !pts.length) return [];
    return pts.map(function (p) { return [p[0] - origin[0], p[1] - origin[1]]; });
  }

  function drawActiveRoute(route, toCanvas) {
    var pts = routePointsMap(route).map(function (p) { return toCanvas(p[0], p[1]); });
    if (pts.length < 2) return;
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    pts.forEach(function (p, i) { if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]); });
    ctx.strokeStyle = "rgba(255,255,255,.92)";
    ctx.lineWidth = 9;
    ctx.stroke();
    ctx.beginPath();
    pts.forEach(function (p, i) { if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]); });
    ctx.strokeStyle = "#059669";
    ctx.lineWidth = 5;
    ctx.stroke();
    ctx.beginPath();
    pts.forEach(function (p, i) { if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]); });
    ctx.strokeStyle = "#34d399";
    ctx.lineWidth = 2.2;
    ctx.setLineDash([9, 9]);
    ctx.lineDashOffset = -animSeconds * 26;
    ctx.stroke();
    ctx.setLineDash([]);
    for (var i = 0; i < pts.length - 1; i += 1) {
      drawArrow(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], "#047857", 7.5);
    }
    ctx.restore();
  }

  function drawPreviewPin(x, y) {
    var pulse = 1 + 0.12 * Math.sin(animSeconds * 4.6);
    ctx.save();
    ctx.beginPath();
    ctx.arc(x, y, 12.5 * pulse, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(245, 158, 11, 0.16)";
    ctx.fill();
    ctx.beginPath();
    ctx.arc(x, y, 6.4, 0, Math.PI * 2);
    ctx.fillStyle = "#f59e0b";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x, y + 8);
    ctx.lineTo(x - 4, y + 14.5);
    ctx.lineTo(x + 4, y + 14.5);
    ctx.closePath();
    ctx.fillStyle = "#f59e0b";
    ctx.fill();
    label(x + 12, y - 9, "预览", "#b45309");
    ctx.restore();
  }

  function drawPreviewOverlay(toCanvas) {
    if (!previewState || !previewState.route) return;
    var pts = routePointsMap(previewState.route).map(function (p) {
      return toCanvas(p[0], p[1]);
    });
    var goal = previewState.effective_goal_map_xy;
    var requested = previewState.requested_goal_map_xy;
    var pinned = null;
    if (goal) pinned = toCanvas(goal[0], goal[1]);

    if (previewState.snapped_to_road && goal && requested) {
      var raw = toCanvas(requested[0], requested[1]);
      ctx.save();
      ctx.setLineDash([6, 7]);
      ctx.lineDashOffset = animSeconds * 20;
      ctx.strokeStyle = "rgba(217, 119, 6, 0.95)";
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.moveTo(raw[0], raw[1]);
      ctx.lineTo(pinned[0], pinned[1]);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.strokeStyle = "#b45309";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(raw[0] - 7, raw[1]);
      ctx.lineTo(raw[0] + 7, raw[1]);
      ctx.moveTo(raw[0], raw[1] - 7);
      ctx.lineTo(raw[0], raw[1] + 7);
      ctx.stroke();
      label(raw[0] + 10, raw[1] - 9, "原始点击", "#b45309");
      ctx.restore();
    }

    if (pts.length >= 2) {
      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      pts.forEach(function (p, i) { if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]); });
      ctx.strokeStyle = "rgba(255,255,255,.95)";
      ctx.lineWidth = 8;
      ctx.stroke();
      ctx.beginPath();
      pts.forEach(function (p, i) { if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]); });
      ctx.strokeStyle = "rgba(245, 158, 11, 0.92)";
      ctx.lineWidth = 4;
      ctx.stroke();
      ctx.beginPath();
      pts.forEach(function (p, i) { if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]); });
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 2;
      ctx.setLineDash([7, 8]);
      ctx.lineDashOffset = -animSeconds * 24;
      ctx.stroke();
      ctx.setLineDash([]);
      for (var i = 0; i < pts.length - 1; i += 1) {
        drawArrow(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], "#b45309", 7);
      }
      ctx.restore();
    }
    if (pinned) drawPreviewPin(pinned[0], pinned[1]);
  }

  function drawCppRoute(toCanvas) {
    var wps = (bundle && bundle.waypoints) || [];
    if (wps.length < 2) return;
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (var i = 0; i < wps.length - 1; i += 1) {
      var p1 = toCanvas(wps[i].x_m, wps[i].y_m);
      var p2 = toCanvas(wps[i + 1].x_m, wps[i + 1].y_m);
      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.strokeStyle = "rgba(255,255,255,.75)";
      ctx.lineWidth = 5;
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.strokeStyle = "rgba(37,99,235,.78)";
      ctx.lineWidth = 3;
      ctx.stroke();
    }
    ctx.restore();
  }

  function render() {
    if (!bundle) return;
    var W = canvas.width;
    var H = canvas.height;
    var pad = { left: 56, right: 24, top: 22, bottom: 42 };
    var plotW = W - pad.left - pad.right;
    var plotH = H - pad.top - pad.bottom;

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, W, H);

    var b = bundle.crop_bounds_m;
    var spanX = Math.max(1e-6, b.x_max - b.x_min);
    var spanY = Math.max(1e-6, b.y_max - b.y_min);
    var scale = Math.min(plotW / spanX, plotH / spanY);
    var drawW = spanX * scale;
    var drawH = spanY * scale;
    var offX = pad.left + (plotW - drawW) * 0.5;
    var offY = pad.top + (plotH - drawH) * 0.5;

    function toCanvas(wx, wy) {
      return [offX + (wx - b.x_min) * scale, offY + (b.y_max - wy) * scale];
    }
    viewTransform = { b: b, scale: scale, offX: offX, offY: offY, drawW: drawW, drawH: drawH };

    ctx.save();
    ctx.beginPath();
    ctx.rect(offX, offY, drawW, drawH);
    ctx.clip();

    ctx.fillStyle = "#e2e8f0";
    ctx.fillRect(offX, offY, drawW, drawH);

    var gt = bundle.geotransform;
    var imgTL = toCanvas(gt.origin_x_m, gt.origin_y_m);
    var imgBR = toCanvas(
      gt.origin_x_m + gt.width_px * gt.pixel_size_x_m,
      gt.origin_y_m - gt.height_px * gt.pixel_size_y_m
    );
    if (satImg) {
      ctx.drawImage(satImg, imgTL[0], imgTL[1], imgBR[0] - imgTL[0], imgBR[1] - imgTL[1]);
    }
    if ((currentView === "combined" || currentView === "sam") && probCanvas) {
      ctx.save();
      ctx.globalAlpha = (currentView === "sam") ? 0.94 : 0.62;
      ctx.drawImage(probCanvas, imgTL[0], imgTL[1], imgBR[0] - imgTL[0], imgBR[1] - imgTL[1]);
      ctx.restore();
    }

    if (currentView === "graph") {
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      (bundle.edges || []).forEach(function (pts) {
        ctx.beginPath();
        pts.forEach(function (p, idx) {
          var c = toCanvas(p[0], p[1]);
          if (idx === 0) ctx.moveTo(c[0], c[1]);
          else ctx.lineTo(c[0], c[1]);
        });
        ctx.strokeStyle = "rgba(255,255,255,.9)";
        ctx.lineWidth = 6;
        ctx.stroke();
        ctx.strokeStyle = "#2563eb";
        ctx.lineWidth = 3.2;
        ctx.stroke();
      });
      (bundle.nodes || []).forEach(function (n) {
        var c = toCanvas(n.x_m, n.y_m);
        ctx.beginPath();
        ctx.arc(c[0], c[1], n.kind === "junction" ? 5.5 : 4.8, 0, Math.PI * 2);
        ctx.fillStyle = n.kind === "junction" ? "#f97316" : "#10b981";
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#ffffff";
        ctx.stroke();
      });
    }

    if (currentView === "combined" || currentView === "route") {
      drawCppRoute(toCanvas);
      if (bundle.takeoff_xy_m) {
        var tc = toCanvas(bundle.takeoff_xy_m[0], bundle.takeoff_xy_m[1]);
        drawStar(tc[0], tc[1], 8, 3.8);
        ctx.fillStyle = "#ef4444";
        ctx.fill();
        ctx.lineWidth = 1.7;
        ctx.strokeStyle = "#ffffff";
        ctx.stroke();
      }
    }

    if (activeRoute) {
      drawActiveRoute(activeRoute, toCanvas);
      var gp = toCanvas(activeRoute.goal_map_xy[0], activeRoute.goal_map_xy[1]);
      if (!targetMap) drawTarget(gp[0], gp[1]);
    }

    if (previewState) {
      drawPreviewOverlay(toCanvas);
    }

    if (targetMap && !previewState) {
      var tp = toCanvas(targetMap[0], targetMap[1]);
      drawTarget(tp[0], tp[1]);
    }

    if (liveState) {
      if (liveState.uav && liveState.uav.valid && liveState.uav.map_xy) {
        var up = toCanvas(liveState.uav.map_xy[0], liveState.uav.map_xy[1]);
        drawUav(up[0], up[1], liveState.uav.yaw_deg);
      }
      if (liveState.ugv && liveState.ugv.valid && liveState.ugv.map_xy) {
        var vp = toCanvas(liveState.ugv.map_xy[0], liveState.ugv.map_xy[1]);
        drawUgv(vp[0], vp[1], liveState.ugv.yaw_deg);
      }
    }

    ctx.restore();

    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    ctx.strokeRect(offX, offY, drawW, drawH);

    ctx.fillStyle = "#64748b";
    ctx.font = "11.5px JetBrains Mono, monospace";
    var stepX = 50;
    var startX = Math.ceil(b.x_min / stepX) * stepX;
    for (var gx = startX; gx <= b.x_max; gx += stepX) {
      var cx = toCanvas(gx, b.y_min)[0];
      ctx.beginPath();
      ctx.moveTo(cx, offY + drawH);
      ctx.lineTo(cx, offY + drawH + 5);
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.fillText(String(gx) + " m", cx, offY + drawH + 19);
    }
    var stepY = 20;
    var startY = Math.ceil(b.y_min / stepY) * stepY;
    for (var gy = startY; gy <= b.y_max; gy += stepY) {
      var cy = toCanvas(b.x_min, gy)[1];
      ctx.beginPath();
      ctx.moveTo(offX - 5, cy);
      ctx.lineTo(offX, cy);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(String(gy), offX - 8, cy + 4);
    }
    ctx.textAlign = "center";
    ctx.fillStyle = "#475569";
    ctx.font = "12px Inter, PingFang SC, sans-serif";
    ctx.fillText("X (m) · callis_map", offX + drawW * 0.5, offY + drawH + 35);
  }

  function toast(text) {
    var el = document.getElementById("toast");
    el.textContent = text;
    el.classList.add("show");
    window.clearTimeout(toast._timer);
    toast._timer = window.setTimeout(function () { el.classList.remove("show"); }, 2600);
  }

  function setReadout(id, text) {
    var el = document.getElementById(id);
    if (el) el.textContent = text;
  }

  function fmtXY(xy) {
    if (!xy || xy.length < 2) return "--";
    return Number(xy[0]).toFixed(1) + ", " + Number(xy[1]).toFixed(1);
  }

  function modeLabel(mode) {
    return mode === "uav_only" ? "仅UAV沿路网飞往" : "双机协同";
  }

  function applyLive(data) {
    if (!data) return;
    liveState = data;
    activeRoute = data.active_route || data.route || null;
    if (data.target_map_xy) targetMap = data.target_map_xy;
    if (activeRoute && activeRoute.goal_map_xy) targetMap = activeRoute.goal_map_xy;

    var rosBadge = document.getElementById("ros-badge");
    if (data.ros_bridge) {
      if (data.ros_connected) {
        rosBadge.className = "ros-badge online";
        rosBadge.textContent = "ROS 已连接";
      } else {
        rosBadge.className = "ros-badge error";
        rosBadge.textContent = data.ros_error ? "ROS 异常" : "ROS 连接中";
        rosBadge.title = data.ros_error || "";
      }
    } else {
      rosBadge.className = "ros-badge";
      rosBadge.textContent = "ROS 未启用（Web 预览）";
    }

    var uav = data.uav || {};
    var ugv = data.ugv || {};
    setReadout("live-uav", uav.valid ? fmtXY(uav.map_xy) : "--");
    setReadout("live-ugv", ugv.valid ? fmtXY(ugv.map_xy) : "--");
    if (activeRoute) {
      setReadout("live-route", Number(activeRoute.total_length_m || 0).toFixed(1) + " m");
      setReadout("live-wp", String((activeRoute.waypoints_map || []).length));
      document.getElementById("kpi-route").textContent =
        Number(activeRoute.total_length_m || 0).toFixed(1) + " m";
      document.getElementById("kpi-route-sub").textContent =
        modeLabel(activeRoute.mode) + " · " +
        (activeRoute.waypoints_map || []).length + " 航点 · 高度 " +
        Number(activeRoute.altitude_m || 0).toFixed(1) + " m";

      var pill = document.getElementById("stage-pill");
      pill.className = "status-pill flying";
      pill.textContent = "任务已下发 · " + modeLabel(activeRoute.mode) + " · " +
        Number(activeRoute.total_length_m || 0).toFixed(1) + " m";
    } else {
      setReadout("live-route", "--");
      setReadout("live-wp", "--");
    }
  }

  function applyStage(stage) {
    if (!stage) return;
    if (activeRoute) return;
    var pill = document.getElementById("stage-pill");
    var code = String(stage.stage || "").toUpperCase();
    var text = stage.label || "";
    pill.className = "status-pill";
    if (code === "SURVEY_ACTIVE") {
      pill.classList.add("flying");
      pill.textContent = text || "无人机已解锁 · 正在执行全城建图航线";
    } else if (code === "ACTIVE_RECON") {
      pill.classList.add("recon");
      pill.textContent = text || "基线巡航完成 · 已进入主动补扫阶段";
    } else if (code === "DONE") {
      pill.classList.add("flying");
      pill.textContent = text || "全流程演示完成";
    } else {
      pill.textContent = text || "等待任务 · 在卫星地图上点击目标点";
    }
  }

  function pollStage() {
    fetch("/api/status", { cache: "no-store" })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (d) { if (d) applyStage(d); })
      .catch(function () {});
  }

  function pollLive() {
    fetch("/api/live", { cache: "no-store" })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (d) { if (d) applyLive(d); })
      .catch(function () {});
  }

  function previewGoal(mapX, mapY) {
    if (busy || previewBusy) return;
    if (!isFinite(mapX) || !isFinite(mapY)) {
      toast("请输入有效的 callis_map 坐标");
      return;
    }
    var mode = document.getElementById("mode-select").value || "coop";
    var altitude = parseFloat(document.getElementById("target-alt").value);
    var body = { x_map: Number(mapX), y_map: Number(mapY), mode: mode };
    if (isFinite(altitude) && altitude > 0) body.altitude_m = altitude;
    previewBusy = true;
    fetch("/api/preview-goal", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    })
      .then(function (r) { return r.json().then(function (d) { return { ok: r.ok, data: d }; }); })
      .then(function (res) {
        if (!res.ok || !res.data.ok) {
          throw new Error((res.data && res.data.error) || "预览失败");
        }
        var data = res.data;
        var effective = data.effective_goal_map_xy || (data.route && data.route.goal_map_xy);
        if (!effective) throw new Error("预览结果缺少终点坐标");
        previewState = data;
        targetMap = [Number(effective[0]), Number(effective[1])];
        document.getElementById("target-x").value = targetMap[0].toFixed(1);
        document.getElementById("target-y").value = targetMap[1].toFixed(1);
        toast(data.notice || "已预览航线 · 点「规划并出发」执行");
      })
      .catch(function (err) {
        previewState = null;
        toast("预览失败：" + err.message);
      })
      .finally(function () {
        previewBusy = false;
      });
  }

  function planTarget(mapX, mapY) {
    if (busy) return;
    if (!isFinite(mapX) || !isFinite(mapY)) {
      toast("请输入有效的 callis_map 坐标");
      return;
    }
    var mode = document.getElementById("mode-select").value || "coop";
    var altitude = parseFloat(document.getElementById("target-alt").value);
    var body = { x_map: Number(mapX), y_map: Number(mapY), mode: mode };
    if (isFinite(altitude) && altitude > 0) body.altitude_m = altitude;
    targetMap = [Number(mapX), Number(mapY)];
    busy = true;
    var btn = document.getElementById("plan-btn");
    btn.disabled = true;
    btn.textContent = "规划中…";
    fetch("/api/plan-goal", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    })
      .then(function (r) { return r.json().then(function (d) { return { ok: r.ok, data: d }; }); })
      .then(function (res) {
        if (!res.ok || !res.data.ok) {
          throw new Error((res.data && res.data.error) || "规划失败");
        }
        var route = res.data.route || {};
        previewState = null;
        activeRoute = route;
        targetMap = route.goal_map_xy || targetMap;
        document.getElementById("target-x").value = Number(targetMap[0]).toFixed(1);
        document.getElementById("target-y").value = Number(targetMap[1]).toFixed(1);
        applyLive({
          ros_bridge: liveState ? liveState.ros_bridge : false,
          ros_connected: liveState ? liveState.ros_connected : false,
          map_origin_xy: mapOrigin(),
          active_route: route,
          target_map_xy: targetMap,
          uav: liveState ? liveState.uav : null,
          ugv: liveState ? liveState.ugv : null
        });
        var baseToast = res.data.dispatched ?
          "已规划并下发 · " + modeLabel(route.mode) + " · " + Number(route.total_length_m || 0).toFixed(1) + " m" :
          "已规划航线（未连接 ROS，仅 Web 预览）";
        toast(res.data.notice ? (res.data.notice + " · " + baseToast) : baseToast);
      })
      .catch(function (err) {
        toast("规划失败：" + err.message);
      })
      .finally(function () {
        busy = false;
        btn.disabled = false;
        btn.textContent = "规划并出发";
      });
  }

  function cancelMission() {
    if (busy) return;
    busy = true;
    var btn = document.getElementById("stop-btn");
    btn.disabled = true;
    fetch("/api/cancel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reason: "web_stop" })
    })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        activeRoute = null;
        targetMap = null;
        previewState = null;
        toast(data.dispatched ? "已下发悬停 / UGV 停止指令" : "任务已取消（Web 预览）");
        pollLive();
      })
      .catch(function (err) { toast("取消失败：" + err.message); })
      .finally(function () {
        busy = false;
        btn.disabled = false;
      });
  }

  Array.prototype.forEach.call(document.querySelectorAll(".tab"), function (btn) {
    btn.addEventListener("click", function () {
      Array.prototype.forEach.call(document.querySelectorAll(".tab"), function (b) {
        b.classList.remove("active");
      });
      btn.classList.add("active");
      currentView = btn.getAttribute("data-view") || "combined";
    });
  });

  document.getElementById("plan-btn").addEventListener("click", function () {
    var x = parseFloat(document.getElementById("target-x").value);
    var y = parseFloat(document.getElementById("target-y").value);
    planTarget(x, y);
  });

  document.getElementById("stop-btn").addEventListener("click", cancelMission);

  document.getElementById("mode-select").addEventListener("change", function () {
    if (!previewState) return;
    var requested = previewState.requested_goal_map_xy ||
      (previewState.route && previewState.route.requested_goal_map_xy) ||
      previewState.effective_goal_map_xy;
    if (!requested) return;
    previewGoal(Number(requested[0]), Number(requested[1]));
  });

  canvas.addEventListener("click", function (evt) {
    if (!bundle || !viewTransform) return;
    var rect = canvas.getBoundingClientRect();
    var px = (evt.clientX - rect.left) * canvas.width / Math.max(1, rect.width);
    var py = (evt.clientY - rect.top) * canvas.height / Math.max(1, rect.height);
    var v = viewTransform;
    if (px < v.offX || px > v.offX + v.drawW || py < v.offY || py > v.offY + v.drawH) return;
    var wx = v.b.x_min + (px - v.offX) / v.scale;
    var wy = v.b.y_max - (py - v.offY) / v.scale;
    var map = worldToMap(wx, wy);
    document.getElementById("target-x").value = map[0].toFixed(1);
    document.getElementById("target-y").value = map[1].toFixed(1);
    if (document.getElementById("instant-go").checked) {
      planTarget(map[0], map[1]);
    } else {
      previewGoal(map[0], map[1]);
    }
  });

  function frame(ts) {
    var dt = (ts - lastFrame) / 1000;
    lastFrame = ts;
    animSeconds += Math.max(0, Math.min(0.2, dt));
    if (ts - lastRender > 40) {
      lastRender = ts;
      render();
    }
    requestAnimationFrame(frame);
  }

  fetch("/api/route-data", { cache: "no-store" })
    .then(function (r) { return r.json(); })
    .then(function (data) {
      bundle = data;
      var s = data.summary || {};
      document.getElementById("kpi-infer").textContent =
        (s.tta_d4 ? "ViT-B D4-TTA · 推理 " : "ViT-B 零样本 · 推理 ") +
        ((s.inference_ms || 690) / 1000).toFixed(2) + " s/帧";
      document.getElementById("kpi-graph").textContent =
        (s.num_nodes || 0) + " 节点 / " + (s.num_edges || 0) + " 路段";
      document.getElementById("kpi-graph-sub").textContent =
        "路网总长 " + (s.road_length_m || 0) + " m · 精度 " +
        (s.precision_pct !== undefined ? s.precision_pct : 100) + "% · 误差 " +
        (s.centreline_err_m !== undefined ? s.centreline_err_m : 0.41) + " m";
      document.getElementById("kpi-route").textContent = "--";
      document.getElementById("kpi-route-sub").textContent = "尚未规划 · 点击地图或输入坐标";
      document.getElementById("kpi-alt").textContent =
        (s.altitude_m || 7.0) + " m / " + (s.speed_mps || 2.0) + " m/s";
      document.getElementById("route-name-label").textContent = "航线配置：" + (data.route_name || "");
      if (data.takeoff_xy_m) {
        document.getElementById("target-x").value = Number(data.takeoff_xy_m[0]).toFixed(1);
        document.getElementById("target-y").value = Number(data.takeoff_xy_m[1]).toFixed(1);
      }
      return Promise.all([
        data.assets && data.assets.satellite ? loadImage("/assets/satellite.png") : Promise.resolve(null),
        data.assets && data.assets.road_prob ? loadImage("/assets/road_prob.png") : Promise.resolve(null)
      ]);
    })
    .then(function (imgs) {
      satImg = imgs[0];
      probCanvas = buildProbOverlay(imgs[1]);
      render();
    })
    .catch(function () {
      toast("无法加载 /api/route-data");
    });

  pollStage();
  pollLive();
  window.setInterval(pollStage, 2000);
  window.setInterval(pollLive, 500);
  requestAnimationFrame(frame);
})();
</script>
</body>
</html>
"""


class _DemoHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class _RouteRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        return

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
        self.close_connection = True

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status)

    def _read_json_body(self) -> Dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            length = 0
        if length <= 0:
            return {}
        if length > 2 * 1024 * 1024:
            raise ValueError("request body too large")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError("invalid JSON body") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        srv: "SamRoadDemoServer" = self.server.demo_server  # type: ignore[attr-defined]
        if path in ("/", "/index.html"):
            self._send_bytes(_ROUTE_PAGE_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/route-data":
            payload = dict(srv.bundle)
            payload["map_origin_xy"] = [srv.map_origin_x, srv.map_origin_y]
            self._send_json(payload)
            return
        if path == "/api/status":
            self._send_json(srv.read_stage_status())
            return
        if path == "/api/live":
            self._send_json(srv.read_live_state())
            return
        if path == "/assets/satellite.png":
            self._serve_asset(srv.assets.get("satellite"))
            return
        if path == "/assets/road_prob.png":
            self._serve_asset(srv.assets.get("road_prob"))
            return
        if path == "/assets/road_mask.png":
            self._serve_asset(srv.assets.get("road_mask"))
            return
        if path == "/favicon.ico":
            self._send_bytes(b"", "image/x-icon", 204)
            return
        self._send_json({"ok": False, "error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        srv: "SamRoadDemoServer" = self.server.demo_server  # type: ignore[attr-defined]
        if path == "/api/plan-goal":
            try:
                payload = self._read_json_body()
                result = srv.plan_goal(payload)
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
                return
            except Exception as exc:  # pragma: no cover - defensive web boundary
                self._send_json({"ok": False, "error": "planning failed: {}".format(exc)}, 500)
                return
            self._send_json(result)
            return
        if path == "/api/preview-goal":
            try:
                payload = self._read_json_body()
                result = srv.preview_goal(payload)
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
                return
            except Exception as exc:  # pragma: no cover - defensive web boundary
                self._send_json({"ok": False, "error": "preview failed: {}".format(exc)}, 500)
                return
            self._send_json(result)
            return
        if path == "/api/cancel":
            try:
                payload = self._read_json_body()
                result = srv.cancel(payload.get("reason", "web_stop") if payload else "web_stop")
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
                return
            except Exception as exc:  # pragma: no cover - defensive web boundary
                self._send_json({"ok": False, "error": "cancel failed: {}".format(exc)}, 500)
                return
            self._send_json(result)
            return
        self._send_json({"ok": False, "error": "not found"}, 404)

    def _serve_asset(self, asset_path: Optional[Path]) -> None:
        if asset_path is None or not asset_path.is_file():
            self._send_json({"ok": False, "error": "asset not available"}, 404)
            return
        self._send_bytes(asset_path.read_bytes(), "image/png", 200)


class _RosBridge:
    """Lazy rospy bridge living entirely in a background thread."""

    def __init__(self, server: "SamRoadDemoServer") -> None:
        self._server = server
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
        self._ready = threading.Event()
        self._connected = False
        self._error: Optional[str] = None
        self._rospy: Any = None
        self._publishers: Dict[str, Any] = {}
        self._message_types: Dict[str, Any] = {}

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def error(self) -> Optional[str]:
        with self._lock:
            return self._error

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        thread = threading.Thread(target=self._run, name="callis-sam-road-ros", daemon=True)
        self._thread = thread
        thread.start()

    def stop(self) -> None:
        with self._lock:
            rospy = self._rospy
        if rospy is not None:
            try:
                rospy.signal_shutdown("callis sam road web stopped")
            except Exception:
                pass
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

    def _run(self) -> None:
        try:
            # Deliberately lazy: importing rospy is deferred until --ros-bridge.
            import rospy
            from geometry_msgs.msg import Point, PoseStamped
            from nav_msgs.msg import Path
            from std_msgs.msg import String
            from visualization_msgs.msg import Marker, MarkerArray
        except Exception as exc:  # pragma: no cover - depends on ROS install
            with self._lock:
                self._error = "ROS imports unavailable: {}".format(exc)
            self._ready.set()
            return

        try:
            rospy.init_node("callis_sam_road_web", anonymous=True, disable_signals=True)
            with self._lock:
                self._rospy = rospy
                self._message_types = {
                    "Point": Point,
                    "PoseStamped": PoseStamped,
                    "Path": Path,
                    "String": String,
                    "Marker": Marker,
                    "MarkerArray": MarkerArray,
                }
                self._publishers = {
                    "ugv_goal": rospy.Publisher(
                        "/callis/ugv/goal", PoseStamped, queue_size=10
                    ),
                    "uav_route": rospy.Publisher(
                        "/callis/sam_road/uav_global_route", Path, queue_size=10, latch=True
                    ),
                    "graph_markers": rospy.Publisher(
                        "/callis/sam_road/road_graph_markers",
                        MarkerArray,
                        queue_size=2,
                        latch=True,
                    ),
                    "ugv_command": rospy.Publisher(
                        "/callis/ugv/command", String, queue_size=10
                    ),
                    "uav_mission": rospy.Publisher(
                        "/callis/active_recon/mission", String, queue_size=10, latch=True
                    ),
                }
                self._connected = True
                self._error = None

            rospy.Subscriber(
                "/callis/live/uav_pose", PoseStamped, self._on_uav_pose, queue_size=10
            )
            rospy.Subscriber(
                "/callis/ugv/pose", PoseStamped, self._on_ugv_pose, queue_size=10
            )
            rospy.Subscriber(
                "/callis/ugv/status", String, self._on_ugv_status, queue_size=10
            )
            rospy.Subscriber(
                "/callis/active_recon/status",
                String,
                self._on_recon_status,
                queue_size=10,
            )
            rospy.Subscriber(
                "/callis/ugv/goal", PoseStamped, self._on_ugv_goal, queue_size=10
            )
            self._publish_road_graph_markers()
            self._ready.set()
            rospy.spin()
        except Exception as exc:  # pragma: no cover - depends on ROS runtime
            with self._lock:
                self._error = str(exc)
                self._connected = False
            self._ready.set()
        finally:
            with self._lock:
                self._connected = False

    # ------------------------------------------------------------------
    # Message helpers
    # ------------------------------------------------------------------
    def _stamp(self) -> Any:
        with self._lock:
            rospy = self._rospy
        if rospy is None:
            return None
        try:
            return rospy.Time.now()
        except Exception:
            return rospy.Time(0)

    def _pose_stamped(self, x: float, y: float, z: float, yaw: float) -> Any:
        with self._lock:
            pose_type = self._message_types.get("PoseStamped")
        msg = pose_type()
        stamp = self._stamp()
        if stamp is not None:
            msg.header.stamp = stamp
        msg.header.frame_id = "callis_map"
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.position.z = float(z)
        msg.pose.orientation.z = math.sin(yaw * 0.5)
        msg.pose.orientation.w = math.cos(yaw * 0.5)
        return msg

    def _string_msg(self, text: str) -> Any:
        with self._lock:
            string_type = self._message_types.get("String")
        msg = string_type()
        msg.data = text
        return msg

    def _path_msg(self, route: Mapping[str, Any]) -> Any:
        with self._lock:
            path_type = self._message_types.get("Path")
            pose_type = self._message_types.get("PoseStamped")
        msg = path_type()
        stamp = self._stamp()
        if stamp is not None:
            msg.header.stamp = stamp
        msg.header.frame_id = "callis_map"
        for wp in route.get("waypoints_map") or []:
            pose = pose_type()
            if stamp is not None:
                pose.header.stamp = stamp
            pose.header.frame_id = "callis_map"
            pose.pose.position.x = float(wp.get("x_m", 0.0))
            pose.pose.position.y = float(wp.get("y_m", 0.0))
            pose.pose.position.z = float(wp.get("z_m", route.get("altitude_m", 0.0)))
            yaw = float(wp.get("yaw_rad", 0.0))
            pose.pose.orientation.z = math.sin(yaw * 0.5)
            pose.pose.orientation.w = math.cos(yaw * 0.5)
            msg.poses.append(pose)
        return msg

    # ------------------------------------------------------------------
    # Subscribers
    # ------------------------------------------------------------------
    @staticmethod
    def _yaw_from_quaternion(q: Any) -> float:
        siny = 2.0 * (float(q.w) * float(q.z) + float(q.x) * float(q.y))
        cosy = 1.0 - 2.0 * (float(q.y) * float(q.y) + float(q.z) * float(q.z))
        return math.degrees(math.atan2(siny, cosy))

    def _on_uav_pose(self, msg: Any) -> None:
        pose = msg.pose
        frame = str(getattr(msg.header, "frame_id", "") or "")
        self._server.set_ros_pose(
            "uav",
            float(pose.position.x),
            float(pose.position.y),
            self._yaw_from_quaternion(pose.orientation),
            frame,
        )

    def _on_ugv_pose(self, msg: Any) -> None:
        pose = msg.pose
        frame = str(getattr(msg.header, "frame_id", "") or "")
        self._server.set_ros_pose(
            "ugv",
            float(pose.position.x),
            float(pose.position.y),
            self._yaw_from_quaternion(pose.orientation),
            frame,
        )

    def _on_ugv_status(self, msg: Any) -> None:
        self._server.set_ros_status("ugv", str(msg.data))

    def _on_recon_status(self, msg: Any) -> None:
        self._server.set_ros_status("recon", str(msg.data))

    def _on_ugv_goal(self, msg: Any) -> None:
        pose = msg.pose
        yaw = self._yaw_from_quaternion(pose.orientation)
        self._server.set_ros_ugv_goal(
            float(pose.position.x), float(pose.position.y), yaw
        )

    # ------------------------------------------------------------------
    # Publishers
    # ------------------------------------------------------------------
    def _publish_road_graph_markers(self) -> None:
        with self._lock:
            marker_type = self._message_types.get("Marker")
            array_type = self._message_types.get("MarkerArray")
            point_type = self._message_types.get("Point")
            publisher = self._publishers.get("graph_markers")
        if not all((marker_type, array_type, point_type, publisher)):
            return
        stamp = self._stamp()
        array = array_type()
        for edge_index, edge in enumerate(self._server.road_graph.get("edges") or []):
            points = edge.get("polyline_xy_m") or edge.get("points") or []
            if len(points) < 2:
                continue
            marker = marker_type()
            if stamp is not None:
                marker.header.stamp = stamp
            marker.header.frame_id = "callis_map"
            marker.ns = "sam_road_graph"
            marker.id = int(edge_index)
            marker.type = marker_type.LINE_STRIP
            marker.action = marker_type.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.45
            marker.color.r = 0.15
            marker.color.g = 0.39
            marker.color.b = 0.95
            marker.color.a = 0.95
            for point in points:
                if not isinstance(point, (list, tuple)) or len(point) < 2:
                    continue
                mx, my = self._server.world_to_map(float(point[0]), float(point[1]))
                p = point_type()
                p.x = mx
                p.y = my
                p.z = 0.08
                marker.points.append(p)
            if len(marker.points) >= 2:
                array.markers.append(marker)
        publisher.publish(array)

    def publish_plan(self, route: Mapping[str, Any], mode: str, target_map_xy: Sequence[float]) -> None:
        with self._lock:
            publishers = dict(self._publishers)
        route_pub = publishers.get("uav_route")
        if route_pub is not None:
            route_pub.publish(self._path_msg(route))

        if mode == "coop":
            goal_pub = publishers.get("ugv_goal")
            if goal_pub is not None:
                yaw = 0.0
                waypoints = route.get("waypoints_map") or []
                if waypoints:
                    yaw = float(waypoints[-1].get("yaw_rad", 0.0))
                goal_pub.publish(
                    self._pose_stamped(
                        float(target_map_xy[0]),
                        float(target_map_xy[1]),
                        0.0,
                        yaw,
                    )
                )
        else:
            mission_pub = publishers.get("uav_mission")
            if mission_pub is not None:
                waypoints = [
                    [
                        float(wp.get("x_m", 0.0)),
                        float(wp.get("y_m", 0.0)),
                        float(wp.get("z_m", 0.0)),
                        float(wp.get("yaw_rad", 0.0)),
                    ]
                    for wp in (route.get("waypoints_map") or [])
                ]
                mission = {
                    "mission_id": route.get("mission_id", ""),
                    "mode": "sam_road_global",
                    "target_xy": [float(target_map_xy[0]), float(target_map_xy[1])],
                    "waypoints": waypoints,
                    "reason": "sam_road_web_interactive",
                }
                mission_pub.publish(
                    self._string_msg(json.dumps(mission, ensure_ascii=False))
                )

    def cancel(self, current_map_xy: Optional[Sequence[float]]) -> None:
        with self._lock:
            publishers = dict(self._publishers)
        command_pub = publishers.get("ugv_command")
        if command_pub is not None:
            command_pub.publish(self._string_msg("stop"))
        mission_pub = publishers.get("uav_mission")
        if mission_pub is not None:
            target = list(current_map_xy) if current_map_xy else [0.0, 0.0]
            alt = float(self._server.altitude)
            mission = {
                "mission_id": "sam-road-cancel-{}".format(uuid.uuid4().hex[:8]),
                "mode": "standby",
                "target_xy": [float(target[0]), float(target[1])],
                "waypoints": [[float(target[0]), float(target[1]), alt, 0.0]],
                "reason": "sam_road_web_cancel",
            }
            mission_pub.publish(self._string_msg(json.dumps(mission, ensure_ascii=False)))


class SamRoadDemoServer:
    """HTTP server presenting SAM-Road segmentation and the planned UAV route."""

    def __init__(
        self,
        route_config: Union[str, Path] = _DEFAULT_ROUTE_CONFIG,
        host: str = "127.0.0.1",
        port: int = 8087,
        road_graph: Optional[Union[str, Path]] = None,
        satellite_image: Optional[Union[str, Path]] = None,
        road_prob: Optional[Union[str, Path]] = None,
        road_mask: Optional[Union[str, Path]] = None,
        status_file: Optional[Union[str, Path]] = None,
        repo_root: Optional[Path] = None,
        interactive: bool = False,
        map_origin_x: float = 3.0,
        map_origin_y: float = 0.0,
        altitude: float = 7.0,
        ros_bridge: bool = False,
        on_plan_goal: Optional[Callable[..., Any]] = None,
        on_cancel: Optional[Callable[..., Any]] = None,
        state_provider: Optional[Callable[[], Dict[str, Any]]] = None,
    ) -> None:
        self.repo_root = Path(repo_root) if repo_root is not None else _REPO_ROOT
        route_path = Path(route_config)
        if not route_path.is_absolute():
            route_path = (self.repo_root / route_path).resolve()
        self.route_config_path = route_path
        self.interactive = bool(interactive)
        self.map_origin_x = float(map_origin_x)
        self.map_origin_y = float(map_origin_y)
        self.altitude = float(altitude)
        self.on_plan_goal = on_plan_goal
        self.on_cancel = on_cancel
        self.state_provider = state_provider

        graph_path = self._resolve_road_graph_path(route_path, road_graph)
        self.road_graph = _read_json_mapping(graph_path)
        self.bundle, self.assets = load_route_bundle(
            route_config_path=route_path,
            road_graph_path=graph_path,
            satellite_image_path=satellite_image,
            road_prob_path=road_prob,
            road_mask_path=road_mask,
            repo_root=self.repo_root,
        )

        self.host = str(host)
        self.port = int(port)
        self.status_file = Path(status_file) if status_file else None
        self.server_port = self.port
        self.url = "http://127.0.0.1:%d" % self.server_port
        self._httpd: Optional[_DemoHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._state_lock = threading.RLock()
        self.active_route: Optional[Dict[str, Any]] = None
        self.target_map_xy: Optional[List[float]] = None
        self.mission_id: Optional[str] = None
        self._ros_state: Dict[str, Any] = {
            "uav_map_xy": None,
            "uav_world_xy": None,
            "uav_yaw_deg": 0.0,
            "uav_valid": False,
            "ugv_map_xy": None,
            "ugv_world_xy": None,
            "ugv_yaw_deg": 0.0,
            "ugv_valid": False,
            "ugv_goal_map_xy": None,
            "ugv_status_raw": None,
            "ugv_status": None,
            "recon_status_raw": None,
            "recon_status": None,
            "ros_connected": False,
            "ros_error": None,
        }
        self._planner = SamRoadRoutePlanner(
            self.road_graph,
            map_origin_xy=(self.map_origin_x, self.map_origin_y),
        )
        self._ros_bridge: Optional[_RosBridge] = _RosBridge(self) if ros_bridge else None
        self.ros_bridge = bool(ros_bridge)

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------
    def _resolve_road_graph_path(
        self, route_path: Path, explicit_graph: Optional[Union[str, Path]]
    ) -> Optional[Path]:
        route_graph: Optional[Path] = None
        if route_path.is_file():
            route_data = _read_json_mapping(route_path)
            route_graph = _resolve_repo_path(route_data.get("road_graph_path"), self.repo_root)

        explicit = _resolve_repo_path(explicit_graph, self.repo_root) if explicit_graph else None
        default = _DEFAULT_ROAD_GRAPH if _DEFAULT_ROAD_GRAPH.is_file() else None
        if explicit is not None:
            return explicit
        if self.interactive and default is not None:
            return default
        if route_graph is not None:
            return route_graph
        return default

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------
    def world_to_map(self, x: float, y: float) -> Tuple[float, float]:
        return float(x) - self.map_origin_x, float(y) - self.map_origin_y

    def map_to_world(self, x: float, y: float) -> Tuple[float, float]:
        return float(x) + self.map_origin_x, float(y) + self.map_origin_y

    def read_stage_status(self) -> Dict[str, Any]:
        if self.status_file is not None and self.status_file.is_file():
            try:
                data = json.loads(self.status_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                pass
        return {"stage": "READY", "label": "等待任务 · 在卫星地图上点击目标点"}

    def set_ros_connection(self, connected: bool, error: Optional[str] = None) -> None:
        with self._state_lock:
            self._ros_state["ros_connected"] = bool(connected)
            self._ros_state["ros_error"] = error

    def set_ros_pose(
        self, kind: str, x: float, y: float, yaw_deg: float, frame_id: str = ""
    ) -> None:
        frame = (frame_id or "").lower()
        if "map" in frame and "world" not in frame:
            map_xy = [float(x), float(y)]
            world_xy = list(self.map_to_world(x, y))
        else:
            world_xy = [float(x), float(y)]
            map_xy = list(self.world_to_map(x, y))
        with self._state_lock:
            self._ros_state[kind + "_map_xy"] = map_xy
            self._ros_state[kind + "_world_xy"] = world_xy
            self._ros_state[kind + "_yaw_deg"] = float(yaw_deg)
            self._ros_state[kind + "_valid"] = True

    def set_ros_status(self, kind: str, raw: str) -> None:
        parsed: Any = raw
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            parsed = raw
        with self._state_lock:
            if kind == "ugv":
                self._ros_state["ugv_status_raw"] = raw
                self._ros_state["ugv_status"] = parsed
            else:
                self._ros_state["recon_status_raw"] = raw
                self._ros_state["recon_status"] = parsed

    def _route_result_to_web_dict(
        self,
        res: Any,
        mode: str,
        altitude_m: float,
        target_map_xy: Sequence[float],
    ) -> Dict[str, Any]:
        """Convert SamRoadRouteResult into the JSON shape used by Web UI and ROS bridge."""
        wps_map = [
            {
                "index": idx,
                "x_m": round(float(wp[0]), 3),
                "y_m": round(float(wp[1]), 3),
                "z_m": round(float(wp[2]), 3),
                "yaw_rad": round(float(wp[3]), 4),
                "yaw_deg": round(math.degrees(float(wp[3])), 1),
            }
            for idx, wp in enumerate(res.waypoints_map)
        ]
        wps_world = [
            {
                "index": idx,
                "x_m": round(float(wp[0]), 3),
                "y_m": round(float(wp[1]), 3),
                "z_m": round(float(wp[2]), 3),
                "yaw_rad": round(float(wp[3]), 4),
                "yaw_deg": round(math.degrees(float(wp[3])), 1),
            }
            for idx, wp in enumerate(res.waypoints_world)
        ]
        poly_world = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in res.polyline_world]
        poly_map = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in res.polyline_map]
        gx, gy = float(target_map_xy[0]), float(target_map_xy[1])
        wx, wy = self.map_to_world(gx, gy)
        return {
            "ok": bool(res.ok),
            "mode": str(mode),
            "altitude_m": float(altitude_m),
            "used_graph": bool(res.used_graph),
            "reason": str(res.reason),
            "total_length_m": round(float(res.total_length_m), 2),
            "road_length_m": round(float(res.road_length_m), 2),
            "goal_map_xy": [round(gx, 3), round(gy, 3)],
            "goal_world_xy": [round(wx, 3), round(wy, 3)],
            "snapped_start_world": [round(float(res.snapped_start_world[0]), 3), round(float(res.snapped_start_world[1]), 3)],
            "snapped_goal_world": [round(float(res.snapped_goal_world[0]), 3), round(float(res.snapped_goal_world[1]), 3)],
            "polyline_world": poly_world,
            "polyline_map": poly_map,
            "waypoints_map": wps_map,
            "waypoints_world": wps_world,
        }

    def set_ros_ugv_goal(self, x: float, y: float, yaw_deg: float = 0.0) -> None:
        gx, gy = float(x), float(y)
        with self._state_lock:
            self._ros_state["ugv_goal_map_xy"] = [gx, gy]
            self._ros_state["ugv_goal_yaw_deg"] = float(yaw_deg)
            self.target_map_xy = [gx, gy]
            existing = self.active_route
            same_goal = (
                existing is not None
                and isinstance(existing.get("goal_map_xy"), (list, tuple))
                and len(existing["goal_map_xy"]) >= 2
                and math.hypot(
                    float(existing["goal_map_xy"][0]) - gx,
                    float(existing["goal_map_xy"][1]) - gy,
                )
                <= 0.35
            )
        if not same_goal:
            start = self._current_uav_map_xy()
            res = self._planner.plan_map(start, (gx, gy), altitude_m=self.altitude)
            if res.ok:
                route = self._route_result_to_web_dict(res, "coop", self.altitude, (gx, gy))
                route["mission_id"] = "rviz-goal-{}".format(uuid.uuid4().hex[:8])
                route["reason"] = "rviz_ugv_goal"
                with self._state_lock:
                    self.active_route = route
                    self.mission_id = route["mission_id"]
                if self._ros_bridge is not None and self._ros_bridge.connected:
                    try:
                        with self._ros_bridge._lock:
                            route_pub = self._ros_bridge._publishers.get("uav_route")
                        if route_pub is not None:
                            route_pub.publish(self._ros_bridge._path_msg(route))
                    except Exception:
                        pass

    def _provider_state(self) -> Dict[str, Any]:
        if self.state_provider is None:
            return {}
        try:
            data = self.state_provider()
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _pose_view(
        world_xy: Optional[Sequence[float]],
        map_xy: Optional[Sequence[float]],
        yaw_deg: Any,
        origin: Tuple[float, float],
    ) -> Dict[str, Any]:
        world: Optional[List[float]] = None
        mapped: Optional[List[float]] = None
        if world_xy is not None:
            try:
                world = [round(float(world_xy[0]), 3), round(float(world_xy[1]), 3)]
            except (TypeError, ValueError, IndexError):
                world = None
        if map_xy is not None:
            try:
                mapped = [round(float(map_xy[0]), 3), round(float(map_xy[1]), 3)]
            except (TypeError, ValueError, IndexError):
                mapped = None
        if mapped is None and world is not None:
            mapped = [round(world[0] - origin[0], 3), round(world[1] - origin[1], 3)]
        if world is None and mapped is not None:
            world = [round(mapped[0] + origin[0], 3), round(mapped[1] + origin[1], 3)]
        try:
            yaw = round(float(yaw_deg or 0.0), 1)
        except (TypeError, ValueError):
            yaw = 0.0
        return {
            "valid": world is not None,
            "world_xy": world,
            "map_xy": mapped,
            "x_world": world[0] if world else None,
            "y_world": world[1] if world else None,
            "x_map": mapped[0] if mapped else None,
            "y_map": mapped[1] if mapped else None,
            "yaw_deg": yaw,
        }

    def read_live_state(self) -> Dict[str, Any]:
        origin = (self.map_origin_x, self.map_origin_y)
        with self._state_lock:
            state = dict(self._ros_state)
            route = dict(self.active_route) if self.active_route else None
            target = list(self.target_map_xy) if self.target_map_xy else None
            mission_id = self.mission_id

        provider = self._provider_state()
        if provider:
            if isinstance(provider.get("uav"), dict):
                state.update(
                    {
                        "uav_world_xy": provider["uav"].get("world_xy", state.get("uav_world_xy")),
                        "uav_map_xy": provider["uav"].get("map_xy", state.get("uav_map_xy")),
                        "uav_yaw_deg": provider["uav"].get("yaw_deg", state.get("uav_yaw_deg")),
                        "uav_valid": provider["uav"].get("valid", state.get("uav_valid")),
                    }
                )
            if isinstance(provider.get("ugv"), dict):
                state.update(
                    {
                        "ugv_world_xy": provider["ugv"].get("world_xy", state.get("ugv_world_xy")),
                        "ugv_map_xy": provider["ugv"].get("map_xy", state.get("ugv_map_xy")),
                        "ugv_yaw_deg": provider["ugv"].get("yaw_deg", state.get("ugv_yaw_deg")),
                        "ugv_valid": provider["ugv"].get("valid", state.get("ugv_valid")),
                    }
                )
            for key in (
                "uav_world_xy",
                "uav_map_xy",
                "uav_yaw_deg",
                "uav_valid",
                "ugv_world_xy",
                "ugv_map_xy",
                "ugv_yaw_deg",
                "ugv_valid",
                "ugv_goal_map_xy",
                "ugv_status",
                "ugv_status_raw",
                "recon_status",
                "recon_status_raw",
                "ros_connected",
                "ros_error",
            ):
                if key in provider:
                    state[key] = provider[key]
            if "target_map_xy" in provider:
                target = provider["target_map_xy"]
            if "active_route" in provider:
                route = provider["active_route"]
            if "mission_id" in provider:
                mission_id = provider["mission_id"]

        uav = self._pose_view(
            state.get("uav_world_xy"), state.get("uav_map_xy"), state.get("uav_yaw_deg"), origin
        )
        ugv = self._pose_view(
            state.get("ugv_world_xy"), state.get("ugv_map_xy"), state.get("ugv_yaw_deg"), origin
        )
        ugv_goal = state.get("ugv_goal_map_xy")
        if ugv_goal is not None:
            try:
                ugv_goal = [round(float(ugv_goal[0]), 3), round(float(ugv_goal[1]), 3)]
            except (TypeError, ValueError, IndexError):
                ugv_goal = None

        if route is not None:
            mission_status = "已规划 · {}".format(
                "双机协同" if route.get("mode") == "coop" else "仅UAV沿路网飞往"
            )
        else:
            mission_status = "等待任务"
        if state.get("recon_status") is not None:
            mission_status = "UAV: {}".format(
                state.get("recon_status")
                if isinstance(state.get("recon_status"), str)
                else json.dumps(state.get("recon_status"), ensure_ascii=False)
            )

        ros_connected = bool(state.get("ros_connected"))
        ros_error = state.get("ros_error")
        if self._ros_bridge is not None:
            ros_connected = bool(self._ros_bridge.connected)
            if self._ros_bridge.error is not None:
                ros_error = self._ros_bridge.error

        live: Dict[str, Any] = {
            "ok": True,
            "map_origin_xy": [self.map_origin_x, self.map_origin_y],
            "ros_bridge": bool(self.ros_bridge),
            "ros_connected": ros_connected,
            "ros_error": ros_error,
            "uav": uav,
            "ugv": ugv,
            "ugv_goal_map_xy": ugv_goal,
            "target_map_xy": target,
            "active_route": route,
            "route": route,
            "mission_id": mission_id,
            "mission_status": mission_status,
            "ugv_status": state.get("ugv_status"),
            "ugv_status_text": state.get("ugv_status_raw"),
            "active_recon_status": state.get("recon_status"),
            "active_recon_status_text": state.get("recon_status_raw"),
        }
        route_keys = (
            "polyline_world",
            "waypoints_world",
            "waypoints_map",
            "total_length_m",
            "mode",
            "goal_map_xy",
            "goal_world_xy",
        )
        for key in route_keys:
            live[key] = route.get(key) if route else None
        return live

    # ------------------------------------------------------------------
    # Planning / dispatch
    # ------------------------------------------------------------------
    @staticmethod
    def _normalise_mode(raw: Any) -> str:
        value = str(raw or "coop").strip().lower()
        if value in ("coop", "dual", "双机协同", "collaborative"):
            return "coop"
        if value in ("uav_only", "uav", "仅uav", "仅uav沿路网飞往", "uav-only"):
            return "uav_only"
        raise ValueError("mode must be 'coop' or 'uav_only'")

    def _current_uav_map_xy(self) -> List[float]:
        with self._state_lock:
            map_xy = self._ros_state.get("uav_map_xy")
        if map_xy is None:
            provider = self._provider_state()
            uav = provider.get("uav") if isinstance(provider.get("uav"), dict) else {}
            map_xy = uav.get("map_xy") or provider.get("uav_map_xy")
        if map_xy is not None:
            try:
                return [float(map_xy[0]), float(map_xy[1])]
            except (TypeError, ValueError, IndexError):
                pass
        takeoff = self.bundle.get("takeoff_xy_m") or [0.0, 0.0]
        try:
            return [float(takeoff[0]), float(takeoff[1])]
        except (TypeError, ValueError, IndexError):
            return [0.0, 0.0]

    @staticmethod
    def _call_hook(hook: Callable[..., Any], *args: Any) -> Any:
        """Call a user hook with as many positional arguments as it accepts."""
        try:
            signature = inspect.signature(hook)
        except (TypeError, ValueError):
            return hook(*args)
        positionals = [
            parameter
            for parameter in signature.parameters.values()
            if parameter.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if any(
            parameter.kind == inspect.Parameter.VAR_POSITIONAL
            for parameter in signature.parameters.values()
        ):
            return hook(*args)
        return hook(*args[: len(positionals)])

    def _parse_target(self, payload: Mapping[str, Any]) -> List[float]:
        def _number(value: Any) -> Optional[float]:
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            return number if math.isfinite(number) else None

        if payload.get("x_map") is not None or payload.get("y_map") is not None:
            x = _number(payload.get("x_map"))
            y = _number(payload.get("y_map"))
            if x is None or y is None:
                raise ValueError("x_map and y_map must be finite numbers")
            return [x, y]
        if payload.get("x_world") is not None or payload.get("y_world") is not None:
            x = _number(payload.get("x_world"))
            y = _number(payload.get("y_world"))
            if x is None or y is None:
                raise ValueError("x_world and y_world must be finite numbers")
            return list(self.world_to_map(x, y))
        # Friendly fallback for simple {x, y} payloads: treat as callis_map.
        x = _number(payload.get("x"))
        y = _number(payload.get("y"))
        if x is not None and y is not None:
            return [x, y]
        raise ValueError("provide x_world/y_world or x_map/y_map")

    def _parse_goal_request(
        self,
        payload: Mapping[str, Any],
        mode: Optional[str],
        altitude_m: Optional[float],
    ) -> Tuple[List[float], str, float]:
        """Parse a goal request exactly the same way for preview and dispatch."""
        if not isinstance(payload, Mapping):
            raise ValueError("payload must be an object")
        target = self._parse_target(payload)
        selected_mode = self._normalise_mode(
            mode if mode is not None else payload.get("mode", "coop")
        )
        raw_altitude = altitude_m if altitude_m is not None else payload.get("altitude_m")
        if raw_altitude is not None:
            try:
                flight_altitude = float(raw_altitude)
            except (TypeError, ValueError) as exc:
                raise ValueError("altitude_m must be a finite number") from exc
            if not math.isfinite(flight_altitude) or flight_altitude <= 0:
                raise ValueError("altitude_m must be > 0")
        else:
            flight_altitude = self.altitude
        return target, selected_mode, flight_altitude

    def _resolve_goal_plan(
        self,
        target: Sequence[float],
        selected_mode: str,
        flight_altitude: float,
    ) -> Tuple[List[float], List[float], Any, bool, float, str]:
        """Plan a route and apply the shared coop road-snapping guard.

        Returns ``(requested_goal, effective_goal, result, snapped_to_road,
        snap_distance_m, notice)``.  Never mutates server state, so the exact
        same guard backs both the preview API and plan_goal() dispatch.
        """
        start = self._current_uav_map_xy()
        requested = [float(target[0]), float(target[1])]
        goal_world = self.map_to_world(*requested)
        res = self._planner.plan_map(start, requested, altitude_m=flight_altitude)
        snapped_world = getattr(res, "snapped_goal_world", None) or goal_world
        try:
            snap_distance_m = math.hypot(
                float(goal_world[0]) - float(snapped_world[0]),
                float(goal_world[1]) - float(snapped_world[1]),
            )
        except (TypeError, ValueError, IndexError):
            snap_distance_m = 0.0

        effective = list(requested)
        snapped_to_road = False
        notice = ""
        if selected_mode == "coop" and snap_distance_m > 4.0 and bool(res.ok):
            snapped_map = self.world_to_map(
                float(snapped_world[0]), float(snapped_world[1])
            )
            snapped_res = self._planner.plan_map(
                start, snapped_map, altitude_m=flight_altitude
            )
            if snapped_res.ok:
                res = snapped_res
                effective = [
                    round(float(snapped_map[0]), 3),
                    round(float(snapped_map[1]), 3),
                ]
                snapped_to_road = True
                notice = (
                    "所选点距道路 {:.1f} m（可能位于建筑/封闭庭院内），"
                    "双机协同已自动将终点吸附至最近道路 ({:.1f}, {:.1f})"
                ).format(snap_distance_m, snapped_map[0], snapped_map[1])
        elif selected_mode == "uav_only" and snap_distance_m > 4.0:
            notice = "空中目标距道路 {:.1f} m（仅UAV模式直飞）".format(snap_distance_m)
        return requested, effective, res, snapped_to_road, snap_distance_m, notice

    def preview_goal(
        self,
        payload: Mapping[str, Any],
        mode: Optional[str] = None,
        altitude_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Preview a route without touching active_route/mission_id or ROS."""
        target, selected_mode, flight_altitude = self._parse_goal_request(
            payload, mode, altitude_m
        )
        requested, effective, res, snapped_to_road, snap_distance_m, notice = (
            self._resolve_goal_plan(target, selected_mode, flight_altitude)
        )
        if not res.ok:
            raise ValueError(res.reason or "route planning failed")
        route = self._route_result_to_web_dict(
            res, selected_mode, flight_altitude, effective
        )
        route["preview"] = True
        route["requested_goal_map_xy"] = [
            round(requested[0], 3),
            round(requested[1], 3),
        ]
        route["snapped_to_road"] = bool(snapped_to_road)
        route["snap_distance_m"] = round(float(snap_distance_m), 3)
        return {
            "ok": True,
            "preview": True,
            "route": route,
            "mode": selected_mode,
            "requested_goal_map_xy": [
                round(requested[0], 3),
                round(requested[1], 3),
            ],
            "effective_goal_map_xy": list(effective),
            "snapped_to_road": bool(snapped_to_road),
            "snap_distance_m": round(float(snap_distance_m), 3),
            "notice": notice,
        }

    def plan_goal(
        self,
        payload: Mapping[str, Any],
        mode: Optional[str] = None,
        altitude_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        target, selected_mode, flight_altitude = self._parse_goal_request(
            payload, mode, altitude_m
        )
        requested, effective, res, snapped_to_road, snap_distance_m, notice = (
            self._resolve_goal_plan(target, selected_mode, flight_altitude)
        )
        if not res.ok:
            raise ValueError(res.reason or "route planning failed")
        route = self._route_result_to_web_dict(
            res, selected_mode, flight_altitude, effective
        )
        route["mission_id"] = "sam-road-web-{}".format(uuid.uuid4().hex[:10])
        route["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        route["reason"] = "sam_road_web_interactive"
        route["requested_goal_map_xy"] = [round(requested[0], 3), round(requested[1], 3)]
        route["requested_goal_world_xy"] = [
            round(requested[0] + self.map_origin_x, 3),
            round(requested[1] + self.map_origin_y, 3),
        ]
        route["effective_goal_map_xy"] = list(effective)
        route["snapped_to_road"] = bool(snapped_to_road)
        route["snap_distance_m"] = round(float(snap_distance_m), 3)

        dispatch_goal = [float(effective[0]), float(effective[1])]
        with self._state_lock:
            self.active_route = route
            self.target_map_xy = list(dispatch_goal)
            self.mission_id = route["mission_id"]

        dispatched, dispatch_detail = self._dispatch_plan(
            route, selected_mode, dispatch_goal
        )
        target_world = self.map_to_world(*dispatch_goal)
        return {
            "ok": True,
            "route": route,
            "mode": selected_mode,
            "dispatched": bool(dispatched),
            "dispatch": dispatch_detail,
            "target_map_xy": list(dispatch_goal),
            "target_world_xy": [
                round(float(target_world[0]), 3),
                round(float(target_world[1]), 3),
            ],
            "requested_goal_map_xy": [
                round(requested[0], 3),
                round(requested[1], 3),
            ],
            "effective_goal_map_xy": list(effective),
            "snapped_to_road": bool(snapped_to_road),
            "snap_distance_m": round(float(snap_distance_m), 3),
            "notice": notice,
        }

    def _dispatch_plan(
        self, route: Dict[str, Any], mode: str, target_map_xy: Sequence[float]
    ) -> Tuple[bool, str]:
        if self.on_plan_goal is not None:
            try:
                self._call_hook(self.on_plan_goal, route, mode, list(target_map_xy))
                return True, "callback"
            except Exception as exc:
                return False, "callback_error: {}".format(exc)
        if self._ros_bridge is not None:
            if self._ros_bridge.connected:
                try:
                    self._ros_bridge.publish_plan(route, mode, target_map_xy)
                    return True, "ros"
                except Exception as exc:
                    return False, "ros_publish_error: {}".format(exc)
            return False, "ros_not_connected: {}".format(self._ros_bridge.error or "initializing")
        return False, "dry_run"

    def cancel(self, reason: str = "web_stop") -> Dict[str, Any]:
        with self._state_lock:
            had_route = self.active_route is not None
            self.active_route = None
            self.target_map_xy = None
            self.mission_id = None
            uav_map = self._ros_state.get("uav_map_xy")
        current = list(uav_map) if uav_map else None
        dispatched = False
        detail = "dry_run"
        if self.on_cancel is not None:
            try:
                self._call_hook(
                    self.on_cancel,
                    {
                        "reason": str(reason or "web_stop"),
                        "uav_map_xy": current,
                        "cancelled": had_route,
                    },
                )
                dispatched, detail = True, "callback"
            except Exception as exc:
                dispatched, detail = False, "callback_error: {}".format(exc)
        elif self._ros_bridge is not None:
            if self._ros_bridge.connected:
                try:
                    self._ros_bridge.cancel(current)
                    dispatched, detail = True, "ros"
                except Exception as exc:
                    dispatched, detail = False, "ros_publish_error: {}".format(exc)
            else:
                detail = "ros_not_connected: {}".format(self._ros_bridge.error or "initializing")
        return {
            "ok": True,
            "cancelled": bool(had_route),
            "dispatched": bool(dispatched),
            "dispatch": detail,
            "reason": str(reason or "web_stop"),
        }

    # ------------------------------------------------------------------
    # HTTP lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._httpd is not None:
            return
        httpd = _DemoHTTPServer((self.host, self.port), _RouteRequestHandler)
        httpd.demo_server = self  # type: ignore[attr-defined]
        self._httpd = httpd
        self.server_port = int(httpd.server_address[1])
        display_host = "127.0.0.1" if self.host in ("", "0.0.0.0") else self.host
        self.url = "http://%s:%d" % (display_host, self.server_port)
        thread = threading.Thread(
            target=httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="callis-sam-road-demo",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        if self._ros_bridge is not None:
            self._ros_bridge.start()

    def stop(self) -> None:
        if self._ros_bridge is not None:
            self._ros_bridge.stop()
        httpd = self._httpd
        thread = self._thread
        self._httpd = None
        self._thread = None
        if httpd is None:
            return
        try:
            httpd.shutdown()
        finally:
            httpd.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve interactive SAM-Road global mission web console."
    )
    parser.add_argument("--route-config", type=Path, default=_DEFAULT_ROUTE_CONFIG)
    parser.add_argument("--road-graph", type=Path, default=None)
    parser.add_argument("--satellite-image", type=Path, default=None)
    parser.add_argument("--road-prob", type=Path, default=None)
    parser.add_argument("--road-mask", type=Path, default=None)
    parser.add_argument("--status-file", type=Path, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8087)
    parser.add_argument("--interactive", action="store_true", default=False)
    parser.add_argument("--map-origin-x", type=float, default=3.0)
    parser.add_argument("--map-origin-y", type=float, default=0.0)
    parser.add_argument("--altitude", type=float, default=7.0)
    parser.add_argument("--ros-bridge", action="store_true", default=False)
    args = parser.parse_args(argv)

    route_config = Path(args.route_config)
    if args.road_graph is None and (not route_config.is_file() or args.interactive):
        args.road_graph = _DEFAULT_ROAD_GRAPH

    server = SamRoadDemoServer(
        route_config=args.route_config,
        host=args.host,
        port=args.port,
        road_graph=args.road_graph,
        satellite_image=args.satellite_image,
        road_prob=args.road_prob,
        road_mask=args.road_mask,
        status_file=args.status_file,
        interactive=args.interactive,
        map_origin_x=args.map_origin_x,
        map_origin_y=args.map_origin_y,
        altitude=args.altitude,
        ros_bridge=args.ros_bridge,
    )
    stop_event = threading.Event()

    def _on_signal(signum, frame):
        stop_event.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    server.start()
    print("SAM-Road global mission web server listening on {}".format(server.url), flush=True)
    if args.ros_bridge:
        print("ROS bridge enabled (lazy rospy init in background thread).", flush=True)
    try:
        while not stop_event.is_set():
            stop_event.wait(0.5)
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())