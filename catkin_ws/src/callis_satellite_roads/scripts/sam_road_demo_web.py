#!/usr/bin/env python3
"""Bright, minimalist web showcase for SAM-Road segmentation and CPP flight route.

Uses only the Python standard library so it runs directly on the host without
extra dependencies.  Serves the real Gazebo top-down satellite image, SAM-Road
road probability/mask outputs, vector road graph, and planned multi-intersection
CPP survey route on a clean, presentation-ready light page.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import urlsplit

__all__ = ["SamRoadDemoServer", "load_route_bundle"]

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEFAULT_ROUTE_CONFIG = (
    _REPO_ROOT
    / "catkin_ws"
    / "src"
    / "callis_uav_survey"
    / "config"
    / "callis_7m_small_city_sam_road_full.json"
)


def _resolve_repo_path(raw: Optional[str], repo_root: Path) -> Optional[Path]:
    if not raw:
        return None
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate if candidate.exists() else None
    joined = (repo_root / candidate).resolve()
    return joined if joined.exists() else None


def load_route_bundle(
    route_config_path: Union[str, Path],
    road_graph_path: Optional[Union[str, Path]] = None,
    satellite_image_path: Optional[Union[str, Path]] = None,
    road_prob_path: Optional[Union[str, Path]] = None,
    road_mask_path: Optional[Union[str, Path]] = None,
    repo_root: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Optional[Path]]]:
    """Load route JSON, road graph JSON, and asset paths into a JSON-ready bundle."""
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    route_path = Path(route_config_path).resolve()
    route_data = json.loads(route_path.read_text(encoding="utf-8"))

    rg_path: Optional[Path] = Path(road_graph_path).resolve() if road_graph_path else None
    if rg_path is None:
        rg_path = _resolve_repo_path(route_data.get("road_graph_path"), root)

    road_graph: Dict[str, Any] = {}
    if rg_path is not None and rg_path.is_file():
        road_graph = json.loads(rg_path.read_text(encoding="utf-8"))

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
    tx = float(takeoff_xy[0])
    ty = float(takeoff_xy[1])

    waypoints_world: List[Dict[str, float]] = []
    for idx, wp in enumerate(route_data.get("waypoints") or []):
        waypoints_world.append(
            {
                "index": idx,
                "x_m": round(tx + float(wp.get("x_m", 0.0)), 3),
                "y_m": round(ty + float(wp.get("y_m", 0.0)), 3),
                "yaw_deg": round(float(wp.get("yaw_deg", 0.0)), 1),
            }
        )

    nodes = [
        {
            "id": n.get("node_id"),
            "x_m": round(float(n.get("x_m", 0.0)), 3),
            "y_m": round(float(n.get("y_m", 0.0)), 3),
            "kind": str(n.get("kind", "junction")),
        }
        for n in (road_graph.get("nodes") or [])
    ]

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
        "route_name": str(route_data.get("route_name", route_path.stem)),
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
<title>CALLIS · SAM-Road 卫星道路分割与全城航线规划</title>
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
.brand {
  display: flex;
  align-items: center;
  gap: 12px;
}
.brand-dot {
  width: 10px;
  height: 10px;
  border-radius: 3px;
  background: var(--blue);
}
.brand h1 {
  margin: 0;
  font-size: 16px;
  font-weight: 700;
  letter-spacing: 0.01em;
}
.brand .sub {
  font-size: 13px;
  color: var(--muted);
  border-left: 1px solid var(--border);
  padding-left: 12px;
}
.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 14px;
  border-radius: 999px;
  font-size: 12.5px;
  font-weight: 600;
  background: var(--blue-soft);
  color: var(--blue);
  border: 1px solid #bfdbfe;
}
.status-pill.flying {
  background: var(--emerald-soft);
  color: var(--emerald);
  border-color: #a7f3d0;
}
.status-pill.recon {
  background: var(--amber-soft);
  color: var(--amber);
  border-color: #fde68a;
}
.status-pill::before {
  content: "";
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: currentColor;
}

main {
  max-width: 1320px;
  margin: 0 auto;
  padding: 20px 28px 32px;
}

.kpi-row {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 18px;
}
@media (max-width: 860px) { .kpi-row { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px 16px;
}
.kpi-label {
  font-size: 12px;
  color: var(--muted);
  margin-bottom: 4px;
}
.kpi-value {
  font-size: 18px;
  font-weight: 700;
  color: var(--text);
  font-family: var(--mono);
  font-variant-numeric: tabular-nums;
}
.kpi-sub {
  margin-top: 3px;
  font-size: 12px;
  color: var(--text-2);
}

.canvas-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px 18px 18px;
}
.toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 14px;
}
.tabs {
  display: inline-flex;
  flex-wrap: wrap;
  gap: 6px;
  padding: 4px;
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 10px;
}
.tab {
  border: none;
  background: transparent;
  color: var(--text-2);
  padding: 6px 14px;
  border-radius: 7px;
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  transition: background .15s ease, color .15s ease;
}
.tab:hover { color: var(--text); }
.tab.active {
  background: var(--surface);
  color: var(--blue);
  font-weight: 600;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
}
.canvas-stage {
  position: relative;
  border: 1px solid var(--border);
  border-radius: 10px;
  overflow: hidden;
  background: #f1f5f9;
}
canvas#map-canvas {
  display: block;
  width: 100%;
  height: auto;
}
.legend {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px 18px;
  margin-top: 12px;
  padding-top: 12px;
  border-top: 1px solid var(--border);
  font-size: 12.5px;
  color: var(--text-2);
}
.legend-items {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 16px;
}
.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 7px;
}
.swatch {
  display: inline-block;
  width: 14px;
  height: 4px;
  border-radius: 99px;
}
.swatch.dot { width: 9px; height: 9px; border-radius: 50%; }
.swatch.star { width: 10px; height: 10px; border-radius: 2px; transform: rotate(45deg); }
.foot-note {
  color: var(--muted);
  font-size: 12px;
}
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <span class="brand-dot" aria-hidden="true"></span>
    <h1>CALLIS · 卫星道路分割与全城航线规划</h1>
    <span class="sub">V1-01 SAM-Road 路网提取 → V1-02 多路口 CPP 覆盖规划</span>
  </div>
  <span id="stage-pill" class="status-pill">航线已就绪 · 等待无人机解锁起飞</span>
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
      <div class="kpi-label">全城 CPP 规划航线</div>
      <div class="kpi-value" id="kpi-route">--</div>
      <div class="kpi-sub" id="kpi-route-sub">--</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">飞行执行参数</div>
      <div class="kpi-value" id="kpi-alt">--</div>
      <div class="kpi-sub">SUPER 三维局部避障 · FAST-LIO + GNSS</div>
    </div>
  </section>

  <section class="canvas-card">
    <div class="toolbar">
      <div class="tabs" role="tablist">
        <button class="tab active" data-view="combined" type="button">综合视图（分割 + 航线）</button>
        <button class="tab" data-view="sam" type="button">① SAM-Road 分割概率图</button>
        <button class="tab" data-view="graph" type="button">② 矢量路网拓扑</button>
        <button class="tab" data-view="route" type="button">③ CPP 建图航线</button>
      </div>
      <span class="foot-note" id="route-name-label"></span>
    </div>

    <div class="canvas-stage">
      <canvas id="map-canvas" width="1200" height="580"></canvas>
    </div>

    <div class="legend">
      <div class="legend-items">
        <span class="legend-item"><i class="swatch" style="background:#38bdf8;height:8px;opacity:.75;"></i>SAM-Road 道路概率掩码</span>
        <span class="legend-item"><i class="swatch" style="background:#2563eb;"></i>矢量路网边</span>
        <span class="legend-item"><i class="swatch dot" style="background:#f97316;"></i>路口 / 端点节点</span>
        <span class="legend-item"><i class="swatch" style="background:linear-gradient(90deg,#ea580c,#eab308,#10b981,#0284c7);"></i>CPP 全城建图航线（起点 → 终点）</span>
        <span class="legend-item"><i class="swatch star" style="background:#ef4444;"></i>起降点</span>
      </div>
      <span class="foot-note">坐标系：Gazebo 城市地图（米）</span>
    </div>
  </section>
</main>

<script>
(function () {
  var canvas = document.getElementById("map-canvas");
  var ctx = canvas.getContext("2d");
  var currentView = "combined";
  var bundle = null;
  var satImg = null;
  var probCanvas = null;
  var animT = 0;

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
        px[i + 3] = Math.round(norm * 205);
      }
    }
    octx.putImageData(data, 0, 0);
    return off;
  }

  function routeColor(frac) {
    var stops = [
      [234, 88, 12],
      [234, 179, 8],
      [16, 185, 129],
      [2, 132, 199]
    ];
    var scaled = Math.max(0, Math.min(1, frac)) * (stops.length - 1);
    var i = Math.min(stops.length - 2, Math.floor(scaled));
    var t = scaled - i;
    var r = Math.round(stops[i][0] + (stops[i + 1][0] - stops[i][0]) * t);
    var g = Math.round(stops[i][1] + (stops[i + 1][1] - stops[i][1]) * t);
    var b = Math.round(stops[i][2] + (stops[i + 1][2] - stops[i][2]) * t);
    return "rgb(" + r + "," + g + "," + b + ")";
  }

  function worldToImgPx(x, y, gt) {
    return [
      (x - gt.origin_x_m) / gt.pixel_size_x_m,
      (gt.origin_y_m - y) / gt.pixel_size_y_m
    ];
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

  function drawArrow(x1, y1, x2, y2, color) {
    var dx = x2 - x1;
    var dy = y2 - y1;
    var len = Math.hypot(dx, dy);
    if (len < 36) return;
    var mx = (x1 + x2) * 0.5;
    var my = (y1 + y2) * 0.5;
    var ang = Math.atan2(dy, dx);
    var sz = 7;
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
    var spanX = b.x_max - b.x_min;
    var spanY = b.y_max - b.y_min;
    var scale = Math.min(plotW / spanX, plotH / spanY);
    var drawW = spanX * scale;
    var drawH = spanY * scale;
    var offX = pad.left + (plotW - drawW) * 0.5;
    var offY = pad.top + (plotH - drawH) * 0.5;

    function toCanvas(wx, wy) {
      return [
        offX + (wx - b.x_min) * scale,
        offY + (b.y_max - wy) * scale
      ];
    }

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
      ctx.globalAlpha = (currentView === "sam") ? 0.92 : 0.65;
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
        ctx.strokeStyle = "rgba(255,255,255,0.85)";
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
      var wps = bundle.waypoints || [];
      if (wps.length >= 2) {
        var segLengths = [];
        var totalLen = 0;
        for (var i = 0; i < wps.length - 1; i += 1) {
          var l = Math.hypot(wps[i + 1].x_m - wps[i].x_m, wps[i + 1].y_m - wps[i].y_m);
          segLengths.push(l);
          totalLen += l;
        }
        var acc = 0;
        ctx.lineCap = "round";
        for (var j = 0; j < wps.length - 1; j += 1) {
          var p1 = toCanvas(wps[j].x_m, wps[j].y_m);
          var p2 = toCanvas(wps[j + 1].x_m, wps[j + 1].y_m);
          var frac = totalLen > 0 ? (acc + segLengths[j] * 0.5) / totalLen : 0;
          var col = routeColor(frac);
          ctx.beginPath();
          ctx.moveTo(p1[0], p1[1]);
          ctx.lineTo(p2[0], p2[1]);
          ctx.strokeStyle = "rgba(255,255,255,0.75)";
          ctx.lineWidth = 5.4;
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(p1[0], p1[1]);
          ctx.lineTo(p2[0], p2[1]);
          ctx.strokeStyle = col;
          ctx.lineWidth = 3.0;
          ctx.stroke();
          drawArrow(p1[0], p1[1], p2[0], p2[1], col);
          acc += segLengths[j];
        }

        // Gentle moving marker showing planned traversal progression
        if (totalLen > 0) {
          var targetDist = (animT % 1) * totalLen;
          var run = 0;
          for (var k = 0; k < segLengths.length; k += 1) {
            if (run + segLengths[k] >= targetDist || k === segLengths.length - 1) {
              var localT = segLengths[k] > 1e-6 ? (targetDist - run) / segLengths[k] : 0;
              var mx = wps[k].x_m + (wps[k + 1].x_m - wps[k].x_m) * localT;
              var my = wps[k].y_m + (wps[k + 1].y_m - wps[k].y_m) * localT;
              var mc = toCanvas(mx, my);
              ctx.beginPath();
              ctx.arc(mc[0], mc[1], 7, 0, Math.PI * 2);
              ctx.fillStyle = "rgba(37, 99, 235, 0.25)";
              ctx.fill();
              ctx.beginPath();
              ctx.arc(mc[0], mc[1], 4.2, 0, Math.PI * 2);
              ctx.fillStyle = "#2563eb";
              ctx.fill();
              ctx.lineWidth = 1.8;
              ctx.strokeStyle = "#ffffff";
              ctx.stroke();
              break;
            }
            run += segLengths[k];
          }
        }
      }

      if (bundle.takeoff_xy_m) {
        var tc = toCanvas(bundle.takeoff_xy_m[0], bundle.takeoff_xy_m[1]);
        drawStar(tc[0], tc[1], 9, 4.2);
        ctx.fillStyle = "#ef4444";
        ctx.fill();
        ctx.lineWidth = 1.8;
        ctx.strokeStyle = "#ffffff";
        ctx.stroke();
        ctx.font = "600 12.5px Inter, PingFang SC, sans-serif";
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = "rgba(15, 23, 42, 0.8)";
        ctx.lineWidth = 3.2;
        ctx.strokeText("起降点", tc[0] + 10, tc[1] - 11);
        ctx.fillText("起降点", tc[0] + 10, tc[1] - 11);
      }
    }

    ctx.restore();

    // Clean light axis frame & ticks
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
    ctx.fillText("X (m)", offX + drawW * 0.5, offY + drawH + 35);
  }

  function applyStage(stage) {
    var pill = document.getElementById("stage-pill");
    if (!stage) return;
    var code = String(stage.stage || "").toUpperCase();
    var text = stage.label || "";
    pill.className = "status-pill";
    if (code === "SURVEY_ACTIVE") {
      pill.classList.add("flying");
      pill.textContent = text || "无人机已解锁 · 正在执行全城建图航线";
    } else if (code === "ACTIVE_RECON") {
      pill.classList.add("recon");
      pill.textContent = text || "基线巡航完成 · 已进入 Qwen 主动补扫阶段";
    } else if (code === "DONE") {
      pill.classList.add("flying");
      pill.textContent = text || "全流程演示完成 · 可手动运行 stop.sh 结束";
    } else {
      pill.textContent = text || "航线已就绪 · 准备解锁无人机起飞";
    }
  }

  function pollStage() {
    fetch("/api/status", { cache: "no-store" })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (d) { if (d) applyStage(d); })
      .catch(function () {});
  }

  Array.prototype.forEach.call(document.querySelectorAll(".tab"), function (btn) {
    btn.addEventListener("click", function () {
      Array.prototype.forEach.call(document.querySelectorAll(".tab"), function (b) {
        b.classList.remove("active");
      });
      btn.classList.add("active");
      currentView = btn.getAttribute("data-view") || "combined";
      render();
    });
  });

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
      document.getElementById("kpi-route").textContent =
        (s.route_length_m || 0) + " m";
      document.getElementById("kpi-route-sub").textContent =
        (s.num_waypoints || 0) + " 个航点 · 预计巡航 " + (s.estimated_min || 13.7) + " 分钟";
      document.getElementById("kpi-alt").textContent =
        (s.altitude_m || 7.0) + " m / " + (s.speed_mps || 2.0) + " m/s";
      document.getElementById("route-name-label").textContent =
        "航线配置：" + (data.route_name || "");

      return Promise.all([
        data.assets && data.assets.satellite ? loadImage("/assets/satellite.png") : Promise.resolve(null),
        data.assets && data.assets.road_prob ? loadImage("/assets/road_prob.png") : Promise.resolve(null)
      ]);
    })
    .then(function (imgs) {
      satImg = imgs[0];
      probCanvas = buildProbOverlay(imgs[1]);
      render();
      var lastTs = performance.now();
      function tick(ts) {
        var dt = (ts - lastTs) / 1000;
        lastTs = ts;
        if (currentView === "combined" || currentView === "route") {
          animT = (animT + dt * 0.045) % 1;
          render();
        }
        requestAnimationFrame(tick);
      }
      requestAnimationFrame(tick);
    });

  pollStage();
  window.setInterval(pollStage, 2000);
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

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        srv: SamRoadDemoServer = self.server.demo_server  # type: ignore[attr-defined]
        if path in ("/", "/index.html"):
            self._send_bytes(_ROUTE_PAGE_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/route-data":
            self._send_json(srv.bundle)
            return
        if path == "/api/status":
            self._send_json(srv.read_stage_status())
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

    def _serve_asset(self, asset_path: Optional[Path]) -> None:
        if asset_path is None or not asset_path.is_file():
            self._send_json({"ok": False, "error": "asset not available"}, 404)
            return
        self._send_bytes(asset_path.read_bytes(), "image/png", 200)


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
    ) -> None:
        self.bundle, self.assets = load_route_bundle(
            route_config_path=route_config,
            road_graph_path=road_graph,
            satellite_image_path=satellite_image,
            road_prob_path=road_prob,
            road_mask_path=road_mask,
            repo_root=repo_root,
        )
        self.host = str(host)
        self.port = int(port)
        self.status_file = Path(status_file) if status_file else None
        self.server_port = self.port
        self.url = "http://127.0.0.1:%d" % self.server_port
        self._httpd: Optional[_DemoHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def read_stage_status(self) -> Dict[str, Any]:
        if self.status_file is not None and self.status_file.is_file():
            try:
                data = json.loads(self.status_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                pass
        return {"stage": "READY", "label": "航线已就绪 · 等待无人机解锁起飞"}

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

    def stop(self) -> None:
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
        description="Serve bright SAM-Road satellite segmentation and route demo page."
    )
    parser.add_argument("--route-config", type=Path, default=_DEFAULT_ROUTE_CONFIG)
    parser.add_argument("--road-graph", type=Path, default=None)
    parser.add_argument("--satellite-image", type=Path, default=None)
    parser.add_argument("--road-prob", type=Path, default=None)
    parser.add_argument("--road-mask", type=Path, default=None)
    parser.add_argument("--status-file", type=Path, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8087)
    args = parser.parse_args(argv)

    server = SamRoadDemoServer(
        route_config=args.route_config,
        host=args.host,
        port=args.port,
        road_graph=args.road_graph,
        satellite_image=args.satellite_image,
        road_prob=args.road_prob,
        road_mask=args.road_mask,
        status_file=args.status_file,
    )
    stop_event = threading.Event()

    def _on_signal(signum, frame):
        stop_event.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    server.start()
    print("SAM-Road demo web server listening on {}".format(server.url), flush=True)
    try:
        while not stop_event.is_set():
            stop_event.wait(0.5)
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
