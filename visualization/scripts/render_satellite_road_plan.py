#!/usr/bin/env python3
"""Render V1-01 satellite road extraction and V1-02 multi-intersection UAV survey plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image


def _load_cjk_font():
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ]
    for path in candidates:
        if Path(path).is_file():
            font_manager.fontManager.addfont(path)
            return font_manager.FontProperties(fname=path)
    return None


def _draw_satellite_panel(ax, rgb, extent, title, fp):
    ax.imshow(rgb, extent=extent, origin="upper")
    ax.set_title(title, fontproperties=fp, fontsize=11, color="#E4E9EF", pad=8)
    ax.set_xlabel("X (m)", color="#CBD5E1", fontsize=9)
    ax.set_ylabel("Y (m)", color="#CBD5E1", fontsize=9)
    ax.tick_params(colors="#94A3B8", labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#475569")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--satellite-image", type=Path, required=True)
    p.add_argument("--georef", type=Path, default=None)
    p.add_argument("--road-prob", type=Path, required=True)
    p.add_argument("--road-graph", type=Path, required=True)
    p.add_argument("--survey-route", type=Path, required=True)
    p.add_argument("--quality-report", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    georef_path = args.georef or args.satellite_image.with_suffix(".georef.json")
    geo = json.loads(georef_path.read_text(encoding="utf-8"))["geotransform"]
    x_min = float(geo["origin_x_m"])
    x_max = x_min + int(geo["width_px"]) * float(geo["pixel_size_x_m"])
    y_max = float(geo["origin_y_m"])
    y_min = y_max - int(geo["height_px"]) * float(geo["pixel_size_y_m"])
    extent = [x_min, x_max, y_min, y_max]

    rgb = np.asarray(Image.open(args.satellite_image).convert("RGB"))
    prob = np.asarray(Image.open(args.road_prob).convert("L"), dtype=np.float32) / 255.0
    graph = json.loads(args.road_graph.read_text(encoding="utf-8"))
    route = json.loads(args.survey_route.read_text(encoding="utf-8"))
    qc = json.loads(args.quality_report.read_text(encoding="utf-8")) if args.quality_report and args.quality_report.exists() else {}

    # Focus viewport on the city block bounds with a clean margin
    view_x = (-85.0, 155.0)
    view_y = (-70.0, 70.0)
    fp = _load_cjk_font()

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.2), facecolor="#1E2328")
    for ax in axes:
        ax.set_facecolor("#1E2328")

    # Panel 1: Real Gazebo top-down satellite image + SAM-Road heatmap
    _draw_satellite_panel(axes[0], rgb, extent, "① Gazebo 卫星正射图 + SAM-Road 概率图", fp)
    alpha = np.clip((prob - 0.08) * 1.4, 0.0, 0.85)
    overlay = np.zeros((*prob.shape, 4), dtype=np.float32)
    overlay[..., 0] = 0.22
    overlay[..., 1] = 0.74
    overlay[..., 2] = 0.98
    overlay[..., 3] = alpha
    axes[0].imshow(overlay, extent=extent, origin="upper")
    axes[0].set_xlim(*view_x)
    axes[0].set_ylim(*view_y)

    # Panel 2: Vectorized RoadGraph (nodes + edges)
    g_sum = graph.get("summary", {})
    subtitle2 = f"② SAM-Road 矢量路网 ({g_sum.get('num_nodes', 0)}节点 / {g_sum.get('num_edges', 0)}路段 / {g_sum.get('total_length_m', 0):.0f}m)"
    _draw_satellite_panel(axes[1], rgb, extent, subtitle2, fp)
    for edge in graph.get("edges", []):
        pts = np.asarray(edge["polyline_xy_m"], dtype=float)
        axes[1].plot(pts[:, 0], pts[:, 1], color="#38BDF8", linewidth=2.6, alpha=0.95)
    for node in graph.get("nodes", []):
        c = "#F59E0B" if node.get("kind") == "junction" else "#22C55E"
        axes[1].scatter(node["x_m"], node["y_m"], s=42, color=c, edgecolors="#0F172A", linewidths=0.8, zorder=5)
    if qc:
        note = (
            f"像素精准度: {qc.get('precision', 0)*100:.1f}%\n"
            f"中心线平均偏差: {qc.get('pred_to_gt_mean_m', 0):.2f} m\n"
            f"<2m 占比: {qc.get('pred_within_2m_ratio', 0)*100:.1f}%"
        )
        axes[1].text(
            0.03, 0.04, note, transform=axes[1].transAxes, fontproperties=fp, fontsize=8.5,
            color="#F8FAFC", bbox=dict(boxstyle="round,pad=0.35", facecolor="#0F172A", edgecolor="#38BDF8", alpha=0.88),
        )
    axes[1].set_xlim(*view_x)
    axes[1].set_ylim(*view_y)

    # Panel 3: Planned multi-intersection UAV coverage survey route
    takeoff = route.get("takeoff_world_xy_m", [3.0, 0.0])
    tx, ty = float(takeoff[0]), float(takeoff[1])
    wps = route.get("waypoints", [])
    wx = [tx + float(w["x_m"]) for w in wps]
    wy = [ty + float(w["y_m"]) for w in wps]
    mission_min = float(route.get("estimated_flight", {}).get("mission_s", 0.0)) / 60.0
    subtitle3 = (
        f"③ 全城多路口自动建图航线 ({route.get('expected_length_m', 0):.0f}m / "
        f"{len(wps)}航点 / 约{mission_min:.1f}分钟)"
    )
    _draw_satellite_panel(axes[2], rgb, extent, subtitle3, fp)

    # Color route legs progressively from start (cyan) to finish (amber)
    cmap = plt.get_cmap("turbo")
    n_seg = max(1, len(wx) - 1)
    for i in range(len(wx) - 1):
        col = cmap(0.15 + 0.75 * (i / n_seg))
        axes[2].plot([wx[i], wx[i + 1]], [wy[i], wy[i + 1]], color=col, linewidth=2.4, alpha=0.92, zorder=4)
        seg_len = float(np.hypot(wx[i + 1] - wx[i], wy[i + 1] - wy[i]))
        if seg_len >= 12.0:
            mx, my = 0.5 * (wx[i] + wx[i + 1]), 0.5 * (wy[i] + wy[i + 1])
            dx, dy = (wx[i + 1] - wx[i]) / seg_len, (wy[i + 1] - wy[i]) / seg_len
            axes[2].annotate(
                "", xy=(mx + dx * 3.0, my + dy * 3.0), xytext=(mx - dx * 2.0, my - dy * 2.0),
                arrowprops=dict(arrowstyle="->", color=col, lw=1.8), zorder=5,
            )
    axes[2].scatter([tx], [ty], s=95, marker="*", color="#FACC15", edgecolors="#0F172A", linewidths=0.9, zorder=7)
    axes[2].text(tx + 3.0, ty + 3.5, "起降点", fontproperties=fp, fontsize=9, color="#FACC15", zorder=7)
    axes[2].set_xlim(*view_x)
    axes[2].set_ylim(*view_y)

    fig.suptitle(
        "Callis V1-01 + V1-02：卫星图 SAM-Road 道路提取 → 全城多路口 UAV 建图航线规划",
        fontproperties=fp, fontsize=13.5, color="#F8FAFC", y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved visualization: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
