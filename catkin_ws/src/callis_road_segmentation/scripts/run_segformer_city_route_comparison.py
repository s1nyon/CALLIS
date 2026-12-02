#!/usr/bin/env python3
"""Run the pinned SegFormer checkpoint on 18 m and 25 m city-route keyframes."""

import argparse
import csv
import html
import json
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from run_segformer_height_comparison import load_run, pair_frames, predict_runs


def relative(path, base):
    return Path(os.path.relpath(path, base)).as_posix()


def render_pair_images(pairs, output_dir, label_a, label_b):
    images_dir = output_dir / "pair_images"
    images_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    font = ImageFont.load_default()
    selected = []
    for pair in pairs:
        a, b = pair["frame12"], pair["frame18"]
        panels = [
            (f"{label_a} RGB", a["image_path"]),
            (f"{label_a} road overlay", output_dir / label_a / "overlays" / f"{a['image_path'].stem}.jpg"),
            (f"{label_b} RGB", b["image_path"]),
            (f"{label_b} road overlay", output_dir / label_b / "overlays" / f"{b['image_path'].stem}.jpg"),
        ]
        image = Image.new("RGB", (4 * 640, 480 + 64), "white")
        draw = ImageDraw.Draw(image)
        caption = (f"Pair {pair['id']:03d}: {label_a} #{a['id']:03d} / {label_b} #{b['id']:03d} | "
                   f"dXY={pair['position_delta_m']:.2f} m, dYaw={pair['heading_delta_deg']:.1f} deg")
        draw.text((8, 4), caption, fill="black", font=font)
        for panel, (title, path) in enumerate(panels):
            x = panel * 640
            draw.text((x + 8, 25), title, fill="black", font=font)
            source = Image.open(path).convert("RGB")
            source.thumbnail((640, 480), Image.Resampling.LANCZOS)
            image.paste(source, (x + (640 - source.width) // 2, 48 + (480 - source.height) // 2))
        image_name = f"pair_{pair['id']:03d}_{label_a}-{a['id']:03d}_{label_b}-{b['id']:03d}.jpg"
        image_path = images_dir / image_name
        image.save(image_path, quality=93)
        rows.append({
            "pair_id": pair["id"],
            f"frame_{label_a}_id": a["id"], f"frame_{label_b}_id": b["id"],
            f"frame_{label_a}_distance_along_route_m": a.get("distance_along_route_m"),
            f"frame_{label_b}_distance_along_route_m": b.get("distance_along_route_m"),
            f"frame_{label_a}_leg_id": a.get("leg_id"), f"frame_{label_b}_leg_id": b.get("leg_id"),
            "position_delta_m": f"{pair['position_delta_m']:.4f}",
            "heading_delta_deg": f"{pair['heading_delta_deg']:.4f}",
            f"frame_{label_a}_x_m": f"{a['position'][0]:.4f}",
            f"frame_{label_a}_y_m": f"{a['position'][1]:.4f}",
            f"frame_{label_b}_x_m": f"{b['position'][0]:.4f}",
            f"frame_{label_b}_y_m": f"{b['position'][1]:.4f}",
            f"frame_{label_a}_heading_deg": f"{math.degrees(a['yaw_rad']):.3f}",
            f"frame_{label_b}_heading_deg": f"{math.degrees(b['yaw_rad']):.3f}",
            f"pair_image": image_path.relative_to(output_dir).as_posix(),
        })
        selected.append((pair, image_path))

    if not rows:
        raise RuntimeError("No 18 m / 25 m frame pairs passed the position and heading thresholds")
    fieldnames = list(rows[0])
    with (output_dir / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    show_count = min(8, len(selected))
    indices = ([0] if show_count == 1 else
               sorted(set(round(i * (len(selected) - 1) / (show_count - 1)) for i in range(show_count))))
    thumb_w, thumb_h, row_h = 320, 240, 82
    sheet = Image.new("RGB", (thumb_w * 4, len(indices) * (thumb_h + row_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for row_index, selected_index in enumerate(indices):
        pair, image_path = selected[selected_index]
        y = row_index * (thumb_h + row_h)
        draw.text((4, y + 2),
                  f"Pair {pair['id']:03d}: dXY {pair['position_delta_m']:.2f} m / dYaw {pair['heading_delta_deg']:.1f} deg",
                  fill="black", font=font)
        full = Image.open(image_path).convert("RGB")
        full.thumbnail((thumb_w * 4, thumb_h), Image.Resampling.LANCZOS)
        sheet.paste(full, (0, y + 24))
    sheet.save(output_dir / "comparison_pairs.png")
    return rows


def route_gallery(runs, output_dir):
    sections = []
    for run in runs:
        groups = {}
        for frame in run["frames"]:
            groups.setdefault(frame.get("leg_id", 0), []).append(frame)
        run_sections = [f"<h2>{html.escape(run['label'])}: {len(run['frames'])} 距离抽样帧</h2>"]
        for leg_id, frames in sorted(groups.items()):
            note = next((frame.get("leg_note") for frame in frames if frame.get("leg_note")), "航段")
            run_sections.append(f"<h3>航段 {int(leg_id):02d} · {html.escape(str(note))}</h3><div class=\"grid\">")
            for frame in sorted(frames, key=lambda item: item.get("distance_along_route_m") or 0.0):
                source = relative(frame["image_path"], output_dir)
                overlay = f"{run['label']}/overlays/{frame['image_path'].stem}.jpg"
                distance = frame.get("distance_along_route_m")
                zone = "路口加密" if frame.get("sampling_zone") == "junction" else "直道采样"
                run_sections.append(f'''<article class="frame">
<div class="meta"><strong>{run['label']} · 帧 {frame['id']:03d}</strong><span>路程 {distance:.1f} m</span><span>{zone}</span><span>航向 {math.degrees(frame['yaw_rad']):.1f}°</span></div>
<div class="images"><figure><figcaption>原始 RGB</figcaption><a href="{html.escape(source)}" target="_blank"><img loading="lazy" src="{html.escape(source)}"></a></figure>
<figure><figcaption>road 叠加</figcaption><a href="{html.escape(overlay)}" target="_blank"><img loading="lazy" src="{html.escape(overlay)}"></a></figure></div></article>''')
            run_sections.append("</div>")
        sections.extend(run_sections)
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Callis 小城 SegFormer 路线结果</title><style>
body{{font-family:system-ui,sans-serif;max-width:1500px;margin:0 auto;padding:24px;background:#f4f6f8;color:#17212b}}
h1{{margin-bottom:6px}}p{{line-height:1.5}}.note{{padding:12px 16px;background:white;border-left:4px solid #16a34a}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(620px,1fr));gap:12px}}
.frame{{background:white;border:1px solid #d8dee5;border-radius:8px;padding:10px}}
.meta{{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:.88rem;margin-bottom:7px}}
.images{{display:grid;grid-template-columns:1fr 1fr;gap:8px}}figure{{margin:0}}figcaption{{font-size:.85rem;margin-bottom:4px}}img{{display:block;width:100%;height:auto}}
@media(max-width:700px){{body{{padding:12px}}.grid{{grid-template-columns:1fr}}}}
</style><body><h1>Callis 小城下视道路分割</h1>
<p>按实际飞行航段及沿程距离排列。每个卡片并排显示原始 RGB 和模型 road 预测叠加；点击图片可打开原尺寸文件。</p>
<div class="note"><strong>说明：</strong>绿色表示 SegFormer 预测为 Cityscapes road 类（ID 0），不是人工标注。此结果没有人工标签，不代表 IoU 或道路精度。</div>
{''.join(sections)}</body></html>'''
    (output_dir / "route_gallery.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--18m-export", required=True, type=Path)
    parser.add_argument("--25m-export", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run18 = load_run(args.__dict__["18m_export"], "18m")
    run25 = load_run(args.__dict__["25m_export"], "25m")
    all_frames = run18["frames"] + run25["frames"]
    if len({(frame["width"], frame["height"]) for frame in all_frames}) != 1:
        raise RuntimeError("Input frame dimensions differ across runs")
    if len({frame["optical_frame_id"] for frame in all_frames}) != 1:
        raise RuntimeError("Optical camera frames differ across runs")
    import torch
    import numpy as np
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = predict_runs([run18, run25], output_dir, device)
    pairs = pair_frames(run18, run25)
    pair_rows = render_pair_images(pairs, output_dir, "18m", "25m")
    route_gallery([run18, run25], output_dir)
    print(json.dumps({
        "output": str(output_dir), "device": str(device),
        "frames_inferred": len(rows), "18m_frames": len(run18["frames"]),
        "25m_frames": len(run25["frames"]), "pairs": len(pairs),
        "max_position_delta_m": 1.25, "max_heading_delta_deg": 20.0,
        "pair_position_delta_m_mean": float(np.mean([p["position_delta_m"] for p in pairs])),
        "pair_position_delta_m_max": float(max(p["position_delta_m"] for p in pairs)),
        "pair_heading_delta_deg_mean": float(np.mean([p["heading_delta_deg"] for p in pairs])),
        "pair_heading_delta_deg_max": float(max(p["heading_delta_deg"] for p in pairs)),
        "junction_pairs": sum(
            run18["frames"][int(row["frame_18m_id"]) - 1].get("sampling_zone") == "junction"
            and run25["frames"][int(row["frame_25m_id"]) - 1].get("sampling_zone") == "junction"
            for row in pair_rows
        ),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
