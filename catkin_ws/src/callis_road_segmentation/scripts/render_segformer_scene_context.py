#!/usr/bin/env python3
"""Build a scene-context gallery for the prior short 12 m route and new 25 m route."""

import argparse
import html
import json
import os
from pathlib import Path


def rel(path, base):
    return Path(os.path.relpath(path, base)).as_posix()


def frame_card(frame, label, export_dir, overlay_dir, base_dir):
    source = export_dir / frame["image"]
    overlay = overlay_dir / f"{Path(frame['image']).stem}.jpg"
    position = frame.get("T_callis_camera_truth", [[0, 0, 0, 0]] * 3)
    x, y = position[0][3], position[1][3]
    details = []
    if frame.get("leg_id") is not None:
        details.append(f"航段 {int(frame['leg_id']):02d}")
    if frame.get("distance_along_route_m") is not None:
        details.append(f"沿程 {float(frame['distance_along_route_m']):.1f} m")
    if frame.get("sampling_zone"):
        details.append("路口加密" if frame["sampling_zone"] == "junction" else "直道采样")
    details.append(f"真值位置 ({x:.1f}, {y:.1f}) m")
    return f'''<article class="frame"><div class="meta"><strong>{html.escape(label)} · 帧 {int(frame['id']):03d}</strong><span>{' · '.join(details)}</span></div>
<div class="images"><figure><figcaption>原始 RGB</figcaption><a href="{html.escape(rel(source, base_dir))}" target="_blank"><img loading="lazy" src="{html.escape(rel(source, base_dir))}"></a></figure>
<figure><figcaption>road 叠加</figcaption><a href="{html.escape(rel(overlay, base_dir))}" target="_blank"><img loading="lazy" src="{html.escape(rel(overlay, base_dir))}"></a></figure></div></article>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short-12m-export", required=True, type=Path)
    parser.add_argument("--short-12m-segformer", required=True, type=Path)
    parser.add_argument("--route-25m-export", required=True, type=Path)
    parser.add_argument("--route-25m-segformer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    manifests = [
        json.loads((args.short_12m_segformer / "model_info.json").read_text()),
        json.loads((args.route_25m_segformer / "model_info.json").read_text()),
    ]
    signature = lambda info: (info["model_id"], info["model_revision"], info["checkpoint_file"]["sha256"])
    if signature(manifests[0]) != signature(manifests[1]):
        raise ValueError("The 12 m short-route and 25 m route inference artifacts use different checkpoints")
    short = json.loads((args.short_12m_export / "manifest.json").read_text())
    full = json.loads((args.route_25m_export / "manifest.json").read_text())

    short_cards = "".join(frame_card(
        frame, "旧 12 m 短航线", args.short_12m_export,
        args.short_12m_segformer / "12m" / "overlays", args.output.parent,
    ) for frame in short["keyframes"])
    grouped = {}
    for frame in full["keyframes"]:
        grouped.setdefault(int(frame.get("leg_id", 0)), []).append(frame)
    route_sections = []
    selected_count = 0
    for leg, frames in sorted(grouped.items()):
        ordered = sorted(frames, key=lambda frame: frame.get("distance_along_route_m", 0.0))
        indices = sorted(set((0, len(ordered) // 2, len(ordered) - 1)))
        selected = [ordered[index] for index in indices]
        selected_count += len(selected)
        note = next((frame.get("leg_note") for frame in ordered if frame.get("leg_note")), "航段")
        cards = "".join(frame_card(
            frame, "新 25 m 全镇路线", args.route_25m_export,
            args.route_25m_segformer / "25m" / "overlays", args.output.parent,
        ) for frame in selected)
        route_sections.append(f"<h3>航段 {leg:02d} · {html.escape(note)}</h3><div class=\"grid\">{cards}</div>")

    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>短航线与全镇路线场景覆盖</title><style>
body{{font-family:system-ui,sans-serif;max-width:1500px;margin:0 auto;padding:24px;background:#f4f6f8;color:#17212b}}
h1{{margin-bottom:6px}}p{{line-height:1.5}}.note{{padding:12px 16px;background:white;border-left:4px solid #0ea5e9}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(620px,1fr));gap:12px}}
.frame{{background:white;border:1px solid #d8dee5;border-radius:8px;padding:10px}}
.meta{{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:.88rem;margin-bottom:7px}}
.images{{display:grid;grid-template-columns:1fr 1fr;gap:8px}}figure{{margin:0}}figcaption{{font-size:.85rem;margin-bottom:4px}}img{{display:block;width:100%;height:auto}}
@media(max-width:700px){{body{{padding:12px}}.grid{{grid-template-columns:1fr}}}}
</style><body><h1>短航线与全镇路线：场景覆盖查看</h1>
<p>两组均使用同一 SegFormer checkpoint（{html.escape(manifests[1]['model_id'])}，revision {html.escape(manifests[1]['model_revision'][:12])}…），绿色为模型的 road 类预测。</p>
<div class="note"><strong>用途边界：</strong>旧 12 m 短航线与新 25 m 全镇路线覆盖区域不同，本页用于观察场景类型和模型行为的变化，不是同位置高度对照，也不报告精度。25 m 全路线的全部 {len(full['keyframes'])} 帧见 <a href="segformer/route_gallery.html">按路段浏览页</a>；本页展示每段首/中/尾样本（{selected_count} 帧）。</div>
<h2>旧 12 m 短航线（{len(short['keyframes'])} 帧）</h2><div class="grid">{short_cards}</div>
<h2>新 25 m 全镇路线（按段抽样）</h2>{''.join(route_sections)}
</body></html>'''
    args.output.write_text(page, encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "short_12m_frames": len(short["keyframes"]),
                      "25m_route_frames": len(full["keyframes"]), "25m_gallery_samples": selected_count,
                      "model_revision": manifests[1]["model_revision"]}, indent=2))


if __name__ == "__main__":
    main()
