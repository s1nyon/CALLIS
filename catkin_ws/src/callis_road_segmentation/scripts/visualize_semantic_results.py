#!/usr/bin/env python3
"""Create paper-style comparison figures and a 57-frame local review page."""
import argparse
import csv
import html
import json
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def rgb(hex_color):
    value = hex_color.lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


def colorize(ids, classes):
    output = np.zeros((*ids.shape, 3), dtype=np.uint8)
    for item in classes:
        output[ids == int(item["id"])] = rgb(item["color"])
    output[ids == 255] = (24, 30, 40)
    return output


def browser_path(path, out):
    return os.path.relpath(Path(path).resolve(), out.resolve()).replace(os.sep, "/")


def error_image(truth, prediction, semantic_id, rgb_image):
    background = (rgb_image.astype(np.float32) * 0.22).astype(np.uint8)
    true_positive = (truth == semantic_id) & (prediction == semantic_id)
    false_negative = (truth == semantic_id) & (prediction != semantic_id)
    false_positive = (truth != semantic_id) & (prediction == semantic_id) & (truth != 255)
    background[true_positive] = (24, 190, 116)
    background[false_negative] = (248, 190, 50)
    background[false_positive] = (230, 65, 75)
    return background


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "axes.facecolor": "white", "axes.grid": False,
    })


def save_comparison(args, split, classes, out):
    rows = split["splits"]["test"]
    by_index = {int(r["index"]): r for r in rows}
    selected = [i for i in (1, 8, 15, 22, 30, 37, 45, 52, 57) if i in by_index]
    columns = ["Recorded RGB", "Ground truth", "SegFormer-B0", "Semantic U-Net v1"]
    if args.scratch_predictions:
        columns.append("Random-init U-Net control")
    columns.append("U-Net v0 (Road)")
    fig, axes = plt.subplots(len(selected), len(columns), figsize=(21, 3.45 * len(selected)), squeeze=False)
    for col, title in enumerate(columns):
        axes[0, col].set_title(title, fontweight="bold", pad=10)
    for row_i, index in enumerate(selected):
        rec = by_index[index]; stem = f"{index:06d}"
        image = np.asarray(Image.open(rec["image"]).convert("RGB"))
        truth = np.asarray(Image.open(rec["mask"]).convert("L"), dtype=np.uint8)
        sf = np.asarray(Image.open(args.metrics / "segformer_callis_ids" / f"{stem}.png").convert("L"), dtype=np.uint8)
        v1 = np.asarray(Image.open(args.unet_predictions / "semantic_ids" / f"{stem}.png").convert("L"), dtype=np.uint8)
        v0 = np.asarray(Image.open(args.metrics / "v0_road_masks" / f"{stem}.png").convert("L"), dtype=np.uint8)
        panels = [image, colorize(truth, classes), colorize(sf, classes), colorize(v1, classes)]
        if args.scratch_predictions:
            scratch = np.asarray(Image.open(args.scratch_predictions / "semantic_ids" / f"{stem}.png").convert("L"), dtype=np.uint8)
            panels.append(colorize(scratch, classes))
        panels.append(np.where(v0[..., None] == 1, np.asarray(rgb("#3B82F6")), 20).astype(np.uint8))
        for col, (ax, panel) in enumerate(zip(axes[row_i], panels)):
            ax.imshow(panel); ax.set_axis_off()
            if col == 0:
                ax.set_ylabel(f"Test frame {index}", rotation=0, ha="right", va="center", labelpad=42, fontweight="bold")
    fig.suptitle("Independent 10 m sequence — semantic model comparison", fontsize=16, fontweight="bold", y=0.999)
    fig.tight_layout(rect=(0.02, 0.01, 1, 0.99))
    fig.savefig(out / "model_comparison_panels.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def save_error_maps(args, split, classes, out):
    error_dir = out / "error_maps"; error_dir.mkdir()
    representative = {1, 15, 30, 37, 52, 57}
    for rec in split["splits"]["test"]:
        index = int(rec["index"]); stem = f"{index:06d}"
        image = np.asarray(Image.open(rec["image"]).convert("RGB"))
        truth = np.asarray(Image.open(rec["mask"]).convert("L"), dtype=np.uint8)
        pred = np.asarray(Image.open(args.unet_predictions / "semantic_ids" / f"{stem}.png").convert("L"), dtype=np.uint8)
        Image.fromarray(error_image(truth, pred, 1, image), mode="RGB").save(error_dir / f"road_{stem}.png")
        if index not in representative:
            continue
        active = [c for c in classes if c.get("trainable") and np.any(truth == int(c["id"]))]
        fig, axes = plt.subplots(1, len(active), figsize=(3.3 * len(active), 3.2), squeeze=False)
        for ax, item in zip(axes[0], active):
            ax.imshow(error_image(truth, pred, int(item["id"]), image))
            ax.set_title(item["name_en"], color="#243247", fontweight="bold")
            ax.axis("off")
        fig.suptitle(f"Per-class error map · test frame {index}\nGreen: correct · yellow: missed · red: false alarm", fontweight="bold")
        fig.tight_layout()
        fig.savefig(error_dir / f"classes_{stem}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    return error_dir


def read_metrics(args):
    metrics = json.loads((args.metrics / "metrics.json").read_text())
    training = json.loads(args.training_summary.read_text())
    epoch_rows = list(csv.DictReader(args.epoch_csv.open(encoding="utf-8")))
    return metrics, training, epoch_rows


def save_metric_figures(metrics, epoch_rows, classes, out, include_scratch=False):
    chart_dir = out / "charts"; chart_dir.mkdir()
    plt.figure(figsize=(8.2, 4.8))
    epochs = [int(row["epoch"]) for row in epoch_rows]
    plt.plot(epochs, [float(row["train_loss"]) for row in epoch_rows], label="Training loss", color="#2563EB", linewidth=2.2)
    plt.plot(epochs, [float(row["validation_loss"]) for row in epoch_rows], label="Validation loss", color="#F97316", linewidth=2.2)
    ax = plt.gca(); twin = ax.twinx()
    twin.plot(epochs, [float(row["validation_mean_iou"]) for row in epoch_rows], label="Validation mIoU", color="#16865D", linewidth=2, linestyle="--")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); twin.set_ylabel("Validation mIoU")
    ax.set_title("Semantic U-Net v1 convergence", fontweight="bold")
    ax.grid(axis="y", alpha=.18)
    lines, labels = ax.get_legend_handles_labels(); lines2, labels2 = twin.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="center right", frameon=False)
    plt.tight_layout(); plt.savefig(chart_dir / "training_convergence.png", dpi=220); plt.close()

    labels = [c["name_en"] for c in classes if c.get("trainable") and metrics["models"]["unet_v1"]["class_metrics"][str(c["id"])]["support"] > 0]
    ids = [int(c["id"]) for c in classes if c.get("trainable") and metrics["models"]["unet_v1"]["class_metrics"][str(c["id"])]["support"] > 0]
    x = np.arange(len(ids)); width = .26 if include_scratch else .37
    v1 = [metrics["models"]["unet_v1"]["class_metrics"][str(i)]["iou"] for i in ids]
    sf = [metrics["models"]["segformer"]["class_metrics"][str(i)]["iou"] for i in ids]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    offsets = [-width, 0, width] if include_scratch else [-width / 2, width / 2]
    ax.bar(x + offsets[0], sf, width, label="SegFormer-B0", color="#94A3B8")
    if include_scratch:
        scratch_scores = [metrics["models"]["scratch_control"]["class_metrics"][str(i)]["iou"] for i in ids]
        ax.bar(x + offsets[1], scratch_scores, width, label="Random-init control", color="#F59E0B")
        ax.bar(x + offsets[2], v1, width, label="Semantic U-Net v1", color="#2563EB")
    else:
        ax.bar(x + offsets[1], v1, width, label="Semantic U-Net v1", color="#2563EB")
    ax.set_xticks(x, labels); ax.set_ylim(0, 1); ax.set_ylabel("IoU")
    ax.set_title("Independent test · class IoU", fontweight="bold"); ax.grid(axis="y", alpha=.2); ax.legend(frameon=False)
    for i, value in enumerate(v1): ax.text(i + offsets[-1], value + .02, f"{value:.2f}", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(chart_dir / "class_iou_comparison.png", dpi=220); plt.close(fig)

    road_keys = ["unet_v0", "segformer"] + (["scratch_control"] if include_scratch else []) + ["unet_v1"]
    road_names = ["U-Net v0", "SegFormer-B0"] + (["Random-init\ncontrol"] if include_scratch else []) + ["U-Net v1"]
    road_scores = [metrics["models"][m]["road_metrics"]["iou"] for m in road_keys]
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    colors = ["#64748B", "#94A3B8"] + (["#F59E0B"] if include_scratch else []) + ["#2563EB"]
    bars = ax.bar(road_names, road_scores, color=colors, width=.58)
    ax.set_ylim(0, 1); ax.set_ylabel("Road IoU"); ax.set_title("Independent test · Road IoU", fontweight="bold"); ax.grid(axis="y", alpha=.2)
    for bar, value in zip(bars, road_scores): ax.text(bar.get_x()+bar.get_width()/2, value+.025, f"{value:.3f}", ha="center", fontweight="bold")
    fig.tight_layout(); fig.savefig(chart_dir / "road_iou_comparison.png", dpi=220); plt.close(fig)

    keys = ["unet_v0", "segformer"] + (["scratch_control"] if include_scratch else []) + ["unet_v1"]
    names = ["U-Net v0", "SegFormer-B0"] + (["Random-init control"] if include_scratch else []) + ["U-Net v1"]
    latency = [metrics["models"][k]["latency_ms"]["p50"] for k in keys]
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    bars = ax.bar(names, latency, color=colors, width=.58)
    ax.set_ylabel("Milliseconds / frame (CPU)"); ax.set_title("Inference latency on 640×480 test frames", fontweight="bold"); ax.grid(axis="y", alpha=.2)
    for bar, value in zip(bars, latency): ax.text(bar.get_x()+bar.get_width()/2, value+max(latency)*.025, f"{value:.0f} ms", ha="center", fontweight="bold")
    fig.tight_layout(); fig.savefig(chart_dir / "inference_latency.png", dpi=220); plt.close(fig)

    confusion = np.asarray(metrics["models"]["unet_v1"]["confusion_matrix"], dtype=np.float64)
    denom = confusion.sum(axis=1, keepdims=True)
    normalized = np.divide(confusion, denom, out=np.zeros_like(confusion), where=denom > 0)
    names = [next(c["name_en"] for c in classes if int(c["id"]) == i) for i in metrics["models"]["unet_v1"]["confusion_matrix_ids_order"]]
    pred_names = names + ["Unknown / unmapped"]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(pred_names)), pred_names, rotation=42, ha="right")
    ax.set_yticks(np.arange(len(names)), names)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("Ground truth"); ax.set_title("U-Net v1 · row-normalized confusion matrix", fontweight="bold")
    for i in range(normalized.shape[0]):
        for j in range(normalized.shape[1]):
            if normalized[i, j] >= .025:
                ax.text(j, i, f"{normalized[i,j]:.2f}", ha="center", va="center", color="white" if normalized[i,j] > .5 else "#1E293B", fontsize=8)
    fig.colorbar(image, ax=ax, fraction=.045, label="Fraction of ground-truth pixels")
    fig.tight_layout(); fig.savefig(chart_dir / "unet_v1_confusion_matrix.png", dpi=220); plt.close(fig)

    ids = [int(c["id"]) for c in classes if c.get("trainable") and metrics["models"]["unet_v1"]["class_metrics"][str(c["id"])]["support"] > 0]
    names = [next(c["name_en"] for c in classes if int(c["id"]) == i) for i in ids]
    fp = [metrics["models"]["unet_v1"]["class_metrics"][str(i)]["fp"] / 1e6 for i in ids]
    fn = [metrics["models"]["unet_v1"]["class_metrics"][str(i)]["fn"] / 1e6 for i in ids]
    x = np.arange(len(ids)); width = .38
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.bar(x - width/2, fn, width, label="Missed (FN)", color="#F5BD4F")
    ax.bar(x + width/2, fp, width, label="False alarm (FP)", color="#E65A5A")
    ax.set_xticks(x, names); ax.set_ylabel("Million pixels"); ax.set_title("U-Net v1 · independent-test error counts", fontweight="bold"); ax.grid(axis="y", alpha=.18); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(chart_dir / "class_error_counts.png", dpi=220); plt.close(fig)


def write_browser(args, split, metrics, out):
    assets = out / "browser_assets" / "rgb"; assets.mkdir(parents=True)
    rows = split["splits"]["test"]
    frame_data = []
    road = {}
    with (args.metrics / "per_frame_road_iou.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            road[int(row["index"])] = row
    for rec in rows:
        i = int(rec["index"]); stem = f"{i:06d}"
        shutil.copy2(rec["image"], assets / f"{stem}.jpg")
        data = {
            "index": i, "stamp_ns": rec["rgb_stamp_ns"],
            "rgb": f"browser_assets/rgb/{stem}.jpg",
            "gt": browser_path(rec["mask"], out),
            "sf": browser_path(args.metrics / "segformer_callis_ids" / f"{stem}.png", out),
            "v1": browser_path(args.unet_predictions / "colors" / f"{stem}.png", out),
            "overlay": browser_path(args.unet_predictions / "overlays" / f"{stem}.jpg", out),
            "v0": browser_path(args.metrics / "v0_road_masks" / f"{stem}.png", out),
            "error": f"error_maps/road_{stem}.png",
            "v1_road_iou": road[i].get("unet_v1_road_iou", ""),
            "sf_road_iou": road[i].get("segformer_road_iou", ""),
            "v0_road_iou": road[i].get("unet_v0_road_iou", ""),
        }
        if args.scratch_predictions:
            data["scratch"] = browser_path(args.scratch_predictions / "colors" / f"{stem}.png", out)
            data["scratch_road_iou"] = road[i].get("scratch_control_road_iou", "")
        frame_data.append(data)
    payload = json.dumps(frame_data, separators=(",", ":"))
    scratch_card = '<figure><figcaption>Random-init U-Net control</figcaption><img id="scratch"></figure>' if args.scratch_predictions else ""
    scratch_score = ' · random-init ${Number(f.scratch_road_iou).toFixed(3)}' if args.scratch_predictions else ""
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Callis Semantic U-Net v1 · Test review</title>
<style>
:root{{--ink:#172033;--muted:#667085;--line:#e2e8f0;--blue:#2563eb;--bg:#f7f9fc}}*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 Inter,system-ui,-apple-system,Segoe UI,sans-serif}}header{{padding:22px 28px;background:#fff;border-bottom:1px solid var(--line);position:sticky;top:0;z-index:3}}h1{{margin:0 0 5px;font-size:21px}}.sub{{color:var(--muted)}}.controls{{display:flex;gap:12px;align-items:center;margin-top:14px;flex-wrap:wrap}}button,select,input{{font:inherit}}button{{border:1px solid var(--line);background:#fff;border-radius:8px;padding:7px 12px;cursor:pointer}}button:hover{{border-color:var(--blue);color:var(--blue)}}select{{padding:7px 10px;border:1px solid var(--line);border-radius:8px;background:#fff}}input[type=range]{{width:min(400px,50vw)}}main{{padding:22px 28px}}.meta{{display:flex;gap:18px;color:var(--muted);margin:0 0 16px}}.grid{{display:grid;grid-template-columns:repeat(3,minmax(280px,1fr));gap:14px}}figure{{margin:0;background:white;border:1px solid var(--line);border-radius:12px;padding:10px;box-shadow:0 3px 12px #0f172a0a}}figcaption{{font-weight:650;margin:2px 2px 8px}}img{{display:block;width:100%;aspect-ratio:4/3;object-fit:contain;background:#111827;border-radius:7px}}.legend{{display:flex;gap:12px;flex-wrap:wrap;margin-top:14px}}.swatch{{display:inline-flex;align-items:center;gap:5px;color:var(--muted)}}.dot{{width:11px;height:11px;border-radius:3px;display:inline-block}}@media(max-width:980px){{.grid{{grid-template-columns:repeat(2,minmax(240px,1fr))}}}}@media(max-width:620px){{main{{padding:14px}}header{{padding:15px}}.grid{{grid-template-columns:1fr}}}}
</style></head><body><header><h1>Callis Semantic U-Net v1 — independent test review</h1><div class="sub">57 RGB frames · 10 m held-out flight sequence · frame stepping, overlays and Road metrics</div><div class="controls"><button id="prev">← Previous</button><button id="next">Next →</button><input id="slider" type="range" min="1" max="57" value="1"><select id="select"></select><strong id="frame-label"></strong></div></header><main><div class="meta"><span id="stamp"></span><span id="road-scores"></span><span>Callis IDs: Road 1 · Building 2 · Vegetation 3 · Sidewalk 5 · Terrain 6 · Vehicle 7 · Other 8</span></div><section class="grid">
<figure><figcaption>Recorded RGB</figcaption><img id="rgb"></figure><figure><figcaption>Ground truth</figcaption><img id="gt"></figure><figure><figcaption>SegFormer-B0</figcaption><img id="sf"></figure><figure><figcaption>Semantic U-Net v1</figcaption><img id="v1"></figure>{scratch_card}<figure><figcaption>U-Net v1 overlay</figcaption><img id="overlay"></figure><figure><figcaption>U-Net v0 Road mask</figcaption><img id="v0"></figure><figure><figcaption>Road error map · U-Net v1</figcaption><img id="error"></figure></section><div class="legend"><span class="swatch"><i class="dot" style="background:#3B82F6"></i>Road</span><span class="swatch"><i class="dot" style="background:#E9A23B"></i>Building</span><span class="swatch"><i class="dot" style="background:#16865D"></i>Vegetation</span><span class="swatch"><i class="dot" style="background:#A78BFA"></i>Sidewalk</span><span class="swatch"><i class="dot" style="background:#A48365"></i>Terrain</span><span class="swatch"><i class="dot" style="background:#EF6461"></i>Vehicle</span><span class="swatch"><i class="dot" style="background:#CBD5E1"></i>Other</span><span class="swatch">Errors: green correct · yellow missed · red false alarm</span></div></main>
<script>const frames={payload};const slider=document.querySelector('#slider'),sel=document.querySelector('#select');frames.forEach((f,i)=>{{const o=document.createElement('option');o.value=i;o.textContent=`Frame ${{f.index}}`;sel.appendChild(o)}});function show(i){{i=Math.max(0,Math.min(frames.length-1,i));const f=frames[i];slider.value=i+1;sel.value=i;document.querySelector('#frame-label').textContent=`Frame ${{f.index}} / ${{frames.length}}`;document.querySelector('#stamp').textContent=`RGB stamp ${{f.stamp_ns}} ns`;document.querySelector('#road-scores').textContent=`Road IoU — v0 ${{Number(f.v0_road_iou).toFixed(3)}} · SegFormer ${{Number(f.sf_road_iou).toFixed(3)}} · v1 ${{Number(f.v1_road_iou).toFixed(3)}}{scratch_score}`;for(const k of ['rgb','gt','sf','v1','scratch','overlay','v0','error']){{const el=document.getElementById(k);if(el)el.src=f[k]}}}}slider.oninput=()=>show(Number(slider.value)-1);sel.onchange=()=>show(Number(sel.value));document.querySelector('#prev').onclick=()=>show(Number(slider.value)-2);document.querySelector('#next').onclick=()=>show(Number(slider.value));document.onkeydown=e=>{{if(e.key==='ArrowLeft')show(Number(slider.value)-2);if(e.key==='ArrowRight')show(Number(slider.value))}};show(0)</script></body></html>'''
    (out / "sequence_browser.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--unet-predictions", type=Path, required=True)
    parser.add_argument("--scratch-predictions", type=Path,
                        help="optional random-initialization control predictions")
    parser.add_argument("--training-summary", type=Path, required=True)
    parser.add_argument("--epoch-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)
    split = json.loads(args.split_manifest.read_text())
    classes = json.loads(args.classes.read_text())["classes"]
    metrics, training, epoch_rows = read_metrics(args)
    setup_style()
    save_comparison(args, split, classes, args.output)
    save_error_maps(args, split, classes, args.output)
    save_metric_figures(metrics, epoch_rows, classes, args.output, bool(args.scratch_predictions))
    write_browser(args, split, metrics, args.output)
    print(json.dumps({"output": str(args.output.resolve()), "comparison_frames": [1, 8, 15, 22, 30, 37, 45, 52, 57],
                      "browser_frames": len(split["splits"]["test"]),
                      "best_epoch": training["best_epoch"], "test_miou": metrics["models"]["unet_v1"]["mean_iou_supported_classes"]}, indent=2))


if __name__ == "__main__":
    main()
