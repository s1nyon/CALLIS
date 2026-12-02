#!/usr/bin/env python3
"""Score predictions against Callis review masks and render the error gallery.

Pass --candidate TITLE DIRECTORY for each optional set of 0/1 grayscale masks,
named by review frame, e.g. 25m_188.png, at the original image resolution.
"""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


# Center first, then one point inside each visible branch. Coordinates are
# defined from the source RGB and reference overlay, prior to scoring.
DEFAULT_EXPERIMENT = (Path(__file__).resolve().parents[4]
                      / "artifacts/sitl/callis_small_city_rgb_survey_20261123_011921")

JUNCTIONS = {
    '18m_010': [(290,240),(230,47),(286,432),(49,277),(576,220)],
    '25m_010': [(286,238),(255,55),(323,423),(48,286),(569,215)],
    '18m_023': [(314,251),(54,250),(580,208),(311,423)],
    '25m_023': [(320,260),(54,275),(585,208),(331,421)],
    '18m_038': [(300,244),(310,52),(300,438),(52,245),(600,244)],
    '25m_038': [(337,246),(341,53),(335,402),(53,242),(571,249)],
    '25m_188': [(300,244),(114,79),(522,63),(81,398),(556,392)],
    '25m_228': [(306,260),(120,145),(489,108),(153,409),(548,392)],
}


def read_mask(path):
    with Image.open(path) as image:
        return np.array(image)


def component_ids(labels, point):
    x, y = point
    radius = 12
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)).astype(bool)
    ids, counts = np.unique(
        labels[y-radius:y+radius+1, x-radius:x+radius+1][disk],
        return_counts=True,
    )
    return set(ids[(ids != 0) & (counts >= 16)])


def connected_branches(mask, points):
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    center, *branches = [component_ids(labels, point) for point in points]
    return [bool(center & branch) for branch in branches]


def ratio(x, y):
    return x / y if y else None


def metrics(tp, fp, fn):
    return {
        'iou': ratio(tp, tp+fp+fn),
        'precision': ratio(tp, tp+fp),
        'recall': ratio(tp, tp+fn),
    }


def render(rgb, tp, fp, fn, ignored, points, links, out):
    picture = rgb.copy()
    for area, color, alpha in [
        (tp, (24,221,128), 0.36),
        (fp, (255,82,73), 0.70),
        (fn, (79,149,255), 0.65),
        (ignored, (245,190,66), 0.55),
    ]:
        picture[area] = (rgb[area]*(1-alpha) + np.array(color)*alpha).astype(np.uint8)
    for pos, linked in zip(points[1:], links):
        color = (245,245,245) if linked else (241,119,255)
        cv2.circle(picture, pos, 12, color, 2)
    if points:
        cv2.circle(picture, points[0], 12, (245,245,245), 2)
    Image.fromarray(picture).save(out, quality=93)


def values(title, rows):
    totals = {key:sum(r[key] for r in rows) for key in ['tp','fp','fn','links_ok','links_total']}
    return {
        'model': title,
        'frames': len(rows),
        **metrics(*(totals[key] for key in ['tp','fp','fn'])),
        'mean_frame_iou': float(np.mean([r['iou'] for r in rows])),
        'junction_links_ok': totals['links_ok'],
        'junction_links_total': totals['links_total'],
    }


def format_percent(value):
    return '—' if value is None else f'{value:.2%}'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument('--output', type=Path, default=DEFAULT_EXPERIMENT / "road_model_eval")
    parser.add_argument('--candidate', action='append', nargs=2, default=[], metavar=('TITLE','MASK_DIR'))
    args = parser.parse_args()
    review = args.experiment/'road_label_review'
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    reference = json.loads((review/'manifest.json').read_text())
    models = [('Cityscapes B0', None)] + [(title, Path(path)) for title, path in args.candidate]
    rows, cards, summaries = [], {}, []
    for model_id, (title, candidate) in enumerate(models):
        gallery = output / f'errors_{model_id}'
        gallery.mkdir(exist_ok=True)
        model_rows = []
        for record in reference['frames']:
            frame = record['frame']
            altitude, number = frame.split('_')
            mask_file = review/record['mask']
            rgb_file = review/record['rgb']
            if digest(mask_file) != record['mask_sha256'] or digest(rgb_file) != record['rgb_sha256']:
                raise ValueError(f'Review input hash mismatch on {frame}')
            labels = read_mask(mask_file)
            source = (args.experiment/'segformer'/altitude/'masks'/f'{number}.png'
                      if candidate is None else candidate/f'{frame}.png')
            raw = read_mask(source)
            classes = range(19) if candidate is None else (0,1)
            if raw.shape != labels.shape or not np.isin(raw, classes).all():
                raise ValueError(f'Unexpected shape or class ID at {source}')
            predicted = raw == (0 if candidate is None else 1)
            road = labels == 1
            ignored = labels == 255
            tp = predicted & road
            fp = predicted & (labels == 0)
            fn = ~predicted & road
            counts = {key: int(mask.sum()) for key, mask in [('tp',tp),('fp',fp),('fn',fn)]}
            points = JUNCTIONS.get(frame)
            links = []
            if points:
                # Keep prediction paths in the reference road or ignored area
                # so a false-positive sidewalk cannot join separated branches.
                if not all(connected_branches(road | ignored, points)):
                    raise ValueError(f'Unconnected reference junction at {frame}')
                links = connected_branches(predicted & (road | ignored), points)
            stats = metrics(*(counts[key] for key in ['tp','fp','fn']))
            row = dict(model=title, frame=frame, altitude=altitude, pair_id=record['pair_id'],
                       **counts, **stats,
                       links_ok=sum(links), links_total=len(links), links_by_anchor=links,
                       prediction_sha256=digest(source), reference_sha256=digest(mask_file))
            model_rows.append(row)
            name = f'{frame}.jpg'
            with Image.open(rgb_file) as rgb_image:
                rgb = np.array(rgb_image.convert('RGB'))
            render(rgb, tp, fp, fn, ignored, points or [], links, gallery/name)
            cards.setdefault(frame, []).append(
                f'<article><h3>{html.escape(title)} · {frame} · IoU {format_percent(stats["iou"])}'
                + (f' · 路口通道 {sum(links)}/{len(links)}' if links else '')
                + f'</h3><img loading="lazy" src="{gallery.name}/{name}" alt="{frame} 误差图"></article>'
            )
        rows.extend(model_rows)
        for group in ('all','18m','25m','paired_18m','paired_25m'):
            selected = [row for row in model_rows if group == 'all' or row['altitude'] == group or (
                group.startswith('paired_') and row['altitude'] == group[7:]
                and row['pair_id'] is not None)]
            summaries.append(dict(group=group, **values(title, selected)))
    with (output/'per_frame.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output/'summary.json').write_text(json.dumps(dict(
        annotation_manifest_sha256=digest(review/'manifest.json'), aggregates=summaries,
        junction_anchors_px=JUNCTIONS), indent=2) + '\n')
    table = ''.join(
        f'<tr><td>{html.escape(s["model"])}</td><td>{s["group"]}</td><td>{s["frames"]}</td>'
        f'<td>{format_percent(s["iou"])}</td><td>{format_percent(s["mean_frame_iou"])}</td>'
        f'<td>{format_percent(s["precision"])}</td><td>{format_percent(s["recall"])}</td>'
        f'<td>{s["junction_links_ok"]}/{s["junction_links_total"]}</td></tr>'
        for s in summaries
    )
    comparisons = '\n'.join(
        f'<section><h2>{frame}</h2><div class="grid">{"".join(frame_cards)}</div></section>'
        for frame, frame_cards in cards.items()
    )
    (output/'index.html').write_text("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Callis 道路模型评测</title>
<style>body{max-width:1250px;margin:auto;padding:24px;font:16px/1.55 system-ui;color:#e5edf1;background:#0d1419}
th,td{text-align:left;padding:7px 12px;border-bottom:1px solid #3b4850}h3{font-size:16px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px}
img{width:100%;display:block;border-radius:4px}a{color:#b5deff}</style>
<h1>Callis 下视道路分割评测</h1>
<p>基于已核对的 12 张 Gazebo 掩膜。总体 IoU 使用汇总像素计数。高度组的场景构成不同。</p>
<table><tr><th>模型</th><th>分组</th><th>帧数</th><th>道路 IoU</th><th>逐帧平均 IoU</th><th>精确率</th><th>召回率</th><th>路口通道</th></tr>"""
        + table + """</table><p><a href="per_frame.csv">逐帧数据</a> · <a href="summary.json">汇总与路口探针</a></p>
<p>绿色为重叠，红色为误检，蓝色为漏检，黄色为忽略。圆圈为路口探针，紫圈表示对应通道未接到路口中心。通道检查允许经过被预测为道路的忽略像素。</p>"""
        + comparisons + '</html>', encoding='utf-8')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
