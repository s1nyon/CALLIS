#!/usr/bin/env python3
"""Scan artifacts/sitl/ and generate a dual-track experiment ledger (artifacts/INDEX.md).

Supports both:
- Structured profile directories: artifacts/sitl/high_alt/<run_id>/ and artifacts/sitl/low_alt/<run_id>/
- Legacy flat directories directly under artifacts/sitl/<run_id>/ (auto-classified by naming convention)
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
SITL_DIR = REPO_ROOT / "artifacts" / "sitl"
DEFAULT_OUTPUT = REPO_ROOT / "artifacts" / "INDEX.md"


def classify_legacy_run(name: str) -> str:
    lower = name.lower()
    if lower.startswith(("stage_h", "m400", "high_alt", "western_valley", "corridor")):
        return "high_alt"
    return "low_alt"


def infer_date(name: str, path: Path) -> str:
    match = re.search(r"(20\d{2})(\d{2})(\d{2})", name)
    if match:
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")


def find_report(run_dir: Path) -> Optional[Path]:
    for candidate in ("REPORT.md", "report.md", "SUMMARY.md", "summary.md", "README.md"):
        p = run_dir / candidate
        if p.is_file():
            return p
    md_files = sorted(run_dir.glob("*.md"))
    return md_files[0] if md_files else None


def load_run_record(profile: str, run_dir: Path, layout: str) -> dict:
    manifest_path = run_dir / "run_manifest.json"
    manifest: Dict[str, object] = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    run_id = str(manifest.get("run_id") or run_dir.name)
    date_str = str(manifest.get("date") or infer_date(run_dir.name, run_dir))
    world = str(manifest.get("world") or "—")
    summary = str(manifest.get("summary") or "—")
    metrics = manifest.get("metrics") if isinstance(manifest.get("metrics"), dict) else {}
    metrics_str = ", ".join(f"{k}={v}" for k, v in list(metrics.items())[:4]) if metrics else "—"

    report_rel = manifest.get("report")
    if isinstance(report_rel, str) and (run_dir / report_rel).is_file():
        report_path: Optional[Path] = run_dir / report_rel
    else:
        report_path = find_report(run_dir)

    img_count = sum(1 for ext in ("*.png", "*.jpg", "*.jpeg") for _ in run_dir.rglob(ext))
    bag_count = sum(1 for _ in run_dir.glob("*.bag"))

    return {
        "profile": str(manifest.get("profile") or profile),
        "run_id": run_id,
        "date": date_str,
        "layout": layout,
        "rel_dir": run_dir.relative_to(REPO_ROOT).as_posix(),
        "world": world,
        "summary": summary,
        "metrics": metrics_str,
        "report": report_path.relative_to(REPO_ROOT).as_posix() if report_path else None,
        "img_count": img_count,
        "bag_count": bag_count,
        "has_manifest": manifest_path.is_file(),
    }


def scan_runs(sitl_dir: Path) -> Tuple[List[dict], List[dict]]:
    high_alt: List[dict] = []
    low_alt: List[dict] = []
    if not sitl_dir.is_dir():
        return high_alt, low_alt

    for entry in sorted(sitl_dir.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        if entry.name in {"high_alt", "low_alt"}:
            bucket = high_alt if entry.name == "high_alt" else low_alt
            for sub in sorted(entry.iterdir()):
                if sub.is_dir() and not sub.name.startswith("."):
                    bucket.append(load_run_record(entry.name, sub, layout="structured"))
        else:
            profile = classify_legacy_run(entry.name)
            bucket = high_alt if profile == "high_alt" else low_alt
            bucket.append(load_run_record(profile, entry, layout="legacy"))

    high_alt.sort(key=lambda r: (r["date"], r["run_id"]), reverse=True)
    low_alt.sort(key=lambda r: (r["date"], r["run_id"]), reverse=True)
    return high_alt, low_alt


def render_table(rows: List[dict]) -> str:
    if not rows:
        return "_暂无实验记录。_\n"
    lines = [
        "| 日期 | Run ID | 归档类型 | 关键指标 / 摘要 | 报告 | 图片/Bag |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        info = r["metrics"] if r["metrics"] != "—" else r["summary"]
        report_cell = f"[报告](../{r['report']})" if r["report"] else "—"
        tag = "标准" if r["has_manifest"] else ("分域" if r["layout"] == "structured" else "历史")
        lines.append(
            f"| {r['date']} | `{r['run_id']}` | {tag} | {info} | {report_cell} | {r['img_count']} img / {r['bag_count']} bag |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sitl-dir", type=Path, default=SITL_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    high_alt, low_alt = scan_runs(args.sitl_dir)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    content = (
        "# Callis 仿真实验汇总台账\n\n"
        f"> 自动生成时间：{now_str} ｜ 扫描目录：`{args.sitl_dir.relative_to(REPO_ROOT).as_posix()}`  \n"
        f"> 统计：`high_alt` **{len(high_alt)}** 项 ｜ `low_alt` **{len(low_alt)}** 项\n\n"
        "新实验请写入 `artifacts/sitl/{high_alt,low_alt}/<run_id>/` 并附 `run_manifest.json`；历史平铺目录保留原位自动归类。\n\n"
        "## 1. `high-alt` 高空测绘实验（真实项目）\n\n"
        + render_table(high_alt)
        + "\n## 2. `low-alt` 低空协同实验（大创比赛）\n\n"
        + render_table(low_alt)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8")
    print(f"[OK] Wrote {args.output} (high_alt={len(high_alt)}, low_alt={len(low_alt)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
