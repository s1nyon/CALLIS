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


def load_optional_json(path: Path) -> dict:
    """Load an optional JSON sidecar; malformed/missing files are ignored."""
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def coerce_bool(value: object) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "yes", "y", "pass", "passed", "ok"}:
            return True
        if text in {"false", "0", "no", "n", "fail", "failed"}:
            return False
    return None


def lookup_manifest(manifest: dict, *keys: str) -> object:
    """Look up a field in manifest metrics first, then at manifest top level."""
    metrics = manifest.get("metrics")
    if isinstance(metrics, dict):
        for key in keys:
            if key in metrics and metrics[key] is not None:
                return metrics[key]
    for key in keys:
        if key in manifest and manifest[key] is not None:
            return manifest[key]
    return None


def normalize_localization(value: object) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if text in {"reg", "regression", "reg_localization", "lio_reg"}:
        return "reg"
    if text in {"gt", "gt_continuous", "ground_truth", "groundtruth", "truth", "continuous_gt"}:
        return "gt_continuous"
    return None


def series_last(series: object, key: str) -> object:
    """Read the last value of a telemetry series.

    Supports both ``{"key": [...]}`` (columnar) and ``[{...}, {...}]`` (row)
    representations used by different SITL loggers.
    """
    if isinstance(series, dict):
        value = series.get(key)
        if isinstance(value, list):
            return value[-1] if value else None
        return value
    if isinstance(series, list) and series:
        last = series[-1]
        if isinstance(last, dict):
            return last.get(key)
    return None


def has_continuous_correction_log(run_dir: Path) -> bool:
    for log_path in sorted(run_dir.glob("*.log")):
        if not log_path.is_file():
            continue
        try:
            with log_path.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if re.search(r"continuous_correction\s*=\s*True", line):
                        return True
        except OSError:
            continue
    return False


def safe_ratio(numerator: object, denominator: object) -> Optional[float]:
    try:
        num = float(numerator)
        den = float(denominator)
    except (TypeError, ValueError):
        return None
    if den <= 0:
        return None
    return num / den


def format_metric_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def build_metrics_text(
    metrics: dict,
    summary: str,
    arrived: Optional[bool],
    loc_xy_rmse_m: object,
    reg_reject_ratio: object,
) -> str:
    # Canonical honesty fields are always rendered explicitly below, so drop
    # them from the generic prefix to avoid duplicate entries.
    hidden = {"arrived", "loc_xy_rmse_m", "loc_xy_rmse", "reg_reject_ratio"}
    parts = [f"{k}={v}" for k, v in list(metrics.items()) if k not in hidden][:4]
    if arrived is not None:
        parts.append(f"arrived={'true' if arrived else 'false'}")
    if loc_xy_rmse_m is not None:
        parts.append(f"loc_xy_rmse_m={format_metric_value(loc_xy_rmse_m)}")
    if reg_reject_ratio is not None:
        parts.append(f"reg_reject_ratio={format_metric_value(reg_reject_ratio)}")
    if not parts:
        return summary
    return ", ".join(parts)


def load_run_record(profile: str, run_dir: Path, layout: str) -> dict:
    manifest_path = run_dir / "run_manifest.json"
    manifest: Dict[str, object] = {}
    manifest_ok = False
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                manifest = loaded
                manifest_ok = True
        except Exception:
            manifest = {}

    metrics = manifest.get("metrics") if isinstance(manifest.get("metrics"), dict) else {}

    run_id = str(manifest.get("run_id") or run_dir.name)
    date_str = str(manifest.get("date") or infer_date(run_dir.name, run_dir))
    world = str(manifest.get("world") or "—")
    summary = str(manifest.get("summary") or "—")

    # Optional sidecars: cross-check nav outcome and localization provenance.
    ugv_nav = load_optional_json(run_dir / "ugv_nav_summary.json")
    ugv_loc = ugv_nav.get("localization") if isinstance(ugv_nav.get("localization"), dict) else {}
    telemetry = load_optional_json(run_dir / "sitl_telemetry.json")
    loc_series = telemetry.get("loc_series")

    arrived: Optional[bool] = None
    ugv_status = ugv_nav.get("status")
    if isinstance(ugv_status, dict) and "arrived" in ugv_status:
        arrived = coerce_bool(ugv_status.get("arrived"))
    if arrived is None:
        arrived = coerce_bool(lookup_manifest(manifest, "arrived", "ugv_arrived", "success"))
    if arrived is None:
        p1 = coerce_bool(lookup_manifest(manifest, "phase1_arrived"))
        p2 = coerce_bool(lookup_manifest(manifest, "phase2_arrived"))
        if p1 is not None or p2 is not None:
            arrived = (p1 is not False) and (p2 is not False)
    if arrived is None:
        st = lookup_manifest(manifest, "ugv_state", "state")
        if isinstance(st, str) and st.strip():
            arrived = st.strip().upper() == "ARRIVED"

    manifest_localization = lookup_manifest(manifest, "ugv_localization", "localization")
    if loc_series:
        # A registration localization series is authoritative evidence.
        ugv_localization = "reg"
    else:
        ugv_localization = normalize_localization(
            manifest_localization or ugv_loc.get("localization_mode")
        )
        if ugv_localization is None and has_continuous_correction_log(run_dir):
            ugv_localization = "gt_continuous"

    loc_xy_rmse_m = lookup_manifest(manifest, "loc_xy_rmse_m", "loc_xy_rmse")
    if loc_xy_rmse_m is None and loc_series:
        loc_xy_rmse_m = series_last(loc_series, "locked_xy_rmse_m")
    if loc_xy_rmse_m is None and ugv_loc.get("locked_xy_rmse_m") is not None:
        loc_xy_rmse_m = ugv_loc.get("locked_xy_rmse_m")

    reg_reject_ratio = lookup_manifest(manifest, "reg_reject_ratio")
    if reg_reject_ratio is None and loc_series:
        reg_reject_ratio = series_last(loc_series, "reg_reject_ratio")
        if reg_reject_ratio is None:
            reg_reject_ratio = safe_ratio(
                series_last(loc_series, "reg_rejected"),
                series_last(loc_series, "reg_attempts"),
            )
    if reg_reject_ratio is None and ugv_loc.get("reg_reject_ratio") is not None:
        reg_reject_ratio = ugv_loc.get("reg_reject_ratio")
    if reg_reject_ratio is None:
        reg_reject_ratio = safe_ratio(
            lookup_manifest(manifest, "reg_rejected"),
            lookup_manifest(manifest, "reg_attempts"),
        )

    git_dirty = coerce_bool(lookup_manifest(manifest, "git_dirty")) is True

    metrics_str = build_metrics_text(
        metrics,
        summary,
        arrived,
        loc_xy_rmse_m,
        reg_reject_ratio,
    )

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
        "metrics_raw": metrics,
        "arrived": arrived,
        "ugv_localization": ugv_localization,
        "loc_xy_rmse_m": loc_xy_rmse_m,
        "reg_reject_ratio": reg_reject_ratio,
        "git_dirty": git_dirty,
        "report": report_path.relative_to(REPO_ROOT).as_posix() if report_path else None,
        "img_count": img_count,
        "bag_count": bag_count,
        "has_manifest": manifest_path.is_file(),
        "manifest_ok": manifest_ok,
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


def render_status_cell(row: dict) -> str:
    """Render explicit honesty badges for arrival, localization, and dirtiness."""
    has_manifest = bool(row.get("has_manifest"))
    manifest_ok = bool(row.get("manifest_ok", has_manifest))
    tags: List[str] = []
    if not has_manifest or not manifest_ok:
        tags.append("NO_MANIFEST")
    if row.get("arrived") is True:
        tags.append("PASS")
    elif row.get("arrived") is False:
        tags.append("FAIL(未到达)")
    elif not tags:
        tags.append("—")

    localization = row.get("ugv_localization")
    if localization == "reg":
        tags.append("reg")
    elif localization == "gt_continuous":
        tags.append("gt(真值)")
    if row.get("git_dirty") is True:
        tags.append("DIRTY")
    return " / ".join(tags)


def render_table(rows: List[dict]) -> str:
    if not rows:
        return "_暂无实验记录。_\n"
    lines = [
        "| 日期 | Run ID | 状态 / 定位 | 归档类型 | 关键指标 / 摘要 | 报告 | 图片/Bag |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        info = r.get("metrics") or r.get("summary") or "—"
        report_cell = f"[报告](../{r['report']})" if r.get("report") else "—"
        tag = "标准" if r.get("has_manifest") else ("分域" if r.get("layout") == "structured" else "历史")
        lines.append(
            f"| {r.get('date', '—')} | `{r.get('run_id', '—')}` | {render_status_cell(r)} | {tag} | {info} | {report_cell} | {r.get('img_count', 0)} img / {r.get('bag_count', 0)} bag |"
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
