#!/usr/bin/env python3
"""Export a clean, audited deliverable package for Callis (high_alt or low_alt).

Enforces declarative include/exclude rules and hard anti-leak forbidden_patterns
defined in config/deliverables/<profile>.yaml, and generates DELIVERY_MANIFEST.json
with SHA-256 checksums for every exported file.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fnmatch
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from typing import Dict, List, Sequence, Tuple

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DELIVERABLE_CONFIG_DIR = REPO_ROOT / "config" / "deliverables"


def normalize_profile(name: str) -> str:
    canonical = name.strip().lower().replace("-", "_")
    if canonical not in {"high_alt", "low_alt"}:
        raise ValueError(f"unsupported profile {name!r}; expected high_alt or low_alt")
    return canonical


def git_short_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def git_is_dirty() -> bool:
    """Return True when the working tree has uncommitted changes.

    Missing git, a non-repository checkout, or any subprocess failure is treated
    as "not dirty" so exports remain usable in source tarballs / CI sandboxes.
    """
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return bool(out.strip())
    except Exception:
        return False


def matches_any(rel_posix: str, patterns: Sequence[str]) -> str | None:
    for pattern in patterns:
        if fnmatch.fnmatch(rel_posix, pattern):
            return pattern
        if pattern.startswith("**/") and fnmatch.fnmatch(rel_posix, pattern[3:]):
            return pattern
        if pattern.endswith("/**"):
            prefix = pattern[:-3]
            if rel_posix == prefix or rel_posix.startswith(prefix + "/"):
                return pattern
    return None


def collect_files(
    include_paths: Sequence[str],
    exclude_globs: Sequence[str],
) -> Tuple[List[Path], List[str]]:
    selected: Dict[str, Path] = {}
    missing: List[str] = []

    for raw in include_paths:
        target = REPO_ROOT / raw
        if not target.exists() and not target.is_symlink():
            missing.append(raw)
            continue
        if target.is_file() or target.is_symlink():
            rel = target.relative_to(REPO_ROOT).as_posix()
            if not matches_any(rel, exclude_globs):
                selected[rel] = target
            continue
        for item in sorted(target.rglob("*")):
            if item.is_dir() and not item.is_symlink():
                continue
            rel = item.relative_to(REPO_ROOT).as_posix()
            if matches_any(rel, exclude_globs):
                continue
            selected[rel] = item

    ordered = [selected[k] for k in sorted(selected)]
    return ordered, missing


def audit_forbidden(files: Sequence[Path], forbidden_patterns: Sequence[str]) -> List[Tuple[str, str]]:
    violations: List[Tuple[str, str]] = []
    for path in files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        hit = matches_any(rel, forbidden_patterns)
        if hit is not None:
            violations.append((rel, hit))
    return violations


def sha256_file(path: Path) -> str:
    if path.is_symlink():
        return "symlink:" + str(path.readlink())
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(
    profile: str,
    description: str,
    files: Sequence[Path],
    forbidden_patterns: Sequence[str],
    compute_hashes: bool,
    git_dirty: bool = False,
) -> dict:
    entries = []
    total_bytes = 0
    for path in files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        size = 0 if path.is_symlink() else path.stat().st_size
        total_bytes += size
        entry = {"path": rel, "size_bytes": size}
        if compute_hashes:
            entry["sha256"] = sha256_file(path)
        entries.append(entry)

    return {
        "profile": profile,
        "description": description,
        "git_commit": git_short_commit(),
        "git_dirty": git_dirty,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "anti_leak_audit": {
            "passed": True,
            "forbidden_rules_checked": len(forbidden_patterns),
        },
        "files": entries,
    }


def export_to_dir(dest_dir: Path, files: Sequence[Path], manifest: dict) -> Path:
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for path in files:
        rel = path.relative_to(REPO_ROOT)
        out_path = dest_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink():
            out_path.symlink_to(path.readlink())
        else:
            shutil.copy2(path, out_path)
    (dest_dir / "DELIVERY_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return dest_dir


def export_to_tar(tar_path: Path, root_name: str, files: Sequence[Path], manifest: dict) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    with tarfile.open(tar_path, "w:gz") as tf:
        for path in files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            tf.add(path, arcname=f"{root_name}/{rel}", recursive=False)
        info = tarfile.TarInfo(name=f"{root_name}/DELIVERY_MANIFEST.json")
        info.size = len(manifest_bytes)
        info.mtime = int(datetime.now(timezone.utc).timestamp())
        tf.addfile(info, io.BytesIO(manifest_bytes))
    return tar_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="Deliverable profile: high_alt or low_alt")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "deliverables", help="Output directory")
    parser.add_argument("--format", choices=["tar.gz", "dir"], default="tar.gz", help="Export format")
    parser.add_argument("--dry-run", action="store_true", help="Audit and report without writing archive")
    parser.add_argument(
        "--strict-clean",
        action="store_true",
        help="Abort with exit code 2 when the working tree has uncommitted changes",
    )
    args = parser.parse_args()

    try:
        is_dirty = git_is_dirty()
        if args.strict_clean and is_dirty:
            print(
                "[FAIL] Working tree is dirty (uncommitted changes present); --strict-clean requires a clean tree.",
                file=sys.stderr,
            )
            return 2

        profile = normalize_profile(args.profile)
        config_path = DELIVERABLE_CONFIG_DIR / f"{profile}.yaml"
        if not config_path.is_file():
            raise FileNotFoundError(f"missing deliverable config: {config_path}")
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

        include_paths = cfg.get("include_paths", [])
        exclude_globs = cfg.get("exclude_globs", [])
        forbidden_patterns = cfg.get("forbidden_patterns", [])
        prefix = cfg.get("package_prefix", f"callis-{profile}-delivery")
        description = cfg.get("description", "")

        files, missing = collect_files(include_paths, exclude_globs)
        violations = audit_forbidden(files, forbidden_patterns)
        if violations:
            print(f"[FAIL] Anti-leak audit FAILED for profile={profile}:", file=sys.stderr)
            for rel, rule in violations:
                print(f"  - {rel} matched forbidden rule {rule!r}", file=sys.stderr)
            return 3

        manifest = build_manifest(
            profile=profile,
            description=description,
            files=files,
            forbidden_patterns=forbidden_patterns,
            compute_hashes=not args.dry_run,
            git_dirty=is_dirty,
        )

        date_tag = datetime.now().strftime("%Y%m%d")
        dirty_suffix = "-dirty" if is_dirty else ""
        bundle_name = f"{prefix}-{date_tag}-{manifest['git_commit']}{dirty_suffix}"
        size_mb = manifest["total_bytes"] / (1024.0 * 1024.0)

        print(f"[OK] Profile: {profile} ({description})")
        print(f"     Files: {manifest['file_count']} | Size: {size_mb:.2f} MiB | Anti-leak rules checked: {len(forbidden_patterns)}")
        if is_dirty:
            print("[WARN] Working tree is dirty (uncommitted changes present); bundle tagged -dirty.")
        if missing:
            print(f"     Note: {len(missing)} optional/missing include paths skipped: {', '.join(missing)}")

        if args.dry_run:
            print(f"     Dry-run only; target bundle would be: {args.output / (bundle_name + ('.tar.gz' if args.format == 'tar.gz' else ''))}")
            return 0

        if args.format == "dir":
            out = export_to_dir(args.output / bundle_name, files, manifest)
        else:
            out = export_to_tar(args.output / f"{bundle_name}.tar.gz", bundle_name, files, manifest)
        print(f"     Exported: {out}")
        return 0
    except Exception as error:
        print(f"export_deliverable.py: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
