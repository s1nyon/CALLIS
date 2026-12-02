#!/usr/bin/env python3
"""Shared headless helpers for Callis offline geometry and semantic rendering.

This module is the single entry point for the class palette, camera presets,
PLY/NPZ parsing, trajectory parsing, deterministic sampling and figure styling.
It intentionally does not import ROS and is safe to run on the host or in CI.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "visualization/config/visualization.yaml"
DEFAULT_CLASSES = (
    REPO_ROOT
    / "catkin_ws/src/callis_road_segmentation/config/semantic_classes_v1.json"
)

DEFAULT_RENDER = {
    "background": "#171d24",
    "foreground": "#e6edf3",
    "trajectory_color": "#f2f4f8",
    "trajectory_colors": ["#f2f4f8", "#329BFF", "#4DCCEB", "#F4A261", "#A78BFA"],
    "truth_color": "#E9C46A",
    "dpi": 190,
    "seed": 42,
    "sample_limit_3d": 120000,
    "sample_limit_topdown": 0,
    "z_range": [-0.5, 33.0],
    "camera_presets": {
        "oblique": {"elev": 28.0, "azim": -58.0},
        "corridor": {"elev": 31.0, "azim": -60.0},
        "topdown": {"elev": 90.0, "azim": -90.0},
    },
    "figure": {
        "oblique": [13.0, 9.0],
        "topdown": [15.0, 9.0],
        "comparison": [16.0, 12.0],
    },
}


def deep_merge(base: Mapping, override: Mapping | None) -> dict:
    """Recursively merge ``override`` into ``base`` without mutating either."""
    result = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else path.resolve()


def _config_path(value: str | Path, base: Path = REPO_ROOT) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    text = color.strip().lstrip("#")
    if len(text) != 6:
        raise ValueError(f"Expected #RRGGBB color, got {color!r}")
    return tuple(int(text[index : index + 2], 16) for index in (0, 2, 4))


def hex_to_rgb_float(color: str) -> np.ndarray:
    return np.asarray(hex_to_rgb(color), dtype=np.float64) / 255.0


def load_classes(path: str | Path = DEFAULT_CLASSES) -> tuple[list[dict], int]:
    """Load stable class definitions from semantic_classes_v1.json."""
    path = _path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("classes")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: no classes list")
    classes: list[dict] = []
    seen: set[int] = set()
    for row in rows:
        cid = int(row["id"])
        if cid in seen:
            raise ValueError(f"{path}: duplicate class id {cid}")
        seen.add(cid)
        color = str(row["color"])
        hex_to_rgb(color)  # validate early
        classes.append(
            {
                "id": cid,
                "name": str(row.get("name_en") or row.get("key") or cid),
                "color": color if color.startswith("#") else f"#{color}",
                "trainable": bool(row.get("trainable")),
            }
        )
    ignore_id = int(data.get("ignore_id", 255))
    return classes, ignore_id


def validate_palette(raw: Mapping, palette: Mapping[int, str], ignore_id: int) -> None:
    """Require the YAML semantic scheme to match the JSON class palette exactly."""
    schemes = raw.get("semantic_schemes")
    if not isinstance(schemes, Mapping):
        raise ValueError("visualization.yaml has no semantic_schemes mapping")
    scheme = schemes.get("callis_semantic_classes_v1")
    if not isinstance(scheme, Mapping):
        raise ValueError(
            "visualization.yaml has no semantic_schemes.callis_semantic_classes_v1"
        )
    for cid, color in palette.items():
        key = str(int(cid))
        if key not in scheme:
            raise ValueError(f"visualization.yaml is missing class id {key}")
        entry = scheme[key]
        if not isinstance(entry, Mapping) or "rgb" not in entry:
            raise ValueError(f"visualization.yaml class {key} has no rgb")
        got = tuple(int(value) for value in entry["rgb"])
        want = hex_to_rgb(color)
        if got != want:
            raise ValueError(
                f"Palette mismatch for class {key}: yaml={got}, json={want}"
            )
    if str(int(ignore_id)) not in scheme:
        raise ValueError(f"visualization.yaml is missing ignore id {ignore_id}")


def load_context(
    config_path: str | Path | None = None,
    classes_path: str | Path | None = None,
) -> dict:
    """Load YAML render settings, the canonical class palette and validate both."""
    config_path = _path(config_path or DEFAULT_CONFIG)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{config_path}: top-level YAML must be a mapping")
    render = deep_merge(DEFAULT_RENDER, raw.get("render") or {})
    if classes_path is None:
        configured = render.get("class_config")
        classes_path = _config_path(configured) if configured else DEFAULT_CLASSES
    classes_path = _path(classes_path)
    classes, ignore_id = load_classes(classes_path)
    palette = {int(row["id"]): row["color"] for row in classes}
    names = {int(row["id"]): row["name"] for row in classes}
    palette.setdefault(ignore_id, "#414852")
    names.setdefault(ignore_id, "Ignore")
    validate_palette(raw, palette, ignore_id)
    return {
        "raw": raw,
        "render": render,
        "classes": classes,
        "class_config": classes_path,
        "config_path": config_path,
        "palette": palette,
        "names": names,
        "ignore_id": ignore_id,
    }


def camera_preset(context: Mapping, name: str) -> tuple[float, float]:
    presets = context["render"].get("camera_presets", {})
    value = presets.get(name) or DEFAULT_RENDER["camera_presets"][name]
    if isinstance(value, Mapping):
        return float(value["elev"]), float(value["azim"])
    return float(value[0]), float(value[1])


def figure_size(context: Mapping, key: str, fallback: Sequence[float]) -> tuple[float, float]:
    figures = context["render"].get("figure", {})
    value = figures.get(key, fallback)
    return float(value[0]), float(value[1])


def seed_value(context: Mapping) -> int:
    return int(context["render"].get("seed", 42))


def sample_indices(count: int, limit: int | None, seed: int) -> np.ndarray:
    """Return a deterministic, sorted sample of indices; 0/None means all."""
    if count <= 0:
        return np.empty(0, dtype=np.int64)
    if not limit or int(limit) <= 0 or int(limit) >= count:
        return np.arange(count, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(count, int(limit), replace=False)).astype(np.int64)


def read_ply(path: str | Path) -> dict[str, np.ndarray]:
    """Read vertex properties from an ASCII PLY file (the Callis export format)."""
    path = _path(path)
    with path.open("r", encoding="ascii") as stream:
        if stream.readline().strip() != "ply":
            raise ValueError(f"{path}: not a PLY file")
        fmt = stream.readline().strip()
        if fmt != "format ascii 1.0":
            raise ValueError(f"{path}: only ASCII PLY is supported, got {fmt!r}")
        properties: list[str] = []
        vertex_count: int | None = None
        in_vertex = False
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"{path}: missing end_header")
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "element":
                in_vertex = len(parts) >= 3 and parts[1] == "vertex"
                if in_vertex:
                    vertex_count = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                if len(parts) < 3 or parts[1] == "list":
                    raise ValueError(f"{path}: only scalar vertex properties are supported")
                properties.append(parts[2])
            elif parts[0] == "end_header":
                break
        if vertex_count is None or vertex_count < 0 or not properties:
            raise ValueError(f"{path}: PLY header has no vertex properties")
        if vertex_count == 0:
            return {name: np.empty(0, dtype=np.float64) for name in properties}
        data = np.loadtxt(stream, max_rows=vertex_count, ndmin=2)
    if data.shape != (vertex_count, len(properties)):
        raise ValueError(
            f"{path}: expected {(vertex_count, len(properties))}, got {data.shape}"
        )
    return {name: data[:, index] for index, name in enumerate(properties)}


def _filter_finite(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    finite = np.isfinite(data["xyz"]).all(axis=1)
    if finite.all():
        return data
    data = dict(data)
    for key, value in data.items():
        if isinstance(value, np.ndarray) and value.ndim >= 1 and len(value) == len(finite):
            data[key] = value[finite]
    if not len(data["xyz"]):
        raise ValueError("No finite map points")
    return data


def read_semantic(path: str | Path) -> dict[str, np.ndarray]:
    """Read semantic map geometry and stable labels from NPZ or ASCII PLY."""
    path = _path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "xyz" not in archive or "label" not in archive:
                raise ValueError(f"{path}: NPZ requires xyz and label")
            xyz = np.asarray(archive["xyz"], dtype=np.float64)
            labels = np.asarray(archive["label"], dtype=np.uint8)
            confidence = (
                np.asarray(archive["confidence"], dtype=np.float32)
                if "confidence" in archive
                else np.zeros(len(labels), dtype=np.float32)
            )
            observations = (
                np.asarray(archive["observation_count"], dtype=np.uint32)
                if "observation_count" in archive
                else np.zeros(len(labels), dtype=np.uint32)
            )
    elif path.suffix.lower() == ".ply":
        vertices = read_ply(path)
        for name in ("x", "y", "z", "label"):
            if name not in vertices:
                raise ValueError(f"{path}: PLY requires {name}")
        xyz = np.column_stack((vertices["x"], vertices["y"], vertices["z"]))
        labels = np.asarray(vertices["label"], dtype=np.uint8)
        confidence = (
            np.asarray(vertices["confidence"], dtype=np.float32)
            if "confidence" in vertices
            else np.zeros(len(labels), dtype=np.float32)
        )
        observations = (
            np.asarray(vertices["observation_count"], dtype=np.uint32)
            if "observation_count" in vertices
            else np.zeros(len(labels), dtype=np.uint32)
        )
    else:
        raise ValueError(f"{path}: expected .npz or .ply")
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"{path}: xyz must be Nx3")
    if len(labels) != len(xyz) or len(confidence) != len(xyz) or len(observations) != len(xyz):
        raise ValueError(f"{path}: xyz/label/confidence/observation_count lengths differ")
    return _filter_finite(
        {
            "xyz": xyz,
            "label": labels,
            "confidence": confidence,
            "observation_count": observations,
        }
    )


def read_geometry(path: str | Path) -> dict[str, np.ndarray]:
    """Read xyz and optional intensity from a geometry NPZ or ASCII PLY."""
    path = _path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "xyz" not in archive:
                raise ValueError(f"{path}: NPZ requires xyz")
            xyz = np.asarray(archive["xyz"], dtype=np.float64)
            intensity = (
                np.asarray(archive["intensity"], dtype=np.float32)
                if "intensity" in archive
                else np.zeros(len(xyz), dtype=np.float32)
            )
    elif path.suffix.lower() == ".ply":
        vertices = read_ply(path)
        for name in ("x", "y", "z"):
            if name not in vertices:
                raise ValueError(f"{path}: PLY requires x/y/z")
        xyz = np.column_stack((vertices["x"], vertices["y"], vertices["z"]))
        intensity = (
            np.asarray(vertices["intensity"], dtype=np.float32)
            if "intensity" in vertices
            else np.zeros(len(xyz), dtype=np.float32)
        )
    else:
        raise ValueError(f"{path}: expected .npz or .ply")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(intensity) != len(xyz):
        raise ValueError(f"{path}: invalid geometry arrays")
    return _filter_finite({"xyz": xyz, "intensity": intensity})


def read_trajectory(path: str | Path, kind: str = "estimate") -> np.ndarray:
    """Read lio_x_m/lio_y_m/lio_z_m or truth_x_m/truth_y_m/truth_z_m from CSV."""
    path = _path(path)
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{path}: trajectory CSV is empty")
    prefix = "truth" if kind == "truth" else "lio"
    columns = [f"{prefix}_{axis}_m" for axis in ("x", "y", "z")]
    if not all(column in rows[0] for column in columns):
        if all(axis in rows[0] for axis in ("x", "y", "z")):
            columns = ["x", "y", "z"]
        else:
            raise ValueError(
                f"{path}: missing {columns} or ['x', 'y', 'z']; available={sorted(rows[0])[:12]}"
            )
    if "stamp_ns" in rows[0]:
        rows.sort(key=lambda row: int(float(row["stamp_ns"])))
    elif "stamp_s" in rows[0]:
        rows.sort(key=lambda row: float(row["stamp_s"]))
    points = np.asarray(
        [[float(row[column]) for column in columns] for row in rows], dtype=np.float64
    )
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        raise ValueError(f"{path}: trajectory has no finite points")
    return points


def load_trajectories(
    paths: Sequence[str | Path], labels: Sequence[str], kind: str = "estimate"
) -> list[tuple[str, np.ndarray]]:
    paths = [Path(path) for path in paths]
    labels = list(labels or [])
    if len(labels) > len(paths):
        raise ValueError("More trajectory labels than trajectory files")
    result: list[tuple[str, np.ndarray]] = []
    for index, path in enumerate(paths):
        label = labels[index] if index < len(labels) and labels[index] else path.stem
        result.append((label, read_trajectory(path, kind=kind)))
    return result


def bounds_from_points(points: np.ndarray) -> tuple[float, float, float, float, float, float]:
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("bounds_from_points requires a non-empty Nx3 array")
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    return (
        float(mins[0]),
        float(maxs[0]),
        float(mins[1]),
        float(maxs[1]),
        float(mins[2]),
        float(maxs[2]),
    )


def union_bounds(
    bounds_values: Iterable[Sequence[float]],
) -> tuple[float, float, float, float, float, float]:
    values = list(bounds_values)
    if not values:
        raise ValueError("union_bounds requires at least one bounds tuple")
    return (
        min(float(value[0]) for value in values),
        max(float(value[1]) for value in values),
        min(float(value[2]) for value in values),
        max(float(value[3]) for value in values),
        min(float(value[4]) for value in values),
        max(float(value[5]) for value in values),
    )


def expand_bounds(
    bounds: Sequence[float], fraction: float = 0.02
) -> tuple[float, float, float, float, float, float]:
    dx = max(float(bounds[1]) - float(bounds[0]), 1.0)
    dy = max(float(bounds[3]) - float(bounds[2]), 1.0)
    dz = max(float(bounds[5]) - float(bounds[4]), 1.0)
    return (
        float(bounds[0]) - fraction * dx,
        float(bounds[1]) + fraction * dx,
        float(bounds[2]) - fraction * dy,
        float(bounds[3]) + fraction * dy,
        float(bounds[4]) - fraction * dz,
        float(bounds[5]) + fraction * dz,
    )


def points_in_bounds(points: np.ndarray, bounds: Sequence[float]) -> np.ndarray:
    return (
        (points[:, 0] >= bounds[0])
        & (points[:, 0] <= bounds[1])
        & (points[:, 1] >= bounds[2])
        & (points[:, 1] <= bounds[3])
        & (points[:, 2] >= bounds[4])
        & (points[:, 2] <= bounds[5])
    )


def label_rgba(context: Mapping, labels: np.ndarray) -> np.ndarray:
    colors = np.empty((len(labels), 3), dtype=np.float64)
    for cid in np.unique(labels):
        colors[labels == cid] = hex_to_rgb_float(
            context["palette"].get(int(cid), "#888888")
        )
    return colors


def class_handles(context: Mapping, labels: np.ndarray) -> list[Patch]:
    present = {int(value) for value in np.unique(labels)}
    handles: list[Patch] = []
    for cid in sorted(present):
        if cid == 0:
            label = "0 Unknown"
        elif cid == int(context["ignore_id"]):
            label = f"{cid} Ignore"
        else:
            label = f"{cid} {context['names'].get(cid, 'class')}"
        handles.append(
            Patch(facecolor=context["palette"].get(cid, "#888888"), label=label)
        )
    if 0 not in present:
        handles.insert(
            0, Patch(facecolor=context["palette"].get(0, "#64748B"), label="0 Unknown")
        )
    return handles


def trajectory_color(context: Mapping, index: int) -> str:
    colors = context["render"].get("trajectory_colors") or [
        context["render"].get("trajectory_color", "#f2f4f8")
    ]
    return str(colors[index % len(colors)])


def plot_trajectory(
    ax,
    points: np.ndarray,
    *,
    color: str,
    label: str,
    truth: bool = False,
    is_3d: bool = True,
):
    if not len(points):
        return None
    style = {
        "color": color,
        "linewidth": 1.0 if truth else 1.4,
        "linestyle": "--" if truth else "-",
        "alpha": 0.9,
        "label": label,
    }
    if is_3d:
        (line,) = ax.plot(points[:, 0], points[:, 1], points[:, 2], **style)
    else:
        (line,) = ax.plot(points[:, 0], points[:, 1], **style)
    return line


def apply_3d_view(
    ax, bounds: Sequence[float], elev: float, azim: float, background: str, foreground: str
) -> None:
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_zlim(bounds[4], bounds[5])
    dx = max(float(bounds[1]) - float(bounds[0]), 1e-6)
    dy = max(float(bounds[3]) - float(bounds[2]), 1e-6)
    dz = max(float(bounds[5]) - float(bounds[4]), 1e-6)
    ax.set_box_aspect((dx, dy, dz))
    ax.view_init(elev=float(elev), azim=float(azim))
    ax.set_facecolor(background)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.09, 0.11, 0.14, 1.0))
        axis.pane.set_edgecolor("#56616d")
        axis.set_tick_params(colors="#c9d1d9")
        axis.label.set_color(foreground)
    ax.set_xlabel("World X (m)", color=foreground, labelpad=8)
    ax.set_ylabel("World Y (m)", color=foreground, labelpad=8)
    ax.set_zlabel("World Z (m)", color=foreground, labelpad=6)


def apply_topdown(
    ax, bounds: Sequence[float], background: str, foreground: str
) -> None:
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor(background)
    ax.tick_params(colors="#c9d1d9")
    ax.grid(color="#66717e", alpha=0.18)
    for spine in ax.spines.values():
        spine.set_color("#56616d")
    ax.set_xlabel("World X (m)", color=foreground)
    ax.set_ylabel("World Y (m)", color=foreground)


def add_colorbar(fig, context: Mapping, norm: Normalize, label: str = "World Z (m)") -> None:
    sm = plt.cm.ScalarMappable(norm=norm, cmap="viridis")
    cax = fig.add_axes([0.925, 0.16, 0.015, 0.68])
    bar = fig.colorbar(sm, cax=cax)
    bar.set_label(label, color=context["render"]["foreground"])
    bar.ax.tick_params(colors=context["render"]["foreground"])


def save_figure(fig, path: str | Path, context: Mapping) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        facecolor=context["render"]["background"],
        dpi=float(context["render"]["dpi"]),
    )
    plt.close(fig)
    return path


def write_json(path: str | Path, payload: Mapping) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def coverage_grid(
    xyz: np.ndarray,
    labels: np.ndarray,
    bounds: Sequence[float],
    cell_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return occupied-cell counts and known/occupied fraction on an XY grid."""
    if cell_size <= 0:
        raise ValueError("cell_size must be positive")
    xmin, xmax, ymin, ymax = (float(value) for value in bounds[:4])
    nx = max(1, int(math.ceil(max(xmax - xmin, 1e-6) / cell_size)))
    ny = max(1, int(math.ceil(max(ymax - ymin, 1e-6) / cell_size)))
    ix = np.floor((xyz[:, 0] - xmin) / cell_size).astype(np.int64)
    iy = np.floor((xyz[:, 1] - ymin) / cell_size).astype(np.int64)
    valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    occupied = np.zeros((ny, nx), dtype=np.uint32)
    known = np.zeros((ny, nx), dtype=np.uint32)
    np.add.at(occupied, (iy[valid], ix[valid]), 1)
    known_mask = valid & (labels != 0) & (labels != 255)
    np.add.at(known, (iy[known_mask], ix[known_mask]), 1)
    fraction = np.divide(
        known,
        occupied,
        out=np.zeros_like(known, dtype=np.float64),
        where=occupied > 0,
    )
    return occupied, fraction


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate Callis render config/palette and print the class table."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--classes", type=Path, default=None)
    args = parser.parse_args(argv)
    context = load_context(args.config, args.classes)
    payload = {
        "config": str(context["config_path"]),
        "class_config": str(context["class_config"]),
        "palette": {str(key): value for key, value in sorted(context["palette"].items())},
        "camera_presets": context["render"]["camera_presets"],
        "class_count": len(context["classes"]),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())