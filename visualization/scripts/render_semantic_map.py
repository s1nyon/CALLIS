#!/usr/bin/env python3
"""Render a Callis geometry or semantic map to oblique/top-down PNGs.

The renderer draws only actual map points: it does not interpolate, fill holes,
or drop the Unknown class. Geometry is colored by world Z; semantic points use
the canonical class palette from semantic_classes_v1.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import render_common as rc


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--semantic-npz", type=Path, help="Semantic fusion NPZ")
    parser.add_argument("--semantic-ply", type=Path, help="Semantic fusion ASCII PLY")
    parser.add_argument("--geometry-ply", type=Path, help="FAST-LIO geometry ASCII PLY")
    parser.add_argument("--geometry-npz", type=Path, help="Geometry NPZ with xyz")
    parser.add_argument("--classes", type=Path, default=None, help="semantic_classes_v1.json")
    parser.add_argument("--config", type=Path, default=rc.DEFAULT_CONFIG)
    parser.add_argument("--view", choices=("oblique", "topdown", "both"), default="both")
    parser.add_argument("--elev", type=float, help="Override camera elevation")
    parser.add_argument("--azim", type=float, help="Override camera azimuth")
    parser.add_argument("--sample", type=int, help="Override deterministic display sample size")
    parser.add_argument("--trajectory-csv", type=Path, action="append", default=[])
    parser.add_argument("--trajectory-label", action="append", default=[])
    parser.add_argument("--truth-csv", type=Path, action="append", default=[])
    parser.add_argument("--truth-label", action="append", default=[])
    parser.add_argument("--title", default="")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    sources = [args.semantic_npz, args.semantic_ply, args.geometry_ply, args.geometry_npz]
    if sum(value is not None for value in sources) != 1:
        raise SystemExit(
            "Provide exactly one of --semantic-npz, --semantic-ply, --geometry-ply, --geometry-npz"
        )

    context = rc.load_context(args.config, args.classes)
    render = context["render"]
    if args.semantic_npz or args.semantic_ply:
        source = args.semantic_npz or args.semantic_ply
        data = rc.read_semantic(source)
        mode = "semantic"
        stem = "semantic_map"
        labels = data["label"]
        xyz = data["xyz"]
        known = (labels != 0) & (labels != int(context["ignore_id"]))
        unknown = labels == 0
        ignored = labels == int(context["ignore_id"])
        default_title = "Callis semantic map"
    else:
        source = args.geometry_ply or args.geometry_npz
        data = rc.read_geometry(source)
        mode = "geometry"
        stem = "geometry_map"
        labels = None
        xyz = data["xyz"]
        known = np.ones(len(xyz), dtype=bool)
        unknown = np.zeros(len(xyz), dtype=bool)
        ignored = np.zeros(len(xyz), dtype=bool)
        default_title = "FAST-LIO geometry map"

    estimated = rc.load_trajectories(
        args.trajectory_csv, args.trajectory_label, kind="estimate"
    )
    truth = rc.load_trajectories(args.truth_csv, args.truth_label, kind="truth")
    bounds_values = [rc.bounds_from_points(xyz)]
    for _, track in estimated + truth:
        bounds_values.append(rc.bounds_from_points(track))
    bounds = rc.expand_bounds(rc.union_bounds(bounds_values), 0.02)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    views = ["oblique", "topdown"] if args.view == "both" else [args.view]
    outputs: list[str] = []
    seed = rc.seed_value(context)
    background = render["background"]
    foreground = render["foreground"]

    for view in views:
        elev, azim = rc.camera_preset(context, "topdown" if view == "topdown" else "oblique")
        if args.elev is not None:
            elev = args.elev
        if args.azim is not None:
            azim = args.azim
        if view == "oblique":
            fig = rc.plt.figure(figsize=rc.figure_size(context, "oblique", (13.0, 9.0)))
            fig.patch.set_facecolor(background)
            ax = fig.add_subplot(111, projection="3d")
            default_limit = int(render.get("sample_limit_3d", 120000))
            limit = args.sample if args.sample is not None else default_limit
            indices = rc.sample_indices(len(xyz), limit, seed)
            if mode == "semantic":
                ax.scatter(
                    xyz[indices, 0],
                    xyz[indices, 1],
                    xyz[indices, 2],
                    c=rc.label_rgba(context, labels[indices]),
                    s=0.35,
                    alpha=0.86,
                    linewidths=0,
                    rasterized=True,
                    depthshade=False,
                )
            else:
                ax.scatter(
                    xyz[indices, 0],
                    xyz[indices, 1],
                    xyz[indices, 2],
                    c=xyz[indices, 2],
                    cmap="viridis",
                    norm=rc.Normalize(
                        vmin=float(render["z_range"][0]),
                        vmax=float(render["z_range"][1]),
                    ),
                    s=0.35,
                    alpha=0.86,
                    linewidths=0,
                    rasterized=True,
                    depthshade=False,
                )
            for index, (label, track) in enumerate(estimated):
                rc.plot_trajectory(
                    ax,
                    track,
                    color=rc.trajectory_color(context, index),
                    label=f"{label} (estimate)",
                    is_3d=True,
                )
            for index, (label, track) in enumerate(truth):
                rc.plot_trajectory(
                    ax,
                    track,
                    color=render["truth_color"],
                    label=f"{label} (truth QA)",
                    truth=True,
                    is_3d=True,
                )
            rc.apply_3d_view(ax, bounds, elev, azim, background, foreground)
            ax.set_title(
                f"{args.title or default_title} · oblique",
                color=foreground,
                pad=18,
            )
        else:
            fig = rc.plt.figure(figsize=rc.figure_size(context, "topdown", (15.0, 9.0)))
            fig.patch.set_facecolor(background)
            ax = fig.add_subplot(111)
            default_limit = int(render.get("sample_limit_topdown", 0) or 0)
            limit = args.sample if args.sample is not None else default_limit
            indices = rc.sample_indices(len(xyz), limit, seed)
            if mode == "semantic":
                ax.scatter(
                    xyz[indices, 0],
                    xyz[indices, 1],
                    c=rc.label_rgba(context, labels[indices]),
                    s=0.55,
                    alpha=0.82,
                    linewidths=0,
                    rasterized=True,
                )
            else:
                ax.scatter(
                    xyz[indices, 0],
                    xyz[indices, 1],
                    c=xyz[indices, 2],
                    cmap="viridis",
                    norm=rc.Normalize(
                        vmin=float(render["z_range"][0]),
                        vmax=float(render["z_range"][1]),
                    ),
                    s=0.55,
                    alpha=0.82,
                    linewidths=0,
                    rasterized=True,
                )
            for index, (label, track) in enumerate(estimated):
                rc.plot_trajectory(
                    ax,
                    track,
                    color=rc.trajectory_color(context, index),
                    label=f"{label} (estimate)",
                    is_3d=False,
                )
            for index, (label, track) in enumerate(truth):
                rc.plot_trajectory(
                    ax,
                    track,
                    color=render["truth_color"],
                    label=f"{label} (truth QA)",
                    truth=True,
                    is_3d=False,
                )
            rc.apply_topdown(ax, bounds, background, foreground)
            ax.set_title(
                f"{args.title or default_title} · global top-down",
                color=foreground,
                pad=12,
            )

        if mode == "semantic":
            stats = (
                f"{int(known.sum()):,}/{len(labels):,} labeled · "
                f"Unknown {unknown.mean() * 100:.1f}%"
            )
            if ignored.any():
                stats += f" · Ignore {int(ignored.sum()):,}"
            handles = rc.class_handles(context, labels)
        else:
            stats = (
                f"{len(xyz):,} points · Z {xyz[:, 2].min():.1f}–{xyz[:, 2].max():.1f} m"
            )
            handles = []
            rc.add_colorbar(fig, context, rc.Normalize(
                vmin=float(render["z_range"][0]),
                vmax=float(render["z_range"][1]),
            ))
        for index, (label, _) in enumerate(estimated):
            handles.append(
                rc.Line2D(
                    [0],
                    [0],
                    color=rc.trajectory_color(context, index),
                    linewidth=1.4,
                    label=f"{label} (estimate)",
                )
            )
        for index, (label, _) in enumerate(truth):
            handles.append(
                rc.Line2D(
                    [0],
                    [0],
                    color=render["truth_color"],
                    linewidth=1.0,
                    linestyle="--",
                    label=f"{label} (truth QA)",
                )
            )
        if handles:
            fig.legend(
                handles=handles,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.035),
                ncol=min(len(handles), 5),
                frameon=False,
                labelcolor=foreground,
                fontsize=8,
            )
        fig.text(
            0.01,
            0.01,
            f"{stats} · actual points only; no fill/interpolation",
            color=foreground,
            fontsize=8,
            alpha=0.8,
        )
        fig.subplots_adjust(
            bottom=0.17 if handles else 0.07,
            top=0.93,
            left=0.02,
            right=0.90 if mode == "geometry" else 0.98,
        )
        output_path = rc.save_figure(fig, output_dir / f"{stem}_{view}.png", context)
        outputs.append(str(output_path))

    payload = {
        "schema_version": 1,
        "renderer": "visualization/scripts/render_semantic_map.py",
        "mode": mode,
        "source": str(Path(source).resolve()),
        "class_config": str(context["class_config"]),
        "config": str(context["config_path"]),
        "palette": {str(key): value for key, value in sorted(context["palette"].items())},
        "point_count": int(len(xyz)),
        "known_count": int(known.sum()) if mode == "semantic" else None,
        "unknown_count": int(unknown.sum()) if mode == "semantic" else None,
        "unknown_fraction": float(unknown.mean()) if mode == "semantic" else None,
        "bounds_world_m": {
            "x": [bounds[0], bounds[1]],
            "y": [bounds[2], bounds[3]],
            "z": [bounds[4], bounds[5]],
        },
        "views": views,
        "sample": args.sample,
        "estimated_trajectories": [label for label, _ in estimated],
        "truth_trajectories": [label for label, _ in truth],
        "outputs": outputs,
        "note": "Actual map points only; no interpolation, no hole filling; Unknown remains gray.",
    }
    manifest = rc.write_json(output_dir / "render_manifest.json", payload)
    print(json.dumps({"outputs": outputs, "manifest": str(manifest)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())