#!/usr/bin/env python3
"""Render a bounded local corridor of a Callis semantic map.

Bounds may be supplied explicitly or inferred from the map/trajectories with
configurable margins. The renderer keeps every actual voxel in the crop,
including Unknown, and never fills holes.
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
    parser.add_argument("--classes", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=rc.DEFAULT_CONFIG)
    parser.add_argument(
        "--bounds",
        type=float,
        nargs=6,
        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
        help="Explicit crop bounds; otherwise inferred from map/trajectories",
    )
    parser.add_argument("--margin-x", type=float, default=5.0)
    parser.add_argument("--margin-y", type=float, default=10.0)
    parser.add_argument("--z-min", type=float, default=None)
    parser.add_argument("--z-max", type=float, default=None)
    parser.add_argument("--elev", type=float, default=None)
    parser.add_argument("--azim", type=float, default=None)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--trajectory-csv", type=Path, action="append", default=[])
    parser.add_argument("--trajectory-label", action="append", default=[])
    parser.add_argument("--truth-csv", type=Path, action="append", default=[])
    parser.add_argument("--truth-label", action="append", default=[])
    parser.add_argument("--title", default="Semantic route corridor")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if (args.semantic_npz is None) == (args.semantic_ply is None):
        raise SystemExit("Provide exactly one of --semantic-npz or --semantic-ply")

    context = rc.load_context(args.config, args.classes)
    render = context["render"]
    impact = args.semantic_npz or args.semantic_ply
    data = rc.read_semantic(impact)
    labels = data["label"]
    xyz = data["xyz"]
    estimated = rc.load_trajectories(
        args.trajectory_csv, args.trajectory_label, kind="estimate"
    )
    truth = rc.load_trajectories(args.truth_csv, args.truth_label, kind="truth")

    if args.bounds is not None:
        bounds = tuple(float(value) for value in args.bounds)
    else:
        reference = [xyz]
        reference.extend(track for _, track in estimated + truth)
        base = rc.bounds_from_points(np.concatenate(reference, axis=0))
        z_min = args.z_min if args.z_min is not None else float(render["z_range"][0])
        z_max = args.z_max if args.z_max is not None else float(render["z_range"][1])
        bounds = (
            base[0] - args.margin_x,
            base[1] + args.margin_x,
            base[2] - args.margin_y,
            base[3] + args.margin_y,
            z_min,
            z_max,
        )
    if bounds[1] <= bounds[0] or bounds[3] <= bounds[2] or bounds[5] <= bounds[4]:
        raise SystemExit("Crop bounds must be increasing in X/Y/Z")

    mask = rc.points_in_bounds(xyz, bounds)
    if not mask.any():
        raise SystemExit("No semantic voxels fall inside the requested bounds")
    crop_xyz = xyz[mask]
    crop_labels = labels[mask]
    crop_known = (crop_labels != 0) & (crop_labels != int(context["ignore_id"]))
    crop_unknown = crop_labels == 0

    elev, azim = rc.camera_preset(context, "corridor")
    if args.elev is not None:
        elev = args.elev
    if args.azim is not None:
        azim = args.azim
    seed = rc.seed_value(context)
    limit = args.sample if args.sample is not None else int(render.get("sample_limit_3d", 120000))
    indices = rc.sample_indices(len(crop_xyz), limit, seed)
    background = render["background"]
    foreground = render["foreground"]

    fig = rc.plt.figure(figsize=rc.figure_size(context, "oblique", (13.0, 9.0)))
    fig.patch.set_facecolor(background)
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(
        crop_xyz[indices, 0],
        crop_xyz[indices, 1],
        crop_xyz[indices, 2],
        c=rc.label_rgba(context, crop_labels[indices]),
        s=0.65,
        alpha=0.9,
        linewidths=0,
        rasterized=True,
        depthshade=False,
    )
    for index, (label, track) in enumerate(estimated):
        track_mask = rc.points_in_bounds(track, bounds)
        rc.plot_trajectory(
            ax,
            track[track_mask],
            color=rc.trajectory_color(context, index),
            label=f"{label} (estimate)",
            is_3d=True,
        )
    for label, track in truth:
        track_mask = rc.points_in_bounds(track, bounds)
        rc.plot_trajectory(
            ax,
            track[track_mask],
            color=render["truth_color"],
            label=f"{label} (truth QA)",
            truth=True,
            is_3d=True,
        )
    rc.apply_3d_view(ax, bounds, elev, azim, background, foreground)
    ax.set_title(
        f"{args.title} · {int(mask.sum()):,} actual voxels · "
        f"Unknown {crop_unknown.mean() * 100:.1f}%",
        color=foreground,
        pad=16,
    )

    handles = rc.class_handles(context, crop_labels)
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
    for label, _ in truth:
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
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.055),
        ncol=min(len(handles), 5),
        frameon=False,
        labelcolor=foreground,
        fontsize=8,
    )
    fig.text(
        0.01,
        0.01,
        f"bounds X[{bounds[0]:.1f},{bounds[1]:.1f}] "
        f"Y[{bounds[2]:.1f},{bounds[3]:.1f}] "
        f"Z[{bounds[4]:.1f},{bounds[5]:.1f}] · actual points only",
        color=foreground,
        fontsize=8,
        alpha=0.8,
    )
    fig.subplots_adjust(bottom=0.16, top=0.93, left=0.02, right=0.98)
    output = rc.save_figure(fig, args.output, context)
    sidebar = rc.write_json(
        Path(args.output).with_suffix(".json"),
        {
            "schema_version": 1,
            "renderer": "visualization/scripts/render_semantic_route_crop.py",
            "source": str(Path(impact).resolve()),
            "class_config": str(context["class_config"]),
            "voxel_count": int(mask.sum()),
            "known_count": int(crop_known.sum()),
            "unknown_count": int(crop_unknown.sum()),
            "unknown_fraction": float(crop_unknown.mean()),
            "bounds_world_m": {
                "x": [bounds[0], bounds[1]],
                "y": [bounds[2], bounds[3]],
                "z": [bounds[4], bounds[5]],
            },
            "camera": {"elev": elev, "azim": azim},
            "sample": limit,
            "output": str(output),
            "note": "Actual points in the crop only; Unknown is retained; no hole filling.",
        },
    )
    print(json.dumps({"output": str(output), "manifest": str(sidebar)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())