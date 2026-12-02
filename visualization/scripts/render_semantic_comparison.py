#!/usr/bin/env python3
"""Compare two Callis semantic maps in one view and compare Unknown/coverage.

Outputs:
  semantic_before_after_oblique.png
  semantic_before_after_topdown.png
  unknown_spatial_before_after.png
  coverage_before_after.png
  render_manifest.json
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
    parser.add_argument("--before-npz", type=Path, required=True)
    parser.add_argument("--after-npz", type=Path, required=True)
    parser.add_argument("--before-label", default="before")
    parser.add_argument("--after-label", default="after")
    parser.add_argument("--classes", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=rc.DEFAULT_CONFIG)
    parser.add_argument("--view", choices=("oblique", "topdown", "both"), default="both")
    parser.add_argument("--elev", type=float, default=None)
    parser.add_argument("--azim", type=float, default=None)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--trajectory-before", type=Path, action="append", default=[])
    parser.add_argument("--trajectory-after", type=Path, action="append", default=[])
    parser.add_argument("--cell-size", type=float, default=0.5)
    parser.add_argument("--title", default="Semantic map before/after")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    context = rc.load_context(args.config, args.classes)
    render = context["render"]
    before = rc.read_semantic(args.before_npz)
    after = rc.read_semantic(args.after_npz)
    tracks_before = rc.load_trajectories(
        args.trajectory_before,
        [f"{args.before_label} trajectory"] * len(args.trajectory_before),
        kind="estimate",
    )
    tracks_after = rc.load_trajectories(
        args.trajectory_after,
        [f"{args.after_label} trajectory"] * len(args.trajectory_after),
        kind="estimate",
    )

    bounds_values = [
        rc.bounds_from_points(before["xyz"]),
        rc.bounds_from_points(after["xyz"]),
    ]
    for _, track in tracks_before + tracks_after:
        bounds_values.append(rc.bounds_from_points(track))
    bounds = rc.expand_bounds(rc.union_bounds(bounds_values), 0.02)
    seed = rc.seed_value(context)
    background = render["background"]
    foreground = render["foreground"]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[str] = []

    def draw_panel(ax, view: str, data: dict, label: str, tracks) -> None:
        labels = data["label"]
        xyz = data["xyz"]
        known = (labels != 0) & (labels != int(context["ignore_id"]))
        unknown = labels == 0
        limit = args.sample if args.sample is not None else int(
            render.get(
                "sample_limit_3d" if view == "oblique" else "sample_limit_topdown",
                120000 if view == "oblique" else 0,
            )
            or 0
        )
        indices = rc.sample_indices(len(xyz), limit, seed)
        if view == "oblique":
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
            for index, (track_label, track) in enumerate(tracks):
                rc.plot_trajectory(
                    ax,
                    track,
                    color=rc.trajectory_color(context, index),
                    label=track_label,
                    is_3d=True,
                )
            elev, azim = rc.camera_preset(context, "oblique")
            if args.elev is not None:
                elev = args.elev
            if args.azim is not None:
                azim = args.azim
            rc.apply_3d_view(ax, bounds, elev, azim, background, foreground)
        else:
            ax.scatter(
                xyz[indices, 0],
                xyz[indices, 1],
                c=rc.label_rgba(context, labels[indices]),
                s=0.55,
                alpha=0.82,
                linewidths=0,
                rasterized=True,
            )
            for index, (track_label, track) in enumerate(tracks):
                rc.plot_trajectory(
                    ax,
                    track,
                    color=rc.trajectory_color(context, index),
                    label=track_label,
                    is_3d=False,
                )
            rc.apply_topdown(ax, bounds, background, foreground)
        ax.set_title(
            f"{label} · {int(known.sum()):,}/{len(labels):,} labeled · "
            f"Unknown {unknown.mean() * 100:.1f}%",
            color=foreground,
            pad=12 if view == "oblique" else 8,
        )

    views = ["oblique", "topdown"] if args.view == "both" else [args.view]
    for view in views:
        fig = rc.plt.figure(figsize=(14.0, 6.5 if view == "topdown" else 7.0))
        fig.patch.set_facecolor(background)
        for index, (data, label, tracks) in enumerate(
            ((before, args.before_label, tracks_before), (after, args.after_label, tracks_after))
        ):
            if view == "oblique":
                ax = fig.add_subplot(1, 2, index + 1, projection="3d")
            else:
                ax = fig.add_subplot(1, 2, index + 1)
            draw_panel(ax, view, data, label, tracks)
        handles = rc.class_handles(
            context, np.concatenate([before["label"], after["label"]], axis=0)
        )
        for index, (label, _) in enumerate(tracks_before + tracks_after):
            handles.append(
                rc.Line2D(
                    [0],
                    [0],
                    color=rc.trajectory_color(context, index),
                    linewidth=1.4,
                    label=label,
                )
            )
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.035),
            ncol=min(len(handles), 5),
            frameon=False,
            labelcolor=foreground,
            fontsize=8,
        )
        fig.suptitle(
            f"{args.title} · {view} · actual voxels; Unknown gray; no fill",
            color=foreground,
            fontsize=12,
        )
        fig.subplots_adjust(bottom=0.18, top=0.90, left=0.03, right=0.98, wspace=0.08)
        output = rc.save_figure(
            fig, output_dir / f"semantic_before_after_{view}.png", context
        )
        outputs.append(str(output))

    # Unknown spatial distribution (all points, not the display sample).
    fig, axes = rc.plt.subplots(1, 2, figsize=(14.0, 5.0))
    fig.patch.set_facecolor(background)
    for ax, data, label in (
        (axes[0], before, args.before_label),
        (axes[1], after, args.after_label),
    ):
        labels = data["label"]
        unknown_points = data["xyz"][labels == 0]
        if len(unknown_points):
            handle = ax.hexbin(
                unknown_points[:, 0],
                unknown_points[:, 1],
                gridsize=120,
                mincnt=1,
                bins="log",
                cmap="magma",
                extent=(bounds[0], bounds[1], bounds[2], bounds[3]),
                linewidths=0,
            )
            fig.colorbar(handle, ax=ax, shrink=0.82, label="Unknown voxel count (log)")
        else:
            ax.text(
                0.5,
                0.5,
                "No Unknown voxels",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color=foreground,
            )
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
        ax.set_title(
            f"{label} · Unknown {len(unknown_points):,} "
            f"({len(unknown_points) / max(len(labels), 1) * 100:.1f}%)",
            color=foreground,
            pad=8,
        )
    fig.suptitle("Unknown spatial distribution · same bounds", color=foreground)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output = rc.save_figure(fig, output_dir / "unknown_spatial_before_after.png", context)
    outputs.append(str(output))

    # Known/occupied coverage on a common XY grid.
    occupied_before, fraction_before = rc.coverage_grid(
        before["xyz"], before["label"], bounds, args.cell_size
    )
    occupied_after, fraction_after = rc.coverage_grid(
        after["xyz"], after["label"], bounds, args.cell_size
    )
    fig, axes = rc.plt.subplots(1, 2, figsize=(14.0, 5.2))
    fig.patch.set_facecolor(background)
    for ax, occupied, fraction, label in (
        (axes[0], occupied_before, fraction_before, args.before_label),
        (axes[1], occupied_after, fraction_after, args.after_label),
    ):
        image = ax.imshow(
            np.ma.masked_where(occupied == 0, fraction),
            origin="lower",
            extent=(bounds[0], bounds[1], bounds[2], bounds[3]),
            vmin=0.0,
            vmax=1.0,
            cmap="viridis",
            interpolation="nearest",
            aspect="auto",
        )
        fig.colorbar(image, ax=ax, shrink=0.82, label="known / occupied")
        cells = int(np.count_nonzero(occupied))
        known_cells = int(np.count_nonzero((occupied > 0) & (fraction > 0)))
        ax.set_xlim(bounds[0], bounds[1])
        ax.set_ylim(bounds[2], bounds[3])
        ax.set_facecolor(background)
        ax.tick_params(colors="#c9d1d9")
        for spine in ax.spines.values():
            spine.set_color("#56616d")
        ax.set_xlabel("World X (m)", color=foreground)
        ax.set_ylabel("World Y (m)", color=foreground)
        ax.set_title(
            f"{label} · known {known_cells:,}/{cells:,} occupied cells "
            f"({known_cells / max(cells, 1) * 100:.1f}%)",
            color=foreground,
            pad=8,
        )
    fig.suptitle(
        f"Known/occupied coverage · {args.cell_size:g} m cells · masked = no voxels",
        color=foreground,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output = rc.save_figure(fig, output_dir / "coverage_before_after.png", context)
    outputs.append(str(output))

    payload = {
        "schema_version": 1,
        "renderer": "visualization/scripts/render_semantic_comparison.py",
        "before": {
            "path": str(Path(args.before_npz).resolve()),
            "label": args.before_label,
            "voxels": int(len(before["label"])),
            "unknown": int(np.count_nonzero(before["label"] == 0)),
        },
        "after": {
            "path": str(Path(args.after_npz).resolve()),
            "label": args.after_label,
            "voxels": int(len(after["label"])),
            "unknown": int(np.count_nonzero(after["label"] == 0)),
        },
        "class_config": str(context["class_config"]),
        "palette": {str(key): value for key, value in sorted(context["palette"].items())},
        "bounds_world_m": {
            "x": [bounds[0], bounds[1]],
            "y": [bounds[2], bounds[3]],
            "z": [bounds[4], bounds[5]],
        },
        "cell_size_m": args.cell_size,
        "views": views,
        "sample": args.sample,
        "trajectories_before": [label for label, _ in tracks_before],
        "trajectories_after": [label for label, _ in tracks_after],
        "outputs": outputs,
        "note": "Actual voxels only; Unknown remains gray; coverage uses all points, not display sample.",
    }
    manifest = rc.write_json(output_dir / "render_manifest.json", payload)
    print(json.dumps({"outputs": outputs, "manifest": str(manifest)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())