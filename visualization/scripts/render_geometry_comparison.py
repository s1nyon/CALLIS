#!/usr/bin/env python3
"""Compare two or more Callis geometry point clouds in one shared view.

Groups are supplied as ``LABEL:PLY:TRAJECTORY``; the trajectory part may be
``-`` or omitted. All panels use the same world bounds, camera and Z colour
scale. Only actual points are drawn, so coverage gaps remain visible.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import render_common as rc


def parse_group(text: str) -> tuple[str, Path, Path | None]:
    parts = text.split(":", 2)
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise argparse.ArgumentTypeError(
            "group must be LABEL:PLY:TRAJECTORY (trajectory may be omitted or '-')"
        )
    trajectory = None
    if len(parts) == 3 and parts[2] and parts[2] != "-":
        trajectory = Path(parts[2])
    return parts[0], Path(parts[1]), trajectory


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--group",
        action="append",
        type=parse_group,
        required=True,
        help="LABEL:PLY:TRAJECTORY; repeat at least twice",
    )
    parser.add_argument("--config", type=Path, default=rc.DEFAULT_CONFIG)
    parser.add_argument("--view", choices=("oblique", "topdown", "both"), default="both")
    parser.add_argument("--elev", type=float, default=None)
    parser.add_argument("--azim", type=float, default=None)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--z-range", type=float, nargs=2, default=None)
    parser.add_argument("--title", default="Geometry comparison")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if len(args.group) < 2:
        raise SystemExit("Provide at least two --group arguments")
    context = rc.load_context(args.config)
    render = context["render"]

    groups = []
    all_points = []
    for label, ply_path, trajectory_path in args.group:
        geometry = rc.read_geometry(ply_path)
        track = rc.read_trajectory(trajectory_path, kind="estimate") if trajectory_path else None
        groups.append(
            {
                "label": label,
                "path": ply_path,
                "trajectory": trajectory_path,
                "geometry": geometry,
                "track": track,
            }
        )
        all_points.append(geometry["xyz"])
        if track is not None:
            all_points.append(track)
    bounds = rc.expand_bounds(rc.bounds_from_points(np.concatenate(all_points, axis=0)), 0.02)
    if args.z_range is not None:
        zmin, zmax = (float(value) for value in args.z_range)
    else:
        zmin = min(float(group["geometry"]["xyz"][:, 2].min()) for group in groups)
        zmax = max(float(group["geometry"]["xyz"][:, 2].max()) for group in groups)
    if zmax <= zmin:
        zmax = zmin + 1.0
    norm = rc.Normalize(vmin=zmin, vmax=zmax)
    seed = rc.seed_value(context)
    background = render["background"]
    foreground = render["foreground"]
    views = ["oblique", "topdown"] if args.view == "both" else [args.view]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[str] = []

    for view in views:
        elev, azim = rc.camera_preset(context, "topdown" if view == "topdown" else "oblique")
        if args.elev is not None:
            elev = args.elev
        if args.azim is not None:
            azim = args.azim
        columns = len(groups)
        fig = rc.plt.figure(figsize=(max(5.8 * columns, 10.0), 5.4))
        fig.patch.set_facecolor(background)
        axes = []
        for index, group in enumerate(groups):
            if view == "oblique":
                ax = fig.add_subplot(1, columns, index + 1, projection="3d")
            else:
                ax = fig.add_subplot(1, columns, index + 1)
            axes.append(ax)
            xyz = group["geometry"]["xyz"]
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
                    c=xyz[indices, 2],
                    cmap="viridis",
                    norm=norm,
                    s=0.5,
                    alpha=0.78,
                    linewidths=0,
                    rasterized=True,
                    depthshade=False,
                )
                if group["track"] is not None:
                    rc.plot_trajectory(
                        ax,
                        group["track"],
                        color=foreground,
                        label=group["label"],
                        is_3d=True,
                    )
                rc.apply_3d_view(ax, bounds, elev, azim, background, foreground)
                ax.set_title(
                    f"{group['label']} · {len(xyz):,} points",
                    color=foreground,
                    pad=10,
                )
            else:
                ax.scatter(
                    xyz[indices, 0],
                    xyz[indices, 1],
                    c=xyz[indices, 2],
                    cmap="viridis",
                    norm=norm,
                    s=0.55,
                    alpha=0.78,
                    linewidths=0,
                    rasterized=True,
                )
                if group["track"] is not None:
                    rc.plot_trajectory(
                        ax,
                        group["track"],
                        color=foreground,
                        label=group["label"],
                        is_3d=False,
                    )
                rc.apply_topdown(ax, bounds, background, foreground)
                ax.set_title(
                    f"{group['label']} · top-down · {len(xyz):,} points",
                    color=foreground,
                    pad=10,
                )
            if group["track"] is not None:
                ax.legend(
                    loc="upper right",
                    frameon=False,
                    labelcolor=foreground,
                    fontsize=7,
                )
        sm = rc.plt.cm.ScalarMappable(norm=norm, cmap="viridis")
        cax = fig.add_axes([0.925, 0.16, 0.012, 0.68])
        bar = fig.colorbar(sm, cax=cax)
        bar.set_label("World Z (m)", color=foreground)
        bar.ax.tick_params(colors=foreground)
        fig.suptitle(
            f"{args.title} · {view} · actual points only; common bounds/scale; gaps visible",
            color=foreground,
            fontsize=11,
        )
        fig.subplots_adjust(left=0.03, right=0.90, bottom=0.06, top=0.88, wspace=0.08)
        output = rc.save_figure(fig, output_dir / f"geometry_comparison_{view}.png", context)
        outputs.append(str(output))

    payload = {
        "schema_version": 1,
        "renderer": "visualization/scripts/render_geometry_comparison.py",
        "groups": [
            {
                "label": group["label"],
                "ply": str(group["path"].resolve()),
                "trajectory": str(group["trajectory"].resolve())
                if group["trajectory"] is not None
                else None,
                "point_count": int(len(group["geometry"]["xyz"])),
            }
            for group in groups
        ],
        "bounds_world_m": {
            "x": [bounds[0], bounds[1]],
            "y": [bounds[2], bounds[3]],
            "z": [bounds[4], bounds[5]],
        },
        "z_color_scale_m": [zmin, zmax],
        "views": views,
        "sample": args.sample,
        "outputs": outputs,
        "note": "Actual points only; no interpolation; holes/coverage gaps remain visible.",
    }
    manifest = rc.write_json(output_dir / "render_manifest.json", payload)
    print(json.dumps({"outputs": outputs, "manifest": str(manifest)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())