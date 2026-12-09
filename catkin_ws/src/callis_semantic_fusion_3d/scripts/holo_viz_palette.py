"""Shared, ROS-free styling helpers for holographic point-cloud visualization.

The module only depends on NumPy and the Python standard library so it can be
reused by RViz publishers, offline renderers, and tests in either profile.
"""

from __future__ import annotations

import numpy as np

VIZ_STYLES = ("solid", "holo_semantic", "holo_elevation")

# Semantic class colours: a dark default plus eight neon hologram classes.
HOLO_SEMANTIC_PALETTE = np.full((256, 3), (38, 60, 88), dtype=np.uint8)
HOLO_SEMANTIC_PALETTE[0] = (38, 60, 88)     # Unknown (midnight blueprint haze)
HOLO_SEMANTIC_PALETTE[1] = (36, 162, 255)   # Road (neon cyber blue)
HOLO_SEMANTIC_PALETTE[2] = (255, 184, 42)   # Building (luminous amber-gold)
HOLO_SEMANTIC_PALETTE[3] = (26, 228, 138)   # Vegetation (emerald hologram)
HOLO_SEMANTIC_PALETTE[4] = (110, 232, 112)  # Grass (luminous spring green)
HOLO_SEMANTIC_PALETTE[5] = (182, 128, 255)  # Sidewalk (electric violet)
HOLO_SEMANTIC_PALETTE[6] = (148, 106, 68)   # Terrain (warm bronze-sand)
HOLO_SEMANTIC_PALETTE[7] = (255, 68, 96)    # Vehicle (crimson neon)
HOLO_SEMANTIC_PALETTE[8] = (196, 224, 252)  # Other (ice cyan-silver)

# EPIC/FUEL-inspired elevation ramp: rust, amber, solar yellow, green,
# atmospheric blue, and violet.
HOLO_ELEVATION_STOPS = np.array(
    [0.00, 0.16, 0.36, 0.60, 0.82, 1.00], dtype=np.float32
)
HOLO_ELEVATION_COLORS = np.array(
    [
        [168, 42, 14],
        [252, 138, 12],
        [248, 216, 20],
        [18, 224, 92],
        [16, 168, 248],
        [142, 68, 250],
    ],
    dtype=np.float32,
)


def _as_xyz(xyz) -> np.ndarray:
    """Return *xyz* as float32 and validate its (N, 3) shape."""
    arr = np.asarray(xyz, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"xyz must have shape (N, 3), got {arr.shape}")
    return arr


def level_z_coordinates(xyz, t_map_source=None) -> np.ndarray:
    """Return height in the level-map frame for source-frame points.

    ``t_map_source`` is an optional 4x4 homogeneous transform mapping points
    from the source frame into the level world map frame.  Without it, the
    source z coordinate is used directly.
    """
    pts = _as_xyz(xyz)
    transform = None
    if t_map_source is not None:
        transform = np.asarray(t_map_source, dtype=np.float32)
        if transform.shape != (4, 4):
            raise ValueError(
                f"t_map_source must have shape (4, 4), got {transform.shape}"
            )

    if pts.shape[0] == 0:
        return np.empty((0,), dtype=np.float32)

    if transform is None:
        return pts[:, 2].astype(np.float32)

    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    return (
        rotation[2, 0] * pts[:, 0]
        + rotation[2, 1] * pts[:, 1]
        + rotation[2, 2] * pts[:, 2]
        + translation[2]
    ).astype(np.float32)


def style_viz_colors(
    xyz,
    base_colors,
    labels=None,
    style="holo_semantic",
    t_map_source=None,
    z_min=-0.5,
    z_max=12.0,
) -> np.ndarray:
    """Style an (N, 3) point cloud for solid or holographic RViz display."""
    if style not in VIZ_STYLES:
        raise ValueError(
            f"style must be one of {VIZ_STYLES}, got {style!r}"
        )

    pts = _as_xyz(xyz)
    n_points = pts.shape[0]

    colors = np.asarray(base_colors)
    if colors.ndim != 2 or colors.shape != (n_points, 3):
        raise ValueError(
            "base_colors must have shape "
            f"({n_points}, 3), got {colors.shape}"
        )

    label_arr = None
    if labels is not None:
        label_arr = np.asarray(labels)
        if label_arr.ndim != 1 or label_arr.shape[0] != n_points:
            raise ValueError(
                "labels must have shape "
                f"({n_points},), got {label_arr.shape}"
            )

    if n_points == 0:
        return np.empty((0, 3), dtype=np.uint8)

    if style == "solid":
        return np.ascontiguousarray(colors, dtype=np.uint8)

    z = level_z_coordinates(pts, t_map_source)
    span = max(float(z_max - z_min), 1e-3)
    t = np.clip((z - float(z_min)) / span, 0.0, 1.0).astype(np.float32)

    if style == "holo_elevation":
        rgb = np.empty((n_points, 3), dtype=np.float32)
        for channel in range(3):
            rgb[:, channel] = np.interp(
                t,
                HOLO_ELEVATION_STOPS,
                HOLO_ELEVATION_COLORS[:, channel],
            )
        return np.ascontiguousarray(
            np.clip(np.round(rgb), 0.0, 255.0).astype(np.uint8)
        )

    # style == "holo_semantic"
    if label_arr is not None:
        lbl = np.asarray(label_arr, dtype=np.uint8)
        rgb = HOLO_SEMANTIC_PALETTE[lbl].astype(np.float32)

        # Additive-balanced per-class energy modulation aligned with
        # render_semantic_hd.py (--style holo): prevent dense vertical
        # buildings from blowing out to white while keeping single-layer
        # roads, sidewalks, trees, and vehicles vividly luminous.
        gain = (0.64 + 0.18 * np.power(t, 0.75)).astype(np.float32)

        unknown = lbl == 0
        gain[unknown] = (
            0.52 + 0.72 * np.power(t[unknown], 0.70)
        ).astype(np.float32)

        road = lbl == 1
        gain[road] = (1.00 + 0.12 * t[road]).astype(np.float32)

        bldg = lbl == 2
        gain[bldg] = (0.62 + 0.24 * np.power(t[bldg], 0.75)).astype(np.float32)

        veg = lbl == 3
        gain[veg] = (0.90 + 0.22 * np.power(t[veg], 0.75)).astype(np.float32)

        grass_sw = (lbl == 4) | (lbl == 5)
        gain[grass_sw] = (0.96 + 0.12 * t[grass_sw]).astype(np.float32)

        terrain = lbl == 6
        gain[terrain] = (0.62 + 0.18 * t[terrain]).astype(np.float32)

        vehicle = lbl == 7
        gain[vehicle] = (1.00 + 0.15 * t[vehicle]).astype(np.float32)

        rgb *= gain[:, None]
    else:
        # Preserve the caller's palette while boosting its chroma.
        arr = np.asarray(colors, dtype=np.float32)
        mean_c = arr.mean(axis=1, keepdims=True)
        rgb = np.clip(mean_c + (arr - mean_c) * 1.25, 0.0, 255.0)
        rgb *= (0.80 + 0.34 * np.power(t, 0.75))[:, None]

    return np.ascontiguousarray(
        np.clip(np.round(rgb), 0.0, 255.0).astype(np.uint8)
    )


def sample_trajectory_beads(
    trajectory_xyz, spacing_m=4.0
) -> np.ndarray:
    """Sample evenly spaced beads along a 3-D polyline trajectory.

    Beads are spaced by arc length.  A final endpoint is appended only when it
    is more than ``0.35 * spacing_m`` beyond the last regular sample.
    """
    pts = _as_xyz(trajectory_xyz)

    try:
        spacing = float(spacing_m)
    except (TypeError, ValueError) as exc:
        raise ValueError("spacing_m must be a positive finite number") from exc
    if not np.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("spacing_m must be a positive finite number")

    n_points = pts.shape[0]
    if n_points == 0:
        return np.empty((0, 3), dtype=np.float32)
    if n_points == 1:
        return pts.astype(np.float32, copy=True)

    segment_lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    positive = segment_lengths > 1e-12

    # All samples coincide; return the first point rather than a zero-length
    # polyline.
    if not np.any(positive):
        return np.ascontiguousarray(pts[:1], dtype=np.float32)

    cumulative = np.concatenate(
        (
            np.zeros(1, dtype=np.float64),
            np.cumsum(segment_lengths[positive], dtype=np.float64),
        )
    )
    path_points = np.vstack((pts[:1], pts[1:][positive]))
    total_length = float(cumulative[-1])

    if total_length <= 1e-6:
        return np.ascontiguousarray(pts[:1], dtype=np.float32)

    step_count = int(np.floor(total_length / spacing + 1e-9))
    sample_s = np.arange(step_count + 1, dtype=np.float64) * spacing
    if sample_s[-1] > total_length:
        sample_s = sample_s[:-1]

    beads = np.empty((sample_s.size, 3), dtype=np.float32)
    for channel in range(3):
        beads[:, channel] = np.interp(
            sample_s, cumulative, path_points[:, channel]
        ).astype(np.float32)

    if total_length - float(sample_s[-1]) > 0.35 * spacing:
        beads = np.vstack((beads, pts[-1].reshape(1, 3)))

    return np.ascontiguousarray(beads, dtype=np.float32)