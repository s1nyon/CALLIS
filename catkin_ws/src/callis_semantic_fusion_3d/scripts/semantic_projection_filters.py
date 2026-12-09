"""NumPy-only filters for 3-D semantic projection fusion.

The module deliberately has no ROS, OpenCV or SciPy dependency so that the
small numerical kernels can be reused by online nodes and offline tools.
"""

from typing import Sequence, Tuple

import numpy as np


def _sliding_extreme_2d(
    values: np.ndarray, radius: int, axis: int, reducer
) -> np.ndarray:
    """Return a separable sliding min/max with edge padding (NumPy 1.17+ safe)."""
    h, w = values.shape
    span = 2 * radius + 1
    if axis == 0:
        padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
        out = padded[0:h, :].copy()
        for k in range(1, span):
            reducer(out, padded[k : k + h, :], out=out)
        return out
    padded = np.pad(values, ((0, 0), (radius, radius)), mode="edge")
    out = padded[:, 0:w].copy()
    for k in range(1, span):
        reducer(out, padded[:, k : k + w], out=out)
    return out


def erode_semantic_boundaries(
    class_ids_hw: np.ndarray, radius_px: int = 2, ignore_id: int = 255
) -> np.ndarray:
    """Replace pixels near a semantic class transition with ``ignore_id``.

    A pixel is considered a boundary pixel when its square neighbourhood
    contains at least two different raw label values.  Edge padding replicates
    the image border, so a uniform image is never treated as a boundary merely
    because it ends at the image edge.

    Parameters
    ----------
    class_ids_hw:
        ``[H, W]`` semantic label image.  Values 0 and ``ignore_id`` are left
        untouched by the output assignment.
    radius_px:
        Boundary half-width in pixels.  Non-positive values disable erosion.
    ignore_id:
        Label used to mark eroded pixels.

    Returns
    -------
    np.ndarray
        ``uint8`` label image of the same shape as the input.
    """
    arr = np.asarray(class_ids_hw, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError("class_ids_hw must be a 2-D array")
    if not 0 <= int(ignore_id) <= 255:
        raise ValueError("ignore_id must fit in uint8")

    radius = int(radius_px)
    if radius <= 0:
        return arr.copy()

    # A square neighbourhood contains a different label if and only if its
    # minimum and maximum labels differ.  Separable min/max filtering finds
    # both extrema in O(H*W) NumPy work with no per-pixel Python loop.
    lo = _sliding_extreme_2d(arr, radius, axis=1, reducer=np.minimum)
    lo = _sliding_extreme_2d(lo, radius, axis=0, reducer=np.minimum)
    hi = _sliding_extreme_2d(arr, radius, axis=1, reducer=np.maximum)
    hi = _sliding_extreme_2d(hi, radius, axis=0, reducer=np.maximum)

    boundary = lo != hi
    boundary &= (arr != 0) & (arr != np.uint8(ignore_id))

    result = arr.copy()
    result[boundary] = np.uint8(ignore_id)
    return result


def _sliding_min_1d(
    values: np.ndarray, radius: int, axis: int
) -> np.ndarray:
    """Sliding minimum along one axis, padded with +inf (NumPy 1.17+ safe)."""
    h, w = values.shape
    span = 2 * radius + 1
    if axis == 0:
        padded = np.pad(
            values, ((radius, radius), (0, 0)), mode="constant", constant_values=np.inf
        )
        out = padded[0:h, :].copy()
        for k in range(1, span):
            np.minimum(out, padded[k : k + h, :], out=out)
        return out
    padded = np.pad(
        values, ((0, 0), (radius, radius)), mode="constant", constant_values=np.inf
    )
    out = padded[:, 0:w].copy()
    for k in range(1, span):
        np.minimum(out, padded[:, k : k + w], out=out)
    return out


def dilated_zbuffer_visibility(
    u: np.ndarray,
    v: np.ndarray,
    z: np.ndarray,
    height: int,
    width: int,
    tolerance_m: float = 0.25,
    dilate_radius_px: int = 1,
) -> np.ndarray:
    """Test projected points against a dilated z-buffer.

    The z-buffer stores the nearest projected depth at every pixel.  A
    separable sliding minimum then dilates those depths by
    ``dilate_radius_px`` and closes gaps between sparse projected points.
    A point is visible when its depth is no more than ``tolerance_m`` behind
    the dilated nearest depth at its own pixel.

    Parameters
    ----------
    u, v:
        Integer pixel coordinates with shapes broadcast-compatible to ``[N]``.
    z:
        Positive point depths in metres.
    height, width:
        Z-buffer dimensions.
    tolerance_m:
        Depth slack in metres.
    dilate_radius_px:
        Morphological dilation radius.  Non-positive values disable it.

    Returns
    -------
    np.ndarray
        ``[N]`` boolean visibility mask.
    """
    u_arr = np.asarray(u)
    v_arr = np.asarray(v)
    z_arr = np.asarray(z, dtype=np.float64)

    if u_arr.size == 0 or v_arr.size == 0 or z_arr.size == 0:
        return np.empty(0, dtype=bool)

    if u_arr.shape != v_arr.shape or u_arr.shape != z_arr.shape:
        raise ValueError("u, v and z must have identical shapes")

    height = int(height)
    width = int(width)
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")

    u_flat = u_arr.reshape(-1)
    v_flat = v_arr.reshape(-1)
    z_flat = z_arr.reshape(-1)

    min_depth = np.full((height, width), np.inf, dtype=np.float64)
    np.minimum.at(min_depth, (v_flat, u_flat), z_flat)

    radius = int(dilate_radius_px)
    if radius > 0:
        min_depth = _sliding_min_1d(min_depth, radius, axis=1)
        min_depth = _sliding_min_1d(min_depth, radius, axis=0)

    keep = z_flat <= (min_depth[v_flat, u_flat] + float(tolerance_m))
    return np.asarray(keep, dtype=bool)


def distance_vote_weight(
    depth_m: np.ndarray, ref_range_m: float = 12.0
) -> np.ndarray:
    """Return a smooth, range-dependent voting weight.

    The weight is ``1 / (1 + (depth / ref_range)**2)``.  It is 1 at zero
    range, 0.5 at ``ref_range_m`` and decreases monotonically afterwards.
    """
    ref_range = float(ref_range_m)
    if ref_range <= 0.0:
        raise ValueError("ref_range_m must be positive")

    depth = np.asarray(depth_m, dtype=np.float32)
    weight = 1.0 / (1.0 + (depth / ref_range) ** 2)
    return np.asarray(weight, dtype=np.float32)


def denoise_isolated_voxel_labels(
    voxel_keys: np.ndarray,
    labels: np.ndarray,
    min_agree_neighbors: int = 4,
    max_self_neighbors: int = 1,
) -> Tuple[np.ndarray, int]:
    """Remove isolated known-class voxels without ever touching Unknown.

    ``voxel_keys`` are ``[N, 3]`` integer grid coordinates.  Keys are shifted
    by one padded cell and encoded as int64 linear indices, so adding a 26-
    neighbour offset can never wrap from one grid axis into another.  The
    sorted codes are queried with ``np.searchsorted``; all voting is vectorised.

    A known voxel is flipped only when its own-class neighbour count is at most
    ``max_self_neighbors`` and exactly one different known class has at least
    ``min_agree_neighbors`` votes and strictly more votes than every other
    known class.  Unknown (0) labels are never changed, and known labels are
    never changed to Unknown.

    Parameters
    ----------
    voxel_keys:
        ``[N, 3]`` int64 grid coordinates.
    labels:
        ``[N]`` uint8 semantic labels (0 = Unknown, 1..8 = known classes).
    min_agree_neighbors:
        Minimum neighbour votes required to accept a replacement class.
    max_self_neighbors:
        Maximum same-class neighbours for a voxel to be considered isolated.

    Returns
    -------
    tuple[np.ndarray, int]
        ``(cleaned_labels_uint8, num_flipped)``.
    """
    keys = np.asarray(voxel_keys, dtype=np.int64)
    labels_arr = np.asarray(labels, dtype=np.uint8)

    if keys.size == 0 or labels_arr.size == 0:
        return np.empty(0, dtype=np.uint8), 0

    if keys.ndim != 2 or keys.shape[1] != 3:
        raise ValueError("voxel_keys must have shape [N, 3]")
    if labels_arr.ndim != 1 or labels_arr.shape[0] != keys.shape[0]:
        raise ValueError("labels must have shape [N]")

    n_voxels = keys.shape[0]
    label_min = keys.min(axis=0)
    rel = keys - label_min + 1
    spans = keys.max(axis=0) - label_min + 3

    # Linear code = x + y*sx + z*sx*sy.  The one-cell padding guarantees that
    # every +/-1 neighbour offset stays inside the encoded range.
    stride_y = int(spans[0])
    stride_z = int(spans[0]) * int(spans[1])
    if stride_z <= 0 or int(spans[2]) > (np.iinfo(np.int64).max // stride_z):
        raise ValueError("voxel grid extent is too large to encode in int64")

    codes = (
        rel[:, 0]
        + rel[:, 1] * stride_y
        + rel[:, 2] * stride_z
    ).astype(np.int64, copy=False)

    order = np.argsort(codes, kind="quicksort")
    sorted_codes = codes[order]
    sorted_labels = labels_arr[order]

    # Only known target voxels can be flipped; unknown voxels are excluded from
    # the candidate rows entirely and therefore cannot be filled.
    known_mask = (labels_arr >= 1) & (labels_arr <= 8)
    known_sorted = known_mask[order]
    known_positions = np.flatnonzero(known_sorted)
    if known_positions.size == 0:
        return labels_arr.copy(), 0

    target_codes = sorted_codes[known_positions]
    target_labels = sorted_labels[known_positions]
    n_known = target_codes.size
    row_ids = np.arange(n_known, dtype=np.intp)

    # counts[:, c-1] is the number of known c-labelled neighbours.
    counts = np.zeros((n_known, 8), dtype=np.uint8)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                offset = dx + dy * stride_y + dz * stride_z
                query = target_codes + offset
                positions = np.searchsorted(sorted_codes, query)
                valid = positions < n_voxels
                clipped = np.minimum(positions, n_voxels - 1)
                found = valid & (sorted_codes[clipped] == query)
                if not np.any(found):
                    continue
                neighbour_labels = sorted_labels[clipped]
                found &= (neighbour_labels >= 1) & (neighbour_labels <= 8)
                if not np.any(found):
                    continue
                vote_rows = row_ids[found]
                vote_cols = (
                    neighbour_labels[found].astype(np.intp) - 1
                )
                counts[vote_rows, vote_cols] += np.uint8(1)

    self_counts = counts[
        row_ids, target_labels.astype(np.intp) - 1
    ]
    best_counts = counts.max(axis=1)
    best_classes = counts.argmax(axis=1).astype(np.intp) + 1
    unique_best = (
        np.count_nonzero(counts == best_counts[:, None], axis=1) == 1
    )

    flip = (
        (self_counts <= int(max_self_neighbors))
        & (best_counts >= int(min_agree_neighbors))
        & unique_best
        & (best_classes != target_labels)
    )
    flipped_row_ids = np.flatnonzero(flip)
    num_flipped = int(flipped_row_ids.size)

    cleaned = labels_arr.copy()
    if num_flipped:
        sorted_indices = known_positions[flipped_row_ids]
        original_indices = order[sorted_indices]
        cleaned[original_indices] = best_classes[flipped_row_ids].astype(
            np.uint8
        )

    return cleaned, num_flipped


def estimate_local_ground_z(
    xyz: np.ndarray,
    cell_m: float = 10.0,
    percentile: float = 5.0,
    min_cell_points: int = 20,
) -> np.ndarray:
    """Estimate a relative local ground height for every input point.

    Points are bucketed into square XY cells of side ``cell_m``.  For a cell
    holding at least ``min_cell_points`` points, the ground height is the
    ``percentile``-th percentile of its Z values.  Sparse cells fall back to
    the global Z percentile so that isolated observations do not invent a
    local ground from too few samples.

    The implementation is pure NumPy (1.17+): points are sorted by cell with
    ``np.lexsort`` and grouped with ``np.unique(return_index=True,
    return_counts=True)``.  Python loop iterations scale with the number of
    non-empty cells, never with the number of points.

    Parameters
    ----------
    xyz:
        ``[N, 3]`` float point coordinates in metres.
    cell_m:
        XY cell side length in metres.  Must be positive.
    percentile:
        Per-cell Z percentile in ``[0, 100]`` used as the ground height.
    min_cell_points:
        Minimum number of points for a cell to provide its own ground height.

    Returns
    -------
    np.ndarray
        ``[N]`` float64 local ground height aligned with ``xyz``.
    """
    arr = np.asarray(xyz, dtype=np.float64)
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("xyz must have shape [N, 3]")

    cell = float(cell_m)
    if not np.isfinite(cell) or cell <= 0.0:
        raise ValueError("cell_m must be positive and finite")
    pct = float(percentile)
    if not np.isfinite(pct) or not 0.0 <= pct <= 100.0:
        raise ValueError("percentile must be within [0, 100]")
    min_points = int(min_cell_points)
    if min_points < 1:
        min_points = 1

    n_points = arr.shape[0]
    z = arr[:, 2]

    # Integer XY cell indices.  Sorting by (cell_x, cell_y) makes every cell a
    # contiguous run in the sorted arrays, so the only Python loop below runs
    # once per non-empty cell.
    cells = np.floor(arr[:, :2] / cell).astype(np.int64)
    order = np.lexsort((cells[:, 1], cells[:, 0]))
    cells_sorted = cells[order]
    z_sorted = z[order]

    _unique_cells, cell_starts, cell_counts = np.unique(
        cells_sorted, axis=0, return_index=True, return_counts=True
    )

    global_ground_z = float(np.percentile(z, pct))
    ground_sorted = np.empty(n_points, dtype=np.float64)
    for start, count in zip(cell_starts, cell_counts):
        start = int(start)
        count = int(count)
        if count >= min_points:
            ground_sorted[start : start + count] = np.percentile(
                z_sorted[start : start + count], pct
            )
        else:
            ground_sorted[start : start + count] = global_ground_z

    ground_z = np.empty(n_points, dtype=np.float64)
    ground_z[order] = ground_sorted
    return ground_z


def apply_height_prior_to_votes(
    xyz: np.ndarray,
    votes: np.ndarray,
    scores: np.ndarray,
    class_ids: Sequence[int],
    ground_max_h_m: float = 2.5,
    vehicle_max_h_m: float = 3.2,
    cell_m: float = 10.0,
    ground_class_ids: Sequence[int] = (1, 5, 6),
    vehicle_class_ids: Sequence[int] = (7,),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Suppress ground/vehicle votes that float implausibly far above ground.

    For every point the relative height above the local ground is
    ``h_ag = z - estimate_local_ground_z(xyz)``.  Ground classes are rejected
    when ``h_ag`` exceeds ``ground_max_h_m`` and vehicle classes when it
    exceeds ``vehicle_max_h_m``.  Rejected voxel-class entries have their vote
    count and score set to zero.  Every other class column is left untouched;
    in particular Unknown (0) is never written.

    Input arrays are copied first and are never modified in place.

    Parameters
    ----------
    xyz:
        ``[N, 3]`` float point coordinates in metres.
    votes:
        ``[N, C]`` integer vote counts.
    scores:
        ``[N, C]`` per-class scores.
    class_ids:
        Length-``C`` integer class id for each column.
    ground_max_h_m:
        Maximum above-ground height for ``ground_class_ids``.
    vehicle_max_h_m:
        Maximum above-ground height for ``vehicle_class_ids``.
    cell_m:
        XY cell side forwarded to :func:`estimate_local_ground_z`.
    ground_class_ids:
        Class ids treated as ground (default Road/Sidewalk/...).
    vehicle_class_ids:
        Class ids treated as vehicles.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, int]
        ``(filtered_votes, filtered_scores, filtered_observations,
        suppressed_entries)`` where observations are the uint32 row sums of
        the filtered votes and ``suppressed_entries`` counts non-empty
        voxel-class entries that were zeroed.
    """
    xyz_arr = np.asarray(xyz, dtype=np.float64)
    filtered_votes = np.array(votes, copy=True)
    filtered_scores = np.array(scores, copy=True)

    if filtered_votes.ndim != 2:
        raise ValueError("votes must have shape [N, C]")
    if filtered_scores.shape != filtered_votes.shape:
        raise ValueError("scores must have the same shape as votes")
    if xyz_arr.size and (
        xyz_arr.ndim != 2 or xyz_arr.shape[1] != 3
    ):
        raise ValueError("xyz must have shape [N, 3]")
    if xyz_arr.size and xyz_arr.shape[0] != filtered_votes.shape[0]:
        raise ValueError("xyz and votes must contain the same number of points")

    classes = np.asarray(class_ids)
    if classes.ndim != 1 or classes.size != filtered_votes.shape[1]:
        raise ValueError("class_ids must have one entry per vote column")

    if filtered_votes.size == 0 or xyz_arr.size == 0:
        observations = np.sum(
            filtered_votes, axis=1, dtype=np.uint32
        )
        return filtered_votes, filtered_scores, observations, 0

    ground_z = estimate_local_ground_z(xyz_arr, cell_m=cell_m)
    global_p = float(np.percentile(xyz_arr[:, 2], 5.0))
    ground_z = np.maximum(ground_z, global_p - 1.25)
    h_ag = xyz_arr[:, 2] - ground_z

    is_ground_col = np.isin(classes, np.asarray(ground_class_ids))
    is_vehicle_col = np.isin(classes, np.asarray(vehicle_class_ids))

    # Column masks are [1, C]; the height tests are [N, 1].  Broadcast to the
    # exact voxel-class entries to clear without touching any other column.
    suppress = (h_ag[:, None] > float(ground_max_h_m)) & is_ground_col[None, :]
    suppress |= (
        (h_ag[:, None] > float(vehicle_max_h_m)) & is_vehicle_col[None, :]
    )

    if np.any(suppress):
        had_signal = (filtered_votes != 0) | (filtered_scores != 0)
        suppressed_entries = int(np.count_nonzero(suppress & had_signal))
        filtered_votes[suppress] = 0
        filtered_scores[suppress] = 0.0
    else:
        suppressed_entries = 0

    filtered_observations = np.sum(
        filtered_votes, axis=1, dtype=np.uint32
    )
    return (
        filtered_votes,
        filtered_scores,
        filtered_observations,
        suppressed_entries,
    )


def _encode_padded_voxel_keys(keys: np.ndarray) -> Tuple[np.ndarray, int, int]:
    """Encode ``[N, 3]`` int64 voxel keys into padded linear int64 codes."""
    label_min = keys.min(axis=0)
    rel = keys - label_min + 1
    spans = keys.max(axis=0) - label_min + 3
    stride_y = int(spans[0])
    stride_z = int(spans[0]) * int(spans[1])
    if stride_z <= 0 or int(spans[2]) > (np.iinfo(np.int64).max // stride_z):
        raise ValueError("voxel grid extent is too large to encode in int64")
    codes = (
        rel[:, 0]
        + rel[:, 1] * stride_y
        + rel[:, 2] * stride_z
    ).astype(np.int64, copy=False)
    return codes, stride_y, stride_z


def filter_isolated_geometry_voxels(
    voxel_keys: np.ndarray,
    point_counts: np.ndarray,
    min_neighbors: int = 3,
    max_point_count_to_filter: int = 1,
    coarse_scale: int = 2,
) -> Tuple[np.ndarray, int]:
    """Identify isolated weak-hit stray voxels via coarse-grid 3x3x3 ROR.

    Voxels are grouped into ``coarse_scale``-cell blocks (e.g. ``2 * 0.08 m =
    0.16 m`` -> 3x3x3 neighbourhood covers ~0.24 m radius) so continuous
    surfaces with 10-15 cm LiDAR scanline spacing are preserved while stray
    mid-air, underground, or far-fringe single-hit speckles are dropped.

    A voxel is dropped only when BOTH:
      1. ``point_counts[i] <= max_point_count_to_filter`` (weak hit), and
      2. The total count of other occupied voxels in its coarse 3x3x3
         neighbourhood is strictly less than ``min_neighbors``.

    Returns
    -------
    tuple[np.ndarray, int]
        ``(keep_mask_bool, num_removed)``.
    """
    keys = np.asarray(voxel_keys, dtype=np.int64)
    counts = np.asarray(point_counts)
    if keys.size == 0:
        return np.empty(0, dtype=bool), 0
    if keys.ndim != 2 or keys.shape[1] != 3:
        raise ValueError("voxel_keys must have shape [N, 3]")
    if counts.ndim != 1 or counts.shape[0] != keys.shape[0]:
        raise ValueError("point_counts must have shape [N]")

    min_nb = int(min_neighbors)
    max_pc = int(max_point_count_to_filter)
    c_scale = max(1, int(coarse_scale))
    n_voxels = keys.shape[0]
    if min_nb <= 0 or max_pc <= 0:
        return np.ones(n_voxels, dtype=bool), 0

    coarse_keys = keys if c_scale == 1 else np.floor_divide(keys, c_scale)
    codes, stride_y, stride_z = _encode_padded_voxel_keys(coarse_keys)
    uniq_codes, inv, cell_counts = np.unique(
        codes, return_inverse=True, return_counts=True
    )
    n_cells = uniq_codes.size

    nbr_sum = cell_counts.astype(np.int32).copy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                query = uniq_codes + (dx + dy * stride_y + dz * stride_z)
                pos = np.searchsorted(uniq_codes, query)
                valid = pos < n_cells
                clipped = np.minimum(pos, n_cells - 1)
                found = valid & (uniq_codes[clipped] == query)
                if np.any(found):
                    nbr_sum[found] += cell_counts[clipped[found]]

    other_neighbors = nbr_sum[inv] - 1
    keep = (counts > max_pc) | (other_neighbors >= min_nb)
    num_removed = int(n_voxels - int(np.count_nonzero(keep)))
    return keep, num_removed


def filter_underground_voxels(
    xyz: np.ndarray,
    max_below_ground_m: float = 0.55,
    cell_m: float = 10.0,
    percentile: float = 10.0,
) -> Tuple[np.ndarray, int]:
    """Reject underground penetration / drift voxels well below local ground.

    Estimates local ground Z per ``cell_m`` square XY cell (floored against
    ``global_p10 - 0.5 m`` so a fringe cell made solely of underground drift
    points cannot pull its own ground reference down). Any voxel with
    ``z < ground_ref - max_below_ground_m`` is removed.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.size == 0:
        return np.empty(0, dtype=bool), 0
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("xyz must have shape [N, 3]")
    margin = float(max_below_ground_m)
    if not np.isfinite(margin) or margin <= 0.0:
        return np.ones(pts.shape[0], dtype=bool), 0

    local_g = estimate_local_ground_z(pts, cell_m=cell_m, percentile=percentile)
    global_p = float(np.percentile(pts[:, 2], percentile))
    # Clamp local_g both below (prevent drift-only cells dragging floor down)
    # and above (prevent tall-building-only cells lifting ground ref above real ground).
    upper_cap = global_p + min(0.20, margin * 0.40)
    ground_ref = np.clip(local_g, global_p - 0.5, upper_cap)
    keep = pts[:, 2] >= (ground_ref - margin)
    num_removed = int(pts.shape[0] - int(np.count_nonzero(keep)))
    return keep, num_removed


def smooth_semantic_voxel_labels(
    voxel_keys: np.ndarray,
    labels: np.ndarray,
    observations: np.ndarray = None,
    confidence: np.ndarray = None,
    min_agree_neighbors: int = 5,
    margin: int = 2,
    max_obs_to_smooth: int = 2,
    max_conf_to_smooth: float = 0.72,
    passes: int = 1,
) -> Tuple[np.ndarray, int]:
    """Smooth low-observation/low-confidence boundary salt-and-pepper labels.

    Only known-class voxels (1..8) that are weakly observed (``observations <=
    max_obs_to_smooth`` or ``confidence <= max_conf_to_smooth``) may be updated
    to a strongly dominant neighbouring known class (at least
    ``min_agree_neighbors`` votes and at least ``self_neighbors + margin``).
    Unknown (0) voxels are never filled or modified.

    Returns
    -------
    tuple[np.ndarray, int]
        ``(smoothed_labels_uint8, total_voxels_changed)``.
    """
    keys = np.asarray(voxel_keys, dtype=np.int64)
    labels_arr = np.asarray(labels, dtype=np.uint8)
    if keys.size == 0 or labels_arr.size == 0 or int(passes) <= 0:
        return labels_arr.copy(), 0
    if keys.ndim != 2 or keys.shape[1] != 3:
        raise ValueError("voxel_keys must have shape [N, 3]")
    if labels_arr.ndim != 1 or labels_arr.shape[0] != keys.shape[0]:
        raise ValueError("labels must have shape [N]")

    n_voxels = keys.shape[0]
    eligible = (labels_arr >= 1) & (labels_arr <= 8)
    weak = np.zeros(n_voxels, dtype=bool)
    has_filter = False
    if observations is not None:
        obs_arr = np.asarray(observations)
        if obs_arr.shape != (n_voxels,):
            raise ValueError("observations must have shape [N]")
        weak |= obs_arr <= int(max_obs_to_smooth)
        has_filter = True
    if confidence is not None:
        conf_arr = np.asarray(confidence, dtype=np.float32)
        if conf_arr.shape != (n_voxels,):
            raise ValueError("confidence must have shape [N]")
        weak |= conf_arr <= float(max_conf_to_smooth)
        has_filter = True
    if has_filter:
        eligible &= weak

    if not np.any(eligible):
        return labels_arr.copy(), 0

    codes, stride_y, stride_z = _encode_padded_voxel_keys(keys)
    order = np.argsort(codes, kind="quicksort")
    sorted_codes = codes[order]
    sorted_labels = labels_arr[order].copy()
    cand_positions = np.flatnonzero(eligible[order])
    cand_codes = sorted_codes[cand_positions]
    n_cand = cand_codes.size
    row_ids = np.arange(n_cand, dtype=np.intp)

    # Precompute neighbour indices once across all passes for speed.
    neighbor_slots = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                query = cand_codes + (dx + dy * stride_y + dz * stride_z)
                pos = np.searchsorted(sorted_codes, query)
                valid = pos < n_voxels
                clipped = np.minimum(pos, n_voxels - 1)
                found = valid & (sorted_codes[clipped] == query)
                if np.any(found):
                    neighbor_slots.append((row_ids[found], clipped[found]))

    min_agree = int(min_agree_neighbors)
    req_margin = int(margin)
    total_changed = 0
    for _ in range(int(passes)):
        counts = np.zeros((n_cand, 8), dtype=np.uint8)
        for rows, nbr_idx in neighbor_slots:
            nbr_lbl = sorted_labels[nbr_idx]
            known = (nbr_lbl >= 1) & (nbr_lbl <= 8)
            if np.any(known):
                counts[rows[known], nbr_lbl[known].astype(np.intp) - 1] += np.uint8(1)
        cur_lbl = sorted_labels[cand_positions]
        self_counts = counts[row_ids, cur_lbl.astype(np.intp) - 1]
        best_counts = counts.max(axis=1)
        best_classes = counts.argmax(axis=1).astype(np.intp) + 1
        unique_best = np.count_nonzero(counts == best_counts[:, None], axis=1) == 1
        flip = (
            (best_counts >= min_agree)
            & (best_counts >= (self_counts.astype(np.int32) + req_margin))
            & unique_best
            & (best_classes != cur_lbl)
        )
        n_flip = int(np.count_nonzero(flip))
        if n_flip == 0:
            break
        sorted_labels[cand_positions[flip]] = best_classes[flip].astype(np.uint8)
        total_changed += n_flip

    cleaned = labels_arr.copy()
    if total_changed:
        cleaned[order] = sorted_labels
    return cleaned, total_changed
