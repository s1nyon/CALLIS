#!/usr/bin/env python3
"""Pure-NumPy helpers shared by the Callis 3-D semantic fusion tools.

This module deliberately has no ROS, torch, matplotlib or PIL dependency so the
offline fusion/merge policy can be unit tested on a host machine.  It contains:

* the height-stratified Unknown diagnostics used by both ``fuse_semantic_classes``
  and ``merge_semantic_maps``;
* label finalisation for the legacy confidence/vote maps and for full-softmax
  probability maps, including single-view confidence gating;
* small class-config helpers.

Keeping these functions in one place guarantees that the single-run fusion and
the multi-run merge apply exactly the same thresholds and tie policy.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

#: Height strata requested by the Phase 3 honest-Unknown diagnostics.  The
#: 2.5 m / 6.9 m cut points separate ground/low clutter, the mid facade band and
#: the volume above the 7 m AGL forward-down camera's useful frustum.
HEIGHT_STRATA = (
    ("ground_and_low_z_le_2_5m", None, 2.5),
    ("mid_facade_2_5_to_6_9m", 2.5, 6.9),
    ("above_uav_roof_z_gt_6_9m", 6.9, None),
)

#: Legacy tie tolerance used by ``choose_labels`` in both fusion generations.
TIE_ATOL = 1e-6


def _fraction(numerator, denominator):
    denominator = int(denominator)
    return float(numerator) / denominator if denominator else 0.0


def _summarise_mask(xyz, labels, mask, class_ids):
    selected = labels[mask]
    voxel_count = int(len(selected))
    unknown = int(np.count_nonzero(selected == 0))
    counts = {str(cid): int(np.count_nonzero(selected == cid)) for cid in [0] + list(class_ids)}
    return {
        "voxel_count": voxel_count,
        "labeled_voxels": int(voxel_count - unknown),
        "unknown_voxels": unknown,
        "unknown_count": unknown,
        "unknown_fraction": _fraction(unknown, voxel_count),
        "labeled_fraction": _fraction(voxel_count - unknown, voxel_count),
        "class_voxel_count": counts,
        "class_counts": counts,
        "class_fraction": {
            cid: _fraction(count, voxel_count) for cid, count in counts.items()
        },
        "z_min_m": (float(xyz[mask, 2].min()) if voxel_count else None),
        "z_max_m": (float(xyz[mask, 2].max()) if voxel_count else None),
    }


def height_stratified_unknown_diagnostics(xyz, labels, class_ids):
    """Return total and per-height-band Unknown/class diagnostics.

    Parameters
    ----------
    xyz : array-like, shape ``[N, 3]``
        Voxel representative centres in the common map frame.
    labels : array-like, shape ``[N]``
        Final stable semantic IDs; ``0`` is Unknown.
    class_ids : iterable of int
        Trainable class IDs present as score columns (excluding Unknown).

    The return value has the form::

        {
          "total": {...},
          "ground_and_low_z_le_2_5m": {...},
          "mid_facade_2_5_to_6_9m": {...},
          "above_uav_roof_z_gt_6_9m": {...},
        }

    Every entry reports ``voxel_count``, ``unknown_voxels``,
    ``unknown_fraction``, ``labeled_voxels``, ``labeled_fraction``,
    ``class_voxel_count`` and ``class_fraction``.  Empty bands report zero
    voxels and ``0.0`` fractions rather than NaN.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.uint8)
    class_ids = [int(cid) for cid in class_ids]
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must have shape [N, 3]")
    if labels.ndim != 1 or len(labels) != len(xyz):
        raise ValueError("labels must have shape [N] matching xyz")
    if not class_ids:
        raise ValueError("class_ids must not be empty")

    report = {"total": _summarise_mask(xyz, labels, np.ones(len(labels), dtype=bool), class_ids)}
    for name, lower, upper in HEIGHT_STRATA:
        mask = np.ones(len(labels), dtype=bool)
        if lower is not None:
            mask &= xyz[:, 2] > float(lower)
        if upper is not None:
            mask &= xyz[:, 2] <= float(upper)
        report[name] = _summarise_mask(xyz, labels, mask, class_ids)
    return report


def _validate_finalize_inputs(scores, observations, class_ids):
    scores = np.asarray(scores, dtype=np.float64)
    observations = np.asarray(observations)
    class_ids = np.asarray([int(cid) for cid in class_ids], dtype=np.uint8)
    if scores.ndim != 2:
        raise ValueError("class scores must have shape [N, C]")
    if observations.ndim != 1 or len(observations) != len(scores):
        raise ValueError("observations must have shape [N] matching scores")
    if scores.shape[1] != len(class_ids):
        raise ValueError(
            f"score columns ({scores.shape[1]}) differ from class_ids ({len(class_ids)})"
        )
    if len(np.unique(class_ids)) != len(class_ids):
        raise ValueError("class_ids contain duplicates")
    if np.any(observations < 0):
        raise ValueError("observations must be non-negative")
    return scores, observations.astype(np.int64, copy=False), class_ids


def _finalise(scores, confidence, evidence, observations, class_ids, min_views,
              map_min_confidence=None, single_view_min_confidence=None):
    """Apply min-view, single-view and map-confidence gates to winning scores."""
    if int(min_views) < 1:
        raise ValueError("min_views must be positive")
    if map_min_confidence is not None and not 0.0 <= float(map_min_confidence) <= 1.0:
        raise ValueError("map_min_confidence must be within [0, 1]")
    if single_view_min_confidence is not None and not (
            0.0 <= float(single_view_min_confidence) <= 1.0):
        raise ValueError("single_view_min_confidence must be within [0, 1]")

    scores, observations, class_ids = _validate_finalize_inputs(
        scores, observations, class_ids)
    n_voxels, n_classes = scores.shape
    best_index = np.argmax(scores, axis=1)
    best_score = scores[np.arange(n_voxels), best_index]
    tie_count = np.isclose(
        scores, best_score[:, None], rtol=0.0, atol=TIE_ATOL).sum(axis=1)
    tied = tie_count != 1
    valid_evidence = np.asarray(evidence, dtype=bool) & ~tied

    single = observations == 1
    threshold = None if single_view_min_confidence is None else float(single_view_min_confidence)

    if threshold is None:
        eligible = observations >= int(min_views)
        gate_ok = np.ones(n_voxels, dtype=bool)
        rejected_confidence = np.zeros(n_voxels, dtype=bool)
    else:
        gate_ok = valid_evidence & (confidence >= threshold)
        # A single-view voxel is accepted only through the explicit gate, even
        # when --min-views is 1.  Multi-view voxels keep the normal min-view rule.
        eligible = ((observations >= int(min_views)) & ~single) | (single & gate_ok)
        rejected_confidence = single & valid_evidence & ~gate_ok

    if map_min_confidence is not None and float(map_min_confidence) > 0.0:
        map_gate_ok = confidence >= float(map_min_confidence)
        eligible &= map_gate_ok
        rejected_map_confidence = single & valid_evidence & gate_ok & ~map_gate_ok
    else:
        rejected_map_confidence = np.zeros(n_voxels, dtype=bool)

    accepted = eligible & valid_evidence
    labels = np.zeros(n_voxels, dtype=np.uint8)
    out_confidence = np.zeros(n_voxels, dtype=np.float32)
    labels[accepted] = class_ids[best_index[accepted]]
    out_confidence[accepted] = confidence[accepted].astype(np.float32)

    stats = {
        "single_view_acceptance_enabled": threshold is not None,
        "minimum_single_view_confidence": threshold,
        "single_view_total": int(np.count_nonzero(single)),
        "single_view_accepted": int(np.count_nonzero(accepted & single)),
        "single_view_rejected_by_confidence": int(np.count_nonzero(rejected_confidence)),
        "single_view_rejected_by_map_confidence": int(np.count_nonzero(rejected_map_confidence)),
        "single_view_rejected_tie": int(np.count_nonzero(single & tied)),
        "single_view_rejected_no_evidence": int(np.count_nonzero(single & ~valid_evidence & ~tied)),
        "single_view_rejected_by_min_views": int(np.count_nonzero(
            single & valid_evidence & ~accepted & ~rejected_confidence
            & ~rejected_map_confidence)),
    }
    return labels, out_confidence, stats


def finalize_vote_labels(votes, confidence_sum, observations, class_ids, min_views,
                         map_min_confidence=None, single_view_min_confidence=None):
    """Legacy vote/confidence map finalisation with optional single-view gate.

    ``confidence`` is the legacy winning-class mean confidence
    (``winning_confidence_sum / winning_vote_count``), not a normalised
    posterior.  Ties within ``TIE_ATOL`` remain Unknown, exactly as the legacy
    ``choose_labels`` implementation.
    """
    votes = np.asarray(votes, dtype=np.float64)
    confidence_sum = np.asarray(confidence_sum, dtype=np.float64)
    observations = np.asarray(observations)
    if votes.shape != confidence_sum.shape:
        raise ValueError("votes and confidence_sum shapes differ")
    if votes.ndim != 2:
        raise ValueError("votes must have shape [N, C]")
    if observations.ndim != 1 or len(observations) != len(votes):
        raise ValueError("observations must have shape [N]")
    class_ids = np.asarray([int(cid) for cid in class_ids], dtype=np.uint8)
    if votes.shape[1] != len(class_ids):
        raise ValueError("vote columns differ from class_ids")

    best_index = np.argmax(confidence_sum, axis=1)
    best_sum = confidence_sum[np.arange(len(votes)), best_index]
    winning_votes = votes[np.arange(len(votes)), best_index]
    confidence = np.divide(
        best_sum, np.maximum(winning_votes, 1.0), out=np.zeros_like(best_sum),
        where=winning_votes > 0)
    evidence = (winning_votes > 0) & (best_sum > 0.0)
    return _finalise(
        confidence_sum, confidence, evidence, observations, class_ids, min_views,
        map_min_confidence=map_min_confidence,
        single_view_min_confidence=single_view_min_confidence)


def finalize_probability_labels(class_scores, observations, class_ids, min_views,
                                map_min_confidence=None,
                                single_view_min_confidence=None):
    """Argmax accumulated softmax vectors with a normalised posterior confidence.

    ``class_scores`` is the sum of per-frame softmax probability vectors.  The
    winning confidence is ``winning_score / total_score_sum``; a voxel with a
    non-positive total, or an exact/tolerance tie, remains Unknown.  This is the
    probability-level merge policy shared by ``fuse_semantic_classes.py`` and
    ``merge_semantic_maps.py``.
    """
    class_scores = np.asarray(class_scores, dtype=np.float64)
    observations = np.asarray(observations)
    class_ids = np.asarray([int(cid) for cid in class_ids], dtype=np.uint8)
    if class_scores.ndim != 2:
        raise ValueError("class_scores must have shape [N, C]")
    total = class_scores.sum(axis=1)
    best_index = np.argmax(class_scores, axis=1)
    best_score = class_scores[np.arange(len(class_scores)), best_index]
    confidence = np.divide(
        best_score, total, out=np.zeros_like(best_score), where=total > 1e-12)
    evidence = total > 1e-12
    return _finalise(
        class_scores, confidence, evidence, observations, class_ids, min_views,
        map_min_confidence=map_min_confidence,
        single_view_min_confidence=single_view_min_confidence)


def load_class_config(path):
    """Load the stable taxonomy and return ``(config, active_class_ids)``."""
    path = Path(path)
    config = json.loads(path.read_text(encoding="utf-8"))
    rows = config.get("classes")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: no classes list")
    active = sorted(
        (row for row in rows if row.get("trainable")),
        key=lambda row: int(row["train_index"]))
    if not active:
        raise ValueError(f"{path}: no trainable classes")
    class_ids = [int(row["id"]) for row in active]
    if len(set(class_ids)) != len(class_ids):
        raise ValueError(f"{path}: duplicate trainable class ids")
    if any(cid < 0 or cid > 255 for cid in class_ids):
        raise ValueError(f"{path}: trainable class ids must fit uint8")
    return config, class_ids


def class_palette(config):
    """Return ``{class_id: [r, g, b]}`` from a stable taxonomy config."""
    palette = {}
    for row in config.get("classes", []):
        color = str(row.get("color", "#888888")).lstrip("#")
        palette[int(row["id"])] = [int(color[index:index + 2], 16) for index in (0, 2, 4)]
    return palette