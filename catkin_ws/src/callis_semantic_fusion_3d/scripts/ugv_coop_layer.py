"""Persistent UGV geometry/semantics for air-ground 3D semantic fusion.

This module is intentionally ROS-free and NumPy-only.  It keeps the UGV
contribution alive independently of the UAV map so that a later GNSS
reassembly of the aerial map can merge both sources without losing semantic
votes observed only from the ground.

Voxel keys use the same 21-bit-per-axis packing as ``live_semantic_fusion.py``::

    offset = 1 << 20
    key = ((ix + offset) << 42) | ((iy + offset) << 21) | (iz + offset)

The resulting non-negative 63-bit integers fit exactly in ``int64`` and are
valid dict keys for the persistent row index.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np


_CALLIS_CORE_SRC = Path(__file__).resolve().parents[2] / "callis_core" / "src"
if _CALLIS_CORE_SRC.is_dir() and str(_CALLIS_CORE_SRC) not in sys.path:
    sys.path.insert(0, str(_CALLIS_CORE_SRC))

from callis_core.contracts import SOURCE_BOTH, SOURCE_UAV, SOURCE_UGV
from callis_core.geometry import (
    VOXEL_KEY_BITS as _PACK_AXIS_BITS,
    VOXEL_KEY_MASK as _PACK_AXIS_MASK,
    VOXEL_KEY_OFFSET as _PACK_AXIS_BIAS,
    pack_voxel_keys as _core_pack_voxel_keys,
    quat_to_rot as _core_quat_to_rot,
    unpack_voxel_keys as _core_unpack_voxel_keys,
)

# Crisp source-visualisation palette.  Index order is a compact lookup table
# for 0/other, UAV, UGV, BOTH.
_SOURCE_RGB = np.asarray(
    [
        [100, 116, 139],  # other / unknown source: slate
        [56, 189, 248],   # SOURCE_UAV: crisp cyan-blue
        [251, 146, 60],   # SOURCE_UGV: vibrant amber-orange
        [52, 211, 153],   # SOURCE_BOTH: bright emerald-green
    ],
    dtype=np.uint8,
)

_PACK_AXIS_MIN = -_PACK_AXIS_BIAS
_PACK_AXIS_MAX = _PACK_AXIS_BIAS - 1
_UINT16_MAX = int(np.iinfo(np.uint16).max)
_UINT32_MAX = int(np.iinfo(np.uint32).max)
_INT16_MAX = int(np.iinfo(np.int16).max)

# Anchor-keyframe retention.  Old entries are dropped first so the persistent
# store never grows without bound during long ground missions.
_MAX_UGV_KEYFRAMES = 400
_MAX_UGV_SEM_KEYFRAMES = 1200

# GNSS keyframes older than this are considered unrelated to a UGV keyframe.
_STAMP_MATCH_TOLERANCE_NS = 10_000_000_000


# ---------------------------------------------------------------------------
# Local semantic helper import (works as a package, a script, or via pytest)
# ---------------------------------------------------------------------------
try:
    from . import semantic_fusion_utils as _fusion_utils
except (ImportError, ValueError):
    try:
        import semantic_fusion_utils as _fusion_utils
    except ImportError:
        _HERE = Path(__file__).resolve().parent
        if str(_HERE) not in sys.path:
            sys.path.insert(0, str(_HERE))
        import semantic_fusion_utils as _fusion_utils


def _finalize_labels(
    votes: np.ndarray,
    scores: np.ndarray,
    observations: np.ndarray,
    class_ids: Sequence[int],
    min_views: int,
    single_view_min_confidence: Optional[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Run the canonical vote finaliser and normalise output dtypes."""
    labels, confidence, _ = _fusion_utils.finalize_vote_labels(
        votes,
        scores,
        observations,
        class_ids,
        int(min_views),
        single_view_min_confidence=single_view_min_confidence,
    )
    return (
        np.asarray(labels, dtype=np.uint8),
        np.asarray(confidence, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Source-mask visualisation
# ---------------------------------------------------------------------------
def source_mask_to_rgb(source_mask_u8: Any) -> np.ndarray:
    """Map a uint8 source bitmask to the fixed source-visualisation RGB.

    ``SOURCE_UAV`` is cyan-blue, ``SOURCE_UGV`` amber-orange, ``SOURCE_BOTH``
    emerald-green and every other value (including 0) slate.  A scalar input
    returns ``[3]``; an array input returns ``[N, 3]`` (or the leading shape
    plus a final RGB axis).
    """
    values = np.asarray(source_mask_u8)
    scalar = values.ndim == 0
    flat = values.reshape(-1).astype(np.int64, copy=False)

    lookup = np.zeros(4, dtype=np.int64)
    lookup[1] = 1
    lookup[2] = 2
    lookup[3] = 3
    in_range = (flat >= 0) & (flat <= 3)
    indices = np.zeros(flat.shape, dtype=np.int64)
    indices[in_range] = lookup[flat[in_range]]

    rgb = _SOURCE_RGB[indices]
    if scalar:
        return rgb[0].copy()
    return np.ascontiguousarray(rgb.reshape(values.shape + (3,)), dtype=np.uint8)


# ---------------------------------------------------------------------------
# 21-bit-per-axis packed voxel keys
# ---------------------------------------------------------------------------
def _validate_key_axes(keys_n3: np.ndarray) -> None:
    if keys_n3.size == 0:
        return
    if int(keys_n3.min()) < _PACK_AXIS_MIN or int(keys_n3.max()) > _PACK_AXIS_MAX:
        raise ValueError(
            "voxel-axis coordinates exceed the 21-bit packing range "
            f"[{_PACK_AXIS_MIN}, {_PACK_AXIS_MAX}]"
        )


def _pack_voxel_keys(keys_n3: np.ndarray) -> list:
    """Pack an ``[N, 3]`` integer key array into Python int keys.

    Delegates bit-packing to :func:`callis_core.geometry.pack_voxel_keys`.
    Out-of-range axes raise ``ValueError`` rather than silently truncating.
    """
    keys = np.asarray(keys_n3, dtype=np.int64)
    if keys.size == 0:
        return []
    if keys.ndim != 2 or keys.shape[1] != 3:
        raise ValueError("voxel keys must have shape [N, 3]")
    _validate_key_axes(keys)
    return _core_pack_voxel_keys(keys[:, 0], keys[:, 1], keys[:, 2]).tolist()


def pack_voxel_keys(voxel_keys_k3: np.ndarray) -> np.ndarray:
    """Public vectorised variant returning an ``int64 [N]`` array."""
    keys = np.asarray(voxel_keys_k3, dtype=np.int64)
    if keys.size == 0:
        return np.empty(0, dtype=np.int64)
    if keys.ndim != 2 or keys.shape[1] != 3:
        raise ValueError("voxel keys must have shape [N, 3]")
    _validate_key_axes(keys)
    return np.ascontiguousarray(
        _core_pack_voxel_keys(keys[:, 0], keys[:, 1], keys[:, 2]),
        dtype=np.int64,
    )


def unpack_voxel_keys(packed_keys: Any) -> np.ndarray:
    """Decode packed keys back to ``[N, 3]`` voxel-axis coordinates."""
    packed = np.asarray(packed_keys, dtype=np.int64)
    scalar = packed.ndim == 0
    flat = packed.reshape(-1)
    ix, iy, iz = _core_unpack_voxel_keys(flat)
    decoded = np.stack((ix, iy, iz), axis=1).astype(np.int64, copy=False)
    if scalar:
        return decoded[0]
    return decoded.reshape(packed.shape + (3,))


def _coerce_key_input(
    raw_keys: Any, n_expected: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(keys_n3, packed_keys)`` from either 3-D keys or packed keys."""
    raw = np.asarray(raw_keys)
    if raw.size == 0:
        return (
            np.empty((0, 3), dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )

    if raw.ndim == 1:
        packed = raw.astype(np.int64, copy=False)
        keys = unpack_voxel_keys(packed)
    elif raw.ndim == 2 and raw.shape[1] == 3:
        keys = raw.astype(np.int64, copy=False)
        packed = pack_voxel_keys(keys)
    else:
        raise ValueError("voxel keys must be [N, 3] or a packed [N] array")

    if n_expected is not None and len(keys) != int(n_expected):
        raise ValueError(
            f"voxel key count {len(keys)} differs from expected {n_expected}"
        )
    _validate_key_axes(keys)
    return (
        np.ascontiguousarray(keys, dtype=np.int64),
        np.ascontiguousarray(packed, dtype=np.int64),
    )


# ---------------------------------------------------------------------------
# Palette / array helpers used by merge_with_uav_arrays
# ---------------------------------------------------------------------------
def _palette_lut(palette: Any, class_ids: Sequence[int]) -> np.ndarray:
    """Build a 256-row class-id -> RGB lookup from common palette forms."""
    fallback = _SOURCE_RGB[0]
    lut = np.empty((256, 3), dtype=np.uint8)
    lut[:] = fallback

    if isinstance(palette, Mapping):
        for class_id, color in palette.items():
            try:
                cid = int(class_id)
                rgb = np.asarray(color, dtype=np.uint8).reshape(3)
            except (TypeError, ValueError):
                continue
            if 0 <= cid < 256:
                lut[cid] = rgb
        return lut

    colors = np.asarray(palette)
    if colors.ndim == 1 and colors.size >= 3:
        colors = colors.reshape(1, -1)
    if colors.ndim != 2 or colors.shape[1] < 3:
        raise ValueError("palette must be [N, 3], a class->RGB dict, or (256, 3)")
    colors = np.asarray(colors[:, :3], dtype=np.uint8)

    ids = np.asarray([int(cid) for cid in class_ids], dtype=np.int64)
    n_rows = colors.shape[0]
    max_id = int(ids.max()) if ids.size else -1

    if n_rows >= 256:
        lut[:] = colors[:256]
    elif n_rows > max_id:
        # Class-id-indexed palette (the live fusion convention).
        lut[:n_rows] = colors
    elif n_rows == len(ids):
        # Compact class-column palette.
        for column, cid in enumerate(ids):
            if 0 <= cid < 256:
                lut[cid] = colors[column]
    else:
        lut[: min(n_rows, 256)] = colors[: min(n_rows, 256)]
    return lut


def _colors_for_labels(lut: np.ndarray, labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.uint8)
    return np.ascontiguousarray(lut[labels], dtype=np.uint8)


def _as_xyz(raw: Any, n_expected: Optional[int], name: str) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64)
    if arr.size == 0:
        if n_expected not in (None, 0):
            raise ValueError(f"{name} is empty but {n_expected} rows were expected")
        return np.empty((0, 3), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"{name} must have shape [N, >=3]")
    arr = np.ascontiguousarray(arr[:, :3], dtype=np.float64)
    if n_expected is not None and len(arr) != int(n_expected):
        raise ValueError(
            f"{name} row count {len(arr)} differs from expected {n_expected}"
        )
    return arr


def _as_scores(
    raw: Any, n_expected: int, num_classes: int, name: str
) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float32)
    if n_expected == 0 and arr.size == 0:
        return np.empty((0, num_classes), dtype=np.float32)
    if arr.ndim == 1 and num_classes == 1:
        arr = arr.reshape(-1, 1)
    if arr.shape != (int(n_expected), int(num_classes)):
        raise ValueError(
            f"{name} must have shape [{n_expected}, {num_classes}], "
            f"got {arr.shape}"
        )
    return np.ascontiguousarray(arr, dtype=np.float32)


def _as_votes(
    raw: Any, n_expected: int, num_classes: int, name: str
) -> np.ndarray:
    arr = np.asarray(raw)
    if n_expected == 0 and arr.size == 0:
        return np.empty((0, num_classes), dtype=np.uint16)
    if arr.ndim == 1 and num_classes == 1:
        arr = arr.reshape(-1, 1)
    if arr.shape != (int(n_expected), int(num_classes)):
        raise ValueError(
            f"{name} must have shape [{n_expected}, {num_classes}], "
            f"got {arr.shape}"
        )
    if arr.size and (np.any(arr < 0) or np.any(arr > _UINT16_MAX)):
        raise ValueError(f"{name} values are outside uint16 range")
    return np.ascontiguousarray(arr.astype(np.uint16, copy=False))


def _as_uint(
    raw: Any, n_expected: int, dtype: np.dtype, name: str
) -> np.ndarray:
    arr = np.asarray(raw)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim == 2 and arr.shape[1] == 0:
        arr = arr.reshape(-1)
    if arr.ndim not in (1, 2):
        raise ValueError(f"{name} must be one- or two-dimensional")
    if len(arr) != int(n_expected):
        raise ValueError(
            f"{name} row count {len(arr)} differs from expected {n_expected}"
        )
    if arr.size and (
        np.any(arr < 0) or np.any(arr > np.iinfo(dtype).max)
    ):
        raise ValueError(f"{name} values are outside {dtype} range")
    return np.ascontiguousarray(arr.astype(dtype, copy=False))


# ---------------------------------------------------------------------------
# Anchor-pose helpers (GNSS keyframe re-alignment)
# ---------------------------------------------------------------------------
def _coerce_anchor_pose(
    anchor_pose: Any,
) -> Optional[Tuple[int, np.ndarray, np.ndarray]]:
    """Normalise ``(stamp_ns, pos_xyz, quat_xyzw)`` or return ``None``."""
    if anchor_pose is None:
        return None
    try:
        if len(anchor_pose) != 3:
            raise ValueError
        stamp_raw, pos_raw, quat_raw = anchor_pose
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "anchor_pose must be (stamp_ns, pos_xyz, quat_xyzw) or None"
        ) from exc

    try:
        stamp_ns = int(stamp_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("anchor_pose stamp must be integer nanoseconds") from exc

    pos = np.asarray(pos_raw, dtype=np.float64).reshape(-1)
    quat = np.asarray(quat_raw, dtype=np.float64).reshape(-1)
    if pos.size != 3:
        raise ValueError("anchor_pose position must have exactly 3 elements")
    if quat.size != 4:
        raise ValueError("anchor_pose quaternion must have exactly 4 elements")
    if not np.isfinite(pos).all() or not np.isfinite(quat).all():
        raise ValueError("anchor_pose must be finite")

    norm = float(np.linalg.norm(quat))
    if norm < 1e-12:
        quat = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    else:
        quat = quat / norm
    return (
        stamp_ns,
        np.ascontiguousarray(pos, dtype=np.float64),
        np.ascontiguousarray(quat, dtype=np.float64),
    )


def _quat_xyzw_to_matrix(quat: Any) -> np.ndarray:
    """Convert a single ``(x, y, z, w)`` quaternion to a 3x3 rotation."""
    q = np.asarray(quat, dtype=np.float64).reshape(-1)
    if q.size != 4:
        raise ValueError("quaternion must have exactly 4 elements")
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    return _core_quat_to_rot(float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _nearest_stamp_index(stamps_sorted: np.ndarray, stamp_ns: int) -> int:
    """Return the index of the nearest stamp in a sorted ``int64`` array."""
    n = len(stamps_sorted)
    pos = int(np.searchsorted(stamps_sorted, stamp_ns))
    if pos <= 0:
        return 0
    if pos >= n:
        return n - 1
    before = abs(int(stamps_sorted[pos - 1]) - int(stamp_ns))
    after = abs(int(stamps_sorted[pos]) - int(stamp_ns))
    return pos if after <= before else pos - 1


# ---------------------------------------------------------------------------
# Persistent UGV store
# ---------------------------------------------------------------------------
class UgvCoopVoxelStore:
    """Persistent UGV voxel geometry and semantic evidence.

    Rows are append-only (until the configured capacity) and keyed by packed
    voxel keys.  Semantic votes are allowed on rows with ``count == 0``: those
    rows represent UGV observations on UAV-created geometry and are merged
    back into the aerial map after GNSS reassembly.
    """

    def __init__(
        self,
        voxel_m: float,
        num_classes: int,
        class_ids: Sequence[int],
        min_views: int = 2,
        single_view_min_confidence: float = 0.75,
        source_weight: float = 0.75,
        max_voxels: int = 800000,
    ):
        self.voxel_m = float(voxel_m)
        if not np.isfinite(self.voxel_m) or self.voxel_m <= 0.0:
            raise ValueError("voxel_m must be finite and positive")

        self.num_classes = int(num_classes)
        self.class_ids = np.asarray([int(cid) for cid in class_ids], dtype=np.uint8)
        if self.num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if len(self.class_ids) != self.num_classes:
            raise ValueError("class_ids length must equal num_classes")
        if len(np.unique(self.class_ids)) != len(self.class_ids):
            raise ValueError("class_ids contain duplicates")

        self.min_views = int(min_views)
        if self.min_views < 1:
            raise ValueError("min_views must be positive")
        self.single_view_min_confidence = (
            None
            if single_view_min_confidence is None
            else float(single_view_min_confidence)
        )
        if self.single_view_min_confidence is not None and not (
            0.0 <= self.single_view_min_confidence <= 1.0
        ):
            raise ValueError("single_view_min_confidence must be within [0, 1]")

        self.source_weight = float(source_weight)
        if not np.isfinite(self.source_weight) or self.source_weight < 0.0:
            raise ValueError("source_weight must be finite and non-negative")

        self.max_voxels = int(max_voxels)
        if self.max_voxels < 0:
            raise ValueError("max_voxels must be non-negative")

        self.scan_count = 0
        self.fused_semantic_frames = 0
        self.total_points_ingested = 0

        self._lock = threading.RLock()
        self._capacity = 0
        self._n = 0
        self._xyz = np.empty((0, 3), dtype=np.float64)
        self._keys = np.empty((0, 3), dtype=np.int64)
        self._counts = np.empty(0, dtype=np.uint32)
        self._scores = np.empty((0, self.num_classes), dtype=np.float32)
        self._votes = np.empty((0, self.num_classes), dtype=np.uint16)
        self._observations = np.empty(0, dtype=np.uint32)
        self._index: Dict[int, int] = {}

        # Anchor-tracked compact keyframes used to replay the UGV map after a
        # UAV GNSS reassembly changes the aerial reference frame.
        self._keyframes: list = []
        self._sem_keyframes: list = []

    # -- basic accessors ----------------------------------------------------
    def __len__(self) -> int:
        return self._n

    @property
    def size(self) -> int:
        return self._n

    # -- dynamic array growth ----------------------------------------------
    def _ensure_capacity(self, required: int) -> None:
        required = int(required)
        if required <= self._capacity:
            return
        if required > self.max_voxels:
            raise ValueError("required capacity exceeds max_voxels")

        new_capacity = min(
            self.max_voxels,
            max(required, 16, self._capacity * 2),
        )
        old_n = self._n

        xyz = np.empty((new_capacity, 3), dtype=np.float64)
        keys = np.empty((new_capacity, 3), dtype=np.int64)
        counts = np.empty(new_capacity, dtype=np.uint32)
        scores = np.empty((new_capacity, self.num_classes), dtype=np.float32)
        votes = np.empty((new_capacity, self.num_classes), dtype=np.uint16)
        observations = np.empty(new_capacity, dtype=np.uint32)

        if old_n:
            xyz[:old_n] = self._xyz[:old_n]
            keys[:old_n] = self._keys[:old_n]
            counts[:old_n] = self._counts[:old_n]
            scores[:old_n] = self._scores[:old_n]
            votes[:old_n] = self._votes[:old_n]
            observations[:old_n] = self._observations[:old_n]

        self._capacity = new_capacity
        self._xyz = xyz
        self._keys = keys
        self._counts = counts
        self._scores = scores
        self._votes = votes
        self._observations = observations

    # -- geometry -----------------------------------------------------------
    def add_scan(
        self, xyz_world: Any, anchor_pose: Any = None
    ) -> Tuple[int, int]:
        """Voxelise one registered UGV scan.

        Existing voxels receive a count-weighted centroid update.  New voxels
        are appended until ``max_voxels``; the return value is the number of
        touched unique voxels and the number of newly created voxels.

        ``anchor_pose`` is an optional ``(stamp_ns, pos_xyz, quat_xyzw)``
        tuple describing the UGV pose at scan time.  When supplied, a compact
        per-scan keyframe is retained for GNSS re-assembly re-alignment in
        addition to the flat live arrays (which keep full backward
        compatibility).
        """
        anchor = _coerce_anchor_pose(anchor_pose)
        points = np.asarray(xyz_world, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError("xyz_world must have shape [N, >=3]")
        points = np.ascontiguousarray(points[:, :3], dtype=np.float64)
        finite = np.isfinite(points).all(axis=1)
        if not np.all(finite):
            points = points[finite]
        if not len(points):
            with self._lock:
                self.scan_count += 1
            return 0, 0

        keys = np.floor(points / self.voxel_m).astype(np.int64)
        _validate_key_axes(keys)

        with self._lock:
            self.scan_count += 1
            self.total_points_ingested += int(len(points))

            unique_keys, inverse, counts = np.unique(
                keys, axis=0, return_inverse=True, return_counts=True
            )
            sums = np.empty((len(unique_keys), 3), dtype=np.float64)
            for axis in range(3):
                sums[:, axis] = np.bincount(
                    inverse,
                    weights=points[:, axis],
                    minlength=len(unique_keys),
                )

            if anchor is not None:
                anchor_stamp_ns, anchor_pos, anchor_quat = anchor
                self._keyframes.append(
                    {
                        "anchor_stamp_ns": int(anchor_stamp_ns),
                        "anchor_pos": np.ascontiguousarray(
                            anchor_pos, dtype=np.float64
                        ),
                        "anchor_quat": np.ascontiguousarray(
                            anchor_quat, dtype=np.float64
                        ),
                        "xyz": np.ascontiguousarray(
                            sums / counts[:, None].astype(np.float64),
                            dtype=np.float32,
                        ),
                        "counts": np.ascontiguousarray(
                            counts, dtype=np.uint32
                        ),
                    }
                )
                overflow = len(self._keyframes) - _MAX_UGV_KEYFRAMES
                if overflow > 0:
                    del self._keyframes[:overflow]

            packed_keys = pack_voxel_keys(unique_keys)
            index_get = self._index.get
            rows = np.fromiter(
                (index_get(int(key), -1) for key in packed_keys),
                dtype=np.int64,
                count=len(unique_keys),
            )
            existing_mask = rows >= 0
            new_mask = ~existing_mask

            remaining = max(0, self.max_voxels - self._n)
            accepted_new_mask = np.zeros(len(unique_keys), dtype=bool)
            new_candidates = np.flatnonzero(new_mask)
            if remaining and len(new_candidates):
                accepted_new_mask[new_candidates[:remaining]] = True
            accepted_new = int(np.count_nonzero(accepted_new_mask))

            if accepted_new:
                self._ensure_capacity(self._n + accepted_new)

            if np.any(existing_mask):
                row = rows[existing_mask]
                added = counts[existing_mask].astype(np.uint32)
                old_count = self._counts[row].astype(np.float64)
                total = old_count + added.astype(np.float64)
                self._xyz[row] = (
                    self._xyz[row] * old_count[:, None] + sums[existing_mask]
                ) / total[:, None]
                self._counts[row] = total.astype(np.uint32)

            if accepted_new:
                start = self._n
                stop = start + accepted_new
                selected = np.flatnonzero(accepted_new_mask)
                selected_counts = counts[selected].astype(np.uint32)

                self._xyz[start:stop] = (
                    sums[selected] / selected_counts[:, None].astype(np.float64)
                )
                self._keys[start:stop] = unique_keys[selected]
                self._counts[start:stop] = selected_counts
                self._scores[start:stop] = 0.0
                self._votes[start:stop] = 0
                self._observations[start:stop] = 0

                self._index.update(
                    zip(
                        (int(packed_keys[i]) for i in selected),
                        range(start, stop),
                    )
                )
                self._n = stop

            touched = int(np.count_nonzero(existing_mask)) + accepted_new
            return touched, accepted_new

    # -- semantics ----------------------------------------------------------
    def add_semantic_votes(
        self,
        voxel_keys_k3: Any,
        class_columns: Any,
        weighted_scores: Any,
        xyz_fallback: Any = None,
        apply_source_weight: bool = False,
        anchor_pose: Any = None,
    ) -> Dict[str, int]:
        """Accumulate UGV semantic evidence on persistent rows.

        A key that is not yet present is created as a ``count == 0`` row when
        ``xyz_fallback`` is supplied.  Such ghost rows carry UGV votes for
        UAV-created geometry and keep those votes alive across GNSS
        reassembly.  ``apply_source_weight`` is opt-in because callers often
        pre-weight observations.

        When ``anchor_pose`` (``(stamp_ns, pos_xyz, quat_xyzw)``) is supplied,
        the accepted votes are additionally kept as a compact semantic
        keyframe so they can be re-projected after a UAV GNSS reassembly.
        """
        anchor = _coerce_anchor_pose(anchor_pose)
        keys_n3, packed_keys = _coerce_key_input(voxel_keys_k3)
        n = len(keys_n3)
        if n == 0:
            return {
                "touched_voxels": 0,
                "created_voxels": 0,
                "applied_evidence": 0,
                "skipped_evidence": 0,
            }

        columns = np.asarray(class_columns)
        if columns.ndim == 0:
            columns = np.full(n, int(columns), dtype=np.int64)
        else:
            columns = columns.reshape(-1)
        if len(columns) != n:
            raise ValueError("class_columns must provide one column per voxel")
        try:
            columns = columns.astype(np.int64)
        except (TypeError, ValueError) as exc:
            raise ValueError("class_columns must be integers") from exc

        raw_scores = np.asarray(weighted_scores, dtype=np.float64)
        if raw_scores.ndim == 0:
            score_values = np.full(n, float(raw_scores), dtype=np.float64)
        elif raw_scores.ndim == 2:
            if raw_scores.shape != (n, self.num_classes):
                raise ValueError(
                    "2-D weighted_scores must have shape [N, num_classes]"
                )
            safe_columns = np.clip(columns, 0, self.num_classes - 1)
            score_values = raw_scores[np.arange(n), safe_columns]
        else:
            score_values = raw_scores.reshape(-1)
            if len(score_values) == 1 and n != 1:
                score_values = np.full(n, float(score_values[0]))
            if len(score_values) != n:
                raise ValueError("weighted_scores must provide one score per voxel")

        fallback = None
        if xyz_fallback is not None:
            fallback = np.asarray(xyz_fallback, dtype=np.float64)
            if fallback.ndim == 1:
                if fallback.size < 3:
                    raise ValueError("xyz_fallback must have shape [N, >=3]")
                fallback = fallback.reshape(1, 3)
                if n != 1:
                    fallback = np.broadcast_to(fallback, (n, 3))
            if fallback.ndim != 2 or fallback.shape[1] < 3:
                raise ValueError("xyz_fallback must have shape [N, >=3]")
            if len(fallback) != n:
                raise ValueError("xyz_fallback must provide one row per voxel")
            fallback = np.ascontiguousarray(fallback[:, :3], dtype=np.float64)

        weight = float(self.source_weight) if apply_source_weight else 1.0
        touched = set()
        created = 0
        applied = 0
        skipped = 0

        if anchor is not None:
            record_xyz = np.empty((n, 3), dtype=np.float32)
            record_columns = np.empty(n, dtype=np.int16)
            record_scores = np.empty(n, dtype=np.float32)
            record_mask = np.zeros(n, dtype=bool)
        else:
            record_xyz = record_columns = record_scores = None
            record_mask = None

        with self._lock:
            for i in range(n):
                column = int(columns[i])
                score = float(score_values[i])
                if (
                    column < 0
                    or column >= self.num_classes
                    or not np.isfinite(score)
                ):
                    skipped += 1
                    continue

                packed_key = int(packed_keys[i])
                row = self._index.get(packed_key)
                if row is None:
                    if fallback is None or not np.isfinite(fallback[i]).all():
                        skipped += 1
                        continue
                    if self._n >= self.max_voxels:
                        skipped += 1
                        continue

                    self._ensure_capacity(self._n + 1)
                    row = self._n
                    self._xyz[row] = fallback[i]
                    self._keys[row] = keys_n3[i]
                    self._counts[row] = 0
                    self._scores[row] = 0.0
                    self._votes[row] = 0
                    self._observations[row] = 0
                    self._index[packed_key] = row
                    self._n += 1
                    created += 1

                self._scores[row, column] += np.float32(score * weight)
                if self._votes[row, column] < _UINT16_MAX:
                    self._votes[row, column] += 1
                if self._observations[row] < _UINT32_MAX:
                    self._observations[row] += 1
                touched.add(row)
                applied += 1

                if anchor is not None and column <= _INT16_MAX:
                    if fallback is not None:
                        record_xyz[i] = fallback[i]
                    else:
                        record_xyz[i] = (
                            keys_n3[i].astype(np.float64) + 0.5
                        ) * self.voxel_m
                    record_columns[i] = column
                    record_scores[i] = score * weight
                    record_mask[i] = True

            if applied:
                self.fused_semantic_frames += 1

            if anchor is not None and np.any(record_mask):
                anchor_stamp_ns, anchor_pos, anchor_quat = anchor
                selected = np.flatnonzero(record_mask)
                self._sem_keyframes.append(
                    {
                        "anchor_stamp_ns": int(anchor_stamp_ns),
                        "anchor_pos": np.ascontiguousarray(
                            anchor_pos, dtype=np.float64
                        ),
                        "anchor_quat": np.ascontiguousarray(
                            anchor_quat, dtype=np.float64
                        ),
                        "xyz": np.ascontiguousarray(
                            record_xyz[selected], dtype=np.float32
                        ),
                        "columns": np.ascontiguousarray(
                            record_columns[selected], dtype=np.int16
                        ),
                        "scores": np.ascontiguousarray(
                            record_scores[selected], dtype=np.float32
                        ),
                    }
                )
                overflow = len(self._sem_keyframes) - _MAX_UGV_SEM_KEYFRAMES
                if overflow > 0:
                    del self._sem_keyframes[:overflow]

        return {
            "touched_voxels": len(touched),
            "created_voxels": created,
            "applied_evidence": applied,
            "skipped_evidence": skipped,
        }

    # -- lock-free background snapshot -------------------------------------
    def snapshot(self) -> Dict[str, np.ndarray]:
        """Return stable array copies suitable for lock-free reassembly."""
        with self._lock:
            n = self._n
            return {
                "xyz": np.ascontiguousarray(self._xyz[:n].copy()),
                "voxel_keys": np.ascontiguousarray(self._keys[:n].copy()),
                "counts": np.ascontiguousarray(self._counts[:n].copy()),
                "scores": np.ascontiguousarray(self._scores[:n].copy()),
                "votes": np.ascontiguousarray(self._votes[:n].copy()),
                "observations": np.ascontiguousarray(
                    self._observations[:n].copy()
                ),
                # Shallow copies: entry dicts are new, arrays are immutable
                # once appended so callers can safely re-align without locks.
                "keyframes": [dict(kf) for kf in self._keyframes],
                "sem_keyframes": [dict(kf) for kf in self._sem_keyframes],
            }


# ---------------------------------------------------------------------------
# GNSS reassembly re-alignment of anchor-tracked UGV keyframes
# ---------------------------------------------------------------------------
def _realign_keyframe_points(
    xyz: np.ndarray,
    keyframe: Mapping[str, Any],
    stamps: np.ndarray,
    positions: np.ndarray,
    quats: np.ndarray,
    max_shift_m: float,
) -> np.ndarray:
    """Apply the rigid anchor delta of one keyframe to its points.

    Returns the input points unchanged when the keyframe has no usable anchor,
    no GNSS keyframe lies within the stamp tolerance, or the anchor moved
    farther than ``max_shift_m`` (treated as a mismatched association).
    """
    pos_old = np.asarray(keyframe.get("anchor_pos", ()), dtype=np.float64)
    quat_old = np.asarray(keyframe.get("anchor_quat", ()), dtype=np.float64)
    pos_old = pos_old.reshape(-1)
    quat_old = quat_old.reshape(-1)
    if pos_old.size != 3 or quat_old.size != 4:
        return xyz
    if not np.isfinite(pos_old).all() or not np.isfinite(quat_old).all():
        return xyz

    try:
        stamp_ns = int(keyframe.get("anchor_stamp_ns"))
    except (TypeError, ValueError):
        return xyz

    index = _nearest_stamp_index(stamps, stamp_ns)
    if abs(int(stamps[index]) - stamp_ns) > _STAMP_MATCH_TOLERANCE_NS:
        return xyz

    pos_new = positions[index]
    if float(np.linalg.norm(pos_new - pos_old)) > float(max_shift_m):
        return xyz

    delta_rotation = (
        _quat_xyzw_to_matrix(quats[index]) @ _quat_xyzw_to_matrix(quat_old).T
    )
    delta_translation = pos_new - delta_rotation @ pos_old
    return xyz @ delta_rotation.T + delta_translation


def align_ugv_snapshot_to_uav_keyframes(
    ugv_snapshot: Optional[Mapping[str, Any]],
    opt_stamps: Any,
    opt_positions: Any,
    opt_quats: Any,
    voxel_m: float,
    num_classes: int,
    max_shift_m: float = 3.0,
) -> Any:
    """Replay UGV anchor keyframes into an optimised UAV GNSS frame.

    Each retained UGV keyframe carries the UGV pose at scan time.  After a
    UAV GNSS reassembly produces optimised ``opt_stamps/opt_positions/
    opt_quats`` (quaternions in ``xyzw`` order), the rigid delta between the
    old and new anchor pose is applied to that keyframe's points.  Aligned
    geometry and semantic votes are then re-voxelised at ``voxel_m`` and
    returned as a clean standard snapshot dict ``{xyz, voxel_keys, counts,
    scores, votes, observations}``.

    The original snapshot is returned unchanged when it has no keyframes or
    when the GNSS keyframe arrays are empty.
    """
    if ugv_snapshot is None:
        return ugv_snapshot

    keyframes = ugv_snapshot.get("keyframes") or []
    if not keyframes or opt_stamps is None:
        return ugv_snapshot

    stamps = np.asarray(opt_stamps, dtype=np.int64).reshape(-1)
    if stamps.size == 0:
        return ugv_snapshot

    positions = np.asarray(opt_positions, dtype=np.float64)
    quats = np.asarray(opt_quats, dtype=np.float64)
    if (
        positions.ndim != 2
        or positions.shape[1] != 3
        or len(positions) != len(stamps)
    ):
        raise ValueError("opt_positions must be [N, 3] matching opt_stamps")
    if quats.ndim != 2 or quats.shape[1] != 4 or len(quats) != len(stamps):
        raise ValueError("opt_quats must be [N, 4] (xyzw) matching opt_stamps")

    voxel_m = float(voxel_m)
    if not np.isfinite(voxel_m) or voxel_m <= 0.0:
        raise ValueError("voxel_m must be finite and positive")
    num_classes = int(num_classes)
    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    max_shift = float(max_shift_m)
    if not np.isfinite(max_shift) or max_shift < 0.0:
        raise ValueError("max_shift_m must be finite and non-negative")

    order = np.argsort(stamps, kind="stable")
    stamps = stamps[order]
    positions = positions[order]
    quats = quats[order]

    geom_xyz_parts = []
    geom_count_parts = []
    sem_xyz_parts = []
    sem_column_parts = []
    sem_score_parts = []

    for keyframe in keyframes:
        xyz = np.asarray(
            keyframe.get("xyz", np.empty((0, 3), dtype=np.float32)),
            dtype=np.float64,
        )
        if xyz.size == 0:
            continue
        xyz = np.ascontiguousarray(xyz.reshape(-1, 3), dtype=np.float64)
        aligned = _realign_keyframe_points(
            xyz, keyframe, stamps, positions, quats, max_shift
        )
        counts = np.asarray(
            keyframe.get("counts", np.ones(len(xyz), dtype=np.float64)),
            dtype=np.float64,
        ).reshape(-1)
        if len(counts) != len(xyz):
            raise ValueError("UGV keyframe counts must match xyz rows")
        valid = (
            np.isfinite(aligned).all(axis=1)
            & np.isfinite(counts)
            & (counts > 0.0)
        )
        if not np.any(valid):
            continue
        geom_xyz_parts.append(aligned[valid])
        geom_count_parts.append(counts[valid])

    sem_keyframes = ugv_snapshot.get("sem_keyframes") or []
    for keyframe in sem_keyframes:
        xyz = np.asarray(
            keyframe.get("xyz", np.empty((0, 3), dtype=np.float32)),
            dtype=np.float64,
        )
        columns = np.asarray(
            keyframe.get("columns", np.empty(0)), dtype=np.int64
        ).reshape(-1)
        scores = np.asarray(
            keyframe.get("scores", np.empty(0)), dtype=np.float64
        ).reshape(-1)
        if xyz.size == 0:
            continue
        xyz = np.ascontiguousarray(xyz.reshape(-1, 3), dtype=np.float64)
        if len(columns) != len(xyz) or len(scores) != len(xyz):
            raise ValueError(
                "UGV semantic keyframe columns/scores must match xyz rows"
            )
        aligned = _realign_keyframe_points(
            xyz, keyframe, stamps, positions, quats, max_shift
        )
        valid = (
            np.isfinite(aligned).all(axis=1)
            & np.isfinite(scores)
            & (columns >= 0)
            & (columns < num_classes)
        )
        if not np.any(valid):
            continue
        sem_xyz_parts.append(aligned[valid])
        sem_column_parts.append(columns[valid])
        sem_score_parts.append(scores[valid])

    # -- count-weighted re-voxelisation of the aligned geometry -------------
    if geom_xyz_parts:
        geom_xyz = np.concatenate(geom_xyz_parts, axis=0)
        geom_weights = np.concatenate(geom_count_parts, axis=0)
        geom_index = np.floor(geom_xyz / voxel_m).astype(np.int64)
        _validate_key_axes(geom_index)
        unique_keys, geom_inverse = np.unique(
            geom_index, axis=0, return_inverse=True
        )
        geom_counts = np.bincount(
            geom_inverse, weights=geom_weights, minlength=len(unique_keys)
        )
        geom_sums = np.empty((len(unique_keys), 3), dtype=np.float64)
        for axis in range(3):
            geom_sums[:, axis] = np.bincount(
                geom_inverse,
                weights=geom_xyz[:, axis] * geom_weights,
                minlength=len(unique_keys),
            )
        geom_centroids = geom_sums / geom_counts[:, None]
        geom_packed = pack_voxel_keys(unique_keys)
    else:
        unique_keys = np.empty((0, 3), dtype=np.int64)
        geom_packed = np.empty(0, dtype=np.int64)
        geom_counts = np.empty(0, dtype=np.float64)
        geom_centroids = np.empty((0, 3), dtype=np.float64)

    # -- re-projection of the aligned semantic votes ------------------------
    if sem_xyz_parts:
        sem_xyz = np.concatenate(sem_xyz_parts, axis=0)
        sem_columns = np.concatenate(sem_column_parts, axis=0)
        sem_scores = np.concatenate(sem_score_parts, axis=0)
        sem_index = np.floor(sem_xyz / voxel_m).astype(np.int64)
        _validate_key_axes(sem_index)
        sem_packed_all = pack_voxel_keys(sem_index)
        sem_unique, sem_inverse = np.unique(
            sem_packed_all, return_inverse=True
        )
        n_sem = len(sem_unique)
        flat_index = sem_inverse * num_classes + sem_columns
        sem_scores_out = np.bincount(
            flat_index,
            weights=sem_scores,
            minlength=n_sem * num_classes,
        ).reshape(n_sem, num_classes)
        sem_votes_out = np.bincount(
            flat_index, minlength=n_sem * num_classes
        ).reshape(n_sem, num_classes)
        sem_votes_out = np.minimum(sem_votes_out, _UINT16_MAX).astype(
            np.uint16
        )
        sem_observations = np.bincount(
            sem_inverse, minlength=n_sem
        ).astype(np.uint32)
        sem_xyz_sums = np.empty((n_sem, 3), dtype=np.float64)
        for axis in range(3):
            sem_xyz_sums[:, axis] = np.bincount(
                sem_inverse,
                weights=sem_xyz[:, axis],
                minlength=n_sem,
            )
        sem_xyz_mean = sem_xyz_sums / sem_observations[:, None].astype(
            np.float64
        )
    else:
        sem_unique = np.empty(0, dtype=np.int64)
        sem_scores_out = np.empty((0, num_classes), dtype=np.float64)
        sem_votes_out = np.empty((0, num_classes), dtype=np.uint16)
        sem_observations = np.empty(0, dtype=np.uint32)
        sem_xyz_mean = np.empty((0, 3), dtype=np.float64)

    # -- union: geometry centroids win, semantic-only rows keep count == 0 --
    union_packed = np.union1d(geom_packed, sem_unique)
    n_out = len(union_packed)
    out_xyz = np.zeros((n_out, 3), dtype=np.float64)
    out_counts = np.zeros(n_out, dtype=np.uint32)
    out_scores = np.zeros((n_out, num_classes), dtype=np.float32)
    out_votes = np.zeros((n_out, num_classes), dtype=np.uint16)
    out_observations = np.zeros(n_out, dtype=np.uint32)

    if len(geom_packed):
        geom_pos = np.searchsorted(union_packed, geom_packed)
        out_xyz[geom_pos] = geom_centroids
        out_counts[geom_pos] = np.minimum(
            np.rint(geom_counts), _UINT32_MAX
        ).astype(np.uint32)

    if len(sem_unique):
        sem_pos = np.searchsorted(union_packed, sem_unique)
        out_scores[sem_pos] = sem_scores_out.astype(np.float32)
        out_votes[sem_pos] = sem_votes_out
        out_observations[sem_pos] = sem_observations
        sem_only = out_counts[sem_pos] == 0
        out_xyz[sem_pos[sem_only]] = sem_xyz_mean[sem_only]

    out_keys = unpack_voxel_keys(union_packed)
    out_keys = np.ascontiguousarray(out_keys.reshape(-1, 3), dtype=np.int64)

    return {
        "xyz": np.ascontiguousarray(out_xyz, dtype=np.float64),
        "voxel_keys": out_keys,
        "counts": np.ascontiguousarray(out_counts, dtype=np.uint32),
        "scores": np.ascontiguousarray(out_scores, dtype=np.float32),
        "votes": np.ascontiguousarray(out_votes, dtype=np.uint16),
        "observations": np.ascontiguousarray(
            out_observations, dtype=np.uint32
        ),
    }


# ---------------------------------------------------------------------------
# Air-ground merge
# ---------------------------------------------------------------------------
def merge_with_uav_arrays(
    uav_dict: Mapping[str, Any],
    ugv_snapshot: Optional[Mapping[str, Any]],
    palette: Any,
    class_ids: Sequence[int],
    min_views: int,
    single_view_min_confidence: Optional[float],
    ugv_min_points: int = 1,
    suppress_near_uav_z_voxels: int = 0,
    suppress_near_uav_xy_voxels: int = 0,
) -> Dict[str, Any]:
    """Merge a UAV reassembled map with a UGV store snapshot by packed key.

    UAV-only rows are preserved byte-for-byte (including their finalised
    labels).  Overlapping rows sum semantic evidence and combine centroids
    only when the UGV row has a positive geometry count.  UGV-only rows with
    positive geometry are appended; semantic-only ghosts whose UAV voxel has
    vanished are discarded.

    Anti-double-layer options (all off by default, preserving legacy output):

    ``suppress_near_uav_z_voxels``
        Vertically search this many voxels (nearest ``|dz|`` first) around a
        UGV-only voxel.  When a UAV voxel is found, the UGV row is *not*
        appended; its semantic scores/votes/observations are transferred onto
        the matched UAV voxel and that row becomes ``SOURCE_BOTH``.
    ``suppress_near_uav_xy_voxels``
        Same behaviour for the four horizontal neighbours ``(+/-1, 0)`` and
        ``(0, +/-1)`` out to this many voxels.
    ``ugv_min_points``
        Minimum UGV point count required to append a genuine blind-spot
        (no nearby UAV voxel) UGV row.
    """
    class_ids_array = np.asarray([int(cid) for cid in class_ids], dtype=np.uint8)
    num_classes = len(class_ids_array)
    if num_classes == 0:
        raise ValueError("class_ids must not be empty")
    min_views = int(min_views)
    if min_views < 1:
        raise ValueError("min_views must be positive")

    ugv_min_points = int(ugv_min_points)
    if ugv_min_points < 1:
        raise ValueError("ugv_min_points must be positive")
    suppress_near_uav_z_voxels = int(suppress_near_uav_z_voxels)
    suppress_near_uav_xy_voxels = int(suppress_near_uav_xy_voxels)
    if suppress_near_uav_z_voxels < 0 or suppress_near_uav_xy_voxels < 0:
        raise ValueError("suppression radii must be non-negative")

    uav_xyz = _as_xyz(uav_dict["xyz"], None, "uav xyz")
    n_uav = len(uav_xyz)
    uav_keys_n3, uav_packed = _coerce_key_input(
        uav_dict["voxel_keys"], n_expected=n_uav
    )
    uav_counts = _as_uint(
        uav_dict["counts"], n_uav, np.uint32, "uav counts"
    )
    uav_scores = _as_scores(
        uav_dict["scores"], n_uav, num_classes, "uav scores"
    )
    uav_votes = _as_votes(
        uav_dict["votes"], n_uav, num_classes, "uav votes"
    )
    uav_observations = _as_uint(
        uav_dict["observations"], n_uav, np.uint32, "uav observations"
    )
    uav_labels = _as_uint(
        uav_dict["labels"], n_uav, np.uint8, "uav labels"
    )
    uav_confidence = np.asarray(
        uav_dict["confidence"], dtype=np.float32
    ).reshape(-1)
    if len(uav_confidence) != n_uav:
        raise ValueError("uav confidence row count differs from xyz")
    uav_colors = np.asarray(uav_dict["colors"], dtype=np.uint8)
    if n_uav == 0 and uav_colors.size == 0:
        uav_colors = np.empty((0, 3), dtype=np.uint8)
    if uav_colors.shape != (n_uav, 3):
        raise ValueError("uav colors must have shape [N, 3]")

    if ugv_snapshot is None:
        ugv_snapshot = {}
    ugv_xyz = _as_xyz(
        ugv_snapshot.get("xyz", np.empty((0, 3))), None, "ugv xyz"
    )
    n_ugv = len(ugv_xyz)
    ugv_keys_n3, ugv_packed = _coerce_key_input(
        ugv_snapshot.get("voxel_keys", np.empty((0, 3))),
        n_expected=n_ugv,
    )
    ugv_counts = _as_uint(
        ugv_snapshot.get("counts", np.empty(0)),
        n_ugv,
        np.uint32,
        "ugv counts",
    )
    ugv_scores = _as_scores(
        ugv_snapshot.get("scores", np.empty((0, num_classes))),
        n_ugv,
        num_classes,
        "ugv scores",
    )
    ugv_votes = _as_votes(
        ugv_snapshot.get("votes", np.empty((0, num_classes), dtype=np.uint16)),
        n_ugv,
        num_classes,
        "ugv votes",
    )
    ugv_observations = _as_uint(
        ugv_snapshot.get("observations", np.empty(0)),
        n_ugv,
        np.uint32,
        "ugv observations",
    )

    # Vectorized key matching (O((N_uav + N_ugv) log N_uav), fast on 3M+ voxels)
    if n_uav > 0 and n_ugv > 0:
        uav_order = np.argsort(uav_packed, kind="mergesort")
        uav_sorted = uav_packed[uav_order]
        pos = np.searchsorted(uav_sorted, ugv_packed)
        in_bounds = pos < n_uav
        matched = np.zeros(n_ugv, dtype=bool)
        if np.any(in_bounds):
            matched[in_bounds] = uav_sorted[pos[in_bounds]] == ugv_packed[in_bounds]
        matched_ugv_rows = np.flatnonzero(matched)
        matched_uav_rows = uav_order[pos[matched_ugv_rows]]
        candidates = np.flatnonzero((~matched) & (ugv_counts > 0))
    else:
        uav_order = np.empty(0, dtype=np.int64)
        uav_sorted = np.empty(0, dtype=np.int64)
        matched_ugv_rows = np.empty(0, dtype=np.int64)
        matched_uav_rows = np.empty(0, dtype=np.int64)
        candidates = (
            np.flatnonzero(ugv_counts > 0)
            if n_ugv > 0
            else np.empty(0, dtype=np.int64)
        )

    # Anti-double-layer: associate UGV-only candidates with a nearby UAV
    # voxel instead of appending a duplicate surface layer.  Offsets are
    # probed nearest-first so each candidate binds to the closest surface.
    suppressed_mask = np.zeros(len(candidates), dtype=bool)
    suppressed_ugv_rows = np.empty(0, dtype=np.int64)
    suppressed_uav_rows = np.empty(0, dtype=np.int64)
    if (
        (suppress_near_uav_z_voxels > 0 or suppress_near_uav_xy_voxels > 0)
        and n_uav > 0
        and len(candidates)
    ):
        offsets = []
        for step in range(1, suppress_near_uav_z_voxels + 1):
            offsets.append((0, 0, step))
            offsets.append((0, 0, -step))
        for step in range(1, suppress_near_uav_xy_voxels + 1):
            offsets.append((step, 0, 0))
            offsets.append((-step, 0, 0))
            offsets.append((0, step, 0))
            offsets.append((0, -step, 0))

        candidate_keys = ugv_keys_n3[candidates]
        resolved_uav_row = np.full(len(candidates), -1, dtype=np.int64)
        for offset in offsets:
            active = np.flatnonzero(resolved_uav_row < 0)
            if not len(active):
                break
            probe = candidate_keys[active] + np.asarray(
                offset, dtype=np.int64
            )
            inside = (
                (probe >= _PACK_AXIS_MIN) & (probe <= _PACK_AXIS_MAX)
            ).all(axis=1)
            if not np.any(inside):
                continue
            rows = active[inside]
            probe_packed = pack_voxel_keys(probe[inside])
            probe_pos = np.searchsorted(uav_sorted, probe_packed)
            probe_in_bounds = probe_pos < n_uav
            found = np.zeros(len(probe_packed), dtype=bool)
            if np.any(probe_in_bounds):
                found[probe_in_bounds] = (
                    uav_sorted[probe_pos[probe_in_bounds]]
                    == probe_packed[probe_in_bounds]
                )
            if np.any(found):
                resolved_uav_row[rows[found]] = uav_order[
                    probe_pos[found]
                ]

        suppressed_mask = resolved_uav_row >= 0
        suppressed_ugv_rows = candidates[suppressed_mask]
        suppressed_uav_rows = resolved_uav_row[suppressed_mask]

    # Genuine blind-spot rows still need enough UGV support to be appended.
    blind_rows = candidates[~suppressed_mask]
    if len(blind_rows):
        keep_blind = ugv_counts[blind_rows] >= ugv_min_points
        ugv_only_rows = blind_rows[keep_blind]
        filtered_sparse_ugv = int(len(blind_rows) - len(ugv_only_rows))
    else:
        ugv_only_rows = np.empty(0, dtype=np.int64)
        filtered_sparse_ugv = 0
    suppressed_near_uav = int(len(suppressed_ugv_rows))

    n_out = n_uav + len(ugv_only_rows)

    out_xyz = np.empty((n_out, 3), dtype=np.float64)
    out_keys = np.empty((n_out, 3), dtype=np.int64)
    out_counts = np.empty(n_out, dtype=np.uint32)
    out_scores = np.empty((n_out, num_classes), dtype=np.float32)
    out_votes = np.empty((n_out, num_classes), dtype=np.uint16)
    out_observations = np.empty(n_out, dtype=np.uint32)
    out_labels = np.empty(n_out, dtype=np.uint8)
    out_confidence = np.empty(n_out, dtype=np.float32)
    out_colors = np.empty((n_out, 3), dtype=np.uint8)
    out_source = np.empty(n_out, dtype=np.uint8)

    if n_uav:
        out_xyz[:n_uav] = uav_xyz
        out_keys[:n_uav] = uav_keys_n3
        out_counts[:n_uav] = uav_counts
        out_scores[:n_uav] = uav_scores
        out_votes[:n_uav] = uav_votes
        out_observations[:n_uav] = uav_observations
        out_labels[:n_uav] = uav_labels
        out_confidence[:n_uav] = uav_confidence
        out_colors[:n_uav] = uav_colors
        out_source[:n_uav] = SOURCE_UAV

    m_ugv = np.empty(0, dtype=np.int64)
    m_uav = np.empty(0, dtype=np.int64)
    if len(matched_ugv_rows):
        active_overlap = (
            (ugv_counts[matched_ugv_rows] > 0)
            | (ugv_observations[matched_ugv_rows] > 0)
        )
        m_ugv = matched_ugv_rows[active_overlap]
        m_uav = matched_uav_rows[active_overlap]
        if len(m_uav):
            has_geom = ugv_counts[m_ugv] > 0
            if np.any(has_geom):
                g_uav = m_uav[has_geom]
                g_ugv = m_ugv[has_geom]
                uav_c = out_counts[g_uav].astype(np.float64)
                ugv_c = ugv_counts[g_ugv].astype(np.float64)
                tot_c = uav_c + ugv_c
                out_xyz[g_uav] = (
                    out_xyz[g_uav] * uav_c[:, None]
                    + ugv_xyz[g_ugv] * ugv_c[:, None]
                ) / tot_c[:, None]
                out_counts[g_uav] = np.minimum(
                    out_counts[g_uav].astype(np.uint64) + ugv_counts[g_ugv].astype(np.uint64),
                    _UINT32_MAX,
                ).astype(np.uint32)

    # Exact-key overlaps and suppressed near-surface neighbours both feed the
    # matched UAV voxel's semantic evidence.  Suppressed rows never add UGV
    # geometry, so the aerial surface stays single-layer.
    semantic_ugv_rows = np.concatenate((m_ugv, suppressed_ugv_rows))
    semantic_uav_rows = np.concatenate((m_uav, suppressed_uav_rows))
    if len(semantic_uav_rows):
        np.add.at(
            out_scores, semantic_uav_rows, ugv_scores[semantic_ugv_rows]
        )
        for column in range(num_classes):
            summed_votes = out_votes[:, column].astype(np.uint32)
            np.add.at(
                summed_votes,
                semantic_uav_rows,
                ugv_votes[semantic_ugv_rows, column].astype(np.uint32),
            )
            out_votes[:, column] = np.minimum(
                summed_votes, _UINT16_MAX
            ).astype(np.uint16)

        summed_observations = out_observations.astype(np.uint64)
        np.add.at(
            summed_observations,
            semantic_uav_rows,
            ugv_observations[semantic_ugv_rows].astype(np.uint64),
        )
        out_observations = np.minimum(
            summed_observations, _UINT32_MAX
        ).astype(np.uint32)
        out_source[semantic_uav_rows] = SOURCE_BOTH

        touched_uav = np.unique(semantic_uav_rows)
        labels, confidence = _finalize_labels(
            out_votes[touched_uav],
            out_scores[touched_uav],
            out_observations[touched_uav],
            class_ids_array,
            min_views,
            single_view_min_confidence,
        )
        out_labels[touched_uav] = labels
        out_confidence[touched_uav] = confidence
        out_colors[touched_uav] = _colors_for_labels(
            _palette_lut(palette, class_ids_array), labels
        )

    if len(ugv_only_rows):
        start = n_uav
        stop = n_out
        out_xyz[start:stop] = ugv_xyz[ugv_only_rows]
        out_keys[start:stop] = ugv_keys_n3[ugv_only_rows]
        out_counts[start:stop] = ugv_counts[ugv_only_rows]
        out_scores[start:stop] = ugv_scores[ugv_only_rows]
        out_votes[start:stop] = ugv_votes[ugv_only_rows]
        out_observations[start:stop] = ugv_observations[ugv_only_rows]
        out_source[start:stop] = SOURCE_UGV

        labels, confidence = _finalize_labels(
            out_votes[start:stop],
            out_scores[start:stop],
            out_observations[start:stop],
            class_ids_array,
            min_views,
            single_view_min_confidence,
        )
        out_labels[start:stop] = labels
        out_confidence[start:stop] = confidence
        out_colors[start:stop] = _colors_for_labels(
            _palette_lut(palette, class_ids_array), labels
        )

    uav_only = int(np.count_nonzero(out_source == SOURCE_UAV))
    ugv_only = int(np.count_nonzero(out_source == SOURCE_UGV))
    both = int(np.count_nonzero(out_source == SOURCE_BOTH))

    return {
        "xyz": np.ascontiguousarray(out_xyz, dtype=np.float64),
        "voxel_keys": np.ascontiguousarray(out_keys, dtype=np.int64),
        "counts": np.ascontiguousarray(out_counts, dtype=np.uint32),
        "scores": np.ascontiguousarray(out_scores, dtype=np.float32),
        "votes": np.ascontiguousarray(out_votes, dtype=np.uint16),
        "observations": np.ascontiguousarray(out_observations, dtype=np.uint32),
        "labels": np.ascontiguousarray(out_labels, dtype=np.uint8),
        "confidence": np.ascontiguousarray(out_confidence, dtype=np.float32),
        "colors": np.ascontiguousarray(out_colors, dtype=np.uint8),
        "source_mask": np.ascontiguousarray(out_source, dtype=np.uint8),
        "uav_only_voxels": uav_only,
        "ugv_only_voxels": ugv_only,
        "both_voxels": both,
        "suppressed_near_uav_voxels": suppressed_near_uav,
        "filtered_sparse_ugv_voxels": filtered_sparse_ugv,
    }


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def compute_source_stats(
    source_mask: Any,
    xyz: Any,
    labels: Any,
    z_low_thresh_m: float = 2.5,
) -> Dict[str, float]:
    """Summarise source composition and low-altitude labelling coverage."""
    sources = np.asarray(source_mask).reshape(-1).astype(np.int64, copy=False)
    points = np.asarray(xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("xyz must have shape [N, >=3]")
    label_array = np.asarray(labels).reshape(-1)
    if not (len(sources) == len(points) == len(label_array)):
        raise ValueError("source_mask, xyz and labels must have equal lengths")

    threshold = float(z_low_thresh_m)
    if not np.isfinite(threshold):
        raise ValueError("z_low_thresh_m must be finite")

    low = points[:, 2] <= threshold
    uav_only = sources == SOURCE_UAV
    ugv_only = sources == SOURCE_UGV
    both = sources == SOURCE_BOTH
    labeled = (label_array != 0) & (label_array != 255)

    low_total = int(np.count_nonzero(low))
    low_uav_only = int(np.count_nonzero(low & uav_only))
    low_labeled = int(np.count_nonzero(low & labeled))
    low_uav_labeled = int(np.count_nonzero(low & uav_only & labeled))

    return {
        "total_voxels": int(len(sources)),
        "uav_only_voxels": int(np.count_nonzero(uav_only)),
        "ugv_only_voxels": int(np.count_nonzero(ugv_only)),
        "both_voxels": int(np.count_nonzero(both)),
        "low_alt_total_voxels": low_total,
        "low_alt_ugv_only_voxels": int(np.count_nonzero(low & ugv_only)),
        "low_alt_both_voxels": int(np.count_nonzero(low & both)),
        "low_alt_labeled_ratio": (
            float(low_labeled) / float(low_total) if low_total else 0.0
        ),
        "low_alt_uav_only_labeled_ratio": (
            float(low_uav_labeled) / float(low_uav_only)
            if low_uav_only
            else 0.0
        ),
    }