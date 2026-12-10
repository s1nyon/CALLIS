"""Pure-NumPy geometry helpers and the canonical semantic-point codec.

This module is deliberately free of ROS (and SciPy) dependencies so that the
same SO(3)/SE(3) conventions and binary layout can be used by offline tools,
tests, datasets, and ROS nodes.

Conventions
-----------
* Quaternions use XYZW ordering (``qx, qy, qz, qw``) and are unit length.
* Euler angles are radians with ZYX intrinsic / XYZ extrinsic semantics:
  ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``.
* Voxel keys pack 21-bit biased integer coordinates into a positive ``int64``
  with ``x`` in the most significant and ``z`` in the least significant slot.
* Semantic points are 16 bytes: three little-endian float32 values followed by
  four uint8 values ``(label, confidence, source, pad)``.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "SEMANTIC_POINT_DTYPE",
    "VOXEL_KEY_BITS",
    "VOXEL_KEY_MASK",
    "VOXEL_KEY_OFFSET",
    "make_se3",
    "pack_semantic_points_bytes",
    "pack_voxel_keys",
    "quat_to_rot",
    "rot_to_quat",
    "rpy_to_rot",
    "se3_inverse",
    "sha256_file",
    "unpack_semantic_points_bytes",
    "unpack_voxel_keys",
    "wrap_angle",
]

VOXEL_KEY_BITS = 21
VOXEL_KEY_OFFSET = 1 << 20
VOXEL_KEY_MASK = (1 << VOXEL_KEY_BITS) - 1
_VOXEL_KEY_MIN = -VOXEL_KEY_OFFSET
_VOXEL_KEY_MAX = VOXEL_KEY_OFFSET - 1

SEMANTIC_POINT_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("label", "u1"),
        ("confidence", "u1"),
        ("source", "u1"),
        ("pad", "u1"),
    ]
)

_DEFAULT_SOURCE = 1  # 1 == UAV in the shared source enumeration.


def wrap_angle(angle_rad: float) -> float:
    """Wrap an angle in radians into the half-open interval ``[-pi, pi)``."""

    return (float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi


def rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return ``Rz(yaw) @ Ry(pitch) @ Rx(roll)`` as a 3x3 float64 matrix."""

    cr, sr = math.cos(float(roll)), math.sin(float(roll))
    cp, sp = math.cos(float(pitch)), math.sin(float(pitch))
    cy, sy = math.cos(float(yaw)), math.sin(float(yaw))

    rot_x = np.array(
        [[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]],
        dtype=np.float64,
    )
    rot_y = np.array(
        [[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]],
        dtype=np.float64,
    )
    rot_z = np.array(
        [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return rot_z @ rot_y @ rot_x


def quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert an XYZW quaternion to a 3x3 float64 rotation matrix.

    The quaternion is normalised before conversion.  A zero-norm quaternion is
    invalid and raises :class:`ValueError`.
    """

    x, y, z, w = (float(qx), float(qy), float(qz), float(qw))
    norm_sq = x * x + y * y + z * z + w * w
    if not math.isfinite(norm_sq) or norm_sq <= 0.0:
        raise ValueError("Quaternion must have a finite, non-zero norm")

    inv_norm = 1.0 / math.sqrt(norm_sq)
    x *= inv_norm
    y *= inv_norm
    z *= inv_norm
    w *= inv_norm

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rot_to_quat(rot: np.ndarray) -> Tuple[float, float, float, float]:
    """Convert a 3x3 rotation matrix to a unit XYZW quaternion with ``qw >= 0``."""

    matrix = _as_rotation_matrix(rot, "rot")
    m00, m01, m02 = float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[0, 2])
    m10, m11, m12 = float(matrix[1, 0]), float(matrix[1, 1]), float(matrix[1, 2])
    m20, m21, m22 = float(matrix[2, 0]), float(matrix[2, 1]), float(matrix[2, 2])

    trace = m00 + m11 + m22
    if trace > 0.0:
        s = 2.0 * math.sqrt(max(0.0, trace + 1.0))
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + m00 - m11 - m22))
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + m11 - m00 - m22))
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + m22 - m00 - m11))
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s

    quat = np.array([qx, qy, qz, qw], dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("Unable to derive a valid quaternion from rotation matrix")
    quat /= norm

    if quat[3] < 0.0:
        quat = -quat

    return (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))


def _as_rotation_matrix(rot: np.ndarray, name: str) -> np.ndarray:
    matrix = np.asarray(rot, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("{} must have shape (3, 3)".format(name))
    if not np.all(np.isfinite(matrix)):
        raise ValueError("{} must contain only finite values".format(name))
    return matrix


def make_se3(xyz: Sequence[float], rot: np.ndarray) -> np.ndarray:
    """Build a 4x4 float64 homogeneous transform from translation and rotation."""

    translation = np.asarray(xyz, dtype=np.float64)
    if translation.shape != (3,):
        raise ValueError("xyz must have shape (3,)")
    if not np.all(np.isfinite(translation)):
        raise ValueError("xyz must contain only finite values")

    rotation = _as_rotation_matrix(rot, "rot")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def se3_inverse(tf: np.ndarray) -> np.ndarray:
    """Invert a rigid 4x4 transform using ``R^T`` and ``-R^T t``."""

    transform = np.asarray(tf, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError("tf must have shape (4, 4)")
    if not np.all(np.isfinite(transform)):
        raise ValueError("tf must contain only finite values")

    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -(rotation.T @ translation)
    return inverse


def _coerce_voxel_coordinates(
    ix: np.ndarray, iy: np.ndarray, iz: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    arrays = []
    for name, value in (("ix", ix), ("iy", iy), ("iz", iz)):
        array = np.asarray(value)
        if not np.issubdtype(array.dtype, np.integer):
            raise TypeError("{} must contain integers".format(name))
        arrays.append(array)

    try:
        ix_arr, iy_arr, iz_arr = np.broadcast_arrays(*arrays)
    except ValueError as exc:
        raise ValueError("ix, iy, and iz must have broadcast-compatible shapes") from exc

    biased = []
    for name, array in (("ix", ix_arr), ("iy", iy_arr), ("iz", iz_arr)):
        if array.size and (
            np.any(array < _VOXEL_KEY_MIN) or np.any(array > _VOXEL_KEY_MAX)
        ):
            raise ValueError(
                "{} must be in [{}, {}]".format(
                    name, _VOXEL_KEY_MIN, _VOXEL_KEY_MAX
                )
            )
        biased.append(array.astype(np.int64, copy=False) + np.int64(VOXEL_KEY_OFFSET))

    return biased[0], biased[1], biased[2]


def pack_voxel_keys(
    ix: np.ndarray, iy: np.ndarray, iz: np.ndarray
) -> np.ndarray:
    """Pack voxel coordinates into positive int64 keys.

    Each coordinate must be in ``[-2**20, 2**20 - 1]`` and is biased by
    ``2**20``.  The layout is ``x:21 | y:21 | z:21`` from high to low bits.
    """

    x, y, z = _coerce_voxel_coordinates(ix, iy, iz)
    keys = (
        (x << np.int64(42))
        | (y << np.int64(VOXEL_KEY_BITS))
        | z
    )
    return np.asarray(keys, dtype=np.int64)


def unpack_voxel_keys(keys: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack int64 voxel keys into ``(ix, iy, iz)`` int64 arrays."""

    key_array = np.asarray(keys)
    if not np.issubdtype(key_array.dtype, np.integer):
        raise TypeError("keys must contain integers")
    key_array = key_array.astype(np.int64, copy=False)

    x = ((key_array >> np.int64(42)) & np.int64(VOXEL_KEY_MASK)) - np.int64(
        VOXEL_KEY_OFFSET
    )
    y = (
        (key_array >> np.int64(VOXEL_KEY_BITS)) & np.int64(VOXEL_KEY_MASK)
    ) - np.int64(VOXEL_KEY_OFFSET)
    z = (key_array & np.int64(VOXEL_KEY_MASK)) - np.int64(VOXEL_KEY_OFFSET)

    return (
        np.asarray(x, dtype=np.int64),
        np.asarray(y, dtype=np.int64),
        np.asarray(z, dtype=np.int64),
    )


def _coerce_uint8_array(values: np.ndarray, name: str, count: int) -> np.ndarray:
    array = np.asarray(values)
    if array.shape != (count,):
        raise ValueError("{} must have shape ({},)".format(name, count))
    if count == 0:
        return np.empty(0, dtype=np.uint8)
    if array.dtype.kind not in ("i", "u"):
        raise TypeError("{} must contain integer values".format(name))
    if int(array.min()) < 0 or int(array.max()) > 255:
        raise ValueError("{} values must be in [0, 255]".format(name))
    return array.astype(np.uint8, copy=True)


def _coerce_confidence(confidence: np.ndarray, count: int) -> np.ndarray:
    array = np.asarray(confidence)
    if array.shape != (count,):
        raise ValueError("confidence must have shape ({},)".format(count))
    if count == 0:
        return np.empty(0, dtype=np.uint8)

    if array.dtype.kind in ("i", "u"):
        if int(array.min()) < 0 or int(array.max()) > 255:
            raise ValueError("integer confidence values must be in [0, 255]")
        return array.astype(np.uint8, copy=True)

    if array.dtype.kind != "f":
        raise TypeError("confidence must be floating point in [0, 1] or uint8 in [0, 255]")

    values = array.astype(np.float64, copy=False)
    if not np.all(np.isfinite(values)):
        raise ValueError("confidence values must be finite")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("floating-point confidence values must be in [0, 1]")
    scaled = np.rint(values * 255.0)
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


def pack_semantic_points_bytes(
    xyz: np.ndarray,
    labels: np.ndarray,
    confidence: Optional[np.ndarray] = None,
    source: Optional[np.ndarray] = None,
) -> bytes:
    """Pack semantic points into the canonical 16-byte little-endian layout.

    Args:
        xyz: ``(N, 3)`` point coordinates.
        labels: ``(N,)`` uint8-compatible semantic IDs.
        confidence: Optional ``(N,)`` values.  Floating-point input is in
            ``[0, 1]`` and rounded to ``[0, 255]``; integer input is already in
            ``[0, 255]``.  ``None`` means full confidence (255).
        source: Optional ``(N,)`` uint8 source IDs.  ``None`` defaults to 1
            (UAV).
    """

    points = np.asarray(xyz)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("xyz must have shape (N, 3)")
    if points.dtype.kind not in ("f", "i", "u"):
        raise TypeError("xyz must contain numeric values")

    count = int(points.shape[0])
    points_f32 = points.astype(np.float32, copy=False)
    labels_u8 = _coerce_uint8_array(labels, "labels", count)

    if confidence is None:
        confidence_u8 = np.full(count, 255, dtype=np.uint8)
    else:
        confidence_u8 = _coerce_confidence(confidence, count)

    if source is None:
        source_u8 = np.full(count, _DEFAULT_SOURCE, dtype=np.uint8)
    else:
        source_u8 = _coerce_uint8_array(source, "source", count)

    records = np.empty(count, dtype=SEMANTIC_POINT_DTYPE)
    records["x"] = points_f32[:, 0]
    records["y"] = points_f32[:, 1]
    records["z"] = points_f32[:, 2]
    records["label"] = labels_u8
    records["confidence"] = confidence_u8
    records["source"] = source_u8
    records["pad"] = 0
    return records.tobytes(order="C")


def unpack_semantic_points_bytes(
    data: bytes,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack canonical semantic-point bytes.

    Returns:
        ``(xyz, labels, confidence, source)`` where ``xyz`` is ``(N, 3)``
        float32 and the remaining arrays are ``(N,)`` uint8.
    """

    try:
        byte_length = len(data)
    except TypeError as exc:
        raise TypeError("data must be a bytes-like object") from exc

    itemsize = int(SEMANTIC_POINT_DTYPE.itemsize)
    if byte_length % itemsize != 0:
        raise ValueError(
            "data length must be a multiple of {} bytes".format(itemsize)
        )

    records = np.frombuffer(data, dtype=SEMANTIC_POINT_DTYPE)
    count = int(records.size)

    xyz = np.empty((count, 3), dtype=np.float32)
    xyz[:, 0] = records["x"]
    xyz[:, 1] = records["y"]
    xyz[:, 2] = records["z"]

    labels = records["label"].astype(np.uint8, copy=True)
    confidence = records["confidence"].astype(np.uint8, copy=True)
    source = records["source"].astype(np.uint8, copy=True)
    return xyz, labels, confidence, source


def sha256_file(path: Union[str, Path]) -> str:
    """Return the hexadecimal SHA-256 digest of a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()