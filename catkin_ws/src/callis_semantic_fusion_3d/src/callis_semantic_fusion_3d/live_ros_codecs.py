"""ROS point-cloud and image codecs for the live semantic-fusion node.

The conversion helpers are intentionally free of top-level ROS imports:
``sensor_msgs`` is imported lazily inside the builders so the pure-NumPy
decoders stay usable on a host without a sourced ROS workspace.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

FRAME_ID = "camera_init"

_POINT_FIELD_DTYPES = {
    1: "i1", 2: "u1", 3: "i2", 4: "u2",
    5: "i4", 6: "u4", 7: "f4", 8: "f8",
}

__all__ = [
    "FRAME_ID",
    "image_to_mono8",
    "pointcloud2_to_xyz",
    "_make_labeled_pointcloud2",
    "_make_pointcloud2",
]


def _ensure_callis_core_on_path():
    """Make the sibling ``callis_core`` package importable when needed."""
    try:
        import callis_core.geometry  # noqa: F401
    except ImportError:
        core_src = Path(__file__).resolve().parents[3] / "callis_core" / "src"
        core_path = str(core_src)
        if core_src.is_dir() and core_path not in sys.path:
            sys.path.insert(0, core_path)


_ensure_callis_core_on_path()

try:
    from callis_core.geometry import (
        pack_semantic_points_bytes as _pack_semantic_points_bytes,
    )
except ImportError:  # pragma: no cover - only when callis_core is unavailable
    _pack_semantic_points_bytes = None


def pointcloud2_to_xyz(message):
    """Convert a PointCloud2 message to a contiguous ``[N, 3]`` array."""
    if message.width * message.height == 0:
        return np.empty((0, 3), dtype=np.float64)
    endian = ">" if message.is_bigendian else "<"
    field_map = {field.name: field for field in message.fields
                 if field.name in ("x", "y", "z")}
    if sorted(field_map) != ["x", "y", "z"]:
        raise ValueError(f"PointCloud2 is missing x/y/z fields: {sorted(field_map)}")
    names, formats, offsets = [], [], []
    for name in ("x", "y", "z"):
        field = field_map[name]
        if field.datatype not in _POINT_FIELD_DTYPES:
            raise ValueError(f"unsupported PointField datatype {field.datatype}")
        names.append(name)
        formats.append(endian + _POINT_FIELD_DTYPES[field.datatype])
        offsets.append(int(field.offset))
    dtype = np.dtype({"names": names, "formats": formats,
                      "offsets": offsets, "itemsize": int(message.point_step)})
    view = np.ndarray((int(message.height), int(message.width)), dtype=dtype,
                      buffer=message.data,
                      strides=(int(message.row_step), int(message.point_step)))
    xyz = np.column_stack((view["x"].ravel(), view["y"].ravel(),
                           view["z"].ravel())).astype(np.float64)
    return xyz[np.isfinite(xyz).all(axis=1)]


def image_to_mono8(message):
    """Return a ``[H, W]`` uint8 array from a mono8 Image, honouring row step."""
    if message.encoding not in ("mono8", "8UC1"):
        raise ValueError(f"expected mono8 image, got {message.encoding!r}")
    data = np.frombuffer(message.data, dtype=np.uint8)
    step = int(message.step)
    if step < int(message.width):
        raise ValueError("Image step is smaller than width")
    rows = data[:step * int(message.height)].reshape(int(message.height), step)
    return np.ascontiguousarray(rows[:, :int(message.width)])


def _make_pointcloud2(xyz, rgb, stamp, frame_id=FRAME_ID):
    from sensor_msgs.msg import PointField, PointCloud2

    points = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"),
                                       ("z", "<f4"), ("rgb", "<f4")])
    points["x"] = xyz[:, 0]
    points["y"] = xyz[:, 1]
    points["z"] = xyz[:, 2]
    points["rgb"] = rgb
    message = PointCloud2()
    message.header.stamp = stamp
    message.header.frame_id = frame_id
    message.height = 1
    message.width = int(len(xyz))
    message.fields = [
        PointField("x", 0, PointField.FLOAT32, 1),
        PointField("y", 4, PointField.FLOAT32, 1),
        PointField("z", 8, PointField.FLOAT32, 1),
        PointField("rgb", 12, PointField.FLOAT32, 1),
    ]
    message.is_bigendian = False
    message.point_step = 16
    message.row_step = 16 * int(len(xyz))
    message.data = points.tobytes()
    message.is_dense = True
    return message


def _make_labeled_pointcloud2(xyz, labels, stamp, frame_id=FRAME_ID,
                              confidence=None, source=None):
    """Publish a 16-byte semantic cloud for ``ugv_nav_node``.

    The default compact layout is byte-compatible with the legacy encoder:
    x f4@0, y f4@4, z f4@8, label u1@12 and three zero padding bytes, so
    ``point_step=16`` stays 4-byte aligned and matches
    ``unpack_semantic_pointcloud2`` in ``ugv_nav_node.py``.

    When ``confidence`` or ``source`` is supplied, the payload is produced by
    :func:`callis_core.geometry.pack_semantic_points_bytes` using the canonical
    layout x f4@0, y f4@4, z f4@8, label u1@12, confidence u1@13, source u1@14
    and a zero pad byte at offset 15.  The matching PointFields are attached.
    """
    from sensor_msgs.msg import PointField, PointCloud2

    points = np.asarray(xyz, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("xyz must have shape [N, 3]")
    label_array = np.asarray(labels).reshape(-1)
    if len(label_array) != len(points):
        raise ValueError("labels must have one entry per point")
    label_array = label_array.astype(np.uint8, copy=False)

    fields = [
        PointField("x", 0, PointField.FLOAT32, 1),
        PointField("y", 4, PointField.FLOAT32, 1),
        PointField("z", 8, PointField.FLOAT32, 1),
        PointField("label", 12, PointField.UINT8, 1),
    ]

    if confidence is None and source is None:
        raw = np.zeros((len(points), 16), dtype=np.uint8)
        if len(points):
            float_bytes = np.ascontiguousarray(
                points, dtype="<f4").view(np.uint8).reshape(-1, 12)
            raw[:, :12] = float_bytes
            raw[:, 12] = label_array
        payload = raw.tobytes()
    else:
        if _pack_semantic_points_bytes is None:
            raise ImportError(
                "callis_core.geometry.pack_semantic_points_bytes is required "
                "when confidence or source is provided")
        payload = _pack_semantic_points_bytes(
            points, label_array, confidence=confidence, source=source)
        fields.extend([
            PointField("confidence", 13, PointField.UINT8, 1),
            PointField("source", 14, PointField.UINT8, 1),
        ])

    message = PointCloud2()
    message.header.stamp = stamp
    message.header.frame_id = frame_id
    message.height = 1
    message.width = int(len(points))
    message.fields = fields
    message.is_bigendian = False
    message.point_step = 16
    message.row_step = 16 * int(len(points))
    message.data = payload
    message.is_dense = True
    return message