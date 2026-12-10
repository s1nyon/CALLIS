"""Pure-NumPy extrinsics, map-pose safeguards and visualization helpers.

This module is a ROS-free extraction of the geometry/semantics helpers that
used to live inside ``scripts/live_semantic_fusion.py``.  It keeps the exact
live-fusion conventions:

* Quaternions are ``[x, y, z, w]`` in float64.
* Euler angles are radians with tf ``sxyz`` semantics
  (``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``).
* ``camera_init`` is the truth-free FAST-LIO frame; ``T_lidar_camera`` follows
  the offline fusion convention::

      T_base_camera = T_base_rgb_camera_link @ T_rgb_camera_link_optical
      T_lidar_camera = inv(T_base_lidar) @ T_base_camera

All SO(3)/SE(3) conversions are delegated to :mod:`callis_core.geometry`; the
UGV band priority table is derived from :func:`callis_core.taxonomy.load_taxonomy`
so class IDs stay a single source of truth.  No ROS import happens at module
import time (``rospkg`` is only an optional path fallback).
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Tuple

import numpy as np

__all__ = [
    "check_motion_write_gate",
    "check_scan_ground_sanity",
    "compute_t_map_cam_synced",
    "decimate_viz_cloud",
    "decimate_viz_cloud_with_labels",
    "default_class_config",
    "default_sensor_frames",
    "extract_ugv_band_points",
    "filter_dynamic_agent_points",
    "load_base_lidar_transform",
    "load_sensor_frames",
    "load_t_lidar_camera",
]


# ---------------------------------------------------------------------------
# callis_core import bootstrap
# ---------------------------------------------------------------------------
def _ensure_callis_core_importable() -> None:
    """Put ``catkin_ws/src/callis_core/src`` on ``sys.path`` when needed."""

    try:
        available = importlib.util.find_spec("callis_core") is not None
    except (ImportError, AttributeError, ValueError):
        available = False
    if available:
        return

    core_src = Path(__file__).resolve().parents[3] / "callis_core" / "src"
    if core_src.is_dir() and str(core_src) not in sys.path:
        sys.path.insert(0, str(core_src))


_ensure_callis_core_importable()

from callis_core.geometry import (  # noqa: E402  (path bootstrap above)
    make_se3,
    quat_to_rot,
    rot_to_quat,
    rpy_to_rot,
    se3_inverse,
)
from callis_core.taxonomy import load_taxonomy  # noqa: E402


# ---------------------------------------------------------------------------
# Extrinsics (pure NumPy; no ROS)
# ---------------------------------------------------------------------------
def _quaternion_from_euler(roll, pitch, yaw):
    """Return ``[x, y, z, w]`` with the same convention as tf sxyz.

    The closed form below is byte-for-byte equivalent to
    ``tf.transformations.quaternion_from_euler(roll, pitch, yaw, "sxyz")``,
    including the quaternion sign, so callers that compare raw components keep
    working.  :func:`_quaternion_matrix` maps it through
    :func:`callis_core.geometry.quat_to_rot`.
    """
    ai, aj, ak = 0.5 * float(roll), 0.5 * float(pitch), 0.5 * float(yaw)
    ci, si = math.cos(ai), math.sin(ai)
    cj, sj = math.cos(aj), math.sin(aj)
    ck, sk = math.cos(ak), math.sin(ak)
    cc, cs = ci * ck, ci * sk
    sc, ss = si * ck, si * sk
    return np.asarray([
        cj * sc - sj * cs,
        cj * ss + sj * cc,
        cj * cs - sj * sc,
        cj * cc + sj * ss,
    ], dtype=np.float64)


def _quaternion_matrix(quaternion_xyzw):
    """3x3 float64 rotation for an XYZW quaternion.

    A (near-)zero quaternion returns ``eye(3)`` exactly like the original live
    fusion helper; every other input goes through
    :func:`callis_core.geometry.quat_to_rot` (which also normalizes).
    """
    quaternion = np.asarray(quaternion_xyzw, dtype=np.float64)
    if quaternion.shape != (4,):
        raise ValueError("quaternion must have four components x,y,z,w")
    norm_squared = float(np.dot(quaternion, quaternion))
    if norm_squared < 1e-15:
        return np.eye(3, dtype=np.float64)
    return quat_to_rot(
        float(quaternion[0]),
        float(quaternion[1]),
        float(quaternion[2]),
        float(quaternion[3]),
    )


def _quaternion_from_matrix(rotation):
    """Return ``[x, y, z, w]`` for a 3x3 rotation (or 4x4 transform)."""
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape == (4, 4):
        matrix = matrix[:3, :3]
    if matrix.shape != (3, 3):
        raise ValueError("rotation must be a 3x3 matrix or 4x4 transform")
    return np.asarray(rot_to_quat(matrix), dtype=np.float64)


def _transform(xyz, rotation=None, quaternion_xyzw=None, rpy=None):
    """Build a 4x4 float64 SE(3) transform.

    ``rpy`` takes precedence over ``quaternion_xyzw`` when both are supplied;
    an explicitly supplied ``rotation`` is used only when neither is given.
    """
    if rpy is not None:
        rotation = rpy_to_rot(*rpy)
    elif quaternion_xyzw is not None:
        rotation = _quaternion_matrix(quaternion_xyzw)
    if rotation is None:
        rotation = np.eye(3, dtype=np.float64)
    return make_se3(np.asarray(xyz, dtype=np.float64).reshape(3), rotation)


def load_sensor_frames(path):
    """Load a ``sensor_frames*.json`` document and return ``(config, path)``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"sensor frame config not found: {path}")
    return json.loads(path.read_text(encoding="utf-8")), path


def _installation(config, section, name):
    """Resolve one sensor installation, returning ``(name, merged_profile)``."""
    profile = config[section]
    installations = profile.get("installations", {})
    selected = name or profile.get("default_installation")
    if selected not in installations:
        choices = ", ".join(sorted(installations)) or "<none>"
        raise ValueError(
            f"unknown {section} installation {selected!r}; choose from {choices}")
    return selected, {**profile, **installations[selected]}


def load_t_lidar_camera(sensor_frames, lidar_install="upright_tilted",
                        rgb_install="forward_down_30"):
    """Load ``T_lidar_camera`` with the exact offline fusion convention."""
    if isinstance(sensor_frames, dict):
        config = sensor_frames
    else:
        config, _ = load_sensor_frames(sensor_frames)
    _, lidar = _installation(config, "lidar", lidar_install)
    _, rgb = _installation(config, "rgb", rgb_install)
    t_base_lidar = _transform(lidar["xyz"], rpy=lidar["rpy"])
    t_base_rgb_link = _transform(rgb["xyz"], rpy=rgb["rpy"])
    t_rgb_link_optical = _transform(
        (0.0, 0.0, 0.0), quaternion_xyzw=rgb["optical_quaternion_xyzw"])
    t_base_camera = t_base_rgb_link @ t_rgb_link_optical
    return se3_inverse(t_base_lidar) @ t_base_camera


def load_base_lidar_transform(sensor_frames, lidar_install="upright_tilted"):
    """Load the 4x4 ``T_base_lidar`` (level map ``<-`` FAST-LIO init) transform.

    ``rpy`` is the sensor installation rotation relative to the level
    ``uav/base_link`` (``callis_map``) frame.  For the 20 deg nose-down
    ``upright_tilted`` MID-360 profile this removes the tilt seen in
    ``camera_init``::

        p_map = R_base_lidar @ p_camera_init + t_base_lidar
    """
    if isinstance(sensor_frames, dict):
        config = sensor_frames
    else:
        config, _ = load_sensor_frames(sensor_frames)
    _, lidar = _installation(config, "lidar", lidar_install)
    return _transform(lidar["xyz"], rpy=lidar["rpy"])


def default_sensor_frames():
    """Return the low-altitude ``sensor_frames`` path for this checkout.

    ``live_extrinsics.py`` sits at
    ``catkin_ws/src/callis_semantic_fusion_3d/src/callis_semantic_fusion_3d/``,
    so ``parents[3]`` is ``catkin_ws/src`` (not ``parents[2]``).
    """
    candidate = (Path(__file__).resolve().parents[3]
                 / "callis_sim" / "config" / "sensor_frames_low_alt.json")
    if candidate.is_file():
        return candidate
    try:
        import rospkg

        return Path(rospkg.RosPack().get_path("callis_sim")) / "config" / "sensor_frames_low_alt.json"
    except Exception:
        return candidate


def default_class_config():
    """Return the low-altitude semantic class config path for this checkout."""
    candidate = (Path(__file__).resolve().parents[3]
                 / "callis_road_segmentation" / "config"
                 / "semantic_classes_v1.json")
    if candidate.is_file():
        return candidate
    try:
        import rospkg

        return (Path(rospkg.RosPack().get_path("callis_road_segmentation"))
                / "config" / "semantic_classes_v1.json")
    except Exception:
        return candidate


# ---------------------------------------------------------------------------
# Map-pose and scan-write safeguards
# ---------------------------------------------------------------------------
def compute_t_map_cam_synced(
    raw_lio_engine,
    fused_stamp_ns,
    fused_xyz,
    fused_quat_xyzw,
    max_extrapolation_ns=50_000_000,
    max_bracket_ns=350_000_000,
):
    """Compute ``T_map_cam = T_map_lidar(t) @ inv(T_lio_lidar(t))`` at a matched timestamp.

    Prevents ghosting caused by multiplying an older fused map pose with a
    newer raw FAST-LIO pose.  Returns ``None`` when the two streams are not
    temporally aligned so the caller retains the previous valid ``T_map_cam``.
    """
    if raw_lio_engine is None:
        return None
    interpolated = raw_lio_engine._interpolate_odom(fused_stamp_ns)
    if interpolated is None:
        return None
    t_lio, (stamp0, stamp1) = interpolated
    stamp = int(fused_stamp_ns)
    if stamp0 == stamp1:
        if abs(stamp - int(stamp0)) > int(max_extrapolation_ns):
            return None
    else:
        if (int(stamp1) - int(stamp0)) > int(max_bracket_ns):
            return None
    t_map = _transform(fused_xyz, quaternion_xyzw=fused_quat_xyzw)
    return t_map @ se3_inverse(t_lio)


def check_scan_ground_sanity(
    xyz_map,
    min_z_m=-1.1,
    max_underground_frac=0.20,
) -> Tuple[bool, str]:
    """Reject severely tilted/corrupted scans from a low-altitude map write.

    A healthy road/building scan keeps almost all returns at or above the
    ground plane.  When more than ``max_underground_frac`` of the finite
    points fall below ``min_z_m`` the scan is usually captured during a hard
    tilt/roll (or the pose is corrupted), so writing it would smear an
    underground fan through the map.  Empty and small (< 50 point) arrays are
    accepted so startup/sparse frames never trigger the guard.

    Returns ``(True, "")`` when the scan is safe to write, otherwise
    ``(False, reason)``.
    """
    points = np.asarray(xyz_map, dtype=np.float64)
    if points.size == 0 or points.ndim != 2 or points.shape[1] < 3:
        return True, ""
    points = points[:, :3]
    finite = np.all(np.isfinite(points), axis=1)
    points = points[finite]
    if len(points) < 50:
        return True, ""
    underground = int(np.count_nonzero(points[:, 2] < float(min_z_m)))
    underground_frac = underground / float(len(points))
    if underground_frac > float(max_underground_frac):
        return False, (
            "underground_frac=%.2f>%.2f (below z=%.2fm)"
            % (underground_frac, float(max_underground_frac), float(min_z_m))
        )
    return True, ""


def check_motion_write_gate(
    prev_stamp_ns,
    prev_quat_xyzw,
    stamp_ns,
    quat_xyzw,
    max_angular_vel_rad_s=0.0,
    max_tilt_deg=0.0,
    check_tilt=True,
    r_base_sensor=None,
):
    """Decide whether a LiDAR scan at ``(stamp_ns, quat_xyzw)`` is steady enough to write.

    Rejects scans captured during aggressive rotations (``angular_vel > max_angular_vel_rad_s``)
    or steep body pitch/roll tilts (``tilt_deg > max_tilt_deg``). When ``r_base_sensor``
    (3x3 rotation from sensor frame to level UAV body frame) is provided, the
    sensor mount tilt (e.g. 20 deg upright_tilted MID-360) is removed before
    computing body tilt.
    """
    q = np.asarray(quat_xyzw, dtype=np.float64)
    q_norm = float(np.linalg.norm(q))
    if not np.all(np.isfinite(q)) or q_norm <= 1e-12:
        return True, ""
    q = q / q_norm

    if check_tilt and float(max_tilt_deg) > 0.0:
        r_world_sensor = _quaternion_matrix(q)
        if r_base_sensor is not None:
            r_world_body = r_world_sensor @ np.asarray(r_base_sensor, dtype=np.float64).T
        else:
            r_world_body = r_world_sensor
        cos_tilt = max(-1.0, min(1.0, float(r_world_body[2, 2])))
        tilt_deg = math.degrees(math.acos(cos_tilt))
        if tilt_deg > float(max_tilt_deg):
            return False, f"tilt={tilt_deg:.1f}deg>{float(max_tilt_deg):.1f}deg"

    if (
        float(max_angular_vel_rad_s) > 0.0
        and prev_stamp_ns is not None
        and prev_quat_xyzw is not None
    ):
        dt_s = (int(stamp_ns) - int(prev_stamp_ns)) * 1e-9
        if 0.005 <= dt_s <= 1.0:
            pq = np.asarray(prev_quat_xyzw, dtype=np.float64)
            pq_norm = float(np.linalg.norm(pq))
            if np.all(np.isfinite(pq)) and pq_norm > 1e-12:
                pq = pq / pq_norm
                dot = min(1.0, abs(float(np.dot(pq, q))))
                d_angle = 2.0 * math.acos(dot)
                omega = d_angle / dt_s
                if omega > float(max_angular_vel_rad_s):
                    return False, f"omega={omega:.2f}rad/s>{float(max_angular_vel_rad_s):.2f}rad/s"

    return True, ""


# ---------------------------------------------------------------------------
# Opt-in UGV band / RViz thinning exports (pure NumPy; no ROS)
# ---------------------------------------------------------------------------
def _build_ugv_label_priority(taxonomy, size=256):
    """Derive the UGV dedup priority table from the semantic taxonomy.

    Priority inside one dedup cube is ``0 = lethal``, ``1 = ground`` and
    ``2 = unknown``.  Lethal classes are those whose ``traversable_prior`` is
    ``"lethal"`` (building/vegetation/vehicle in the current taxonomy); unknown
    covers class ``0`` and the taxonomy ``ignore_id``.  Every remaining class
    keeps the original "ground" priority of ``1`` so a road/unknown return can
    never erase a clearance voxel of the same cube.
    """
    table = np.full(int(size), 1, dtype=np.int8)
    for semantic_class in taxonomy.classes:
        class_id = int(semantic_class.id)
        if not 0 <= class_id < int(size):
            continue
        if str(semantic_class.traversable_prior).strip().lower() == "lethal":
            table[class_id] = 0
    # Class 0 and ignore_id are always "unknown"; this mirrors the original
    # hard-coded table where 0/255 stayed at priority 2 even if a taxonomy
    # entry for that ID claimed a lethal prior.
    for class_id in (0, int(taxonomy.ignore_id)):
        if 0 <= class_id < int(size):
            table[class_id] = 2
    return table


_TAXONOMY = load_taxonomy()
_UGV_LABEL_PRIORITY = _build_ugv_label_priority(_TAXONOMY)


def extract_ugv_band_points(xyz, labels, z_min=-1.2, z_max=2.3, voxel_m=0.10):
    """Extract the full-resolution map's UGV-height semantic band.

    Keeps finite points with ``z_min <= z <= z_max``.  When ``voxel_m > 0``,
    deduplicates them into ``voxel_m`` cubes keeping exactly one representative
    per cube.  Within a cube the taxonomy-derived priorities
    (:data:`_UGV_LABEL_PRIORITY`) apply: lethal classes outrank drivable
    ground, which outranks unknown/ignore ``0`` and ``ignore_id``; a road or
    unknown return therefore can never erase a vehicle/building/tree clearance
    voxel.

    Returns ``(xyz_out float32 [M, 3], labels_out uint8 [M])`` in input order.
    """
    points = np.asarray(xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("xyz must have shape [N, >=3]")
    points = points[:, :3]
    label_array = np.asarray(labels).reshape(-1)
    if len(label_array) != len(points):
        raise ValueError("labels must have one entry per point")
    label_array = label_array.astype(np.uint8, copy=False)

    if not (math.isfinite(float(z_min)) and math.isfinite(float(z_max))):
        raise ValueError("z_min and z_max must be finite")
    if float(z_min) > float(z_max):
        raise ValueError("z_min must not exceed z_max")
    if not math.isfinite(float(voxel_m)):
        raise ValueError("voxel_m must be finite")

    finite = np.isfinite(points).all(axis=1)
    finite &= (points[:, 2] >= float(z_min)) & (points[:, 2] <= float(z_max))
    points = points[finite]
    label_array = label_array[finite]
    if float(voxel_m) <= 0.0 or len(points) == 0:
        return (
            np.ascontiguousarray(points, dtype=np.float32),
            np.ascontiguousarray(label_array, dtype=np.uint8),
        )

    keys = np.floor(points / float(voxel_m)).astype(np.int64)
    ranks = _UGV_LABEL_PRIORITY[label_array].astype(np.uint64)
    _band_bias = 1 << 19
    _band_min = -(1 << 19)
    _band_max = (1 << 19) - 1
    if (
        int(keys.min()) >= _band_min
        and int(keys.max()) <= _band_max
    ):
        # Single-pass uint64 sort: 20 bits per axis (60 bits total, covering
        # +/-52 km at 0.10 m) in bits [2..61], priority rank (0=lethal,
        # 1=ground, 2=unknown) in bits [0..1].
        packed_voxel = (
            ((keys[:, 0] + _band_bias).astype(np.uint64) << np.uint64(40))
            | ((keys[:, 1] + _band_bias).astype(np.uint64) << np.uint64(20))
            | (keys[:, 2] + _band_bias).astype(np.uint64)
        )
        sort_key = (packed_voxel << np.uint64(2)) | ranks
        order = np.argsort(sort_key, kind="mergesort")
        sorted_voxels = packed_voxel[order]
        keep_mask = np.empty(len(sorted_voxels), dtype=bool)
        keep_mask[0] = True
        keep_mask[1:] = sorted_voxels[1:] != sorted_voxels[:-1]
        chosen = order[keep_mask]
    else:
        index = np.arange(len(points), dtype=np.int64)
        order = np.lexsort((index, ranks, keys[:, 2], keys[:, 1], keys[:, 0]))
        ordered_keys = keys[order]
        _, first = np.unique(ordered_keys, axis=0, return_index=True)
        chosen = order[first]
    chosen.sort()
    return (
        np.ascontiguousarray(points[chosen], dtype=np.float32),
        np.ascontiguousarray(label_array[chosen], dtype=np.uint8),
    )


def decimate_viz_cloud(xyz, colors, max_points):
    """Return a deterministic evenly-strided RViz subset of at most max_points.

    Only the opt-in visualization topic is thinned; the internal voxel map and
    ``LiveSemanticMapEngine.save_npz`` always stay at full resolution.
    ``max_points <= 0`` or an already-small cloud returns the inputs unchanged.
    """
    points = np.asarray(xyz)
    color_array = np.asarray(colors)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("xyz must have shape [N, >=3]")
    if color_array.ndim != 2 or color_array.shape[1] != 3:
        raise ValueError("colors must have shape [N, 3]")
    if len(points) != len(color_array):
        raise ValueError("xyz and colors must have the same number of rows")

    limit = int(max_points)
    if limit <= 0 or len(points) <= limit:
        return xyz, colors
    indices = np.linspace(0, len(points) - 1, limit, dtype=np.int64)
    return (
        np.ascontiguousarray(points[indices]),
        np.ascontiguousarray(color_array[indices]),
    )


def decimate_viz_cloud_with_labels(xyz, colors, labels, max_points):
    """Deterministic evenly-strided RViz subset keeping labels aligned."""
    points = np.asarray(xyz)
    color_array = np.asarray(colors)
    label_array = None if labels is None else np.asarray(labels)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("xyz must have shape [N, >=3]")
    if color_array.ndim != 2 or color_array.shape[1] != 3:
        raise ValueError("colors must have shape [N, 3]")
    if len(points) != len(color_array):
        raise ValueError("xyz and colors must have the same number of rows")
    if label_array is not None and (
        label_array.ndim != 1 or len(label_array) != len(points)
    ):
        raise ValueError("labels must have shape [N]")

    limit = int(max_points)
    if limit <= 0 or len(points) <= limit:
        return xyz, colors, labels
    indices = np.linspace(0, len(points) - 1, limit, dtype=np.int64)
    return (
        np.ascontiguousarray(points[indices]),
        np.ascontiguousarray(color_array[indices]),
        None if label_array is None else np.ascontiguousarray(label_array[indices]),
    )


def filter_dynamic_agent_points(
    xyz_map,
    agent_xyz,
    radius_m,
    z_min_offset_m=0.12,
    z_max_offset_m=1.60,
):
    """Return boolean keep-mask removing above-ground returns on a dynamic friendly agent.

    Only removes points inside the horizontal cylinder ``radius_m`` AND strictly
    above the road surface (``z >= agent_z + z_min_offset_m``) up to
    ``agent_z + z_max_offset_m`` so the ground underneath the agent stays intact.
    """
    arr = np.asarray(xyz_map, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 3:
        return np.ones(0, dtype=bool)
    if agent_xyz is None or float(radius_m) <= 0.0:
        return np.ones(arr.shape[0], dtype=bool)
    ax, ay, az = float(agent_xyz[0]), float(agent_xyz[1]), float(agent_xyz[2])
    if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)):
        return np.ones(arr.shape[0], dtype=bool)
    dx = arr[:, 0] - ax
    dy = arr[:, 1] - ay
    r2 = float(radius_m) * float(radius_m)
    in_agent = (
        ((dx * dx + dy * dy) <= r2)
        & (arr[:, 2] >= az + float(z_min_offset_m))
        & (arr[:, 2] <= az + float(z_max_offset_m))
    )
    return ~in_agent