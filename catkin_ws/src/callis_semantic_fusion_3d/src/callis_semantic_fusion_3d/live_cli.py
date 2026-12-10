"""ROS-free command-line surface for the live semantic fusion node.

This module is a faithful extraction of ``build_parser`` and ``_validate_args``
from ``scripts/live_semantic_fusion.py``.  It deliberately imports no ROS
symbols: only :mod:`argparse`, :mod:`math`, :mod:`pathlib` and the pure-NumPy
``live_extrinsics`` helpers are used, so the argument contract can be tested
offline.

``_validate_args`` keeps the upstream ``(parser, args)`` signature because it
reports every failure through ``parser.error``.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

# Allow importing the package when this file is loaded as a top-level module
# (e.g. ``python live_cli.py`` or a direct ``import live_cli``).
_PACKAGE_SRC = Path(__file__).resolve().parents[1]
if str(_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_SRC))

from callis_semantic_fusion_3d.live_extrinsics import (  # noqa: E402
    default_class_config,
    default_sensor_frames,
)

# Mirrors ``scripts/holo_viz_palette.VIZ_STYLES`` without pulling the scripts
# directory (or NumPy palette tables) into this ROS-free CLI module.
_VIZ_STYLES = ("solid", "holo_semantic", "holo_elevation")

__all__ = ['build_parser', '_validate_args']


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor-frames", type=Path, default=default_sensor_frames(),
                        help="callis_sim/config/sensor_frames.json")
    parser.add_argument("--lidar-install", default="upright_tilted",
                        help="MID-360 installation profile from sensor_frames.json")
    parser.add_argument("--rgb-install", default="forward_down_30",
                        help="RGB installation profile from sensor_frames.json")
    parser.add_argument("--class-config", type=Path, default=default_class_config(),
                        help="semantic_classes_v1.json taxonomy")
    parser.add_argument("--voxel-m", type=float, default=0.10)
    parser.add_argument("--scan-min-range-m", type=float, default=0.0,
                        help="minimum LiDAR point distance from sensor origin in metres (0 disables)")
    parser.add_argument("--scan-max-range-m", type=float, default=0.0,
                        help="maximum LiDAR point distance from sensor origin in metres (0 disables)")
    parser.add_argument("--min-voxel-points", type=int, default=1,
                        help="minimum accumulated LiDAR hits required for a voxel to be published/saved")
    parser.add_argument("--camera-max-depth-m", type=float, default=30.0)
    parser.add_argument("--z-buffer-tolerance-m", type=float, default=0.25)
    parser.add_argument("--zbuf-dilate-px", type=int, default=0,
                        help="foreground z-buffer dilation radius in pixels (0 disables)")
    parser.add_argument("--boundary-erode-px", type=int, default=0,
                        help="semantic class transition erosion radius in pixels (0 disables)")
    parser.add_argument("--weight-ref-range-m", type=float, default=20.0,
                        help="range-dependent vote weight half-value distance in metres")
    parser.add_argument("--denoise-isolated", dest="denoise_isolated",
                        action="store_true", default=False,
                        help="remove isolated 3-D known-class salt-and-pepper voxels on reassembly/save")
    parser.add_argument("--no-denoise-isolated", dest="denoise_isolated",
                        action="store_false",
                        help="disable isolated 3-D voxel label denoising")
    parser.add_argument("--height-prior", dest="height_prior",
                        action="store_true", default=False,
                        help="suppress elevated ground/vehicle misclassifications using local ground height")
    parser.add_argument("--no-height-prior", dest="height_prior",
                        action="store_false",
                        help="disable local ground height prior")
    parser.add_argument("--filter-isolated-geometry", dest="filter_isolated_geometry",
                        action="store_true", default=False,
                        help="drop isolated single-hit stray geometry voxels on submap reassembly")
    parser.add_argument("--isolated-min-neighbors", type=int, default=3,
                        help="minimum coarse-grid 3x3x3 neighbours required to keep a 1-hit voxel")
    parser.add_argument("--isolated-coarse-scale", type=int, default=2,
                        help="coarse-grid cell factor for isolated-geometry filter (e.g. 3 at 0.05 m = 0.15 m)")
    parser.add_argument("--filter-underground-below-m", type=float, default=0.0,
                        help="drop voxels deeper than this many metres below local ground (0 disables)")
    parser.add_argument("--smooth-semantic-passes", type=int, default=0,
                        help="3-D neighbourhood smoothing passes for low-confidence boundary labels")
    parser.add_argument("--max-write-angular-vel-rad-s", type=float, default=0.0,
                        help="skip LiDAR map write above this body angular speed in rad/s (0 disables)")
    parser.add_argument("--max-write-tilt-deg", type=float, default=0.0,
                        help="skip LiDAR map write above this body pitch/roll tilt in degrees (0 disables)")
    parser.add_argument("--mask-dynamic-pose-topic", default="",
                        help="optional PoseStamped topic of a friendly ground agent to mask from static map writes")
    parser.add_argument("--mask-dynamic-radius-m", type=float, default=1.15,
                        help="horizontal exclusion radius around dynamic friendly agent in metres")
    parser.add_argument("--mask-dynamic-max-age-s", type=float, default=2.5,
                        help="maximum pose age before dynamic agent masking expires")
    parser.add_argument("--min-views", type=int, default=2)
    parser.add_argument("--min-confidence", type=float, default=0.35)
    parser.add_argument("--single-view-min-confidence", type=float, default=0.75)
    parser.add_argument("--max-gap-ms", type=float, default=220.0)
    parser.add_argument("--fusion-rate-hz", type=float, default=2.5)
    parser.add_argument("--publish-rate-hz", type=float, default=1.5)
    parser.add_argument("--pose-rate-hz", type=float, default=20.0,
                        help="max publish rate for /callis/live/uav_pose from odometry (Hz)")
    parser.add_argument("--viz-publish-interval-s", type=float, default=0.0,
                        help="minimum wall-time seconds between opt-in --viz-topic "
                             "PointCloud2 publishes (0 disables extra throttling)")
    parser.add_argument("--ugv-band-topic", default="",
                        help="optional full-resolution UGV height-band semantic topic (empty disables)")
    parser.add_argument("--ugv-band-z-min", type=float, default=-1.2,
                        help="minimum map Z for the opt-in UGV band export in metres")
    parser.add_argument("--ugv-band-z-max", type=float, default=2.3,
                        help="maximum map Z for the opt-in UGV band export in metres")
    parser.add_argument("--ugv-band-voxel-m", type=float, default=0.10,
                        help="UGV band dedup cube edge in metres (<=0 disables dedup)")
    parser.add_argument("--viz-topic", default="",
                        help="optional decimated or tiled RViz PointCloud2 topic (empty disables)")
    parser.add_argument("--viz-max-points", type=int, default=0,
                        help="max points for non-tiled opt-in viz topic (0 disables decimation)")
    parser.add_argument("--viz-tiled", action="store_true", default=False,
                        help="stream full-resolution 8 m x 8 m dirty tiles to --viz-topic with zero decimation")
    parser.add_argument("--viz-tile-rate-hz", type=float, default=4.0,
                        help="dirty-tile streaming timer frequency in Hz when --viz-tiled is enabled")
    parser.add_argument("--viz-tiles-per-tick", type=int, default=16,
                        help="maximum number of 8 m x 8 m tiles published per tick when --viz-tiled is enabled")
    parser.add_argument("--viz-style", choices=_VIZ_STYLES,
                        default="solid",
                        help="RViz color aesthetic for --viz-topic (solid, holo_semantic, holo_elevation)")
    parser.add_argument("--viz-z-min", type=float, default=-0.5,
                        help="lower level-Z bound (m) for holographic color modulation")
    parser.add_argument("--viz-z-max", type=float, default=12.0,
                        help="upper level-Z bound (m) for holographic color modulation")
    parser.add_argument("--viz-bead-spacing-m", type=float, default=4.0,
                        help="arc-length spacing (m) for glowing holographic trajectory beads")
    parser.add_argument("--map-frame", default="callis_map",
                        help="level parent frame for the static map -> camera_init TF")
    parser.add_argument("--publish-level-tf", dest="publish_level_tf",
                        action="store_true", default=True,
                        help="broadcast the latched level /tf_static (default)")
    parser.add_argument("--no-publish-level-tf", dest="publish_level_tf",
                        action="store_false",
                        help="do not broadcast the level transform")
    parser.add_argument("--ready-file", type=Path,
                        help="write this file once first Odometry and cloud arrive")
    parser.add_argument("--save-final-npz", type=Path,
                        help="save the incremental map on clean shutdown")
    parser.add_argument("--gnss-fusion", action="store_true", default=False,
                        help="consume LIO-GNSS pose-graph backend and reassemble keyframe semantic submaps")
    parser.add_argument("--gnss-odom-topic", default="/callis/lio_gnss/odometry",
                        help="corrected odometry topic from lio_gnss_fusion_node")
    parser.add_argument("--gnss-keyframes-topic", default="/callis/lio_gnss/keyframe_poses",
                        help="latched JSON optimized keyframe poses from lio_gnss_fusion_node")
    parser.add_argument("--gnss-stats-topic", default="/callis/lio_gnss/stats",
                        help="JSON diagnostics topic from lio_gnss_fusion_node (for lio_degraded gating)")
    parser.add_argument("--submap-keyframe-dist-m", type=float, default=3.0,
                        help="translation spacing for local semantic submap chunks")
    parser.add_argument("--submap-reassemble-threshold-m", type=float, default=0.35,
                        help="trigger online global submap reassembly when a keyframe shifts by at least this distance")
    parser.add_argument("--submap-reassemble-chunks", type=int, default=25,
                        help="also trigger async submap reassembly every N new submap chunks (0 disables)")
    parser.add_argument("--submap-reassemble-interval-s", type=float, default=45.0,
                        help="also trigger async submap reassembly after this many seconds with new chunks (0 disables)")
    parser.add_argument("--ugv-coop", action="store_true", default=False,
                        help="enable air-ground cooperative mapping from UGV registered LiDAR and RGB segmentation")
    parser.add_argument("--ugv-cloud-topic", default="/callis/ugv/registered_cloud",
                        help="gated UGV registered PointCloud2 topic in callis_map frame")
    parser.add_argument("--ugv-pose-topic", default="/callis/ugv/pose",
                        help="UGV PoseStamped topic in callis_map frame")
    parser.add_argument("--ugv-camera-info-topic", default="/ugv/rgb/camera_info",
                        help="UGV RGB CameraInfo topic")
    parser.add_argument("--ugv-class-topic", default="/ugv/semantic_segmentation/class_id",
                        help="UGV semantic segmentation mono8 class_id topic")
    parser.add_argument("--ugv-confidence-topic", default="/ugv/semantic_segmentation/confidence",
                        help="UGV semantic segmentation mono8 confidence topic")
    parser.add_argument("--ugv-source-weight", type=float, default=0.75,
                        help="prior semantic vote weight for UGV observations relative to UAV=1.0")
    parser.add_argument("--ugv-camera-max-depth-m", type=float, default=18.0,
                        help="maximum projection depth (m) for UGV RGB semantic fusion")
    parser.add_argument("--ugv-camera-xyz", default="0.34,0.0,0.34",
                        help="UGV camera link translation x,y,z (m) in base_link")
    parser.add_argument("--ugv-camera-rpy", default="0.0,0.08,0.0",
                        help="UGV camera link roll,pitch,yaw (rad) in base_link")
    parser.add_argument("--source-viz-topic", default="/callis/live/semantic_map_source_viz",
                        help="optional connection-gated UAV/UGV/Both source-colored PointCloud2 topic")
    parser.add_argument("--uav-prior-topic", default="/callis/live/uav_prior_tiles",
                        help="pure UAV-only 8 m tile stream for UGV ICP localization (zero self-pollution)")
    return parser


def _validate_args(parser, args):
    if not args.sensor_frames.is_file():
        parser.error(f"--sensor-frames does not exist: {args.sensor_frames}")
    if not args.class_config.is_file():
        parser.error(f"--class-config does not exist: {args.class_config}")
    if args.voxel_m <= 0.0:
        parser.error("--voxel-m must be positive")
    if args.scan_min_range_m < 0.0 or not math.isfinite(args.scan_min_range_m):
        parser.error("--scan-min-range-m must be non-negative")
    if args.scan_max_range_m < 0.0 or not math.isfinite(args.scan_max_range_m):
        parser.error("--scan-max-range-m must be non-negative")
    if args.scan_max_range_m > 0.0 and args.scan_max_range_m <= args.scan_min_range_m:
        parser.error("--scan-max-range-m must exceed --scan-min-range-m")
    if args.min_voxel_points < 1:
        parser.error("--min-voxel-points must be positive")
    if args.camera_max_depth_m <= 0.0:
        parser.error("--camera-max-depth-m must be positive")
    if args.z_buffer_tolerance_m < 0.0:
        parser.error("--z-buffer-tolerance-m must be non-negative")
    if args.zbuf_dilate_px < 0:
        parser.error("--zbuf-dilate-px must be non-negative")
    if args.boundary_erode_px < 0:
        parser.error("--boundary-erode-px must be non-negative")
    if args.weight_ref_range_m <= 0.0 or not math.isfinite(args.weight_ref_range_m):
        parser.error("--weight-ref-range-m must be a positive finite value")
    if args.min_views < 1:
        parser.error("--min-views must be positive")
    if not 0.0 <= args.min_confidence <= 1.0:
        parser.error("--min-confidence must be within [0, 1]")
    if not 0.0 <= args.single_view_min_confidence <= 1.0:
        parser.error("--single-view-min-confidence must be within [0, 1]")
    if args.max_gap_ms < 0.0:
        parser.error("--max-gap-ms must be non-negative")
    if args.fusion_rate_hz <= 0.0 or not math.isfinite(args.fusion_rate_hz):
        parser.error("--fusion-rate-hz must be a positive finite value")
    if args.publish_rate_hz <= 0.0 or not math.isfinite(args.publish_rate_hz):
        parser.error("--publish-rate-hz must be a positive finite value")
    if args.pose_rate_hz < 0.0 or not math.isfinite(args.pose_rate_hz):
        parser.error("--pose-rate-hz must be a non-negative finite value")
    if (not math.isfinite(args.viz_publish_interval_s)
            or args.viz_publish_interval_s < 0.0):
        parser.error("--viz-publish-interval-s must be a non-negative finite value")
    if not math.isfinite(args.ugv_band_z_min) or not math.isfinite(args.ugv_band_z_max):
        parser.error("--ugv-band-z-min/--ugv-band-z-max must be finite")
    if args.ugv_band_z_min > args.ugv_band_z_max:
        parser.error("--ugv-band-z-min must not exceed --ugv-band-z-max")
    if not math.isfinite(args.ugv_band_voxel_m) or args.ugv_band_voxel_m < 0.0:
        parser.error("--ugv-band-voxel-m must be non-negative and finite")
    if args.viz_max_points < 0:
        parser.error("--viz-max-points must be non-negative")
    if not math.isfinite(args.viz_tile_rate_hz) or args.viz_tile_rate_hz <= 0.0:
        parser.error("--viz-tile-rate-hz must be a positive finite value")
    if args.viz_tiles_per_tick < 1:
        parser.error("--viz-tiles-per-tick must be >= 1")
    if not math.isfinite(args.viz_z_min) or not math.isfinite(args.viz_z_max):
        parser.error("--viz-z-min/--viz-z-max must be finite")
    if args.viz_z_max <= args.viz_z_min:
        parser.error("--viz-z-max must exceed --viz-z-min")
    if not math.isfinite(args.viz_bead_spacing_m) or args.viz_bead_spacing_m <= 0.0:
        parser.error("--viz-bead-spacing-m must be a positive finite value")
    if not args.map_frame:
        parser.error("--map-frame must be a non-empty frame name")
