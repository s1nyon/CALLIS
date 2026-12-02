"""Scheme B: RTK/IMU POS Prior + Strictly-Gated Local Sliding-Window Point Cloud Refinement.

Builds on Scheme A's real-time ESKF POS prior and maintains a pure-NumPy sliding-window
voxel-plane submap of recent ground/structure patches (zero scipy dependency, O(N) lookup).
For each new LiDAR scan:
  1. Projects scan using Scheme A POS prior.
  2. Looks up planar voxel cells (centroid + PCA normal) in the local sliding-window submap.
  3. Solves a strongly-regularized 3-DOF adjustment [delta_z, delta_roll, delta_pitch]
     that minimizes point-to-plane residuals while staying tightly anchored to Scheme A POS:
       min  sum_i w_i * (n_i^T (p_i(dx) - c_i))^2 + dx^T Lambda_prior dx
     Crucially, horizontal XY is NEVER pulled off RTK on flat roads!
  4. Applies Hessian eigenvalue degeneracy gating and strict bounds
     (|delta_z| <= 0.25 m, |delta_rp| <= 0.40 deg) to prevent flat-road drift while
     eliminating strip-to-strip ghosting from residual IMU attitude drift.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Deque, Dict, Optional, Tuple

import numpy as np

from .georef_utils import (
    GeorefConfig,
    GnssMeasurement,
    ImuMeasurement,
    PoseEstimate,
    exp_so3,
    project_scan_to_world,
    voxel_downsample,
)
from .scheme_a_eskf import SchemeAEskfEstimator


class SchemeBPosRefinementEstimator:
    """Scheme B: Scheme A POS + strictly-gated local voxel-plane refinement."""

    def __init__(self, cfg: Optional[GeorefConfig] = None) -> None:
        self.cfg = cfg or GeorefConfig()
        self.eskf = SchemeAEskfEstimator(self.cfg)
        self._submap_chunks: Deque[np.ndarray] = deque(maxlen=25)
        self._plane_cell_m: float = 3.0
        # Map (ix, iy, iz) -> (centroid (3,), normal (3,))
        self._plane_map: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}
        self._scans_since_rebuild = 0
        self.refinement_applied_count = 0
        self.refinement_skipped_count = 0

    def predict_imu(self, imu: ImuMeasurement) -> Optional[PoseEstimate]:
        return self.eskf.predict_imu(imu)

    def update_gnss(self, gnss: GnssMeasurement) -> Optional[PoseEstimate]:
        return self.eskf.update_gnss(gnss)

    def current_pose(self) -> PoseEstimate:
        return self.eskf.current_pose()

    def _rebuild_plane_map(self) -> None:
        """Build local planar patch map (centroid, normal) from sliding-window submap."""
        self._plane_map.clear()
        if not self._submap_chunks:
            return
        merged = np.vstack(list(self._submap_chunks))
        if merged.shape[0] > self.cfg.refine_max_submap_points:
            idx = np.linspace(0, merged.shape[0] - 1, self.cfg.refine_max_submap_points, dtype=np.int64)
            merged = merged[idx]

        cell_m = self._plane_cell_m
        keys = np.floor(merged / cell_m).astype(np.int64)
        # Group points by integer cell key using lexicographical sort
        order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
        keys_s = keys[order]
        pts_s = merged[order]

        if keys_s.shape[0] == 0:
            return
        diffs = np.any(keys_s[1:] != keys_s[:-1], axis=1)
        boundaries = np.concatenate(([0], np.flatnonzero(diffs) + 1, [keys_s.shape[0]]))

        for start, end in zip(boundaries[:-1], boundaries[1:]):
            count = int(end - start)
            if count < 5:
                continue
            pts_cell = pts_s[start:end]
            centroid = np.mean(pts_cell, axis=0)
            centered = pts_cell - centroid
            cov = (centered.T @ centered) / float(count)
            eigvals, eigvecs = np.linalg.eigh(cov)
            # Keep well-conditioned planar patches
            if eigvals[0] < 0.08 * max(float(eigvals[1]), 1e-6) and eigvals[1] > 1e-3:
                normal = eigvecs[:, 0]
                if normal[2] < 0.0:
                    normal = -normal
                k = (int(keys_s[start, 0]), int(keys_s[start, 1]), int(keys_s[start, 2]))
                self._plane_map[k] = (centroid, normal)
        self._scans_since_rebuild = 0

    def _push_submap_chunk(self, world_pts: np.ndarray, force_rebuild: bool = False) -> None:
        self._submap_chunks.append(voxel_downsample(world_pts, self.cfg.refine_voxel_m))
        self._scans_since_rebuild += 1
        if force_rebuild or self._scans_since_rebuild >= 2:
            self._rebuild_plane_map()

    def refine_and_project_scan(
        self,
        pts_lidar: np.ndarray,
        prior_pose: Optional[PoseEstimate] = None,
    ) -> Tuple[PoseEstimate, np.ndarray]:
        """Refine pose [dz, droll, dpitch] against local voxel-plane submap."""
        pose = prior_pose if prior_pose is not None else self.eskf.current_pose()
        world_prior = project_scan_to_world(pts_lidar, pose, self.cfg)
        if world_prior.shape[0] < self.cfg.refine_min_correspondences:
            self.refinement_skipped_count += 1
            return pose, world_prior

        if len(self._plane_map) < 15:
            self._push_submap_chunk(world_prior, force_rebuild=True)
            self.refinement_skipped_count += 1
            return pose, world_prior

        # Subsample query points for fast 10 Hz+ real-time execution
        n_q = min(800, world_prior.shape[0])
        q_idx = np.linspace(0, world_prior.shape[0] - 1, n_q, dtype=np.int64)
        q_pts = world_prior[q_idx]
        q_keys = np.floor(q_pts / self._plane_cell_m).astype(np.int64)

        p_src_list = []
        p_tgt_list = []
        n_list = []
        max_r = self.cfg.refine_correspondence_radius_m

        for pt, k_arr in zip(q_pts, q_keys):
            k = (int(k_arr[0]), int(k_arr[1]), int(k_arr[2]))
            patch = self._plane_map.get(k)
            if patch is None:
                continue
            centroid, normal = patch
            dist_plane = abs(float(np.dot(normal, pt - centroid)))
            if dist_plane <= max_r:
                p_src_list.append(pt)
                p_tgt_list.append(centroid)
                n_list.append(normal)

        if len(p_src_list) < self.cfg.refine_min_correspondences:
            self._push_submap_chunk(world_prior)
            self.refinement_skipped_count += 1
            return pose, world_prior

        p_src = np.asarray(p_src_list, dtype=np.float64)
        p_tgt = np.asarray(p_tgt_list, dtype=np.float64)
        normals = np.asarray(n_list, dtype=np.float64)

        # Linearized point-to-plane system for x = [dz, droll_world, dpitch_world]
        rel = p_src - pose.pos_enu[None, :]
        r = np.einsum("ki,ki->k", normals, p_tgt - p_src)
        abs_r = np.abs(r)
        huber_d = 0.15
        weights = np.where(abs_r <= huber_d, 1.0, huber_d / np.maximum(abs_r, 1e-9))

        rel_x_n = np.cross(rel, normals)
        J = np.column_stack((normals[:, 2], rel_x_n[:, 0], rel_x_n[:, 1]))

        JW = J * weights[:, None]
        H = JW.T @ J
        b = JW.T @ r

        # Degeneracy check before adding prior
        h_eigs = np.linalg.eigvalsh(H)
        if float(h_eigs[0]) < 1.0:
            self._push_submap_chunk(world_prior)
            self.refinement_skipped_count += 1
            return pose, world_prior

        # Strong Tikhonov prior toward Scheme A RTK/IMU POS
        Lambda = np.diag(
            [
                self.cfg.refine_prior_weight_z,
                self.cfg.refine_prior_weight_rp,
                self.cfg.refine_prior_weight_rp,
            ]
        )
        dx = np.linalg.solve(H + Lambda, b)

        max_dz = float(self.cfg.refine_max_delta_z_m)
        max_drp = math.radians(float(self.cfg.refine_max_delta_rp_deg))
        dz = float(np.clip(dx[0], -max_dz, max_dz))
        droll = float(np.clip(dx[1], -max_drp, max_drp))
        dpitch = float(np.clip(dx[2], -max_drp, max_drp))

        dR_world = exp_so3(np.array([droll, dpitch, 0.0], dtype=np.float64))
        refined_pos = pose.pos_enu.copy()
        refined_pos[2] += dz
        refined_rot = dR_world @ pose.rot_eb

        refined_pose = PoseEstimate(
            stamp_s=pose.stamp_s,
            pos_enu=refined_pos,
            vel_enu=pose.vel_enu.copy(),
            rot_eb=refined_rot,
            gyro_bias=pose.gyro_bias.copy(),
            accel_bias=pose.accel_bias.copy(),
            pos_cov=pose.pos_cov.copy(),
            rot_cov=pose.rot_cov.copy(),
            gnss_rejected=pose.gnss_rejected,
            refinement_applied=True,
            refinement_delta_z_m=dz,
            refinement_delta_rp_deg=math.degrees(math.hypot(droll, dpitch)),
        )
        world_refined = project_scan_to_world(pts_lidar, refined_pose, self.cfg)
        self.refinement_applied_count += 1
        self._push_submap_chunk(world_refined)
        return refined_pose, world_refined
