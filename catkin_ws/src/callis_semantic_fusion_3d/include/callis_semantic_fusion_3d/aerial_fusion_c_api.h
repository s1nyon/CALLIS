#ifndef CALLIS_SEMANTIC_FUSION_3D_AERIAL_FUSION_C_API_H_
#define CALLIS_SEMANTIC_FUSION_3D_AERIAL_FUSION_C_API_H_

/*
 * Stable extern "C" ABI for callis::fusion::AerialSlidingWindowFusion.
 *
 * Design notes
 * ------------
 *  - All structs use only fixed-width integer types and IEEE-754 float/double,
 *    so their layout is identical in C, C++ and Python ctypes on the same
 *    platform/ABI. No bool, no size_t, no pointers inside public structs.
 *  - Handles are opaque. Ownership:
 *      * A CallisAerialFusionHandle is created by callis_aerial_fusion_create()
 *        and must be released exactly once with callis_aerial_fusion_destroy().
 *      * A CallisMapSnapshotHandle owns an immutable FinalizedMap. It is
 *        produced by finalize_all()/snapshot_active() and must be released
 *        with callis_map_snapshot_destroy(). It stays valid independently of
 *        the fusion handle (including after that handle is destroyed).
 *  - Every entry point catches all C++ exceptions; no exception ever crosses
 *    the C ABI. Functions never throw and never abort on bad input.
 *  - Error convention: pointer-returning functions return NULL on failure;
 *    32-bit status functions return 0 on success and -1 on failure (NULL
 *    handle, NULL required out-parameter, or out-of-range index); 64-bit
 *    count-returning functions return 0 on failure.
 *  - Optional out buffers are skipped when NULL, which lets Python pass
 *    None for the arrays it does not need (no allocation, no copy).
 *  - Thread safety: none. A given handle must not be used from two threads
 *    concurrently; use an external mutex in the Python layer.
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handle wrapping callis::fusion::AerialSlidingWindowFusion. */
typedef struct CallisAerialFusionHandle CallisAerialFusionHandle;

/* Opaque handle owning a callis::fusion::FinalizedMap snapshot. */
typedef struct CallisMapSnapshotHandle CallisMapSnapshotHandle;

/*
 * Mirror of callis::fusion::AerialFusionConfig.
 * Fill with callis_aerial_fusion_default_config() and override fields.
 */
typedef struct CallisAerialFusionConfigC {
  double voxel_m;
  double chunk_size_m;
  double active_window_radius_m;
  double fuse_chunk_radius_m;
  double z_buffer_tol_m;
  double min_depth_m;
  double max_depth_m;
  float min_confidence;
  int32_t min_views;
  float single_view_min_conf;
  float weight_ref_alt_m;
  float weight_scale_m;
  uint64_t max_frozen_chunks; /* 0 = unlimited */
} CallisAerialFusionConfigC;

/* Mirror of callis::fusion::FusionStats. */
typedef struct CallisFusionStatsC {
  uint64_t active_voxels;
  uint64_t peak_active_voxels;
  uint64_t active_chunks;
  uint64_t frozen_chunks;
  uint64_t total_evicted_chunks;
  uint64_t fused_rgb_frames;
  double last_insert_ms;
  double last_fuse_ms;
} CallisFusionStatsC;

/* Default configuration (same values as AerialFusionConfig{}). */
CallisAerialFusionConfigC callis_aerial_fusion_default_config(void);

/*
 * Create a fusion handle. cfg == NULL selects the defaults.
 * Returns NULL on allocation failure or invalid configuration.
 */
CallisAerialFusionHandle* callis_aerial_fusion_create(
    const CallisAerialFusionConfigC* cfg);

/* Destroy a handle. NULL is a no-op. */
void callis_aerial_fusion_destroy(CallisAerialFusionHandle* h);

/* Drop all voxels, chunks, frozen chunks and staged chunks. NULL is a no-op. */
void callis_aerial_fusion_reset(CallisAerialFusionHandle* h);

/*
 * Insert one world-frame ENU scan, xyz = [x0,y0,z0, x1,y1,z1, ...].
 * Returns the number of chunks evicted from the active sliding window
 * during this call (0 on NULL handle / NULL data).
 */
uint64_t callis_aerial_fusion_insert_f64(CallisAerialFusionHandle* h,
                                         const double* xyz,
                                         uint64_t num_points,
                                         double uav_x, double uav_y);

/* float32 variant of insert_f64 (halves Python->C copy cost). */
uint64_t callis_aerial_fusion_insert_f32(CallisAerialFusionHandle* h,
                                         const float* xyz,
                                         uint64_t num_points,
                                         double uav_x, double uav_y);

/*
 * Project a semantic RGB frame into the map.
 *   R_wc : 9 doubles, row-major camera-optical -> world ENU rotation.
 *   t_wc : 3 doubles, camera-optical center in world ENU.
 *   class_id_img / conf_img : row-major height * width.
 * Returns the number of voxels updated (0 on NULL handle / invalid input).
 */
uint64_t callis_aerial_fusion_fuse_rgb(
    CallisAerialFusionHandle* h,
    const double R_wc[9], const double t_wc[3],
    double fx, double fy, double cx, double cy,
    int32_t width, int32_t height,
    const uint8_t* class_id_img, const float* conf_img);

/* Copy current stats into *out_stats. Returns 0 on success, -1 on NULL. */
int32_t callis_aerial_fusion_get_stats(const CallisAerialFusionHandle* h,
                                       CallisFusionStatsC* out_stats);

/*
 * Snapshot exports. Both produce an independent, immutable copy of the map
 * and return NULL on NULL handle or allocation failure.
 */
CallisMapSnapshotHandle* callis_aerial_fusion_finalize_all(
    const CallisAerialFusionHandle* h);
CallisMapSnapshotHandle* callis_aerial_fusion_snapshot_active(
    const CallisAerialFusionHandle* h);

/* Number of points in the snapshot (0 for NULL). */
uint64_t callis_map_snapshot_size(const CallisMapSnapshotHandle* snap);

/*
 * Copy snapshot arrays into caller-owned buffers. Any out pointer may be NULL.
 *   out_xyz          : 3 * N floats, [x0,y0,z0, x1,y1,z1, ...]
 *   out_labels       : N uint8
 *   out_confidence   : N float
 *   out_obs_counts   : N int32
 *   out_point_counts : N int32
 *   out_class_scores : 7 * N floats, row-major per voxel [N, 7] (voxel * 7 + class)
 * Returns 0 on success, -1 on NULL snapshot or inconsistent internal data.
 */
int32_t callis_map_snapshot_copy(const CallisMapSnapshotHandle* snap,
                                 float* out_xyz,
                                 uint8_t* out_labels,
                                 float* out_confidence,
                                 int32_t* out_obs_counts,
                                 int32_t* out_point_counts,
                                 float* out_class_scores);

/* Destroy a snapshot. NULL is a no-op. */
void callis_map_snapshot_destroy(CallisMapSnapshotHandle* snap);

/*
 * Stage H3 streaming: move all frozen chunks out of the fusion handle and into
 * an internal staging buffer owned by that handle, returning how many chunks
 * are now staged. The previous staged batch is discarded. Staged chunks remain
 * readable through the two functions below until the next pop or reset.
 */
uint64_t callis_aerial_fusion_pop_frozen_count(CallisAerialFusionHandle* h);

/* Read chunk coordinates and voxel count of staged chunk idx. 0 / -1. */
int32_t callis_aerial_fusion_get_staged_frozen_meta(
    const CallisAerialFusionHandle* h, uint64_t idx,
    int32_t* out_cx, int32_t* out_cy, uint64_t* out_num_voxels);

/*
 * Copy the payload of staged chunk idx.
 * Buffer sizes follow the chunk's voxel count N from get_staged_frozen_meta():
 *   out_xyz 3*N, out_labels N, out_confidence N, out_obs_counts N,
 *   out_point_counts N, out_class_scores 7*N.
 * Any out pointer may be NULL. Returns 0 on success, -1 on bad index/NULL.
 */
int32_t callis_aerial_fusion_copy_staged_frozen(
    const CallisAerialFusionHandle* h, uint64_t idx,
    float* out_xyz, uint8_t* out_labels, float* out_confidence,
    int32_t* out_obs_counts, int32_t* out_point_counts,
    float* out_class_scores);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* CALLIS_SEMANTIC_FUSION_3D_AERIAL_FUSION_C_API_H_ */