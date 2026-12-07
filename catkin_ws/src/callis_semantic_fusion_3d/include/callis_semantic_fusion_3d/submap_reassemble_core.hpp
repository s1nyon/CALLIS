// Pure C++17 global reassembly engine for 0.08 m low-altitude keyframe submaps.
//
// This header is intentionally free of ROS, Eigen and any third-party
// dependency.  It exposes both a C++ API in callis::low_alt_submap and a
// stable extern "C" ABI suitable for ctypes / pybind / C consumers.
//
// Numerical policy mirrors keyframe_submap_store.py together with
// semantic_projection_filters.py and semantic_fusion_utils.py.
#ifndef CALLIS_SEMANTIC_FUSION_3D_SUBMAP_REASSEMBLE_CORE_HPP_
#define CALLIS_SEMANTIC_FUSION_3D_SUBMAP_REASSEMBLE_CORE_HPP_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <memory>
#include <vector>
#endif

#define CALLIS_SUBMAP_MAX_CLASSES 16

#ifdef __cplusplus
extern "C" {
#endif

// POD configuration.  Always initialise it with callis_submap_default_config()
// before overriding individual fields.
typedef struct CallisSubmapReassembleConfig {
  double voxel_m;                       // > 0, default 0.08
  int32_t n_classes;                    // 1..16, default 7
  uint8_t class_ids[16];                // first n_classes entries used
  int32_t min_voxel_points;             // <= 1 disables the sparse filter
  double filter_underground_below_m;    // <= 0 disables the filter
  double underground_cell_m;            // XY cell side, default 10.0
  double underground_percentile;        // 0..100, default 10.0
  int32_t filter_isolated_geometry;     // 0 disables
  int32_t isolated_min_neighbors;       // default 3
  int32_t isolated_max_point_count;     // default 1
  int32_t isolated_coarse_scale;        // >= 1, default 2
  int32_t height_prior;                 // 0 disables
  double ground_max_h_m;                // default 2.5
  double vehicle_max_h_m;               // default 3.2
  double height_prior_cell_m;           // default 10.0
  int32_t min_views;                    // >= 1, default 2
  float single_view_min_confidence;     // < 0 disables the single-view gate
  int32_t denoise_isolated;             // 0 disables
  int32_t denoise_min_agree_neighbors;  // default 4
  int32_t denoise_max_self_neighbors;   // default 1
  int32_t smooth_semantic_passes;       // <= 0 disables
  int32_t smooth_min_agree_neighbors;   // default 5
  int32_t smooth_margin;                // default 2
  int32_t smooth_max_obs;               // default 2
  float smooth_max_conf;                // default 0.72
} CallisSubmapReassembleConfig;

// POD result statistics.  voxel_count is the number of voxels surviving every
// geometric/semantic filter, i.e. the length N of every output array.
typedef struct CallisSubmapReassembleStats {
  uint64_t voxel_count;
  uint64_t filtered_sparse_voxels;
  uint64_t filtered_underground_voxels;
  uint64_t filtered_isolated_voxels;
  uint64_t height_prior_suppressed;
  uint64_t denoised_voxels;
  uint64_t smoothed_voxels;
  double elapsed_ms;
} CallisSubmapReassembleStats;

// Default configuration (all documented defaults above).
CallisSubmapReassembleConfig callis_submap_default_config(void);

// Reassemble all chunks into the map frame and run the post-processing chain.
//
// chunk_offsets has n_chunks + 1 entries and must be non-decreasing; chunk c
// spans [chunk_offsets[c], chunk_offsets[c + 1]).  chunk_poses is n_chunks
// row-major 4x4 rigid transforms T_map_anchor.  raw_* arrays are indexed by
// the concatenated chunk row and have shapes [M, 3], [M], [M, C], [M, C], [M].
//
// Returns an opaque handle, or NULL on invalid arguments / allocation failure.
// The handle owns immutable result arrays; release it with
// callis_submap_result_destroy().
void* callis_submap_reassemble(
    const CallisSubmapReassembleConfig* cfg,
    uint64_t n_chunks,
    const int64_t* chunk_offsets,
    const double* chunk_poses,
    const double* raw_xyz,
    const uint32_t* raw_counts,
    const float* raw_scores,
    const uint16_t* raw_votes,
    const uint32_t* raw_obs);

// Copy the statistics.  Returns 0 on success, -1 on NULL arguments.
int32_t callis_submap_result_get_stats(const void* handle,
                                       CallisSubmapReassembleStats* out_stats);

// Copy result arrays.  The caller owns every output buffer and must size it
// from the handle's stats: [N,3], [N,3], [N], [N,C], [N,C], [N], [N], [N].
// A NULL output pointer skips that array (useful for partial consumers).
// Returns 0 on success, -1 on a NULL handle.
int32_t callis_submap_result_copy(const void* handle,
                                  double* out_xyz,
                                  int64_t* out_voxel_keys,
                                  uint32_t* out_counts,
                                  float* out_scores,
                                  uint16_t* out_votes,
                                  uint32_t* out_obs,
                                  uint8_t* out_labels,
                                  float* out_confidence);

// Release a handle returned by callis_submap_reassemble().  NULL is a no-op.
void callis_submap_result_destroy(void* handle);

#ifdef __cplusplus
}  // extern "C"
#endif

#ifdef __cplusplus

namespace callis {
namespace low_alt_submap {

using Config = ::CallisSubmapReassembleConfig;
using Stats = ::CallisSubmapReassembleStats;
using VoxelKey = int64_t;

// Immutable reassembly result.  All arrays are flat / row-major:
//   xyz             [N, 3]
//   voxel_keys      [N, 3]  (integer grid coordinates ix, iy, iz)
//   counts          [N]
//   scores          [N, C]  (post height-prior suppression)
//   votes           [N, C]  (post height-prior suppression)
//   observations    [N]     (row sums of the post-suppression votes)
//   labels          [N]     (0 = Unknown)
//   confidence      [N]
struct Result {
  Config config{};
  Stats stats{};
  std::vector<double> xyz;
  std::vector<int64_t> voxel_keys;
  std::vector<uint32_t> counts;
  std::vector<float> scores;
  std::vector<uint16_t> votes;
  std::vector<uint32_t> observations;
  std::vector<uint8_t> labels;
  std::vector<float> confidence;

  std::size_t size() const noexcept { return counts.size(); }
};

// C++ entry point.  Same contract as callis_submap_reassemble(); returns an
// empty result (size() == 0) for a valid configuration with no input rows, and
// NULL only for invalid arguments.
std::unique_ptr<Result> reassemble(
    const Config& cfg,
    uint64_t n_chunks,
    const int64_t* chunk_offsets,
    const double* chunk_poses,
    const double* raw_xyz,
    const uint32_t* raw_counts,
    const float* raw_scores,
    const uint16_t* raw_votes,
    const uint32_t* raw_obs);

}  // namespace low_alt_submap
}  // namespace callis

#endif  // __cplusplus

#endif  // CALLIS_SEMANTIC_FUSION_3D_SUBMAP_REASSEMBLE_CORE_HPP_