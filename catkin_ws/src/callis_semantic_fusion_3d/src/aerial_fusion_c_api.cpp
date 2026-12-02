#include "callis_semantic_fusion_3d/aerial_fusion_c_api.h"

#include "callis_semantic_fusion_3d/aerial_fusion_core.hpp"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <new>
#include <utility>
#include <vector>

/*
 * Concrete definitions of the opaque handles. They are intentionally kept
 * out of the public header so that the C ABI never exposes C++ types.
 */
struct CallisAerialFusionHandle {
  explicit CallisAerialFusionHandle(
      const callis::fusion::AerialFusionConfig& cfg)
      : fusion(cfg) {}

  callis::fusion::AerialSlidingWindowFusion fusion;
  // Chunks moved out of `fusion` by callis_aerial_fusion_pop_frozen_count().
  std::vector<callis::fusion::FrozenChunk> staged_frozen;
};

struct CallisMapSnapshotHandle {
  CallisMapSnapshotHandle() = default;
  explicit CallisMapSnapshotHandle(callis::fusion::FinalizedMap&& m)
      : map(std::move(m)) {}

  callis::fusion::FinalizedMap map;
};

/*
 * Layout guards for the public structs on the 64-bit ABIs we ship to
 * (x86-64 / aarch64 Linux). They catch accidental field reordering that would
 * silently desynchronize the Python ctypes definitions.
 */
#if defined(__LP64__) || defined(_LP64)
static_assert(offsetof(CallisAerialFusionConfigC, voxel_m) == 0, "ABI");
static_assert(offsetof(CallisAerialFusionConfigC, chunk_size_m) == 8, "ABI");
static_assert(offsetof(CallisAerialFusionConfigC, active_window_radius_m) == 16,
              "ABI");
static_assert(offsetof(CallisAerialFusionConfigC, fuse_chunk_radius_m) == 24,
              "ABI");
static_assert(offsetof(CallisAerialFusionConfigC, z_buffer_tol_m) == 32, "ABI");
static_assert(offsetof(CallisAerialFusionConfigC, min_depth_m) == 40, "ABI");
static_assert(offsetof(CallisAerialFusionConfigC, max_depth_m) == 48, "ABI");
static_assert(offsetof(CallisAerialFusionConfigC, min_confidence) == 56, "ABI");
static_assert(offsetof(CallisAerialFusionConfigC, min_views) == 60, "ABI");
static_assert(offsetof(CallisAerialFusionConfigC, single_view_min_conf) == 64,
              "ABI");
static_assert(offsetof(CallisAerialFusionConfigC, weight_ref_alt_m) == 68,
              "ABI");
static_assert(offsetof(CallisAerialFusionConfigC, weight_scale_m) == 72,
              "ABI");
static_assert(offsetof(CallisAerialFusionConfigC, max_frozen_chunks) == 80,
              "ABI");
static_assert(sizeof(CallisAerialFusionConfigC) == 88, "ABI");

static_assert(offsetof(CallisFusionStatsC, active_voxels) == 0, "ABI");
static_assert(offsetof(CallisFusionStatsC, peak_active_voxels) == 8, "ABI");
static_assert(offsetof(CallisFusionStatsC, active_chunks) == 16, "ABI");
static_assert(offsetof(CallisFusionStatsC, frozen_chunks) == 24, "ABI");
static_assert(offsetof(CallisFusionStatsC, total_evicted_chunks) == 32, "ABI");
static_assert(offsetof(CallisFusionStatsC, fused_rgb_frames) == 40, "ABI");
static_assert(offsetof(CallisFusionStatsC, last_insert_ms) == 48, "ABI");
static_assert(offsetof(CallisFusionStatsC, last_fuse_ms) == 56, "ABI");
static_assert(sizeof(CallisFusionStatsC) == 64, "ABI");
#endif  // 64-bit LP64

namespace {

using callis::fusion::AerialFusionConfig;

double sanitize_nonneg(double value, double fallback) {
  if (!std::isfinite(value) || value < 0.0) {
    return fallback;
  }
  return value;
}

double sanitize_positive(double value, double fallback) {
  if (!std::isfinite(value) || value <= 0.0) {
    return fallback;
  }
  return value;
}

float sanitize_unit(float value, float fallback) {
  if (!std::isfinite(value)) {
    return fallback;
  }
  if (value < 0.0f) {
    return 0.0f;
  }
  if (value > 1.0f) {
    return 1.0f;
  }
  return value;
}

// Clamp into [0, 1] while rejecting NaN.
float sanitize_confidence(float value, float fallback) {
  return sanitize_unit(value, fallback);
}

CallisAerialFusionConfigC to_c_config(const AerialFusionConfig& cfg) {
  CallisAerialFusionConfigC out;
  out.voxel_m = cfg.voxel_m;
  out.chunk_size_m = cfg.chunk_size_m;
  out.active_window_radius_m = cfg.active_window_radius_m;
  out.fuse_chunk_radius_m = cfg.fuse_chunk_radius_m;
  out.z_buffer_tol_m = cfg.z_buffer_tol_m;
  out.min_depth_m = cfg.min_depth_m;
  out.max_depth_m = cfg.max_depth_m;
  out.min_confidence = cfg.min_confidence;
  out.min_views = cfg.min_views;
  out.single_view_min_conf = cfg.single_view_min_conf;
  out.weight_ref_alt_m = cfg.weight_ref_alt_m;
  out.weight_scale_m = cfg.weight_scale_m;
  out.max_frozen_chunks =
      static_cast<uint64_t>(cfg.max_frozen_chunks);  // 0 = unlimited
  return out;
}

/*
 * Convert and validate a C config. Non-finite or nonsensical values fall back
 * to the corresponding default instead of propagating NaNs into the fusion
 * core (where they would poison voxel keys and z-buffers).
 */
AerialFusionConfig to_core_config(const CallisAerialFusionConfigC& in) {
  const AerialFusionConfig def;

  AerialFusionConfig cfg;
  cfg.voxel_m = sanitize_positive(in.voxel_m, def.voxel_m);
  cfg.chunk_size_m = sanitize_positive(in.chunk_size_m, def.chunk_size_m);
  cfg.active_window_radius_m =
      sanitize_nonneg(in.active_window_radius_m, def.active_window_radius_m);
  cfg.fuse_chunk_radius_m =
      sanitize_nonneg(in.fuse_chunk_radius_m, def.fuse_chunk_radius_m);
  cfg.z_buffer_tol_m = sanitize_nonneg(in.z_buffer_tol_m, def.z_buffer_tol_m);

  const double min_depth = sanitize_nonneg(in.min_depth_m, def.min_depth_m);
  double max_depth = sanitize_positive(in.max_depth_m, def.max_depth_m);
  if (max_depth <= min_depth) {
    max_depth = def.max_depth_m > min_depth ? def.max_depth_m : min_depth * 2.0;
  }
  cfg.min_depth_m = min_depth;
  cfg.max_depth_m = max_depth;

  cfg.min_confidence = sanitize_confidence(in.min_confidence,
                                           def.min_confidence);
  cfg.min_views = in.min_views > 0 ? in.min_views : def.min_views;
  cfg.single_view_min_conf = sanitize_confidence(in.single_view_min_conf,
                                                 def.single_view_min_conf);
  cfg.weight_ref_alt_m =
      std::isfinite(in.weight_ref_alt_m) ? in.weight_ref_alt_m
                                         : def.weight_ref_alt_m;
  cfg.weight_scale_m =
      sanitize_positive(in.weight_scale_m, def.weight_scale_m);

  const size_t max_size = std::numeric_limits<size_t>::max();
  cfg.max_frozen_chunks =
      in.max_frozen_chunks > static_cast<uint64_t>(max_size)
          ? max_size
          : static_cast<size_t>(in.max_frozen_chunks);
  return cfg;
}

CallisFusionStatsC to_c_stats(const callis::fusion::FusionStats& s) {
  CallisFusionStatsC out;
  out.active_voxels = static_cast<uint64_t>(s.active_voxels);
  out.peak_active_voxels = static_cast<uint64_t>(s.peak_active_voxels);
  out.active_chunks = static_cast<uint64_t>(s.active_chunks);
  out.frozen_chunks = static_cast<uint64_t>(s.frozen_chunks);
  out.total_evicted_chunks = static_cast<uint64_t>(s.total_evicted_chunks);
  out.fused_rgb_frames = static_cast<uint64_t>(s.fused_rgb_frames);
  out.last_insert_ms = s.last_insert_ms;
  out.last_fuse_ms = s.last_fuse_ms;
  return out;
}

/*
 * Copy `count` elements into an optional caller buffer.
 * Returns false only if the source is too small (corrupt snapshot); a NULL
 * destination is always accepted and simply skips the copy.
 */
template <typename T>
bool copy_out(T* dst, const std::vector<T>& src, size_t count) {
  if (dst == nullptr) {
    return true;
  }
  if (src.size() < count) {
    return false;
  }
  if (count != 0) {
    std::memcpy(dst, src.data(), count * sizeof(T));
  }
  return true;
}

}  // namespace

extern "C" {

CallisAerialFusionConfigC callis_aerial_fusion_default_config(void) {
  try {
    return to_c_config(AerialFusionConfig{});
  } catch (...) {
    CallisAerialFusionConfigC out;
    std::memset(&out, 0, sizeof(out));
    return out;
  }
}

CallisAerialFusionHandle* callis_aerial_fusion_create(
    const CallisAerialFusionConfigC* cfg) {
  try {
    const AerialFusionConfig core_cfg =
        cfg != nullptr ? to_core_config(*cfg) : AerialFusionConfig{};
    return new (std::nothrow) CallisAerialFusionHandle(core_cfg);
  } catch (...) {
    return nullptr;
  }
}

void callis_aerial_fusion_destroy(CallisAerialFusionHandle* h) {
  try {
    delete h;
  } catch (...) {
    // Never let a destructor exception escape the C ABI.
  }
}

void callis_aerial_fusion_reset(CallisAerialFusionHandle* h) {
  if (h == nullptr) {
    return;
  }
  try {
    h->fusion.reset();
    h->staged_frozen.clear();
  } catch (...) {
    // Swallow: the handle stays usable even if a reallocation fails.
  }
}

uint64_t callis_aerial_fusion_insert_f64(CallisAerialFusionHandle* h,
                                         const double* xyz,
                                         uint64_t num_points,
                                         double uav_x, double uav_y) {
  if (h == nullptr || xyz == nullptr || num_points == 0) {
    return 0;
  }
  try {
    return static_cast<uint64_t>(h->fusion.insert_world_scan(
        xyz, static_cast<size_t>(num_points), uav_x, uav_y));
  } catch (...) {
    return 0;
  }
}

uint64_t callis_aerial_fusion_insert_f32(CallisAerialFusionHandle* h,
                                         const float* xyz,
                                         uint64_t num_points,
                                         double uav_x, double uav_y) {
  if (h == nullptr || xyz == nullptr || num_points == 0) {
    return 0;
  }
  try {
    return static_cast<uint64_t>(h->fusion.insert_world_scan(
        xyz, static_cast<size_t>(num_points), uav_x, uav_y));
  } catch (...) {
    return 0;
  }
}

uint64_t callis_aerial_fusion_fuse_rgb(
    CallisAerialFusionHandle* h,
    const double R_wc[9], const double t_wc[3],
    double fx, double fy, double cx, double cy,
    int32_t width, int32_t height,
    const uint8_t* class_id_img, const float* conf_img) {
  if (h == nullptr || R_wc == nullptr || t_wc == nullptr ||
      class_id_img == nullptr || conf_img == nullptr || width <= 0 ||
      height <= 0) {
    return 0;
  }
  try {
    return static_cast<uint64_t>(h->fusion.fuse_rgb_frame(
        R_wc, t_wc, fx, fy, cx, cy, static_cast<int>(width),
        static_cast<int>(height), class_id_img, conf_img));
  } catch (...) {
    return 0;
  }
}

int32_t callis_aerial_fusion_get_stats(const CallisAerialFusionHandle* h,
                                       CallisFusionStatsC* out_stats) {
  if (h == nullptr || out_stats == nullptr) {
    return -1;
  }
  try {
    *out_stats = to_c_stats(h->fusion.stats());
    return 0;
  } catch (...) {
    return -1;
  }
}

CallisMapSnapshotHandle* callis_aerial_fusion_finalize_all(
    const CallisAerialFusionHandle* h) {
  if (h == nullptr) {
    return nullptr;
  }
  try {
    callis::fusion::FinalizedMap map = h->fusion.finalize_all();
    return new (std::nothrow) CallisMapSnapshotHandle(std::move(map));
  } catch (...) {
    return nullptr;
  }
}

CallisMapSnapshotHandle* callis_aerial_fusion_snapshot_active(
    const CallisAerialFusionHandle* h) {
  if (h == nullptr) {
    return nullptr;
  }
  try {
    callis::fusion::FinalizedMap map = h->fusion.snapshot_active();
    return new (std::nothrow) CallisMapSnapshotHandle(std::move(map));
  } catch (...) {
    return nullptr;
  }
}

uint64_t callis_map_snapshot_size(const CallisMapSnapshotHandle* snap) {
  if (snap == nullptr) {
    return 0;
  }
  try {
    return static_cast<uint64_t>(snap->map.size());
  } catch (...) {
    return 0;
  }
}

int32_t callis_map_snapshot_copy(const CallisMapSnapshotHandle* snap,
                                 float* out_xyz,
                                 uint8_t* out_labels,
                                 float* out_confidence,
                                 int32_t* out_obs_counts,
                                 int32_t* out_point_counts,
                                 float* out_class_scores) {
  if (snap == nullptr) {
    return -1;
  }
  try {
    const callis::fusion::FinalizedMap& map = snap->map;
    const size_t n = map.size();
    if (!copy_out(out_xyz, map.xyz, n * 3) ||
        !copy_out(out_labels, map.labels, n) ||
        !copy_out(out_confidence, map.confidence, n) ||
        !copy_out(out_obs_counts, map.obs_counts, n) ||
        !copy_out(out_point_counts, map.point_counts, n) ||
        !copy_out(out_class_scores, map.class_scores, n * 7)) {
      return -1;
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

void callis_map_snapshot_destroy(CallisMapSnapshotHandle* snap) {
  try {
    delete snap;
  } catch (...) {
    // Never let a destructor exception escape the C ABI.
  }
}

uint64_t callis_aerial_fusion_pop_frozen_count(CallisAerialFusionHandle* h) {
  if (h == nullptr) {
    return 0;
  }
  try {
    std::vector<callis::fusion::FrozenChunk> popped =
        h->fusion.pop_frozen_chunks();
    // Replace (not append): the previous batch was already handed to the
    // caller through copy_staged_frozen(), and indices restart at 0.
    h->staged_frozen = std::move(popped);
    return static_cast<uint64_t>(h->staged_frozen.size());
  } catch (...) {
    return 0;
  }
}

int32_t callis_aerial_fusion_get_staged_frozen_meta(
    const CallisAerialFusionHandle* h, uint64_t idx,
    int32_t* out_cx, int32_t* out_cy, uint64_t* out_num_voxels) {
  if (h == nullptr) {
    return -1;
  }
  try {
    const size_t i = static_cast<size_t>(idx);
    if (static_cast<uint64_t>(i) != idx || i >= h->staged_frozen.size()) {
      return -1;
    }
    const callis::fusion::FrozenChunk& chunk = h->staged_frozen[i];
    if (out_cx != nullptr) {
      *out_cx = chunk.chunk_x;
    }
    if (out_cy != nullptr) {
      *out_cy = chunk.chunk_y;
    }
    if (out_num_voxels != nullptr) {
      *out_num_voxels = static_cast<uint64_t>(chunk.size());
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

int32_t callis_aerial_fusion_copy_staged_frozen(
    const CallisAerialFusionHandle* h, uint64_t idx,
    float* out_xyz, uint8_t* out_labels, float* out_confidence,
    int32_t* out_obs_counts, int32_t* out_point_counts,
    float* out_class_scores) {
  if (h == nullptr) {
    return -1;
  }
  try {
    const size_t i = static_cast<size_t>(idx);
    if (static_cast<uint64_t>(i) != idx || i >= h->staged_frozen.size()) {
      return -1;
    }
    const callis::fusion::FrozenChunk& chunk = h->staged_frozen[i];
    const size_t n = chunk.size();
    if (!copy_out(out_xyz, chunk.xyz, n * 3) ||
        !copy_out(out_labels, chunk.labels, n) ||
        !copy_out(out_confidence, chunk.confidence, n) ||
        !copy_out(out_obs_counts, chunk.obs_counts, n) ||
        !copy_out(out_point_counts, chunk.point_counts, n) ||
        !copy_out(out_class_scores, chunk.class_scores, n * 7)) {
      return -1;
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

}  /* extern "C" */