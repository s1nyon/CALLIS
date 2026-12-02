#include "callis_semantic_fusion_3d/aerial_fusion_core.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace callis {
namespace fusion {
namespace {

constexpr uint64_t kEmptyKey = std::numeric_limits<uint64_t>::max();

uint64_t mix64(uint64_t x) noexcept {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

uint64_t pack_voxel_key(int64_t ix, int64_t iy, int64_t iz) noexcept {
  const uint64_t bx =
      static_cast<uint64_t>(ix + (1LL << 20)) & 0x1FFFFFULL;
  const uint64_t by =
      static_cast<uint64_t>(iy + (1LL << 20)) & 0x1FFFFFULL;
  const uint64_t bz =
      static_cast<uint64_t>(iz + (1LL << 20)) & 0x1FFFFFULL;
  return (bx << 42) | (by << 21) | bz;
}

uint64_t pack_chunk_key(int32_t cx, int32_t cy) noexcept {
  // Bias the sign bit so that the common chunk (-1, -1) is not UINT64_MAX.
  const uint64_t ux =
      static_cast<uint64_t>(static_cast<uint32_t>(cx) ^ 0x80000000u);
  const uint64_t uy =
      static_cast<uint64_t>(static_cast<uint32_t>(cy) ^ 0x80000000u);
  return (ux << 32) | uy;
}

double elapsed_ms(
    const std::chrono::steady_clock::time_point& start) noexcept {
  const auto elapsed = std::chrono::steady_clock::now() - start;
  return std::chrono::duration<double, std::milli>(elapsed).count();
}

bool all_finite(const double* values, size_t count) noexcept {
  for (size_t i = 0; i < count; ++i) {
    if (!std::isfinite(values[i])) {
      return false;
    }
  }
  return true;
}

const std::array<int8_t, 256>& class_lut() {
  static const std::array<int8_t, 256> lut = []() {
    std::array<int8_t, 256> table{};
    table.fill(-1);
    for (int i = 0; i < kNumClasses; ++i) {
      table[kTrainableIds[i]] = static_cast<int8_t>(i);
    }
    return table;
  }();
  return lut;
}

void compute_label_and_confidence(const float* scores, int32_t obs,
                                  int32_t min_views,
                                  float single_view_min_conf,
                                  uint8_t& label,
                                  float& confidence) noexcept {
  float score_sum = 0.0f;
  int best_ch = 0;
  float best_score = 0.0f;

  for (int ch = 0; ch < kNumClasses; ++ch) {
    float score = scores[ch];
    if (!std::isfinite(score) || score < 0.0f) {
      score = 0.0f;
    }
    score_sum += score;
    if (ch == 0 || score > best_score) {
      best_score = score;
      best_ch = ch;
    }
  }

  float posterior = 0.0f;
  if (score_sum > 1e-6f && std::isfinite(score_sum)) {
    posterior = best_score / score_sum;
  }
  if (!std::isfinite(posterior) || posterior < 0.0f) {
    posterior = 0.0f;
  } else if (posterior > 1.0f) {
    posterior = 1.0f;
  }

  const bool accept =
      (obs >= min_views) ||
      (obs == 1 && best_score >= single_view_min_conf);
  label = (accept && score_sum > 1e-6f)
              ? kTrainableIds[best_ch]
              : static_cast<uint8_t>(0);
  confidence = posterior;
}

void append_chunk_data(FinalizedMap& out,
                       const std::vector<float>& centroid_x,
                       const std::vector<float>& centroid_y,
                       const std::vector<float>& centroid_z,
                       const std::vector<int32_t>& point_counts,
                       const std::vector<int32_t>& obs_counts,
                       const std::vector<float>& class_scores,
                       int32_t min_views,
                       float single_view_min_conf) {
  const size_t n = point_counts.size();
  if (n == 0) {
    return;
  }

  const size_t old_n = out.labels.size();
  out.xyz.resize(old_n * 3 + n * 3);
  out.labels.resize(old_n + n);
  out.confidence.resize(old_n + n);
  out.obs_counts.resize(old_n + n);
  out.point_counts.resize(old_n + n);
  out.class_scores.resize((old_n + n) * kNumClasses);

  std::copy(class_scores.begin(), class_scores.end(),
            out.class_scores.begin() +
                static_cast<std::ptrdiff_t>(old_n * kNumClasses));

  for (size_t i = 0; i < n; ++i) {
    const size_t dst = old_n + i;
    out.xyz[dst * 3 + 0] = centroid_x[i];
    out.xyz[dst * 3 + 1] = centroid_y[i];
    out.xyz[dst * 3 + 2] = centroid_z[i];
    out.obs_counts[dst] = obs_counts[i];
    out.point_counts[dst] = point_counts[i];
    compute_label_and_confidence(
        class_scores.data() + i * kNumClasses, obs_counts[i], min_views,
        single_view_min_conf, out.labels[dst], out.confidence[dst]);
  }
}

void append_frozen_chunk_data(FinalizedMap& out, const FrozenChunk& chunk,
                              int32_t min_views,
                              float single_view_min_conf) {
  const size_t n = chunk.size();
  if (n == 0) {
    return;
  }

  const size_t old_n = out.labels.size();
  out.xyz.resize(old_n * 3 + n * 3);
  out.labels.resize(old_n + n);
  out.confidence.resize(old_n + n);
  out.obs_counts.resize(old_n + n);
  out.point_counts.resize(old_n + n);
  out.class_scores.resize((old_n + n) * kNumClasses);

  std::copy(chunk.class_scores.begin(), chunk.class_scores.end(),
            out.class_scores.begin() +
                static_cast<std::ptrdiff_t>(old_n * kNumClasses));

  for (size_t i = 0; i < n; ++i) {
    const size_t dst = old_n + i;
    out.xyz[dst * 3 + 0] = chunk.xyz[i * 3 + 0];
    out.xyz[dst * 3 + 1] = chunk.xyz[i * 3 + 1];
    out.xyz[dst * 3 + 2] = chunk.xyz[i * 3 + 2];
    out.obs_counts[dst] = chunk.obs_counts[i];
    out.point_counts[dst] = chunk.point_counts[i];
    compute_label_and_confidence(
        chunk.class_scores.data() + i * kNumClasses, chunk.obs_counts[i],
        min_views, single_view_min_conf, out.labels[dst],
        out.confidence[dst]);
  }
}

}  // namespace

void AerialSlidingWindowFusion::VoxelHash::rehash(size_t min_capacity) {
  size_t capacity = 16;
  while (capacity < min_capacity) {
    capacity <<= 1;
  }

  std::vector<uint64_t> new_keys(capacity, kEmptyKey);
  std::vector<uint32_t> new_slots(capacity, 0);
  const size_t mask = capacity - 1;

  for (size_t i = 0; i < keys.size(); ++i) {
    const uint64_t key = keys[i];
    if (key == kEmptyKey) {
      continue;
    }
    size_t pos = static_cast<size_t>(mix64(key)) & mask;
    while (new_keys[pos] != kEmptyKey) {
      pos = (pos + 1) & mask;
    }
    new_keys[pos] = key;
    new_slots[pos] = slots[i];
  }

  keys.swap(new_keys);
  slots.swap(new_slots);
}

uint32_t AerialSlidingWindowFusion::VoxelHash::find_or_insert(uint64_t key) {
  if (keys.empty() || (count + 1) * 10 > keys.size() * 7) {
    size_t target = 16;
    while (target < (count + 1) * 2) {
      target <<= 1;
    }
    rehash(target);
  }

  const size_t mask = keys.size() - 1;
  size_t pos = static_cast<size_t>(mix64(key)) & mask;
  while (keys[pos] != kEmptyKey) {
    if (keys[pos] == key) {
      return slots[pos];
    }
    pos = (pos + 1) & mask;
  }

  const uint32_t index = static_cast<uint32_t>(count);
  keys[pos] = key;
  slots[pos] = index;
  ++count;
  return index;
}

void AerialSlidingWindowFusion::VoxelHash::clear() noexcept {
  std::vector<uint64_t>().swap(keys);
  std::vector<uint32_t>().swap(slots);
  count = 0;
}

AerialSlidingWindowFusion::AerialSlidingWindowFusion(
    const AerialFusionConfig& cfg)
    : cfg_(cfg) {}

const AerialFusionConfig& AerialSlidingWindowFusion::config() const noexcept {
  return cfg_;
}

void AerialSlidingWindowFusion::reset() {
  active_chunks_.clear();
  frozen_chunks_.clear();
  chunk_keys_.clear();
  chunk_slots_.clear();
  chunk_index_count_ = 0;
  candidate_chunks_.clear();
  zbuf_.clear();
  proj_buf_.clear();

  active_voxels_ = 0;
  peak_active_voxels_ = 0;
  total_evicted_chunks_ = 0;
  fused_rgb_frames_ = 0;
  last_insert_ms_ = 0.0;
  last_fuse_ms_ = 0.0;
}

size_t AerialSlidingWindowFusion::find_chunk_index(int32_t chunk_x,
                                                   int32_t chunk_y) const
    noexcept {
  if (chunk_keys_.empty()) {
    return kNoChunk;
  }

  const uint64_t key = pack_chunk_key(chunk_x, chunk_y);
  const size_t mask = chunk_keys_.size() - 1;
  size_t pos = static_cast<size_t>(mix64(key)) & mask;

  while (chunk_keys_[pos] != kEmptyKey) {
    if (chunk_keys_[pos] == key) {
      return chunk_slots_[pos];
    }
    pos = (pos + 1) & mask;
  }
  return kNoChunk;
}

void AerialSlidingWindowFusion::ensure_chunk_index_capacity() {
  if (chunk_keys_.empty() ||
      (chunk_index_count_ + 1) * 10 > chunk_keys_.size() * 7) {
    size_t target = 16;
    while (target < (chunk_index_count_ + 1) * 2) {
      target <<= 1;
    }
    rehash_chunk_index(target);
  }
}

void AerialSlidingWindowFusion::rehash_chunk_index(size_t min_capacity) {
  size_t capacity = 16;
  while (capacity < min_capacity) {
    capacity <<= 1;
  }

  chunk_keys_.assign(capacity, kEmptyKey);
  chunk_slots_.assign(capacity, 0);
  chunk_index_count_ = 0;

  const size_t mask = capacity - 1;
  for (size_t i = 0; i < active_chunks_.size(); ++i) {
    const uint64_t key = active_chunks_[i].key;
    size_t pos = static_cast<size_t>(mix64(key)) & mask;
    while (chunk_keys_[pos] != kEmptyKey) {
      pos = (pos + 1) & mask;
    }
    chunk_keys_[pos] = key;
    chunk_slots_[pos] = static_cast<uint32_t>(i);
    ++chunk_index_count_;
  }
}

void AerialSlidingWindowFusion::rebuild_chunk_index() {
  size_t target = 16;
  while (target < active_chunks_.size() * 2 + 1) {
    target <<= 1;
  }
  rehash_chunk_index(target);
}

size_t AerialSlidingWindowFusion::get_or_create_chunk(int32_t chunk_x,
                                                      int32_t chunk_y) {
  ensure_chunk_index_capacity();

  const uint64_t key = pack_chunk_key(chunk_x, chunk_y);
  const size_t mask = chunk_keys_.size() - 1;
  size_t pos = static_cast<size_t>(mix64(key)) & mask;

  while (chunk_keys_[pos] != kEmptyKey) {
    if (chunk_keys_[pos] == key) {
      return chunk_slots_[pos];
    }
    pos = (pos + 1) & mask;
  }

  ActiveChunk chunk;
  chunk.key = key;
  chunk.chunk_x = chunk_x;
  chunk.chunk_y = chunk_y;

  const size_t index = active_chunks_.size();
  active_chunks_.push_back(std::move(chunk));
  chunk_keys_[pos] = key;
  chunk_slots_[pos] = static_cast<uint32_t>(index);
  ++chunk_index_count_;
  return index;
}

template <typename T>
size_t AerialSlidingWindowFusion::insert_scan_impl(const T* xyz,
                                                   size_t num_points,
                                                   double uav_x, double uav_y) {
  if (xyz == nullptr) {
    return 0;
  }
  if (num_points == 0) {
    return 0;
  }
  if (!(cfg_.voxel_m > 0.0) || !(cfg_.chunk_size_m > 0.0)) {
    return 0;
  }

  const double voxel_m = cfg_.voxel_m;
  const double chunk_size_m = cfg_.chunk_size_m;

  bool has_cached_chunk = false;
  int32_t cached_cx = 0;
  int32_t cached_cy = 0;
  size_t cached_chunk_index = kNoChunk;

  for (size_t i = 0; i < num_points; ++i) {
    const double x = static_cast<double>(xyz[i * 3 + 0]);
    const double y = static_cast<double>(xyz[i * 3 + 1]);
    const double z = static_cast<double>(xyz[i * 3 + 2]);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
      continue;
    }

    const double fx = std::floor(x / voxel_m);
    const double fy = std::floor(y / voxel_m);
    const double fz = std::floor(z / voxel_m);
    if (fx < -1048576.0 || fx > 1048575.0 ||
        fy < -1048576.0 || fy > 1048575.0 ||
        fz < -1048576.0 || fz > 1048575.0) {
      continue;
    }

    const int64_t ix = static_cast<int64_t>(fx);
    const int64_t iy = static_cast<int64_t>(fy);
    const int64_t iz = static_cast<int64_t>(fz);
    const uint64_t voxel_key = pack_voxel_key(ix, iy, iz);

    const double fcx = std::floor(x / chunk_size_m);
    const double fcy = std::floor(y / chunk_size_m);
    if (fcx < -2147483648.0 || fcx > 2147483647.0 ||
        fcy < -2147483648.0 || fcy > 2147483647.0) {
      continue;
    }
    const int32_t chunk_x = static_cast<int32_t>(fcx);
    const int32_t chunk_y = static_cast<int32_t>(fcy);

    size_t chunk_index = cached_chunk_index;
    if (!has_cached_chunk || chunk_x != cached_cx || chunk_y != cached_cy) {
      chunk_index = get_or_create_chunk(chunk_x, chunk_y);
      cached_cx = chunk_x;
      cached_cy = chunk_y;
      cached_chunk_index = chunk_index;
      has_cached_chunk = true;
    }
    ActiveChunk& chunk = active_chunks_[chunk_index];
    const uint32_t voxel_index = chunk.voxel_hash.find_or_insert(voxel_key);

    if (voxel_index == chunk.point_counts.size()) {
      chunk.sum_x.push_back(x);
      chunk.sum_y.push_back(y);
      chunk.sum_z.push_back(z);
      chunk.centroid_x.push_back(static_cast<float>(x));
      chunk.centroid_y.push_back(static_cast<float>(y));
      chunk.centroid_z.push_back(static_cast<float>(z));
      chunk.point_counts.push_back(1);
      chunk.obs_counts.push_back(0);
      chunk.class_scores.resize(chunk.class_scores.size() + kNumClasses,
                                0.0f);
      ++active_voxels_;
    } else {
      chunk.sum_x[voxel_index] += x;
      chunk.sum_y[voxel_index] += y;
      chunk.sum_z[voxel_index] += z;

      int32_t count = chunk.point_counts[voxel_index];
      if (count < std::numeric_limits<int32_t>::max()) {
        ++count;
      }
      chunk.point_counts[voxel_index] = count;
      if (count > 0) {
        const double inv_count = 1.0 / static_cast<double>(count);
        chunk.centroid_x[voxel_index] =
            static_cast<float>(chunk.sum_x[voxel_index] * inv_count);
        chunk.centroid_y[voxel_index] =
            static_cast<float>(chunk.sum_y[voxel_index] * inv_count);
        chunk.centroid_z[voxel_index] =
            static_cast<float>(chunk.sum_z[voxel_index] * inv_count);
      }
    }

    if (x < chunk.min_x) {
      chunk.min_x = x;
    }
    if (y < chunk.min_y) {
      chunk.min_y = y;
    }
    if (z < chunk.min_z) {
      chunk.min_z = z;
    }
    if (x > chunk.max_x) {
      chunk.max_x = x;
    }
    if (y > chunk.max_y) {
      chunk.max_y = y;
    }
    if (z > chunk.max_z) {
      chunk.max_z = z;
    }
  }

  if (active_voxels_ > peak_active_voxels_) {
    peak_active_voxels_ = active_voxels_;
  }

  return evict_chunks(uav_x, uav_y);
}

size_t AerialSlidingWindowFusion::insert_world_scan(const double* xyz,
                                                    size_t num_points,
                                                    double uav_x,
                                                    double uav_y) {
  const auto start = std::chrono::steady_clock::now();
  const size_t evicted = insert_scan_impl(xyz, num_points, uav_x, uav_y);
  last_insert_ms_ = elapsed_ms(start);
  return evicted;
}

size_t AerialSlidingWindowFusion::insert_world_scan(const float* xyz,
                                                    size_t num_points,
                                                    double uav_x,
                                                    double uav_y) {
  const auto start = std::chrono::steady_clock::now();
  const size_t evicted = insert_scan_impl(xyz, num_points, uav_x, uav_y);
  last_insert_ms_ = elapsed_ms(start);
  return evicted;
}

size_t AerialSlidingWindowFusion::evict_chunks(double uav_x, double uav_y) {
  size_t evicted = 0;
  const double chunk_size_m = cfg_.chunk_size_m;

  size_t i = 0;
  while (i < active_chunks_.size()) {
    const ActiveChunk& chunk = active_chunks_[i];
    const double center_x =
        (static_cast<double>(chunk.chunk_x) + 0.5) * chunk_size_m;
    const double center_y =
        (static_cast<double>(chunk.chunk_y) + 0.5) * chunk_size_m;
    const double distance =
        std::hypot(center_x - uav_x, center_y - uav_y);

    if (distance > cfg_.active_window_radius_m) {
      freeze_chunk(chunk);
      active_voxels_ -= chunk.size();
      ++total_evicted_chunks_;
      ++evicted;

      if (i != active_chunks_.size() - 1) {
        std::swap(active_chunks_[i], active_chunks_.back());
      }
      active_chunks_.pop_back();
    } else {
      ++i;
    }
  }

  if (evicted > 0) {
    rebuild_chunk_index();
  }

  if (cfg_.max_frozen_chunks > 0) {
    while (frozen_chunks_.size() > cfg_.max_frozen_chunks) {
      frozen_chunks_.erase(frozen_chunks_.begin());
    }
  }

  return evicted;
}

void AerialSlidingWindowFusion::freeze_chunk(const ActiveChunk& chunk) {
  FrozenChunk frozen;
  frozen.chunk_x = chunk.chunk_x;
  frozen.chunk_y = chunk.chunk_y;

  const size_t n = chunk.size();
  frozen.xyz.resize(n * 3);
  for (size_t i = 0; i < n; ++i) {
    frozen.xyz[i * 3 + 0] = chunk.centroid_x[i];
    frozen.xyz[i * 3 + 1] = chunk.centroid_y[i];
    frozen.xyz[i * 3 + 2] = chunk.centroid_z[i];
  }

  frozen.point_counts = chunk.point_counts;
  frozen.obs_counts = chunk.obs_counts;
  frozen.class_scores = chunk.class_scores;
  frozen.labels.resize(n);
  frozen.confidence.resize(n);

  for (size_t i = 0; i < n; ++i) {
    compute_label_and_confidence(
        chunk.class_scores.data() + i * kNumClasses, chunk.obs_counts[i],
        cfg_.min_views, cfg_.single_view_min_conf, frozen.labels[i],
        frozen.confidence[i]);
  }

  frozen_chunks_.push_back(std::move(frozen));
}

bool AerialSlidingWindowFusion::chunk_may_be_visible(
    const ActiveChunk& chunk, const double R_cw[9], const double t_wc[3],
    double fx, double fy, double cx, double cy, int width, int height) const
    noexcept {
  if (width <= 0 || height <= 0) {
    return false;
  }

  double cam_min_x = std::numeric_limits<double>::infinity();
  double cam_min_y = std::numeric_limits<double>::infinity();
  double cam_min_z = std::numeric_limits<double>::infinity();
  double cam_max_x = -std::numeric_limits<double>::infinity();
  double cam_max_y = -std::numeric_limits<double>::infinity();
  double cam_max_z = -std::numeric_limits<double>::infinity();

  for (int sx = 0; sx < 2; ++sx) {
    const double px = sx ? chunk.max_x : chunk.min_x;
    for (int sy = 0; sy < 2; ++sy) {
      const double py = sy ? chunk.max_y : chunk.min_y;
      for (int sz = 0; sz < 2; ++sz) {
        const double pz = sz ? chunk.max_z : chunk.min_z;
        const double dx = px - t_wc[0];
        const double dy = py - t_wc[1];
        const double dz = pz - t_wc[2];
        const double xc = R_cw[0] * dx + R_cw[1] * dy + R_cw[2] * dz;
        const double yc = R_cw[3] * dx + R_cw[4] * dy + R_cw[5] * dz;
        const double zc = R_cw[6] * dx + R_cw[7] * dy + R_cw[8] * dz;
        cam_min_x = std::min(cam_min_x, xc);
        cam_min_y = std::min(cam_min_y, yc);
        cam_min_z = std::min(cam_min_z, zc);
        cam_max_x = std::max(cam_max_x, xc);
        cam_max_y = std::max(cam_max_y, yc);
        cam_max_z = std::max(cam_max_z, zc);
      }
    }
  }

  const double center_x = 0.5 * (cam_min_x + cam_max_x);
  const double center_y = 0.5 * (cam_min_y + cam_max_y);
  const double center_z = 0.5 * (cam_min_z + cam_max_z);
  const double extent_x = 0.5 * (cam_max_x - cam_min_x);
  const double extent_y = 0.5 * (cam_max_y - cam_min_y);
  const double extent_z = 0.5 * (cam_max_z - cam_min_z);

  struct Plane {
    double nx;
    double ny;
    double nz;
    double d;
  };

  // For p in front of the camera, n.p + d >= 0 means p is inside the
  // corresponding half-space (with 1 px margin for lround boundary safety).
  const Plane planes[6] = {
      {fx, 0.0, cx + 1.0, 0.0},
      {-fx, 0.0, static_cast<double>(width) - cx + 1.0, 0.0},
      {0.0, fy, cy + 1.0, 0.0},
      {0.0, -fy, static_cast<double>(height) - cy + 1.0, 0.0},
      {0.0, 0.0, 1.0, -cfg_.min_depth_m},
      {0.0, 0.0, -1.0, cfg_.max_depth_m},
  };

  for (const Plane& plane : planes) {
    const double max_value =
        plane.nx * center_x + plane.ny * center_y + plane.nz * center_z +
        plane.d + std::fabs(plane.nx) * extent_x +
        std::fabs(plane.ny) * extent_y +
        std::fabs(plane.nz) * extent_z;
    if (max_value < 0.0) {
      return false;
    }
  }

  return true;
}

size_t AerialSlidingWindowFusion::fuse_rgb_frame(
    const double R_wc[9], const double t_wc[3], double fx, double fy,
    double cx, double cy, int width, int height,
    const uint8_t* class_id_img, const float* conf_img) {
  const auto start = std::chrono::steady_clock::now();

  if (R_wc == nullptr || t_wc == nullptr || class_id_img == nullptr ||
      conf_img == nullptr || width <= 0 || height <= 0) {
    last_fuse_ms_ = elapsed_ms(start);
    return 0;
  }
  if (!(fx > 0.0) || !(fy > 0.0) || !std::isfinite(fx) ||
      !std::isfinite(fy) || !std::isfinite(cx) || !std::isfinite(cy) ||
      !all_finite(R_wc, 9) || !all_finite(t_wc, 3)) {
    last_fuse_ms_ = elapsed_ms(start);
    return 0;
  }

  candidate_chunks_.clear();

  double R_cw[9];
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      R_cw[row * 3 + col] = R_wc[col * 3 + row];
    }
  }

  const double chunk_size_m = cfg_.chunk_size_m;
  const double radius = cfg_.fuse_chunk_radius_m;
  const double radius_sq = radius * radius;

  for (size_t i = 0; i < active_chunks_.size(); ++i) {
    const ActiveChunk& chunk = active_chunks_[i];
    if (chunk.size() == 0) {
      continue;
    }
    const double center_x =
        (static_cast<double>(chunk.chunk_x) + 0.5) * chunk_size_m;
    const double center_y =
        (static_cast<double>(chunk.chunk_y) + 0.5) * chunk_size_m;
    const double dx = center_x - t_wc[0];
    const double dy = center_y - t_wc[1];
    if (!(dx * dx + dy * dy <= radius_sq)) {
      continue;
    }
    if (!chunk_may_be_visible(chunk, R_cw, t_wc, fx, fy, cx, cy, width,
                              height)) {
      continue;
    }
    candidate_chunks_.push_back(i);
  }

  if (candidate_chunks_.empty()) {
    last_fuse_ms_ = elapsed_ms(start);
    return 0;
  }

  const size_t pixel_count =
      static_cast<size_t>(width) * static_cast<size_t>(height);
  zbuf_.assign(pixel_count, std::numeric_limits<float>::infinity());
  proj_buf_.clear();

  const double min_depth = cfg_.min_depth_m;
  const double max_depth = cfg_.max_depth_m;
  const double half_width = static_cast<double>(width) - 0.5;
  const double half_height = static_cast<double>(height) - 0.5;

  for (size_t ci = 0; ci < candidate_chunks_.size(); ++ci) {
    const ActiveChunk& chunk = active_chunks_[candidate_chunks_[ci]];
    const size_t n = chunk.centroid_x.size();
    const float* px = chunk.centroid_x.data();
    const float* py = chunk.centroid_y.data();
    const float* pz = chunk.centroid_z.data();

    for (size_t i = 0; i < n; ++i) {
      const double dx = static_cast<double>(px[i]) - t_wc[0];
      const double dy = static_cast<double>(py[i]) - t_wc[1];
      const double dz = static_cast<double>(pz[i]) - t_wc[2];

      const double z = R_cw[6] * dx + R_cw[7] * dy + R_cw[8] * dz;
      if (!(z >= min_depth && z <= max_depth)) {
        continue;
      }

      const double xc = R_cw[0] * dx + R_cw[1] * dy + R_cw[2] * dz;
      const double yc = R_cw[3] * dx + R_cw[4] * dy + R_cw[5] * dz;
      const double u_d = fx * (xc / z) + cx;
      const double v_d = fy * (yc / z) + cy;
      if (!(u_d > -0.5 && u_d < half_width) ||
          !(v_d > -0.5 && v_d < half_height)) {
        continue;
      }

      const long u_long = std::lround(u_d);
      const long v_long = std::lround(v_d);
      if (u_long < 0 || u_long >= width || v_long < 0 || v_long >= height) {
        continue;
      }

      const size_t pix_idx =
          static_cast<size_t>(v_long) * static_cast<size_t>(width) +
          static_cast<size_t>(u_long);
      const float zf = static_cast<float>(z);
      if (zf < zbuf_[pix_idx]) {
        zbuf_[pix_idx] = zf;
      }
      proj_buf_.push_back(ProjectedSample{
          static_cast<uint32_t>(ci), static_cast<uint32_t>(i),
          static_cast<uint32_t>(pix_idx), zf});
    }
  }

  const std::array<int8_t, 256>& lut = class_lut();
  const float tol = static_cast<float>(cfg_.z_buffer_tol_m);
  size_t updated = 0;

  for (const ProjectedSample& sample : proj_buf_) {
    if (!(sample.z <= zbuf_[sample.pix_idx] + tol)) {
      continue;
    }

    const uint8_t class_id = class_id_img[sample.pix_idx];
    const int channel = static_cast<int>(lut[class_id]);
    if (channel < 0 || channel >= kNumClasses) {
      continue;
    }

    const float conf = conf_img[sample.pix_idx];
    if (!std::isfinite(conf) || !(conf >= cfg_.min_confidence)) {
      continue;
    }

    float depth_weight = 1.0f;
    if (std::isfinite(cfg_.weight_scale_m) &&
        cfg_.weight_scale_m > 1e-6f) {
      const float normalized =
          (sample.z - cfg_.weight_ref_alt_m) / cfg_.weight_scale_m;
      depth_weight = 1.0f / (1.0f + normalized * normalized);
    }

    ActiveChunk& chunk =
        active_chunks_[candidate_chunks_[sample.chunk_local_idx]];
    if (chunk.obs_counts[sample.voxel_idx] <
        std::numeric_limits<int32_t>::max()) {
      ++chunk.obs_counts[sample.voxel_idx];
    }
    chunk.class_scores[static_cast<size_t>(sample.voxel_idx) * kNumClasses +
                       channel] += conf * depth_weight;
    ++updated;
  }

  if (updated > 0) {
    ++fused_rgb_frames_;
  }
  last_fuse_ms_ = elapsed_ms(start);
  return updated;
}

std::vector<FrozenChunk> AerialSlidingWindowFusion::pop_frozen_chunks() {
  std::vector<FrozenChunk> out = std::move(frozen_chunks_);
  frozen_chunks_.clear();
  return out;
}

FinalizedMap AerialSlidingWindowFusion::finalize_all() const {
  FinalizedMap out;
  size_t total = 0;
  for (const FrozenChunk& chunk : frozen_chunks_) {
    total += chunk.size();
  }
  for (const ActiveChunk& chunk : active_chunks_) {
    total += chunk.size();
  }

  out.xyz.reserve(total * 3);
  out.labels.reserve(total);
  out.confidence.reserve(total);
  out.obs_counts.reserve(total);
  out.point_counts.reserve(total);
  out.class_scores.reserve(total * kNumClasses);

  for (const FrozenChunk& chunk : frozen_chunks_) {
    append_frozen_chunk_data(out, chunk, cfg_.min_views,
                             cfg_.single_view_min_conf);
  }

  for (const ActiveChunk& chunk : active_chunks_) {
    append_chunk_data(out, chunk.centroid_x, chunk.centroid_y,
                      chunk.centroid_z, chunk.point_counts,
                      chunk.obs_counts, chunk.class_scores, cfg_.min_views,
                      cfg_.single_view_min_conf);
  }

  return out;
}

FinalizedMap AerialSlidingWindowFusion::snapshot_active() const {
  FinalizedMap out;
  size_t total = 0;
  for (const ActiveChunk& chunk : active_chunks_) {
    total += chunk.size();
  }

  out.xyz.reserve(total * 3);
  out.labels.reserve(total);
  out.confidence.reserve(total);
  out.obs_counts.reserve(total);
  out.point_counts.reserve(total);
  out.class_scores.reserve(total * kNumClasses);

  for (const ActiveChunk& chunk : active_chunks_) {
    append_chunk_data(out, chunk.centroid_x, chunk.centroid_y,
                      chunk.centroid_z, chunk.point_counts,
                      chunk.obs_counts, chunk.class_scores, cfg_.min_views,
                      cfg_.single_view_min_conf);
  }

  return out;
}

FusionStats AerialSlidingWindowFusion::stats() const noexcept {
  FusionStats stats;
  stats.active_voxels = active_voxels_;
  stats.peak_active_voxels = peak_active_voxels_;
  stats.active_chunks = active_chunks_.size();
  stats.frozen_chunks = frozen_chunks_.size();
  stats.total_evicted_chunks = total_evicted_chunks_;
  stats.fused_rgb_frames = fused_rgb_frames_;
  stats.last_insert_ms = last_insert_ms_;
  stats.last_fuse_ms = last_fuse_ms_;
  return stats;
}

}  // namespace fusion
}  // namespace callis