#ifndef CALLIS_SEMANTIC_FUSION_3D_AERIAL_FUSION_CORE_HPP_
#define CALLIS_SEMANTIC_FUSION_3D_AERIAL_FUSION_CORE_HPP_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace callis {
namespace fusion {

static constexpr int kNumClasses = 7;
static constexpr uint8_t kTrainableIds[kNumClasses] = {1, 2, 3, 5, 6, 7, 8};

struct AerialFusionConfig {
  double voxel_m = 0.20;
  double chunk_size_m = 40.0;
  double active_window_radius_m = 180.0;
  double fuse_chunk_radius_m = 135.0;
  double z_buffer_tol_m = 0.65;
  double min_depth_m = 10.0;
  double max_depth_m = 260.0;
  float min_confidence = 0.35f;
  int32_t min_views = 2;
  float single_view_min_conf = 0.72f;
  float weight_ref_alt_m = 105.0f;
  float weight_scale_m = 80.0f;
  size_t max_frozen_chunks = 0;  // 0 = unlimited
};

struct FrozenChunk {
  int32_t chunk_x = 0;
  int32_t chunk_y = 0;
  std::vector<float> xyz;             // 3 * N
  std::vector<int32_t> point_counts;  // N
  std::vector<int32_t> obs_counts;    // N
  std::vector<float> class_scores;    // 7 * N
  std::vector<uint8_t> labels;        // N
  std::vector<float> confidence;      // N

  size_t size() const noexcept { return point_counts.size(); }
};

struct FusionStats {
  size_t active_voxels = 0;
  size_t peak_active_voxels = 0;
  size_t active_chunks = 0;
  size_t frozen_chunks = 0;
  size_t total_evicted_chunks = 0;
  size_t fused_rgb_frames = 0;
  double last_insert_ms = 0.0;
  double last_fuse_ms = 0.0;
};

struct FinalizedMap {
  std::vector<float> xyz;             // 3 * N
  std::vector<uint8_t> labels;        // N
  std::vector<float> confidence;      // N
  std::vector<int32_t> obs_counts;    // N
  std::vector<int32_t> point_counts;  // N
  std::vector<float> class_scores;    // 7 * N

  size_t size() const noexcept { return labels.size(); }
};

class AerialSlidingWindowFusion {
 public:
  explicit AerialSlidingWindowFusion(
      const AerialFusionConfig& cfg = AerialFusionConfig{});

  const AerialFusionConfig& config() const noexcept;

  void reset();

  size_t insert_world_scan(const double* xyz, size_t num_points,
                           double uav_x, double uav_y);
  size_t insert_world_scan(const float* xyz, size_t num_points,
                           double uav_x, double uav_y);

  size_t fuse_rgb_frame(
      const double R_wc[9],  // row-major camera optical -> world ENU
      const double t_wc[3],  // camera optical center in world ENU
      double fx, double fy, double cx, double cy,
      int width, int height,
      const uint8_t* class_id_img,  // row-major H * W
      const float* conf_img);       // row-major H * W, values in [0, 1]

  std::vector<FrozenChunk> pop_frozen_chunks();

  FinalizedMap finalize_all() const;
  FinalizedMap snapshot_active() const;

  FusionStats stats() const noexcept;

 private:
  static constexpr size_t kNoChunk = std::numeric_limits<size_t>::max();

  struct ProjectedSample {
    uint32_t chunk_local_idx = 0;
    uint32_t voxel_idx = 0;
    uint32_t pix_idx = 0;
    float z = 0.0f;
  };

  struct VoxelHash {
    std::vector<uint64_t> keys;
    std::vector<uint32_t> slots;
    size_t count = 0;

    uint32_t find_or_insert(uint64_t key);
    void clear() noexcept;

   private:
    void rehash(size_t min_capacity);
  };

  struct ActiveChunk {
    uint64_t key = 0;
    int32_t chunk_x = 0;
    int32_t chunk_y = 0;

    double min_x = std::numeric_limits<double>::infinity();
    double min_y = std::numeric_limits<double>::infinity();
    double min_z = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();
    double max_z = -std::numeric_limits<double>::infinity();

    std::vector<double> sum_x;
    std::vector<double> sum_y;
    std::vector<double> sum_z;

    std::vector<float> centroid_x;
    std::vector<float> centroid_y;
    std::vector<float> centroid_z;

    std::vector<int32_t> point_counts;
    std::vector<int32_t> obs_counts;
    std::vector<float> class_scores;  // 7 * N

    VoxelHash voxel_hash;

    size_t size() const noexcept { return point_counts.size(); }
  };

  template <typename T>
  size_t insert_scan_impl(const T* xyz, size_t num_points,
                          double uav_x, double uav_y);

  size_t find_chunk_index(int32_t chunk_x, int32_t chunk_y) const noexcept;
  size_t get_or_create_chunk(int32_t chunk_x, int32_t chunk_y);
  void ensure_chunk_index_capacity();
  void rehash_chunk_index(size_t min_capacity);
  void rebuild_chunk_index();

  size_t evict_chunks(double uav_x, double uav_y);
  void freeze_chunk(const ActiveChunk& chunk);

  bool chunk_may_be_visible(const ActiveChunk& chunk,
                            const double R_cw[9],
                            const double t_wc[3],
                            double fx, double fy,
                            double cx, double cy,
                            int width, int height) const noexcept;

  AerialFusionConfig cfg_;

  std::vector<ActiveChunk> active_chunks_;
  std::vector<FrozenChunk> frozen_chunks_;

  std::vector<uint64_t> chunk_keys_;
  std::vector<uint32_t> chunk_slots_;
  size_t chunk_index_count_ = 0;

  std::vector<size_t> candidate_chunks_;
  std::vector<float> zbuf_;
  std::vector<ProjectedSample> proj_buf_;

  size_t active_voxels_ = 0;
  size_t peak_active_voxels_ = 0;
  size_t total_evicted_chunks_ = 0;
  size_t fused_rgb_frames_ = 0;
  double last_insert_ms_ = 0.0;
  double last_fuse_ms_ = 0.0;
};

}  // namespace fusion
}  // namespace callis

#endif  // CALLIS_SEMANTIC_FUSION_3D_AERIAL_FUSION_CORE_HPP_