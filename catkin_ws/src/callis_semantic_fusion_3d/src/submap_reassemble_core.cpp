// Pure C++17 global reassembly engine for low-altitude keyframe submaps.
//
// The implementation deliberately mirrors the NumPy reference pipeline in
// keyframe_submap_store.py / semantic_projection_filters.py /
// semantic_fusion_utils.py.  It uses only the C++17 standard library.
#include "callis_semantic_fusion_3d/submap_reassemble_core.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <utility>

namespace callis {
namespace low_alt_submap {
namespace {

// ---------------------------------------------------------------------------
// Small numeric / hashing helpers
// ---------------------------------------------------------------------------

constexpr int64_t kAxisBias = 1048576;  // 1 << 20
constexpr int64_t kAxisMin = -1048576;
constexpr int64_t kAxisMax = 1048575;
constexpr uint64_t kEmptyKey = UINT64_MAX;
constexpr uint32_t kInvalidIndex = UINT32_MAX;
constexpr int kMaxClasses = CALLIS_SUBMAP_MAX_CLASSES;

inline uint64_t splitmix64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

struct Key3 {
  int64_t x;
  int64_t y;
  int64_t z;
};

inline bool operator==(const Key3& a, const Key3& b) noexcept {
  return a.x == b.x && a.y == b.y && a.z == b.z;
}

struct Key3Hash {
  std::size_t operator()(const Key3& k) const noexcept {
    uint64_t h = splitmix64(static_cast<uint64_t>(k.x));
    h ^= splitmix64(static_cast<uint64_t>(k.y) + 0x517cc1b727220a95ULL);
    h ^= splitmix64(static_cast<uint64_t>(k.z) + 0x6eed0e9da4d94a4fULL);
    return static_cast<std::size_t>(h);
  }
};

struct Cell2 {
  int64_t x;
  int64_t y;
};

inline bool operator==(const Cell2& a, const Cell2& b) noexcept {
  return a.x == b.x && a.y == b.y;
}

struct Cell2Hash {
  std::size_t operator()(const Cell2& c) const noexcept {
    uint64_t h = splitmix64(static_cast<uint64_t>(c.x));
    h ^= splitmix64(static_cast<uint64_t>(c.y) + 0x9e3779b97f4a7c15ULL);
    return static_cast<std::size_t>(h);
  }
};

inline bool pack_key(int64_t x, int64_t y, int64_t z, uint64_t* out) noexcept {
  if (x < kAxisMin || x > kAxisMax || y < kAxisMin || y > kAxisMax ||
      z < kAxisMin || z > kAxisMax) {
    return false;
  }
  *out = (static_cast<uint64_t>(x + kAxisBias) << 42) |
         (static_cast<uint64_t>(y + kAxisBias) << 21) |
         static_cast<uint64_t>(z + kAxisBias);
  return true;
}

inline bool pack_key(const Key3& k, uint64_t* out) noexcept {
  return pack_key(k.x, k.y, k.z, out);
}

inline int64_t floor_to_i64(double v) noexcept {
  const double f = std::floor(v);
  if (!(f > -9.0e18)) {
    return std::numeric_limits<int64_t>::min();
  }
  if (!(f < 9.0e18)) {
    return std::numeric_limits<int64_t>::max();
  }
  return static_cast<int64_t>(f);
}

// Mathematical floor division: C++ truncates toward zero, the reference
// NumPy code uses floor_divide (toward negative infinity for negatives).
inline int64_t floor_div(int64_t a, int64_t b) noexcept {
  int64_t q = a / b;
  const int64_t r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) {
    --q;
  }
  return q;
}

std::size_t next_pow2(std::size_t v) noexcept {
  std::size_t p = 1;
  while (p < v) {
    p <<= 1;
  }
  return p;
}

// Linear-interpolation percentile equivalent to NumPy's default
// ``np.percentile(..., method="linear")``.  Mutates the supplied buffer.
double percentile_linear(std::vector<double>& values, double percentile) {
  const std::size_t n = values.size();
  if (n == 0) {
    return 0.0;
  }
  if (n == 1) {
    return values[0];
  }
  const double p = std::min(100.0, std::max(0.0, percentile));
  const double rank = (p / 100.0) * static_cast<double>(n - 1);
  std::size_t lo = static_cast<std::size_t>(std::floor(rank));
  std::size_t hi = static_cast<std::size_t>(std::ceil(rank));
  if (lo >= n) {
    lo = n - 1;
  }
  if (hi >= n) {
    hi = n - 1;
  }
  std::nth_element(values.begin(), values.begin() + lo, values.end());
  const double lower = values[lo];
  if (hi == lo) {
    return lower;
  }
  std::nth_element(values.begin(), values.begin() + hi, values.end());
  const double upper = values[hi];
  const double frac = rank - static_cast<double>(lo);
  return lower + (upper - lower) * frac;
}

// ---------------------------------------------------------------------------
// Flat open-addressing hash table: 64-bit packed voxel key -> uint32 index.
// ---------------------------------------------------------------------------

class FlatTable {
 public:
  FlatTable() { reset(16); }

  void reset(std::size_t capacity) {
    capacity = next_pow2(std::max<std::size_t>(capacity, 16));
    keys_.assign(capacity, kEmptyKey);
    values_.assign(capacity, 0);
    mask_ = capacity - 1;
    size_ = 0;
  }

  std::size_t size() const noexcept { return size_; }
  std::size_t capacity() const noexcept { return keys_.size(); }

  uint32_t find(uint64_t key) const noexcept {
    std::size_t pos = splitmix64(key) & mask_;
    for (;;) {
      const uint64_t current = keys_[pos];
      if (current == kEmptyKey) {
        return kInvalidIndex;
      }
      if (current == key) {
        return values_[pos];
      }
      pos = (pos + 1) & mask_;
    }
  }

  // Returns true when inserted, false when the key already existed.
  bool insert(uint64_t key, uint32_t value, uint32_t* out) {
    std::size_t pos = splitmix64(key) & mask_;
    for (;;) {
      const uint64_t current = keys_[pos];
      if (current == kEmptyKey) {
        break;
      }
      if (current == key) {
        *out = values_[pos];
        return false;
      }
      pos = (pos + 1) & mask_;
    }
    if ((size_ + 1) * 100 > keys_.size() * 65) {
      grow();
      return insert_no_grow(key, value, out);
    }
    keys_[pos] = key;
    values_[pos] = value;
    ++size_;
    *out = value;
    return true;
  }

 private:
  void grow() {
    std::vector<uint64_t> old_keys = std::move(keys_);
    std::vector<uint32_t> old_values = std::move(values_);
    const std::size_t new_capacity = old_keys.size() * 2;
    reset(new_capacity);
    for (std::size_t i = 0; i < old_keys.size(); ++i) {
      if (old_keys[i] != kEmptyKey) {
        uint32_t ignored = 0;
        insert_no_grow(old_keys[i], old_values[i], &ignored);
      }
    }
  }

  bool insert_no_grow(uint64_t key, uint32_t value, uint32_t* out) noexcept {
    std::size_t pos = splitmix64(key) & mask_;
    for (;;) {
      const uint64_t current = keys_[pos];
      if (current == kEmptyKey) {
        keys_[pos] = key;
        values_[pos] = value;
        ++size_;
        *out = value;
        return true;
      }
      if (current == key) {
        *out = values_[pos];
        return false;
      }
      pos = (pos + 1) & mask_;
    }
  }

  std::vector<uint64_t> keys_;
  std::vector<uint32_t> values_;
  std::size_t mask_ = 0;
  std::size_t size_ = 0;
};

// Flat packed-key lookup with a std::unordered_map fallback for coordinates
// outside the documented 21-bit-per-axis range.  This keeps far-away data
// correct without ever merging distinct cells through a truncated key.
class Key3Index {
 public:
  explicit Key3Index(std::size_t expected) {
    const std::size_t need =
        expected > 0 ? expected * 2 + 16 : 16;
    table_.reset(need);
  }

  bool find_or_add(const Key3& key, uint32_t value, uint32_t* out) {
    uint64_t packed = 0;
    if (pack_key(key, &packed)) {
      return table_.insert(packed, value, out);
    }
    has_overflow_ = true;
    const auto it = overflow_.find(key);
    if (it != overflow_.end()) {
      *out = it->second;
      return false;
    }
    overflow_.emplace(key, value);
    *out = value;
    return true;
  }

  inline uint32_t find(const Key3& key) const noexcept {
    uint64_t packed = 0;
    if (pack_key(key, &packed)) {
      return table_.find(packed);
    }
    if (!has_overflow_) {
      return kInvalidIndex;
    }
    const auto it = overflow_.find(key);
    return it == overflow_.end() ? kInvalidIndex : it->second;
  }

 private:
  FlatTable table_;
  std::unordered_map<Key3, uint32_t, Key3Hash> overflow_;
  bool has_overflow_ = false;
};

const std::array<Key3, 26>& neighbor_offsets() {
  static const std::array<Key3, 26> offsets = [] {
    std::array<Key3, 26> out{};
    std::size_t n = 0;
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          if (dx == 0 && dy == 0 && dz == 0) {
            continue;
          }
          out[n++] = Key3{static_cast<int64_t>(dx), static_cast<int64_t>(dy),
                          static_cast<int64_t>(dz)};
        }
      }
    }
    return out;
  }();
  return offsets;
}

// ---------------------------------------------------------------------------
// Working set
// ---------------------------------------------------------------------------

struct WorkingSet {
  std::size_t n = 0;
  std::size_t c = 0;
  std::vector<double> xyz;        // [n, 3] weighted centroid accumulator
  std::vector<int64_t> keys;      // [n, 3]
  std::vector<double> total;      // [n] raw count sum
  std::vector<uint32_t> count;    // [n] saturated merged count
  std::vector<double> score;      // [n, c] float32-rounded accumulator
  std::vector<uint16_t> vote;     // [n, c]
  std::vector<uint32_t> obs;      // [n]
  std::vector<uint8_t> labels;    // [n]
  std::vector<float> confidence;  // [n]

  explicit WorkingSet(std::size_t n_classes) : c(n_classes) {}

  void reserve(std::size_t estimate) {
    if (estimate == 0) {
      return;
    }
    xyz.reserve(estimate * 3);
    keys.reserve(estimate * 3);
    total.reserve(estimate);
    count.reserve(estimate);
    score.reserve(estimate * c);
    vote.reserve(estimate * c);
    obs.reserve(estimate);
    labels.reserve(estimate);
    confidence.reserve(estimate);
  }

  uint32_t append(int64_t ix, int64_t iy, int64_t iz) {
    const uint32_t index = static_cast<uint32_t>(n);
    keys.push_back(ix);
    keys.push_back(iy);
    keys.push_back(iz);
    xyz.push_back(0.0);
    xyz.push_back(0.0);
    xyz.push_back(0.0);
    total.push_back(0.0);
    count.push_back(0);
    score.resize((n + 1) * c, 0.0);
    vote.resize((n + 1) * c, 0);
    obs.push_back(0);
    ++n;
    return index;
  }
};

std::size_t compact_keep(WorkingSet& s, const std::vector<uint8_t>& keep) {
  std::size_t write = 0;
  for (std::size_t i = 0; i < s.n; ++i) {
    if (keep[i] == 0) {
      continue;
    }
    if (write != i) {
      s.keys[write * 3 + 0] = s.keys[i * 3 + 0];
      s.keys[write * 3 + 1] = s.keys[i * 3 + 1];
      s.keys[write * 3 + 2] = s.keys[i * 3 + 2];
      s.xyz[write * 3 + 0] = s.xyz[i * 3 + 0];
      s.xyz[write * 3 + 1] = s.xyz[i * 3 + 1];
      s.xyz[write * 3 + 2] = s.xyz[i * 3 + 2];
      s.count[write] = s.count[i];
      s.obs[write] = s.obs[i];
      for (std::size_t c = 0; c < s.c; ++c) {
        s.score[write * s.c + c] = s.score[i * s.c + c];
        s.vote[write * s.c + c] = s.vote[i * s.c + c];
      }
    }
    ++write;
  }
  s.n = write;
  s.keys.resize(write * 3);
  s.xyz.resize(write * 3);
  s.count.resize(write);
  s.obs.resize(write);
  s.score.resize(write * s.c);
  s.vote.resize(write * s.c);
  return write;
}

// ---------------------------------------------------------------------------
// Configuration validation
// ---------------------------------------------------------------------------

bool validate_config(const Config& cfg) {
  if (!std::isfinite(cfg.voxel_m) || cfg.voxel_m <= 0.0) {
    return false;
  }
  if (cfg.n_classes < 1 || cfg.n_classes > kMaxClasses) {
    return false;
  }
  bool seen[256] = {};
  for (int32_t i = 0; i < cfg.n_classes; ++i) {
    const uint8_t id = cfg.class_ids[i];
    if (seen[id]) {
      return false;
    }
    seen[id] = true;
  }
  if (cfg.min_views < 1) {
    return false;
  }
  if (!std::isfinite(cfg.single_view_min_confidence) ||
      !std::isfinite(cfg.smooth_max_conf)) {
    return false;
  }
  if (cfg.filter_underground_below_m > 0.0) {
    if (!std::isfinite(cfg.underground_cell_m) ||
        cfg.underground_cell_m <= 0.0 ||
        !std::isfinite(cfg.underground_percentile) ||
        cfg.underground_percentile < 0.0 ||
        cfg.underground_percentile > 100.0) {
      return false;
    }
  }
  if (cfg.height_prior != 0) {
    if (!std::isfinite(cfg.height_prior_cell_m) ||
        cfg.height_prior_cell_m <= 0.0 ||
        !std::isfinite(cfg.ground_max_h_m) ||
        !std::isfinite(cfg.vehicle_max_h_m)) {
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Local-ground percentile helper
// ---------------------------------------------------------------------------

std::vector<double> estimate_local_ground_z(const WorkingSet& s,
                                            double cell_m,
                                            double percentile,
                                            int min_cell_points,
                                            double* global_p_out) {
  std::vector<double> result(s.n, 0.0);
  if (s.n == 0) {
    if (global_p_out != nullptr) {
      *global_p_out = 0.0;
    }
    return result;
  }

  std::vector<double> all_z(s.n);
  int64_t min_cx = std::numeric_limits<int64_t>::max();
  int64_t max_cx = std::numeric_limits<int64_t>::min();
  int64_t min_cy = std::numeric_limits<int64_t>::max();
  int64_t max_cy = std::numeric_limits<int64_t>::min();
  const double inv_cell = 1.0 / cell_m;
  for (std::size_t i = 0; i < s.n; ++i) {
    all_z[i] = s.xyz[i * 3 + 2];
    const int64_t cx = floor_to_i64(s.xyz[i * 3 + 0] * inv_cell);
    const int64_t cy = floor_to_i64(s.xyz[i * 3 + 1] * inv_cell);
    if (cx < min_cx) min_cx = cx;
    if (cx > max_cx) max_cx = cx;
    if (cy < min_cy) min_cy = cy;
    if (cy > max_cy) max_cy = cy;
  }
  const double global_p = percentile_linear(all_z, percentile);
  if (global_p_out != nullptr) {
    *global_p_out = global_p;
  }

  const int min_points = std::max(1, min_cell_points);
  const int64_t span_x = max_cx - min_cx + 1;
  const int64_t span_y = max_cy - min_cy + 1;
  if (span_x > 0 && span_y > 0 && span_x <= 2048 && span_y <= 2048 &&
      static_cast<uint64_t>(span_x) * static_cast<uint64_t>(span_y) <= 262144ULL) {
    const std::size_t n_cells = static_cast<std::size_t>(span_x * span_y);
    std::vector<uint32_t> cell_of(s.n);
    std::vector<uint32_t> counts(n_cells, 0);
    for (std::size_t i = 0; i < s.n; ++i) {
      const int64_t cx = floor_to_i64(s.xyz[i * 3 + 0] * inv_cell) - min_cx;
      const int64_t cy = floor_to_i64(s.xyz[i * 3 + 1] * inv_cell) - min_cy;
      const uint32_t cid = static_cast<uint32_t>(cx * span_y + cy);
      cell_of[i] = cid;
      ++counts[cid];
    }
    std::vector<uint32_t> offsets(n_cells + 1, 0);
    for (std::size_t c = 0; c < n_cells; ++c) {
      offsets[c + 1] = offsets[c] + counts[c];
    }
    std::vector<double> grouped_z(s.n);
    std::vector<uint32_t> write_pos = offsets;
    for (std::size_t i = 0; i < s.n; ++i) {
      grouped_z[write_pos[cell_of[i]]++] = s.xyz[i * 3 + 2];
    }
    std::vector<double> cell_ground(n_cells, global_p);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
    for (std::size_t c = 0; c < n_cells; ++c) {
      const uint32_t cnt = counts[c];
      if (static_cast<int>(cnt) >= min_points) {
        std::vector<double> buf(grouped_z.begin() + offsets[c],
                                grouped_z.begin() + offsets[c + 1]);
        cell_ground[c] = percentile_linear(buf, percentile);
      }
    }
    for (std::size_t i = 0; i < s.n; ++i) {
      result[i] = cell_ground[cell_of[i]];
    }
    return result;
  }

  std::unordered_map<Cell2, std::vector<uint32_t>, Cell2Hash> cells;
  cells.reserve(std::min<std::size_t>(s.n, 4096));
  for (std::size_t i = 0; i < s.n; ++i) {
    const Cell2 cell{
        floor_to_i64(s.xyz[i * 3 + 0] / cell_m),
        floor_to_i64(s.xyz[i * 3 + 1] / cell_m),
    };
    cells[cell].push_back(static_cast<uint32_t>(i));
  }

  std::vector<double> cell_z;
  for (auto& entry : cells) {
    const std::vector<uint32_t>& indices = entry.second;
    double local = global_p;
    if (static_cast<int>(indices.size()) >= min_points) {
      cell_z.clear();
      cell_z.reserve(indices.size());
      for (const uint32_t index : indices) {
        cell_z.push_back(s.xyz[static_cast<std::size_t>(index) * 3 + 2]);
      }
      local = percentile_linear(cell_z, percentile);
    }
    for (const uint32_t index : indices) {
      result[index] = local;
    }
  }
  return result;
}

// ---------------------------------------------------------------------------
// Post-processing stages
// ---------------------------------------------------------------------------

void finalize_labels(WorkingSet& s,
                     const std::vector<double>& eff_score,
                     const std::vector<uint16_t>& eff_vote,
                     const std::vector<uint32_t>& eff_obs,
                     const Config& cfg) {
  s.labels.assign(s.n, 0);
  s.confidence.assign(s.n, 0.0f);
  const int min_views = cfg.min_views;
  const bool gate_single = cfg.single_view_min_confidence >= 0.0f;
  const double single_threshold =
      static_cast<double>(cfg.single_view_min_confidence);
  const std::size_t n_voxels = s.n;
  const std::size_t n_classes = s.c;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t i = 0; i < n_voxels; ++i) {
    const double* row = eff_score.data() + i * n_classes;
    const uint16_t* votes = eff_vote.data() + i * n_classes;

    std::size_t best_index = 0;
    double best_sum = row[0];
    for (std::size_t c = 1; c < n_classes; ++c) {
      if (row[c] > best_sum) {
        best_sum = row[c];
        best_index = c;
      }
    }

    const uint16_t winning_votes = votes[best_index];
    std::size_t tie_count = 0;
    for (std::size_t c = 0; c < n_classes; ++c) {
      if (std::fabs(row[c] - best_sum) <= 1e-6) {
        ++tie_count;
      }
    }
    const bool tied = tie_count != 1;
    const double confidence =
        winning_votes > 0
            ? best_sum / static_cast<double>(winning_votes)
            : 0.0;
    const bool valid_evidence =
        winning_votes > 0 && best_sum > 0.0 && !tied;

    const uint32_t obs_i = eff_obs[i];
    bool eligible = false;
    if (!gate_single) {
      eligible = obs_i >= static_cast<uint32_t>(min_views);
    } else {
      const bool single = obs_i == 1;
      eligible = (obs_i >= static_cast<uint32_t>(min_views) && !single) ||
                 (single && valid_evidence &&
                  confidence >= single_threshold);
    }

    const bool accepted = eligible && valid_evidence;
    if (accepted) {
      s.labels[i] = cfg.class_ids[best_index];
      s.confidence[i] = static_cast<float>(confidence);
    }
  }
}

void denoise_labels(WorkingSet& s, const Config& cfg, const Key3Index& index,
                    uint64_t* out_flips) {
  *out_flips = 0;
  if (s.n == 0) {
    return;
  }
  const std::array<Key3, 26>& offsets = neighbor_offsets();
  const int min_agree = cfg.denoise_min_agree_neighbors;
  const int max_self = cfg.denoise_max_self_neighbors;
  const std::vector<uint8_t> old_labels = s.labels;
  std::vector<uint8_t> next_labels = old_labels;
  uint64_t flips = 0;
  const std::size_t n_voxels = s.n;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : flips)
#endif
  for (std::size_t i = 0; i < n_voxels; ++i) {
    const uint8_t label = old_labels[i];
    if (label < 1 || label > 8) {
      continue;
    }
    uint8_t counts[9] = {};
    const int64_t bx = s.keys[i * 3 + 0];
    const int64_t by = s.keys[i * 3 + 1];
    const int64_t bz = s.keys[i * 3 + 2];
    for (const Key3& offset : offsets) {
      const uint32_t neighbor =
          index.find(Key3{bx + offset.x, by + offset.y, bz + offset.z});
      if (neighbor == kInvalidIndex) {
        continue;
      }
      const uint8_t neighbor_label = old_labels[neighbor];
      if (neighbor_label >= 1 && neighbor_label <= 8) {
        ++counts[neighbor_label];
      }
    }

    const int self_count = counts[label];
    int best_count = 0;
    int best_class = 0;
    int best_ties = 0;
    for (int c = 1; c <= 8; ++c) {
      if (counts[c] > best_count) {
        best_count = counts[c];
        best_class = c;
        best_ties = 1;
      } else if (counts[c] == best_count && counts[c] > 0) {
        ++best_ties;
      }
    }

    if (self_count <= max_self && best_count >= min_agree &&
        best_ties == 1 && best_class != label) {
      next_labels[i] = static_cast<uint8_t>(best_class);
      ++flips;
    }
  }
  s.labels.swap(next_labels);
  *out_flips = flips;
}

void smooth_labels(WorkingSet& s,
                   const std::vector<uint32_t>& eff_obs,
                   const Config& cfg,
                   const Key3Index& index,
                   uint64_t* out_total_changed) {
  *out_total_changed = 0;
  if (s.n == 0 || cfg.smooth_semantic_passes <= 0) {
    return;
  }
  const std::array<Key3, 26>& offsets = neighbor_offsets();
  const int min_agree = cfg.smooth_min_agree_neighbors;
  const int margin = cfg.smooth_margin;
  const int max_obs = cfg.smooth_max_obs;
  const float max_conf = cfg.smooth_max_conf;

  std::vector<uint8_t> labels = s.labels;
  std::vector<uint8_t> next_labels = labels;
  uint64_t total_changed = 0;
  const std::size_t n_voxels = s.n;

  for (int pass = 0; pass < cfg.smooth_semantic_passes; ++pass) {
    next_labels = labels;
    uint64_t pass_changed = 0;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : pass_changed)
#endif
    for (std::size_t i = 0; i < n_voxels; ++i) {
      const uint8_t label = labels[i];
      if (label < 1 || label > 8) {
        continue;
      }
      const bool weak_observation =
          static_cast<int64_t>(eff_obs[i]) <= static_cast<int64_t>(max_obs);
      const bool weak_confidence = s.confidence[i] <= max_conf;
      if (!weak_observation && !weak_confidence) {
        continue;
      }

      uint8_t counts[9] = {};
      const int64_t bx = s.keys[i * 3 + 0];
      const int64_t by = s.keys[i * 3 + 1];
      const int64_t bz = s.keys[i * 3 + 2];
      for (const Key3& offset : offsets) {
        const uint32_t neighbor =
            index.find(Key3{bx + offset.x, by + offset.y, bz + offset.z});
        if (neighbor == kInvalidIndex) {
          continue;
        }
        const uint8_t neighbor_label = labels[neighbor];
        if (neighbor_label >= 1 && neighbor_label <= 8) {
          ++counts[neighbor_label];
        }
      }

      const int self_count = counts[label];
      int best_count = 0;
      int best_class = 0;
      int best_ties = 0;
      for (int c = 1; c <= 8; ++c) {
        if (counts[c] > best_count) {
          best_count = counts[c];
          best_class = c;
          best_ties = 1;
        } else if (counts[c] == best_count && counts[c] > 0) {
          ++best_ties;
        }
      }

      if (best_count >= min_agree && best_count >= self_count + margin &&
          best_ties == 1 && best_class != label) {
        next_labels[i] = static_cast<uint8_t>(best_class);
        ++pass_changed;
      }
    }

    if (pass_changed == 0) {
      break;
    }
    labels.swap(next_labels);
    total_changed += pass_changed;
  }

  s.labels.swap(labels);
  *out_total_changed = total_changed;
}

}  // namespace

// ---------------------------------------------------------------------------
// C++ entry point
// ---------------------------------------------------------------------------

std::unique_ptr<Result> reassemble(
    const Config& cfg,
    uint64_t n_chunks,
    const int64_t* chunk_offsets,
    const double* chunk_poses,
    const double* raw_xyz,
    const uint32_t* raw_counts,
    const float* raw_scores,
    const uint16_t* raw_votes,
    const uint32_t* raw_obs) {
  const auto start = std::chrono::steady_clock::now();
  const auto elapsed_ms = [&start]() {
    const auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
  };

  if (!validate_config(cfg)) {
    return nullptr;
  }

  std::unique_ptr<Result> result(new Result());
  result->config = cfg;

  if (n_chunks == 0) {
    result->stats.elapsed_ms = elapsed_ms();
    return result;
  }
  if (chunk_offsets == nullptr || chunk_poses == nullptr) {
    return nullptr;
  }

  int64_t previous = chunk_offsets[0];
  if (previous < 0) {
    return nullptr;
  }
  for (uint64_t c = 0; c < n_chunks; ++c) {
    const int64_t current = chunk_offsets[c + 1];
    if (current < previous) {
      return nullptr;
    }
    previous = current;
  }
  const int64_t total_rows = previous;
  if (total_rows == 0) {
    result->stats.elapsed_ms = elapsed_ms();
    return result;
  }
  if (raw_xyz == nullptr || raw_counts == nullptr || raw_scores == nullptr ||
      raw_votes == nullptr || raw_obs == nullptr) {
    return nullptr;
  }

  const std::size_t n_classes = static_cast<std::size_t>(cfg.n_classes);
  WorkingSet working(n_classes);
  const std::size_t estimate =
      static_cast<std::size_t>(total_rows / 2 + 1);
  working.reserve(estimate);

  {
    FlatTable table;
    table.reset(static_cast<std::size_t>(total_rows) +
                static_cast<std::size_t>(total_rows) / 2 + 16);
    std::unordered_map<Key3, uint32_t, Key3Hash> overflow;
    overflow.reserve(8);

    for (uint64_t c = 0; c < n_chunks; ++c) {
      const double* transform = chunk_poses + c * 16;
      const int64_t begin = chunk_offsets[c];
      const int64_t end = chunk_offsets[c + 1];
      for (int64_t row = begin; row < end; ++row) {
        const std::size_t i = static_cast<std::size_t>(row);
        const double x = raw_xyz[i * 3 + 0];
        const double y = raw_xyz[i * 3 + 1];
        const double z = raw_xyz[i * 3 + 2];
        const double px = transform[0] * x + transform[1] * y +
                          transform[2] * z + transform[3];
        const double py = transform[4] * x + transform[5] * y +
                          transform[6] * z + transform[7];
        const double pz = transform[8] * x + transform[9] * y +
                          transform[10] * z + transform[11];
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) {
          continue;
        }

        const double scaled_x = px / cfg.voxel_m;
        const double scaled_y = py / cfg.voxel_m;
        const double scaled_z = pz / cfg.voxel_m;
        if (!(scaled_x > -9.0e18 && scaled_x < 9.0e18) ||
            !(scaled_y > -9.0e18 && scaled_y < 9.0e18) ||
            !(scaled_z > -9.0e18 && scaled_z < 9.0e18)) {
          continue;
        }
        const int64_t ix = static_cast<int64_t>(std::floor(scaled_x));
        const int64_t iy = static_cast<int64_t>(std::floor(scaled_y));
        const int64_t iz = static_cast<int64_t>(std::floor(scaled_z));

        if (working.n >= static_cast<std::size_t>(kInvalidIndex)) {
          return nullptr;
        }

        uint32_t index = kInvalidIndex;
        bool inserted = false;
        uint64_t packed = 0;
        if (pack_key(ix, iy, iz, &packed)) {
          inserted = table.insert(packed, static_cast<uint32_t>(working.n),
                                  &index);
        } else {
          const Key3 key{ix, iy, iz};
          const auto it = overflow.find(key);
          if (it == overflow.end()) {
            index = static_cast<uint32_t>(working.n);
            overflow.emplace(key, index);
            inserted = true;
          } else {
            index = it->second;
          }
        }
        if (inserted) {
          working.append(ix, iy, iz);
        }

        const double raw_count = static_cast<double>(raw_counts[i]);
        working.total[index] += raw_count;
        working.xyz[index * 3 + 0] += px * raw_count;
        working.xyz[index * 3 + 1] += py * raw_count;
        working.xyz[index * 3 + 2] += pz * raw_count;

        double* scores = working.score.data() + static_cast<std::size_t>(index) *
                                                   n_classes;
        const float* raw_score_row = raw_scores + i * n_classes;
        uint16_t* votes = working.vote.data() + static_cast<std::size_t>(index) *
                                                   n_classes;
        const uint16_t* raw_vote_row = raw_votes + i * n_classes;
        for (std::size_t cl = 0; cl < n_classes; ++cl) {
          scores[cl] += static_cast<double>(raw_score_row[cl]);
          const uint32_t summed =
              static_cast<uint32_t>(votes[cl]) +
              static_cast<uint32_t>(raw_vote_row[cl]);
          votes[cl] = static_cast<uint16_t>(
              std::min<uint32_t>(summed, std::numeric_limits<uint16_t>::max()));
        }

        const uint64_t summed_obs =
            static_cast<uint64_t>(working.obs[index]) +
            static_cast<uint64_t>(raw_obs[i]);
        working.obs[index] = static_cast<uint32_t>(
            std::min<uint64_t>(summed_obs, std::numeric_limits<uint32_t>::max()));
      }
    }
  }

  if (working.n == 0) {
    result->stats.elapsed_ms = elapsed_ms();
    return result;
  }

  // Count-weighted centroids and saturated merged counts.
  working.count.resize(working.n);
  for (std::size_t i = 0; i < working.n; ++i) {
    const double total = working.total[i];
    const double weight = std::max(total, 1.0);
    working.xyz[i * 3 + 0] /= weight;
    working.xyz[i * 3 + 1] /= weight;
    working.xyz[i * 3 + 2] /= weight;

    uint64_t merged = 0;
    if (total > 0.0) {
      const double rounded = std::floor(total + 0.5);
      merged = rounded >=
                       static_cast<double>(std::numeric_limits<uint32_t>::max())
                   ? static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())
                   : static_cast<uint64_t>(rounded);
    }
    working.count[i] = static_cast<uint32_t>(merged);
  }
  std::vector<double>().swap(working.total);

  // Match NumPy's immediate float32 cast of the accumulated score columns.
  for (double& value : working.score) {
    value = static_cast<double>(static_cast<float>(value));
  }

  uint64_t filtered_sparse = 0;
  if (cfg.min_voxel_points > 1) {
    const uint32_t threshold = static_cast<uint32_t>(cfg.min_voxel_points);
    std::vector<uint8_t> keep(working.n, 0);
    std::size_t kept = 0;
    for (std::size_t i = 0; i < working.n; ++i) {
      if (working.count[i] >= threshold) {
        keep[i] = 1;
        ++kept;
      }
    }
    filtered_sparse = working.n - kept;
    compact_keep(working, keep);
  }

  uint64_t filtered_underground = 0;
  if (cfg.filter_underground_below_m > 0.0 && working.n > 0) {
    double global_p = 0.0;
    const std::vector<double> ground = estimate_local_ground_z(
        working, cfg.underground_cell_m, cfg.underground_percentile, 20,
        &global_p);
    const double margin = cfg.filter_underground_below_m;
    const double upper_cap =
        global_p + std::min(0.20, margin * 0.40);
    const double lower_cap = global_p - 0.5;
    std::vector<uint8_t> keep(working.n, 0);
    std::size_t kept = 0;
    for (std::size_t i = 0; i < working.n; ++i) {
      const double reference =
          std::min(std::max(ground[i], lower_cap), upper_cap);
      if (working.xyz[i * 3 + 2] >= reference - margin) {
        keep[i] = 1;
        ++kept;
      }
    }
    filtered_underground = working.n - kept;
    compact_keep(working, keep);
  }

  uint64_t filtered_isolated = 0;
  if (cfg.filter_isolated_geometry != 0 && working.n > 0 &&
      cfg.isolated_min_neighbors > 0 &&
      cfg.isolated_max_point_count > 0) {
    const int64_t scale = std::max<int64_t>(1, cfg.isolated_coarse_scale);
    Key3Index cell_index(working.n / 2 + 1);
    std::vector<Key3> cell_coords;
    std::vector<uint32_t> cell_counts;
    std::vector<uint32_t> voxel_cell(working.n, 0);
    cell_coords.reserve(working.n / 2 + 1);
    cell_counts.reserve(working.n / 2 + 1);

    for (std::size_t i = 0; i < working.n; ++i) {
      const Key3 cell{
          floor_div(working.keys[i * 3 + 0], scale),
          floor_div(working.keys[i * 3 + 1], scale),
          floor_div(working.keys[i * 3 + 2], scale),
      };
      uint32_t cell_id = 0;
      const bool inserted = cell_index.find_or_add(
          cell, static_cast<uint32_t>(cell_coords.size()), &cell_id);
      if (inserted) {
        cell_coords.push_back(cell);
        cell_counts.push_back(0);
      }
      voxel_cell[i] = cell_id;
      ++cell_counts[cell_id];
    }

    std::vector<uint32_t> neighbor_sum(cell_coords.size(), 0);
    const std::array<Key3, 26>& offsets = neighbor_offsets();
    const std::size_t n_cells = cell_coords.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t cell = 0; cell < n_cells; ++cell) {
      // np.unique's per-cell nbr_sum starts from the cell's own count and then
      // accumulates the 26 neighbours; other_neighbors subtracts exactly one.
      uint64_t sum = cell_counts[cell];
      for (const Key3& offset : offsets) {
        const Key3 query{cell_coords[cell].x + offset.x,
                         cell_coords[cell].y + offset.y,
                         cell_coords[cell].z + offset.z};
        const uint32_t neighbor = cell_index.find(query);
        if (neighbor != kInvalidIndex) {
          sum += cell_counts[neighbor];
        }
      }
      neighbor_sum[cell] = static_cast<uint32_t>(
          std::min<uint64_t>(sum, std::numeric_limits<uint32_t>::max()));
    }

    const uint32_t max_point_count =
        static_cast<uint32_t>(cfg.isolated_max_point_count);
    const uint32_t min_neighbors =
        static_cast<uint32_t>(cfg.isolated_min_neighbors);
    std::vector<uint8_t> keep(working.n, 0);
    std::size_t kept = 0;
    for (std::size_t i = 0; i < working.n; ++i) {
      const uint32_t other_neighbors =
          neighbor_sum[voxel_cell[i]] > 0 ? neighbor_sum[voxel_cell[i]] - 1 : 0;
      if (working.count[i] > max_point_count ||
          other_neighbors >= min_neighbors) {
        keep[i] = 1;
        ++kept;
      }
    }
    filtered_isolated = working.n - kept;
    compact_keep(working, keep);
  }

  uint64_t height_prior_suppressed = 0;
  std::vector<double> hp_score;
  std::vector<uint16_t> hp_vote;
  std::vector<uint32_t> hp_obs;
  const std::vector<double>* eff_score_ptr = &working.score;
  const std::vector<uint16_t>* eff_vote_ptr = &working.vote;
  const std::vector<uint32_t>* eff_obs_ptr = &working.obs;

  if (cfg.height_prior != 0 && working.n > 0) {
    hp_score = working.score;
    hp_vote = working.vote;
    hp_obs.resize(working.n, 0);
    double global_p = 0.0;
    const std::vector<double> ground = estimate_local_ground_z(
        working, cfg.height_prior_cell_m, 5.0, 20, &global_p);
    // Guard against stray underground keyframe ghost sheets pulling a coarse
    // tile's 5th-percentile ground down several metres and misclassifying flat
    // road surfaces as elevated buildings.
    const double ground_lower_cap = global_p - 1.25;
    const std::size_t n_voxels = working.n;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : height_prior_suppressed)
#endif
    for (std::size_t i = 0; i < n_voxels; ++i) {
      const double eff_ground = std::max(ground[i], ground_lower_cap);
      const double h_ag = working.xyz[i * 3 + 2] - eff_ground;
      const bool suppress_ground = h_ag > cfg.ground_max_h_m;
      const bool suppress_vehicle = h_ag > cfg.vehicle_max_h_m;
      if (suppress_ground || suppress_vehicle) {
        for (std::size_t c = 0; c < n_classes; ++c) {
          const uint8_t class_id = cfg.class_ids[c];
          const bool suppress =
              (suppress_ground &&
               (class_id == 1 || class_id == 5 || class_id == 6)) ||
              (suppress_vehicle && class_id == 7);
          if (!suppress) {
            continue;
          }
          if (hp_vote[i * n_classes + c] != 0 ||
              hp_score[i * n_classes + c] != 0.0) {
            ++height_prior_suppressed;
          }
          hp_vote[i * n_classes + c] = 0;
          hp_score[i * n_classes + c] = 0.0;
        }
      }
      uint64_t sum = 0;
      for (std::size_t c = 0; c < n_classes; ++c) {
        sum += hp_vote[i * n_classes + c];
      }
      hp_obs[i] = static_cast<uint32_t>(
          std::min<uint64_t>(sum, std::numeric_limits<uint32_t>::max()));
    }
    eff_score_ptr = &hp_score;
    eff_vote_ptr = &hp_vote;
    eff_obs_ptr = &hp_obs;
  }

  finalize_labels(working, *eff_score_ptr, *eff_vote_ptr, *eff_obs_ptr, cfg);

  uint64_t denoised = 0;
  uint64_t smoothed = 0;
  if (working.n > 0 &&
      (cfg.denoise_isolated != 0 || cfg.smooth_semantic_passes > 0)) {
    Key3Index index(working.n);
    for (std::size_t i = 0; i < working.n; ++i) {
      uint32_t ignored = 0;
      index.find_or_add(Key3{working.keys[i * 3 + 0],
                             working.keys[i * 3 + 1],
                             working.keys[i * 3 + 2]},
                        static_cast<uint32_t>(i), &ignored);
    }
    if (cfg.denoise_isolated != 0) {
      denoise_labels(working, cfg, index, &denoised);
    }
    if (cfg.smooth_semantic_passes > 0) {
      smooth_labels(working, *eff_obs_ptr, cfg, index, &smoothed);
    }
  }

  Stats stats{};
  stats.voxel_count = static_cast<uint64_t>(working.n);
  stats.filtered_sparse_voxels = filtered_sparse;
  stats.filtered_underground_voxels = filtered_underground;
  stats.filtered_isolated_voxels = filtered_isolated;
  stats.height_prior_suppressed = height_prior_suppressed;
  stats.denoised_voxels = denoised;
  stats.smoothed_voxels = smoothed;
  stats.elapsed_ms = elapsed_ms();
  result->stats = stats;

  result->xyz = std::move(working.xyz);
  result->voxel_keys = std::move(working.keys);
  result->counts = std::move(working.count);
  result->scores = std::vector<float>(
      working.score.begin(), working.score.end());
  result->votes = std::move(working.vote);
  result->observations = std::move(working.obs);
  result->labels = std::move(working.labels);
  result->confidence = std::move(working.confidence);
  return result;
}

}  // namespace low_alt_submap
}  // namespace callis

// ---------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------

extern "C" CallisSubmapReassembleConfig callis_submap_default_config(void) {
  CallisSubmapReassembleConfig cfg;
  std::memset(&cfg, 0, sizeof(cfg));
  cfg.voxel_m = 0.08;
  cfg.n_classes = 7;
  const uint8_t default_ids[7] = {1, 2, 3, 5, 6, 7, 8};
  for (int i = 0; i < 7; ++i) {
    cfg.class_ids[i] = default_ids[i];
  }
  cfg.min_voxel_points = 1;
  cfg.filter_underground_below_m = 0.55;
  cfg.underground_cell_m = 10.0;
  cfg.underground_percentile = 10.0;
  cfg.filter_isolated_geometry = 1;
  cfg.isolated_min_neighbors = 3;
  cfg.isolated_max_point_count = 1;
  cfg.isolated_coarse_scale = 2;
  cfg.height_prior = 1;
  cfg.ground_max_h_m = 2.5;
  cfg.vehicle_max_h_m = 3.2;
  cfg.height_prior_cell_m = 10.0;
  cfg.min_views = 2;
  cfg.single_view_min_confidence = 0.75f;
  cfg.denoise_isolated = 1;
  cfg.denoise_min_agree_neighbors = 4;
  cfg.denoise_max_self_neighbors = 1;
  cfg.smooth_semantic_passes = 1;
  cfg.smooth_min_agree_neighbors = 5;
  cfg.smooth_margin = 2;
  cfg.smooth_max_obs = 2;
  cfg.smooth_max_conf = 0.72f;
  return cfg;
}

extern "C" void* callis_submap_reassemble(
    const CallisSubmapReassembleConfig* cfg,
    uint64_t n_chunks,
    const int64_t* chunk_offsets,
    const double* chunk_poses,
    const double* raw_xyz,
    const uint32_t* raw_counts,
    const float* raw_scores,
    const uint16_t* raw_votes,
    const uint32_t* raw_obs) {
  if (cfg == nullptr) {
    return nullptr;
  }
  try {
    std::unique_ptr<callis::low_alt_submap::Result> result =
        callis::low_alt_submap::reassemble(
            *cfg, n_chunks, chunk_offsets, chunk_poses, raw_xyz, raw_counts,
            raw_scores, raw_votes, raw_obs);
    return result ? static_cast<void*>(result.release()) : nullptr;
  } catch (...) {
    return nullptr;
  }
}

extern "C" int32_t callis_submap_result_get_stats(
    const void* handle, CallisSubmapReassembleStats* out_stats) {
  if (handle == nullptr || out_stats == nullptr) {
    return -1;
  }
  const auto* result = static_cast<const callis::low_alt_submap::Result*>(handle);
  *out_stats = result->stats;
  return 0;
}

extern "C" int32_t callis_submap_result_copy(
    const void* handle,
    double* out_xyz,
    int64_t* out_voxel_keys,
    uint32_t* out_counts,
    float* out_scores,
    uint16_t* out_votes,
    uint32_t* out_obs,
    uint8_t* out_labels,
    float* out_confidence) {
  if (handle == nullptr) {
    return -1;
  }
  const auto* result = static_cast<const callis::low_alt_submap::Result*>(handle);
  const std::size_t n = result->size();
  if (n == 0) {
    return 0;
  }
  const std::size_t n_classes =
      static_cast<std::size_t>(result->config.n_classes);

  if (out_xyz != nullptr) {
    std::memcpy(out_xyz, result->xyz.data(), n * 3 * sizeof(double));
  }
  if (out_voxel_keys != nullptr) {
    std::memcpy(out_voxel_keys, result->voxel_keys.data(),
                n * 3 * sizeof(int64_t));
  }
  if (out_counts != nullptr) {
    std::memcpy(out_counts, result->counts.data(), n * sizeof(uint32_t));
  }
  if (out_scores != nullptr) {
    std::memcpy(out_scores, result->scores.data(),
                n * n_classes * sizeof(float));
  }
  if (out_votes != nullptr) {
    std::memcpy(out_votes, result->votes.data(),
                n * n_classes * sizeof(uint16_t));
  }
  if (out_obs != nullptr) {
    std::memcpy(out_obs, result->observations.data(), n * sizeof(uint32_t));
  }
  if (out_labels != nullptr) {
    std::memcpy(out_labels, result->labels.data(), n * sizeof(uint8_t));
  }
  if (out_confidence != nullptr) {
    std::memcpy(out_confidence, result->confidence.data(), n * sizeof(float));
  }
  return 0;
}

extern "C" void callis_submap_result_destroy(void* handle) {
  delete static_cast<callis::low_alt_submap::Result*>(handle);
}