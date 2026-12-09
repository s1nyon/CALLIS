// Cross-view 3D LiDAR-to-aerial-map registration core for the Callis UGV.
//
// Pure header-only C++17 (Eigen3 + STL only, no ROS / PCL dependency).
// The UGV (Husky + VLP-16) observes the world from ~0.9 m height while the
// UAV map observes roofs, canopy and full facades.  This file provides:
//   * LocalVoxelPlaneMap  : tile based target storage + local surfel grid
//   * CrossViewICP        : 4-DoF (x, y, z, yaw) robust Gauss-Newton ICP with
//                           Huber weighting, eigendecomposition based
//                           degeneracy remapping (Zhang & Singh 2016) and
//                           acceptance / keyframe gates.
//
// Conventions
//   * All points are expressed in metres.
//   * "base"  : Husky body frame, x forward, y left, z up.
//   * "map"   : UAV map frame (ENU aligned), z up.
//   * pose_map_base maps a point from base to map: p_map = R * p_base + t.
//   * A 4-DoF update rotates about the current sensor origin:
//       R' = Rz(dyaw) * R,   t' = t + [dx, dy, dz]
//     which yields the point-to-plane Jacobian
//       J = [n_x, n_y, n_z, n_y * rx - n_x * ry],  (rx, ry) = p_map - t.

#ifndef CALLIS_UGV_NAV__CROSS_VIEW_ICP_HPP_
#define CALLIS_UGV_NAV__CROSS_VIEW_ICP_HPP_

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

namespace callis_ugv_nav
{

struct LocalizerConfig
{
  // Target map / source scan resolution.
  float map_voxel_m = 0.25f;              //!< local target voxel for plane + normal estimation
  float scan_voxel_m = 0.15f;             //!< source scan voxel downsample leaf
  float local_map_radius_m = 24.0f;       //!< local window around the prediction
  float map_z_min_m = -0.5f;              //!< crop aerial roofs / canopy to the UGV view
  float map_z_max_m = 4.5f;

  // Planar surfel extraction.
  int min_voxel_points = 4;               //!< min points in a voxel (or pooled 3x3x3) for a normal
  float max_planarity_ratio = 0.18f;      //!< lambda0 / lambda1, keep walls + ground only

  // Correspondence / robust kernel.
  float max_correspondence_dist_m = 1.2f;   //!< coarse stage
  float fine_correspondence_dist_m = 0.45f; //!< fine stage + final evaluation
  float huber_delta_m = 0.15f;

  // Optimisation.
  int max_iterations = 18;
  double convergence_trans_m = 1e-4;
  double convergence_rot_rad = 1e-4;
  bool four_dof_only = true;              //!< [tx, ty, tz, yaw], keep roll/pitch from odom/IMU
  float max_z_correction_m = 0.25f;       //!< clamp vertical jump per registration step

  // Acceptance gates.
  float min_inlier_ratio = 0.45f;
  int min_inlier_count = 60;
  float max_inlier_rmse_m = 0.18f;
  float max_step_trans_m = 1.5f;          //!< sanity gate against bad jumps (total correction)
  float max_step_yaw_rad = 0.45f;

  // Degeneracy remapping (Hessian eigenvalues of the XY / yaw parametrisation).
  float degeneracy_eigenvalue_thresh = 15.0f;

  // Keyframe write-back gates for cooperative mapping.  These bound the final
  // incremental update (and the residual quality), so a still-moving solution
  // is never written back as a map keyframe.
  float max_gate_trans_m = 0.35f;
  float max_gate_yaw_rad = 0.15f;
  float keyframe_min_inlier_ratio = 0.60f;
  float keyframe_max_rmse_m = 0.12f;
};

struct SurfaceElement
{
  Eigen::Vector3f centroid = Eigen::Vector3f::Zero();
  Eigen::Vector3f normal = Eigen::Vector3f::UnitZ();
  int count = 0;
  bool valid = false;
};

struct RegistrationResult
{
  bool converged = false;
  bool accepted = false;
  bool keyframe_writable = false;
  bool degenerate_xy = false;
  Eigen::Isometry3d pose_map_base = Eigen::Isometry3d::Identity();
  Eigen::Vector3d delta_xyz = Eigen::Vector3d::Zero();
  double delta_yaw_rad = 0.0;
  int total_scan_points = 0;   //!< downsampled scan size evaluated by the solver
  int inlier_count = 0;
  float inlier_ratio = 0.0f;
  float inlier_rmse_m = 999.0f;
  float min_xy_eigenvalue = 0.0f;
  int iterations = 0;
  std::string reject_reason;
};

namespace detail
{

inline int32_t voxelIndex(float value, float inv_leaf) noexcept
{
  return static_cast<int32_t>(std::floor(static_cast<double>(value) * inv_leaf));
}

// Three signed 21-bit indices packed into one int64 (range is +-2^20 cells,
// e.g. +-262 km at 0.25 m, which is plenty for a local map).
inline int64_t makeVoxelKey(int32_t ix, int32_t iy, int32_t iz) noexcept
{
  constexpr int64_t kMask = (int64_t{1} << 21) - 1;
  return ((static_cast<int64_t>(ix) & kMask) << 42) |
         ((static_cast<int64_t>(iy) & kMask) << 21) |
         (static_cast<int64_t>(iz) & kMask);
}

inline int32_t signExtend21(int64_t value) noexcept
{
  constexpr int64_t kMask = (int64_t{1} << 21) - 1;
  const int64_t v = value & kMask;
  return static_cast<int32_t>((v & (int64_t{1} << 20)) ? (v | ~kMask) : v);
}

inline void decodeVoxelKey(int64_t key, int32_t* ix, int32_t* iy, int32_t* iz) noexcept
{
  *ix = signExtend21(key >> 42);
  *iy = signExtend21(key >> 21);
  *iz = signExtend21(key);
}

struct Int64Hash
{
  std::size_t operator()(int64_t value) const noexcept
  {
    uint64_t x = static_cast<uint64_t>(value);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return static_cast<std::size_t>(x);
  }
};

// Solve H * step = -g while zeroing every eigen-direction whose eigenvalue is
// below the threshold.  This is the degeneracy remapping of Zhang & Singh,
// "On Degeneracy of Optimization-based State Estimation Problems" (ICRA 2016):
// the unobservable direction keeps the odometry prediction instead of being
// driven by noise.
template <int N>
inline Eigen::Matrix<double, N, 1> solveTruncated(
    const Eigen::Matrix<double, N, N>& H,
    const Eigen::Matrix<double, N, 1>& g,
    double eigenvalue_thresh)
{
  Eigen::Matrix<double, N, 1> step = Eigen::Matrix<double, N, 1>::Zero();
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, N, N>> solver(H);
  if (solver.info() != Eigen::Success) {
    return step;
  }
  for (int i = 0; i < N; ++i) {
    const double lambda = solver.eigenvalues()(i);
    if (lambda < eigenvalue_thresh || lambda <= 0.0) {
      continue;
    }
    const Eigen::Matrix<double, N, 1> direction = solver.eigenvectors().col(i);
    step += (direction.dot(-g) / lambda) * direction;
  }
  return step;
}

// Fit a plane to a point patch.  lambda0 is the variance along the normal, so
// lambda0 / lambda1 is the planarity score (small for walls / ground, large
// for foliage, curbs and mixed corner voxels).
inline bool estimateSurfel(const std::vector<Eigen::Vector3f>& points,
                           int min_points,
                           float max_planarity_ratio,
                           SurfaceElement* out)
{
  if (out == nullptr || static_cast<int>(points.size()) < min_points) {
    return false;
  }

  Eigen::Vector3f mean = Eigen::Vector3f::Zero();
  for (const auto& p : points) {
    mean += p;
  }
  mean /= static_cast<float>(points.size());

  Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();
  for (const auto& p : points) {
    const Eigen::Vector3f d = p - mean;
    covariance.noalias() += d * d.transpose();
  }
  covariance /= static_cast<float>(points.size());

  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(covariance);
  if (solver.info() != Eigen::Success) {
    return false;
  }
  const Eigen::Vector3f eigenvalues = solver.eigenvalues();  // ascending
  if (!(eigenvalues(1) > 1e-8f)) {
    return false;  // collinear / duplicated points: normal is meaningless
  }
  const float planarity = eigenvalues(0) / eigenvalues(1);
  if (!(planarity <= max_planarity_ratio)) {
    return false;
  }

  out->centroid = mean;
  out->normal = solver.eigenvectors().col(0).normalized();
  out->count = static_cast<int>(points.size());
  out->valid = true;
  return true;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Tile based target map (8 m x 8 m XY tiles) + local surfel grid.
// ---------------------------------------------------------------------------
class LocalVoxelPlaneMap
{
public:
  static constexpr float kTileSizeM = 8.0f;
  static constexpr float kCoarseCellM = 1.0f;

  // Replace (or insert) one spatial tile.  The ROS node can stream / retire
  // tiles without rebuilding the whole map.
  void updateTile(int32_t tx, int32_t ty, const std::vector<Eigen::Vector3f>& points)
  {
    const int64_t key = tileKey(tx, ty);
    const auto it = tiles_.find(key);
    if (it != tiles_.end()) {
      total_points_ -= it->second.size();
      tiles_.erase(it);
    }
    if (points.empty()) {
      return;
    }
    tiles_.emplace(key, points);
    total_points_ += points.size();
  }

  void removeTile(int32_t tx, int32_t ty)
  {
    updateTile(tx, ty, std::vector<Eigen::Vector3f>());
  }

  void clear()
  {
    tiles_.clear();
    total_points_ = 0;
    local_grid_.clear();
    coarse_index_.clear();
  }

  // Single-cloud fallback: re-bin every point into its tile.
  void replaceAll(const std::vector<Eigen::Vector3f>& points)
  {
    clear();
    for (const auto& p : points) {
      tiles_[tileKey(tileIndex(p.x()), tileIndex(p.y()))].push_back(p);
    }
    total_points_ = points.size();
  }

  std::size_t tileCount() const noexcept { return tiles_.size(); }
  std::size_t totalPointCount() const noexcept { return total_points_; }

  static int32_t tileIndex(float value) noexcept
  {
    return static_cast<int32_t>(std::floor(static_cast<double>(value) / kTileSizeM));
  }

  static int64_t tileKey(int32_t tx, int32_t ty) noexcept
  {
    return (static_cast<int64_t>(static_cast<uint32_t>(tx)) << 32) |
           static_cast<int64_t>(static_cast<uint32_t>(ty));
  }

  // Build the local planar surfel grid around `center`.
  //
  // Points are cropped by the XY radius and by [z_min, z_max] (aerial roofs and
  // canopy are removed to match the UGV viewpoint), binned into `voxel_m`
  // cells and fitted with a 3x3 covariance.  Voxels with fewer than
  // `min_voxel_points` points pool their 3x3x3 neighbourhood; if the pooled
  // patch is still too sparse or not planar it is dropped.
  //
  // The returned reference is owned by this map and is replaced by the next
  // call (it is scratch storage reused by align() to avoid a large copy).
  const std::unordered_map<int64_t, SurfaceElement>& buildLocalPlaneGrid(
      const Eigen::Vector3f& center,
      float radius_m,
      float z_min,
      float z_max,
      float voxel_m,
      int min_voxel_points = 4,
      float max_planarity_ratio = 0.18f) const
  {
    local_grid_.clear();
    coarse_index_.clear();
    if (!(voxel_m > 1e-4f) || !(radius_m > 0.0f)) {
      return local_grid_;
    }
    voxel_size_m_ = voxel_m;

    const float inv_voxel = 1.0f / voxel_m;
    const float radius_sq = radius_m * radius_m;
    const int32_t tx0 = tileIndex(center.x() - radius_m);
    const int32_t tx1 = tileIndex(center.x() + radius_m);
    const int32_t ty0 = tileIndex(center.y() - radius_m);
    const int32_t ty1 = tileIndex(center.y() + radius_m);

    std::unordered_map<int64_t, std::vector<Eigen::Vector3f>, detail::Int64Hash> bins;
    bins.reserve(4096);

    for (int32_t tx = tx0; tx <= tx1; ++tx) {
      for (int32_t ty = ty0; ty <= ty1; ++ty) {
        const auto tile_it = tiles_.find(tileKey(tx, ty));
        if (tile_it == tiles_.end()) {
          continue;
        }
        for (const auto& p : tile_it->second) {
          if (p.z() < z_min || p.z() > z_max) {
            continue;
          }
          const float dx = p.x() - center.x();
          const float dy = p.y() - center.y();
          if (dx * dx + dy * dy > radius_sq) {
            continue;
          }
          const int64_t voxel_key = detail::makeVoxelKey(
              detail::voxelIndex(p.x(), inv_voxel),
              detail::voxelIndex(p.y(), inv_voxel),
              detail::voxelIndex(p.z(), inv_voxel));
          bins[voxel_key].push_back(p);
        }
      }
    }

    local_grid_.reserve(bins.size());
    std::vector<Eigen::Vector3f> pooled;
    pooled.reserve(256);

    for (const auto& entry : bins) {
      const std::vector<Eigen::Vector3f>* source = &entry.second;
      if (static_cast<int>(entry.second.size()) < min_voxel_points) {
        int32_t ix = 0;
        int32_t iy = 0;
        int32_t iz = 0;
        detail::decodeVoxelKey(entry.first, &ix, &iy, &iz);
        pooled.clear();
        for (int dx = -1; dx <= 1; ++dx) {
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
              const auto neighbour = bins.find(
                  detail::makeVoxelKey(ix + dx, iy + dy, iz + dz));
              if (neighbour != bins.end()) {
                pooled.insert(pooled.end(), neighbour->second.begin(),
                              neighbour->second.end());
              }
            }
          }
        }
        if (static_cast<int>(pooled.size()) < min_voxel_points) {
          continue;
        }
        source = &pooled;
      }

      SurfaceElement surfel;
      if (detail::estimateSurfel(*source, min_voxel_points, max_planarity_ratio,
                                 &surfel)) {
        local_grid_.emplace(entry.first, surfel);
      }
    }

    // Coarse 1 m index used only as a fallback when the fine 27-cell lookup
    // cannot reach the requested correspondence radius (coarse ICP stage).
    // Pointers into local_grid_ are stable: no insertion happens afterwards.
    coarse_index_.reserve(local_grid_.size() / 8 + 1);
    for (const auto& entry : local_grid_) {
      if (!entry.second.valid) {
        continue;
      }
      const int64_t coarse_key = detail::makeVoxelKey(
          detail::voxelIndex(entry.second.centroid.x(), 1.0f / kCoarseCellM),
          detail::voxelIndex(entry.second.centroid.y(), 1.0f / kCoarseCellM),
          detail::voxelIndex(entry.second.centroid.z(), 1.0f / kCoarseCellM));
      coarse_index_[coarse_key].push_back(&entry.second);
    }

    return local_grid_;
  }

  const std::unordered_map<int64_t, SurfaceElement>& localPlaneGrid() const noexcept
  {
    return local_grid_;
  }

  // Nearest valid surfel within `max_dist_m`.
  //
  // Fast path: the query voxel + its 26 neighbours (radius 1 cell).  If that
  // ring is empty and the requested radius is wider than two cells, a coarse
  // 1 m index is consulted so the coarse ICP stage can still associate points
  // that are up to ~1.2 m away (large initial offset / yaw error).
  bool findNearestSurfel(const Eigen::Vector3f& p,
                         float max_dist_m,
                         SurfaceElement* out) const
  {
    if (out == nullptr || local_grid_.empty() || !(max_dist_m > 0.0f)) {
      return false;
    }

    const float inv_fine = 1.0f / std::max(voxel_size_m_, 1e-6f);
    const int32_t ix = detail::voxelIndex(p.x(), inv_fine);
    const int32_t iy = detail::voxelIndex(p.y(), inv_fine);
    const int32_t iz = detail::voxelIndex(p.z(), inv_fine);

    float best_dist_sq = max_dist_m * max_dist_m;
    bool found = false;
    SurfaceElement best;

    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          const auto it = local_grid_.find(
              detail::makeVoxelKey(ix + dx, iy + dy, iz + dz));
          if (it == local_grid_.end()) {
            continue;
          }
          const float dist_sq = (it->second.centroid - p).squaredNorm();
          if (dist_sq <= best_dist_sq) {
            best_dist_sq = dist_sq;
            best = it->second;
            found = true;
          }
        }
      }
    }

    if (found) {
      *out = best;
      return true;
    }

    if (max_dist_m <= 2.0f * std::max(voxel_size_m_, 1e-6f)) {
      return false;
    }

    const int32_t cx = detail::voxelIndex(p.x(), 1.0f / kCoarseCellM);
    const int32_t cy = detail::voxelIndex(p.y(), 1.0f / kCoarseCellM);
    const int32_t cz = detail::voxelIndex(p.z(), 1.0f / kCoarseCellM);

    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          const auto it = coarse_index_.find(
              detail::makeVoxelKey(cx + dx, cy + dy, cz + dz));
          if (it == coarse_index_.end()) {
            continue;
          }
          for (const SurfaceElement* surfel : it->second) {
            if (surfel == nullptr || !surfel->valid) {
              continue;
            }
            const float dist_sq = (surfel->centroid - p).squaredNorm();
            if (dist_sq <= best_dist_sq) {
              best_dist_sq = dist_sq;
              best = *surfel;
              found = true;
            }
          }
        }
      }
    }

    if (found) {
      *out = best;
    }
    return found;
  }

private:
  std::unordered_map<int64_t, std::vector<Eigen::Vector3f>> tiles_;
  std::size_t total_points_ = 0;

  // Scratch used by buildLocalPlaneGrid()/findNearestSurfel().
  mutable float voxel_size_m_ = 0.25f;
  mutable std::unordered_map<int64_t, SurfaceElement> local_grid_;
  mutable std::unordered_map<int64_t, std::vector<const SurfaceElement*>,
                             detail::Int64Hash> coarse_index_;
};

// ---------------------------------------------------------------------------
// Robust 4-DoF cross-view ICP.
// ---------------------------------------------------------------------------
class CrossViewICP
{
public:
  explicit CrossViewICP(const LocalizerConfig& config = LocalizerConfig())
      : config_(config)
  {
  }

  void setConfig(const LocalizerConfig& config) { config_ = config; }
  const LocalizerConfig& config() const noexcept { return config_; }

  // Centroid downsample: one averaged point per `leaf_m` cell.
  static std::vector<Eigen::Vector3f> voxelDownsample(
      const std::vector<Eigen::Vector3f>& pts, float leaf_m)
  {
    if (pts.empty() || !(leaf_m > 1e-6f)) {
      return pts;
    }

    struct Accumulator
    {
      Eigen::Vector3f sum = Eigen::Vector3f::Zero();
      int count = 0;
    };

    const float inv_leaf = 1.0f / leaf_m;
    std::unordered_map<int64_t, Accumulator, detail::Int64Hash> accumulator;
    accumulator.reserve(pts.size());
    for (const auto& p : pts) {
      const int64_t key = detail::makeVoxelKey(
          detail::voxelIndex(p.x(), inv_leaf),
          detail::voxelIndex(p.y(), inv_leaf),
          detail::voxelIndex(p.z(), inv_leaf));
      Accumulator& acc = accumulator[key];
      acc.sum += p;
      ++acc.count;
    }

    std::vector<Eigen::Vector3f> out;
    out.reserve(accumulator.size());
    for (const auto& entry : accumulator) {
      out.push_back(entry.second.sum / static_cast<float>(entry.second.count));
    }
    return out;
  }

  // Align a base-frame scan against the local planar target map.
  RegistrationResult align(const std::vector<Eigen::Vector3f>& scan_base_pts,
                           const Eigen::Isometry3d& init_pose_map_base,
                           const LocalVoxelPlaneMap& target_map) const
  {
    RegistrationResult result;
    result.pose_map_base = init_pose_map_base;

    if (scan_base_pts.empty()) {
      result.reject_reason = "empty_scan";
      return result;
    }
    if (target_map.totalPointCount() == 0) {
      result.reject_reason = "empty_map";
      return result;
    }

    const std::vector<Eigen::Vector3f> scan =
        voxelDownsample(scan_base_pts, config_.scan_voxel_m);
    result.total_scan_points = static_cast<int>(scan.size());
    if (scan.size() < 10) {
      result.reject_reason = "too_few_scan_points";
      return result;
    }

    const Eigen::Vector3f center = init_pose_map_base.translation().cast<float>();
    const auto& grid = target_map.buildLocalPlaneGrid(
        center, config_.local_map_radius_m, config_.map_z_min_m,
        config_.map_z_max_m, config_.map_voxel_m, config_.min_voxel_points,
        config_.max_planarity_ratio);
    if (grid.empty()) {
      result.reject_reason = "empty_local_map";
      return result;
    }

    Eigen::Isometry3d pose = init_pose_map_base;
    const int max_iterations = std::max(1, config_.max_iterations);
    const int coarse_iterations = std::max(1, max_iterations / 3);

    double min_xy_eigenvalue = 0.0;
    Eigen::Matrix<double, 6, 1> last_step = Eigen::Matrix<double, 6, 1>::Zero();
    bool converged = false;
    int iterations = 0;

    for (int iter = 0; iter < max_iterations; ++iter) {
      const float correspondence_dist = (iter < coarse_iterations)
          ? config_.max_correspondence_dist_m
          : config_.fine_correspondence_dist_m;

      Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
      Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();

      const Eigen::Matrix3d R = pose.linear();
      const Eigen::Vector3d t = pose.translation();
      int correspondences = 0;

      for (const auto& p_base : scan) {
        const Eigen::Vector3d p_map = R * p_base.cast<double>() + t;
        SurfaceElement surfel;
        if (!target_map.findNearestSurfel(p_map.cast<float>(),
                                          correspondence_dist, &surfel) ||
            !surfel.valid) {
          continue;
        }

        const Eigen::Vector3d normal = surfel.normal.cast<double>();
        const Eigen::Vector3d residual_vec = p_map - surfel.centroid.cast<double>();
        const double residual = normal.dot(residual_vec);
        const double abs_residual = std::abs(residual);

        // Huber IRLS weight.
        double weight = 1.0;
        if (abs_residual > static_cast<double>(config_.huber_delta_m)) {
          weight = static_cast<double>(config_.huber_delta_m) / abs_residual;
        }

        // 6-DoF point-to-plane Jacobian, rotation about the sensor origin:
        //   p_map' = R' p_base + t' ≈ p_map + dt + omega x r_sensor
        //   n^T (omega x r_sensor) = (r_sensor x n)^T omega
        // The 4-DoF solver simply takes rows {x, y, z, yaw}.
        const Eigen::Vector3d r_sensor = p_map - t;
        Eigen::Matrix<double, 6, 1> J;
        J.head<3>() = normal;
        J.tail<3>() = r_sensor.cross(normal);

        H.noalias() += weight * J * J.transpose();
        g.noalias() += weight * residual * J;
        ++correspondences;
      }

      iterations = iter + 1;
      if (correspondences < 6) {
        if (result.reject_reason.empty()) {
          result.reject_reason = "insufficient_correspondences";
        }
        break;
      }

      const Eigen::Matrix2d H_xy = H.topLeftCorner<2, 2>();
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> xy_solver(H_xy);
      min_xy_eigenvalue = (xy_solver.info() == Eigen::Success)
          ? xy_solver.eigenvalues()(0)
          : 0.0;

      Eigen::Matrix<double, 6, 1> step = Eigen::Matrix<double, 6, 1>::Zero();

      if (config_.four_dof_only) {
        Eigen::Matrix4d H4;
        H4 << H(0, 0), H(0, 1), H(0, 2), H(0, 5),
              H(1, 0), H(1, 1), H(1, 2), H(1, 5),
              H(2, 0), H(2, 1), H(2, 2), H(2, 5),
              H(5, 0), H(5, 1), H(5, 2), H(5, 5);
        Eigen::Vector4d g4(g(0), g(1), g(2), g(5));

        // Weak prior pulling dz towards zero keeps the height anchored when the
        // local window has little vertical structure (e.g. a facade only).
        H4(2, 2) += kDzPriorWeight;
        H4.diagonal().array() += kTikhonov;

        const Eigen::Vector4d step4 = detail::solveTruncated<4>(
            H4, g4, static_cast<double>(config_.degeneracy_eigenvalue_thresh));
        step(0) = step4(0);
        step(1) = step4(1);
        step(2) = step4(2);
        step(5) = step4(3);
      } else {
        // Normalise the rotational block by a nominal lever arm so translational
        // and rotational eigenvalues share metre-like units before truncation.
        constexpr double kLeverArmM = 5.0;
        Eigen::Matrix<double, 6, 6> Hn = H;
        Hn.block<3, 3>(3, 3) /= (kLeverArmM * kLeverArmM);
        Eigen::Matrix<double, 6, 1> gn;
        gn.head<3>() = g.head<3>();
        gn.tail<3>() = g.tail<3>() / kLeverArmM;

        Hn(2, 2) += kDzPriorWeight;
        Hn.diagonal().array() += kTikhonov;

        const Eigen::Matrix<double, 6, 1> step_scaled = detail::solveTruncated<6>(
            Hn, gn, static_cast<double>(config_.degeneracy_eigenvalue_thresh));
        step = step_scaled;
        step.tail<3>() /= kLeverArmM;
      }

      if (!std::isfinite(step(0)) || !std::isfinite(step(1)) ||
          !std::isfinite(step(2)) || !std::isfinite(step(3)) ||
          !std::isfinite(step(4)) || !std::isfinite(step(5))) {
        result.reject_reason = "numerical_failure";
        break;
      }

      // Vertical jump clamp, translation sanity clamp and yaw sanity clamp.
      const double dz_limit = static_cast<double>(config_.max_z_correction_m);
      if (dz_limit > 0.0) {
        step(2) = std::clamp(step(2), -dz_limit, dz_limit);
      }

      const double trans_limit = static_cast<double>(config_.max_step_trans_m);
      const double trans_norm = step.head<3>().norm();
      if (trans_norm > trans_limit && trans_norm > 1e-12) {
        step.head<3>() *= trans_limit / trans_norm;
      }

      const double yaw_limit = static_cast<double>(config_.max_step_yaw_rad);
      if (config_.four_dof_only) {
        step(5) = std::clamp(step(5), -yaw_limit, yaw_limit);
      } else {
        const double rot_norm = step.tail<3>().norm();
        if (rot_norm > yaw_limit && rot_norm > 1e-12) {
          step.tail<3>() *= yaw_limit / rot_norm;
        }
      }

      Eigen::Matrix3d delta_rotation = Eigen::Matrix3d::Identity();
      if (config_.four_dof_only) {
        delta_rotation = Eigen::AngleAxisd(
            step(5), Eigen::Vector3d::UnitZ()).toRotationMatrix();
      } else {
        const Eigen::Vector3d omega = step.tail<3>();
        const double angle = omega.norm();
        if (angle > 1e-12) {
          delta_rotation =
              Eigen::AngleAxisd(angle, omega / angle).toRotationMatrix();
        }
      }
      pose.linear() = delta_rotation * pose.linear();
      pose.translation() += step.head<3>();

      last_step = step;

      const double rot_step = config_.four_dof_only
          ? std::abs(step(5))
          : step.tail<3>().norm();
      if (step.head<3>().norm() < config_.convergence_trans_m &&
          rot_step < config_.convergence_rot_rad) {
        converged = true;
        break;
      }
    }

    result.pose_map_base = pose;
    result.iterations = iterations;
    result.converged = converged;
    result.min_xy_eigenvalue = static_cast<float>(min_xy_eigenvalue);
    result.degenerate_xy = min_xy_eigenvalue <
        static_cast<double>(config_.degeneracy_eigenvalue_thresh);

    result.delta_xyz = pose.translation() - init_pose_map_base.translation();
    const Eigen::Matrix3d delta_rotation =
        pose.linear() * init_pose_map_base.linear().transpose();
    result.delta_yaw_rad = std::atan2(delta_rotation(1, 0), delta_rotation(0, 0));

    // Final quality evaluation on the downsampled scan with the fine radius.
    const Eigen::Matrix3d R = pose.linear();
    const Eigen::Vector3d t = pose.translation();
    int inliers = 0;
    double squared_error_sum = 0.0;
    for (const auto& p_base : scan) {
      const Eigen::Vector3d p_map = R * p_base.cast<double>() + t;
      SurfaceElement surfel;
      if (!target_map.findNearestSurfel(p_map.cast<float>(),
                                        config_.fine_correspondence_dist_m,
                                        &surfel) ||
          !surfel.valid) {
        continue;
      }
      const double residual = surfel.normal.cast<double>().dot(
          p_map - surfel.centroid.cast<double>());
      if (!std::isfinite(residual) ||
          std::abs(residual) > static_cast<double>(config_.fine_correspondence_dist_m)) {
        continue;
      }
      ++inliers;
      squared_error_sum += residual * residual;
    }

    result.inlier_count = inliers;
    result.inlier_ratio = scan.empty()
        ? 0.0f
        : static_cast<float>(inliers) / static_cast<float>(scan.size());
    result.inlier_rmse_m = inliers > 0
        ? static_cast<float>(std::sqrt(squared_error_sum /
                                       static_cast<double>(inliers)))
        : 999.0f;

    const double total_trans = result.delta_xyz.norm();
    const double total_yaw = std::abs(result.delta_yaw_rad);
    const double last_trans = last_step.head<3>().norm();
    const double last_yaw = config_.four_dof_only
        ? std::abs(last_step(5))
        : last_step.tail<3>().norm();

    if (inliers < config_.min_inlier_count) {
      result.reject_reason = "too_few_inliers";
    } else if (result.inlier_ratio < config_.min_inlier_ratio) {
      result.reject_reason = "low_inlier_ratio";
    } else if (result.inlier_rmse_m > config_.max_inlier_rmse_m) {
      result.reject_reason = "high_inlier_rmse";
    } else if (total_trans > config_.max_step_trans_m ||
               total_yaw > config_.max_step_yaw_rad) {
      result.reject_reason = "step_limit_exceeded";
    } else {
      result.accepted = true;
    }

    // Cooperative-mapping write-back gate: never write a keyframe from an
    // unconverged / still-moving / degenerate solution, and require a tighter
    // residual budget than plain acceptance.
    result.keyframe_writable = result.accepted && !result.degenerate_xy &&
        result.inlier_ratio >= config_.keyframe_min_inlier_ratio &&
        result.inlier_rmse_m <= config_.keyframe_max_rmse_m &&
        last_trans <= config_.max_gate_trans_m &&
        last_yaw <= config_.max_gate_yaw_rad;

    return result;
  }

private:
  static constexpr double kTikhonov = 1e-3;      //!< small Levenberg damping
  static constexpr double kDzPriorWeight = 2.0;  //!< weak vertical anchor

  LocalizerConfig config_;
};

}  // namespace callis_ugv_nav

#endif  // CALLIS_UGV_NAV__CROSS_VIEW_ICP_HPP_