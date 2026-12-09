// Standalone C++17 test for callis_ugv_nav::CrossViewICP.
//
// No gtest: plain main(), PASS/FAIL lines and a non-zero exit code on failure.
//
// Scenes are synthetic but metric-accurate:
//   1. Street intersection (corridor + perpendicular facade walls + ground),
//      exact recovery from dx=+0.65, dy=-0.50, dz=+0.10, dyaw=+0.18.
//   2. Straight corridor (two parallel X-axis walls + ground strip) with no
//      longitudinal constraint: X must stay at the odometry prediction while
//      Y / yaw are recovered and degeneracy is flagged.
//   3. LocalVoxelPlaneMap tile update / replace / remove consistency.
//   4. Empty map and severe outlier scan rejection.

#include "callis_ugv_nav/cross_view_icp.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace
{

int g_failures = 0;

void check(bool condition, const std::string& name, const std::string& detail = "")
{
  std::cout << (condition ? "[PASS] " : "[FAIL] ") << name;
  if (!detail.empty()) {
    std::cout << "  [" << detail << "]";
  }
  std::cout << std::endl;
  if (!condition) {
    ++g_failures;
  }
}

std::string num(double value, int precision = 4)
{
  std::ostringstream stream;
  stream << std::fixed << std::setprecision(precision) << value;
  return stream.str();
}

struct Scene
{
  std::vector<Eigen::Vector3f> points;
};

// Sample an axis-aligned rectangle given its origin and two edge vectors.
void addRect(Scene* scene,
             const Eigen::Vector3f& origin,
             const Eigen::Vector3f& u,
             const Eigen::Vector3f& v,
             float step)
{
  const int nu = std::max(1, static_cast<int>(std::lround(u.norm() / step)));
  const int nv = std::max(1, static_cast<int>(std::lround(v.norm() / step)));
  for (int i = 0; i <= nu; ++i) {
    for (int j = 0; j <= nv; ++j) {
      const float a = static_cast<float>(i) / static_cast<float>(nu);
      const float b = static_cast<float>(j) / static_cast<float>(nv);
      scene->points.push_back(origin + u * a + v * b);
    }
  }
}

// Four vertical facades (no roof: the UGV map is cropped below roof level).
void addBuilding(Scene* scene,
                 float x0,
                 float x1,
                 float y0,
                 float y1,
                 float height,
                 float step)
{
  addRect(scene, {x0, y0, 0.0f}, {x1 - x0, 0.0f, 0.0f}, {0.0f, 0.0f, height}, step);
  addRect(scene, {x0, y1, 0.0f}, {x1 - x0, 0.0f, 0.0f}, {0.0f, 0.0f, height}, step);
  addRect(scene, {x0, y0, 0.0f}, {0.0f, y1 - y0, 0.0f}, {0.0f, 0.0f, height}, step);
  addRect(scene, {x1, y0, 0.0f}, {0.0f, y1 - y0, 0.0f}, {0.0f, 0.0f, height}, step);
}

Eigen::Isometry3d makePose(double x, double y, double z, double yaw)
{
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.translation() = Eigen::Vector3d(x, y, z);
  pose.linear() =
      Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  return pose;
}

double yawOf(const Eigen::Matrix3d& rotation)
{
  return std::atan2(rotation(1, 0), rotation(0, 0));
}

// Simulated VLP-16 style scan: every world surface point within a cylinder of
// `radius_m` around the sensor, converted to the base frame, with range noise.
std::vector<Eigen::Vector3f> makeScan(const Scene& scene,
                                      const Eigen::Isometry3d& world_from_base,
                                      float radius_m,
                                      float noise_sigma,
                                      std::mt19937* rng)
{
  std::normal_distribution<float> noise(0.0f, noise_sigma);
  const Eigen::Isometry3d base_from_world = world_from_base.inverse();
  const Eigen::Vector3f center = world_from_base.translation().cast<float>();
  const float radius_sq = radius_m * radius_m;

  std::vector<Eigen::Vector3f> scan;
  for (const auto& p : scene.points) {
    const float dx = p.x() - center.x();
    const float dy = p.y() - center.y();
    if (dx * dx + dy * dy > radius_sq) {
      continue;
    }
    const Eigen::Vector3f noisy =
        p + Eigen::Vector3f(noise(*rng), noise(*rng), noise(*rng));
    scan.push_back((base_from_world * noisy.cast<double>()).cast<float>());
  }
  return scan;
}

void testExactRecovery()
{
  std::cout << "\n== Test 1: cross-view recovery from initial perturbation ==\n";

  // Street intersection: ground + four corner buildings.  Facades along Y give
  // X constraints, facades along X give Y constraints, ground gives Z.
  Scene scene;
  addRect(&scene, {-20.0f, -20.0f, 0.0f}, {40.0f, 0.0f, 0.0f},
          {0.0f, 40.0f, 0.0f}, 0.10f);
  addBuilding(&scene, 2.0f, 18.0f, 2.0f, 18.0f, 4.0f, 0.10f);
  addBuilding(&scene, -18.0f, -2.0f, 2.0f, 18.0f, 4.0f, 0.10f);
  addBuilding(&scene, 2.0f, 18.0f, -18.0f, -2.0f, 4.0f, 0.10f);
  addBuilding(&scene, -18.0f, -2.0f, -18.0f, -2.0f, 4.0f, 0.10f);

  const Eigen::Isometry3d truth = makePose(0.0, 0.0, 0.9, 0.0);
  std::mt19937 rng(20240501u);
  const std::vector<Eigen::Vector3f> scan =
      makeScan(scene, truth, 9.0f, 0.01f, &rng);
  std::cout << "  map points: " << scene.points.size()
            << "  scan points: " << scan.size() << "\n";

  callis_ugv_nav::LocalizerConfig config;
  config.local_map_radius_m = 16.0f;
  callis_ugv_nav::CrossViewICP icp(config);

  callis_ugv_nav::LocalVoxelPlaneMap map;
  map.replaceAll(scene.points);

  const Eigen::Isometry3d init = makePose(0.65, -0.50, 1.00, 0.18);
  const callis_ugv_nav::RegistrationResult result = icp.align(scan, init, map);

  const Eigen::Vector3d error =
      result.pose_map_base.translation() - truth.translation();
  const Eigen::Matrix3d delta_rotation =
      result.pose_map_base.linear() * truth.linear().transpose();
  const double yaw_error = yawOf(delta_rotation);
  const double xy_error = std::hypot(error.x(), error.y());

  std::cout << "  inliers: " << result.inlier_count
            << "  ratio: " << num(result.inlier_ratio, 3)
            << "  rmse: " << num(result.inlier_rmse_m)
            << "  iters: " << result.iterations
            << "  converged: " << (result.converged ? "yes" : "no") << "\n";
  std::cout << "  error xyz: " << num(error.x()) << " " << num(error.y()) << " "
            << num(error.z()) << "  yaw: " << num(yaw_error)
            << "  degenerate: " << (result.degenerate_xy ? "yes" : "no") << "\n";
  if (!result.reject_reason.empty()) {
    std::cout << "  reject_reason: " << result.reject_reason << "\n";
  }

  check(result.accepted, "recovered pose accepted",
        "reason=" + result.reject_reason);
  check(result.keyframe_writable, "recovered pose is keyframe writable");
  check(xy_error < 0.03, "XY error < 0.03 m", "xy=" + num(xy_error) + " m");
  check(std::abs(yaw_error) < 0.01, "yaw error < 0.01 rad",
        "yaw=" + num(yaw_error) + " rad");
}

void testCorridorDegeneracy()
{
  std::cout << "\n== Test 2: straight-corridor longitudinal degeneracy ==\n";

  // Two parallel X-axis walls and a ground strip.  The 0.6 m gap between the
  // ground edge and the facades keeps wall/ground voxels from mixing, so the
  // only X normal components come from numerical noise: Hxx -> 0.
  Scene scene;
  addRect(&scene, {-20.0f, -2.4f, 0.0f}, {40.0f, 0.0f, 0.0f},
          {0.0f, 4.8f, 0.0f}, 0.10f);
  addRect(&scene, {-20.0f, 3.0f, 0.0f}, {40.0f, 0.0f, 0.0f},
          {0.0f, 0.0f, 4.0f}, 0.10f);
  addRect(&scene, {-20.0f, -3.0f, 0.0f}, {40.0f, 0.0f, 0.0f},
          {0.0f, 0.0f, 4.0f}, 0.10f);

  const Eigen::Isometry3d truth = makePose(0.0, 0.0, 0.9, 0.0);
  std::mt19937 rng(987654u);
  const std::vector<Eigen::Vector3f> scan =
      makeScan(scene, truth, 9.0f, 0.01f, &rng);

  callis_ugv_nav::LocalizerConfig config;
  config.local_map_radius_m = 16.0f;
  callis_ugv_nav::CrossViewICP icp(config);

  callis_ugv_nav::LocalVoxelPlaneMap map;
  map.replaceAll(scene.points);

  const Eigen::Isometry3d init = makePose(0.65, -0.45, 0.95, 0.10);
  const callis_ugv_nav::RegistrationResult result = icp.align(scan, init, map);

  const Eigen::Vector3d error =
      result.pose_map_base.translation() - truth.translation();
  const Eigen::Matrix3d delta_rotation =
      result.pose_map_base.linear() * truth.linear().transpose();
  const double yaw_error = yawOf(delta_rotation);

  std::cout << "  inliers: " << result.inlier_count
            << "  ratio: " << num(result.inlier_ratio, 3)
            << "  rmse: " << num(result.inlier_rmse_m)
            << "  iters: " << result.iterations << "\n";
  std::cout << "  error xyz: " << num(error.x()) << " " << num(error.y()) << " "
            << num(error.z()) << "  yaw: " << num(yaw_error)
            << "  min_xy_eig: " << num(result.min_xy_eigenvalue, 3) << "\n";

  check(result.degenerate_xy, "longitudinal degeneracy detected",
        "min_xy_eig=" + num(result.min_xy_eigenvalue, 3));
  check(std::abs(error.y()) < 0.03, "lateral Y recovered < 0.03 m",
        "y=" + num(error.y()) + " m");
  check(std::abs(yaw_error) < 0.01, "yaw recovered < 0.01 rad",
        "yaw=" + num(yaw_error) + " rad");
  check(std::abs(error.x() - 0.65) < 0.10,
        "longitudinal X held at odometry prediction",
        "x=" + num(error.x()) + " m (init 0.65)");
  check(std::abs(error.x()) < 1.0, "longitudinal X did not explode",
        "|x|=" + num(std::abs(error.x())) + " m");
}

void testTileConsistency()
{
  std::cout << "\n== Test 3: LocalVoxelPlaneMap tile consistency ==\n";
  using callis_ugv_nav::LocalVoxelPlaneMap;

  LocalVoxelPlaneMap map;
  check(map.tileCount() == 0u && map.totalPointCount() == 0u, "starts empty");

  std::vector<Eigen::Vector3f> tile_a;
  for (int i = 0; i < 5; ++i) {
    tile_a.push_back({0.5f + 0.1f * static_cast<float>(i), 0.5f, 0.0f});
  }
  map.updateTile(0, 0, tile_a);
  check(map.tileCount() == 1u && map.totalPointCount() == tile_a.size(),
        "updateTile inserts a tile");

  std::vector<Eigen::Vector3f> tile_a2(3, Eigen::Vector3f(1.0f, 1.0f, 0.0f));
  map.updateTile(0, 0, tile_a2);
  check(map.tileCount() == 1u && map.totalPointCount() == 3u,
        "updateTile replaces the tile contents");

  map.updateTile(1, 0, std::vector<Eigen::Vector3f>{{9.0f, 0.5f, 0.0f}});
  check(map.tileCount() == 2u && map.totalPointCount() == 4u,
        "second tile is added");

  map.removeTile(0, 0);
  check(map.tileCount() == 1u && map.totalPointCount() == 1u,
        "removeTile drops the tile and its points");

  map.removeTile(42, -7);
  check(map.tileCount() == 1u, "removeTile on a missing key is a no-op");

  std::vector<Eigen::Vector3f> all;
  all.push_back({0.5f, 0.5f, 0.0f});    // tile (0, 0)
  all.push_back({9.0f, 0.5f, 0.0f});    // tile (1, 0)
  all.push_back({-0.5f, 0.5f, 0.0f});   // tile (-1, 0)
  all.push_back({0.5f, 9.0f, 0.0f});    // tile (0, 1)
  map.replaceAll(all);
  check(map.tileCount() == 4u && map.totalPointCount() == all.size(),
        "replaceAll rebuilds the tile set");

  check(LocalVoxelPlaneMap::tileIndex(8.0f) == 1 &&
            LocalVoxelPlaneMap::tileIndex(-0.1f) == -1,
        "tile index floors negative coordinates");

  // Dense planar patch for the surfel builder / nearest query.
  std::vector<Eigen::Vector3f> patch;
  for (int i = 0; i <= 20; ++i) {
    for (int j = 0; j <= 20; ++j) {
      patch.push_back({0.5f + 0.1f * static_cast<float>(i),
                       0.5f + 0.1f * static_cast<float>(j), 0.0f});
    }
  }
  map.updateTile(0, 0, patch);

  const auto& grid = map.buildLocalPlaneGrid(
      Eigen::Vector3f(1.0f, 1.0f, 0.0f), 5.0f, -1.0f, 1.0f, 0.25f);
  check(!grid.empty(), "buildLocalPlaneGrid produces surfels",
        "surfels=" + std::to_string(grid.size()));

  callis_ugv_nav::SurfaceElement surfel;
  const bool found = map.findNearestSurfel({1.0f, 1.0f, 0.0f}, 0.5f, &surfel);
  check(found && surfel.valid, "findNearestSurfel finds the ground patch");
  check(found && std::abs(surfel.normal.z()) > 0.9f,
        "ground surfel normal is vertical",
        found ? "nz=" + num(std::abs(surfel.normal.z()), 3) : "not found");

  map.clear();
  check(map.tileCount() == 0u && map.totalPointCount() == 0u, "clear empties the map");
  check(map.buildLocalPlaneGrid(Eigen::Vector3f(0.0f, 0.0f, 0.0f), 5.0f, -1.0f,
                                1.0f, 0.25f).empty(),
        "local grid is empty after clear");
}

void testRejection()
{
  std::cout << "\n== Test 4: rejection of empty / inconsistent inputs ==\n";

  Scene scene;
  addRect(&scene, {-10.0f, -10.0f, 0.0f}, {20.0f, 0.0f, 0.0f},
          {0.0f, 20.0f, 0.0f}, 0.10f);
  addBuilding(&scene, 2.0f, 9.0f, 2.0f, 9.0f, 4.0f, 0.10f);
  addBuilding(&scene, -9.0f, -2.0f, -9.0f, -2.0f, 4.0f, 0.10f);

  callis_ugv_nav::LocalizerConfig config;
  config.local_map_radius_m = 16.0f;
  callis_ugv_nav::CrossViewICP icp(config);

  const Eigen::Isometry3d truth = makePose(0.0, 0.0, 0.9, 0.0);
  std::mt19937 rng(42u);
  const std::vector<Eigen::Vector3f> good_scan =
      makeScan(scene, truth, 9.0f, 0.01f, &rng);

  // Empty target map.
  callis_ugv_nav::LocalVoxelPlaneMap empty_map;
  callis_ugv_nav::RegistrationResult result = icp.align(good_scan, truth, empty_map);
  check(!result.accepted && !result.keyframe_writable, "empty map is rejected");
  check(result.reject_reason == "empty_map", "empty map reject reason",
        result.reject_reason);

  // Empty scan.
  callis_ugv_nav::LocalVoxelPlaneMap map;
  map.replaceAll(scene.points);
  result = icp.align(std::vector<Eigen::Vector3f>(), truth, map);
  check(!result.accepted && !result.keyframe_writable, "empty scan is rejected",
        result.reject_reason);

  // Severe outlier scan: uniform random points do not lie on the map surfaces.
  std::uniform_real_distribution<float> lateral(-30.0f, 30.0f);
  std::uniform_real_distribution<float> height(-1.0f, 6.0f);
  std::vector<Eigen::Vector3f> outlier_scan;
  outlier_scan.reserve(6000);
  for (int i = 0; i < 6000; ++i) {
    outlier_scan.push_back({lateral(rng), lateral(rng), height(rng)});
  }
  result = icp.align(outlier_scan, truth, map);
  std::cout << "  outlier inliers: " << result.inlier_count
            << "  ratio: " << num(result.inlier_ratio, 3)
            << "  rmse: " << num(result.inlier_rmse_m)
            << "  reason: " << result.reject_reason << "\n";
  check(!result.accepted, "severe outlier scan is rejected",
        "reason=" + result.reject_reason);
  check(!result.keyframe_writable, "outlier scan is not keyframe writable");
}

}  // namespace

int main()
{
  std::cout << "Callis UGV cross-view ICP test (standalone C++17)\n";

  testExactRecovery();
  testCorridorDegeneracy();
  testTileConsistency();
  testRejection();

  std::cout << "\n==============================================\n";
  if (g_failures == 0) {
    std::cout << "RESULT: ALL CHECKS PASSED\n";
    return 0;
  }
  std::cout << "RESULT: " << g_failures << " CHECK(S) FAILED\n";
  return 1;
}