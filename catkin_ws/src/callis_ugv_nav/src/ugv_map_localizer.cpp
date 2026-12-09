// UGV map localizer: 4-DoF LiDAR-to-aerial-map registration for the Callis UGV.
//
// The node keeps a planar map->odom transform (zero roll/pitch) and refines it
// with the header-only CrossViewICP core.  Gazebo ground truth is consumed only
// by the passive ATE reporter; it never feeds back into the estimator.

#include <callis_ugv_nav/cross_view_icp.hpp>

#include <gazebo_msgs/ModelStates.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/TransformStamped.h>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/point_cloud2_iterator.h>
#include <std_msgs/Empty.h>
#include <std_msgs/String.h>
#include <tf2/exceptions.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace
{

constexpr double kPi = 3.14159265358979323846;

// ---------------------------------------------------------------------------
// Small geometry / string helpers.
// ---------------------------------------------------------------------------

double wrapAngle(double angle)
{
  angle = std::fmod(angle + kPi, 2.0 * kPi);
  if (angle < 0.0) {
    angle += 2.0 * kPi;
  }
  return angle - kPi;
}

double yawFromQuaternion(const geometry_msgs::Quaternion& q)
{
  const double norm = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  if (!(norm > 1e-12)) {
    return 0.0;
  }
  const double x = q.x / norm;
  const double y = q.y / norm;
  const double z = q.z / norm;
  const double w = q.w / norm;
  return std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
}

double yawOf(const Eigen::Isometry3d& transform)
{
  return std::atan2(transform.linear()(1, 0), transform.linear()(0, 0));
}

Eigen::Isometry3d planarFrom(double x, double y, double z, double yaw)
{
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.translation() = Eigen::Vector3d(x, y, z);
  transform.linear() =
      Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  return transform;
}

Eigen::Isometry3d planarize(const Eigen::Isometry3d& transform)
{
  return planarFrom(transform.translation().x(), transform.translation().y(),
                    transform.translation().z(), yawOf(transform));
}

Eigen::Isometry3d poseToIso(const geometry_msgs::Pose& pose)
{
  Eigen::Quaterniond q(pose.orientation.w, pose.orientation.x,
                       pose.orientation.y, pose.orientation.z);
  if (q.norm() < 1e-12) {
    q.setIdentity();
  } else {
    q.normalize();
  }

  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.translation() =
      Eigen::Vector3d(pose.position.x, pose.position.y, pose.position.z);
  transform.linear() = q.toRotationMatrix();
  return transform;
}

Eigen::Isometry3d transformToIso(const geometry_msgs::Transform& transform)
{
  Eigen::Quaterniond q(transform.rotation.w, transform.rotation.x,
                       transform.rotation.y, transform.rotation.z);
  if (q.norm() < 1e-12) {
    q.setIdentity();
  } else {
    q.normalize();
  }

  Eigen::Isometry3d iso = Eigen::Isometry3d::Identity();
  iso.translation() = Eigen::Vector3d(transform.translation.x,
                                      transform.translation.y,
                                      transform.translation.z);
  iso.linear() = q.toRotationMatrix();
  return iso;
}

std::string jsonEscape(const std::string& input)
{
  std::string output;
  output.reserve(input.size());
  for (const char c : input) {
    switch (c) {
      case '"':
        output += "\\\"";
        break;
      case '\\':
        output += "\\\\";
        break;
      case '\n':
        output += "\\n";
        break;
      case '\r':
        output += "\\r";
        break;
      case '\t':
        output += "\\t";
        break;
      default:
        output += c;
        break;
    }
  }
  return output;
}

struct TileInfo
{
  bool has_gen = false;
  long long gen = 0;
  bool has_tile = false;
  int32_t tx = 0;
  int32_t ty = 0;
};

bool parseInteger(const std::string& text, std::size_t pos, long long* value)
{
  if (value == nullptr || pos >= text.size()) {
    return false;
  }
  const char* begin = text.c_str() + pos;
  char* end = nullptr;
  errno = 0;
  const long long parsed = std::strtoll(begin, &end, 10);
  if (end == begin || errno == ERANGE) {
    return false;
  }
  *value = parsed;
  return true;
}

// Parses a frame id such as "callis_map#g=12,tx=-3,ty=4".
// Returns false when there is no generation suffix, in which case the caller
// treats the cloud as a complete replacement map.
bool parseTileInfo(const std::string& frame_id, TileInfo* info)
{
  if (info == nullptr) {
    return false;
  }
  *info = TileInfo();

  const std::string gen_tag = "#g=";
  const std::size_t gen_pos = frame_id.find(gen_tag);
  if (gen_pos == std::string::npos) {
    return false;
  }

  long long gen = 0;
  if (!parseInteger(frame_id, gen_pos + gen_tag.size(), &gen)) {
    return false;
  }
  info->has_gen = true;
  info->gen = gen;

  const std::size_t tx_pos =
      frame_id.find(",tx=", gen_pos + gen_tag.size());
  const std::size_t ty_pos =
      frame_id.find(",ty=", gen_pos + gen_tag.size());
  if (tx_pos == std::string::npos || ty_pos == std::string::npos) {
    return true;
  }

  long long tx = 0;
  long long ty = 0;
  if (!parseInteger(frame_id, tx_pos + 4, &tx) ||
      !parseInteger(frame_id, ty_pos + 4, &ty)) {
    return true;
  }

  const long long tx_min = std::numeric_limits<int32_t>::min();
  const long long tx_max = std::numeric_limits<int32_t>::max();
  if (tx < tx_min || tx > tx_max || ty < tx_min || ty > tx_max) {
    return true;
  }

  info->has_tile = true;
  info->tx = static_cast<int32_t>(tx);
  info->ty = static_cast<int32_t>(ty);
  return true;
}

// ---------------------------------------------------------------------------
// Node.
// ---------------------------------------------------------------------------

class UgvMapLocalizer
{
public:
  UgvMapLocalizer();
  void spin();

private:
  struct AccumFrame
  {
    Eigen::Isometry3d odom_pose = Eigen::Isometry3d::Identity();
    std::vector<Eigen::Vector3f> points;
  };

  void loadParameters();
  void mapCallback(const sensor_msgs::PointCloud2::ConstPtr& msg);
  void odomCallback(const nav_msgs::Odometry::ConstPtr& msg);
  void scanCallback(const sensor_msgs::PointCloud2::ConstPtr& msg);
  void uavPoseCallback(const geometry_msgs::PoseStamped::ConstPtr& msg);
  void modelStatesCallback(const gazebo_msgs::ModelStates::ConstPtr& msg);
  void registrationTimer(const ros::TimerEvent& event);
  void mapSyncTimer(const ros::TimerEvent& event);
  void statsTimer(const ros::TimerEvent& event);

  std::vector<Eigen::Vector3f> assembleAccumLocked() const;
  bool keyframeSpacingMetLocked(const Eigen::Isometry3d& map_base,
                                const ros::Time& stamp) const;
  void fillRegisteredCloudLocked(const Eigen::Isometry3d& map_base,
                                 sensor_msgs::PointCloud2* cloud) const;
  void fillPose(const Eigen::Isometry3d& map_base, const ros::Time& stamp,
                geometry_msgs::PoseStamped* pose) const;
  void fillTransform(const Eigen::Isometry3d& map_odom,
                     const ros::Time& stamp,
                     geometry_msgs::TransformStamped* transform) const;

  // Parameters.
  std::string world_frame_;
  std::string odom_frame_;
  std::string base_frame_;
  std::string lidar_topic_;
  std::string odom_topic_;
  std::string map_topic_;
  std::string map_sync_topic_;
  std::string uav_pose_topic_;
  std::string pose_topic_;
  std::string trajectory_topic_;
  std::string registered_cloud_topic_;
  std::string stats_topic_;
  std::string gazebo_model_;
  std::string model_states_topic_;

  double spawn_x_ = 0.0;
  double spawn_y_ = 0.0;
  double spawn_z_ = 0.05;
  double spawn_yaw_ = 0.0;
  double map_origin_x_ = 0.0;
  double map_origin_y_ = 0.0;
  double map_origin_z_ = 0.0;
  double init_perturb_x_ = 0.0;
  double init_perturb_y_ = 0.0;
  double init_perturb_yaw_ = 0.0;
  double reg_rate_hz_ = 5.0;
  int accum_frames_ = 3;
  double pose_blend_alpha_ = 0.65;
  double first_lock_alpha_ = 1.0;
  double keyframe_min_dist_m_ = 0.35;
  double keyframe_min_yaw_rad_ = 0.20;
  double keyframe_max_interval_s_ = 2.0;
  double keyframe_max_ang_vel_rad_s_ = 0.25;
  double keyframe_max_range_m_ = 12.0;
  double keyframe_half_fov_deg_ = 65.0;
  double scan_period_s_ = 1.0 / 6.0;
  int relock_after_rejects_ = 8;
  double uav_mask_radius_m_ = 0.90;
  double scan_min_range_m_ = 0.55;
  double scan_max_range_m_ = 22.0;

  callis_ugv_nav::LocalizerConfig config_;
  callis_ugv_nav::CrossViewICP icp_;

  // ROS interfaces.
  ros::NodeHandle nh_;
  ros::NodeHandle pnh_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  tf2_ros::TransformBroadcaster tf_broadcaster_;

  ros::Publisher pose_pub_;
  ros::Publisher trajectory_pub_;
  ros::Publisher registered_cloud_pub_;
  ros::Publisher stats_pub_;
  ros::Publisher map_sync_pub_;

  ros::Subscriber map_sub_;
  ros::Subscriber odom_sub_;
  ros::Subscriber scan_sub_;
  ros::Subscriber uav_sub_;
  ros::Subscriber model_states_sub_;

  ros::Timer registration_timer_;
  ros::Timer map_sync_timer_;
  ros::Timer stats_timer_;

  // Shared state, guarded by mutex_.
  mutable std::mutex mutex_;
  callis_ugv_nav::LocalVoxelPlaneMap target_map_;
  std::deque<AccumFrame> accum_;
  std::vector<Eigen::Vector3f> last_clean_points_;
  ros::Time last_clean_stamp_;

  Eigen::Isometry3d T_map_odom_ = Eigen::Isometry3d::Identity();
  bool initialized_ = false;
  bool locked_ = false;
  std::uint64_t consecutive_rejects_ = 0;
  std::uint64_t relock_count_ = 0;

  nav_msgs::Odometry latest_odom_;
  Eigen::Isometry3d latest_odom_pose_ = Eigen::Isometry3d::Identity();
  double latest_vx_ = 0.0;
  double latest_wz_ = 0.0;
  ros::Time last_tf_stamp_;

  nav_msgs::Path trajectory_;
  Eigen::Vector2d last_traj_xy_ = Eigen::Vector2d::Zero();
  bool has_traj_ = false;

  bool has_keyframe_ = false;
  ros::Time last_kf_stamp_;
  Eigen::Vector2d last_kf_xy_ = Eigen::Vector2d::Zero();
  double last_kf_yaw_ = 0.0;

  std::int64_t current_gen_ = -1;
  bool has_gen_ = false;

  Eigen::Vector3d map_origin_ = Eigen::Vector3d::Zero();

  bool has_uav_ = false;
  Eigen::Vector3d uav_pos_map_ = Eigen::Vector3d::Zero();
  ros::Time uav_stamp_;

  // Registration / map-sync statistics.
  std::uint64_t reg_attempts_ = 0;
  std::uint64_t reg_accepted_ = 0;
  std::uint64_t reg_rejected_ = 0;
  std::uint64_t reg_degenerate_ = 0;
  std::uint64_t keyframes_published_ = 0;
  float last_inlier_ratio_ = 0.0f;
  float last_rmse_m_ = 999.0f;
  float last_min_xy_eig_ = 0.0f;
  std::string last_reject_reason_;

  // Passive ground-truth ATE tracker (total + post-lock).
  double err_xy_m_ = 0.0;
  double err_z_m_ = 0.0;
  double err_yaw_deg_ = 0.0;
  double xy_sq_sum_ = 0.0;
  double xy_rmse_m_ = 0.0;
  double max_err_xy_m_ = 0.0;
  std::uint64_t gt_samples_ = 0;
  double locked_xy_sq_sum_ = 0.0;
  double locked_xy_rmse_m_ = 0.0;
  double locked_max_err_xy_m_ = 0.0;
  std::uint64_t locked_gt_samples_ = 0;
};

UgvMapLocalizer::UgvMapLocalizer()
  : pnh_("~"),
    tf_buffer_(ros::Duration(10.0)),
    tf_listener_(tf_buffer_)
{
  loadParameters();
  icp_.setConfig(config_);
  map_origin_ = Eigen::Vector3d(map_origin_x_, map_origin_y_, map_origin_z_);

  pose_pub_ = nh_.advertise<geometry_msgs::PoseStamped>(pose_topic_, 10);
  trajectory_pub_ = nh_.advertise<nav_msgs::Path>(trajectory_topic_, 2);
  registered_cloud_pub_ =
      nh_.advertise<sensor_msgs::PointCloud2>(registered_cloud_topic_, 2);
  stats_pub_ = nh_.advertise<std_msgs::String>(stats_topic_, 2);
  map_sync_pub_ = nh_.advertise<std_msgs::Empty>(map_sync_topic_, 1);

  map_sub_ = nh_.subscribe(map_topic_, 128,
                           &UgvMapLocalizer::mapCallback, this);
  odom_sub_ = nh_.subscribe(odom_topic_, 50,
                            &UgvMapLocalizer::odomCallback, this);
  scan_sub_ = nh_.subscribe(lidar_topic_, 5,
                            &UgvMapLocalizer::scanCallback, this);
  uav_sub_ = nh_.subscribe(uav_pose_topic_, 5,
                           &UgvMapLocalizer::uavPoseCallback, this);
  model_states_sub_ = nh_.subscribe(
      model_states_topic_, 10, &UgvMapLocalizer::modelStatesCallback, this);

  const double registration_period = 1.0 / std::max(0.1, reg_rate_hz_);
  registration_timer_ = nh_.createTimer(
      ros::Duration(registration_period),
      &UgvMapLocalizer::registrationTimer, this);
  map_sync_timer_ = nh_.createTimer(
      ros::Duration(2.0), &UgvMapLocalizer::mapSyncTimer, this);
  stats_timer_ = nh_.createTimer(
      ros::Duration(0.5), &UgvMapLocalizer::statsTimer, this);

  ROS_INFO_STREAM("ugv_map_localizer ready: world=" << world_frame_
                  << " odom=" << odom_frame_ << " base=" << base_frame_);
}

void UgvMapLocalizer::loadParameters()
{
  pnh_.param<std::string>("world_frame", world_frame_, "callis_map");
  pnh_.param<std::string>("odom_frame", odom_frame_, "odom");
  pnh_.param<std::string>("base_frame", base_frame_, "base_link");

  pnh_.param<std::string>("lidar_topic", lidar_topic_, "/velodyne_points");
  pnh_.param<std::string>("odom_topic", odom_topic_, "/odometry/filtered");
  pnh_.param<std::string>("map_topic", map_topic_,
                          "/callis/live/semantic_map_viz");
  pnh_.param<std::string>("map_sync_topic", map_sync_topic_,
                          "/callis/live/semantic_map_viz/sync_request");
  pnh_.param<std::string>("uav_pose_topic", uav_pose_topic_,
                          "/callis/live/uav_pose");
  pnh_.param<std::string>("pose_topic", pose_topic_, "/callis/ugv/pose");
  pnh_.param<std::string>("trajectory_topic", trajectory_topic_,
                          "/callis/ugv/trajectory");
  pnh_.param<std::string>("registered_cloud_topic", registered_cloud_topic_,
                          "/callis/ugv/registered_cloud");
  pnh_.param<std::string>("stats_topic", stats_topic_,
                          "/callis/ugv/localization_stats");
  pnh_.param<std::string>("gazebo_model", gazebo_model_, "husky");
  pnh_.param<std::string>("model_states_topic", model_states_topic_,
                          "/gazebo/model_states");

  pnh_.param("spawn_x", spawn_x_, 0.0);
  pnh_.param("spawn_y", spawn_y_, 0.0);
  pnh_.param("spawn_z", spawn_z_, 0.05);
  pnh_.param("spawn_yaw", spawn_yaw_, 0.0);
  pnh_.param("map_origin_x", map_origin_x_, 0.0);
  pnh_.param("map_origin_y", map_origin_y_, 0.0);
  pnh_.param("map_origin_z", map_origin_z_, 0.0);
  pnh_.param("init_perturb_x", init_perturb_x_, 0.0);
  pnh_.param("init_perturb_y", init_perturb_y_, 0.0);
  pnh_.param("init_perturb_yaw", init_perturb_yaw_, 0.0);

  pnh_.param("reg_rate_hz", reg_rate_hz_, 5.0);
  pnh_.param("accum_frames", accum_frames_, 3);
  pnh_.param("pose_blend_alpha", pose_blend_alpha_, 0.65);
  pnh_.param("first_lock_alpha", first_lock_alpha_, 1.0);
  pnh_.param("keyframe_min_dist_m", keyframe_min_dist_m_, 0.35);
  pnh_.param("keyframe_min_yaw_rad", keyframe_min_yaw_rad_, 0.20);
  pnh_.param("keyframe_max_interval_s", keyframe_max_interval_s_, 2.0);
  pnh_.param("keyframe_max_ang_vel_rad_s", keyframe_max_ang_vel_rad_s_, 0.25);
  pnh_.param("keyframe_max_range_m", keyframe_max_range_m_, 12.0);
  pnh_.param("keyframe_half_fov_deg", keyframe_half_fov_deg_, 65.0);
  pnh_.param("scan_period_s", scan_period_s_, 1.0 / 6.0);
  pnh_.param("relock_after_rejects", relock_after_rejects_, 8);
  pnh_.param("uav_mask_radius_m", uav_mask_radius_m_, 0.90);
  pnh_.param("scan_min_range_m", scan_min_range_m_, 0.55);
  pnh_.param("scan_max_range_m", scan_max_range_m_, 22.0);

  // Balanced default writeback gates for anti-ghosting cooperative mapping.
  config_.keyframe_min_inlier_ratio = 0.62f;
  config_.keyframe_max_rmse_m = 0.095f;

  pnh_.param("map_voxel_m", config_.map_voxel_m, config_.map_voxel_m);
  pnh_.param("scan_voxel_m", config_.scan_voxel_m, config_.scan_voxel_m);
  pnh_.param("local_map_radius_m", config_.local_map_radius_m,
             config_.local_map_radius_m);
  pnh_.param("map_z_min_m", config_.map_z_min_m, config_.map_z_min_m);
  pnh_.param("map_z_max_m", config_.map_z_max_m, config_.map_z_max_m);
  pnh_.param("max_correspondence_dist_m",
             config_.max_correspondence_dist_m,
             config_.max_correspondence_dist_m);
  pnh_.param("fine_correspondence_dist_m",
             config_.fine_correspondence_dist_m,
             config_.fine_correspondence_dist_m);
  pnh_.param("min_inlier_ratio", config_.min_inlier_ratio,
             config_.min_inlier_ratio);
  pnh_.param("min_inlier_count", config_.min_inlier_count,
             config_.min_inlier_count);
  pnh_.param("max_inlier_rmse_m", config_.max_inlier_rmse_m,
             config_.max_inlier_rmse_m);
  pnh_.param("degeneracy_eigenvalue_thresh",
             config_.degeneracy_eigenvalue_thresh,
             config_.degeneracy_eigenvalue_thresh);
  pnh_.param("keyframe_min_inlier_ratio",
             config_.keyframe_min_inlier_ratio,
             config_.keyframe_min_inlier_ratio);
  pnh_.param("keyframe_max_rmse_m", config_.keyframe_max_rmse_m,
             config_.keyframe_max_rmse_m);

  accum_frames_ = std::max(1, accum_frames_);
  reg_rate_hz_ = std::max(0.1, reg_rate_hz_);
  relock_after_rejects_ = std::max(1, relock_after_rejects_);
}

void UgvMapLocalizer::mapCallback(
    const sensor_msgs::PointCloud2::ConstPtr& msg)
{
  TileInfo tile;
  const bool has_generation = parseTileInfo(msg->header.frame_id, &tile);
  const bool is_empty =
      (msg->width == 0 || msg->height == 0 || msg->data.empty());

  std::vector<Eigen::Vector3f> points;
  if (!is_empty) {
    bool has_x = false;
    bool has_y = false;
    bool has_z = false;
    for (const auto& field : msg->fields) {
      if (field.name == "x") {
        has_x = true;
      } else if (field.name == "y") {
        has_y = true;
      } else if (field.name == "z") {
        has_z = true;
      }
    }
    if (!has_x || !has_y || !has_z) {
      ROS_WARN_THROTTLE(5.0, "ugv_map_localizer: map cloud is missing x/y/z");
      return;
    }

    const float z_min = config_.map_z_min_m - 0.5f;
    const float z_max = config_.map_z_max_m + 0.5f;

    points.reserve(static_cast<std::size_t>(msg->width) *
                   static_cast<std::size_t>(msg->height));

    sensor_msgs::PointCloud2ConstIterator<float> iter_x(*msg, "x");
    sensor_msgs::PointCloud2ConstIterator<float> iter_y(*msg, "y");
    sensor_msgs::PointCloud2ConstIterator<float> iter_z(*msg, "z");
    for (; iter_x != iter_x.end(); ++iter_x, ++iter_y, ++iter_z) {
      const float x = *iter_x;
      const float y = *iter_y;
      const float z = *iter_z;
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        continue;
      }
      if (z < z_min || z > z_max) {
        continue;
      }
      points.emplace_back(x, y, z);
    }
  } else if (!has_generation || !tile.has_tile) {
    return;
  }

  std::lock_guard<std::mutex> lock(mutex_);

  if (!has_generation) {
    target_map_.replaceAll(points);
    has_gen_ = false;
    current_gen_ = -1;
    return;
  }

  if (!has_gen_ || tile.gen != current_gen_) {
    target_map_.clear();
    has_gen_ = true;
    current_gen_ = tile.gen;
  }

  if (tile.has_tile) {
    // updateTile() also removes the tile when `points` is empty.
    target_map_.updateTile(tile.tx, tile.ty, points);
  } else {
    target_map_.replaceAll(points);
  }
}

void UgvMapLocalizer::odomCallback(const nav_msgs::Odometry::ConstPtr& msg)
{
  const Eigen::Isometry3d odom_base = poseToIso(msg->pose.pose);
  const double odom_yaw = yawOf(odom_base);

  geometry_msgs::TransformStamped transform_msg;
  geometry_msgs::PoseStamped pose_msg;
  nav_msgs::Path path_msg;
  bool send_transform = false;
  bool publish_path = false;

  {
    std::lock_guard<std::mutex> lock(mutex_);

    if (!initialized_) {
      const double target_x = spawn_x_ - map_origin_x_ + init_perturb_x_;
      const double target_y = spawn_y_ - map_origin_y_ + init_perturb_y_;
      const double target_z = spawn_z_ - map_origin_z_;
      const double target_yaw = spawn_yaw_ + init_perturb_yaw_;

      // Planar T_map_odom such that T_map_odom * T_odom_base reproduces the
      // (perturbed) spawn pose.  Only yaw is kept from the odometry rotation.
      T_map_odom_.linear() = Eigen::AngleAxisd(
          target_yaw - odom_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
      T_map_odom_.translation() =
          Eigen::Vector3d(target_x, target_y, target_z) -
          T_map_odom_.linear() * odom_base.translation();
      initialized_ = true;
    }

    latest_odom_ = *msg;
    latest_odom_pose_ = odom_base;
    latest_vx_ = msg->twist.twist.linear.x;
    latest_wz_ = msg->twist.twist.angular.z;

    const Eigen::Isometry3d map_base = T_map_odom_ * odom_base;

    if (msg->header.stamp > last_tf_stamp_) {
      last_tf_stamp_ = msg->header.stamp;
      fillTransform(T_map_odom_, msg->header.stamp, &transform_msg);
      send_transform = true;
    }

    fillPose(map_base, msg->header.stamp, &pose_msg);
    pose_pub_.publish(pose_msg);

    const Eigen::Vector2d xy = map_base.translation().head<2>();
    if (!has_traj_ || (xy - last_traj_xy_).norm() >= 0.15) {
      trajectory_.header.stamp = msg->header.stamp;
      trajectory_.header.frame_id = world_frame_;
      trajectory_.poses.push_back(pose_msg);
      last_traj_xy_ = xy;
      has_traj_ = true;
      path_msg = trajectory_;
      publish_path = true;
    }
  }

  if (send_transform) {
    tf_broadcaster_.sendTransform(transform_msg);
  }
  if (publish_path) {
    trajectory_pub_.publish(path_msg);
  }
}

void UgvMapLocalizer::scanCallback(
    const sensor_msgs::PointCloud2::ConstPtr& msg)
{
  if (msg->width == 0 || msg->height == 0 || msg->data.empty()) {
    return;
  }

  const std::string source_frame =
      msg->header.frame_id.empty() ? base_frame_ : msg->header.frame_id;
  Eigen::Isometry3d base_source = Eigen::Isometry3d::Identity();
  if (source_frame != base_frame_) {
    geometry_msgs::TransformStamped tf_msg;
    try {
      tf_msg = tf_buffer_.lookupTransform(
          base_frame_, source_frame, ros::Time(0), ros::Duration(0.1));
    } catch (const tf2::TransformException& ex) {
      ROS_WARN_THROTTLE(2.0, "ugv_map_localizer: scan TF %s -> %s failed: %s",
                        source_frame.c_str(), base_frame_.c_str(), ex.what());
      return;
    }
    base_source = transformToIso(tf_msg.transform);
  }

  const Eigen::Matrix3f rotation = base_source.linear().cast<float>();
  const Eigen::Vector3f translation = base_source.translation().cast<float>();

  // The UAV is a dynamic obstacle for the UGV scan.  Its pose is expressed in
  // the map frame, so move it into the current base frame before masking.
  Eigen::Vector3f uav_base = Eigen::Vector3f::Zero();
  bool use_uav_mask = false;
  double scan_vx = 0.0;
  double scan_wz = 0.0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    scan_vx = latest_vx_;
    scan_wz = latest_wz_;
    if (initialized_ && has_uav_ && !uav_stamp_.isZero()) {
      const ros::Time now = ros::Time::now();
      if (now >= uav_stamp_ && (now - uav_stamp_).toSec() < 2.0) {
        const Eigen::Isometry3d map_base = T_map_odom_ * latest_odom_pose_;
        uav_base = (map_base.inverse() * uav_pos_map_).cast<float>();
        use_uav_mask = true;
      }
    }
  }

  const float min_range = static_cast<float>(scan_min_range_m_);
  const float max_range = static_cast<float>(scan_max_range_m_);
  const float min_range_sq = min_range * min_range;
  const float max_range_sq = max_range * max_range;
  const float uav_radius_sq = static_cast<float>(
      uav_mask_radius_m_ * uav_mask_radius_m_);

  std::vector<Eigen::Vector3f> filtered;
  filtered.reserve(static_cast<std::size_t>(msg->width) *
                   static_cast<std::size_t>(msg->height));

  sensor_msgs::PointCloud2ConstIterator<float> iter_x(*msg, "x");
  sensor_msgs::PointCloud2ConstIterator<float> iter_y(*msg, "y");
  sensor_msgs::PointCloud2ConstIterator<float> iter_z(*msg, "z");
  for (; iter_x != iter_x.end(); ++iter_x, ++iter_y, ++iter_z) {
    const float x = *iter_x;
    const float y = *iter_y;
    const float z = *iter_z;
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
      continue;
    }

    Eigen::Vector3f point =
        rotation * Eigen::Vector3f(x, y, z) + translation;

    // Lightweight constant-velocity single-scan motion deskew to scan end.
    if (scan_period_s_ > 0.0 &&
        (std::abs(scan_wz) > 0.03 || std::abs(scan_vx) > 0.05)) {
      const double az = std::atan2(static_cast<double>(y), static_cast<double>(x));
      const double frac = (az + kPi) / (2.0 * kPi);  // [0, 1] across sweep
      const double dt = (frac - 1.0) * scan_period_s_;
      const float dtheta = static_cast<float>(scan_wz * dt);
      const float c = std::cos(dtheta);
      const float s = std::sin(dtheta);
      const float px = point.x();
      const float py = point.y();
      point.x() = c * px - s * py + static_cast<float>(scan_vx * dt);
      point.y() = s * px + c * py;
    }

    // Husky self box.
    if (point.x() >= -0.65f && point.x() <= 0.65f &&
        point.y() >= -0.45f && point.y() <= 0.45f &&
        point.z() >= -0.20f && point.z() <= 1.05f) {
      continue;
    }

    const float range_sq = point.squaredNorm();
    if (range_sq < min_range_sq || range_sq > max_range_sq) {
      continue;
    }

    if (use_uav_mask &&
        (point - uav_base).squaredNorm() < uav_radius_sq) {
      continue;
    }

    filtered.push_back(point);
  }

  if (filtered.empty()) {
    return;
  }

  std::lock_guard<std::mutex> lock(mutex_);
  if (!initialized_) {
    return;
  }

  AccumFrame frame;
  frame.odom_pose = latest_odom_pose_;
  frame.points = filtered;
  accum_.push_back(std::move(frame));
  while (accum_.size() > static_cast<std::size_t>(accum_frames_)) {
    accum_.pop_front();
  }

  last_clean_points_ = filtered;
  last_clean_stamp_ = msg->header.stamp;
}

void UgvMapLocalizer::uavPoseCallback(
    const geometry_msgs::PoseStamped::ConstPtr& msg)
{
  std::lock_guard<std::mutex> lock(mutex_);
  uav_pos_map_ = Eigen::Vector3d(msg->pose.position.x,
                                 msg->pose.position.y,
                                 msg->pose.position.z);
  uav_stamp_ = msg->header.stamp.isZero() ? ros::Time::now()
                                          : msg->header.stamp;
  has_uav_ = true;
}

void UgvMapLocalizer::modelStatesCallback(
    const gazebo_msgs::ModelStates::ConstPtr& msg)
{
  int model_index = -1;
  const std::size_t count = std::min(msg->name.size(), msg->pose.size());
  for (std::size_t i = 0; i < count; ++i) {
    if (msg->name[i] == gazebo_model_) {
      model_index = static_cast<int>(i);
      break;
    }
  }
  if (model_index < 0) {
    return;
  }

  const geometry_msgs::Pose& gt_pose =
      msg->pose[static_cast<std::size_t>(model_index)];
  const Eigen::Vector3d gt_world(gt_pose.position.x,
                                 gt_pose.position.y,
                                 gt_pose.position.z);
  const double gt_yaw = yawFromQuaternion(gt_pose.orientation);

  std::lock_guard<std::mutex> lock(mutex_);
  if (!initialized_) {
    return;
  }

  const Eigen::Vector3d gt_map = gt_world - map_origin_;
  const Eigen::Isometry3d map_base = T_map_odom_ * latest_odom_pose_;
  const Eigen::Vector3d estimate = map_base.translation();

  err_xy_m_ = std::hypot(estimate.x() - gt_map.x(),
                         estimate.y() - gt_map.y());
  err_z_m_ = estimate.z() - gt_map.z();
  err_yaw_deg_ = wrapAngle(yawOf(map_base) - gt_yaw) * 180.0 / kPi;

  ++gt_samples_;
  xy_sq_sum_ += err_xy_m_ * err_xy_m_;
  xy_rmse_m_ = std::sqrt(xy_sq_sum_ / static_cast<double>(gt_samples_));
  max_err_xy_m_ = std::max(max_err_xy_m_, err_xy_m_);
  if (locked_) {
    ++locked_gt_samples_;
    locked_xy_sq_sum_ += err_xy_m_ * err_xy_m_;
    locked_xy_rmse_m_ =
        std::sqrt(locked_xy_sq_sum_ / static_cast<double>(locked_gt_samples_));
    locked_max_err_xy_m_ = std::max(locked_max_err_xy_m_, err_xy_m_);
  }
}

std::vector<Eigen::Vector3f> UgvMapLocalizer::assembleAccumLocked() const
{
  std::vector<Eigen::Vector3f> assembled;
  if (accum_.empty()) {
    return assembled;
  }

  // During turns, use only the latest single scan to avoid angular skew
  // across multi-frame accumulation.
  if (std::abs(latest_wz_) > 0.25) {
    return accum_.back().points;
  }

  std::size_t total = 0;
  for (const auto& frame : accum_) {
    total += frame.points.size();
  }
  assembled.reserve(total);

  const Eigen::Isometry3d ref_inv = accum_.back().odom_pose.inverse();
  for (const auto& frame : accum_) {
    const Eigen::Isometry3d ref_from_frame = ref_inv * frame.odom_pose;
    const Eigen::Matrix3f rotation = ref_from_frame.linear().cast<float>();
    const Eigen::Vector3f translation =
        ref_from_frame.translation().cast<float>();
    for (const auto& point : frame.points) {
      assembled.push_back(rotation * point + translation);
    }
  }
  return assembled;
}

bool UgvMapLocalizer::keyframeSpacingMetLocked(
    const Eigen::Isometry3d& map_base, const ros::Time& stamp) const
{
  if (!has_keyframe_) {
    return true;
  }
  if (stamp < last_kf_stamp_) {
    return false;
  }

  const double distance =
      (map_base.translation().head<2>() - last_kf_xy_).norm();
  const double yaw_delta =
      std::abs(wrapAngle(yawOf(map_base) - last_kf_yaw_));
  const double elapsed = (stamp - last_kf_stamp_).toSec();

  return distance >= keyframe_min_dist_m_ ||
         yaw_delta >= keyframe_min_yaw_rad_ ||
         elapsed >= keyframe_max_interval_s_;
}

void UgvMapLocalizer::registrationTimer(const ros::TimerEvent& event)
{
  (void)event;

  sensor_msgs::PointCloud2 registered_cloud;
  bool publish_registered = false;

  {
    std::lock_guard<std::mutex> lock(mutex_);

    if (!initialized_ || accum_.empty() ||
        target_map_.totalPointCount() < 200u) {
      return;
    }

    const std::vector<Eigen::Vector3f> accumulated = assembleAccumLocked();
    if (accumulated.empty()) {
      return;
    }

    const Eigen::Isometry3d scan_odom = accum_.back().odom_pose;
    const Eigen::Isometry3d prediction = T_map_odom_ * scan_odom;
    const callis_ugv_nav::RegistrationResult result =
        icp_.align(accumulated, prediction, target_map_);

    ++reg_attempts_;
    last_inlier_ratio_ = result.inlier_ratio;
    last_rmse_m_ = result.inlier_rmse_m;
    last_min_xy_eig_ = result.min_xy_eigenvalue;
    last_reject_reason_ = result.reject_reason;
    if (result.degenerate_xy) {
      ++reg_degenerate_;
    }

    if (!result.accepted) {
      ++reg_rejected_;
      ++consecutive_rejects_;
      if (locked_ &&
          consecutive_rejects_ >=
              static_cast<std::uint64_t>(relock_after_rejects_)) {
        locked_ = false;
        ++relock_count_;
        ROS_WARN_THROTTLE(
            2.0,
            "ugv_map_localizer: tracking lost after %llu consecutive ICP "
            "rejects (last reason: %s); entering relock mode",
            static_cast<unsigned long long>(consecutive_rejects_),
            last_reject_reason_.c_str());
      }
      return;
    }
    ++reg_accepted_;
    consecutive_rejects_ = 0;

    const Eigen::Isometry3d target_map_base = planarize(result.pose_map_base);
    const Eigen::Isometry3d odom_base_planar = planarize(scan_odom);
    const Eigen::Isometry3d target_map_odom =
        target_map_base * odom_base_planar.inverse();

    const double alpha = std::clamp(
        locked_ ? pose_blend_alpha_ : first_lock_alpha_, 0.0, 1.0);
    const Eigen::Vector3d old_translation = T_map_odom_.translation();
    const Eigen::Vector3d measured_translation = target_map_odom.translation();
    const double old_yaw = yawOf(T_map_odom_);
    const double measured_yaw = yawOf(target_map_odom);

    Eigen::Vector3d blended_translation =
        (1.0 - alpha) * old_translation + alpha * measured_translation;
    blended_translation.z() = std::max(
        spawn_z_ - 0.5,
        std::min(spawn_z_ + 1.5, blended_translation.z()));
    const double blended_yaw =
        wrapAngle(old_yaw + alpha * wrapAngle(measured_yaw - old_yaw));

    T_map_odom_ = planarFrom(blended_translation.x(),
                             blended_translation.y(),
                             blended_translation.z(), blended_yaw);
    locked_ = true;

    if (result.keyframe_writable &&
        std::abs(latest_wz_) <= keyframe_max_ang_vel_rad_s_) {
      const ros::Time now = ros::Time::now();
      const Eigen::Isometry3d map_base = T_map_odom_ * scan_odom;
      if (keyframeSpacingMetLocked(map_base, now) &&
          !last_clean_points_.empty()) {
        fillRegisteredCloudLocked(map_base, &registered_cloud);
        publish_registered = true;
        ++keyframes_published_;
        has_keyframe_ = true;
        last_kf_stamp_ = now;
        last_kf_xy_ = map_base.translation().head<2>();
        last_kf_yaw_ = yawOf(map_base);
      }
    }
  }

  if (publish_registered) {
    registered_cloud_pub_.publish(registered_cloud);
  }
}

void UgvMapLocalizer::mapSyncTimer(const ros::TimerEvent& event)
{
  (void)event;

  bool map_empty = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    map_empty = target_map_.totalPointCount() == 0;
  }
  if (map_empty) {
    map_sync_pub_.publish(std_msgs::Empty());
  }
}

void UgvMapLocalizer::statsTimer(const ros::TimerEvent& event)
{
  (void)event;

  std::ostringstream json;
  json << std::fixed << std::setprecision(6);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    json << "{\"locked\":" << (locked_ ? "true" : "false")
         << ",\"reg_attempts\":" << reg_attempts_
         << ",\"reg_accepted\":" << reg_accepted_
         << ",\"reg_rejected\":" << reg_rejected_
         << ",\"reg_degenerate\":" << reg_degenerate_
         << ",\"keyframes_published\":" << keyframes_published_
         << ",\"map_tiles\":" << target_map_.tileCount()
         << ",\"map_points\":" << target_map_.totalPointCount()
         << ",\"last_inlier_ratio\":" << last_inlier_ratio_
         << ",\"last_rmse_m\":" << last_rmse_m_
         << ",\"last_min_xy_eig\":" << last_min_xy_eig_
         << ",\"last_reject_reason\":\"" << jsonEscape(last_reject_reason_)
         << "\""
         << ",\"err_xy_m\":" << err_xy_m_
         << ",\"err_z_m\":" << err_z_m_
         << ",\"err_yaw_deg\":" << err_yaw_deg_
         << ",\"xy_rmse_m\":" << xy_rmse_m_
         << ",\"max_err_xy_m\":" << max_err_xy_m_
         << ",\"gt_samples\":" << gt_samples_
         << ",\"locked_xy_rmse_m\":" << locked_xy_rmse_m_
         << ",\"locked_max_err_xy_m\":" << locked_max_err_xy_m_
         << ",\"locked_gt_samples\":" << locked_gt_samples_
         << ",\"localization_mode\":\"reg\""
         << ",\"consecutive_rejects\":" << consecutive_rejects_
         << ",\"relock_count\":" << relock_count_
         << ",\"reg_reject_ratio\":"
         << (reg_attempts_ > 0
                 ? static_cast<double>(reg_rejected_) /
                       static_cast<double>(reg_attempts_)
                 : 0.0)
         << '}';
  }

  std_msgs::String msg;
  msg.data = json.str();
  stats_pub_.publish(msg);
}

void UgvMapLocalizer::fillRegisteredCloudLocked(
    const Eigen::Isometry3d& map_base, sensor_msgs::PointCloud2* cloud) const
{
  if (cloud == nullptr) {
    return;
  }

  // Restrict cooperative map writeback to crisp near-field forward arc
  // (overlapping the front RGB camera + adjacent curbs/facades) so sparse
  // rear-sector Unknown rings are never baked into the shared map.
  const float max_kf_r_sq =
      static_cast<float>(keyframe_max_range_m_ * keyframe_max_range_m_);
  const bool use_fov_filter =
      (keyframe_half_fov_deg_ > 0.0 && keyframe_half_fov_deg_ < 179.0);
  const float max_half_fov_rad =
      static_cast<float>(keyframe_half_fov_deg_ * kPi / 180.0);

  std::vector<Eigen::Vector3f> selected;
  selected.reserve(last_clean_points_.size());
  for (const auto& point : last_clean_points_) {
    const float r_sq = point.x() * point.x() + point.y() * point.y();
    if (keyframe_max_range_m_ > 0.0 && r_sq > max_kf_r_sq) {
      continue;
    }
    if (use_fov_filter) {
      const float az = std::abs(std::atan2(point.y(), point.x()));
      if (az > max_half_fov_rad) {
        continue;
      }
    }
    selected.push_back(point);
  }

  cloud->header.stamp = last_clean_stamp_;
  cloud->header.frame_id = world_frame_;
  cloud->is_dense = true;

  sensor_msgs::PointCloud2Modifier modifier(*cloud);
  modifier.setPointCloud2FieldsByString(1, "xyz");
  modifier.resize(selected.size());

  sensor_msgs::PointCloud2Iterator<float> out_x(*cloud, "x");
  sensor_msgs::PointCloud2Iterator<float> out_y(*cloud, "y");
  sensor_msgs::PointCloud2Iterator<float> out_z(*cloud, "z");
  for (const auto& point : selected) {
    const Eigen::Vector3d map_point = map_base * point.cast<double>();
    *out_x = static_cast<float>(map_point.x());
    *out_y = static_cast<float>(map_point.y());
    *out_z = static_cast<float>(map_point.z());
    ++out_x;
    ++out_y;
    ++out_z;
  }
}

void UgvMapLocalizer::fillPose(const Eigen::Isometry3d& map_base,
                               const ros::Time& stamp,
                               geometry_msgs::PoseStamped* pose) const
{
  if (pose == nullptr) {
    return;
  }

  pose->header.stamp = stamp;
  pose->header.frame_id = world_frame_;
  pose->pose.position.x = map_base.translation().x();
  pose->pose.position.y = map_base.translation().y();
  pose->pose.position.z = map_base.translation().z();

  Eigen::Quaterniond q(map_base.linear());
  q.normalize();
  pose->pose.orientation.x = q.x();
  pose->pose.orientation.y = q.y();
  pose->pose.orientation.z = q.z();
  pose->pose.orientation.w = q.w();
}

void UgvMapLocalizer::fillTransform(
    const Eigen::Isometry3d& map_odom, const ros::Time& stamp,
    geometry_msgs::TransformStamped* transform) const
{
  if (transform == nullptr) {
    return;
  }

  transform->header.stamp = stamp;
  transform->header.frame_id = world_frame_;
  transform->child_frame_id = odom_frame_;
  transform->transform.translation.x = map_odom.translation().x();
  transform->transform.translation.y = map_odom.translation().y();
  transform->transform.translation.z = map_odom.translation().z();

  Eigen::Quaterniond q(map_odom.linear());
  q.normalize();
  transform->transform.rotation.x = q.x();
  transform->transform.rotation.y = q.y();
  transform->transform.rotation.z = q.z();
  transform->transform.rotation.w = q.w();
}

void UgvMapLocalizer::spin()
{
  ros::spin();
}

}  // namespace

int main(int argc, char** argv)
{
  ros::init(argc, argv, "ugv_map_localizer");
  UgvMapLocalizer node;
  node.spin();
  return 0;
}