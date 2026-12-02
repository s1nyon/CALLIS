// Aerial sliding-window 3D semantic mapping node.
//
// Thin, real-time ROS wrapper around callis::fusion::AerialSlidingWindowFusion
// for the high-altitude (>= ~70 m) survey pipeline.  The node keeps the heavy
// fusion state behind a dedicated mutex and never holds it while packing or
// publishing point clouds.
//
// Dependencies: C++17 standard library + roscpp + sensor_msgs/nav_msgs/std_msgs.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iomanip>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <nav_msgs/Odometry.h>
#include <ros/ros.h>
#include <sensor_msgs/CameraInfo.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/PointField.h>
#include <std_msgs/String.h>

#include "callis_semantic_fusion_3d/aerial_fusion_core.hpp"

namespace {

constexpr size_t kPointStep = 4u * sizeof(float);  // x, y, z, rgb(float32 bits)

// ---------------------------------------------------------------------------
// Small row-major 3x3 / quaternion helpers (no Eigen by design).
// ---------------------------------------------------------------------------

void normalizeQuat(const double in[4], double out[4]) {
  const double norm = std::sqrt(in[0] * in[0] + in[1] * in[1] +
                                in[2] * in[2] + in[3] * in[3]);
  if (!(norm > 1e-12)) {
    out[0] = 0.0;
    out[1] = 0.0;
    out[2] = 0.0;
    out[3] = 1.0;
    return;
  }
  const double inv = 1.0 / norm;
  out[0] = in[0] * inv;
  out[1] = in[1] * inv;
  out[2] = in[2] * inv;
  out[3] = in[3] * inv;
}

// Quaternion (x, y, z, w) -> row-major rotation matrix.
void quatToMatrix(const double q[4], double R[9]) {
  const double x = q[0];
  const double y = q[1];
  const double z = q[2];
  const double w = q[3];
  const double xx = x * x;
  const double yy = y * y;
  const double zz = z * z;
  const double xy = x * y;
  const double xz = x * z;
  const double yz = y * z;
  const double wx = w * x;
  const double wy = w * y;
  const double wz = w * z;

  R[0] = 1.0 - 2.0 * (yy + zz);
  R[1] = 2.0 * (xy - wz);
  R[2] = 2.0 * (xz + wy);
  R[3] = 2.0 * (xy + wz);
  R[4] = 1.0 - 2.0 * (xx + zz);
  R[5] = 2.0 * (yz - wx);
  R[6] = 2.0 * (xz - wy);
  R[7] = 2.0 * (yz + wx);
  R[8] = 1.0 - 2.0 * (xx + yy);
}

// Fixed-axis roll/pitch/yaw (ZYX intrinsic, i.e. R = Rz(yaw) * Ry(pitch) * Rx(roll)).
void rpyToMatrixZyx(double roll, double pitch, double yaw, double R[9]) {
  const double cr = std::cos(roll);
  const double sr = std::sin(roll);
  const double cp = std::cos(pitch);
  const double sp = std::sin(pitch);
  const double cy = std::cos(yaw);
  const double sy = std::sin(yaw);

  R[0] = cy * cp;
  R[1] = cy * sp * sr - sy * cr;
  R[2] = cy * sp * cr + sy * sr;
  R[3] = sy * cp;
  R[4] = sy * sp * sr + cy * cr;
  R[5] = sy * sp * cr - cy * sr;
  R[6] = -sp;
  R[7] = cp * sr;
  R[8] = cp * cr;
}

void matMul3(const double A[9], const double B[9], double C[9]) {
  for (size_t r = 0; r < 3; ++r) {
    for (size_t c = 0; c < 3; ++c) {
      C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] +
                     A[r * 3 + 1] * B[1 * 3 + c] +
                     A[r * 3 + 2] * B[2 * 3 + c];
    }
  }
}

// Spherical linear interpolation between two unit quaternions (x, y, z, w).
void slerp(const double a[4], const double b[4], double u, double out[4]) {
  double d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  double bb[4] = {b[0], b[1], b[2], b[3]};
  if (d < 0.0) {
    d = -d;
    bb[0] = -bb[0];
    bb[1] = -bb[1];
    bb[2] = -bb[2];
    bb[3] = -bb[3];
  }
  d = std::min(1.0, std::max(-1.0, d));

  double wa = 1.0 - u;
  double wb = u;
  if (d < 0.9995) {
    const double theta = std::acos(d);
    const double sin_theta = std::sin(theta);
    if (std::fabs(sin_theta) > 1e-12) {
      wa = std::sin((1.0 - u) * theta) / sin_theta;
      wb = std::sin(u * theta) / sin_theta;
    }
  }

  double raw[4] = {wa * a[0] + wb * bb[0],
                   wa * a[1] + wb * bb[1],
                   wa * a[2] + wb * bb[2],
                   wa * a[3] + wb * bb[3]};
  normalizeQuat(raw, out);
}

// Little-endian PointCloud2 float field read (x86 hosts; handles a big-endian
// producer by byte-swapping the raw 32-bit word).
float readFloat32(const uint8_t* ptr, bool big_endian) {
  uint32_t bits = 0;
  std::memcpy(&bits, ptr, sizeof(bits));
  if (big_endian) {
    bits = __builtin_bswap32(bits);
  }
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

struct Rgb8 {
  uint8_t r;
  uint8_t g;
  uint8_t b;
};

// Callis v1 semantic palette (labels follow kTrainableIds plus 0 = unlabeled).
Rgb8 paletteForLabel(uint8_t label) {
  switch (label) {
    case 0:
      return Rgb8{100, 116, 139};
    case 1:
      return Rgb8{45, 165, 255};
    case 2:
      return Rgb8{255, 185, 45};
    case 3:
      return Rgb8{52, 211, 153};
    case 5:
      return Rgb8{244, 114, 182};
    case 6:
      return Rgb8{148, 163, 184};
    case 7:
      return Rgb8{56, 189, 248};
    case 8:
      return Rgb8{251, 113, 133};
    default:
      return Rgb8{148, 163, 184};
  }
}

sensor_msgs::PointField makeFloatField(const char* name, uint32_t offset) {
  sensor_msgs::PointField field;
  field.name = name;
  field.offset = offset;
  field.datatype = sensor_msgs::PointField::FLOAT32;
  field.count = 1;
  return field;
}

callis::fusion::AerialFusionConfig loadFusionConfig(ros::NodeHandle& nh) {
  callis::fusion::AerialFusionConfig cfg;  // struct defaults are authoritative
  nh.param("voxel_m", cfg.voxel_m, cfg.voxel_m);
  nh.param("chunk_size_m", cfg.chunk_size_m, cfg.chunk_size_m);
  nh.param("active_window_radius_m", cfg.active_window_radius_m,
           cfg.active_window_radius_m);
  nh.param("fuse_chunk_radius_m", cfg.fuse_chunk_radius_m,
           cfg.fuse_chunk_radius_m);
  nh.param("z_buffer_tol_m", cfg.z_buffer_tol_m, cfg.z_buffer_tol_m);
  nh.param("min_depth_m", cfg.min_depth_m, cfg.min_depth_m);
  nh.param("max_depth_m", cfg.max_depth_m, cfg.max_depth_m);

  double min_confidence = static_cast<double>(cfg.min_confidence);
  nh.param("min_confidence", min_confidence,
           static_cast<double>(cfg.min_confidence));
  cfg.min_confidence = static_cast<float>(min_confidence);

  nh.param("min_views", cfg.min_views, cfg.min_views);

  double single_view_min_conf = static_cast<double>(cfg.single_view_min_conf);
  nh.param("single_view_min_conf", single_view_min_conf,
           static_cast<double>(cfg.single_view_min_conf));
  cfg.single_view_min_conf = static_cast<float>(single_view_min_conf);

  double weight_ref_alt_m = static_cast<double>(cfg.weight_ref_alt_m);
  nh.param("weight_ref_alt_m", weight_ref_alt_m,
           static_cast<double>(cfg.weight_ref_alt_m));
  cfg.weight_ref_alt_m = static_cast<float>(weight_ref_alt_m);

  double weight_scale_m = static_cast<double>(cfg.weight_scale_m);
  nh.param("weight_scale_m", weight_scale_m,
           static_cast<double>(cfg.weight_scale_m));
  cfg.weight_scale_m = static_cast<float>(weight_scale_m);

  int max_frozen_chunks = 0;
  nh.param("max_frozen_chunks", max_frozen_chunks, 0);
  cfg.max_frozen_chunks =
      static_cast<size_t>(std::max(0, max_frozen_chunks));
  return cfg;
}

}  // namespace

class AerialSemanticFusionNode {
 public:
  AerialSemanticFusionNode();
  ~AerialSemanticFusionNode() = default;

 private:
  struct PoseSample {
    ros::Time stamp;
    std::array<double, 3> position{{0.0, 0.0, 0.0}};
    std::array<double, 4> orientation{{0.0, 0.0, 0.0, 1.0}};  // x, y, z, w
  };

  struct CameraIntrinsics {
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    int width = 0;
    int height = 0;
    bool ready = false;
  };

  static constexpr size_t kMaxPoses = 400;
  static constexpr size_t kMaxPendingPerStream = 16;
  static constexpr size_t kLatencyCapacity = 200;
  static constexpr uint64_t kPairToleranceNs = 2000000ULL;  // 2 ms

  // --- ROS callbacks -------------------------------------------------------
  void onOdom(const nav_msgs::OdometryConstPtr& msg);
  void onCloud(const sensor_msgs::PointCloud2ConstPtr& msg);
  void onCameraInfo(const sensor_msgs::CameraInfoConstPtr& msg);
  void onClassImage(const sensor_msgs::ImageConstPtr& msg);
  void onConfidenceImage(const sensor_msgs::ImageConstPtr& msg);
  void onPublishTimer(const ros::TimerEvent& event);

  // --- pairing / fusion ----------------------------------------------------
  void handleImage(bool is_class, const sensor_msgs::ImageConstPtr& msg);
  void fuseFrame(const sensor_msgs::Image& class_img,
                 const sensor_msgs::Image& conf_img);
  void publishFrozenChunks(const std::vector<callis::fusion::FrozenChunk>& chunks);

  // --- publishing ----------------------------------------------------------
  void publishMap(const callis::fusion::FinalizedMap& map);
  void publishStats();

  // --- latency ring --------------------------------------------------------
  void recordFuseMs(double ms);
  void latencyStats(double& mean_ms, double& p95_ms, size_t& count) const;

  // --- pose buffer ---------------------------------------------------------
  bool interpolatePose(const ros::Time& stamp, PoseSample& out) const;
  bool latestPose(PoseSample& out) const;

  // -------------------------------------------------------------------------
  ros::NodeHandle nh_;
  ros::NodeHandle pnh_;
  callis::fusion::AerialFusionConfig cfg_;
  callis::fusion::AerialSlidingWindowFusion engine_;

  // Parameters.
  std::string odom_topic_{"/uav/aerial_georef/odom"};
  std::string cloud_topic_{"/uav/aerial_georef/cloud_world"};
  std::string camera_info_topic_{"/uav/rgb/camera_info"};
  std::string class_id_topic_{"/uav/semantic_segmentation/class_id"};
  std::string confidence_topic_{"/uav/semantic_segmentation/confidence"};
  std::string map_topic_{"/callis/aerial_semantic/map"};
  std::string stats_topic_{"/callis/aerial_semantic/stats"};
  std::string frozen_chunk_topic_{"/callis/aerial_semantic/frozen_chunk_ready"};
  std::string map_frame_{"map"};

  double publish_rate_hz_{2.0};
  double max_pose_gap_s_{0.25};
  double cruise_alt_min_m_{70.0};
  bool stream_frozen_chunks_{true};
  bool publish_full_map_{false};
  bool publish_labeled_only_{false};

  // Camera mounting: base -> camera optical, resolved once at startup.
  double R_base_cam_[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  double t_base_cam_[3] = {0.0, 0.0, 0.0};

  // Shared state.
  mutable std::mutex pose_mutex_;
  std::deque<PoseSample> poses_;
  PoseSample latest_pose_;
  bool has_latest_pose_ = false;

  mutable std::mutex camera_mutex_;
  CameraIntrinsics camera_;

  mutable std::mutex engine_mutex_;  // guards engine_ only

  std::mutex pair_mutex_;  // guards the two pending image maps
  std::map<uint64_t, sensor_msgs::ImageConstPtr> pending_class_;
  std::map<uint64_t, sensor_msgs::ImageConstPtr> pending_confidence_;

  mutable std::mutex latency_mutex_;
  std::array<double, kLatencyCapacity> fuse_ms_ring_{{0.0}};
  size_t fuse_ms_next_ = 0;
  size_t fuse_ms_count_ = 0;

  // Reusable per-frame scratch (capacity is retained, so steady-state
  // conversion does not allocate), guarded against AsyncSpinner concurrency.
  std::mutex fuse_buf_mutex_;
  std::vector<float> conf_float_buf_;
  std::vector<uint8_t> class_buf_;
  std::mutex cloud_buf_mutex_;
  std::vector<float> cloud_buf_;

  // Handle to the map/stats timer (kept alive for the node lifetime).
  ros::Timer publish_timer_;

  ros::Subscriber odom_sub_;
  ros::Subscriber cloud_sub_;
  ros::Subscriber camera_info_sub_;
  ros::Subscriber class_sub_;
  ros::Subscriber confidence_sub_;

  ros::Publisher map_pub_;
  ros::Publisher stats_pub_;
  ros::Publisher frozen_pub_;
};

AerialSemanticFusionNode::AerialSemanticFusionNode()
    : nh_(), pnh_("~"), cfg_(loadFusionConfig(pnh_)), engine_(cfg_) {
  // Topics.
  pnh_.param<std::string>("odom_topic", odom_topic_, odom_topic_);
  pnh_.param<std::string>("cloud_topic", cloud_topic_, cloud_topic_);
  pnh_.param<std::string>("camera_info_topic", camera_info_topic_,
                          camera_info_topic_);
  pnh_.param<std::string>("class_id_topic", class_id_topic_, class_id_topic_);
  pnh_.param<std::string>("confidence_topic", confidence_topic_,
                          confidence_topic_);
  pnh_.param<std::string>("map_topic", map_topic_, map_topic_);
  pnh_.param<std::string>("stats_topic", stats_topic_, stats_topic_);
  pnh_.param<std::string>("frozen_chunk_topic", frozen_chunk_topic_,
                          frozen_chunk_topic_);
  pnh_.param<std::string>("map_frame", map_frame_, map_frame_);

  // Behaviour.
  pnh_.param("publish_rate_hz", publish_rate_hz_, publish_rate_hz_);
  pnh_.param("max_pose_gap_s", max_pose_gap_s_, max_pose_gap_s_);
  pnh_.param("cruise_alt_min_m", cruise_alt_min_m_, cruise_alt_min_m_);
  pnh_.param("stream_frozen_chunks", stream_frozen_chunks_,
             stream_frozen_chunks_);
  pnh_.param("publish_full_map", publish_full_map_, publish_full_map_);
  pnh_.param("publish_labeled_only", publish_labeled_only_,
             publish_labeled_only_);

  if (!(publish_rate_hz_ > 0.0)) {
    ROS_WARN("~publish_rate_hz must be > 0 (got %.3f); falling back to 2.0 Hz",
             publish_rate_hz_);
    publish_rate_hz_ = 2.0;
  }
  if (!(max_pose_gap_s_ > 0.0)) {
    ROS_WARN("~max_pose_gap_s must be > 0 (got %.3f); falling back to 0.25 s",
             max_pose_gap_s_);
    max_pose_gap_s_ = 0.25;
  }

  // Camera extrinsics.
  std::vector<double> cam_xyz = pnh_.param<std::vector<double>>(
      "cam_xyz", std::vector<double>{0.055, 0.0, -0.18});
  std::vector<double> cam_rpy = pnh_.param<std::vector<double>>(
      "cam_rpy", std::vector<double>{0.0, 1.5707963267948966, 0.0});
  std::vector<double> cam_quat = pnh_.param<std::vector<double>>(
      "cam_optical_quat_xyzw", std::vector<double>{-0.5, 0.5, -0.5, 0.5});

  if (cam_xyz.size() != 3u) {
    ROS_WARN("~cam_xyz must have 3 elements; using default [0.055, 0, -0.18]");
    cam_xyz = std::vector<double>{0.055, 0.0, -0.18};
  }
  if (cam_rpy.size() != 3u) {
    ROS_WARN("~cam_rpy must have 3 elements; using default [0, pi/2, 0]");
    cam_rpy = std::vector<double>{0.0, 1.5707963267948966, 0.0};
  }
  if (cam_quat.size() != 4u) {
    ROS_WARN("~cam_optical_quat_xyzw must have 4 elements; using default "
             "[-0.5, 0.5, -0.5, 0.5]");
    cam_quat = std::vector<double>{-0.5, 0.5, -0.5, 0.5};
  }

  double R_optical[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  {
    double q_norm[4] = {0.0, 0.0, 0.0, 1.0};
    const double q_raw[4] = {cam_quat[0], cam_quat[1], cam_quat[2],
                             cam_quat[3]};
    normalizeQuat(q_raw, q_norm);
    quatToMatrix(q_norm, R_optical);
  }
  double R_mount[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  rpyToMatrixZyx(cam_rpy[0], cam_rpy[1], cam_rpy[2], R_mount);
  matMul3(R_mount, R_optical, R_base_cam_);  // base -> optical
  t_base_cam_[0] = cam_xyz[0];
  t_base_cam_[1] = cam_xyz[1];
  t_base_cam_[2] = cam_xyz[2];

  // I/O.
  odom_sub_ = nh_.subscribe(odom_topic_, 50,
                            &AerialSemanticFusionNode::onOdom, this);
  cloud_sub_ = nh_.subscribe(cloud_topic_, 10,
                             &AerialSemanticFusionNode::onCloud, this);
  camera_info_sub_ =
      nh_.subscribe(camera_info_topic_, 10,
                    &AerialSemanticFusionNode::onCameraInfo, this);
  class_sub_ = nh_.subscribe(class_id_topic_, 10,
                             &AerialSemanticFusionNode::onClassImage, this);
  confidence_sub_ =
      nh_.subscribe(confidence_topic_, 10,
                    &AerialSemanticFusionNode::onConfidenceImage, this);

  map_pub_ = nh_.advertise<sensor_msgs::PointCloud2>(map_topic_, 1);
  stats_pub_ = nh_.advertise<std_msgs::String>(stats_topic_, 1);
  frozen_pub_ = nh_.advertise<std_msgs::String>(frozen_chunk_topic_, 10);

  publish_timer_ = nh_.createTimer(
      ros::Duration(1.0 / publish_rate_hz_),
      &AerialSemanticFusionNode::onPublishTimer, this);

  ROS_INFO_STREAM("aerial_semantic_fusion_node ready"
                  << "\n  odom: " << odom_topic_
                  << "\n  cloud: " << cloud_topic_
                  << "\n  camera_info: " << camera_info_topic_
                  << "\n  class_id: " << class_id_topic_
                  << "\n  confidence: " << confidence_topic_
                  << "\n  map: " << map_topic_ << " (frame " << map_frame_
                  << ", " << publish_rate_hz_ << " Hz)"
                  << "\n  stats: " << stats_topic_
                  << "\n  frozen_chunks: " << frozen_chunk_topic_
                  << "\n  voxel_m=" << cfg_.voxel_m
                  << " chunk_size_m=" << cfg_.chunk_size_m
                  << " window_r=" << cfg_.active_window_radius_m
                  << " fuse_r=" << cfg_.fuse_chunk_radius_m
                  << " cruise_alt_min_m=" << cruise_alt_min_m_);
}

// ---------------------------------------------------------------------------
// Odometry buffering + interpolation
// ---------------------------------------------------------------------------

void AerialSemanticFusionNode::onOdom(const nav_msgs::OdometryConstPtr& msg) {
  PoseSample sample;
  sample.stamp = msg->header.stamp.isZero() ? ros::Time::now()
                                            : msg->header.stamp;
  sample.position = std::array<double, 3>{
      {msg->pose.pose.position.x, msg->pose.pose.position.y,
       msg->pose.pose.position.z}};

  const double q_raw[4] = {msg->pose.pose.orientation.x,
                           msg->pose.pose.orientation.y,
                           msg->pose.pose.orientation.z,
                           msg->pose.pose.orientation.w};
  double q_norm[4];
  normalizeQuat(q_raw, q_norm);
  sample.orientation = std::array<double, 4>{{q_norm[0], q_norm[1], q_norm[2],
                                              q_norm[3]}};

  {
    std::lock_guard<std::mutex> lock(pose_mutex_);
    // Keep the buffer ordered by stamp even if odometry arrives out of order.
    const auto it = std::upper_bound(
        poses_.begin(), poses_.end(), sample.stamp,
        [](const ros::Time& stamp, const PoseSample& pose) {
          return stamp < pose.stamp;
        });
    poses_.insert(it, sample);
    while (poses_.size() > kMaxPoses) {
      poses_.pop_front();
    }
    latest_pose_ = sample;
    has_latest_pose_ = true;
  }
}

bool AerialSemanticFusionNode::latestPose(PoseSample& out) const {
  std::lock_guard<std::mutex> lock(pose_mutex_);
  if (!has_latest_pose_) {
    return false;
  }
  out = latest_pose_;
  return true;
}

bool AerialSemanticFusionNode::interpolatePose(const ros::Time& stamp,
                                               PoseSample& out) const {
  std::lock_guard<std::mutex> lock(pose_mutex_);
  if (poses_.empty()) {
    return false;
  }

  // First sample with stamp >= target.
  size_t lo = 0;
  size_t hi = poses_.size();
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (poses_[mid].stamp < stamp) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }

  if (lo == 0) {
    // Target at or before the oldest sample: bounded forward extrapolation.
    const double dt = (poses_.front().stamp - stamp).toSec();
    if (dt > max_pose_gap_s_) {
      return false;
    }
    out = poses_.front();
    return true;
  }
  if (lo >= poses_.size()) {
    // Target at or after the newest sample: bounded extrapolation.
    const double dt = (stamp - poses_.back().stamp).toSec();
    if (dt > max_pose_gap_s_) {
      return false;
    }
    out = poses_.back();
    return true;
  }

  const PoseSample& a = poses_[lo - 1];
  const PoseSample& b = poses_[lo];
  const double gap = (b.stamp - a.stamp).toSec();
  if (!(gap > 0.0)) {
    out = b;
    return true;
  }
  if (gap > max_pose_gap_s_) {
    return false;
  }

  double u = (stamp - a.stamp).toSec() / gap;
  u = std::min(1.0, std::max(0.0, u));

  out.stamp = stamp;
  for (size_t k = 0; k < 3; ++k) {
    out.position[k] = a.position[k] + u * (b.position[k] - a.position[k]);
  }
  slerp(a.orientation.data(), b.orientation.data(), u,
        out.orientation.data());
  return true;
}

// ---------------------------------------------------------------------------
// Camera info
// ---------------------------------------------------------------------------

void AerialSemanticFusionNode::onCameraInfo(
    const sensor_msgs::CameraInfoConstPtr& msg) {
  const int width = static_cast<int>(msg->width);
  const int height = static_cast<int>(msg->height);
  const double fx = msg->K[0];
  const double fy = msg->K[4];
  const double cx = msg->K[2];
  const double cy = msg->K[5];

  if (!(fx > 0.0) || !(fy > 0.0) || width <= 0 || height <= 0) {
    ROS_WARN_THROTTLE(5.0,
                      "Ignoring invalid CameraInfo (fx=%.3f fy=%.3f %dx%d)",
                      fx, fy, width, height);
    return;
  }

  std::lock_guard<std::mutex> lock(camera_mutex_);
  camera_.fx = fx;
  camera_.fy = fy;
  camera_.cx = cx;
  camera_.cy = cy;
  camera_.width = width;
  camera_.height = height;
  camera_.ready = true;
}

// ---------------------------------------------------------------------------
// Class-id / confidence pairing
// ---------------------------------------------------------------------------

namespace {

void prunePending(std::map<uint64_t, sensor_msgs::ImageConstPtr>& pending,
                  uint64_t now_ns) {
  while (!pending.empty()) {
    const auto it = pending.begin();
    if (it->first + 1000000000ULL < now_ns) {
      pending.erase(it);
    } else {
      break;
    }
  }
}

}  // namespace

void AerialSemanticFusionNode::onClassImage(
    const sensor_msgs::ImageConstPtr& msg) {
  handleImage(true, msg);
}

void AerialSemanticFusionNode::onConfidenceImage(
    const sensor_msgs::ImageConstPtr& msg) {
  handleImage(false, msg);
}

void AerialSemanticFusionNode::handleImage(
    bool is_class, const sensor_msgs::ImageConstPtr& msg) {
  if (msg->encoding != "mono8") {
    ROS_WARN_THROTTLE(5.0, "Ignoring %s image with encoding '%s' (need mono8)",
                      is_class ? "class_id" : "confidence",
                      msg->encoding.c_str());
    return;
  }
  if (msg->width == 0 || msg->height == 0 || msg->data.empty()) {
    ROS_WARN_THROTTLE(5.0, "Ignoring empty %s image",
                      is_class ? "class_id" : "confidence");
    return;
  }

  sensor_msgs::ImageConstPtr class_img;
  sensor_msgs::ImageConstPtr conf_img;

  {
    std::lock_guard<std::mutex> lock(pair_mutex_);
    auto& own = is_class ? pending_class_ : pending_confidence_;
    auto& other = is_class ? pending_confidence_ : pending_class_;

    const uint64_t stamp_ns = msg->header.stamp.toNSec();
    prunePending(own, stamp_ns);
    prunePending(other, stamp_ns);

    auto best = other.end();
    uint64_t best_delta = kPairToleranceNs + 1;
    for (auto it = other.begin(); it != other.end(); ++it) {
      const uint64_t delta = it->first > stamp_ns ? it->first - stamp_ns
                                                  : stamp_ns - it->first;
      if (delta <= kPairToleranceNs && delta < best_delta) {
        best_delta = delta;
        best = it;
      }
    }

    if (best != other.end()) {
      if (is_class) {
        class_img = msg;
        conf_img = best->second;
      } else {
        class_img = best->second;
        conf_img = msg;
      }
      other.erase(best);
    } else {
      own[stamp_ns] = msg;
      while (own.size() > kMaxPendingPerStream) {
        own.erase(own.begin());  // drop the oldest unmatched frame
      }
    }
  }

  if (class_img && conf_img) {
    fuseFrame(*class_img, *conf_img);
  }
}

// ---------------------------------------------------------------------------
// Semantic fusion
// ---------------------------------------------------------------------------

void AerialSemanticFusionNode::fuseFrame(
    const sensor_msgs::Image& class_img,
    const sensor_msgs::Image& conf_img) {
  if (class_img.width != conf_img.width ||
      class_img.height != conf_img.height) {
    ROS_WARN_THROTTLE(5.0,
                      "Dropping mismatched class_id (%ux%u) / confidence "
                      "(%ux%u) pair",
                      class_img.width, class_img.height, conf_img.width,
                      conf_img.height);
    return;
  }

  const int width = static_cast<int>(class_img.width);
  const int height = static_cast<int>(class_img.height);
  if (width <= 0 || height <= 0) {
    return;
  }

  CameraIntrinsics cam;
  {
    std::lock_guard<std::mutex> lock(camera_mutex_);
    if (!camera_.ready) {
      ROS_WARN_THROTTLE(5.0, "Dropping semantic frame: CameraInfo not ready");
      return;
    }
    cam = camera_;
  }

  PoseSample pose;
  const ros::Time stamp = class_img.header.stamp.isZero()
                              ? ros::Time::now()
                              : class_img.header.stamp;
  if (!interpolatePose(stamp, pose)) {
    ROS_WARN_THROTTLE(
        5.0, "Dropping semantic frame at %.3f: no pose within %.3f s",
        stamp.toSec(), max_pose_gap_s_);
    return;
  }

  // High-altitude gate: only fuse while the UAV is above the cruise floor.
  if (cruise_alt_min_m_ > 0.0 && pose.position[2] < cruise_alt_min_m_) {
    ROS_DEBUG_THROTTLE(5.0,
                       "Skipping semantic frame at %.1f m (below %.1f m)",
                       pose.position[2], cruise_alt_min_m_);
    return;
  }

  // R_wc = R_wb * R_base_cam; t_wc = t_wb + R_wb * t_base_cam.
  double R_wb[9];
  quatToMatrix(pose.orientation.data(), R_wb);

  double R_wc[9];
  matMul3(R_wb, R_base_cam_, R_wc);

  double t_wc[3];
  for (size_t r = 0; r < 3; ++r) {
    t_wc[r] = pose.position[r] + R_wb[r * 3 + 0] * t_base_cam_[0] +
              R_wb[r * 3 + 1] * t_base_cam_[1] +
              R_wb[r * 3 + 2] * t_base_cam_[2];
  }

  const size_t pixel_count = static_cast<size_t>(width) *
                             static_cast<size_t>(height);

  if (conf_img.step < static_cast<uint32_t>(width) ||
      conf_img.data.size() < static_cast<size_t>(conf_img.step) *
                                  static_cast<size_t>(height)) {
    ROS_WARN_THROTTLE(5.0, "Dropping semantic frame: malformed confidence "
                           "buffer (step=%u, %zu bytes)",
                      conf_img.step, conf_img.data.size());
    return;
  }

  // mono8 [0..255] -> float32 [0..1]; buffer capacity is reused per frame.
  // Serialize scratch-buffer preparation and fusion across AsyncSpinner threads.
  size_t fused = 0;
  double elapsed_ms = 0.0;
  {
    std::lock_guard<std::mutex> buf_lock(fuse_buf_mutex_);
    conf_float_buf_.resize(pixel_count);
    const float inv_255 = 1.0f / 255.0f;
    for (int y = 0; y < height; ++y) {
      const uint8_t* src =
          conf_img.data.data() + static_cast<size_t>(y) * conf_img.step;
      float* dst = conf_float_buf_.data() + static_cast<size_t>(y) * width;
      for (int x = 0; x < width; ++x) {
        dst[x] = static_cast<float>(src[x]) * inv_255;
      }
    }

    const uint8_t* class_ptr = nullptr;
    if (class_img.step == static_cast<uint32_t>(width) &&
        class_img.data.size() >= pixel_count) {
      class_ptr = class_img.data.data();  // already dense row-major
    } else {
      if (class_img.step < static_cast<uint32_t>(width) ||
          class_img.data.size() < static_cast<size_t>(class_img.step) *
                                      static_cast<size_t>(height)) {
        ROS_WARN_THROTTLE(5.0, "Dropping semantic frame: malformed class_id "
                               "buffer (step=%u, %zu bytes)",
                          class_img.step, class_img.data.size());
        return;
      }
      class_buf_.resize(pixel_count);
      for (int y = 0; y < height; ++y) {
        std::memcpy(class_buf_.data() + static_cast<size_t>(y) * width,
                    class_img.data.data() +
                        static_cast<size_t>(y) * class_img.step,
                    static_cast<size_t>(width));
      }
      class_ptr = class_buf_.data();
    }

    const auto t0 = std::chrono::steady_clock::now();
    {
      std::lock_guard<std::mutex> lock(engine_mutex_);
      fused = engine_.fuse_rgb_frame(R_wc, t_wc, cam.fx, cam.fy, cam.cx, cam.cy,
                                     width, height, class_ptr,
                                     conf_float_buf_.data());
    }
    elapsed_ms = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0)
                     .count();
  }
  recordFuseMs(elapsed_ms);

  ROS_DEBUG_THROTTLE(5.0, "fused %zu voxels in %.2f ms (stamp %.3f)",
                     fused, elapsed_ms, stamp.toSec());
}

// ---------------------------------------------------------------------------
// Cloud ingestion
// ---------------------------------------------------------------------------

void AerialSemanticFusionNode::onCloud(
    const sensor_msgs::PointCloud2ConstPtr& msg) {
  PoseSample pose;
  if (!latestPose(pose)) {
    ROS_WARN_THROTTLE(5.0, "Dropping cloud: no odometry received yet");
    return;
  }
  if (cruise_alt_min_m_ > 0.0 && pose.position[2] < cruise_alt_min_m_) {
    ROS_DEBUG_THROTTLE(5.0, "Skipping cloud at %.1f m (below %.1f m)",
                       pose.position[2], cruise_alt_min_m_);
    return;
  }

  const sensor_msgs::PointField* field_x = nullptr;
  const sensor_msgs::PointField* field_y = nullptr;
  const sensor_msgs::PointField* field_z = nullptr;
  for (const sensor_msgs::PointField& field : msg->fields) {
    if (field.name == "x") {
      field_x = &field;
    } else if (field.name == "y") {
      field_y = &field;
    } else if (field.name == "z") {
      field_z = &field;
    }
  }
  if (field_x == nullptr || field_y == nullptr || field_z == nullptr) {
    ROS_WARN_THROTTLE(5.0, "Dropping cloud: missing x/y/z fields");
    return;
  }
  if (field_x->datatype != sensor_msgs::PointField::FLOAT32 ||
      field_y->datatype != sensor_msgs::PointField::FLOAT32 ||
      field_z->datatype != sensor_msgs::PointField::FLOAT32) {
    ROS_WARN_THROTTLE(5.0, "Dropping cloud: x/y/z must be FLOAT32");
    return;
  }

  const uint32_t offset_x = field_x->offset;
  const uint32_t offset_y = field_y->offset;
  const uint32_t offset_z = field_z->offset;
  const uint32_t max_offset =
      std::max(offset_x, std::max(offset_y, offset_z));
  if (msg->point_step < max_offset + static_cast<uint32_t>(sizeof(float))) {
    ROS_WARN_THROTTLE(5.0,
                      "Dropping cloud: point_step=%u too small for offsets "
                      "(%u, %u, %u)",
                      msg->point_step, offset_x, offset_y, offset_z);
    return;
  }

  const size_t declared = static_cast<size_t>(msg->width) *
                          static_cast<size_t>(msg->height);
  if (declared == 0 || msg->point_step == 0) {
    return;
  }
  const size_t available = msg->data.size() / msg->point_step;
  const size_t point_count = std::min(declared, available);
  if (point_count == 0) {
    return;
  }

  const bool big_endian = msg->is_bigendian != 0;
  const uint8_t* base = msg->data.data();

  size_t valid = 0;
  size_t evicted_count = 0;
  std::vector<callis::fusion::FrozenChunk> evicted;
  {
    std::lock_guard<std::mutex> buf_lock(cloud_buf_mutex_);
    cloud_buf_.resize(point_count * 3u);

    for (size_t i = 0; i < point_count; ++i) {
      const uint8_t* p = base + i * msg->point_step;
      const float x = readFloat32(p + offset_x, big_endian);
      const float y = readFloat32(p + offset_y, big_endian);
      const float z = readFloat32(p + offset_z, big_endian);
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        continue;
      }
      cloud_buf_[valid * 3u + 0u] = x;
      cloud_buf_[valid * 3u + 1u] = y;
      cloud_buf_[valid * 3u + 2u] = z;
      ++valid;
    }
    if (valid == 0) {
      return;
    }

    std::lock_guard<std::mutex> lock(engine_mutex_);
    evicted_count = engine_.insert_world_scan(cloud_buf_.data(), valid,
                                              pose.position[0], pose.position[1]);
    if (stream_frozen_chunks_) {
      evicted = engine_.pop_frozen_chunks();
    }
  }

  ROS_DEBUG_THROTTLE(5.0, "cloud: %zu/%zu points, %zu chunks evicted",
                     valid, point_count, evicted_count);

  if (!evicted.empty()) {
    publishFrozenChunks(evicted);
  }
}

void AerialSemanticFusionNode::publishFrozenChunks(
    const std::vector<callis::fusion::FrozenChunk>& chunks) {
  for (const callis::fusion::FrozenChunk& chunk : chunks) {
    size_t labeled = 0;
    for (const uint8_t label : chunk.labels) {
      if (label != 0) {
        ++labeled;
      }
    }

    std::ostringstream json;
    json << "{\"chunk_x\":" << chunk.chunk_x
         << ",\"chunk_y\":" << chunk.chunk_y
         << ",\"voxel_count\":" << chunk.size()
         << ",\"labeled_count\":" << labeled << "}";

    std_msgs::String msg;
    msg.data = json.str();
    frozen_pub_.publish(msg);
  }
}

// ---------------------------------------------------------------------------
// Map + stats publishing
// ---------------------------------------------------------------------------

void AerialSemanticFusionNode::onPublishTimer(const ros::TimerEvent&) {
  // Hold the engine lock only for the snapshot; packing happens unlocked.
  if (map_pub_.getNumSubscribers() > 0) {
    callis::fusion::FinalizedMap map;
    {
      std::lock_guard<std::mutex> lock(engine_mutex_);
      map = publish_full_map_ ? engine_.finalize_all() : engine_.snapshot_active();
    }
    publishMap(map);
  }
  publishStats();
}

void AerialSemanticFusionNode::publishMap(
    const callis::fusion::FinalizedMap& map) {
  const size_t total = map.size();

  auto keep = [&](size_t i) {
    if (publish_labeled_only_ && map.labels[i] == 0) {
      return false;
    }
    const size_t j = i * 3u;
    return std::isfinite(map.xyz[j]) && std::isfinite(map.xyz[j + 1]) &&
           std::isfinite(map.xyz[j + 2]);
  };

  size_t out_count = 0;
  for (size_t i = 0; i < total; ++i) {
    if (keep(i)) {
      ++out_count;
    }
  }

  sensor_msgs::PointCloud2 msg;
  msg.header.stamp = ros::Time::now();
  msg.header.frame_id = map_frame_;
  msg.height = 1;
  msg.width = static_cast<uint32_t>(out_count);
  msg.fields = {makeFloatField("x", 0), makeFloatField("y", 4),
                makeFloatField("z", 8), makeFloatField("rgb", 12)};
  msg.is_bigendian = false;
  msg.point_step = static_cast<uint32_t>(kPointStep);
  msg.row_step = static_cast<uint32_t>(kPointStep * out_count);
  msg.is_dense = true;
  msg.data.resize(static_cast<size_t>(msg.row_step));

  uint8_t* dst = msg.data.data();
  for (size_t i = 0; i < total; ++i) {
    if (!keep(i)) {
      continue;
    }
    const size_t j = i * 3u;
    std::memcpy(dst, &map.xyz[j], 3u * sizeof(float));

    const Rgb8 color = paletteForLabel(map.labels[i]);
    const uint32_t rgb = (static_cast<uint32_t>(color.r) << 16) |
                         (static_cast<uint32_t>(color.g) << 8) |
                         static_cast<uint32_t>(color.b);
    std::memcpy(dst + 12, &rgb, sizeof(rgb));
    dst += kPointStep;
  }

  map_pub_.publish(msg);
}

void AerialSemanticFusionNode::publishStats() {
  callis::fusion::FusionStats stats;
  {
    std::lock_guard<std::mutex> lock(engine_mutex_);
    stats = engine_.stats();
  }

  double mean_ms = 0.0;
  double p95_ms = 0.0;
  size_t latency_count = 0;
  latencyStats(mean_ms, p95_ms, latency_count);

  // Latency budget for the 10 Hz aerial requirement: P95 < 100 ms.
  const bool pass_10hz = latency_count > 0 && p95_ms < 100.0;

  std::ostringstream json;
  json << std::fixed << std::setprecision(3) << "{"
       << "\"active_voxels\":" << stats.active_voxels
       << ",\"peak_active_voxels\":" << stats.peak_active_voxels
       << ",\"active_chunks\":" << stats.active_chunks
       << ",\"frozen_chunks\":" << stats.frozen_chunks
       << ",\"total_evicted_chunks\":" << stats.total_evicted_chunks
       << ",\"fused_rgb_frames\":" << stats.fused_rgb_frames
       << ",\"last_insert_ms\":" << stats.last_insert_ms
       << ",\"last_fuse_ms\":" << stats.last_fuse_ms
       << ",\"mean_fuse_ms\":" << mean_ms
       << ",\"p95_fuse_ms\":" << p95_ms
       << ",\"pass_10hz\":" << (pass_10hz ? "true" : "false") << "}";

  std_msgs::String msg;
  msg.data = json.str();
  stats_pub_.publish(msg);
}

// ---------------------------------------------------------------------------
// Latency ring buffer
// ---------------------------------------------------------------------------

void AerialSemanticFusionNode::recordFuseMs(double ms) {
  std::lock_guard<std::mutex> lock(latency_mutex_);
  fuse_ms_ring_[fuse_ms_next_] = ms;
  fuse_ms_next_ = (fuse_ms_next_ + 1) % kLatencyCapacity;
  if (fuse_ms_count_ < kLatencyCapacity) {
    ++fuse_ms_count_;
  }
}

void AerialSemanticFusionNode::latencyStats(double& mean_ms, double& p95_ms,
                                            size_t& count) const {
  std::lock_guard<std::mutex> lock(latency_mutex_);
  count = fuse_ms_count_;
  mean_ms = 0.0;
  p95_ms = 0.0;
  if (count == 0) {
    return;
  }

  std::array<double, kLatencyCapacity> scratch{{0.0}};
  double sum = 0.0;
  for (size_t i = 0; i < count; ++i) {
    scratch[i] = fuse_ms_ring_[i];
    sum += scratch[i];
  }
  mean_ms = sum / static_cast<double>(count);

  std::sort(scratch.begin(), scratch.begin() + count);
  size_t index = static_cast<size_t>(std::ceil(0.95 * count));
  index = (index == 0) ? 0 : index - 1;
  if (index >= count) {
    index = count - 1;
  }
  p95_ms = scratch[index];
}

// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
  ros::init(argc, argv, "aerial_semantic_fusion_node");

  AerialSemanticFusionNode node;

  // Two spinner threads keep cloud ingestion/fusion from starving the
  // map/stats timer; all shared state is mutex protected.
  ros::AsyncSpinner spinner(2);
  spinner.start();
  ros::waitForShutdown();
  return 0;
}