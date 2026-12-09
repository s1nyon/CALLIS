// ugv_lidar_obstacle_filter.cpp
//
// [low-alt] Husky UGV / move_base + TEB obstacle & ground separation node for a
// 3D Velodyne VLP-16.  Per cloud it:
//   1. transforms points into a local target frame (default base_link),
//   2. rejects robot self-hits and out-of-range returns,
//   3. estimates a local ground reference with a fast flat 2D min-z grid,
//   4. extracts obstacle points by relative height,
//   5. voxel-deduplicates them into a small PointCloud2 for costmap marking,
//   6. renders a 360 deg "clearing" LaserScan whose free beams sit at
//      range_max - 0.05 so costmap_2d raytracing clears stale space.
//
// No PCL dependency: only roscpp / sensor_msgs / tf2_ros / Eigen.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

#include <Eigen/Geometry>

#include <geometry_msgs/TransformStamped.h>
#include <ros/ros.h>
#include <sensor_msgs/LaserScan.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/point_cloud2_iterator.h>
#include <tf2/exceptions.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

namespace {

constexpr float kInfinity = std::numeric_limits<float>::infinity();

// Pack a voxel coordinate triple into one non-negative 63-bit integer key
// (21 bits per axis, biased by 2^20 so negative coordinates stay positive).
inline int64_t packVoxelKey(float x, float y, float z, float leaf) {
  constexpr int64_t kOffset = static_cast<int64_t>(1) << 20;
  constexpr int64_t kMaxIndex = (static_cast<int64_t>(1) << 21) - 1;

  const int64_t ix = std::clamp<int64_t>(
      static_cast<int64_t>(std::floor(x / leaf)) + kOffset, 0, kMaxIndex);
  const int64_t iy = std::clamp<int64_t>(
      static_cast<int64_t>(std::floor(y / leaf)) + kOffset, 0, kMaxIndex);
  const int64_t iz = std::clamp<int64_t>(
      static_cast<int64_t>(std::floor(z / leaf)) + kOffset, 0, kMaxIndex);

  return (ix << 42) | (iy << 21) | iz;
}

inline bool isFinite3(float x, float y, float z) {
  return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
}

}  // namespace

class UgvLidarObstacleFilter {
 public:
  UgvLidarObstacleFilter() : tf_listener_(tf_buffer_) {
    ros::NodeHandle pnh("~");

    pnh.param<std::string>("input_topic", input_topic_,
                           std::string("/velodyne_points"));
    pnh.param<std::string>("obstacles_topic", obstacles_topic_,
                           std::string("/ugv/obstacles_cloud"));
    pnh.param<std::string>("clearing_scan_topic", clearing_scan_topic_,
                           std::string("/ugv/clearing_scan"));
    pnh.param<std::string>("target_frame", target_frame_,
                           std::string("base_link"));
    pnh.param<std::string>("level_frame", level_frame_, std::string("odom"));

    pnh.param<double>("min_range_m", min_range_m_, 0.55);
    pnh.param<double>("max_range_m", max_range_m_, 18.0);

    pnh.param<double>("self_box_x_min", self_box_x_min_, -0.62);
    pnh.param<double>("self_box_x_max", self_box_x_max_, 0.62);
    pnh.param<double>("self_box_y_min", self_box_y_min_, -0.42);
    pnh.param<double>("self_box_y_max", self_box_y_max_, 0.42);
    pnh.param<double>("self_box_z_min", self_box_z_min_, -0.20);
    pnh.param<double>("self_box_z_max", self_box_z_max_, 1.00);

    pnh.param<double>("ground_grid_res_m", ground_grid_res_m_, 0.50);
    pnh.param<double>("obstacle_min_height_m", obstacle_min_height_m_, 0.16);
    pnh.param<double>("obstacle_max_height_m", obstacle_max_height_m_, 1.85);
    pnh.param<double>("ground_max_abs_z_m", ground_max_abs_z_m_, 0.35);
    pnh.param<double>("voxel_leaf_m", voxel_leaf_m_, 0.08);

    pnh.param<int>("scan_num_beams", scan_num_beams_, 720);
    pnh.param<double>("scan_range_min_m", scan_range_min_m_, 0.45);
    pnh.param<double>("scan_range_max_m", scan_range_max_m_, 18.0);

    pnh.param<double>("tf_timeout_s", tf_timeout_s_, 0.1);

    // ------------------------- parameter sanity --------------------------
    if (max_range_m_ <= min_range_m_) {
      ROS_WARN("[ugv_lidar_obstacle_filter] max_range_m <= min_range_m; "
               "clamping max_range_m to min_range_m + 1.0");
      max_range_m_ = min_range_m_ + 1.0;
    }
    if (scan_range_max_m_ <= scan_range_min_m_) {
      ROS_WARN("[ugv_lidar_obstacle_filter] scan_range_max_m <= "
               "scan_range_min_m; clamping to min + 1.0");
      scan_range_max_m_ = scan_range_min_m_ + 1.0;
    }
    if (scan_num_beams_ < 1) {
      scan_num_beams_ = 1;
    }
    if (ground_grid_res_m_ <= 0.0) {
      ground_grid_res_m_ = 0.50;
    }
    if (voxel_leaf_m_ <= 0.0) {
      voxel_leaf_m_ = 0.08;
    }
    tf_timeout_s_ = std::max(0.0, tf_timeout_s_);
    if (obstacle_max_height_m_ < obstacle_min_height_m_) {
      std::swap(obstacle_max_height_m_, obstacle_min_height_m_);
    }

    obstacles_pub_ =
        nh_.advertise<sensor_msgs::PointCloud2>(obstacles_topic_, 2);
    scan_pub_ = nh_.advertise<sensor_msgs::LaserScan>(clearing_scan_topic_, 2);
    sub_ = nh_.subscribe(input_topic_, 2,
                         &UgvLidarObstacleFilter::cloudCallback, this,
                         ros::TransportHints().tcpNoDelay());

    ROS_INFO_STREAM("[ugv_lidar_obstacle_filter] "
                    << input_topic_ << " -> " << obstacles_topic_ << " + "
                    << clearing_scan_topic_ << " (frame " << target_frame_
                    << ", range " << min_range_m_ << ".." << max_range_m_
                    << " m, " << scan_num_beams_ << " scan beams)");
  }

  void spin() { ros::spin(); }

 private:
  void cloudCallback(const sensor_msgs::PointCloud2ConstPtr& msg) {
    if (!msg) {
      return;
    }

    const std::string source_frame = msg->header.frame_id;
    if (source_frame.empty()) {
      ROS_WARN_THROTTLE(5.0, "[ugv_lidar_obstacle_filter] input cloud has an "
                             "empty header.frame_id; dropping.");
      return;
    }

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
      ROS_WARN_THROTTLE(5.0, "[ugv_lidar_obstacle_filter] input cloud lacks "
                             "x/y/z fields; dropping.");
      return;
    }

    // ---- 1. tf: source frame -> target frame at the cloud stamp ----------
    Eigen::Isometry3f tf = Eigen::Isometry3f::Identity();
    if (source_frame != target_frame_ &&
        !lookupTransform(source_frame, msg->header.stamp, tf)) {
      return;
    }

    // Remove roll/pitch tilt (gravity-level Z) using level_frame_ -> target_frame_
    // so Husky braking/acceleration pitch never lifts far-range flat asphalt
    // rings above obstacle_min_height_m_.
    Eigen::Matrix3f level_rot = Eigen::Matrix3f::Identity();
    if (!level_frame_.empty() && level_frame_ != target_frame_) {
      Eigen::Isometry3f tf_level_to_target = Eigen::Isometry3f::Identity();
      if (lookupTransformPair(level_frame_, target_frame_, msg->header.stamp,
                              tf_level_to_target)) {
        const Eigen::Matrix3f R = tf_level_to_target.linear();
        const float yaw = std::atan2(R(1, 0), R(0, 0));
        const Eigen::Matrix3f R_yaw_inv =
            Eigen::AngleAxisf(-yaw, Eigen::Vector3f::UnitZ()).toRotationMatrix();
        level_rot = R_yaw_inv * R;
      }
    }

    const float range_min = static_cast<float>(min_range_m_);
    const float range_max = static_cast<float>(max_range_m_);
    const float range_min_sq = range_min * range_min;
    const float range_max_sq = range_max * range_max;

    // ---- 2./3. transform, drop non-finite / self / out-of-range points ---
    std::vector<Eigen::Vector3f> points;
    std::vector<float> points_level_z;
    points.reserve(static_cast<size_t>(msg->width) * msg->height);
    points_level_z.reserve(static_cast<size_t>(msg->width) * msg->height);

    sensor_msgs::PointCloud2ConstIterator<float> iter_x(*msg, "x");
    sensor_msgs::PointCloud2ConstIterator<float> iter_y(*msg, "y");
    sensor_msgs::PointCloud2ConstIterator<float> iter_z(*msg, "z");

    for (; iter_x != iter_x.end(); ++iter_x, ++iter_y, ++iter_z) {
      const float px = *iter_x;
      const float py = *iter_y;
      const float pz = *iter_z;
      if (!isFinite3(px, py, pz)) {
        continue;
      }

      const Eigen::Vector3f p = tf * Eigen::Vector3f(px, py, pz);

      if (insideSelfBox(p.x(), p.y(), p.z())) {
        continue;
      }

      const float r_sq = p.x() * p.x() + p.y() * p.y();
      if (r_sq < range_min_sq || r_sq > range_max_sq) {
        continue;
      }

      const Eigen::Vector3f p_lvl = level_rot * p;
      points.push_back(p);
      points_level_z.push_back(p_lvl.z());
    }

    // ---- 4. local ground min-z grid over [-max_range, +max_range]^2 ------
    const float extent = std::max(0.1f, range_max);
    const float grid_res =
        std::max(0.05f, static_cast<float>(ground_grid_res_m_));
    int grid_n = static_cast<int>(std::ceil(2.0f * extent / grid_res));
    grid_n = std::max(1, std::min(grid_n, 2048));
    const float cell_size = (2.0f * extent) / static_cast<float>(grid_n);

    std::vector<float> cell_min_z(static_cast<size_t>(grid_n) * grid_n,
                                  kInfinity);

    const auto gridIndex = [&](float x, float y) -> int {
      int ix = static_cast<int>(std::floor((x + extent) / cell_size));
      int iy = static_cast<int>(std::floor((y + extent) / cell_size));
      ix = std::clamp(ix, 0, grid_n - 1);
      iy = std::clamp(iy, 0, grid_n - 1);
      return iy * grid_n + ix;
    };

    // Ground candidates: only low returns, so walls / foliage cannot drag the
    // local ground estimate upwards. Also track global median-like ground floor
    // (fallback ~-0.13 m in Husky base_link where wheels touch ground at z≈-0.132).
    const float ground_low_z = -0.50f;
    const float ground_high_z = static_cast<float>(ground_max_abs_z_m_);
    double ground_sum = 0.0;
    size_t ground_cnt = 0;
    for (size_t i = 0; i < points.size(); ++i) {
      const Eigen::Vector3f& p = points[i];
      const float pz = points_level_z[i];
      if (pz < ground_low_z || pz > ground_high_z) {
        continue;
      }
      float& cell = cell_min_z[gridIndex(p.x(), p.y())];
      if (!std::isfinite(cell)) {
        cell = pz;
      } else {
        cell = std::min(cell, pz);
      }
    }
    for (float v : cell_min_z) {
      if (std::isfinite(v)) {
        ground_sum += static_cast<double>(v);
        ++ground_cnt;
      }
    }
    const float fallback_ground_z =
        (ground_cnt > 0)
            ? static_cast<float>(ground_sum / static_cast<double>(ground_cnt))
            : -0.13f;

    // One pass of 3x3 neighbour min-fill for cells with no ground return, so
    // cells that only contain elevated points still get a ground reference.
    std::vector<float> ground_z(cell_min_z.size(), fallback_ground_z);
    for (int iy = 0; iy < grid_n; ++iy) {
      for (int ix = 0; ix < grid_n; ++ix) {
        const int idx = iy * grid_n + ix;
        float best = cell_min_z[idx];
        if (!std::isfinite(best)) {
          best = kInfinity;
          for (int dy = -1; dy <= 1; ++dy) {
            const int ny = iy + dy;
            if (ny < 0 || ny >= grid_n) {
              continue;
            }
            for (int dx = -1; dx <= 1; ++dx) {
              const int nx = ix + dx;
              if (nx < 0 || nx >= grid_n) {
                continue;
              }
              best = std::min(best, cell_min_z[ny * grid_n + nx]);
            }
          }
        }
        ground_z[idx] = std::isfinite(best) ? best : fallback_ground_z;
      }
    }

    // ---- 5./6. classify obstacles and voxel-deduplicate ------------------
    const float min_height = static_cast<float>(obstacle_min_height_m_);
    const float max_height = static_cast<float>(obstacle_max_height_m_);
    const float abs_floor = fallback_ground_z + 0.65f * min_height;
    const float leaf = std::max(0.01f, static_cast<float>(voxel_leaf_m_));

    std::vector<Eigen::Vector3f> obstacles;
    obstacles.reserve(points.size() / 4 + 64);
    std::unordered_set<int64_t> voxel_keys;
    voxel_keys.reserve(points.size() / 4 + 64);

    for (size_t i = 0; i < points.size(); ++i) {
      const Eigen::Vector3f& p = points[i];
      const float pz = points_level_z[i];
      const float local_ground_z = ground_z[gridIndex(p.x(), p.y())];
      const float height = pz - local_ground_z;
      if (height < min_height || height > max_height || pz < abs_floor) {
        continue;
      }

      const int64_t key = packVoxelKey(p.x(), p.y(), p.z(), leaf);
      if (!voxel_keys.insert(key).second) {
        continue;
      }
      obstacles.push_back(p);
    }

    // ---- 7. 360 deg clearing scan ---------------------------------------
    const int beam_count = scan_num_beams_;
    const float scan_min = static_cast<float>(scan_range_min_m_);
    const float scan_max = static_cast<float>(scan_range_max_m_);
    const float free_range = std::max(scan_min, scan_max - 0.05f);
    const float angle_increment =
        static_cast<float>(2.0 * M_PI / static_cast<double>(beam_count));

    std::vector<float> ranges(static_cast<size_t>(beam_count), free_range);
    for (const Eigen::Vector3f& p : obstacles) {
      const float r = std::hypot(p.x(), p.y());
      if (r < scan_min || r > scan_max) {
        continue;
      }
      int beam = static_cast<int>(
          std::floor((std::atan2(p.y(), p.x()) + static_cast<float>(M_PI)) /
                     angle_increment));
      beam = std::clamp(beam, 0, beam_count - 1);
      ranges[static_cast<size_t>(beam)] =
          std::min(ranges[static_cast<size_t>(beam)], r);
    }

    // ---------------------------- publish --------------------------------
    sensor_msgs::PointCloud2 cloud;
    cloud.header.frame_id = target_frame_;
    cloud.header.stamp = msg->header.stamp;
    sensor_msgs::PointCloud2Modifier modifier(cloud);
    modifier.setPointCloud2FieldsByString(1, "xyz");
    modifier.resize(obstacles.size());
    cloud.is_dense = true;

    sensor_msgs::PointCloud2Iterator<float> out_x(cloud, "x");
    sensor_msgs::PointCloud2Iterator<float> out_y(cloud, "y");
    sensor_msgs::PointCloud2Iterator<float> out_z(cloud, "z");
    for (const Eigen::Vector3f& p : obstacles) {
      *out_x = p.x();
      *out_y = p.y();
      *out_z = p.z();
      ++out_x;
      ++out_y;
      ++out_z;
    }
    obstacles_pub_.publish(cloud);

    sensor_msgs::LaserScan scan;
    scan.header.frame_id = target_frame_;
    scan.header.stamp = msg->header.stamp;
    scan.angle_min = static_cast<float>(-M_PI);
    scan.angle_max =
        scan.angle_min + static_cast<float>(beam_count - 1) * angle_increment;
    scan.angle_increment = angle_increment;
    scan.time_increment = 0.0f;
    scan.scan_time = 0.1f;
    scan.range_min = scan_min;
    scan.range_max = scan_max;
    scan.ranges = std::move(ranges);
    scan_pub_.publish(scan);
  }

  // Look up source -> target at the cloud stamp; briefly fall back to the
  // latest available transform before giving up on this cloud.
  bool lookupTransform(const std::string& source_frame, const ros::Time& stamp,
                       Eigen::Isometry3f& tf_out) {
    return lookupTransformPair(target_frame_, source_frame, stamp, tf_out);
  }

  bool lookupTransformPair(const std::string& dest_frame,
                           const std::string& source_frame,
                           const ros::Time& stamp,
                           Eigen::Isometry3f& tf_out) {
    geometry_msgs::TransformStamped tf_msg;
    const ros::Duration timeout(tf_timeout_s_);

    try {
      tf_msg =
          tf_buffer_.lookupTransform(dest_frame, source_frame, stamp, timeout);
    } catch (const tf2::TransformException& ex) {
      try {
        tf_msg = tf_buffer_.lookupTransform(dest_frame, source_frame,
                                            ros::Time(0), timeout);
      } catch (const tf2::TransformException& ex_latest) {
        ROS_WARN_THROTTLE(2.0,
                          "[ugv_lidar_obstacle_filter] tf %s -> %s failed: %s",
                          source_frame.c_str(), dest_frame.c_str(),
                          ex_latest.what());
        return false;
      }
      ROS_DEBUG_THROTTLE(2.0,
                         "[ugv_lidar_obstacle_filter] stamped tf %s -> %s "
                         "failed (%s); used latest transform.",
                         source_frame.c_str(), dest_frame.c_str(), ex.what());
    }

    const auto& t = tf_msg.transform.translation;
    const auto& q = tf_msg.transform.rotation;

    tf_out = Eigen::Isometry3f::Identity();
    tf_out.translation() = Eigen::Vector3f(static_cast<float>(t.x),
                                           static_cast<float>(t.y),
                                           static_cast<float>(t.z));

    Eigen::Quaternionf quat(static_cast<float>(q.w), static_cast<float>(q.x),
                            static_cast<float>(q.y), static_cast<float>(q.z));
    if (quat.norm() < 1e-6f) {
      quat = Eigen::Quaternionf::Identity();
    } else {
      quat.normalize();
    }
    tf_out.linear() = quat.toRotationMatrix();
    return true;
  }

  bool insideSelfBox(float x, float y, float z) const {
    return x >= static_cast<float>(self_box_x_min_) &&
           x <= static_cast<float>(self_box_x_max_) &&
           y >= static_cast<float>(self_box_y_min_) &&
           y <= static_cast<float>(self_box_y_max_) &&
           z >= static_cast<float>(self_box_z_min_) &&
           z <= static_cast<float>(self_box_z_max_);
  }

  ros::NodeHandle nh_;
  ros::Publisher obstacles_pub_;
  ros::Publisher scan_pub_;
  ros::Subscriber sub_;

  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;

  std::string input_topic_;
  std::string obstacles_topic_;
  std::string clearing_scan_topic_;
  std::string target_frame_;
  std::string level_frame_;

  double min_range_m_ = 0.55;
  double max_range_m_ = 18.0;

  double self_box_x_min_ = -0.62;
  double self_box_x_max_ = 0.62;
  double self_box_y_min_ = -0.42;
  double self_box_y_max_ = 0.42;
  double self_box_z_min_ = -0.20;
  double self_box_z_max_ = 1.00;

  double ground_grid_res_m_ = 0.50;
  double obstacle_min_height_m_ = 0.16;
  double obstacle_max_height_m_ = 1.85;
  double ground_max_abs_z_m_ = 0.35;
  double voxel_leaf_m_ = 0.08;

  int scan_num_beams_ = 720;
  double scan_range_min_m_ = 0.45;
  double scan_range_max_m_ = 18.0;

  double tf_timeout_s_ = 0.1;
};

int main(int argc, char** argv) {
  ros::init(argc, argv, "ugv_lidar_obstacle_filter");
  UgvLidarObstacleFilter node;
  node.spin();
  return 0;
}