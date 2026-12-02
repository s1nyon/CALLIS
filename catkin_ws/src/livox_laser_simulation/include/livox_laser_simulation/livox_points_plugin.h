//
// Created by lfc on 2021/2/28.
//

#ifndef SRC_GAZEBO_LIVOX_POINTS_PLUGIN_H
#define SRC_GAZEBO_LIVOX_POINTS_PLUGIN_H
#include <atomic>
#include <cstdint>
#include <random>
#include <ros/node_handle.h>
#include <sensor_msgs/CameraInfo.h>
#include <tf/transform_broadcaster.h>
#include <gazebo/common/Time.hh>
#include <gazebo/plugins/RayPlugin.hh>
#include "livox_ode_multiray_shape.h"

namespace gazebo {
struct AviaRotateInfo {
    double time;
    double azimuth;
    double zenith;
};

class LivoxPointsPlugin : public RayPlugin {
 public:
    LivoxPointsPlugin();

    virtual ~LivoxPointsPlugin();

    void Load(sensors::SensorPtr _parent, sdf::ElementPtr _sdf);

 private:
    ignition::math::Angle AngleMin() const;

    ignition::math::Angle AngleMax() const;

    double GetAngleResolution() const GAZEBO_DEPRECATED(7.0);

    double AngleResolution() const;

    double GetRangeMin() const GAZEBO_DEPRECATED(7.0);

    double RangeMin() const;

    double GetRangeMax() const GAZEBO_DEPRECATED(7.0);

    double RangeMax() const;

    double GetRangeResolution() const GAZEBO_DEPRECATED(7.0);

    double RangeResolution() const;

    int GetRayCount() const GAZEBO_DEPRECATED(7.0);

    int RayCount() const;

    int GetRangeCount() const GAZEBO_DEPRECATED(7.0);

    int RangeCount() const;

    int GetVerticalRayCount() const GAZEBO_DEPRECATED(7.0);

    int VerticalRayCount() const;

    int GetVerticalRangeCount() const GAZEBO_DEPRECATED(7.0);

    int VerticalRangeCount() const;

    ignition::math::Angle VerticalAngleMin() const;

    ignition::math::Angle VerticalAngleMax() const;

    double GetVerticalAngleResolution() const GAZEBO_DEPRECATED(7.0);

    double VerticalAngleResolution() const;

 protected:
    virtual void OnNewLaserScans();

 private:
    struct RayReturn {
        float x, y, z, intensity;
        uint8_t return_num;
        uint8_t num_returns;
        uint32_t offset_time;
    };

    void SampleBatch(uint32_t batch_offset_ns);
    void OnWorldUpdateEnd();
    void OnSyncRef(const sensor_msgs::CameraInfoConstPtr& msg);
    void PublishPoints(const ros::Time& stamp);

    void InitializeScan(msgs::LaserScan*& scan);

    void SendRosTf(const ignition::math::Pose3d& pose, const std::string& father_frame, const std::string& child_frame);

    boost::shared_ptr<physics::LivoxOdeMultiRayShape> rayShape;
    gazebo::physics::CollisionPtr laserCollision;
    physics::EntityPtr parentEntity;
    transport::PublisherPtr scanPub;
    sdf::ElementPtr sdfPtr;
    msgs::LaserScanStamped laserMsg;
    transport::NodePtr node;
    gazebo::sensors::SensorPtr raySensor;
    std::vector<AviaRotateInfo> aviaInfos;

    std::shared_ptr<ros::NodeHandle> rosNode;
    ros::Publisher rosPointPub;
    ros::Subscriber syncRefSub;
    std::shared_ptr<tf::TransformBroadcaster> tfBroadcaster;
    bool externalSyncEn = false;
    int64_t syncPeriodNs = 100000000;
    std::atomic<int64_t> syncPhaseNs{0};
    int64_t lastSyncFireSlot = -1;

    int64_t samplesStep = 0;
    int64_t currStartIndex = 0;
    int64_t maxPointSize = 1000;
    int64_t downSample = 1;

    double maxDist = 400.0;
    double minDist = 0.1;
    double rangeNoiseStddev = 0.0;
    bool multiReturnEn = false;
    std::mt19937 rng{42};
    std::normal_distribution<double> rangeNoiseDist{0.0, 1.0};
    int batchesPerScan = 1;
    int64_t samplesPerBatch = 0;
    common::Time lastBatchTime;
    common::Time firstBatchTime;
    common::Time batchPeriod;
    bool sampledBatch = false;
    std::vector<ignition::math::Vector3d> batchAxes;
    std::vector<RayReturn> scanReturns;
    std::vector<uint32_t> batchOffsets;
    event::ConnectionPtr worldUpdateConnection;
};

}  // namespace gazebo

#endif  // SRC_GAZEBO_LIVOX_POINTS_PLUGIN_H
