//
// Created by lfc on 2021/2/28.
//

#include "livox_laser_simulation/livox_points_plugin.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/point_cloud2_iterator.h>
#include <gazebo/common/Events.hh>
#include <gazebo/physics/Model.hh>
#include <gazebo/physics/RayShape.hh>
#include <gazebo/physics/PhysicsEngine.hh>
#include <gazebo/physics/World.hh>
#include <gazebo/sensors/RaySensor.hh>
#include <gazebo/transport/Node.hh>
#include "livox_laser_simulation/csv_reader.hpp"
#include "livox_laser_simulation/livox_ode_multiray_shape.h"
#include <sdf/sdf_config.h>

namespace gazebo {

GZ_REGISTER_SENSOR_PLUGIN(LivoxPointsPlugin)

LivoxPointsPlugin::LivoxPointsPlugin() {}

LivoxPointsPlugin::~LivoxPointsPlugin() {
    worldUpdateConnection.reset();
}

void convertDataToRotateInfo(const std::vector<std::vector<double>> &datas, std::vector<AviaRotateInfo> &avia_infos) {
    avia_infos.reserve(datas.size());
    double deg_2_rad = M_PI / 180.0;
    for (auto &data : datas) {
        if (data.size() == 3) {
            avia_infos.emplace_back();
            avia_infos.back().time = data[0];
            avia_infos.back().azimuth = data[1] * deg_2_rad;
            avia_infos.back().zenith = data[2] * deg_2_rad - M_PI_2;  //转化成标准的右手系角度
        } else {
            ROS_INFO_STREAM("data size is not 3!");
        }
    }
}

void LivoxPointsPlugin::Load(gazebo::sensors::SensorPtr _parent, sdf::ElementPtr sdf) {
    std::vector<std::vector<double>> datas;
    std::string csv_file_name = sdf->Get<std::string>("csv_file_name");
    ROS_INFO_STREAM("load csv file name:" << csv_file_name);
    std::string resolved_csv_file_name = sdf::findFile(csv_file_name, true, true);
    if (resolved_csv_file_name.empty())
    {
        ROS_INFO_STREAM("cannot resolve csv file!" << csv_file_name << "will return !");
        return;
    }   
    if (!CsvReader::ReadCsvFile(resolved_csv_file_name, datas)) {
        ROS_INFO_STREAM("cannot get csv file!" << resolved_csv_file_name << "will return !");
        return;
    }

    
    sdfPtr = sdf;
    auto rayElem = sdfPtr->GetElement("ray");
    auto rangeElem = rayElem->GetElement("range");

    int argc = 0;
    char **argv = nullptr;
    auto curr_scan_topic = sdf->Get<std::string>("ros_topic");
    ROS_INFO_STREAM("ros topic name:" << curr_scan_topic);
    if (!ros::isInitialized()) {
        ros::init(argc, argv, curr_scan_topic, ros::init_options::NoSigintHandler);
    }
    rosNode.reset(new ros::NodeHandle);
    rosPointPub = rosNode->advertise<sensor_msgs::PointCloud2>(curr_scan_topic, 5);

    raySensor = _parent;
    auto sensor_pose = raySensor->Pose();
    SendRosTf(sensor_pose, raySensor->ParentName(), raySensor->Name());

    node = transport::NodePtr(new transport::Node());
    node->Init(raySensor->WorldName());
    scanPub = node->Advertise<msgs::LaserScanStamped>(_parent->Topic(), 50);
    aviaInfos.clear();
    convertDataToRotateInfo(datas, aviaInfos);
    ROS_INFO_STREAM("scan info size:" << aviaInfos.size());
    maxPointSize = aviaInfos.size();

    samplesStep = sdfPtr->Get<int>("samples");
    downSample = std::max(1, sdfPtr->Get<int>("downsample"));
    batchesPerScan = sdfPtr->Get<int>("batches_per_scan", 1).first;
    rangeNoiseStddev = std::max(0.0, sdfPtr->Get<double>("range_noise_stddev", 0.0).first);
    multiReturnEn = sdfPtr->Get<bool>("multi_return_en", false).first;
    const int noiseSeed = sdfPtr->Get<int>("noise_seed", 42).first;
    rng.seed(static_cast<uint32_t>(noiseSeed));
    std::string syncRefTopic = sdfPtr->Get<std::string>("sync_reference_topic", "").first;
    if (!syncRefTopic.empty() && batchesPerScan == 1) {
        externalSyncEn = true;
        syncPeriodNs = 100000000;  // 10 Hz external trigger period
        syncRefSub = rosNode->subscribe(syncRefTopic, 10, &LivoxPointsPlugin::OnSyncRef, this);
        ROS_INFO_STREAM("External sync phase-lock enabled against: " << syncRefTopic);
    }
    if (samplesStep <= 0 || maxPointSize == 0 || batchesPerScan < 1 ||
        (batchesPerScan > 1 && samplesStep % (batchesPerScan * downSample) != 0)) {
        ROS_ERROR("Aerial LiDAR requires a nonempty pattern and equal, nonempty timed batches");
        return;
    }
    samplesPerBatch = samplesStep / batchesPerScan;
    RayPlugin::Load(_parent, sdfPtr);
    laserMsg.mutable_scan()->set_frame(_parent->ParentName());
    parentEntity = this->world->EntityByName(_parent->ParentName());
    auto physics = world->Physics();
    if (batchesPerScan > 1) {
        constexpr int64_t scanPeriodNs = 100000000;  // 10 Hz
        const int64_t stepNs = std::llround(physics->GetMaxStepSize() * 1e9);
        const int64_t batchPeriodNs = scanPeriodNs / batchesPerScan;
        if (stepNs <= 0 || scanPeriodNs % batchesPerScan != 0 ||
            batchPeriodNs % stepNs != 0) {
            ROS_ERROR("MID-360 timed batch period must be a multiple of the physics step");
            return;
        }
        batchPeriod = common::Time(0, batchPeriodNs);
    }
    laserCollision = physics->CreateCollision("multiray", _parent->ParentName());
    laserCollision->SetName("ray_sensor_collision");
    laserCollision->SetRelativePose(_parent->Pose());
    laserCollision->SetInitialRelativePose(_parent->Pose());
    rayShape.reset(new gazebo::physics::LivoxOdeMultiRayShape(laserCollision));
    laserCollision->SetShape(rayShape);
    const size_t rayCount = (samplesPerBatch + downSample - 1) / downSample;
    batchAxes.resize(rayCount);
    scanReturns.reserve(rayCount * batchesPerScan);
    batchOffsets.reserve(batchesPerScan);
    rayShape->RayShapes().reserve(rayCount);
    rayShape->Load(sdfPtr);
    rayShape->Init();
    minDist = rangeElem->Get<double>("min");
    maxDist = rangeElem->Get<double>("max");
    for (size_t i = 0; i < rayCount; ++i) {
        rayShape->AddRay({minDist, 0, 0}, {maxDist, 0, 0});
    }
    if (batchesPerScan > 1 || externalSyncEn) {
        worldUpdateConnection = event::Events::ConnectWorldUpdateEnd(
            [this] { OnWorldUpdateEnd(); });
    }
}

void LivoxPointsPlugin::OnSyncRef(const sensor_msgs::CameraInfoConstPtr &msg) {
    const int64_t stampNs = static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
                            static_cast<int64_t>(msg->header.stamp.nsec);
    if (stampNs > 0 && syncPeriodNs > 0) {
        syncPhaseNs.store(stampNs % syncPeriodNs, std::memory_order_relaxed);
    }
}

void LivoxPointsPlugin::OnNewLaserScans() {
    if (batchesPerScan > 1 || externalSyncEn || !rayShape) {
        return;
    }
    const auto simTime = world->SimTime();
    SampleBatch(0U);
    PublishPoints(ros::Time(simTime.sec, simTime.nsec));

    if (scanPub && scanPub->HasConnections()) {
        msgs::Set(laserMsg.mutable_time(), simTime);
        auto *scan = laserMsg.mutable_scan();
        InitializeScan(scan);
        scanPub->Publish(laserMsg);
    }
}

void LivoxPointsPlugin::OnWorldUpdateEnd() {
    const auto stamp = world->SimTime();
    if (externalSyncEn && batchesPerScan == 1) {
        const int64_t nowNs = static_cast<int64_t>(stamp.sec) * 1000000000LL +
                              static_cast<int64_t>(stamp.nsec);
        if (nowNs <= 0) {
            return;
        }
        const int64_t phase = syncPhaseNs.load(std::memory_order_relaxed);
        if (nowNs < phase) {
            return;
        }
        const int64_t slot = (nowNs - phase) / syncPeriodNs;
        if (slot <= lastSyncFireSlot) {
            return;
        }
        lastSyncFireSlot = slot;
        SampleBatch(0U);
        PublishPoints(ros::Time(stamp.sec, stamp.nsec));
        return;
    }
    if (sampledBatch && stamp >= lastBatchTime) {
        const auto elapsed = stamp - lastBatchTime;
        if (elapsed < batchPeriod) {
            return;
        }
        if (elapsed > batchPeriod) {
            scanReturns.clear();
            batchOffsets.clear();
        }
    } else if (sampledBatch) {
        // A world reset invalidates the partial scan and restarts the pattern.
        scanReturns.clear();
        batchOffsets.clear();
        currStartIndex = 0;
    }
    if (batchOffsets.empty()) {
        firstBatchTime = stamp;
    }

    const auto offset = stamp - firstBatchTime;
    const uint32_t offsetNs = static_cast<uint32_t>(offset.sec * 1000000000ULL + offset.nsec);
    SampleBatch(offsetNs);
    batchOffsets.push_back(offsetNs);
    lastBatchTime = stamp;
    sampledBatch = true;
    if (batchOffsets.size() == static_cast<size_t>(batchesPerScan)) {
        PublishPoints(ros::Time(firstBatchTime.sec, firstBatchTime.nsec));
        batchOffsets.clear();
    }
}

void LivoxPointsPlugin::SampleBatch(uint32_t batch_offset_ns) {
    const auto offset = laserCollision->RelativePose();
    const size_t rayCount = batchAxes.size();
    for (size_t i = 0; i < rayCount; ++i) {
        const auto index = (currStartIndex + i * downSample) % maxPointSize;
        const auto &angles = aviaInfos[index];
        const ignition::math::Quaterniond rotation(0.0, angles.zenith, angles.azimuth);
        batchAxes[i] = rotation * ignition::math::Vector3d::UnitX;
        const auto axis = offset.Rot() * batchAxes[i];
        rayShape->SetRay(i, minDist * axis + offset.Pos(), maxDist * axis + offset.Pos());
    }
    currStartIndex = (currStartIndex + samplesPerBatch) % maxPointSize;
    rayShape->Trace(maxDist - minDist);

    const float noReturn = std::numeric_limits<float>::quiet_NaN();
    std::vector<double> firstRanges(rayCount, -1.0);
    std::vector<float> firstIntensities(rayCount, 0.0f);
    bool anySecondPassCandidate = false;
    constexpr double kSecondReturnClearance = 0.6;

    for (size_t i = 0; i < rayCount; ++i) {
        const double range = minDist + rayShape->Ray(i)->GetLength();
        if (!std::isfinite(range) || range <= minDist || range >= maxDist - 1e-3) {
            firstRanges[i] = -1.0;
        } else {
            firstRanges[i] = range;
            firstIntensities[i] = static_cast<float>(rayShape->GetRetro(i));
            if (multiReturnEn && range + kSecondReturnClearance + 0.5 < maxDist) {
                anySecondPassCandidate = true;
            }
        }
    }

    std::vector<double> secondRanges(rayCount, -1.0);
    std::vector<float> secondIntensities(rayCount, 0.0f);
    if (multiReturnEn && anySecondPassCandidate) {
        for (size_t i = 0; i < rayCount; ++i) {
            const auto axis = offset.Rot() * batchAxes[i];
            if (firstRanges[i] > 0.0 && firstRanges[i] + kSecondReturnClearance + 0.5 < maxDist) {
                const double startDist = firstRanges[i] + kSecondReturnClearance;
                rayShape->SetRay(i, startDist * axis + offset.Pos(), maxDist * axis + offset.Pos());
            } else {
                rayShape->SetRay(i, minDist * (-axis) + offset.Pos(), (minDist + 1e-3) * (-axis) + offset.Pos());
            }
        }
        rayShape->Trace(maxDist - minDist);
        for (size_t i = 0; i < rayCount; ++i) {
            if (firstRanges[i] <= 0.0 || firstRanges[i] + kSecondReturnClearance + 0.5 >= maxDist) {
                continue;
            }
            const double startDist = firstRanges[i] + kSecondReturnClearance;
            const double segLen = rayShape->Ray(i)->GetLength();
            const double r2 = startDist + segLen;
            if (std::isfinite(segLen) && segLen > 0.05 && r2 < maxDist - 1e-3) {
                secondRanges[i] = r2;
                secondIntensities[i] = static_cast<float>(rayShape->GetRetro(i));
            }
        }
    }

    auto applyNoise = [this](double r) -> double {
        if (rangeNoiseStddev <= 0.0) {
            return r;
        }
        const double noisy = r + rangeNoiseStddev * rangeNoiseDist(rng);
        return std::min(maxDist, std::max(minDist, noisy));
    };

    for (size_t i = 0; i < rayCount; ++i) {
        if (firstRanges[i] <= 0.0) {
            if (!multiReturnEn) {
                scanReturns.push_back({noReturn, noReturn, noReturn, noReturn, 0, 0, batch_offset_ns});
            }
            continue;
        }
        const bool hasSecond = multiReturnEn && (secondRanges[i] > 0.0);
        const uint8_t numRet = hasSecond ? 2 : 1;
        const double r1 = applyNoise(firstRanges[i]);
        const auto p1 = r1 * batchAxes[i];
        scanReturns.push_back({static_cast<float>(p1.X()), static_cast<float>(p1.Y()),
                               static_cast<float>(p1.Z()), firstIntensities[i],
                               1, numRet, batch_offset_ns});
        if (hasSecond) {
            const double r2 = applyNoise(secondRanges[i]);
            const auto p2 = r2 * batchAxes[i];
            scanReturns.push_back({static_cast<float>(p2.X()), static_cast<float>(p2.Y()),
                                   static_cast<float>(p2.Z()), secondIntensities[i],
                                   2, numRet, batch_offset_ns});
        }
    }
}

void LivoxPointsPlugin::PublishPoints(const ros::Time& stamp) {
    sensor_msgs::PointCloud2 cloud;
    cloud.header.stamp = stamp;
    cloud.header.frame_id = sdfPtr->Get<std::string>("frameName");
    cloud.height = 1;
    cloud.is_dense = multiReturnEn;
    sensor_msgs::PointCloud2Modifier layout(cloud);
    using sensor_msgs::PointField;
    if (multiReturnEn) {
        layout.setPointCloud2Fields(
            7,
            "x", 1, PointField::FLOAT32,
            "y", 1, PointField::FLOAT32,
            "z", 1, PointField::FLOAT32,
            "intensity", 1, PointField::FLOAT32,
            "return_num", 1, PointField::UINT8,
            "num_returns", 1, PointField::UINT8,
            "offset_time", 1, PointField::UINT32);
    } else if (batchOffsets.empty()) {
        layout.setPointCloud2Fields(
            4,
            "x", 1, PointField::FLOAT32,
            "y", 1, PointField::FLOAT32,
            "z", 1, PointField::FLOAT32,
            "intensity", 1, PointField::FLOAT32);
    } else {
        layout.setPointCloud2Fields(
            5,
            "x", 1, PointField::FLOAT32,
            "y", 1, PointField::FLOAT32,
            "z", 1, PointField::FLOAT32,
            "intensity", 1, PointField::FLOAT32,
            "offset_time", 1, PointField::UINT32);
    }
    layout.resize(scanReturns.size());
    sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"), z(cloud, "z");
    sensor_msgs::PointCloud2Iterator<float> intensity(cloud, "intensity");
    for (const auto &point : scanReturns) {
        *x = point.x;
        *y = point.y;
        *z = point.z;
        *intensity = point.intensity;
        ++x;
        ++y;
        ++z;
        ++intensity;
    }
    if (multiReturnEn) {
        sensor_msgs::PointCloud2Iterator<uint8_t> retNum(cloud, "return_num");
        sensor_msgs::PointCloud2Iterator<uint8_t> numRet(cloud, "num_returns");
        sensor_msgs::PointCloud2Iterator<uint32_t> offset(cloud, "offset_time");
        for (const auto &point : scanReturns) {
            *retNum = point.return_num;
            *numRet = point.num_returns;
            *offset = point.offset_time;
            ++retNum;
            ++numRet;
            ++offset;
        }
    } else if (!batchOffsets.empty()) {
        sensor_msgs::PointCloud2Iterator<uint32_t> offset(cloud, "offset_time");
        for (const auto &point : scanReturns) {
            *offset = point.offset_time;
            ++offset;
        }
    }
    rosPointPub.publish(cloud);
    scanReturns.clear();
}

void LivoxPointsPlugin::InitializeScan(msgs::LaserScan *&scan) {
    // Store the latest laser scans into laserMsg
    msgs::Set(scan->mutable_world_pose(), raySensor->Pose() + parentEntity->WorldPose());
    scan->set_angle_min(AngleMin().Radian());
    scan->set_angle_max(AngleMax().Radian());
    scan->set_angle_step(AngleResolution());
    scan->set_count(RangeCount());

    scan->set_vertical_angle_min(VerticalAngleMin().Radian());
    scan->set_vertical_angle_max(VerticalAngleMax().Radian());
    scan->set_vertical_angle_step(VerticalAngleResolution());
    scan->set_vertical_count(VerticalRangeCount());

    scan->set_range_min(RangeMin());
    scan->set_range_max(RangeMax());

    scan->clear_ranges();
    scan->clear_intensities();

    unsigned int rangeCount = RangeCount();
    unsigned int verticalRangeCount = VerticalRangeCount();

    for (unsigned int j = 0; j < verticalRangeCount; ++j) {
        for (unsigned int i = 0; i < rangeCount; ++i) {
            scan->add_ranges(0);
            scan->add_intensities(0);
        }
    }
}

ignition::math::Angle LivoxPointsPlugin::AngleMin() const {
    if (rayShape)
        return rayShape->MinAngle();
    else
        return -1;
}

ignition::math::Angle LivoxPointsPlugin::AngleMax() const {
    if (rayShape) {
        return ignition::math::Angle(rayShape->MaxAngle().Radian());
    } else
        return -1;
}

double LivoxPointsPlugin::GetRangeMin() const { return RangeMin(); }

double LivoxPointsPlugin::RangeMin() const {
    return rayShape ? minDist : -1;
}

double LivoxPointsPlugin::GetRangeMax() const { return RangeMax(); }

double LivoxPointsPlugin::RangeMax() const {
    return rayShape ? maxDist : -1;
}

double LivoxPointsPlugin::GetAngleResolution() const { return AngleResolution(); }

double LivoxPointsPlugin::AngleResolution() const { return (AngleMax() - AngleMin()).Radian() / (RangeCount() - 1); }

double LivoxPointsPlugin::GetRangeResolution() const { return RangeResolution(); }

double LivoxPointsPlugin::RangeResolution() const {
    if (rayShape)
        return rayShape->GetResRange();
    else
        return -1;
}

int LivoxPointsPlugin::GetRayCount() const { return RayCount(); }

int LivoxPointsPlugin::RayCount() const {
    if (rayShape)
        return rayShape->GetSampleCount();
    else
        return -1;
}

int LivoxPointsPlugin::GetRangeCount() const { return RangeCount(); }

int LivoxPointsPlugin::RangeCount() const {
    if (rayShape)
        return rayShape->GetSampleCount() * rayShape->GetScanResolution();
    else
        return -1;
}

int LivoxPointsPlugin::GetVerticalRayCount() const { return VerticalRayCount(); }

int LivoxPointsPlugin::VerticalRayCount() const {
    if (rayShape)
        return rayShape->GetVerticalSampleCount();
    else
        return -1;
}

int LivoxPointsPlugin::GetVerticalRangeCount() const { return VerticalRangeCount(); }

int LivoxPointsPlugin::VerticalRangeCount() const {
    if (rayShape)
        return rayShape->GetVerticalSampleCount() * rayShape->GetVerticalScanResolution();
    else
        return -1;
}

ignition::math::Angle LivoxPointsPlugin::VerticalAngleMin() const {
    if (rayShape) {
        return ignition::math::Angle(rayShape->VerticalMinAngle().Radian());
    } else
        return -1;
}

ignition::math::Angle LivoxPointsPlugin::VerticalAngleMax() const {
    if (rayShape) {
        return ignition::math::Angle(rayShape->VerticalMaxAngle().Radian());
    } else
        return -1;
}

double LivoxPointsPlugin::GetVerticalAngleResolution() const { return VerticalAngleResolution(); }

double LivoxPointsPlugin::VerticalAngleResolution() const {
    return (VerticalAngleMax() - VerticalAngleMin()).Radian() / (VerticalRangeCount() - 1);
}
void LivoxPointsPlugin::SendRosTf(const ignition::math::Pose3d &pose, const std::string &father_frame,
                                  const std::string &child_frame) {
    if (!tfBroadcaster) {
        tfBroadcaster.reset(new tf::TransformBroadcaster);
    }
    tf::Transform tf;
    auto rot = pose.Rot();
    auto pos = pose.Pos();
    tf.setRotation(tf::Quaternion(rot.X(), rot.Y(), rot.Z(), rot.W()));
    tf.setOrigin(tf::Vector3(pos.X(), pos.Y(), pos.Z()));
    // tfBroadcaster->sendTransform(
    //     tf::StampedTransform(tf, ros::Time::now(), raySensor->ParentName(), raySensor->Name()));
}

}

