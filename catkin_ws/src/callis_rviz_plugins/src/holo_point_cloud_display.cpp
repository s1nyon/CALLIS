#include "holo_point_cloud_display.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <QColor>
#include <QString>
#include <QTimer>

#include <pluginlib/class_list_macros.hpp>

#include <ros/console.h>
#include <ros/message_traits.h>
#include <ros/package.h>
#include <ros/transport_hints.h>

#include <rviz/display_context.h>
#include <rviz/frame_manager.h>
#include <rviz/properties/status_property.h>

#include <OgreAxisAlignedBox.h>
#include <OgreCamera.h>
#include <OgreException.h>
#include <OgreGpuProgramParams.h>
#include <OgreHardwareBufferManager.h>
#include <OgreMaterialManager.h>
#include <OgreMath.h>
#include <OgrePass.h>
#include <OgreRenderOperation.h>
#include <OgreRenderQueue.h>
#include <OgreResourceGroupManager.h>
#include <OgreSceneManager.h>
#include <OgreSimpleRenderable.h>
#include <OgreTechnique.h>
#include <OgreVertexIndexData.h>

namespace callis_rviz_plugins
{

namespace
{

const char kResourceGroup[] = "CallisHolo";
const char kBaseMaterialName[] = "callis/HoloGaussianSplat";

inline uint32_t readU32(const uint8_t* p, bool big_endian)
{
  uint32_t value = 0;
  std::memcpy(&value, p, sizeof(value));
  if (big_endian)
  {
    value = ((value & 0x000000FFu) << 24) | ((value & 0x0000FF00u) << 8) |
            ((value & 0x00FF0000u) >> 8) | ((value & 0xFF000000u) >> 24);
  }
  return value;
}

inline float readF32(const uint8_t* p, bool big_endian)
{
  const uint32_t bits = readU32(p, big_endian);
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

inline uint8_t clampByte(int value)
{
  if (value < 0)
    return 0;
  if (value > 255)
    return 255;
  return static_cast<uint8_t>(value);
}

inline uint32_t packColour(uint8_t r, uint8_t g, uint8_t b, uint8_t a, bool argb_layout)
{
  if (argb_layout)
  {
    return (static_cast<uint32_t>(a) << 24) | (static_cast<uint32_t>(r) << 16) |
           (static_cast<uint32_t>(g) << 8) | static_cast<uint32_t>(b);
  }
  return (static_cast<uint32_t>(a) << 24) | (static_cast<uint32_t>(b) << 16) |
         (static_cast<uint32_t>(g) << 8) | static_cast<uint32_t>(r);
}

}  // namespace

class HoloPointCloudRenderable : public Ogre::SimpleRenderable
{
public:
  explicit HoloPointCloudRenderable(const std::string& material_name) : radius_(0.05f)
  {
    setMaterial(material_name);
    setRenderQueueGroup(Ogre::RENDER_QUEUE_6);
    setCastShadows(false);
    setVisible(false);

    mRenderOp.operationType = Ogre::RenderOperation::OT_POINT_LIST;
    mRenderOp.useIndexes = false;
    mRenderOp.indexData = nullptr;
    mRenderOp.vertexData = new Ogre::VertexData();
    mRenderOp.vertexData->vertexStart = 0;
    mRenderOp.vertexData->vertexCount = 0;

    Ogre::VertexDeclaration* declaration = mRenderOp.vertexData->vertexDeclaration;
    declaration->addElement(0, 0, Ogre::VET_FLOAT3, Ogre::VES_POSITION);
    declaration->addElement(0, 12, Ogre::VertexElement::getBestColourVertexElementType(),
                            Ogre::VES_DIFFUSE);

    reserveVertices(256);
  }

  ~HoloPointCloudRenderable() override
  {
    delete mRenderOp.vertexData;
    mRenderOp.vertexData = nullptr;
  }

  void setPoints(const std::vector<HoloVertex>& points)
  {
    const size_t count = points.size();
    mRenderOp.vertexData->vertexStart = 0;
    mRenderOp.vertexData->vertexCount = count;

    if (count == 0)
    {
      mBox.setNull();
      radius_ = 0.05f;
      setVisible(false);
      if (getParentSceneNode())
        getParentSceneNode()->needUpdate();
      return;
    }

    if (vertex_buffer_.isNull() || vertex_buffer_->getNumVertices() < count)
      reserveVertices(count);

    const size_t vertex_size = mRenderOp.vertexData->vertexDeclaration->getVertexSize(0);
    vertex_buffer_->writeData(0, count * vertex_size, points.data(), true);

    Ogre::Vector3 min_point(points[0].x, points[0].y, points[0].z);
    Ogre::Vector3 max_point = min_point;
    for (size_t i = 1; i < count; ++i)
    {
      const HoloVertex& pt = points[i];
      min_point.x = std::min(min_point.x, pt.x);
      min_point.y = std::min(min_point.y, pt.y);
      min_point.z = std::min(min_point.z, pt.z);
      max_point.x = std::max(max_point.x, pt.x);
      max_point.y = std::max(max_point.y, pt.y);
      max_point.z = std::max(max_point.z, pt.z);
    }

    mBox.setExtents(min_point, max_point);
    // OGRE MovableObject::getBoundingRadius() is measured from the parent
    // node's local origin, not mBox.getCenter(); using boundingRadiusFromAABB
    // guarantees far tiles are never mis-culled by sphere checks while keeping
    // the tight 8 m x 8 m mBox intact for exact AABB frustum culling.
    radius_ = std::max<Ogre::Real>(Ogre::Math::boundingRadiusFromAABB(mBox), 0.05f);
    setVisible(true);

    if (getParentSceneNode())
      getParentSceneNode()->needUpdate();
  }

  Ogre::Real getBoundingRadius() const override
  {
    return radius_;
  }

  Ogre::Real getSquaredViewDepth(const Ogre::Camera* camera) const override
  {
    if (mBox.isNull())
      return 0.0f;
    Ogre::Vector3 center = mBox.getCenter();
    if (mParentNode)
      center = mParentNode->_getFullTransform() * center;
    return (center - camera->getDerivedPosition()).squaredLength();
  }

private:
  void reserveVertices(size_t count)
  {
    size_t capacity = vertex_buffer_.isNull() ? 256 : vertex_buffer_->getNumVertices();
    if (capacity == 0)
      capacity = 256;
    while (capacity < count)
      capacity *= 2;

    const size_t vertex_size = mRenderOp.vertexData->vertexDeclaration->getVertexSize(0);
    vertex_buffer_ = Ogre::HardwareBufferManager::getSingleton().createVertexBuffer(
        vertex_size, capacity, Ogre::HardwareBuffer::HBU_DYNAMIC_WRITE_ONLY_DISCARDABLE);
    mRenderOp.vertexData->vertexBufferBinding->setBinding(0, vertex_buffer_);
  }

  Ogre::HardwareVertexBufferSharedPtr vertex_buffer_;
  Ogre::Real radius_;
};

HoloPointCloudDisplay::HoloPointCloudDisplay()
{
  topic_property_ = new rviz::RosTopicProperty(
      "Topic", QString(),
      QString::fromStdString(ros::message_traits::datatype<sensor_msgs::PointCloud2>()),
      "sensor_msgs/PointCloud2 topic to render (supports single clouds and tiled streams).",
      this, SLOT(updateTopic()), this);

  unreliable_property_ = new rviz::BoolProperty(
      "Unreliable", false, "Use best-effort (unreliable) transport hints.", this,
      SLOT(updateTopic()), this);

  queue_size_property_ = new rviz::IntProperty(
      "Queue Size", 64, "ROS subscriber queue size (use >=64 for tiled streaming).", this,
      SLOT(updateTopic()), this);
  queue_size_property_->setMin(1);
  queue_size_property_->setMax(1000);

  color_mode_property_ = new rviz::EnumProperty(
      "Color Mode", "RGB8", "How the incoming points are colored.", this,
      SLOT(rebuildAllTiles()), this);
  color_mode_property_->addOption("RGB8", 0);
  color_mode_property_->addOption("Holo Elevation", 1);
  color_mode_property_->addOption("Flat Color", 2);

  splat_radius_property_ = new rviz::FloatProperty(
      "Splat Radius (m)", 0.075f, "World-space Gaussian splat radius in meters.", this,
      SLOT(updateVisualParams()), this);
  splat_radius_property_->setMin(0.01f);
  splat_radius_property_->setMax(2.0f);

  min_pixel_size_property_ = new rviz::FloatProperty(
      "Min Pixel Size", 1.3f,
      "Minimum splat radius in screen pixels (prevents far-view aliasing/disappearing).", this,
      SLOT(updateVisualParams()), this);
  min_pixel_size_property_->setMin(0.0f);
  min_pixel_size_property_->setMax(10.0f);

  energy_gain_property_ = new rviz::FloatProperty(
      "Energy Gain", 0.055f, "Additive splat energy gain.", this, SLOT(updateVisualParams()),
      this);
  energy_gain_property_->setMin(0.005f);
  energy_gain_property_->setMax(2.0f);

  gaussian_sigma_property_ = new rviz::FloatProperty(
      "Gaussian Sigma", 0.42f, "Normalized Gaussian falloff sigma for each splat.", this,
      SLOT(updateVisualParams()), this);
  gaussian_sigma_property_->setMin(0.10f);
  gaussian_sigma_property_->setMax(1.5f);

  chroma_boost_property_ = new rviz::FloatProperty(
      "Chroma Boost", 1.28f, "Saturation boost applied to point colors.", this,
      SLOT(updateVisualParams()), this);
  chroma_boost_property_->setMin(0.5f);
  chroma_boost_property_->setMax(2.5f);

  depth_check_property_ = new rviz::BoolProperty(
      "Depth Check", true, "Test splats against the depth buffer (depth_write stays off).", this,
      SLOT(updateVisualParams()), this);

  flat_color_property_ = new rviz::ColorProperty(
      "Flat Color", QColor(0, 245, 255), "Color used in Flat Color mode.", this,
      SLOT(rebuildAllTiles()), this);

  z_min_property_ = new rviz::FloatProperty(
      "Z Min (m)", -0.5f, "Elevation mapped to the bottom of the color ramp.", this,
      SLOT(rebuildAllTiles()), this);

  z_max_property_ = new rviz::FloatProperty(
      "Z Max (m)", 14.0f, "Elevation mapped to the top of the color ramp.", this,
      SLOT(rebuildAllTiles()), this);
}

HoloPointCloudDisplay::~HoloPointCloudDisplay()
{
  sub_.shutdown();
  sync_pub_.shutdown();
  clearAllTiles();

  if (!display_material_.isNull())
  {
    Ogre::MaterialManager::getSingleton().remove(display_material_->getHandle());
    display_material_.setNull();
  }
}

void HoloPointCloudDisplay::onInitialize()
{
  ensureDisplayMaterial();
  updateVisualParams();

  if (display_material_.isNull())
    setStatus(rviz::StatusProperty::Error, "Holo", "Failed to initialize holographic material");
}

void HoloPointCloudDisplay::onEnable()
{
  Display::onEnable();
  updateTopic();
}

void HoloPointCloudDisplay::onDisable()
{
  sub_.shutdown();
  sync_pub_.shutdown();
  clearAllTiles();
  Display::onDisable();
}

void HoloPointCloudDisplay::reset()
{
  Display::reset();
  clearAllTiles();
  current_generation_ = 0;
  tiled_mode_ = false;
  requestSync();
}

void HoloPointCloudDisplay::fixedFrameChanged()
{
  rebuildAllTiles();
}

void HoloPointCloudDisplay::ensureDisplayMaterial()
{
  if (!display_material_.isNull())
    return;

  static std::once_flag resource_paths_registered;
  std::call_once(resource_paths_registered, []() {
    const std::string package_path = ros::package::getPath("callis_rviz_plugins");
    Ogre::ResourceGroupManager& resource_manager = Ogre::ResourceGroupManager::getSingleton();

    if (!resource_manager.resourceGroupExists(kResourceGroup))
      resource_manager.createResourceGroup(kResourceGroup);

    if (!package_path.empty())
    {
      resource_manager.addResourceLocation(
          package_path + "/ogre_media/materials/glsl150", "FileSystem", kResourceGroup, false);
      resource_manager.addResourceLocation(
          package_path + "/ogre_media/materials/glsl120", "FileSystem", kResourceGroup, false);
      resource_manager.addResourceLocation(
          package_path + "/ogre_media/materials/scripts150", "FileSystem", kResourceGroup, false);
    }
    else
    {
      ROS_WARN("callis_rviz_plugins: could not resolve package path for ogre_media");
    }

    try
    {
      resource_manager.initialiseResourceGroup(kResourceGroup);
    }
    catch (const Ogre::Exception& e)
    {
      ROS_WARN_STREAM("callis_rviz_plugins: failed to initialise '" << kResourceGroup
                                                                    << "': " << e.what());
    }
  });

  static std::atomic<uint64_t> material_counter(0);
  std::ostringstream mat_name;
  mat_name << kBaseMaterialName << "_" << material_counter.fetch_add(1);

  Ogre::MaterialPtr base =
      Ogre::MaterialManager::getSingleton().getByName(kBaseMaterialName, kResourceGroup);
  if (!base.isNull())
  {
    display_material_ = base->clone(mat_name.str(), true, kResourceGroup);
  }
  else
  {
    ROS_WARN_STREAM("callis_rviz_plugins: base material '" << kBaseMaterialName
                                                           << "' not found, using plain additive");
    display_material_ =
        Ogre::MaterialManager::getSingleton().create(mat_name.str(), kResourceGroup);
    Ogre::Pass* pass = display_material_->getTechnique(0)->getPass(0);
    pass->setLightingEnabled(false);
    pass->setDepthWriteEnabled(false);
    pass->setSceneBlending(Ogre::SBT_ADD);
  }

  if (!display_material_.isNull())
    display_material_->load();
}

void HoloPointCloudDisplay::updateTopic()
{
  sub_.shutdown();
  sync_pub_.shutdown();
  clearAllTiles();
  current_generation_ = 0;
  tiled_mode_ = false;

  if (!isEnabled())
    return;

  const std::string topic = topic_property_->getString().toStdString();
  if (topic.empty())
  {
    setStatus(rviz::StatusProperty::Warn, "Topic", "No topic set");
    return;
  }

  int queue_size = queue_size_property_->getInt();
  if (queue_size < 1)
    queue_size = 1;
  if (queue_size > 1000)
    queue_size = 1000;

  ros::TransportHints hints = ros::TransportHints().tcpNoDelay();
  if (unreliable_property_->getBool())
    hints = hints.unreliable();

  sub_ = update_nh_.subscribe(topic, static_cast<uint32_t>(queue_size),
                              &HoloPointCloudDisplay::incomingMessage, this, hints);

  sync_pub_ = update_nh_.advertise<std_msgs::Empty>(topic + "/sync_request", 1, false);

  requestSync();
  QTimer::singleShot(350, this, SLOT(requestSyncIfEmpty()));

  setStatus(rviz::StatusProperty::Ok, "Topic",
            QString("Subscribed to %1").arg(QString::fromStdString(topic)));
  updateStatus();
}

void HoloPointCloudDisplay::requestSync()
{
  if (!isEnabled() || !sync_pub_)
    return;

  std_msgs::Empty message;
  sync_pub_.publish(message);
}

void HoloPointCloudDisplay::requestSyncIfEmpty()
{
  if (tiles_.empty())
    requestSync();
}

void HoloPointCloudDisplay::clearAllTiles()
{
  for (auto& entry : tiles_)
    destroyTile(entry.second);
  tiles_.clear();
}

void HoloPointCloudDisplay::destroyTile(TileEntry& tile)
{
  if (tile.node && tile.renderable)
    tile.node->detachObject(tile.renderable);

  if (tile.renderable)
  {
    delete tile.renderable;
    tile.renderable = nullptr;
  }

  if (tile.node)
  {
    if (scene_node_)
      scene_node_->removeChild(tile.node);
    if (scene_manager_)
      scene_manager_->destroySceneNode(tile.node);
    tile.node = nullptr;
  }

  tile.last_msg.reset();
  tile.point_count = 0;
}

bool HoloPointCloudDisplay::lookupTileTransform(TileEntry& tile)
{
  if (!tile.last_msg || !tile.node || !context_)
    return false;

  std::string frame = tile.real_frame;
  if (frame.empty())
    frame = context_->getFixedFrame().toStdString();

  Ogre::Vector3 position = Ogre::Vector3::ZERO;
  Ogre::Quaternion orientation = Ogre::Quaternion::IDENTITY;

  bool ok = context_->getFrameManager()->getTransform(frame, tile.last_msg->header.stamp,
                                                      position, orientation);
  if (!ok)
    ok = context_->getFrameManager()->getTransform(frame, ros::Time(0), position, orientation);
  if (!ok)
    return false;

  tile.position = position;
  tile.orientation = orientation;
  tile.node->setPosition(position);
  tile.node->setOrientation(orientation);
  return true;
}

void HoloPointCloudDisplay::incomingMessage(const sensor_msgs::PointCloud2::ConstPtr& msg)
{
  if (!msg || !isEnabled() || display_material_.isNull())
    return;

  const std::string frame_id = msg->header.frame_id;
  std::string real_frame = frame_id;
  bool has_tile = false;
  int64_t generation = 0;
  int64_t tile_x = 0;
  int64_t tile_y = 0;

  const std::size_t hash_pos = frame_id.find('#');
  if (hash_pos != std::string::npos)
  {
    const std::string candidate_frame = frame_id.substr(0, hash_pos);
    const std::string suffix = frame_id.substr(hash_pos + 1);
    long long parsed_gen = 0;
    long long parsed_tx = 0;
    long long parsed_ty = 0;
    if (!candidate_frame.empty() &&
        std::sscanf(suffix.c_str(), "g=%lld,tx=%lld,ty=%lld", &parsed_gen, &parsed_tx,
                    &parsed_ty) == 3)
    {
      real_frame = candidate_frame;
      generation = static_cast<int64_t>(parsed_gen);
      tile_x = static_cast<int64_t>(parsed_tx);
      tile_y = static_cast<int64_t>(parsed_ty);
      has_tile = true;
    }
  }

  if (real_frame.empty())
    real_frame = context_->getFixedFrame().toStdString();

  TileKey key;
  if (has_tile)
  {
    if (generation < current_generation_)
      return;

    if (generation > current_generation_)
    {
      clearAllTiles();
      current_generation_ = generation;
    }

    tiled_mode_ = true;
    key = TileKey{tile_x, tile_y};
  }
  else
  {
    if (tiled_mode_)
    {
      clearAllTiles();
      tiled_mode_ = false;
      current_generation_ = 0;
    }
    key = TileKey{std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::min()};
  }

  const std::size_t point_count =
      static_cast<std::size_t>(msg->width) * static_cast<std::size_t>(msg->height);
  if (point_count == 0)
  {
    auto it = tiles_.find(key);
    if (it != tiles_.end())
    {
      destroyTile(it->second);
      tiles_.erase(it);
    }
    updateStatus();
    if (context_)
      context_->queueRender();
    return;
  }

  Ogre::Vector3 position = Ogre::Vector3::ZERO;
  Ogre::Quaternion orientation = Ogre::Quaternion::IDENTITY;
  bool have_tf = context_->getFrameManager()->getTransform(real_frame, msg->header.stamp,
                                                           position, orientation);
  if (!have_tf)
  {
    have_tf =
        context_->getFrameManager()->getTransform(real_frame, ros::Time(0), position, orientation);
  }
  if (!have_tf)
  {
    setStatus(rviz::StatusProperty::Warn, "Transform",
              QString("No transform from %1").arg(QString::fromStdString(real_frame)));
    return;
  }
  deleteStatus("Transform");

  TileEntry& tile = tiles_[key];
  if (!tile.node)
    tile.node = scene_node_->createChildSceneNode();

  tile.position = position;
  tile.orientation = orientation;
  tile.node->setPosition(position);
  tile.node->setOrientation(orientation);

  if (!tile.renderable)
  {
    tile.renderable = new HoloPointCloudRenderable(display_material_->getName());
    tile.node->attachObject(tile.renderable);
  }

  tile.last_msg = msg;
  tile.real_frame = real_frame;

  rebuildTile(tile);
  updateStatus();
  if (context_)
    context_->queueRender();
}

void HoloPointCloudDisplay::rebuildTile(TileEntry& tile)
{
  if (!tile.renderable || !tile.last_msg)
    return;

  const std::vector<HoloVertex> vertices =
      buildVertices(*tile.last_msg, tile.position, tile.orientation);
  tile.point_count = vertices.size();
  tile.renderable->setPoints(vertices);
}

void HoloPointCloudDisplay::rebuildAllTiles()
{
  for (auto& entry : tiles_)
  {
    TileEntry& tile = entry.second;
    if (!tile.last_msg)
      continue;
    if (tile.node)
      lookupTileTransform(tile);
    rebuildTile(tile);
  }

  updateStatus();
  if (context_)
    context_->queueRender();
}

void HoloPointCloudDisplay::updateVisualParams()
{
  if (!display_material_.isNull() && display_material_->getNumTechniques() > 0)
  {
    Ogre::Technique* technique = display_material_->getTechnique(0);
    if (technique && technique->getNumPasses() > 0)
    {
      Ogre::Pass* pass = technique->getPass(0);
      const Ogre::Real splat_radius = splat_radius_property_->getFloat();
      const Ogre::Real min_pixel_radius = min_pixel_size_property_->getFloat();

      if (pass->hasGeometryProgram())
      {
        try
        {
          Ogre::GpuProgramParametersSharedPtr params = pass->getGeometryProgramParameters();
          if (!params.isNull())
          {
            params->setNamedConstant("splat_radius", splat_radius);
            params->setNamedConstant("min_pixel_radius", min_pixel_radius);
          }
        }
        catch (const Ogre::Exception&)
        {
        }
      }

      if (pass->hasFragmentProgram())
      {
        try
        {
          Ogre::GpuProgramParametersSharedPtr params = pass->getFragmentProgramParameters();
          if (!params.isNull())
          {
            params->setNamedConstant("energy_gain",
                                     static_cast<Ogre::Real>(energy_gain_property_->getFloat()));
            params->setNamedConstant(
                "gaussian_sigma", static_cast<Ogre::Real>(gaussian_sigma_property_->getFloat()));
            params->setNamedConstant("chroma_boost",
                                     static_cast<Ogre::Real>(chroma_boost_property_->getFloat()));
          }
        }
        catch (const Ogre::Exception&)
        {
        }
      }

      pass->setDepthCheckEnabled(depth_check_property_->getBool());
      pass->setDepthWriteEnabled(false);
      pass->setSceneBlending(Ogre::SBT_ADD);
    }
  }

  if (context_)
    context_->queueRender();
}

void HoloPointCloudDisplay::updateStatus()
{
  if (!isEnabled())
    return;

  if (tiles_.empty())
  {
    setStatus(rviz::StatusProperty::Warn, "Holo", "Waiting for point cloud...");
    return;
  }

  size_t total_points = 0;
  for (const auto& entry : tiles_)
    total_points += entry.second.point_count;

  if (tiled_mode_)
  {
    setStatus(rviz::StatusProperty::Ok, "Holo",
              QString("%1 tiles · %2 splats (gen %3)")
                  .arg(static_cast<qulonglong>(tiles_.size()))
                  .arg(static_cast<qulonglong>(total_points))
                  .arg(static_cast<qlonglong>(current_generation_)));
  }
  else
  {
    setStatus(rviz::StatusProperty::Ok, "Holo",
              QString("%1 splats").arg(static_cast<qulonglong>(total_points)));
  }
}

std::vector<HoloVertex> HoloPointCloudDisplay::buildVertices(
    const sensor_msgs::PointCloud2& msg,
    const Ogre::Vector3& position,
    const Ogre::Quaternion& orientation) const
{
  std::vector<HoloVertex> vertices;
  if (msg.width == 0 || msg.height == 0 || msg.point_step == 0 || msg.data.empty())
    return vertices;

  int x_offset = -1;
  int y_offset = -1;
  int z_offset = -1;
  int rgb_offset = -1;
  bool rgb_is_rgba = false;

  for (const sensor_msgs::PointField& field : msg.fields)
  {
    if (field.name == "x" && field.datatype == sensor_msgs::PointField::FLOAT32)
      x_offset = static_cast<int>(field.offset);
    else if (field.name == "y" && field.datatype == sensor_msgs::PointField::FLOAT32)
      y_offset = static_cast<int>(field.offset);
    else if (field.name == "z" && field.datatype == sensor_msgs::PointField::FLOAT32)
      z_offset = static_cast<int>(field.offset);
    else if ((field.name == "rgb" || field.name == "rgba") &&
             (field.datatype == sensor_msgs::PointField::FLOAT32 ||
              field.datatype == sensor_msgs::PointField::UINT32))
    {
      rgb_offset = static_cast<int>(field.offset);
      rgb_is_rgba = (field.name == "rgba");
    }
  }

  const int point_step = static_cast<int>(msg.point_step);
  if (x_offset < 0 || y_offset < 0 || z_offset < 0)
    return vertices;
  if (x_offset + 4 > point_step || y_offset + 4 > point_step || z_offset + 4 > point_step)
    return vertices;
  if (rgb_offset >= 0 && rgb_offset + 4 > point_step)
    rgb_offset = -1;

  const bool big_endian = msg.is_bigendian != 0;
  const size_t total = static_cast<size_t>(msg.width) * static_cast<size_t>(msg.height);
  const size_t row_step = msg.row_step > 0 ? static_cast<size_t>(msg.row_step)
                                           : static_cast<size_t>(msg.width) * msg.point_step;
  const uint8_t* data = msg.data.data();
  vertices.reserve(total);

  const bool argb_layout =
      Ogre::VertexElement::getBestColourVertexElementType() == Ogre::VET_COLOUR_ARGB;
  const int color_mode = color_mode_property_->getOptionInt();

  const float z_min = z_min_property_->getFloat();
  const float z_max = z_max_property_->getFloat();
  const float z_span = z_max - z_min;

  int flat_r = 0;
  int flat_g = 245;
  int flat_b = 255;
  int flat_a = 255;
  flat_color_property_->getColor().getRgb(&flat_r, &flat_g, &flat_b, &flat_a);
  const uint8_t fallback_r = clampByte(flat_r);
  const uint8_t fallback_g = clampByte(flat_g);
  const uint8_t fallback_b = clampByte(flat_b);
  const uint8_t fallback_a = clampByte(flat_a);

  for (size_t i = 0; i < total; ++i)
  {
    const size_t row = i / msg.width;
    const size_t col = i % msg.width;
    const size_t base_offset = row * row_step + col * static_cast<size_t>(point_step);
    if (base_offset + static_cast<size_t>(point_step) > msg.data.size())
      break;

    const uint8_t* point = data + base_offset;
    const float x = readF32(point + x_offset, big_endian);
    const float y = readF32(point + y_offset, big_endian);
    const float z = readF32(point + z_offset, big_endian);

    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
      continue;

    uint8_t r = fallback_r;
    uint8_t g = fallback_g;
    uint8_t b = fallback_b;
    uint8_t a = fallback_a;

    if (color_mode == 1)
    {
      const Ogre::Vector3 world = orientation * Ogre::Vector3(x, y, z) + position;
      float t = 0.5f;
      if (z_span > 1e-6f)
        t = (world.z - z_min) / z_span;
      elevationRgb(t, r, g, b);
      a = 255;
    }
    else if (color_mode == 0 && rgb_offset >= 0)
    {
      const uint32_t packed = readU32(point + rgb_offset, big_endian);
      r = static_cast<uint8_t>((packed >> 16) & 0xFFu);
      g = static_cast<uint8_t>((packed >> 8) & 0xFFu);
      b = static_cast<uint8_t>(packed & 0xFFu);
      a = 255;
      if (rgb_is_rgba)
      {
        const uint8_t alpha = static_cast<uint8_t>((packed >> 24) & 0xFFu);
        if (alpha > 0)
          a = alpha;
      }
    }

    HoloVertex vertex;
    vertex.x = x;
    vertex.y = y;
    vertex.z = z;
    vertex.color = packColour(r, g, b, a, argb_layout);
    vertices.push_back(vertex);
  }

  return vertices;
}

void HoloPointCloudDisplay::elevationRgb(float t, uint8_t& r, uint8_t& g, uint8_t& b) const
{
  static const float stops[6] = {0.0f, 0.16f, 0.36f, 0.60f, 0.82f, 1.0f};
  static const int colours[6][3] = {{168, 42, 14},  {252, 138, 12}, {248, 216, 20},
                                    {18, 224, 92},  {16, 168, 248}, {142, 68, 250}};

  if (t < 0.0f)
    t = 0.0f;
  if (t > 1.0f)
    t = 1.0f;

  int index = 0;
  while (index < 4 && t > stops[index + 1])
    ++index;

  const float span = stops[index + 1] - stops[index];
  float u = span > 1e-6f ? (t - stops[index]) / span : 0.0f;
  u = std::max(0.0f, std::min(1.0f, u));

  r = clampByte(static_cast<int>(colours[index][0] +
                                 u * (colours[index + 1][0] - colours[index][0]) + 0.5f));
  g = clampByte(static_cast<int>(colours[index][1] +
                                 u * (colours[index + 1][1] - colours[index][1]) + 0.5f));
  b = clampByte(static_cast<int>(colours[index][2] +
                                 u * (colours[index + 1][2] - colours[index][2]) + 0.5f));
}

}  // namespace callis_rviz_plugins

PLUGINLIB_EXPORT_CLASS(callis_rviz_plugins::HoloPointCloudDisplay, rviz::Display)
