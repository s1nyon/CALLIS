#ifndef CALLIS_RVIZ_PLUGINS_HOLO_POINT_CLOUD_DISPLAY_H
#define CALLIS_RVIZ_PLUGINS_HOLO_POINT_CLOUD_DISPLAY_H

#include <QObject>

#ifndef Q_MOC_RUN

#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <std_msgs/Empty.h>

#include <rviz/display.h>
#include <rviz/properties/bool_property.h>
#include <rviz/properties/color_property.h>
#include <rviz/properties/enum_property.h>
#include <rviz/properties/float_property.h>
#include <rviz/properties/int_property.h>
#include <rviz/properties/ros_topic_property.h>

#include <OgreAxisAlignedBox.h>
#include <OgreHardwareVertexBuffer.h>
#include <OgreMaterial.h>
#include <OgreQuaternion.h>
#include <OgreSceneNode.h>
#include <OgreVector3.h>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#endif  // Q_MOC_RUN

namespace callis_rviz_plugins
{

class HoloPointCloudRenderable;

struct HoloVertex
{
  float x;
  float y;
  float z;
  uint32_t color;
};

#ifndef Q_MOC_RUN
static_assert(sizeof(HoloVertex) == 16, "HoloVertex must be exactly 16 bytes");
#endif

struct TileKey
{
  int64_t tx;
  int64_t ty;

  bool operator<(const TileKey& other) const
  {
    if (tx != other.tx)
      return tx < other.tx;
    return ty < other.ty;
  }
};

struct TileEntry
{
  Ogre::SceneNode* node = nullptr;
  HoloPointCloudRenderable* renderable = nullptr;
  sensor_msgs::PointCloud2::ConstPtr last_msg;
  std::string real_frame;
  Ogre::Vector3 position = Ogre::Vector3::ZERO;
  Ogre::Quaternion orientation = Ogre::Quaternion::IDENTITY;
  size_t point_count = 0;
};

class HoloPointCloudDisplay : public rviz::Display
{
  Q_OBJECT

public:
  HoloPointCloudDisplay();
  ~HoloPointCloudDisplay() override;

  void reset() override;

protected:
  void onInitialize() override;
  void onEnable() override;
  void onDisable() override;
  void fixedFrameChanged() override;

private Q_SLOTS:
  void updateTopic();
  void requestSync();
  void requestSyncIfEmpty();
  void rebuildAllTiles();
  void updateVisualParams();
  void updateStatus();

private:
  void incomingMessage(const sensor_msgs::PointCloud2::ConstPtr& msg);
  void clearAllTiles();
  void destroyTile(TileEntry& tile);
  void rebuildTile(TileEntry& tile);
  bool lookupTileTransform(TileEntry& tile);
  void ensureDisplayMaterial();
  std::vector<HoloVertex> buildVertices(const sensor_msgs::PointCloud2& msg,
                                        const Ogre::Vector3& position,
                                        const Ogre::Quaternion& orientation) const;
  void elevationRgb(float t, uint8_t& r, uint8_t& g, uint8_t& b) const;

  Ogre::MaterialPtr display_material_;

  ros::Subscriber sub_;
  ros::Publisher sync_pub_;

  std::map<TileKey, TileEntry> tiles_;
  int64_t current_generation_ = 0;
  bool tiled_mode_ = false;

  rviz::RosTopicProperty* topic_property_ = nullptr;
  rviz::BoolProperty* unreliable_property_ = nullptr;
  rviz::IntProperty* queue_size_property_ = nullptr;
  rviz::EnumProperty* color_mode_property_ = nullptr;
  rviz::FloatProperty* splat_radius_property_ = nullptr;
  rviz::FloatProperty* min_pixel_size_property_ = nullptr;
  rviz::FloatProperty* energy_gain_property_ = nullptr;
  rviz::FloatProperty* gaussian_sigma_property_ = nullptr;
  rviz::FloatProperty* chroma_boost_property_ = nullptr;
  rviz::BoolProperty* depth_check_property_ = nullptr;
  rviz::ColorProperty* flat_color_property_ = nullptr;
  rviz::FloatProperty* z_min_property_ = nullptr;
  rviz::FloatProperty* z_max_property_ = nullptr;
};

}  // namespace callis_rviz_plugins

#endif  // CALLIS_RVIZ_PLUGINS_HOLO_POINT_CLOUD_DISPLAY_H
