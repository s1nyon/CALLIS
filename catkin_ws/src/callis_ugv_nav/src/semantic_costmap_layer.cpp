#include "callis_ugv_nav/semantic_costmap_layer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <mutex>
#include <string>

#include <pluginlib/class_list_macros.h>

namespace callis_ugv_nav
{
namespace
{
bool isValidSemanticMap(const nav_msgs::OccupancyGrid& map)
{
  if (map.info.width == 0 || map.info.height == 0)
  {
    return false;
  }
  if (!std::isfinite(map.info.resolution) || map.info.resolution <= 0.0)
  {
    return false;
  }

  const std::size_t expected_size =
      static_cast<std::size_t>(map.info.width) * static_cast<std::size_t>(map.info.height);
  return map.data.size() >= expected_size;
}
}  // namespace

uint8_t mapSemanticCellToCost(int8_t occ_val, int lethal_threshold, bool mark_lethal, int max_soft_cost,
                              int unknown_cost_value, double traversable_scale)
{
  const int soft_cap = std::max(1, std::min(252, max_soft_cost));

  if (occ_val < 0)
  {
    if (unknown_cost_value < 0)
    {
      // The caller must leave the master cell untouched.
      return costmap_2d::NO_INFORMATION;
    }
    return static_cast<uint8_t>(std::max(0, std::min(255, unknown_cost_value)));
  }

  if (occ_val >= lethal_threshold)
  {
    return mark_lethal ? costmap_2d::LETHAL_OBSTACLE : static_cast<uint8_t>(soft_cap);
  }

  // Treat lowest-cost Road cells (occ_val <= 1) as FREE_SPACE (0) so mapped
  // roads are strictly preferred over any soft terrain or unknown space.
  if (occ_val <= 1)
  {
    return costmap_2d::FREE_SPACE;
  }

  const double scaled = static_cast<double>(occ_val) * traversable_scale;
  if (!std::isfinite(scaled) || scaled <= 0.0)
  {
    return 0;
  }
  if (scaled >= static_cast<double>(soft_cap))
  {
    return static_cast<uint8_t>(soft_cap);
  }

  const long rounded = std::lround(scaled);
  return static_cast<uint8_t>(std::max(0L, std::min(static_cast<long>(soft_cap), rounded)));
}

void SemanticCostmapLayer::onInitialize()
{
  ros::NodeHandle private_nh("~/" + name_);

  private_nh.param("enabled", enabled_, true);
  private_nh.param<std::string>("map_topic", map_topic_, "/callis/ugv/costmap");
  private_nh.param("lethal_threshold", lethal_threshold_, 95);
  private_nh.param("mark_lethal", mark_lethal_, true);
  private_nh.param("max_soft_cost", max_soft_cost_, 220);
  private_nh.param("unknown_cost_value", unknown_cost_value_, 140);
  private_nh.param("traversable_scale", traversable_scale_, 1.8);
  private_nh.param("use_maximum", use_maximum_, true);
  private_nh.param("first_map_only", first_map_only_, false);
  private_nh.param("subscribe_to_updates", subscribe_to_updates_, false);
  private_nh.param("fill_outside_map", fill_outside_map_, true);

  max_soft_cost_ = std::max(1, std::min(252, max_soft_cost_));

  // Stay current even before the first UAV semantic map arrives so move_base
  // can operate immediately on 3D VLP-16 obstacles in live air-ground runs.
  current_ = true;
  map_dirty_ = true;

  ros::NodeHandle nh;
  map_sub_ = nh.subscribe(map_topic_, 1, &SemanticCostmapLayer::mapCallback, this);

  ROS_INFO_STREAM("SemanticCostmapLayer '" << name_ << "' subscribed to '" << map_topic_
                                           << "' (lethal_threshold=" << lethal_threshold_
                                           << ", mark_lethal=" << std::boolalpha << mark_lethal_
                                           << ", max_soft_cost=" << max_soft_cost_
                                           << ", unknown_cost_value=" << unknown_cost_value_
                                           << ", traversable_scale=" << traversable_scale_
                                           << ", use_maximum=" << use_maximum_
                                           << ", first_map_only=" << first_map_only_
                                           << ", subscribe_to_updates=" << subscribe_to_updates_ << ")");
}

void SemanticCostmapLayer::mapCallback(const nav_msgs::OccupancyGrid::ConstPtr& msg)
{
  if (!msg)
  {
    return;
  }

  std::lock_guard<std::mutex> lock(map_mutex_);
  if (first_map_only_ && map_)
  {
    return;
  }

  map_ = std::make_shared<const nav_msgs::OccupancyGrid>(*msg);
  map_dirty_ = true;
  current_ = true;
}

void SemanticCostmapLayer::updateBounds(double /*robot_x*/, double /*robot_y*/, double /*robot_yaw*/, double* min_x,
                                        double* min_y, double* max_x, double* max_y)
{
  if (!enabled_)
  {
    return;
  }
  if (min_x == nullptr || min_y == nullptr || max_x == nullptr || max_y == nullptr)
  {
    return;
  }

  std::shared_ptr<const nav_msgs::OccupancyGrid> map;
  bool dirty = false;
  {
    std::lock_guard<std::mutex> lock(map_mutex_);
    map = map_;
    dirty = map_dirty_;
    map_dirty_ = false;
  }

  if (!map || !isValidSemanticMap(*map))
  {
    return;
  }

  const costmap_2d::Costmap2D* master_grid = layered_costmap_ != nullptr ? layered_costmap_->getCostmap() : nullptr;
  const bool is_rolling = layered_costmap_ != nullptr && layered_costmap_->isRolling();

  if (master_grid != nullptr && master_grid->getSizeInCellsX() > 0 && master_grid->getSizeInCellsY() > 0)
  {
    const double master_min_x = master_grid->getOriginX();
    const double master_min_y = master_grid->getOriginY();
    const double master_max_x = master_min_x + master_grid->getSizeInMetersX();
    const double master_max_y = master_min_y + master_grid->getSizeInMetersY();

    if (is_rolling || (fill_outside_map_ && dirty))
    {
      *min_x = std::min(*min_x, master_min_x);
      *min_y = std::min(*min_y, master_min_y);
      *max_x = std::max(*max_x, master_max_x);
      *max_y = std::max(*max_y, master_max_y);
      return;
    }

    const double resolution = map->info.resolution;
    double semantic_min_x = std::max(map->info.origin.position.x, master_min_x);
    double semantic_min_y = std::max(map->info.origin.position.y, master_min_y);
    double semantic_max_x = std::min(map->info.origin.position.x + static_cast<double>(map->info.width) * resolution,
                                     master_max_x);
    double semantic_max_y = std::min(map->info.origin.position.y + static_cast<double>(map->info.height) * resolution,
                                     master_max_y);
    if (semantic_min_x > semantic_max_x || semantic_min_y > semantic_max_y)
    {
      return;
    }
    *min_x = std::min(*min_x, semantic_min_x);
    *min_y = std::min(*min_y, semantic_min_y);
    *max_x = std::max(*max_x, semantic_max_x);
    *max_y = std::max(*max_y, semantic_max_y);
    return;
  }

  const double resolution = map->info.resolution;
  *min_x = std::min(*min_x, map->info.origin.position.x);
  *min_y = std::min(*min_y, map->info.origin.position.y);
  *max_x = std::max(*max_x, map->info.origin.position.x + static_cast<double>(map->info.width) * resolution);
  *max_y = std::max(*max_y, map->info.origin.position.y + static_cast<double>(map->info.height) * resolution);
}

void SemanticCostmapLayer::updateCosts(costmap_2d::Costmap2D& master_grid, int min_i, int min_j, int max_i, int max_j)
{
  if (!enabled_)
  {
    return;
  }

  std::shared_ptr<const nav_msgs::OccupancyGrid> map;
  {
    std::lock_guard<std::mutex> lock(map_mutex_);
    map = map_;
  }

  if (!map || !isValidSemanticMap(*map))
  {
    return;
  }

  const int master_width = static_cast<int>(master_grid.getSizeInCellsX());
  const int master_height = static_cast<int>(master_grid.getSizeInCellsY());
  if (master_width <= 0 || master_height <= 0)
  {
    return;
  }

  min_i = std::max(0, std::min(min_i, master_width));
  min_j = std::max(0, std::min(min_j, master_height));
  max_i = std::max(0, std::min(max_i, master_width));
  max_j = std::max(0, std::min(max_j, master_height));
  if (min_i >= max_i || min_j >= max_j)
  {
    return;
  }

  const nav_msgs::MapMetaData& info = map->info;
  const double resolution = info.resolution;
  const double origin_x = info.origin.position.x;
  const double origin_y = info.origin.position.y;
  const std::size_t semantic_width = static_cast<std::size_t>(info.width);
  const std::size_t semantic_height = static_cast<std::size_t>(info.height);

  for (int j = min_j; j < max_j; ++j)
  {
    for (int i = min_i; i < max_i; ++i)
    {
      double wx = 0.0;
      double wy = 0.0;
      master_grid.mapToWorld(static_cast<unsigned int>(i), static_cast<unsigned int>(j), wx, wy);

      const double gx_d = std::floor((wx - origin_x) / resolution);
      const double gy_d = std::floor((wy - origin_y) / resolution);

      int8_t occ_val = -1;
      if (std::isfinite(gx_d) && std::isfinite(gy_d) && gx_d >= 0.0 && gy_d >= 0.0 &&
          gx_d < static_cast<double>(semantic_width) && gy_d < static_cast<double>(semantic_height))
      {
        const std::size_t gx = static_cast<std::size_t>(gx_d);
        const std::size_t gy = static_cast<std::size_t>(gy_d);
        occ_val = map->data[gy * semantic_width + gx];
      }

      if (occ_val < 0 && unknown_cost_value_ < 0)
      {
        continue;
      }

      const uint8_t sem_cost =
          mapSemanticCellToCost(occ_val, lethal_threshold_, mark_lethal_, max_soft_cost_, unknown_cost_value_,
                                traversable_scale_);
      const uint8_t master_cost = master_grid.getCost(static_cast<unsigned int>(i), static_cast<unsigned int>(j));

      uint8_t merged_cost = sem_cost;
      if (master_cost == costmap_2d::NO_INFORMATION)
      {
        merged_cost = sem_cost;
      }
      else if (use_maximum_)
      {
        merged_cost = std::max(master_cost, sem_cost);
      }

      master_grid.setCost(static_cast<unsigned int>(i), static_cast<unsigned int>(j), merged_cost);
    }
  }
}

void SemanticCostmapLayer::matchSize()
{
  // This layer has no master-grid-sized buffers to resize.
}

void SemanticCostmapLayer::reset()
{
  std::lock_guard<std::mutex> lock(map_mutex_);
  map_dirty_ = true;
  current_ = true;
}

}  // namespace callis_ugv_nav

PLUGINLIB_EXPORT_CLASS(callis_ugv_nav::SemanticCostmapLayer, costmap_2d::Layer)