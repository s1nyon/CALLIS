#ifndef CALLIS_UGV_NAV_SEMANTIC_COSTMAP_LAYER_HPP_
#define CALLIS_UGV_NAV_SEMANTIC_COSTMAP_LAYER_HPP_

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include <costmap_2d/cost_values.h>
#include <costmap_2d/layer.h>
#include <nav_msgs/OccupancyGrid.h>
#include <ros/ros.h>

namespace callis_ugv_nav
{

/**
 * @brief Convert one semantic OccupancyGrid value into a costmap_2d cost.
 *
 * The helper is pure so that the mapping can be unit-tested independently of
 * ROS and costmap_2d.  A negative occupancy value (normally -1) represents an
 * unknown semantic cell.  If unknown_cost_value is negative, the caller should
 * leave the master cell untouched; this function returns NO_INFORMATION as a
 * sentinel in that case.
 *
 * @param occ_val Semantic OccupancyGrid value, normally in [-1, 100].
 * @param lethal_threshold Values >= this threshold are treated as obstacles.
 * @param mark_lethal If true, lethal cells map to LETHAL_OBSTACLE; otherwise
 *                    they map to max_soft_cost.
 * @param max_soft_cost Soft cost ceiling, clamped to [1, 252].
 * @param unknown_cost_value Cost for negative/unknown cells. Negative means
 *                           "do not modify the master cell".
 * @param traversable_scale Multiplier for traversable values below the
 *                          lethal threshold.
 * @return The cost to write into the master costmap.
 */
uint8_t mapSemanticCellToCost(int8_t occ_val, int lethal_threshold, bool mark_lethal, int max_soft_cost,
                              int unknown_cost_value, double traversable_scale);

/**
 * @brief costmap_2d layer that projects a nav_msgs/OccupancyGrid semantic map
 *        into the master costmap.
 *
 * All parameters are read from the private namespace "~/<layer_name>" during
 * onInitialize(); no dynamic_reconfigure configuration is required.
 */
class SemanticCostmapLayer : public costmap_2d::Layer
{
public:
  SemanticCostmapLayer() = default;
  ~SemanticCostmapLayer() override = default;

  void onInitialize() override;

  void updateBounds(double robot_x, double robot_y, double robot_yaw, double* min_x, double* min_y, double* max_x,
                    double* max_y) override;

  void updateCosts(costmap_2d::Costmap2D& master_grid, int min_i, int min_j, int max_i, int max_j) override;

  void matchSize() override;
  void reset() override;

private:
  void mapCallback(const nav_msgs::OccupancyGrid::ConstPtr& msg);

  ros::Subscriber map_sub_;

  mutable std::mutex map_mutex_;
  std::shared_ptr<const nav_msgs::OccupancyGrid> map_;

  std::string map_topic_{ "/callis/ugv/costmap" };
  int lethal_threshold_{ 95 };
  bool mark_lethal_{ true };
  int max_soft_cost_{ 220 };
  int unknown_cost_value_{ 140 };
  double traversable_scale_{ 1.8 };
  bool use_maximum_{ true };
  bool first_map_only_{ false };
  bool subscribe_to_updates_{ false };
  bool fill_outside_map_{ true };
  bool map_dirty_{ true };
};

}  // namespace callis_ugv_nav

#endif  // CALLIS_UGV_NAV_SEMANTIC_COSTMAP_LAYER_HPP_