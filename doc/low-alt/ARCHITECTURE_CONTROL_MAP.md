# CALLIS `low-alt` 架构全景控制手册（Architecture Control Map）

> **文档定位**：本手册是项目负责人的**全局控制面板**，也是全仓唯一权威的 **`low-alt` 跨节点 ROS 话题、TF 坐标系、分层边界、持久化文件格式与启动预设登记表**。  
> **配套红线（见 [AGENTS.md](../../AGENTS.md)）**：
> - **改实现随便 AI，改契约必须经过用户同意**：任何对 `callis_core` 契约、`.npz`/JSON 持久化格式、包依赖方向的变更必须先获用户批准。
> - **禁止 AI 私自发明或暗中修改话题名**：任何跨节点 ROS 话题的新增、删除、重命名或坐标系/类型变更必须先获用户同意并同步更新本手册。

---

## 1. 四层单向架构与包边界

只允许**上层调用下层**，禁止跨层逆向依赖或同层私自互挖内部实现。未来突破研究范式（例如用开放词汇 3D 场景图替代稠密体素图）时，只需在 **Layer 2 / Layer 3** 替换模块，**Layer 0 / Layer 1** 保持零侵入稳定运行。

```mermaid
flowchart TB
    subgraph L3["Layer 3 · 任务决策、协同调度与人机交互"]
        NAV_C["callis_ugv_nav<br/>ugv_nav_node · air_ground_coordinator<br/>uav_scout_executor · move_base"]
        RECON["callis_active_recon + callis_vlm<br/>active_recon_node · recon_controller<br/>Web Console (:8088) · Qwen Client"]
        SR_WEB["callis_satellite_roads<br/>SAM-Road 路网规划 · Demo Web (:8087)"]
    end

    subgraph L2["Layer 2 · 世界表达与地图服务"]
        FUS["callis_semantic_fusion_3d<br/>live_semantic_fusion (0.08 m)<br/>live_map_engine · ugv_coop_layer · C++ 子图重拼"]
        SBX["callis_semantic_sandbox<br/>sandbox_query (局部体素查询与渲染)"]
        TRAV["callis_ugv_nav/traversability_grid<br/>2.5D 语义代价图 + semantic_costmap_layer (C++)"]
    end

    subgraph L1["Layer 1 · 传感仿真、定位、语义感知与底盘/飞控执行"]
        SIM["callis_sim + livox_laser_simulation<br/>Gazebo · PX4 SITL · Husky · align_uav_odom"]
        LIO["callis_lio_mapping<br/>FAST-LIO2 + lio_gnss_fusion_node<br/>C++17 Eigen LDLT + 反向子图回环"]
        PLAN["callis_uav_local_planning<br/>SUPER 三维避障 · pointcloud_odom_adapter<br/>super_px4_bridge"]
        SEG["callis_road_segmentation<br/>UAV ConvNeXt-CLIP FPN v3<br/>UGV SegFormer-B0"]
        LOC["callis_ugv_nav/ugv_map_localizer (C++)<br/>零真值 4-DoF Cross-View ICP (reg)"]
    end

    subgraph L0["Layer 0 · 唯一真相源与冻结契约（零 ROS 依赖）"]
        CORE["callis_core<br/>taxonomy.yaml (类别/色表/先验)<br/>geometry.py (SO3/SE3/21-bit 体素键/16B点云)<br/>contracts.py (SCHEMA_VERSION=1 · 坐标系 · JSON契约)"]
    end

    L3 --> L2
    L2 --> L1
    L3 --> L1
    L3 & L2 & L1 --> L0
```

### 包职责边界速查

| 层级 | 包名 | 应该做什么 | 不应该做什么 |
| --- | --- | --- | --- |
| **L0** | `callis_core` | 唯一语义词表、坐标系常量、SO(3)/SE(3)/体素键数学、16B 点云编解码、冻结 JSON 契约 | 严禁导入 `rospy` 或任何业务包 |
| **L1** | `callis_sim` | Gazebo 世界/模型/SDF 渲染、PX4/Husky 启动、RViz 机器人模型显示 | 不包含导航或建图算法 |
| **L1** | `callis_lio_mapping` | `FAST-LIO2` 桥接 + 异步 GNSS 位姿图 + 4-DoF 回环 + C++17 稀疏求解 | 不碰语义分割或路径规划 |
| **L1** | `callis_uav_local_planning` | `SUPER` 局部三维避障、坐标适配、`PX4` 桥接与航点喂送 | 不决定高层任务目的地 |
| **L1** | `callis_road_segmentation` | UAV/UGV 二维语义推理（输出 `class_id` + `confidence`） | 不做三维融合或导航状态机 |
| **L2** | `callis_semantic_fusion_3d` | UAV+UGV 三维增量语义建图、子图重拼、分块推送与 `.npz` 导出 | 不包含 UGV 控制或 VLM 提示词 |
| **L2** | `callis_semantic_sandbox` | 面向高层的只读三维语义空间查询与渲染视图 | 不修改主地图状态 |
| **L3** | `callis_ugv_nav` | UGV 跨视角定位（`reg`）、2.5D 语义代价图、`move_base` 桥接与空地走廊调度 | 不重造三维融合引擎 |
| **L3** | `callis_active_recon` / `callis_vlm` | 空洞/视点规划、Qwen VLM/LLM 决策循环与 `:8088` 控制台 | 不侵入底层飞控或定位 |
| **L3** | `callis_satellite_roads` | 卫星路网提取、全局路线规划与 `:8087` 交互台 | 不直接控制无人机飞控 |

---

## 2. 运行态进程分布（宿主机 vs Docker 容器）

`low-alt` 采用 **`host_network=true` 共享 ROS Master（`127.0.0.1:11311`）** 架构：仿真与 C++ ROS 节点跑在容器 `callis-low-alt-sitl` 内，需要宿主机 CUDA GPU 或独立 Python 依赖的节点跑在宿主机。

| 运行位置 | 进程 / 节点 | 所属包 | 关键职责 |
| --- | --- | --- | --- |
| **Docker 容器** | `gazebo` + `px4` + `mavros` | `callis_sim` / `px4` | 物理仿真、传感器模拟与飞控接口 |
| **Docker 容器** | `align_uav_odom` | `callis_sim` | 对齐 PX4 本地系与 `callis_map` |
| **Docker 容器** | `livox_timed_bridge` + `laserMapping` | `callis_lio_mapping` / `.fast_lio` | MID-360 点云时间戳桥接 + `FAST-LIO2` 里程计 |
| **Docker 容器** | `lio_gnss_fusion_node` | `callis_lio_mapping` | 异步 GNSS 位姿图（C++17 Eigen LDLT）+ 子图回环 |
| **Docker 容器** | `pointcloud_odom_adapter` + `super_planner` + `super_px4_bridge` | `callis_uav_local_planning` / `.super` | `callis_map` 适配 + 三维避障规划 + PX4 轨迹跟踪 |
| **Docker 容器** | `ugv_map_localizer`（C++） | `callis_ugv_nav` | Husky 零真值 4-DoF Cross-View ICP 定位（`reg`） |
| **Docker 容器** | `ugv_lidar_obstacle_filter` + `move_base`（含 `SemanticCostmapLayer` + TEB） | `callis_ugv_nav` | VLP-16 近场障碍滤波 + 2.5D 语义代价图导航控制 |
| **Docker 容器** | `rviz_robot_markers` + `rviz`（可选） | `callis_sim` / `callis_rviz_plugins` | 3D 机器人模型与全息点云可视化 |
| **宿主机（GPU）** | `live_semantic_segmentation.py` | `callis_road_segmentation` | UAV `ConvNeXt-CLIP FPN v3` 实时语义分割 |
| **宿主机（GPU）** | `live_ugv_segformer.py` | `callis_road_segmentation` | UGV `SegFormer-B0` 实时语义分割（协同补盲） |
| **宿主机** | `live_semantic_fusion.py` | `callis_semantic_fusion_3d` | 0.08 m 三维语义建图、C++ 子图重拼、分块推送、NPZ 导出 |
| **宿主机** | `ugv_nav_node.py` + `uav_scout_executor.py` | `callis_ugv_nav` | 代价图生成、空地协同状态机、`move_base` 桥接、UAV 探路执行 |
| **宿主机** | `sam_road_demo_web.py`（`:8087`） | `callis_satellite_roads` | 卫星路网交互选点与全局路网发布 |
| **宿主机** | `active_recon_node.py`（`:8088`，与 `ugv_scout` 互斥） | `callis_active_recon` | 主动补扫状态机、VLM 决策与 Web 控制台 |

---

## 3. 权威 ROS 话题登记表（Topic Registry）

> **硬约束**：下表为当前 `low-alt` 全部有效跨节点 ROS 话题清单。**任何新增/改名/改消息类型或改坐标系，必须先获用户批准并同步修订本表。**

### 3.1 端到端数据流总图

```mermaid
flowchart LR
    subgraph SENS["传感器原始流"]
        S1["/uav/lidar/points<br/>/uav/rgb/image_raw/compressed<br/>/mavros/global_position/raw/fix"]
        S2["/velodyne_points · /odometry/filtered<br/>/ugv/rgb/image_raw/compressed"]
    end

    subgraph LIO_FLOW["UAV 定位与避障"]
        S1 --> FL["FAST-LIO2<br/>/Odometry · /cloud_registered"]
        FL --> LG["lio_gnss_fusion_node<br/>/callis/lio_gnss/{odometry,keyframe_poses,stats}"]
        LG --> SUP["SUPER + super_px4_bridge<br/>/callis/super/{odom,cloud,goal,pos_cmd,bridge_state}"]
    end

    subgraph SEM_FLOW["空地语义建图"]
        S1 --> USEG["UAV ConvNeXt<br/>/uav/semantic_segmentation/{class_id,confidence}"]
        S2 --> GSEG["UGV SegFormer<br/>/ugv/semantic_segmentation/{class_id,confidence}"]
        FL & LG & USEG & GSEG --> FUS["live_semantic_fusion<br/>/callis/live/{semantic_map,semantic_map_ugv,<br/>semantic_map_viz,uav_prior_tiles,uav_pose}"]
    end

    subgraph UGV_FLOW["UGV 零真值定位与协同导航"]
        FUS -- "/callis/live/uav_prior_tiles" --> ULOC["ugv_map_localizer (reg)<br/>/callis/ugv/{pose,registered_cloud,localization_stats}"]
        ULOC -- "/callis/ugv/registered_cloud" --> FUS
        FUS -- "/callis/live/semantic_map_ugv" --> UNAV["ugv_nav_node<br/>/callis/ugv/{costmap,status,global_path}"]
        ULOC -- "/callis/ugv/pose" --> UNAV
        UNAV -- "/move_base_simple/goal" --> MB["move_base (TEB) → /cmd_vel"]
        UNAV -- "/callis/active_recon/mission" --> SCOUT["uav_scout_executor → /callis/super/goal"]
    end
```

### 3.2 UAV 定位、避障与飞控话题

| 话题名 | 消息类型 | 坐标系 | 生产者 | 消费者 | 用途 |
| --- | --- | --- | --- | --- | --- |
| `/uav/lidar/points` | `sensor_msgs/PointCloud2` | `uav/lidar_link` | Gazebo Livox 插件 | `livox_timed_bridge` | 原始 3D 雷达点云 |
| `/uav/lidar/points_custom` | `livox_ros_driver/CustomMsg` | `uav/lidar_link` | `livox_timed_bridge` | `FAST-LIO2` | 带逐点时间偏移的 Livox 格式 |
| `/mavros/global_position/raw/fix` | `sensor_msgs/NavSatFix` | WGS84 | `mavros` | `lio_gnss_fusion_node` | 单点 GNSS 经纬高 |
| `/Odometry` | `nav_msgs/Odometry` | `camera_init` | `FAST-LIO2` | `lio_gnss_fusion_node`、`live_semantic_fusion`、`pointcloud_odom_adapter` | 原始 LIO 位姿 |
| `/cloud_registered` | `sensor_msgs/PointCloud2` | `camera_init` | `FAST-LIO2` | `live_semantic_fusion`、`pointcloud_odom_adapter` | 原始去畸变配准点云 |
| `/callis/lio_gnss/odometry` | `nav_msgs/Odometry` | `callis_map` | `lio_gnss_fusion_node` | `live_semantic_fusion`、`pointcloud_odom_adapter` | 水平对齐消漂移 UAV 位姿 |
| `/callis/lio_gnss/keyframe_poses` | `std_msgs/String` (JSON) | `callis_map` | `lio_gnss_fusion_node` | `live_semantic_fusion` | 全量优化后关键帧位姿表（触发子图重拼） |
| `/callis/lio_gnss/stats` | `std_msgs/String` (JSON) | — | `lio_gnss_fusion_node` | `pointcloud_odom_adapter`、`super_px4_bridge`、监控脚本 | 优化耗时、回环数、退化标志 |
| `/callis/super/odom` | `nav_msgs/Odometry` | `callis_map` | `pointcloud_odom_adapter` | `super_planner`、`super_px4_bridge`、`uav_scout_executor`、`active_recon_node` | SUPER 规划系里程计 |
| `/callis/super/cloud` | `sensor_msgs/PointCloud2` | `callis_map` | `pointcloud_odom_adapter` | `super_planner` | SUPER 避障局部点云 |
| `/callis/super/goal` | `geometry_msgs/PoseStamped` | `callis_map` | `super_waypoint_feeder` / `uav_scout_executor` / `active_recon_node` | `super_planner` | UAV 三维避障航点目标 |
| `/callis/super/pos_cmd` | `quadrotor_msgs/PositionCommand` | `callis_map` | `super_planner` | `super_px4_bridge` | 高频位置/速度/加速度指令 |
| `/callis/super/bridge_state` | `std_msgs/String` (JSON) | — | `super_px4_bridge` | `super_waypoint_feeder`、`uav_scout_executor`、`active_recon_node` | 飞控就绪/到达/安全状态 |
| `/callis/super/land_trigger` | `std_msgs/Empty` | — | `super_waypoint_feeder` / `active_recon_node` | `super_px4_bridge` | 触发安全降落 |
| `/mavros/setpoint_raw/local` | `mavros_msgs/PositionTarget` | `uav/odom` | `super_px4_bridge` | `mavros` / PX4 | 飞控本地系控制目标 |
| `/mavros/odometry/out` & `/mavros/vision_pose/pose` | `Odometry` / `PoseStamped` | `uav/odom` | `super_px4_bridge`（`px4_vision_fusion:=true` 时） | `mavros` / PX4 EKF2 | 外部视觉位姿融合输入 |

### 3.3 二维语义分割与三维语义建图话题

| 话题名 | 消息类型 | 坐标系 | 生产者 | 消费者 | 用途 |
| --- | --- | --- | --- | --- | --- |
| `/uav/rgb/image_raw/compressed` & `/uav/rgb/camera_info` | `CompressedImage` / `CameraInfo` | `uav/rgb_optical_frame` | Gazebo 相机 | `live_semantic_segmentation`、`live_semantic_fusion` | UAV 相机图像与内参 |
| `/uav/semantic_segmentation/{class_id,confidence}` | `sensor_msgs/Image` (`mono8`) | `uav/rgb_optical_frame` | `live_semantic_segmentation` | `live_semantic_fusion` | UAV 逐像素语义类别 ID（0–8）与置信度（0–255） |
| `/ugv/rgb/image_raw/compressed` & `/ugv/rgb/camera_info` | `CompressedImage` / `CameraInfo` | `ugv_rgb_optical_frame` | Gazebo Husky 相机 | `live_ugv_segformer`、`live_semantic_fusion` | UGV 相机图像与内参 |
| `/ugv/semantic_segmentation/{class_id,confidence}` | `sensor_msgs/Image` (`mono8`) | `ugv_rgb_optical_frame` | `live_ugv_segformer` | `live_semantic_fusion` | UGV 逐像素语义类别 ID 与置信度 |
| `/callis/live/semantic_map` | `sensor_msgs/PointCloud2` (`xyz+rgb`) | `callis_map` | `live_semantic_fusion` | `active_recon_node`、RViz | 全量着色三维语义点云（0.5 Hz） |
| `/callis/live/semantic_map_ugv` | `sensor_msgs/PointCloud2` (**16B `xyz+label`**) | `callis_map` | `live_semantic_fusion` | `ugv_nav_node` | UGV 高度带 `[-1.2, 2.3] m` 去重语义点云（0.15 m） |
| `/callis/live/semantic_map_viz` | `sensor_msgs/PointCloud2` (分块全息) | `callis_map` | `live_semantic_fusion` | `HoloPointCloudDisplay` (RViz) | 增量分块全息渲染流（5 Hz） |
| `/callis/live/semantic_map_source_viz` | `sensor_msgs/PointCloud2` | `callis_map` | `live_semantic_fusion` | RViz | 空地来源着色（UAV 蓝 / UGV 橙 / 联合绿） |
| `/callis/live/uav_prior_tiles` | `sensor_msgs/PointCloud2` | `callis_map` | `live_semantic_fusion` | `ugv_map_localizer` | 纯 UAV 几何先验分块（防 UGV 自反馈漂移） |
| `/callis/live/uav_prior_tiles/sync_request` | `std_msgs/Empty` | — | `ugv_map_localizer` | `live_semantic_fusion` | 请求重发先验分块 |
| `/callis/live/uav_pose` | `geometry_msgs/PoseStamped` | `callis_map` | `live_semantic_fusion` | `ugv_map_localizer`、`ugv_nav_node`、`sam_road_demo_web`、`rviz_robot_markers` | 20 Hz 统一 UAV 位姿 |
| `/callis/live/trajectory` & `/callis/live/trajectory_beads` | `nav_msgs/Path` / `Marker` | `callis_map` | `live_semantic_fusion` | RViz | UAV 实时飞行轨迹 |
| `/callis/live/stats` | `std_msgs/String` (JSON) | — | `live_semantic_fusion` | 监控 / 控制台 | 体素数、重拼耗时、帧率统计 |

### 3.4 UGV 零真值定位、导航、协同侦察与交互话题

| 话题名 | 消息类型 | 坐标系 | 生产者 | 消费者 | 用途 |
| --- | --- | --- | --- | --- | --- |
| `/velodyne_points` | `sensor_msgs/PointCloud2` | `velodyne` | Gazebo VLP-16 | `ugv_map_localizer`、`ugv_lidar_obstacle_filter` | UGV 16 线 3D 雷达点云 |
| `/odometry/filtered` | `nav_msgs/Odometry` | `odom` | Husky EKF | `ugv_map_localizer`、`move_base` | UGV 轮式+IMU 局部里程计 |
| `/callis/ugv/pose` | `geometry_msgs/PoseStamped` | `callis_map` | `ugv_map_localizer` (`reg`) / `align_ugv_odom` (`gt`) | `ugv_nav_node`、`live_semantic_fusion`、`uav_scout_executor`、`sam_road_demo_web`、`rviz_robot_markers` | UGV 全局定位位姿 |
| `/callis/ugv/registered_cloud` | `sensor_msgs/PointCloud2` | `callis_map` | `ugv_map_localizer` | `live_semantic_fusion` | 门控通过的 UGV 配准关键帧点云（空地写回） |
| `/callis/ugv/localization_stats` | `std_msgs/String` (JSON) | — | `ugv_map_localizer` | `ugv_nav_node`、监控脚本 | `locked`、RMSE、拒绝率、重锁次数、发布关键帧数 |
| `/callis/ugv/costmap` | `nav_msgs/OccupancyGrid` | `callis_map` | `ugv_nav_node` | `SemanticCostmapLayer` (`move_base`)、RViz | 2.5D 语义可通行代价图（`0..100, -1=unknown`） |
| `/callis/ugv/global_path` | `nav_msgs/Path` | `callis_map` | `ugv_nav_node` | RViz | 规划全局路径 |
| `/callis/ugv/goal` | `geometry_msgs/PoseStamped` | `callis_map` | `sam_road_demo_web` / `active_recon_node` / CLI | `ugv_nav_node` | UGV 坐标目标下发 |
| `/callis/ugv/mission` & `/callis/ugv/command` | `std_msgs/String` | — | `active_recon_node` / `sam_road_demo_web` / CLI | `ugv_nav_node` | UGV 自然语言任务 / 控制指令（`stop/resume/return`） |
| `/callis/ugv/status` | `std_msgs/String` (JSON) | — | `ugv_nav_node` | `sam_road_demo_web`、`active_recon_node`、监控脚本 | UGV 状态机（`IDLE/PLANNING/WAITING_UAV_SCOUT/NAVIGATING/ARRIVED/FAILED/STOPPED`） |
| `/move_base_simple/goal` / `/move_base/cancel` / `/move_base/status` | `PoseStamped` / `GoalID` / `GoalStatusArray` | `callis_map` | `ugv_nav_node` ↔ `move_base` | `move_base` ↔ `ugv_nav_node` | ROS 导航栈调度接口 |
| `/ugv/obstacles_cloud` & `/ugv/clearing_scan` | `PointCloud2` / `LaserScan` | `base_link` | `ugv_lidar_obstacle_filter` | `move_base` 局部代价图 | 近场动态避障点云与清除扫描 |
| `/cmd_vel` | `geometry_msgs/Twist` | `base_link` | `move_base` (TEB) | Husky 控制器 | UGV 线速度/角速度执行指令 |
| `/callis/active_recon/mission` | `std_msgs/String` (JSON) | `callis_map` | `ugv_nav_node` / `sam_road_demo_web` | `uav_scout_executor` | UAV 走廊探路/路网航点任务 |
| `/callis/active_recon/status` | `std_msgs/String` (JSON) | — | `uav_scout_executor` / `active_recon_node` | `ugv_nav_node`、`sam_road_demo_web` | UAV 探路或主动补扫状态 |
| `/callis/sam_road/uav_global_route` | `std_msgs/String` (JSON) | `callis_map` | `ugv_nav_node` / `sam_road_demo_web` | `sam_road_demo_web` / RViz | SAM-Road 卫星路网全局规划结果 |
| `/callis/vlm/mission` & `/callis/vlm/command` | `std_msgs/String` | — | Web Console (`:8088`) | `active_recon_node` | VLM 主动补扫任务与控制指令 |

---

## 4. 权威 TF 坐标系树

```mermaid
flowchart TD
    MAP["callis_map<br/>(水平 ENU 世界系，锚定 UAV 起飞点，Z 向上)"]
    MAP -->|"align_uav_odom"| UODOM["uav/odom<br/>(PX4 本地起飞系)"]
    MAP -->|"static T_base_lidar (live_semantic_fusion)"| CAMINIT["camera_init<br/>(FAST-LIO 初始系，继承 MID-360 20° 前倾)"]
    MAP -->|"ugv_map_localizer (reg 4-DoF ICP)<br/>或 align_ugv_odom (gt)"| GODOM["odom<br/>(Husky 轮式 EKF 里程计系)"]
    UODOM -->|"mavros"| UBASE["uav/base_link"]
    UBASE -->|"static (sensor_frames_low_alt.json)"| ULIDAR["uav/lidar_link (20° 前倾)"]
    UBASE -->|"static (sensor_frames_low_alt.json)"| URGB["uav/rgb_camera_link (30° 前下视)"]
    URGB -->|"static optical_quaternion_xyzw"| UOPT["uav/rgb_optical_frame"]
    GODOM -->|"husky EKF"| GBASE["base_link (Husky 底盘)"]
    GBASE -->|"husky URDF"| VLP["velodyne (VLP-16)"]
    GBASE -->|"husky URDF"| GOPT["ugv_rgb_optical_frame"]
```

**核心外参真相源**：[sensor_frames_low_alt.json](../../catkin_ws/src/callis_sim/config/sensor_frames_low_alt.json)（由 `render_callis_sdf.py --profile low_alt` 与 `live_extrinsics.py` 共同读取，严禁在其他节点硬编码外参）。

---

## 5. 冻结数据契约与持久化文件格式（改前必经用户同意）

### 5.1 Layer 0 `callis_core` 契约

- **语义类别表（[taxonomy.yaml](../../catkin_ws/src/callis_core/config/taxonomy.yaml)）**：`0=Unknown`, `1=Road(preferred)`, `2=Building(lethal)`, `3=Vegetation(lethal)`, `4=Grass(caution)`, `5=Sidewalk(secondary)`, `6=Terrain(moderate)`, `7=Vehicle(lethal)`, `8=Other(caution)`, `255=ignore`。
- **21-bit 体素键（[geometry.py](../../catkin_ws/src/callis_core/src/callis_core/geometry.py)）**：`offset = 1 << 20`，`key = ((ix + offset) << 42) | ((iy + offset) << 21) | (iz + offset)`（覆盖 ±83 km @ 0.08 m）。
- **16 字节语义点云布局（`SEMANTIC_POINT_DTYPE`）**：`x(<f4@0), y(<f4@4), z(<f4@8), label(u1@12), confidence(u1@13), source(u1@14), pad(u1@15)`；`source` 位掩码：`1=UAV, 2=UGV, 3=BOTH`。

### 5.2 离线持久化产物格式

| 文件 | 生产者 | 必须包含的核心字段 |
| --- | --- | --- |
| `final_semantic_map.npz` | `live_semantic_fusion.py` | `xyz (N,3)`, `rgb (N,3)`, `voxel_keys (N,3)`, `labels (N,)`, `confidence (N,)`, `observation_counts`, `point_counts`, `source_mask (N,)`, `class_scores`, `class_vote_count`, `class_ids`, `voxel_m`, `T_lidar_camera`, `frame_id`, `metadata_json` |
| `ugv_nav_summary.json` | `ugv_nav_node.py` | `status (state/arrived/goal_xy/goal_dist_m/path_road_ratio/path_unknown_ratio)`, `trajectory_length_m`, `localization (localization_mode/locked/locked_xy_rmse_m/reg_reject_ratio/relock_count)` |
| `run_manifest.json` | 实验归档脚本 | `run_id`, `profile`, `date`, `git_commit`, `git_dirty`, `world`, `route`, `localization_mode`, `command`, `metrics`, `renders`, `report` |

---

## 6. 收敛后的标准启动预设（`preset:=`）

为避免记忆 40+ 命令行参数，[start_low_alt.sh](../../shfiles/start_low_alt.sh) 提供 **4 个命名预设**（预设在显式 `key:=value` 参数之前生效，随时可按需覆盖任意单项参数）：

| 预设命令 | 实际开启的核心能力 | 典型用途 |
| --- | --- | --- |
| `bash start.sh profile:=low_alt preset:=basic` | Gazebo + PX4 + MAVROS（无建图、无避障、无 UGV） | 飞控/场景/传感器基础调试 |
| `bash start.sh profile:=low_alt preset:=mapping` | UAV `FAST-LIO2` + `LIO-GNSS` + `SUPER` + `ConvNeXt` + `0.08 m` 实时三维语义建图 + SAM-Road UI | 纯无人机建图与算法验证 |
| `bash start.sh profile:=low_alt preset:=ugv_coop ugv_goal:=42,44` | 完整空地协同：UAV 建图避障 + Husky VLP-16 + SegFormer + 零真值 `reg` 定位 + `move_base` TEB + UAV 走廊探路 + SAM-Road UI | 空地协同全链路回归与演示 |
| `bash start.sh profile:=low_alt preset:=vlm_recon` | UAV 建图避障 + `active_recon:=vlm`（300 s 预算，结束后悬停待命）+ Web 控制台 (`:8088`) | VLM 主动补扫与交互控制台 |

> 每次启动时 `start_low_alt.sh` 会自动打印 `[callis-start] Resolved plan: ...` 摘要，一眼确认本次到底启动了哪几个模块。
