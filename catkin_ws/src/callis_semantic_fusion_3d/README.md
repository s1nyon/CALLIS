# 三维语义融合

本模块提供 Callis 的 LiDAR 到相机投影、可见性诊断、逐点语义融合与多航次语义地图合并。几何只来自 FAST-LIO `/cloud_registered`，语义只来自真实 RGB 的 U-Net 预测；不使用 Gazebo 语义真值，也不做补点、补标签或合成空洞填充。

## 入口

| 文件 | 职责 |
| --- | --- |
| `scripts/fuse_road_semantics.py` | 旧版二分类接口，保持不变。 |
| `scripts/fuse_semantic_classes.py` | Semantic U-Net v1 多类别三维融合；Phase 3 投影、概率与 Unknown 诊断。 |
| `scripts/live_semantic_fusion.py` | 实时增量三维语义融合节点：支持纯 FAST-LIO 模式与 `--gnss-fusion` 模式（同时间戳 `T_map_cam` 同步、扫描距离裁剪、无锁 `PointCloud2` 发布、后台异步子图重拼与退化写暂停门控）。 |
| `scripts/keyframe_submap_store.py` | 关键帧级局部语义体素子图缓存、扫描距离裁剪、无锁快照（`snapshot_chunks()`）与按优化轨迹全局重拼模块（消除长距离漂移引起的双层重影）。 |
| `scripts/semantic_projection_filters.py` | 投影防渗色与后处理滤镜：前景 z-buffer 像素膨胀、类别边界腐蚀、距离衰减投票权重、局部地面高度先验与孤立椒盐体素去噪（绝不填补 `Unknown`）。 |
| `scripts/merge_semantic_maps.py` | 2 个及以上独立锚定语义地图的体素合并。 |
| `scripts/semantic_fusion_utils.py` | 无 ROS/torch 依赖的共享阈值、tie、单帧门控与高度分层诊断。 |
| `scripts/test_semantic_fusion_v2.py` | Phase 3 回归测试。 |
| `scripts/test_semantic_projection_filters.py` | 投影防渗色、高度先验与孤立去噪单元测试。 |
| `scripts/test_live_semantic_fusion.py` | 实时引擎外参、SLERP、z-buffer、标签门控、距离裁剪、同时间戳 `T_map_cam` 同步、发散看门狗、RGB8 打包与 30k 体素延迟测试。 |
| `scripts/test_keyframe_submap_store.py` | 关键帧局部语义子图跨 chunk 投影、距离裁剪、无锁快照与重拼消重影测试。 |
| `include/callis_semantic_fusion_3d/aerial_fusion_core.hpp` / `src/aerial_fusion_core.cpp` | **Callis v2.0 Stage H2 纯 C++17 高空滑窗三维语义融合核心库**（零 ROS/外部依赖，SOA 空间分块 + 开放寻址体素哈希 + AABB 视锥裁剪 + 零分配 z-buffer，支持封存子块流式弹出供 Stage H3 传输）。 |
| `include/callis_semantic_fusion_3d/aerial_fusion_c_api.h` / `src/aerial_fusion_c_api.cpp` | 稳定 `extern "C"` ABI 封装（`libcallis_aerial_fusion_core.so`），供 Python `ctypes`（`src/callis_semantic_fusion_3d/cpp_aerial_fusion.py`）跨 Python 3.8/3.10 无缝调用。 |
| `src/aerial_semantic_fusion_node.cpp` | 原生 C++17 实时高空语义建图 ROS 节点（订阅 `/uav/aerial_georef/{odom,cloud_world}`、`/uav/rgb/camera_info` 与 `/uav/semantic_segmentation/{class_id,confidence}`，发布 `/callis/aerial_semantic/{map,stats,frozen_chunk_ready}`）。 |
| `launch/aerial_semantic_fusion.launch` / `config/aerial_semantic_fusion.yaml` | C++17 实时高空语义融合节点启动配置。 |
| `scripts/aerial_semantic_fusion.py` / `scripts/test_aerial_fusion_cpp.py` | Stage H2 高空录包融合基准（默认 `--backend auto` 优先走 C++17 核心）与 C++ vs Python 数值等价/滑窗驱逐/10 Hz 压测单测。 |

`projection.py` 仍提供几何投影预览。

## 实时增量语义融合

`live_semantic_fusion.py` 面向 `start.sh` 的在线演示：只使用 FAST-LIO `/Odometry`、`/cloud_registered`、真实 RGB 分割结果和 `/uav/rgb/camera_info`，不读取 Gazebo 真值。地图、轨迹和位姿均保持在 `camera_init` 系。

```bash
rosrun callis_semantic_fusion_3d live_semantic_fusion.py \
  --sensor-frames $(rospack find callis_sim)/config/sensor_frames.json \
  --lidar-install upright_tilted --rgb-install forward_down_30 \
  --voxel-m 0.10 --fusion-rate-hz 2.5 --publish-rate-hz 1.5 \
  --ready-file /tmp/callis-live-fusion.ready \
  --save-final-npz /workspace/artifacts/sitl/<run>/semantic_fusion/live_semantic_map.npz
```

外参由 `sensor_frames.json` 按与离线 `fuse_semantic_classes.py` 完全相同的约定构造：

```text
T_base_camera = T_base_rgb_camera_link @ T_rgb_camera_link_optical
T_lidar_camera = inv(T_base_lidar) @ T_base_camera
T_camera_init_camera = T_camera_init_lidar(插值) @ T_lidar_camera
```

核心 `LiveSemanticMapEngine` 不依赖 ROS；`main()` 内才导入 `rospy`/消息类型。它以 `(ix, iy, iz)` 为键维护增量体素（CLI 默认 `0.10 m`，`start.sh` 在线高精度模式默认传入 `--voxel-m 0.08 --scan-min-range-m 0.8 --scan-max-range-m 26.0 --min-voxel-points 1 --max-gap-ms 400.0 --publish-rate-hz 1.0`），保存运行质心、点数、7 个可训练类别的累计置信度向量、观测帧数、最终类别/置信度和 v1 调色板颜色。`/cloud_registered` 用 NumPy 批量并入；里程计保留最近约 300 帧并用 SLERP 插值，并内置发散看门狗（`callis_map` 水平高度限幅 `[-4, 32] m`，倾斜 `camera_init` 保持 `[-80, 80] m`）。

在 `--gnss-fusion` 模式下：
- `compute_t_map_cam_synced()` 严格按融合里程计时间戳从原始 LIO 缓冲匹配/插值求 `T_map_cam`，避免跨帧异步变换导致瞬态重影；
- 监听 `/callis/lio_gnss/stats`，当 `lio_degraded=true` 时自动暂停地图写入直至前端恢复；
- `publish_timer_callback` 通过 `snapshot_publish_arrays()` 仅在锁内复制轻量数组，RGB 打包、`PointCloud2` 序列化与发布全部移至锁外执行；
- 后台守护线程 `_reassemble_thread` 按关键帧偏移（`--submap-reassemble-threshold-m`，`start.sh` 默认 `0.60 m`）、新增子图块数（`--submap-reassemble-chunks 40`）或周期（`--submap-reassemble-interval-s 60.0`）触发无锁异步全局重拼，关机时执行一次最终同步重拼并原子写入同时包含 `label` 与 `labels` 键的 `final_semantic_map.npz`（可直接供根目录 `visualization/` 渲染）。

语义帧按 `header.stamp` 精确配对 `class_id` 与 `confidence`。融合时先按相机位置做 `--camera-max-depth-m` 半径预筛，再做针孔投影、可选边界腐蚀（`--boundary-erode-px`）、前景膨胀 z-buffer（`--zbuf-dilate-px`）与局部地面高度先验（`--height-prior`）；`z <= min_depth + --z-buffer-tolerance-m` 的表面保留，更深体素被严格拒绝。每个体素每帧最多一票，只接受 7 个可训练类别，`0/4/255` 永不产生证据；分数乘 `1 / (1 + (depth / weight_ref_range_m)^2)` 距离权重。标签使用 `semantic_fusion_utils.py` 的 `--min-views 2`、逐像素 `--min-confidence 0.35`、单帧 `--single-view-min-confidence 0.75` 规则，不足证据的体素保持 Unknown，不补点、不补标签。

发布话题：

| 话题 | 类型 | 说明 |
| --- | --- | --- |
| `/callis/live/semantic_map` | `sensor_msgs/PointCloud2` | `camera_init` 系，字段 `x,y,z,rgb`，RGB8 float32 打包。 |
| `/callis/live/trajectory` | `nav_msgs/Path` | FAST-LIO 轨迹，按 `>=0.15 m` 位移抽稀。 |
| `/callis/live/uav_pose` | `geometry_msgs/PoseStamped` | 最新 FAST-LIO 位姿。 |
| `/callis/live/stats` | `std_msgs/String` | JSON：`voxel_count`、`labeled_pct`、`last_fusion_ms`、`fused_frames`。 |

`--ready-file` 在首帧 `/Odometry` 与首帧 `/cloud_registered` 都到达后写入，供 `start.sh` 判断 FAST-LIO 已就绪。收到 SIGINT/SIGTERM 时，若给出 `--save-final-npz`，会原子落盘 `xyz/rgb/labels/confidence/observation_counts/class_scores/class_vote_count/voxel_keys/T_lidar_camera`，便于后续评估或离线合并。

RViz 中给 `/callis/live/semantic_map` 选择 `RGB8` Color Transformer，并把 Fixed Frame 设为 `camera_init`。

配套的 `live_semantic_segmentation.py` 新增 `--max-rate-hz`（默认 `0.0` 不限速）、`--publish-overlay/--no-publish-overlay`（默认发布）和 `--ready-file`；原有 `/uav/semantic_segmentation/{class_id,confidence,overlay}` 与 `/uav/road_segmentation/mask` 话题保持不变。示例：

```bash
python3 catkin_ws/src/callis_road_segmentation/scripts/live_semantic_segmentation.py \
  --model-config <runtime.json> --max-rate-hz 2.0 \
  --ready-file /tmp/callis-semantic.ready
```

## 单航次融合

```bash
rosrun callis_semantic_fusion_3d fuse_semantic_classes.py \
  /workspace/artifacts/sitl/<run>/flight.bag \
  /workspace/artifacts/sitl/<run>/semantic_predictions/manifest.json \
  /workspace/catkin_ws/src/callis_road_segmentation/config/semantic_classes_v1.json \
  /workspace/artifacts/sitl/<run>/semantic_fusion/unet_v1_3d \
  --min-views 2 --min-confidence 0.35
```

默认值与旧调用完全兼容：`--projection-mode causal`、`--z-buffer-tolerance-m 0.0`、`--camera-max-depth-m 30.0`、无 `--probs-dir`、`--single-view-min-confidence` 未启用、`--distance-weight` 关闭。默认路径仍输出原有 `semantic_unet_v1.ply/.npz`、`metrics.json` 和 `frame_coverage.csv`；同时新增 `semantic_voxels.npz` 别名与 `fusion_summary.json`，不会覆盖或改写已有实验目录。

### 投影模式

- `causal`（默认）：每帧只累积时间戳不晚于该 RGB 帧的注册扫描，保持历史行为与可复现性。
- `global`：先从完整 bag 构建全部地图体素，再把每个通过时间/位姿检查的 RGB 关键帧投影到完整地图。该模式是纯离线真实观测重用，不生成合成点；后段扫描不会因此获得“未来语义”，只是允许前段关键帧对最终完整几何做可见性检查。

### z-buffer 与深度

`--z-buffer-tolerance-m 0.0` 使用旧版逐像素最近点 z-buffer，行为不变。大于 0 时，对每个像素 `(u, v)` 保留相机深度 `z <= min_depth(u, v) + tol` 的全部体素；`z > min_depth + tol` 的遮挡背景被严格拒绝。`--camera-max-depth-m` 替代旧的硬编码 30 m 深度裁剪，并同时作用于语义投影与同帧 RGB/LiDAR 重叠诊断。

### 全类别概率累积

`infer_semantic_unet.py --save-probs` 会生成 `probs/<stem>.npz`：

```text
probs_u8                 uint8 [C, H, W]，C 与 semantic_ids_by_output_channel 对齐
semantic_ids_by_channel  uint8 [C]
```

使用时：

```bash
rosrun callis_semantic_fusion_3d fuse_semantic_classes.py \
  <bag> <manifest> <classes> <output> \
  --probs-dir /workspace/artifacts/sitl/<run>/semantic_predictions/unet_v1_1hz/probs \
  --min-views 2 --min-confidence 0.35 --single-view-min-confidence 0.75
```

每个体素每个不同 RGB 帧只保留一个观测；同一帧内若容差投影产生多个像素，取相机深度最近的像素。概率直接使用 `probs_u8 / 255.0`，不重新归一化。可选的 `--distance-weight` 乘上 `1.0 / (1.0 + (depth / 20.0)^2)`。`--min-confidence` 在旧投票模式默认 `0.35`；使用 `--probs-dir` 且未显式给出时默认 `0.0`，即累积全部非零概率分布，显式给出时才作为逐像素最大 softmax 概率门控。

最终类别为累积类别得分向量的 argmax；地图置信度为 `winning_score / total_score_sum`（归一化后验）。`semantic_voxels.npz` 同时保存 `class_scores [N, C]` 与 `semantic_ids_by_channel`，因此 `merge_semantic_maps.py` 可以做精确概率级合并。旧版票数数组 `class_vote_count` 与 `class_confidence_sum` 仍保留：概率模式下前者记录逐帧 argmax 票数，后者记录逐帧获胜概率（与旧版置信度语义兼容）的累加；完整向量只写入 `class_scores`。旧模式不写 `class_scores`，全旧式输入合并会自动回退到置信度和策略。

### 单帧门控

`--single-view-min-confidence` 默认关闭。设置后（例如 `0.75`），`observation_count == 1` 的体素只有在获胜类别为有效可训练类别且获胜置信度不低于阈值时才接受，否则保持 Unknown；多帧体素仍按 `--min-views`。`fusion_summary.json` 顶层记录 `single_view_accepted_voxels`，并在 `single_view_gating` 中拆分 `single_view_total`、按置信度拒绝、按地图置信度拒绝、tie 与无证据数量。

### 输出

- `semantic_unet_v1.ply`：几何、类别 RGB、`label`、融合 `confidence`、`observation_count`、几何点数。
- `semantic_unet_v1.npz`：原有键全部保留（`xyz`、`intensity`、`voxel_key`、`first/last_observation_stamp_ns`、`geometry_point_count`、`label`、`confidence`、`observation_count`、`class_vote_count`、`class_confidence_sum`、四类拒绝计数、`class_ids`、`metadata_json`），并新增 `semantic_ids_by_channel`、`positions`、`semantic_ids`、`confidences`、`observation_counts` 及概率模式下的 `class_scores`。
- `semantic_voxels.npz`：与主 NPZ 内容一致的 Phase 3 规范文件名。
- `metrics.json`：保留旧字段，新增 `projection`、`single_view_accepted_voxels`、`single_view_gating`、`height_stratified_unknown`。
- `fusion_summary.json`：完整 Phase 3 摘要，含顶层 `total_voxels`、`unknown_voxels`、`unknown_fraction`、`class_voxel_count`。

高度分层 Unknown 诊断对总体及三个区间分别给出 `voxel_count`、`unknown_voxels`、`unknown_fraction`、`labeled_voxels`、`labeled_fraction`、`class_voxel_count`：

| 键 | 区间 | 物理含义 |
| --- | --- | --- |
| `ground_and_low_z_le_2_5m` | `z <= 2.5` | 地面与低矮物 |
| `mid_facade_2_5_to_6_9m` | `2.5 < z <= 6.9` | 立面中段 |
| `above_uav_roof_z_gt_6_9m` | `z > 6.9` | 7 m AGL 前下视 30° 相机有效视锥之外 |

该分层用于诚实暴露高处体素几乎必然 Unknown 的结构性原因，而不是通过补点降低 Unknown。

## 多地图合并

旧调用（2 图）保持可用：

```bash
rosrun callis_semantic_fusion_3d merge_semantic_maps.py \
  baseline/semantic_unet_v1.npz \
  rescan/semantic_unet_v1.npz \
  catkin_ws/src/callis_road_segmentation/config/semantic_classes_v1.json \
  artifacts/sitl/<run>/semantic_fusion/merged
```

2 个以上地图：

```bash
rosrun callis_semantic_fusion_3d merge_semantic_maps.py \
  map1/semantic_voxels.npz map2/semantic_voxels.npz map3/semantic_voxels.npz \
  <classes.json> <output_dir>

# 或显式参数
rosrun callis_semantic_fusion_3d merge_semantic_maps.py \
  --classes <classes.json> --output <output_dir> map*.npz
```

合并要求地图坐标系、10 cm 体素尺寸与类别通道顺序一致。几何按返回计数加权质心/强度；语义在共享体素键上累加。若**所有**输入都有 `class_scores` 与 `semantic_ids_by_channel`，则累加完整类别得分与观测计数，再重新执行 `--min-views`、最终 `--min-confidence`（默认 `0.0`，保持旧行为）和 `--single-view-min-confidence`，置信度为归一化后验。任一输入缺少 `class_scores` 时，整体无缝回退到旧版票数/置信度和策略，并在摘要中记录 `merge_mode`、`mixed_probability_legacy_fallback` 与缺失输入。概率模式融合写出的 `class_confidence_sum` 是逐帧获胜概率和（不超过票数），因此概率图与旧式图混合时仍能得到有效置信度。纯概率级合并只使用 `class_scores`，不依赖该旧字段；只有在发生混合回退时，若某概率图的 `class_confidence_sum` 超过票数（例如误写完整得分），脚本才拒绝该地图，避免产生大于 1 的置信度。

输出同时保留两套命名：

- 规范名：`merged_semantic_voxels.npz`、`merged_semantic_voxels.ply`、`merge_summary.json`。
- 旧实验兼容名：`semantic_incremental_merged.npz`、`semantic_incremental_merged.ply`、`metrics.json`，并保留 `baseline_*`/`rescan_*` 逐源数组、`source_baseline_voxels`、`source_rescan_voxels`、`voxel_count_by_label` 等旧字段。

`merge_summary.json` 同样包含高度分层 Unknown 诊断、`single_view_accepted_voxels`、逐对 5 cm 几何重叠（共同体素、质心距离均值/中位数/P95/最大值）与 5 cm 标签一致率。可选 `--trajectory <csv>`（每个地图一次，按顺序对应）复制源轨迹并生成 `trajectory_summary.csv`；未提供时仍输出逐源轨迹摘要表，不伪造轨迹。

## 测试

```bash
PYTHONPATH="$HOME/.local/share/callis/road-python-cu121" \
python3 -m unittest discover \
  -s catkin_ws/src/callis_semantic_fusion_3d/scripts -p 'test_*.py'

PYTHONPATH="$HOME/.local/share/callis/road-python-cu121" \
python3 -m unittest discover \
  -s catkin_ws/src/callis_road_segmentation/scripts -p 'test_*.py'

python3 -m py_compile \
  catkin_ws/src/callis_semantic_fusion_3d/scripts/fuse_semantic_classes.py \
  catkin_ws/src/callis_semantic_fusion_3d/scripts/live_semantic_fusion.py \
  catkin_ws/src/callis_semantic_fusion_3d/scripts/merge_semantic_maps.py \
  catkin_ws/src/callis_semantic_fusion_3d/scripts/semantic_fusion_utils.py \
  catkin_ws/src/callis_semantic_fusion_3d/scripts/test_live_semantic_fusion.py \
  catkin_ws/src/callis_semantic_fusion_3d/scripts/test_semantic_fusion_v2.py \
  catkin_ws/src/callis_road_segmentation/scripts/live_semantic_segmentation.py
```

测试覆盖 z-buffer 容差（表面邻点保留、`> tol` 遮挡背景拒绝）、`causal/global`、`probs_u8` 全类别累积与旧投票差异、单帧门控记账、高度分层 Unknown、概率级/回退合并以及 `visualization/scripts/render_common.py` 的 NPZ 读取兼容性。`test_live_semantic_fusion.py` 另外覆盖实时外参与离线融合的一致性、增量扫描质心、SLERP/最大间隔、半径预筛、单帧/多帧标签门控、RGB8 float32 打包、NPZ 落盘，以及 30,000 个局部体素的单帧融合延迟上限（< 80 ms）。