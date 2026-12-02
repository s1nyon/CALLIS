# 航空下视道路与多类语义分割

> **当前主线选型（2026-11-29 更新）**：实时多类语义分割默认使用自训 **Semantic U-Net v2**（`config/semantic_unet_v2.json` → `artifacts/models/road_segmentation/callis_semantic_unet_v2.pt`，384×512 输入、7 类、RTX 4060 ~30 FPS）。原离线对照的 **SegFormer**（Cityscapes 预训练）经实测在航空下视仿真场景效果不理想，**暂不作为主线模型采用**，仅保留 `scripts/run_segformer.py` 供历史复现对照。

`scripts/live_semantic_segmentation.py` 是当前推荐的在线多类节点（配合 `bash shfiles/start.sh live_semantic_mapping:=true`）；旧版二分类实时入口 `scripts/live_nadir_road.py` 保持向后兼容，订阅 `/uav/rgb/image_raw/compressed`，发布 `/uav/road_segmentation/mask`（`mono8`，道路=1，背景=0）和 `/uav/road_segmentation/overlay`。

实时演示从仓库根目录运行 `bash shfiles/start.sh live_road:=true`。默认从 `config/nadir_unet_v0.json` 加载运行资产；其中 checkpoint 路径相对于该 JSON，可用 `CALLIS_ROAD_MODEL_CONFIG` 指定另一份配置。依赖目录可用 `CALLIS_ROAD_PYTHONPATH` 指定。见 [实时演示说明](../../../doc/callis-live-road-demo.md)。

U-Net 模型定义和预处理由在线与离线入口共享。`scripts/train_predict.py` 提供训练及离线推理，`scripts/evaluate.py` 提供道路与路口评分。`requirements/unet.txt` 和 `requirements/segformer.txt` 记录宿主机推理依赖。车端线上主模型可独立替换，ROS 掩膜接口保持一致。

## 统一多类别语义与 Semantic U-Net v1

类别 ID、训练通道索引和颜色由 [`config/semantic_classes_v1.json`](config/semantic_classes_v1.json) 统一管理。稳定语义 ID 是 `uint8`：0 Unknown，1 Road，2 Building，3 Vegetation，4 Grass，5 Sidewalk，6 Terrain，7 Vehicle，8 Other；255 是 ignore。Unknown、Grass 当前不参加训练。模型按配置里的连续 `train_index` 输出 7 个 logits 通道，再映射回稳定语义 ID。Cityscapes 到 Callis 的类别映射也在同一配置内。

`scripts/build_semantic_ground_truth.py` 从记录包里的 Gazebo 真值、`/tf_static`、CameraInfo 和场景 SDF/模型网格生成遮挡感知标签。它渲染的是可见表面，不使用模型预测作标签。对于当前 10 m 测试序列的海面，动画 Ocean DAE 在静态渲染器中的深度位置不可靠；`scripts/correct_visible_ocean_labels.py` 以人工复核过的海面 HSV 外观和画面下方连通区域，把可见海面并入 Other。该校正规则仅适用于本场景/相机，不可套到其他视角或任意蓝色物体。

`scripts/prepare_semantic_dataset.py` 建立按航段分组且带相邻帧缓冲的训练/验证集，并使用独立 rosbag 航次做测试。`scripts/train_semantic_unet.py` 复用原四级 U-Net 主体，以 v0 权重初始化兼容层、重置分类 head；支持加权 Cross Entropy、多类 Dice、验证集选优和早停。`scripts/infer_semantic_unet.py` 输出稳定 ID 图、每像素最大 softmax 置信度、色彩图、叠加图及 Road 二值掩膜。Road Mask 由稳定 ID 1 直接派生。输出 manifest 保留 RGB 时间戳、`uav/rgb_optical_frame` 和记录中的 CameraInfo。`--unknown-threshold` 可把低置信度预测置为 ID 0；离线评价使用阈值 0 保留原始 argmax。`--save-probs` 额外写入 `probs/<stem>.npz`（`probs_u8 [C,H,W]` 与 `semantic_ids_by_channel`），供 `callis_semantic_fusion_3d/fuse_semantic_classes.py --probs-dir` 做全类别概率级三维融合；不给该参数时原有产物仍照常输出。

测试与可视化入口为 `scripts/run_segformer.py --save-raw-classes`、`scripts/evaluate_semantic_models.py` 和 `scripts/visualize_semantic_results.py`。多类别输出目前提供文件接口和语义 ID 规范，没有替换现有实时 U-Net v0 ROS 节点；保持原 Road `mono8` 话题兼容。候选模型经独立测试可靠后再调整实时推荐配置。

训练和 SegFormer 推理使用 `requirements/unet.txt`、`requirements/segformer.txt` 中记录的 PyTorch/Transformers 环境；Ground Truth 渲染要求宿主机 ROS Noetic、VTK 和相机 rosbag。CPU 推理可复用同一输入预处理，无 GPU 时延迟会较高。

## Phase 2：多航路数据集、矩形输入与在线多类节点

### 多航路泄漏隔离数据集 v2

`scripts/prepare_semantic_dataset_v2.py` 从四份 SDF 真值源构建 v2 划分：

| run_id | 源目录 | 用途 |
| --- | --- | --- |
| `7m_20m` | `artifacts/sitl/callis_semantic_unet_v1_20261126_144800/dataset/source_7m_v2` | 7 m 近段 |
| `10m_18m` | `.../dataset/source_10m_v3` | 跨高度测试 |
| `7m_100m` | `artifacts/sitl/callis_7m_100m_loop_20261126_170832/evaluation/sdf_ground_truth_1hz` | 远走廊 / 训练 |
| `7m_62m` | `artifacts/sitl/callis_7m_gap_rescan_20261126_200420/evaluation/sdf_ground_truth_1hz` | 补扫 / 训练 |

四份 `manifest.json` 的帧字段实际为 `source_image`、`source_image_sha256`、`mask`、`class_pixels`、`truth_bracket_ns`、`rgb_stamp_ns`，没有逐帧世界坐标；脚本优先读取显式 `world_x_m`/`world_y_m`，缺失时从源 manifest 的 `bag` 中按 `rgb_stamp_ns` 插值 `/gazebo/link_states` 的 `callis::base_link` 位姿，并缓存结果；本仓库已提供逐帧紧凑缓存 `artifacts/sitl/callis_semantic_unet_v2_20261128/pose_cache/`，无 rosbag 依赖时默认直接复用。`/workspace/...` 历史路径会映射到仓库根目录。生成命令：

```bash
python3 catkin_ws/src/callis_road_segmentation/scripts/prepare_semantic_dataset_v2.py \
  --output-dir artifacts/sitl/callis_semantic_unet_v2_20261128/dataset --overwrite
```

输出 `split_manifest_v2.json` 和 `dataset_summary.json`。划分策略：`test`（兼容 `test_10m_cross_route`）= 全部 57 帧 10 m 航次（y≈-45 m）；`test_7m_far` = `7m_100m` 中 `world_x_m >= 38.0`；`validation` = 全部 7 m 帧 `20 <= x < 24`；1 号缓冲 `[34,38)`、2 号缓冲 `[18.5,20)` 与 `[24,25.5)` 均不进入任何 split；`train` = 其余 7 m 帧（`x < 18.5` 或 `25.5 <= x < 34`）。摘要记录每航路/每 split 帧数、类别像素分布、空间边界和零重叠校验。当前数据结果为 train 418、validation 34、test 57、test_7m_far 111，缓冲 17+24 帧。

### v2 训练

`scripts/train_semantic_unet.py` 保留 v1 CLI（`--initial-checkpoint` + `--initial-sha256`、`--from-scratch`），新增 `--device {auto,cuda,cpu}`、`--amp`、`--input-height/--input-width`（支持 384×512）、`--batch-size`、`--epochs`、`--lr`、`--backbone-lr`、`--head-lr`、`--dropout`、`--scheduler {plateau,cosine}`、`--dice-weight`、`--weight-clip-max`、`--augment-v2`、`--init-from-v1 [CHECKPOINT]` 和 `--checkpoint-name`。`--augment-v2` 启用 0.75–1.25 随机缩放、±8° 旋转、随机裁剪/填充、hflip 与 brightness/contrast/color jitter，用于 7m→10m 跨高度泛化；不启用时保持旧增强。未提供初始化参数或使用 `--from-scratch` 时以 Kaiming 初始化干净训练。

```bash
python3 catkin_ws/src/callis_road_segmentation/scripts/train_semantic_unet.py \
  --split-manifest artifacts/sitl/callis_semantic_unet_v2_20261128/dataset/split_manifest_v2.json \
  --classes catkin_ws/src/callis_road_segmentation/config/semantic_classes_v1.json \
  --output-dir artifacts/sitl/callis_semantic_unet_v2_20261128/training/run_v2 \
  --device auto --amp --input-height 384 --input-width 512 \
  --batch-size 2 --epochs 30 --dropout 0.15 --scheduler cosine \
  --augment-v2 --init-from-v1 --checkpoint-name semantic_unet_v2_best.pt
```

checkpoint 元数据保存 `input_height`、`input_width`、`dropout`、`model_version`、`semantic_ids_by_channel` 和预处理说明；训练结束会评估 `test` 与可选的 `test_7m_far`，在 `training_summary.json` 中记录逐类 IoU、supported mIoU 和混淆矩阵。`uavid_model.UNet` 的 dropout 仅作用于 bottleneck/decoder，`dropout=0.0` 时 state_dict 键与 v0/v1 完全一致。

### v2 离线推理

`scripts/infer_semantic_unet.py` 从 checkpoint 自动读取 `input_height`/`input_width` 与 `dropout`；旧 v1 checkpoint 自动回退 256×256。`--batch-size` 默认 4；`--save-probs` 在 `probs/<stem>.npz` 写入原始分辨率（480×640）的 `probs_u8 [C,H,W]`（`round(p*255)`）、`class_ids_u8`、`confidence_u8` 与 `semantic_ids`，避免融合阶段坐标缩放。原有 `semantic_ids`/`confidence`/`colors`/`overlays`/`road_masks` 仍照常输出。

```bash
python3 catkin_ws/src/callis_road_segmentation/scripts/infer_semantic_unet.py \
  --split-manifest artifacts/sitl/callis_semantic_unet_v2_20261128/dataset/split_manifest_v2.json \
  --classes catkin_ws/src/callis_road_segmentation/config/semantic_classes_v1.json \
  --checkpoint artifacts/models/road_segmentation/callis_semantic_unet_v1_20261126_144800.pt \
  --sha256 a5b4b673abb07a08d0a83e3a0197f3a8c4321ecab9aa9edb4093d8c5d61c2373 \
  --output artifacts/sitl/callis_semantic_unet_v2_20261128/evaluation/v1_probs \
  --device auto --batch-size 4 --save-probs
```

### 在线多类语义节点

`scripts/live_semantic_segmentation.py` 独立于 `live_nadir_road.py`，订阅 `/uav/rgb/image_raw/compressed`（queue 1，丢弃过期帧），从 JSON 运行时配置校验 SHA-256 并自动读取输入尺寸，发布：

- `/uav/semantic_segmentation/class_id`（`mono8`，稳定语义 ID）
- `/uav/semantic_segmentation/confidence`（`mono8`，0–255）
- `/uav/semantic_segmentation/overlay`（`rgb8`）
- `/uav/road_segmentation/mask`（`mono8`，默认发布，`--no-publish-road-mask` 关闭）

核心类 `SemanticSegmentationEngine` 不 import ROS，可在无 roscore 环境单测。当前默认实时配置为 `config/semantic_unet_v2.json`（已通过 924 m 全城建图与 SUPER 避障实飞验证，`live_semantic_mapping:=true` 默认加载）。启动：

```bash
roslaunch callis_road_segmentation live_semantic_segmentation.launch \
  model_config:=$(rospack find callis_road_segmentation)/config/semantic_unet_v2.json \
  device:=auto publish_road_mask:=true
```

冻结的旧版二分类实时入口 `live_nadir_road.py`、`config/nadir_unet_v0.json` 与既有 artifacts 保持兼容未改动。

### 回归测试

```bash
cd catkin_ws/src/callis_road_segmentation/scripts
PYTHONPATH="$HOME/.local/share/callis/road-python-cu121" \
  python3 -m unittest test_semantic_v2_pipeline -v
```

测试覆盖 v0/v1 256×256、v2 384×512、dropout state_dict 键一致性、概率 npz 导出/重载、合成 640×480 图像上的无 ROS 在线引擎，以及 v2 划分边界/泄漏校验。
