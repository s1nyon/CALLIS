# Callis 双线并行开发、归档与交付操作指南

> [!IMPORTANT]
> **当前活跃范围（2026-12-10 生效）**：`high-alt` 已暂停并冻结保留，**当前所有新阅读、分析与整理工作请只关注 `low-alt` 主线及 `[shared]` 共享底座**（详阅 [AGENTS.md](../../AGENTS.md) 与 [doc/low-alt/ARCHITECTURE_CONTROL_MAP.md](../low-alt/ARCHITECTURE_CONTROL_MAP.md)）。双线隔离与防泄露导出规范继续生效，以保护 `high-alt` 既有资产不被破坏。

本指南说明如何在 **单一 `main` 主干（Monorepo）** 下同时高效维护 `high-alt`（真实高空项目）与 `low-alt`（大创低空协同），并输出合规的独立交付包。

## 1. Git 日常协作流

- **唯一长期分支**：`main`。不再长期维护分叉的 `high-alt` / `low-alt` 分支。
- **短期特性分支（可选）**：大改动可临时开分支，合并后立即删除：
  - 高空功能：`feat/high-alt-<topic>`
  - 低空功能：`feat/low-alt-<topic>`
  - 共享底座：`feat/shared-<topic>`
- **提交信息前缀建议**：`feat(high-alt): ...`、`feat(low-alt): ...`、`fix(shared): ...`、`docs: ...`，便于按方向追踪变更历史。

## 2. 硬件与容器隔离约定

| 项目 | `high_alt` | `low_alt` |
| --- | --- | --- |
| 无人机模型 | `callis_sim/models/callis_m400/` | `callis_sim/models/callis_low_alt/` |
| 传感器外参 | `callis_sim/config/sensor_frames_high_alt.json` | `callis_sim/config/sensor_frames_low_alt.json` |
| Launch 入口 | `callis_sim/launch/start_high_alt.launch` | `callis_sim/launch/start_low_alt.launch` |
| 启动脚本 | `shfiles/start_high_alt.sh` | `shfiles/start_low_alt.sh` |
| 容器名称 | `callis-high-alt-sitl` | `callis-low-alt-sitl` |

统一通过 `bash start.sh profile:=high_alt|low_alt ...` 启动，通过 `bash shfiles/enter.sh high_alt|low_alt` 进入对应容器。

## 3. 仿真结果归档与台账规范

### 目录命名
- 高空新实验：`artifacts/sitl/high_alt/<stage>_<scene>_<YYYYMMDD>/`
- 低空新实验：`artifacts/sitl/low_alt/<feature>_<scene>_<YYYYMMDD>/`
- 高质量渲染：`visualization/rendered/{high_alt,low_alt}/<run_id>/`
- 历史平铺在 `artifacts/sitl/` 根下的旧实验保持原位不动，不破坏已有复现脚本路径。

### 标准 `run_manifest.json` 模板

每个新实验目录建议放置 `run_manifest.json`，便于自动化归纳：

```json
{
  "profile": "high_alt",
  "run_id": "stage_h2_western_valley_20261203",
  "date": "2026-12-03",
  "git_commit": "6c8fc07",
  "world": "callis_western_valley.world",
  "route": "catkin_ws/src/callis_uav_survey/config/callis_m400_105m_western_valley_route.json",
  "sensor_profile": "nadir_nonrepetitive + nadir_1024 + rtk_fix",
  "summary": "105 m 西部峡谷开放词汇实时三维语义建图",
  "metrics": {
    "geom_rmse_m": 0.018,
    "semantic_miou": 0.853,
    "fusion_hz": 19.6
  },
  "renders": [
    "visualization/rendered/high_alt/stage_h2_western_valley_20261203/oblique.png"
  ],
  "report": "REPORT.md"
}
```

运行 `python3 scripts/summarize_experiments.py` 即可自动刷新 `artifacts/INDEX.md`。

## 4. 纯净交付包导出与防泄露审计

交付清单位于 `config/deliverables/high_alt.yaml` 与 `config/deliverables/low_alt.yaml`。

```bash
# 1. 先做干跑审计（检查文件数、排除项与防泄露红线）
python3 scripts/export_deliverable.py --profile high_alt --dry-run
python3 scripts/export_deliverable.py --profile low_alt --dry-run

# 2. 导出 tar.gz 交付包（自动生成 DELIVERY_MANIFEST.json 与 SHA-256 校验）
python3 scripts/export_deliverable.py --profile high_alt --output deliverables/
python3 scripts/export_deliverable.py --profile low_alt --output deliverables/
```

导出包内部结构：
- `DELIVERY_MANIFEST.json`：记录 `profile`、`git_commit`、`generated_at`、全部文件相对路径与 SHA-256、红线审计结果。
- 仅包含该 Profile 的 `shared` + 专属源码、配置、启动脚本与文档。
- 若待打包文件命中任一 `forbidden_patterns`（例如低空包出现 `doc/source.pdf` 或报价单、高空包出现 `callis_vlm`），脚本立即以非零状态中止并报错。
