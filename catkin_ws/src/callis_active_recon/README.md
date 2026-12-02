# callis_active_recon

无人机主动三维语义建图补扫与自然语言任务控制模块（路线图 `V2-06`）。在完成基础道路巡检后，于指定时间预算（默认 300 s）内迭代提取三维语义地图中的 Unknown 空洞、生成安全相机视点并评估预期增益，支持纯程序贪心基线（`greedy`）、Qwen 纯文本（`llm`）与 Qwen 文本 + SoM 俯视图 + 三维语义沙盒按需查询（`vlm`）三种决策模式，并支持 `HOVER_STANDBY` 悬停待命与 Web 自然语言任务控制台。

## 模块划分
- `config/active_recon.json`：空洞提取、相机视锥、视点安全半径、飞行高度上限（`max_z=16.0 m`）、SoM 渲染及在线执行参数。
- `scripts/hole_extractor.py`：Unknown 体素分层聚类（`ground` / `facade` / `roof`）、超大簇二分拆分及覆盖统计。
- `scripts/viewpoint_planner.py`：前下视 30° 相机 z-buffer 可见性增益估算、安全距离与屋顶/立面净空检查、Top-K 候选生成与贪心兜底策略。
- `scripts/som_renderer.py`：复用 `semantic_classes_v1.json` 规范色表渲染 Set-of-Mark（SoM）俯视 PNG 图（兼容宿主机及容器旧版 Pillow）。
- `scripts/web_console.py`：零额外依赖的本地 Web 控制台（默认 `http://127.0.0.1:8088`），实时展示任务状态、SoM/沙盒影像、覆盖率曲线，并支持在 `HOVER_STANDBY` 期间下发自然语言任务或一键返航降落。
- `scripts/offline_active_recon_demo.py`：基于已有 `.npz` 地图的离线原型与 Qwen A/B 对比入口。
- `scripts/active_recon_node.py`：订阅 `/callis/live/semantic_map`、`/callis/live/stats`、`/callis/super/odom` 与 `/callis/super/bridge_state`，内置里程计发散熔断（`FAULT_ODOM_DIVERGED`），联动 `callis_semantic_sandbox` 与 `callis_vlm` 异步规划并将目标下发至 `/callis/super/goal` 的在线闭环节点。
- `scripts/test_active_recon.py` / `scripts/test_web_console.py`：空洞提取、视点规划、状态机、发散熔断与 Web 控制台离线单元测试。

## 入口与测试

```bash
# 全城建图 + 300s VLM 主动补扫 + 悬停待命与 Web 控制台
bash shfiles/start.sh gui:=true live_semantic_mapping:=true gnss_fusion:=true planner:=super \
  survey_route:=catkin_ws/src/callis_uav_survey/config/callis_7m_small_city_sam_road.json \
  active_recon:=vlm recon_budget_s:=300 standby_after_recon:=true

# 单元测试
python3 -m unittest -v catkin_ws/src/callis_active_recon/scripts/test_active_recon.py
python3 -m unittest -v catkin_ws/src/callis_active_recon/scripts/test_web_console.py
```
