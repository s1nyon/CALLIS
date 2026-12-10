# callis_core (`[shared]` Layer 0)

`callis_core` 是 CALLIS 唯一真相源与基础契约层（零 `rospy` 运行时依赖、零业务包依赖，同时服务 `high_alt` 与 `low_alt`）：

- **`config/taxonomy.yaml` & `callis_core.taxonomy`**：全局唯一语义类别定义（`0..8`, `255=ignore`）、调色板与 UGV 可通行先验。
- **`callis_core.geometry`**：共享 SE(3) / 四元数 / RPY 数学工具、64-bit 体素键编解码，以及标准 16 字节 `SemanticMap3D` 二进制布局（`x, y, z, label, confidence, source, pad`）。
- **`callis_core.contracts`**：冻结的数据契约（`SCHEMA_VERSION = 1`、统一坐标系常量、`SemanticMapMeta`、`KeyframePoseItem`、`MissionCmd`、`AgentStatus`、`TraversabilityGridSpec`）。
