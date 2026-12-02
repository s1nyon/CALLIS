# callis_vlm

Qwen LLM/VLM 适配模块（路线图 `V2-03` / `V2-04`），面向无人机主动三维语义建图决策。

## 设计特点
- 仅使用 Python 标准库（`urllib.request` / `json` / `base64`）调用阿里云百炼（DashScope）OpenAI 兼容接口，无需安装 `openai` 或 `requests`，在宿主机与 Docker 容器内均可直接运行。
- 支持同一模型（默认 `qwen3.8-flash`）的纯文本（`llm`）与文本+俯视标注图（`vlm`）两种模式，用于公平的 A/B 对比实验。
- 严格闭集输出校验（`validate_recon_decision`），非法 JSON、越界候选 ID、超时或网络异常均返回结构化错误供调用方无阻塞回退。
- API Key 默认从环境变量 `DASHSCOPE_API_KEY` 或 `~/.callis/qwen.env` 读取，绝不写入仓库或打印到日志。

## 主要文件
- `config/qwen_active_recon.json`：默认接口、模型、超时与 token 上限配置。
- `scripts/qwen_client.py`：DashScope 客户端与密钥加载。
- `scripts/recon_prompt.py`：主动补扫提示词构建与 JSON Schema 校验。
- `scripts/test_callis_vlm.py`：离线单元测试（使用注入式 mock opener，不依赖外网）。
