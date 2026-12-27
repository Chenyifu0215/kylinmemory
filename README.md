# kylinmemory

kylinmemory 是一个独立的 Python 记忆系统，为 AI 应用提供对话存储、记忆提取、场景整理和用户画像能力。它接收对话或历史消息，返回可检索的记忆和可供模型使用的上下文，支持跨会话持久化。

项目提供 Python API、命令行和基于标准输入输出的 JSON Lines 服务，可独立运行，也可集成到已有应用中。记忆提取需要配置模型服务；对话回复由接入它的应用负责生成。

## 功能

- **四层记忆**：从原始对话逐步形成结构化记忆、主题场景和用户画像。
- **记忆检索**：支持全文检索和可选的向量检索，返回带来源消息 ID 的记忆。
- **上下文构建**：提供画像、场景导航和当前查询相关的召回内容。
- **会话管理**：支持持续写入、历史导入、会话切换和重启恢复。
- **本地存储**：使用 SQLite、JSONL 和 Markdown 保存记忆，用户画像加密存储。
- **模型接入**：支持 OpenAI 兼容接口及多种模型提供商，可通过 Python 注入客户端。

纯寒暄或确认不会触发请求级记忆召回；回顾和规划类查询可补充有当前用户及任务证据的场景摘要。活跃场景满载时，最冷场景移入 `scene_blocks/archive/`，保留全文但不再出现在场景导航。

## 安装

需要 **Python 3.11 或更高版本**。在项目根目录执行：

```bash
python -m pip install .
kylinmemory --help
```

使用原生 Anthropic 接口时，安装对应的可选依赖：

```bash
python -m pip install '.[anthropic]'
```

也可以使用 uv：

```bash
uv sync --locked
uv run kylinmemory --help
```

以下命令以已安装的 `kylinmemory` 为例；使用 uv 时，在命令前加上 `uv run`。Python 导入名为 `kylinmemory`。

## 配置

默认配置文件位于 `~/.kylinmemory/config.yaml`。首次使用时创建目录：

```bash
mkdir -p ~/.kylinmemory
```

将下面的内容保存为 `~/.kylinmemory/config.yaml`。这是使用 OpenAI 兼容模型接口和全文检索的最小配置；请将模型名称和地址替换为实际服务的配置，模型需要支持工具调用：

```yaml
# ~/.kylinmemory/config.yaml
model:
  provider: custom
  model: your-model-name
  # chat_completions 模式只填域名时自动补 /v1；已有路径保持原样
  base_url: https://your-model-service.example/v1
  api_mode: chat_completions
  api_key_env: OPENAI_API_KEY

memory:
  atom:
    enabled: true
    embedding:
      mode: disabled

user_profile:
  enabled: true
```

上面配置中的 `embedding.mode: disabled` 表示仅使用全文检索；如需启用向量检索，将其改为 `remote`，并配置支持标准 OpenAI Embeddings 协议的模型、地址和密钥变量。`base_url` 可填 `https://服务地址/v1`（自动追加 `/embeddings`）或完整接口地址；`dimensions: auto` 自动识别返回维度，`api_key_env` 填 `.env` 中的变量名。完整示例可参考 [examples/config.yaml](examples/config.yaml)。

通过环境变量提供 API key，也可以放在数据目录（默认.kylinmemory）的 `.env` 文件中。环境变量优先：

```bash
export OPENAI_API_KEY='your-api-key'
```

默认数据目录是 `~/.kylinmemory/`。可用 `--home`、Python 的 `home` 参数或 `KYLINMEMORY_HOME` 指定；未指定时也兼容 `HERMES_HOME`。如果使用自定义数据目录，需要将配置保存为该目录下的 `config.yaml`，并在命令中传入 `--home`。

## 命令行

```bash
# 写入一轮对话
kylinmemory --session demo observe '以后请叫我小王。' --assistant '好的，小王。'

# 检索记忆
kylinmemory --session demo recall '小王' --limit 5

# 获取供模型使用的上下文
kylinmemory --session demo context '怎么称呼用户？'

# 查看记忆状态和场景列表
kylinmemory --session demo status
kylinmemory --session demo scenes
```

命令输出 JSON。每条独立命令退出时会提交并关闭当前实例；需要持续处理多轮对话时，使用下面的 `serve` 或长期存活的 Python 实例。

## JSON Lines 服务

启动持续运行的本地服务：

```bash
kylinmemory --session demo serve
```

标准输入每行接收一个 JSON 请求，标准输出每行返回一个 JSON 结果，日志写入标准错误。`serve` 使用项目自己的 JSONL 协议，不是 HTTP 或 MCP；MCP 客户端应使用独立的 `mcp` 子命令。

例如，依次输入：

```json
{"id":1,"method":"observe","params":{"user":"以后请叫我小王。","assistant":"好的，小王。"}}
{"id":2,"method":"commit"}
{"id":3,"method":"consolidate"}
{"id":4,"method":"commit"}
{"id":5,"method":"recall","params":{"query":"小王","limit":5}}
{"id":6,"method":"context","params":{"query":"怎么称呼用户？"}}
```

成功响应格式为 `{"id":1,"result":...}`，失败响应格式为 `{"id":1,"error":{"type":"...","message":"..."}}`。非法请求不会终止服务，输入结束（EOF）时正常提交并关闭。

| 方法 | 用途 |
|---|---|
| `observe` | 写入一轮用户与助手对话 |
| `ingest` | 追加导入历史消息 |
| `recall` | 按查询检索结构化记忆 |
| `context` | 获取画像、场景导航和查询相关上下文 |
| `commit` | 提交 L1 提取，并从已有 L1/L2 更新画像 |
| `consolidate` | 显式执行场景整理 |
| `sleep_consolidate` | 检查过期临时记忆、疑似重复记忆、待确认场景和画像健康状况；只报告，不删除或合并记录 |
| `scenes` / `read_scene` | 列出场景或读取场景正文 |
| `status` | 查看当前会话和记忆状态 |
| `switch_session` | 提交旧会话并切换到新会话 |
| `skill_candidate` / `export_skill` | 预览及导出有用户验证记录的版本化工作方法（仅 `code` 模式） |

定时巡检可直接执行 `kylinmemory --home <数据目录> sleep-consolidate --retention-days 30`。专用命令退出时不提交会话，也不消费已持久化的待处理队列；初始化仍可能创建或迁移 SQLite 表，因此不是文件系统级只读。JSONL `sleep_consolidate` 请求本身只生成报告，但 `serve` 仍按正常生命周期在 EOF 时提交。

报告中的 `duplicates` 只比较当前 team/user/agent/task 下已有向量索引的有效记忆，不调用 Embedding 服务。按更新时间选取最多 256 条记忆，仅报告同类型、余弦相似度严格大于 0.92 的候选，最多返回 100 对。`scanned` 是纳入比较的记忆数；`truncated` 表示采样或候选对达到上限且还有未纳入的结果；`vector_unavailable` 表示无法使用向量索引。结果不是全库去重，也不代表候选事实可以合并。

## MCP（可选）

安装 `kylinmemory[mcp]` 后，将客户端的 stdio 启动命令设为 `kylinmemory`，参数设为 `--home <专用数据目录> --session <会话名> mcp`。服务固定使用启动时选择的作用域，不是多租户授权服务。只向有权读取和写入该数据目录的客户端开放：`observe` 和 `consolidate` 会写入记忆；`memory_manage` 不接受客户端自行声明的用户授权。

## Python API

```python
from kylinmemory import MemorySystem

with MemorySystem(
    session_id="session-1",
    user_id="user-1",
    platform="api",
) as memory:
    memory.observe("以后请叫我小王。", "好的，小王。")
    memory.commit()
    memory.consolidate()
    memory.commit()

    atoms = memory.recall("小王", limit=5)
    context = memory.context("怎么称呼用户？")

    print(atoms)
    print(context["system"])
    print(context["request_context"])
```

`context["system"]` 包含画像和场景导航；`context["request_context"]` 包含当前查询的记忆召回，供调用方作为参考信息传给模型。

`commit()` 不等待后台 L2 整理。如果需要立即得到场景并将其用于画像，按示例执行 `commit()`、`consolidate()`、`commit()`。持续交互时也可使用自动调度。

导入历史对话时，向 `ingest()` 传入消息列表：

```python
with MemorySystem(session_id="history-1") as memory:
    memory.ingest(
        [
            {"role": "user", "content": "以后请叫我小王。", "timestamp": 1700000000},
            {"role": "assistant", "content": "好的，小王。", "timestamp": 1700000001},
        ],
        backfill=True,
    )
    memory.commit()
```

`backfill=True` 仅用于新建的空会话，保留历史时间戳。导入为追加操作，重复导入会重复写入。也可使用 `kylinmemory --session history-1 ingest messages.json --backfill` 导入 JSON 文件。

已有应用可通过 `client=` 注入 OpenAI 兼容客户端，或通过 `main_runtime=` 回调提供实时模型配置。

### 导出已验证的工作方法

设置 `memory.atom.prompt_mode: code` 后，`skill_candidate(filename, atom_id)` 返回该场景中的工作方法、来源引用和精确版本。用户在独立完成一次运行后，可在同一 team/user/agent/task 作用域的会话中发送 `CONFIRM SKILL SUCCESS <version> <run_id>`。至少需要两个不同会话、不同运行 ID 的用户确认。用 `export_skill(filename, atom_id, confirmations)` 导出 JSON；`confirmations` 是 `{session_id, message_id}` 列表，两个方法也可经 JSONL 调用。

工具输出或重复确认不算独立验证，场景或方法版本变更后需要重新确认。导出只返回数据，不执行或注册步骤。仅将可信宿主收到的真实用户消息写入 `observe` / `ingest`；本地导入端并不验证消息作者的身份。

## 记忆层与存储

| 层级 | 内容 | 存储 |
|---|---|---|
| L0 | 从原始会话整理得到的证据 | `l0_memory.db`；完整消息保存在 `state.db` |
| L1 | 带类型、优先级和来源的结构化记忆 | `vectors.db`、`records/*.jsonl` |
| L2 | 按主题组织的场景 | `profiles/<scope>/scene_blocks/` |
| L3 | 用户画像 | `user_profile/profiles/*.profile.enc` |

数据保存在指定的 home 目录中。L2 按 team/agent 共享，L3 按用户隔离；需要完全隔离数据时，应使用不同的 home。一个数据目录应由一个运行实例负责调度。

L2 主动读取、按请求召回和画像投影会核对场景修订与 L1 来源。旧场景若只有历史批次日志，或 Markdown 被手动修改而没有对应的修订记录，仍可通过本地导航查看，但不会通过这些来源校验。归档移动不会改变场景修订。

画像加密不覆盖原始对话和其他记忆文件。备份时需同时保存数据文件及画像密钥。

## 开发

```bash
uv sync --locked --extra dev
bash scripts/run_tests.sh -q
```

核心源码位于 `src/kylinmemory/`，按功能组织。公开入口为 `from kylinmemory import MemorySystem`，由 `runtime.py` 管理实例生命周期。

| 目录 | 负责的功能 |
|---|---|
| `conversation/` | 会话与消息存储、全文搜索、L0 证据采集 |
| `atom/` | L1 原子记忆提取、冲突处理和存储 |
| `scene/` | L2 场景整合、存储、检索和来源校验 |
| `user_profile/` | L3 用户画像、加密持久化及画像 CLI |
| `retrieval/` | 查询路由、关联图排序和向量索引 |
| `pipeline/` | 跨层流程编排、调度、检查点和重试 |
| `memory/` | 记忆提供者接口、分层实现、注册与工具定义 |
| `llm/` | 模型客户端、路由、嵌入及工具 Schema 适配 |
| `interfaces/` | CLI、JSON Lines、MCP 和宿主插件 |
| `skills/` | 导出经证据验证的工作方法 |
| `security/` | 敏感信息脱敏与上下文隔离 |
| `common/` | 配置、时间、诊断及共享存储工具 |

测试按功能放在 `tests/` 下，跨模块流程见 `tests/integration/`，回归用例见 `tests/regression/`。可用 `bash scripts/run_tests.sh tests/scene -q` 单独验证场景模块。

内部导入路径已调整。旧版宿主插件仍可通过 `integration/plugin.py` 加载。插件模板与内置适配代码分别位于 `plugin_template/` 和 `_vendor/`。数据目录和文件格式保持不变。

宿主每个记忆管理器只接受一个 provider：第一个注册者生效，后续注册会被拒绝并记录警告；本地四层 provider 和外部 provider 不会同时启用。

独立画像命令 `kylinmemory-profile observe` 使用 `KYLINMEMORY_PROFILE_LLM_*` 配置。已有部署请将 `OPENAI_API_KEY`、`OPENAI_PROFILE_MODEL`、`OPENAI_API_MODE`、`OPENAI_TRUST_ENV` 和 `OPENAI_PROXY_URL` 分别迁移到此前缀下的 `API_KEY`、`MODEL`、`API_MODE`、`TRUST_ENV` 和 `PROXY_URL`。旧代理变量的警告只提示迁移，不会应用旧设置；不希望使用环境代理时，请显式设置 `KYLINMEMORY_PROFILE_LLM_TRUST_ENV=false`。

### 离线评测

```bash
python benchmarks/evaluate.py locomo /path/to/locomo.json --backend my_eval_backend --limit 20
python benchmarks/evaluate.py longmemeval /path/to/longmemeval.json --backend my_eval_backend --limit 20 --compare-multi-hop
```

`--compare-multi-hop` 在同一份已导入记忆上分别关闭、开启图谱召回，每题调用答题后端两次，分开报告结果。它比较的是当前版本的两个检索模式，不是与旧版本对比。

`--backend` 指定一个可导入的 Python 模块，须提供 `answer(question, context)` 与 `count_tokens(text)`，可选提供 `is_correct(prediction, expected)` 和 `make_memory(home, session_id)`。每题在独立临时目录重放历史；输出单跳、多跳、知识更新、拒答四类准确率及平均注入 Token 数。没有样本的类别返回 `null`。数据可能被送到所配置的模型后端；评测敏感数据时须使用本地后端或已获准接收该数据的后端。

## 许可证

基于 Kylin Agent 的记忆子系统独立封装，采用 [MIT 许可证](LICENSE)。
