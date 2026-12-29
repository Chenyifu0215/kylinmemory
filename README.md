# kylinmemory

> **DSH NEXT 插件分支** · [Windows 安装与 DSH AI 操作说明](plugins/dsh-kylinmemory/README.md)。插件目录为 `plugins/dsh-kylinmemory`。安装标准 CPython 3.11+ Windows x64，保留完整仓库，由 DSH 插件管理器链接此目录。首次启动自动联网安装依赖。

**给 AI 助手加上可追溯的跨会话记忆。** 用户今天说「以后请叫我小王」，明天开启新会话时，应用仍能查到这条偏好，并能定位它出自哪一条原始消息。

kylinmemory 是一个独立的本地四层记忆组件，既可直接嵌入 Python 应用，也能通过 CLI、JSON Lines 常驻子进程或 MCP 协议接入任意语言的 AI 应用。它负责记录对话、提取事实、整理主题、维护用户画像，并在每次提问前返回相关上下文；你的应用只需将这些上下文连同问题交给模型生成回复。

[快速上手](#快速上手) · [离线记录与补提交](#离线记录与补提交) · [接入应用](#接入应用) · [功能全景](#功能全景) · [如何选择记忆方案](#如何选择记忆方案) · [按模块验证](#按模块验证) · [完整使用参考](docs/usage.md)

## 它能记住什么？

| 用户的表达 | kylinmemory 的处理方式 | 应用获得的能力 |
|---|---|---|
| 「以后叫我小王，回答尽量简短。」 | 提取带来源的事实，并将稳定偏好写入加密用户画像 | 换会话后自动沿用称呼与表达习惯 |
| 「原定周五发布，现在改到下周一。」 | 检测新旧事实冲突，记录有效时间与替代链 | 默认获取最新安排，也可按时间点回查旧计划 |
| 「上次讨论的发布方案进展如何？」 | 将分散事实按主题归档为 Markdown 场景并校验来源 | 同时召回具体决定与完整项目背景 |
| 「你为什么认为我同意了？」 | 保留原始会话记录，并为每条记忆绑定来源消息 ID | 一键回溯用户原话，核实模型提取结果 |

## 快速上手

运行环境需要 **Python 3.11+**。如果只想先在本地保存对话，安装后可直接看[离线记录与补提交](#离线记录与补提交)；若要自动提取事实与更新画像，再配置一个支持工具调用（Tool Calling）的聊天模型即可。默认示例使用内置全文检索，无需部署向量服务。

### 1. 安装

**Windows 自动安装依赖**　请安装标准版 **CPython 3.11+（Windows x64 / AMD64）**，保留 Python 启动器 `py`，或将该版本的 `python.exe` 加入 PATH。下载完整仓库后，在根目录打开 PowerShell：

```powershell
.\kylinmemory.cmd --self-test
.\kylinmemory.cmd --help
.\kylinmemory.cmd --profile-cli --help
```

首次启动需要联网。程序在 `%LOCALAPPDATA%\KylinMemory\envs` 自动创建隔离环境，按锁定版本下载并校验全部运行依赖。无需手动执行 pip 或激活环境。自检不调用模型，也不需要密钥。

再次启动直接复用环境，断网也可读写本地记忆。首次安装失败时，检查网络和目录权限后重新运行即可。支持标准 Windows x64 Python，具体版本需有匹配的第三方二进制包。其他平台请按源码方式安装。

依赖清单仅调整注释、空行或顺序时不会重装。新增或升级时只安装变动的锁定包，删除条目会保留已安装的包。若有进程正在使用需要更新的环境，程序会优先选用其他可用环境，必要时另建环境。

安装新版 Python 后，如果当前解释器没有现成环境，程序会先尝试复用依赖清单一致且能通过检查的旧解释器和环境。原解释器已移除时，程序会在新环境安装并验证成功后尝试清理对应的旧环境。正在使用、无法确认来源或依赖清单不同的环境会保留。

下文的 `kylinmemory` 和 `kylinmemory-profile` 分别换成 `.\kylinmemory.cmd` 和 `.\kylinmemory.cmd --profile-cli`。

**源码安装（其他平台或 Python API）**

在项目根目录执行（适用于 Bash / Zsh）：

```bash
python -m pip install '.[crypto]'
kylinmemory --help
```

只使用 L0 对话、L1 事实和 L2 主题时，可用 `python -m pip install .` 精简安装。缺少 `cryptography` 时，程序会跳过 L3 加密画像，不会改写成明文。请保留数据目录里的 `user_profile/profile.key`，L1 也用它区分用户。

兼容 Chat Completions 的接口可直接通过内置 HTTP 客户端调用。需要 Responses 时安装 `python -m pip install '.[openai]'`，全部可选运行依赖可用 `python -m pip install '.[full]'`。详见[第六轮优化与验证](docs/round6-review.md)。

- 如需接入 MCP 客户端或原生 Anthropic 接口，可按需安装可选依赖：`python -m pip install '.[mcp]'` 或 `python -m pip install '.[anthropic]'`。
- 安装后提供两个命令入口：`kylinmemory`（也可通过 `python -m kylinmemory` 调用）用于记忆读写与服务，`kylinmemory-profile` 用于独立查看与管理加密用户画像。

### 2. 配置模型

先为演示创建一个独立的数据目录，并在当前终端设置模型密钥：

```bash
export KYLINMEMORY_HOME="$HOME/.kylinmemory-demo"
mkdir -p "$KYLINMEMORY_HOME"
export OPENAI_API_KEY='your-api-key'
```

将以下最小配置保存为 `$KYLINMEMORY_HOME/config.yaml`，并将 `your-model-name` 与 `base_url` 替换为你的实际模型服务：

```yaml
model:
  provider: custom
  model: your-model-name
  base_url: https://your-model-service.example/v1
  api_mode: chat_completions
  api_key_env: OPENAI_API_KEY

memory:
  atom:
    enabled: true
    retrieval:
      enable_l0_recall: true
      llm_assist:
        enabled: false

user_profile:
  enabled: true
```

> 数据文件默认保存在本地；使用远程模型时，相关对话与记忆文本会发送至你配置的模型服务，建议先用示例对话验证。

### 3. 写入一轮对话，换个会话查回来

```bash
kylinmemory --user demo --session first observe '请记住，以后叫我小王。' --assistant '好的，小王。'
kylinmemory --user demo --session second recall '小王' --limit 3
```

两条命令共用同一个用户与数据目录，仅切换了会话名。模型可用时，第一条命令退出前会自动提交记忆；第二条返回 JSON 数组，可在 `content` 中看到提取结果，在 `source_message_ids` 中看到来源消息编号。

若返回 `[]`，请先运行 `kylinmemory --user demo --session first status`：当 `l0 > 0` 且 `l1 == 0` 时，说明原始对话已落盘但尚未完成提取，可检查模型地址、密钥、工具调用支持或重新导出环境变量。

### 离线记录与补提交

未配置可用模型时，`observe` 和 `ingest`（含 `--backfill`）会自动转为本地记录：仅保存原始对话与 L0 证据，跳过本轮重试并提示稍后提交（默认数据目录为 `~/.kylinmemory/`）。配置好模型后，使用相同的数据目录、用户和会话名执行 `commit` 即可补做提取：

```bash
kylinmemory --user demo --session offline observe '请记住，我喜欢简短的周报。'
kylinmemory --user demo --session offline status
# 配置好模型后补提交并检索
kylinmemory --user demo --session offline commit
kylinmemory --user demo --session offline recall '周报'
```

- [查询命令](docs/usage.md#查询已有记忆)（`status`、`recall`、`context`、`scenes`、`read-scene`）以只读模式运行，不会触发积压对话的提取或产生空会话；离线写入后 `status` 可看到 L0 数量，`recall` 需等 `commit` 完成后才能检索新事实。
- 即使已配置模型，若本次只想快速落盘对话，也可给 `observe` 或 `ingest` 加上 `--no-flush` 跳过模型探测与提取。详见[离线使用说明](docs/usage.md#离线记录与补提交)。

## 接入应用

在生成回复**之前**调用 `context()` 获取背景，在对话**结束后**调用 `observe()` 记录本轮交互。下面沿用前面的演示数据：

```python
from kylinmemory import MemorySystem

with MemorySystem(user_id="demo", session_id="third") as memory:
    question = "你还记得我希望你怎么称呼我吗？"
    context = memory.context(question)
    print(context["system"])           # 用户画像与场景导航
    print(context["request_context"])  # 供本次回答参考的记忆召回

    # 实际接入时，将上述上下文与问题交给模型，再记录真实回复
    memory.observe(question, "你希望我叫你小王。")
```

上例中，称呼通常已出现在 `system` 的用户画像里；全文检索依赖关键词匹配，若问题本身未出现「小王」，`request_context` 可能为空，直接按词查事实可调用 `memory.recall("小王")`。若需在当前实例中立即生效，可在 `observe()` 后显式调用 `memory.commit()`；若需立即归档场景，再调用 `memory.consolidate()`。

| 使用场景 | 推荐接入方式 |
|---|---|
| 其他语言或常驻进程 | 通过 [JSON Lines 服务](docs/usage.md#json-lines-服务)（`kylinmemory serve`）经 stdin/stdout 连续读写 |
| 支持 MCP 的客户端 | 安装 `'.[mcp]'` 后按 [MCP 配置](docs/usage.md#mcp) 启动 `kylinmemory mcp` |
| 导入已有聊天记录 | 使用 [ingest()](docs/usage.md#python-api) 或 [CLI ingest](docs/usage.md#导入历史对话)，首次导入空会话可加 `--backfill` 保留历史时间戳 |
| 希望用别名找到事实 | 模型提取时会尝试预测问法，也可以手动提供关键词。可选的查询改写默认关闭，开启后默认仅在事实零命中时触发。详见[本地检索与升级说明](docs/usage.md#本地检索与升级) |
| 独立管理用户画像 | 使用 `kylinmemory-profile`（支持 `init`、`onboard`、`show`、`prompt`、`delete`） |

## 功能全景

[四层记忆架构](#四层记忆架构) · [检索与上下文构建](#检索与上下文构建) · [调度、工具与集成能力](#调度工具与集成能力)

![KylinMemory 四层记忆架构：对话证据、原子事实、场景文档和加密画像的写入、溯源与召回流程][memory-architecture]

以一个项目助手场景为例：周一用户说「星桥项目周五发布」，周三又补充「支付联调还没完成，发布改到下周一」。应用需要准确回答**当前发布时间、延期原因，以及最初日期出自哪条原话**。下面按模块说明这条信息如何流经整个系统（点击模块名可查看源码）。

### 四层记忆架构

#### L0 · 会话记录与证据追溯 — [conversation](src/kylinmemory/conversation/)

- **原始对话存储**：`observe()` 记录单轮对话，`ingest()` 批量导入历史消息；完整对话存入 `state.db`，支持按会话读取与全文搜索。
- **增量证据采集**：记录器按游标增量扫描新消息，自动剥离已注入的记忆标签与冗余元数据，将干净的对话文本和消息 ID 写入 `l0_memory.db`（全程不依赖向量模型）。
- **原话溯源**：拿到任意记忆 ID 后，可通过 `memory_trace_evidence` 回查原始用户消息与时间戳，方便核验模型提取是否准确。

#### L1 · 事实提取与版本管理 — [atom](src/kylinmemory/atom/)

模型通过工具调用将对话拆分为可独立检索的原子记忆，每条记录可携带类型、优先级、实体、来源消息 ID 和有效时间区间。

| 提取模式 | 提取重点 | 适用场景 |
|---|---|---|
| `chat` | 用户特征、事件经历、长期指令 | 个人助理、长期伴随对话 |
| `code` | 工作事实、任务状态、工作方法、产物 | 编程助手、研发协作 |

写入前系统会自动检索潜在重复或冲突记录，支持新增、跳过、更新与合并。例如改期被识别为更新后，新记录会链接被替代的旧版本；默认检索返回当前有效事实，复盘时可通过 `as_of` 查询历史时刻，或用 `include_superseded=True` 查看已替代记录。

#### L2 · 主题整理与场景归档 — [scene](src/kylinmemory/scene/)

将分散在多轮对话中的相关事实按主题整理为可读的 Markdown 场景文档（例如把原定日期、联调阻塞与改期决定归档到「星桥发布」）。

- **持续维护与冷热分层**：支持新建、更新和合并场景；`scenes()` 返回场景导航，`read_scene(filename)` 读取正文。活跃场景超过上限时，冷门场景会自动归档并保留全文。
- **来源与修订校验**：工具读取、请求级召回和画像更新都会核对场景修订记录与来源事实；手动修改的 Markdown 仍可本地查看，但缺少有效修订记录时不会通过自动注入校验。

#### L3 · 用户画像与偏好管理 — [user\_profile](src/kylinmemory/user_profile/)

将跨项目通用的稳定偏好（如「周报先给结论，再列风险」）按用户结构化沉淀，并在后续会话中按需注入。

- **明确表达优先与时间衰减**：拒绝低置信度推断，且推断不得覆盖用户明确填写或确认的字段；生成画像视图时，部分动态字段的推断置信度会随时间自然衰减，显式声明不受影响。
- **加密存储与独立管理**：画像文件在本地加密保存，支持按字段限制存储或推断；可通过内置 `kylinmemory-profile` CLI 完成密钥初始化（`init`）、三问引导冷启动（`onboard`）、解密查看（`show`）、提示词渲染（`prompt`）及删除（`delete`）。

### 检索与上下文构建

#### 混合检索与多跳关联 — [retrieval](src/kylinmemory/retrieval/) · [atom/storage.py](src/kylinmemory/atom/storage.py)

| 检索方式 | 实现机制 | 典型适用问题 |
|---|---|---|
| 全文检索 | 基于 SQLite FTS5 匹配关键词，零外部依赖 | 已知项目名「星桥」或术语「支付联调」 |
| 混合检索 | 按倒数排名融合（RRF）合并正文、实体、日期与原文证据命中，再按优先级和时效重排 | 写入「发布改期」并附上「上线推迟」别名后，两个说法都可检索 |
| 多跳检索 | 从直接命中出发，沿共享实体、因果或从属关系最多扩展两跳，按图关联度补充相关事实 | 从发布计划自动关联出措辞不同的阻塞任务 |

多跳检索要求已有直接命中与图谱关联且返回上限 ≥ 2，可通过 `memory.recall("星桥", limit=5, multi_hop=True)` 或 CLI 的 `recall --multi-hop` 开启。

**回溯记忆来源示例**（沿用前文「小王」演示数据，按相关性排序）：

```python
import json
from kylinmemory import MemorySystem

with MemorySystem(user_id="demo", session_id="review") as memory:
    for hit in memory.recall("小王", limit=3):
        evidence = memory.call_memory_tool("memory_trace_evidence", {"atom_id": hit["id"]})
        print(hit["content"], json.loads(evidence))
```

#### 按请求构建上下文与内置工具 — [memory](src/kylinmemory/memory/) · [runtime.py](src/kylinmemory/runtime.py)

`context()` 会先对用户问题做意图路由：寒暄或简单确认直接跳过检索，事实提问精确查找原子记录，回顾或规划类问题再补充通过来源校验的场景摘要。

| 返回字段 | 内容 | 使用建议 |
|---|---|---|
| `system` | 用户画像与 L2 场景导航 | 放入系统提示词，提供稳定的长期背景 |
| `request_context` | 已加防注入围栏的本次召回内容 | 随当前用户问题一起传给模型作为参考 |
| `recall` | 未包装的原始召回文本 | 用于调试或自定义拼装，避免与 `request_context` 重复传入 |

面向 Agent 调用（Python `call_memory_tool`、MCP 及宿主插件），内置 4 个受控记忆工具，返回值均经过脱敏与长度截断：
- `memory_search`：在当前作用域按关键词、类型、时间点（`as_of`）、历史版本或多跳图谱检索记忆。
- `memory_read_scene`：按文件名读取已列出且通过校验的 L2 场景正文。
- `memory_trace_evidence`：根据记忆 ID 回查对应的 L0 用户原话与时间戳。
- `memory_manage`：在宿主明确授权下执行遗忘（`forget`）或纠正（`correct`，需附带当前会话用户消息证据）。

### 调度、工具与集成能力

| 模块 | 核心能力与使用方式 |
|---|---|
| [pipeline](src/kylinmemory/pipeline/) · 调度与恢复 | 按对话轮数或空闲时长自动触发 L1 提取，独立调度 L2 场景整理；持久化检查点与待办队列，重启可恢复，临时失败按配置退避重试。 |
| [llm](src/kylinmemory/llm/) · 多模型接入 | 支持 OpenAI 兼容接口与原生 Anthropic 协议，可分别配置聊天和提取模型，也支持通过 `client=` 复用宿主客户端或通过 `main_runtime=` 动态跟随配置。 |
| [skills](src/kylinmemory/skills/) · 工作方法导出 | 在 `code` 模式下预览有证据支撑的工作方法；导出需满足「两个不同会话、不同运行 ID」的用户成功确认，内容变化后需重新确认，导出结果为纯 JSON 不会自动执行。[查看确认流程](docs/usage.md#导出已验证的工作方法) |
| [interfaces](src/kylinmemory/interfaces/) · 外部接口 | 提供 CLI、JSON Lines 常驻服务与 MCP stdio 服务；宿主应用可通过 `kylinmemory install-plugin` 或[插件模板](src/kylinmemory/plugin_template/)集成，并保留[旧插件入口](src/kylinmemory/integration/)兼容。 |
| [security](src/kylinmemory/security/) · 安全防护 | 注入时自动添加上下文围栏并清理嵌套记忆标记，对工具输出与敏感错误日志脱敏，严格约束 `memory_manage` 的写入授权。 |
| [common](src/kylinmemory/common/) · 配置与运维 | 统一管理数据目录、配置归一化、时区与诊断日志；当 SQLite 无法启用 WAL 时，对已知文件系统兼容性错误自动回退至传统日志模式。 |

日常维护可运行 `kylinmemory --user demo sleep-consolidate` 巡检过期临时记忆、疑似重复项与画像状态。该命令以 `report_only` 模式运行，仅输出报告而不自动删改数据（重复项检测在本地按文本相似度计算，详见[巡检说明](docs/usage.md#json-lines-服务)）。

## 如何选择记忆方案

| 常见方案 | 已经够用的场景 | kylinmemory 带来的增量价值 |
|---|---|---|
| 仅保留最近几轮对话 | 问题始终围绕当前会话 | 跨会话、跨重启检索旧事实，无需每次重放整段历史 |
| 滚动改写单一摘要 | 只关心粗粒度进展 | 事实与主题摘要分层保存，支持原话溯源、冲突修订与历史回查 |
| 仅按向量找历史片段 | 只需召回语义相近的原文 | 融合全文、原文证据与图谱关联，并支持按用户、任务与有效时间精确筛选 |

> 分层提取、冲突裁决与摘要质量依赖所选模型，并会带来额外模型调用与本地存储开销；若只需处理一次性问答，直接保留最近几轮对话会更简单。

## 数据与隐私

- 默认数据目录为 `~/.kylinmemory/`，可通过 `KYLINMEMORY_HOME` 或 `--home` 指定；同一个数据目录建议由单个运行实例负责调度。
- 用户画像在本地加密存储，原始对话与其他记忆库不在该加密范围内，备份数据时请一并妥善保存画像密钥。
- 同一团队与助手下的 L2 场景在多用户间共享；如需完全隔离，请为不同主体分配独立数据目录，详见[存储与隔离说明](docs/usage.md#记忆层与存储)。

## 按模块验证

在源码仓库根目录安装开发依赖后，可按需单独验证任意模块（以下以 `retrieval` 为例）：

```bash
uv sync --locked --extra dev
bash scripts/run_tests.sh --list
bash scripts/run_tests.sh --unit retrieval -q
bash scripts/run_tests.sh --module retrieval -q
```

`--unit` 仅测试模块自身行为，`--module` 覆盖对应目录下的全部测试；将模块名替换为 `all` 时，脚本会为每组套件拉起独立进程以避免状态串扰。[查看模块清单与验证范围](docs/usage.md#按模块验证) · [完整使用参考](docs/usage.md)

kylinmemory 基于 Kylin Agent 的记忆子系统独立封装，采用 [MIT 许可证](LICENSE)。

[memory-architecture]: docs/images/kylinmemory-architecture.png
