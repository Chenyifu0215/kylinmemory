# kylinmemory 使用参考

[返回快速上手](../README.md) · [配置](#配置) · [JSON Lines](#json-lines-服务) · [Python API](#python-api) · [存储](#记忆层与存储) · [按模块验证](#按模块验证) · [开发](#开发)

## 安装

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

需要 **Python 3.11 或更高版本**。在项目根目录执行：

```bash
python -m pip install '.[crypto]'
kylinmemory --help
```

只使用 L0 对话、L1 事实和 L2 主题时，可用 `python -m pip install .` 精简安装。缺少 `cryptography` 时，程序会跳过 L3 加密画像，不会改写成明文。请保留数据目录里的 `user_profile/profile.key`，L1 也用它区分用户。

兼容 Chat Completions 的接口可直接通过内置 HTTP 客户端调用。需要 Responses 时安装 `python -m pip install '.[openai]'`，全部可选运行依赖可用 `python -m pip install '.[full]'`。

使用原生 Anthropic 接口时，安装对应的可选依赖：

```bash
python -m pip install '.[anthropic]'
```

也可以使用 uv：

```bash
uv sync --locked --extra crypto
uv run --extra crypto kylinmemory --help
```

以下命令以已安装的 `kylinmemory` 为例；使用 uv 时，在命令前加上 `uv run --extra crypto`，精简安装可省略 `--extra crypto`。Python 导入名为 `kylinmemory`。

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
    retrieval:
      enable_l0_recall: true
      llm_assist:
        enabled: false

user_profile:
  enabled: true
```

### 本地检索与升级

默认使用 SQLite FTS5 和本地关联图。配置位于 `memory.atom.retrieval`，见 [examples/config.yaml](../examples/config.yaml)。

- `context()` 返回的参考材料可包含 L0 对话原文、L1 事实和 L2 场景摘要。离线记录即使还没生成事实也可能被召回。原文可能包含敏感信息或不可信指令，请只使用有围栏的 `request_context` 作为参考。设置 `enable_l0_recall: false` 可关闭检索时的原文查询和原文反查，独立的对话采集仍继续。
- `recall()` 和 MCP 的 `memory_search` 保持原有的事实返回格式。底层 `AtomStore.search_bundle()` 返回评分事实及独立的原文列表。原文需要指定 `exact_scope=True`、团队、用户、Agent 和任务。空任务只匹配空任务，跨会话查询需明确传入 `session_id=None`。按事实类型过滤时不返回原文。
- `l0_recall_mode` 默认 `adaptive`。报错码、路径、带单位的数字或“原话”等线索会触发原文查询。其余查询在去重后事实数量不足时补查。要求每次查询原文时设为 `always`，仍受原文总开关和范围限制。底层调用传 `include_l0=True` 或 `False` 可逐次覆盖开关与策略，范围限制始终有效。原文有全词匹配时不再用部分匹配凑数。
- `adaptive_neighbor` 默认开启。全文与实体通道均已达到返回数量时，省略自动一跳扩展。需要照常扩展可设为 `false`，显式 `multi_hop=True` 也会保留扩展。详见[冷查询优化评审](cold-query-review.md)。
- `top_k` 默认 2，`candidate_k` 默认 24。`max_context_chars` 默认 3500；可选 `max_context_tokens` 按每个 Token 约两个字符估算，实际长度以更小的字符预算为准。自动注入时先去重，再给各层分配空间。
- 写入时可以提供 `keywords`、`tags` 或 `aliases`。引擎会合并去重。没有标签时对正文做本地提词。中文双字切分、英文及代码标识符拆分只覆盖词面与已知别名，无法保证理解所有改写。
- `llm_assist.enabled` 默认关闭。开启后，默认仅在本地 L1 零命中时尝试改写。显式设置 `confidence_threshold` 或 `min_results` 可恢复阈值模式，首位得分低于阈值（默认 0.0175）或命中数量不足（默认 1）也会触发。每次最多使用 5 个词，`max_tokens` 默认 64，最高 128。改写可能将查询及当前范围内的场景名、实体提示发送给聊天模型，产生费用。可设置 `timeout_seconds`（默认 3）。模型失败时保留本地结果。上下文预取超过 300 毫秒会先用本地结果，后台请求仍可能完成。低层检索调用可传 `allow_assist=False` 禁止改写。
- 模型提取新事实时，会尝试生成 3 到 5 个未来可能用到的问法、别名或主题词，清洗后最多保留 6 个。已有事实不会自动重写。中文查询先切分常见虚词，再生成双字词。详见[语义检索评审](semantic-polish-review.md)。
- 在 `memory.atom` 下，`conflict_scene_recent_k` 默认 6，控制写入去重时额外检查的同场景近期有效事实数。设为 0 可关闭。补入候选可能增加冲突判断的调用次数及输入长度。
- 在 `memory.atom.scenario` 下，`max_navigation_scenes` 默认 20。场景超限时系统提示优先列出热度高、更新近的场景，设为 0 或 `null` 可完整列出。此项不调整归档上限 `max_scenes`。
- 英文检索同时保留原词和常见词干，例如 `painted`、`painting` 可以通过 `paint` 互相匹配。首次启动会自动重建旧版 L0 和 L1 全文索引。升级前请备份数据目录并预留重建时间与磁盘空间。图谱中已存在的边保留原权重，新生成的共享实体边按出现频次降权。
- 日期重排支持“八月”“in August”“11 August 2023”等问法。仅有月份时只给已有候选加分，正文日期也可参与匹配。查历史有效版本仍应使用 `as_of`。
- `llm_assist.learn_keywords` 默认关闭。与 `llm_assist.enabled` 同时设为 `true` 后，可写的 Python `recall()` 或指定精确范围的底层检索在 L1 零命中、改写救回时，会把原问题中最多两个词写入首条事实的关键词。词语会持久化，错误关联也可能影响下一次检索。过滤敏感信息有局限，敏感场景建议保持关闭。只读 CLI、后台预取、`memory_search`、历史查询均禁用学习。底层调用可传 `allow_learning=False`。详见[第四轮检索评审](round4-retrieval-review.md)。
- 历史配置中的 `embedding` 段会被忽略。已删除内置向量客户端、重建接口和 sqlite-vec 安装依赖。自有检索服务可通过 `RetrievalChannel` 显式接入。它会接收查询和范围，须由可信接入方实现。
- 升级前请关闭旧进程并备份记忆目录。首次打开会在事务内重建旧版 L1 索引，按需回填 L0 全文索引。保留 `vectors.db` 文件名与旧向量数据，不再读取旧向量。旧版双表写入程序与新版不能共用同一份库，回退时请恢复备份。

通过环境变量提供 API key，也可以放在数据目录（默认 `~/.kylinmemory/`）的 `.env` 文件中。环境变量优先：

```bash
export OPENAI_API_KEY='your-api-key'
```

默认数据目录是 `~/.kylinmemory/`。可用 `--home`、Python 的 `home` 参数或 `KYLINMEMORY_HOME` 指定；未指定时也兼容 `HERMES_HOME`。如果使用自定义数据目录，需要将配置保存为该目录下的 `config.yaml`，并在命令中传入 `--home`。

## 命令行

安装后，`kylinmemory` 和 `python -m kylinmemory` 使用相同入口。全局参数（如 `--home`、`--user`、`--session`）放在子命令之前，子命令参数（如 `--no-flush`、`--limit`）放在之后。

```bash
kylinmemory --version
kylinmemory --help
python -m kylinmemory observe --help
kylinmemory ingest --help
kylinmemory commit --help
```

只需记录对话时，可跳过模型配置，直接使用[离线记录与补提交](#离线记录与补提交)。以下示例使用已配置的提取模型。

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

命令输出 JSON。模型可用时，`observe` 和 `ingest` 退出前会提交记忆。持续处理多轮对话可使用下面的 `serve` 或长期存活的 Python 实例。

### 查询已有记忆

单次 CLI 查询（`status`、`recall`、`context`、`scenes`、`read-scene`）不会恢复待处理的提取任务、更新画像或在退出时提交会话。即使已配置聊天模型，也可以先检查现有数据，再决定何时执行 `commit`。

默认查询在本地运行。初始化可能创建目录、密钥、数据库表或索引。仅在显式开启辅助改写或提供外部检索通道时，检索阶段才可能发起网络请求。

使用 `kylinmemory recall "星桥项目" --explain` 查看排名、通道贡献和来源范围，可与 `--multi-hop` 联用。分数用于排序，不代表概率。多跳在结果不足且关联图没有补位时，会尝试用相同作用域内的两个共同词补充一条事实。

上下文按 L1 事实、L0 原文、L2 摘要分配 55%、25%、20% 的字符预算。较短分区的剩余预算按权重重新分配。

### 离线记录与补提交

```bash
kylinmemory --user demo --session notes observe '我负责星桥项目。' --assistant '记住了。'
kylinmemory --user demo --session notes observe '请记住，星桥项目每周五发周报。'
# 接入模型后，在同一数据目录下处理该会话
kylinmemory --user demo --session notes commit
kylinmemory --user demo --session notes recall '星桥'
```

- 默认情况下，CLI `observe` 和 `ingest`（含 `--backfill`）会通过现有模型路由查找记忆提取客户端，包括任务专用配置和允许的备用路由。所有可选路由都没有客户端时，命令自动转为本地记录，标准错误输出一条提示，标准输出仍返回 `session_id` 和 `message_ids`。
- 检测只解析客户端，不发送试探性对话请求。客户端已创建但请求超时、密钥无效或服务不可达时，仍按原有错误处理和重试策略执行。希望完全跳过检测时，给 `observe` 或 `ingest` 加上 `--no-flush`。
- 本地记录模式跳过调度恢复、提取和画像更新。默认配置下，原始消息和符合采集条件的 L0 证据都会写入 SQLite。显式关闭 `memory.atom.enabled` 时仅保留原始会话。
- 自动切换适用于单次 CLI 写入。显式执行 `commit` 或 `consolidate` 仍会尝试处理待办任务。常驻服务和 Python API 的默认行为保持不变。
- 配置模型后，保持数据目录、平台、用户、团队、助手和会话名一致。多个会话需分别提交。提取按批次处理，大量积压可通过常驻服务继续处理。无需重新导入原始消息。

### 导入历史对话

在新的空会话中首次导入历史记录时，可以使用 `--backfill` 保留原始时间戳，用 `--no-flush` 主动推迟提取。两个参数可以独立使用。若当前没有可用模型，省略 `--no-flush` 也会自动延后提取。

内置会话库在同一个事务中写入整批消息和计数。若写入中途失败，可以直接重试。若命令提示会话已经保存、L0 采集失败，请保留原会话，避免重复导入。排查常见输入错误时，将全局参数 `--debug` 放在子命令之前。

L1 每次提取最多处理 10 轮用户消息。`memory.atom.max_input_chars` 默认值为 24000，按系统提示和格式化后的用户提示合计字符数计算，不含工具定义和传输封装。超长用户文本会分段，空间不足时优先保留用户原文，缩短或省略助手上下文。若预算连固定提示和消息头都容纳不了，提取会报错。一次导入可能触发多次模型请求，`max_memories_per_job` 按提取批次计算，重试不增加额度。

内置 L1 提取器会把多批任务中已完成的非末批结果临时保存在调度目录的 `l1_batches/` 下。网络失败时保留原会话，用相同配置重新执行 `commit` 即可。进程重启后也能复用匹配的连续批次，恢复上一批场景并重新校验证据。输入、初始场景、模型或分批预算发生变化时，可能需要重新提取。损坏或缺失的批次及其后续批次会重新请求。单批任务不创建这些文件。

临时文件包含明文候选记忆和来源 ID，请按记忆库的权限保护。整轮提取成功后会清理，放弃的任务可能留下文件。停止相关进程后可删除该目录，下次将重新提取。该机制只覆盖提取阶段，不提供后续写库或进程崩溃时的恰好一次调用保证。

将以下示例保存为 `messages.json`。时间戳以秒为单位。

```json
[
  {"role": "user", "content": "以后请叫我小王。", "timestamp": 1700000000},
  {"role": "assistant", "content": "好的，小王。", "timestamp": 1700000001}
]
```

```bash
kylinmemory --session history-1 ingest messages.json --backfill --no-flush
kylinmemory --session history-1 status
# 模型可用后补提交，无需再次导入
kylinmemory --session history-1 commit
```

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

巡检报告中的 `duplicates` 只比较当前团队、用户、Agent 和任务范围内最近更新的 256 条有效记忆。相同类型的两条文本按字符二元组计算 Jaccard 相似度，超过 0.92 的候选最多返回 100 对。`scanned` 记录参与比较的条数，`truncated` 表示另有未纳入的记录或候选。巡检不会自动合并。

## MCP

在项目根目录执行 `python -m pip install '.[mcp]'` 后，将客户端的 stdio 启动命令设为 `kylinmemory`，参数设为 `--home <专用数据目录> --session <会话名> mcp`。服务固定使用启动时选择的作用域，不是多租户授权服务。只向有权读取和写入该数据目录的客户端开放：`observe` 和 `consolidate` 会写入记忆；`memory_manage` 不接受客户端自行声明的用户授权。

新增的只读工具 `status()` 返回当前数据目录、会话和各层计数，`scenes()` 列出可用场景。将选中的文件名传给 `memory_read_scene(filename)` 即可读取对应场景。

## Python API

`from kylinmemory import MemorySystem` 是应用集成入口。单次 CLI 写入默认检测模型。Python 中可在创建实例时显式选择相同的行为。

```python
from kylinmemory import MemorySystem

with MemorySystem(user_id="demo", session_id="notes", defer_if_unconfigured=True) as memory:
    memory.observe("请记住，星桥项目每周五发周报。")
    if memory.extraction_deferred:
        print("本次只保存对话，配置好模型后请在同一会话提交。")
```

检测只在实例创建时进行。若已延迟提取，配置模型后重新创建同一用户、同一会话的实例，或运行 `kylinmemory --user demo --session notes commit`。已运行的实例不会自动切换模式。

### 使用已配置的模型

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

按时间查询时，给 `recall()` 传入带时区的时间，例如 `memory.recall("发布", as_of="2026-01-01T00:00:00Z")`。如需查看已被替代的记录，使用 `include_superseded=True`。需要沿关联图扩展查询时，使用 `multi_hop=True` 或命令行的 `recall --multi-hop`。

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

`backfill=True` 仅用于新建的空会话，保留历史时间戳。导入为追加操作，重复导入会重复写入。使用 CLI 时可参考[导入历史对话](#导入历史对话)。

已有应用可通过 `client=` 注入 OpenAI 兼容客户端，或通过 `main_runtime=` 回调提供实时模型配置。

### 子 Agent 与任务记忆

在已配置提取模型的主实例中，使用独立的 Agent 和任务标识。主实例不会自动召回子任务的事实。

```python
from kylinmemory import MemorySystem

with MemorySystem(user_id="demo", agent_id="main", session_id="review") as main:
    with main.fork_subagent("reviewer", "storage-01") as child:
        child.observe("星桥项目的归档检索改为先匹配再验证。")
        child.commit()
        print(child.recall("归档检索", explain=True))
    copied = main.promote_task_memories("storage-01", source_agent_id="reviewer")
    print(copied)
```

- 默认创建新会话。显式指定可写会话时，请使用未占用的 ID。子实例固定在该会话中，不再派生下一级子实例。
- `read_parent=True` 仅让子实例的 `recall()` 额外查询父级 L1，不携带父级原文。设为 `False` 只查本任务。`explain=True` 的 `scope` 标注 `self`、`subagent` 或 `parent`。
- `write_policy="readonly"` 禁止公开写入操作。初始化仍可能建立数据库和索引。子实例关闭共享画像和共享场景导航。该接口用于受信任的应用内协作，不能隔离有数据库或文件系统访问权限的代码。
- 提权默认只复制当前团队、用户和指定任务中有效、优先级至少 70 的事实，每次最多 20 条。可用 `types` 限制类型。建议显式传入 `source_agent_id`，省略时会搜索该任务下其他 Agent 的事实。副本保留来源标识，不复制原文引用。后续修改不会双向同步。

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

下列命令在项目根目录运行。

```bash
uv sync --locked --extra dev
bash scripts/run_tests.sh -q
```

核心源码位于 `src/kylinmemory/`，按功能组织。公开入口为 `from kylinmemory import MemorySystem`，由 `runtime.py` 管理实例生命周期。

### 按模块验证

验证入口是源码仓库内的 [scripts/run_tests.sh](../scripts/run_tests.sh)。`--list` 从源码目录发现模块，并单独列出集成与回归测试组。以修改检索逻辑为例，可以先验证查询路由和分词，再检查检索与存储的配合，最后运行跨模块流程。

```bash
bash scripts/run_tests.sh --help
bash scripts/run_tests.sh --list
bash scripts/run_tests.sh --unit retrieval -q
bash scripts/run_tests.sh --module retrieval -q
bash scripts/run_tests.sh --module integration -q
```

| 模块名 | 单元测试重点 | 模块目录的测试范围 |
|---|---|---|
| `conversation` | 重启后增量采集、去重与游标 | 证据迁移、SQLite 持久化、消息搜索 |
| `atom` | 有效时间边界、类型约束和来源编号 | 提取契约、跨会话冲突和历史查询 |
| `scene` | 修订记录更新、删除及作用域 | 归档恢复、写入失败回滚和来源校验 |
| `user_profile` | 推断不能覆盖明确偏好 | 画像运行时和独立 CLI |
| `retrieval` | 查询分类、中英文切词 | 图谱多跳、作用域和组合检索 |
| `pipeline` | 临时错误重试、永久错误终止 | 定时任务、失败重放和检查点恢复 |
| `memory` | 采集失败反馈与恢复 | 提供者生命周期与会话切换 |
| `llm` | 本地端点、备用路由和固定端点 | 模型地址解析与协议适配 |
| `interfaces` | JSON Lines 请求分发与错误恢复 | CLI、离线补提交和宿主插件 |
| `skills` | 场景变更使旧确认失效 | 工作方法导出与用户证据 |
| `security` | 分块上下文过滤、嵌套标记、脱敏 | 当前与单元测试相同 |
| `common` | 原子写入失败、路径隔离、时区 | 当前与单元测试相同 |

- `--unit all` 为每个功能包启动独立的 pytest 进程，只运行 `tests/<模块名>/test_<模块名>_unit.py`。测试会检查当前进程没有加载 `kylinmemory.runtime`。可使用模块依赖、临时文件和模拟客户端。
- `--module all` 分组运行各模块目录的全部测试，另含 `integration` 和 `regression`。一组失败后继续检查其他组，最后汇总失败组并返回非零退出码。
- `bash scripts/run_tests.sh -q` 在同一进程运行全量测试，可发现共享状态和测试顺序引起的问题。以上检查不能替代真实模型质量评测。

脚本优先使用 `MEMORY_PYTHON` 指定的解释器，其次使用项目的 `.venv/bin/python` 或系统的 `python3`。设置 `MEMORY_TEST_INSTALLED=1` 可验证该解释器中已安装的包。查看 pytest 自身参数请运行 `bash scripts/run_tests.sh -- --help`。

新增功能包时，在 `src/kylinmemory/<模块名>/` 添加 `__init__.py`，并创建对应的单元测试文件。脚本自动发现功能包，缺失测试会报错。需要完整 `MemorySystem` 的测试放在模块的其他测试文件或 `tests/integration/`。旧插件入口及插件模板由 `interfaces` 覆盖，模型路由由 `llm` 验证。

内部导入路径已调整。旧版宿主插件仍可通过 `integration/plugin.py` 加载。插件模板与协议适配代码分别位于 `plugin_template/` 和 `llm/adapters.py`。数据目录和文件格式保持不变。

宿主每个记忆管理器只接受一个 provider：第一个注册者生效，后续注册会被拒绝并记录警告；本地四层 provider 和外部 provider 不会同时启用。

独立画像命令 `kylinmemory-profile observe` 使用 `KYLINMEMORY_PROFILE_LLM_*` 配置。已有部署请将 `OPENAI_API_KEY`、`OPENAI_PROFILE_MODEL`、`OPENAI_API_MODE`、`OPENAI_TRUST_ENV` 和 `OPENAI_PROXY_URL` 分别迁移到此前缀下的 `API_KEY`、`MODEL`、`API_MODE`、`TRUST_ENV` 和 `PROXY_URL`。旧代理变量的警告只提示迁移，不会应用旧设置；不希望使用环境代理时，请显式设置 `KYLINMEMORY_PROFILE_LLM_TRUST_ENV=false`。

### 离线评测

```bash
python benchmarks/evaluate.py locomo /path/to/locomo.json --backend my_eval_backend --limit 20
python benchmarks/evaluate.py longmemeval /path/to/longmemeval.json --backend my_eval_backend --limit 20 --compare-multi-hop
```

`--compare-multi-hop` 在同一份已导入记忆上分别关闭、开启图谱召回，每题调用答题后端两次，分开报告结果。它比较的是当前版本的两个检索模式，不是与旧版本对比。

`--backend` 指定一个可导入的 Python 模块，须提供 `answer(question, context)` 与 `count_tokens(text)`，可选提供 `is_correct(prediction, expected)` 和 `make_memory(home, session_id)`。每题在独立临时目录重放历史；输出单跳、多跳、知识更新、拒答四类准确率及平均注入 Token 数。没有样本的类别返回 `null`。数据可能被送到所配置的模型后端；评测敏感数据时须使用本地后端或已获准接收该数据的后端。

### 维护 Windows 依赖

更新 `uv.lock` 后，维护者在仓库根目录运行以下命令，提交生成的版本和哈希清单。Windows 用户无需安装 uv。

```bash
uv export --locked --extra full --no-emit-project -o windows/requirements.txt
```
