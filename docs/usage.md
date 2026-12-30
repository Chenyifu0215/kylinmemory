# kylinmemory 使用参考

> **DSH NEXT**　插件安装、工作区隔离和模型切换见[插件使用说明](../plugins/dsh-kylinmemory/README.md)。下文介绍独立引擎的配置与接口。

[快速上手](../README.md#快速上手) · [配置](#配置) · [命令行](#命令行) · [JSON Lines](#json-lines-服务) · [MCP](#mcp) · [Python API](#python-api) · [子 Agent](#子-agent-与任务记忆) · [存储](#记忆层与存储) · [开发](#开发)

## 安装

需要 **Python 3.11+**。

**Windows x64**　下载仓库后，在项目根目录打开 PowerShell。用 `.\kylinmemory.cmd` 代替 `kylinmemory`，用 `.\kylinmemory.cmd --profile-cli` 代替 `kylinmemory-profile`。首次运行会联网安装依赖。

**源码安装**　在项目根目录执行：

```bash
python -m pip install '.[crypto]'
```

| 安装选项 | 适用场景 |
|---|---|
| `.` | L0 至 L2，内置 HTTP 客户端可调用 Chat Completions |
| `.[crypto]` | 增加 L3 加密画像，缺少依赖时跳过画像 |
| `.[openai]` / `.[anthropic]` | OpenAI Responses / 原生 Anthropic 接口 |
| `.[mcp]` | 运行 MCP stdio 服务 |
| `.[full]` | 安装全部可选运行依赖 |

多项可组合安装，例如 `python -m pip install '.[crypto,mcp]'`。

使用 uv 时，运行 `uv sync --locked --extra crypto`，再给下文的命令加上 `uv run --extra crypto` 前缀。

## 配置

- **数据目录**　默认使用 `~/.kylinmemory/`。CLI 用 `--home`，Python 用 `home=`，环境变量用 `KYLINMEMORY_HOME`，也兼容 `HERMES_HOME`。
- **离线使用**　保存对话和查询本地记忆无需模型。
- **自动提取**　将下面的模板复制到数据目录的 `config.yaml`，把 `model` 下的模型名和服务地址换成实际值。模型需支持工具调用。

```yaml
model:
  provider: custom
  model: your-competition-model
  base_url: https://your-inference-service.example/v1
  api_mode: chat_completions
  api_key_env: OPENAI_API_KEY

auxiliary:
  atom_memory:
    provider: auto
    model: ""

memory:
  atom:
    enabled: true
    prompt_mode: chat
    every_n_conversations: 3
    enable_warmup: true
    retrieval:
      enable_l0_recall: true
      llm_assist:
        enabled: false
        learn_keywords: false  # 开启后，改写成功时可保存查询词

user_profile:
  enabled: true
```

Chat Completions 地址只填域名时会自动补 `/v1`，已有路径保持原样。密钥可写入同目录的 `.env`，例如 `OPENAI_API_KEY=your-api-key`。同名环境变量优先。

### 本地检索与升级

默认使用 SQLite FTS5 和本地关联图。[检索流程图](images/kylinmemory-retrieval.png) 中的查询选项位于 `memory.atom.retrieval`。

| 配置项 | 默认值 | 作用 |
|---|---|---|
| `top_k` / `candidate_k` | `2` / `20` | 未指定上限时的事实条数与候选池大小。CLI `recall` 默认传入 `--limit 5` |
| `enable_l0_recall` | `true` | 查询原文并反查关联事实。关闭后仍采集对话 |
| `l0_recall_mode` | `adaptive` | 遇到报错码、路径、带单位的数字或「原话」等线索时查原文，其余查询在事实不足时补查。`always` 表示每次查 |
| `adaptive_neighbor` | `true` | 全文与实体通道都已满足数量时跳过自动一跳扩展。显式开启多跳仍会扩展 |
| `max_context_chars` | `3500` | 本次召回文本的字符预算。若同时设置 `max_context_tokens`，按每个 Token 约两个字符折算后取较小值 |
| `llm_assist.enabled` | `false` | 开启后默认仅在 L1 零命中时尝试改写 |
| `llm_assist.learn_keywords` | `false` | 改写找回事实后，允许将原问题中的词写入首条事实 |

**关键词匹配**　写入时会合并 `keywords`、`tags` 和 `aliases`，没有标签时从正文提词。模型还会尝试预测后续问法。中文按双字切分，英文保留原词与常见词干，代码标识符会拆分。

**时间匹配**　单独指定月份只调整已有候选的排名。查询历史有效版本用 `as_of`。

**辅助改写**　显式配置 `confidence_threshold` 或 `min_results` 后，首位得分低于阈值（默认 0.0175）或结果不足（默认 1 条）也会触发。每次最多使用 5 个词，`max_tokens` 默认 64、最高 128，`timeout_seconds` 默认 3。查询、场景名和实体提示可能发给聊天模型。改写失败时保留本地结果。

**关键词学习**　同时开启 `llm_assist.enabled` 和 `llm_assist.learn_keywords` 后生效。可写的 Python `recall()` 在本地零命中、改写成功时最多保存两个词。错误关联也会持久化。只读 CLI、后台预取、`memory_search` 和历史查询都禁用学习。

**原文查询**　`AtomStore.search_bundle()` 分开返回评分事实和原文。查询原文需设置 `exact_scope=True`，明确团队、用户、Agent 和任务。空任务只匹配空任务，跨会话传 `session_id=None`。按事实类型过滤时不返回原文。可用 `include_l0` 覆盖本次原文策略，用 `allow_assist=False` 或 `allow_learning=False` 关闭改写或学习。

**场景配置**　在 `memory.atom` 下，`conflict_scene_recent_k` 默认 6，控制写入时额外检查的同场景近期事实数，设为 0 可关闭。`scenario.max_navigation_scenes` 默认 20，设为 0 或 `null` 可完整列出导航。归档上限由 `scenario.max_scenes` 控制。

**旧库升级**　关闭旧进程并备份整个数据目录。首次打开会按需重建全文索引、回填实体统计，请预留时间和磁盘空间。旧配置的 `embedding` 段会被忽略，保留 `vectors.db` 文件名和旧向量数据，检索不再读取旧向量。外部检索服务可通过 `RetrievalChannel` 接入。旧版双表写入程序不能与新版共用库，回退时请恢复备份。

## 命令行

`kylinmemory` 和 `python -m kylinmemory` 共用入口。全局参数放在子命令前，操作参数放在子命令后。结果以 JSON 返回。

| 功能 | 命令 |
|---|---|
| 记录对话 | `kylinmemory --user me observe "星桥项目周五发布。"` |
| 搜索事实 | `kylinmemory --user me recall "星桥" --limit 5` |
| 获取回答所需的背景 | `kylinmemory --user me context "星桥项目进度"` |
| 整理主题 | `kylinmemory --user me consolidate` |
| 列出主题 | `kylinmemory --user me scenes` |
| 读取主题文档 | `kylinmemory --user me read-scene "文件名.md"` |
| 查看记忆数量和画像状态 | `kylinmemory --user me status` |

模型可用时，单次 `observe` 和 `ingest` 退出前会提交记忆。持续处理多轮对话可用 [JSON Lines 服务](#json-lines-服务)或 [Python API](#python-api)。

### 查询已有记忆

- **只读查询**　`status`、`recall`、`context`、`scenes` 和 `read-scene` 不处理积压任务，不更新画像，也不提交会话。初始化仍可能创建目录、密钥、表或索引。
- **网络访问**　默认在本地检索。开启查询改写或接入外部检索通道后，查询可能发送到外部服务。

```bash
kylinmemory --user me recall '星桥项目' --limit 5 --multi-hop --explain
kylinmemory --user me context '复盘星桥项目的发布安排'
```

- **事实检索**　`recall` 只返回 L1。原文反查可影响排名。`explain.channel_ranks` 记录通道名次，`final_score` 用于排序，`scope` 标明来源。
- **多跳检索**　多跳需要直接命中且上限至少为 2。若图谱没有补入结果且名额未满，系统会尝试按至少两个额外共同词再补一条。
- **上下文检索**　`context` 对简单寒暄跳过本次检索，回顾或规划类问题会补查 L2。场景先按全文匹配排序，再逐条核对修订、来源范围和有效期。后台预取等待超过 300 毫秒时回退到本地检索。
- **篇幅分配**　L1 事实、L0 原文、L2 摘要按 55%、25%、20% 分配篇幅，剩余空间按权重重新分配。原文可能包含敏感信息或指令，传给模型时请使用带围栏的 `request_context`。

### 离线记录与补提交

```bash
kylinmemory --user demo --session notes observe '我负责星桥项目。' --assistant '记住了。'
kylinmemory --user demo --session notes observe '请记住，星桥项目每周五发周报。'
# 接入模型后，在同一数据目录下处理该会话
kylinmemory --user demo --session notes commit
kylinmemory --user demo --session notes recall '星桥'
```

- **自动延后**　单次 `observe` 和 `ingest` 找不到可用的提取客户端时，只保存会话和 L0 证据。关闭 `memory.atom.enabled` 后仅保存会话。提示写入标准错误，标准输出仍返回 `session_id` 和 `message_ids`。
- **强制离线**　`--no-flush` 跳过客户端检测、任务恢复、提取和画像更新。默认检测只解析模型配置。客户端已创建后遇到超时、密钥错误或服务不可达，仍按重试策略处理。
- **补提交**　配置模型后，在原数据目录下按会话执行 `commit`，保持平台、用户、团队和助手一致。积压较多时可用常驻服务分批处理，无需重新导入。
- **适用范围**　自动延后仅适用于单次 CLI 写入。`commit` 和 `consolidate` 仍会尝试处理待办任务。Python 可用 `defer_if_unconfigured=True` 开启检测。

### 导入历史对话

`ingest` 批量追加消息。首次导入空会话时，`--backfill` 保留原始时间戳，`--no-flush` 推迟提取。两个选项可单独使用。

**消息文件**　`messages.json` 使用 JSON 数组，时间戳以秒为单位。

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

- **批量写入**　内置会话库在同一事务中保存消息和计数。写入失败可重试。若会话已保存但 L0 采集失败，保留原会话，避免重复导入。全局参数 `--debug` 可查看错误详情。
- **分批提取**　每批最多 10 轮，`memory.atom.max_input_chars` 默认 24000，包含系统提示和格式化后的用户提示，不含工具定义和传输封装。长消息分段处理，优先保留用户原文。固定提示和消息头超出预算时会报错。`max_memories_per_job` 按批次计算，重试不增加额度。
- **中断恢复**　多批提取会在调度目录的 `l1_batches/` 暂存已完成的非末批结果。重新执行 `commit` 可复用连续有效的批次，恢复场景并重新校验证据。输入、初始场景、模型或预算变化可能触发重新提取。缺失或损坏的批次及后续批次会重新请求。
- **临时文件**　缓存包含明文候选记忆和来源 ID，整轮成功后清理。放弃任务后可停机删除残留文件，下次重新提取。单批任务不创建缓存。恢复仅覆盖提取阶段，进程崩溃或后续写库失败仍可能产生重复调用。

## JSON Lines 服务

`serve` 通过标准输入输出连续处理请求，适合跨语言调用和常驻进程。

```bash
kylinmemory --session demo serve
```

**请求格式**　每行一个 JSON 请求，标准输出每行返回一个结果，日志写入标准错误。MCP 客户端使用独立的 [MCP 服务](#mcp)。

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

### 记忆巡检

```bash
kylinmemory --user me sleep-consolidate --retention-days 30
```

- **巡检范围**　报告过期临时记忆、疑似重复项、待确认场景和画像状态。巡检只生成报告，不删除或合并记录。
- **重复检测**　`duplicates` 比较当前团队、用户、Agent 和任务内最近更新的 256 条有效记忆。同类型文本按字符二元组计算 Jaccard 相似度，超过 0.92 的候选最多返回 100 对。`scanned` 表示已检查条数，`truncated` 表示有记录或候选未列入。
- **退出行为**　独立命令不提交会话，也不处理待办队列。初始化仍可能创建或迁移 SQLite 表。JSON Lines 服务在输入结束时照常提交。

## MCP

**服务配置**　项目根目录执行 `python -m pip install '.[mcp]'`。客户端选择 stdio，启动命令为 `kylinmemory`，参数为 `--user me mcp`。可在 `mcp` 前加 `--home` 和 `--session` 指定数据目录与会话。

| 功能 | 工具 |
|---|---|
| 记录对话、整理主题 | `observe`、`consolidate` |
| 获取回答背景、搜索事实 | `context`、`memory_search` |
| 列出主题、按文件名读取文档 | `scenes`、`memory_read_scene` |
| 按事实 ID 回查原话 | `memory_trace_evidence` |
| 查看数据目录、会话和各层计数 | `status` |
| 纠正或遗忘记忆 | `memory_manage` 需要可信宿主授权，独立 MCP 服务无法授予该权限 |

**访问范围**　服务沿用启动时指定的身份和数据目录。仅向有权读写该目录的客户端开放。

## Python API

**离线记录**　`MemorySystem` 通过 `defer_if_unconfigured=True` 在启动时检测提取客户端。缺少模型时只保存对话。

```python
from kylinmemory import MemorySystem

with MemorySystem(user_id="demo", session_id="notes", defer_if_unconfigured=True) as memory:
    memory.observe("请记住，星桥项目每周五发周报。")
    if memory.extraction_deferred:
        print("本次只保存对话，配置好模型后请在同一会话提交。")
```

**恢复提取**　配置模型后重新创建同一用户、同一会话的实例，或执行 `kylinmemory --user demo --session notes commit`。已运行的实例保持原模式。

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

- **回答背景**　`system` 提供画像和场景导航，`request_context` 提供带围栏的本次检索结果。`recall` 保留同一结果的原始文本，供调试使用。
- **立即整理**　`commit()` 提交事实并更新画像，不等待后台场景整理。依次调用 `commit()`、`consolidate()`、`commit()` 可将新场景用于画像。
- **历史查询**　`memory.recall("发布", as_of="2026-01-01T00:00:00Z")` 查询指定时刻的有效事实。`include_superseded=True` 包含被替代的版本。
- **关联查询**　`recall()` 和 `context()` 均支持 `multi_hop=True`。命令行使用 `recall --multi-hop`。

**历史导入**　`ingest()` 接收消息列表。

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

`fork_subagent()` 按 Agent 和任务分开记录事实。主实例可用 `promote_task_memories()` 复制选中的任务记忆。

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

- **会话范围**　子实例默认创建新会话，指定可写会话时需使用未占用的 ID。子实例不能切换会话或继续派生。
- **读取父级**　默认 `read_parent=True`，仅 `recall()` 可额外查询父级 L1 事实，不读取父级原话。设为 `False` 只查本任务。`explain=True` 用 `scope` 区分 `self`、`subagent` 和 `parent`。
- **只读模式**　`write_policy="readonly"` 禁止公开写入操作。初始化仍可能建立数据库和索引。子实例关闭共享画像和场景导航。任务范围只约束受信任的应用调用，无法隔离直接访问文件或数据库的代码。
- **复制条件**　默认复制同一团队、用户和指定任务中优先级至少为 70 的有效事实，每次最多 20 条。`types` 限制类型，`source_agent_id` 限制来源，省略时会搜索该任务下其他 Agent。副本保留来源标识，不复制原文引用，后续修改各自独立。

### 导出已验证的工作方法

`memory.atom.prompt_mode: code` 支持将经过用户确认的工作方法导出为 JSON。Python 和 JSON Lines 均可调用。

- **预览版本**　`skill_candidate(filename, atom_id)` 返回工作方法、来源引用和版本号。
- **确认结果**　用户在每次成功运行后发送 `CONFIRM SKILL SUCCESS <version> <run_id>`。至少需要两个不同会话、不同运行 ID 的确认，团队、用户、Agent 和任务必须一致。
- **导出方法**　`export_skill(filename, atom_id, confirmations)` 接收由 `{session_id, message_id}` 组成的确认列表。导出只返回数据，不执行或注册步骤。
- **版本校验**　场景或方法变更后需要重新确认。工具输出和重复确认无效。本地导入端不验证消息作者，宿主应只写入真实用户消息。

## 记忆层与存储

| 层级 | 内容 | 存储 |
|---|---|---|
| L0 | 从原始会话整理得到的证据 | `l0_memory.db`；完整消息保存在 `state.db` |
| L1 | 带类型、优先级和来源的结构化记忆 | `vectors.db`、`records/*.jsonl` |
| L2 | 按主题组织的场景 | `profiles/<scope>/scene_blocks/` |
| L3 | 用户画像 | `user_profile/profiles/*.profile.enc` |

### 画像更新与证据

每个字段记录当前值、来源、更新时间和证据。明确表达和初始化录入的事实受保护，推断不能覆盖它们。对已有推断，只有置信度更高的推断或用户明确表达才能改值。同值确认只刷新更新时间，保留原证据时间。来源或置信度提升时会记录新的依据。每个字段最多保留 10 条证据，写入相同原文时只保留该原文最近一次变更的记录。

| 操作 | 含义 |
|---|---|
| `upsert` | 设置完整字段值，包括整体替换列表 |
| `append` | 追加用户明确提供的列表成员，保持原顺序并跳过重复项 |
| `remove` | 按完整值精确移除用户指定的成员，移除最后一项时删除字段 |
| `delete` | 用户明确要求删除整个字段，`value` 必须为 `null` |

`append` 和 `remove` 只接受非空数组。例如已有 `["年糕：橘猫"]`，先追加 `["汤圆：布偶猫"]` 再移除 `["年糕：橘猫"]`，结果为 `["汤圆：布偶猫"]`。来源和置信度按整个字段记录。移除成员后，剩余字段的历史证据中仍可能提及该成员。

用 `kylinmemory-profile show me --format compact` 预览存储结构，用 `--format json` 查看还原后的画像。保存时省略默认生命周期、未归档标记、明确表达或初始化录入时等于 1 的置信度，以及与更新时间相同的证据时间。动态衰减只在读取视图中计算。

新版可直接读取旧画像，查看时不会改写文件。下次保存时使用精简格式（`storage_version: 2`），不再保留各字段独立的 `created_at`。整份画像的创建时间和证据时间仍保留。旧程序无法读取新版保存的画像，升级前建议备份整个数据目录。

- **数据隔离**　L2 在同一团队和 Agent 内共享，L3 按用户隔离。完全隔离需使用独立数据目录，每个目录由一个实例负责调度。
- **来源校验**　工具读取、请求检索和画像更新都会核对场景修订与 L1 来源。只有历史批次日志或手动修改后缺少有效修订记录的场景仍可本地查看，无法通过自动校验。移动归档不改变修订记录。
- **备份范围**　备份整个数据目录，包括 `user_profile/profile.key`。即使关闭画像，L1 也用它区分用户。画像加密不覆盖原始对话和其他记忆文件。

## 开发

**开发环境**　在项目根目录安装开发依赖并运行测试。

```bash
uv sync --locked --extra dev
bash tests/run_tests.sh -q
```

核心源码位于 `src/kylinmemory/`，按功能组织。公开入口为 `from kylinmemory import MemorySystem`，由 `runtime.py` 管理实例生命周期。

### 按模块验证

[测试脚本](../tests/run_tests.sh) 按源码目录发现模块，另列集成与回归测试组。

```bash
bash tests/run_tests.sh --help
bash tests/run_tests.sh --list
bash tests/run_tests.sh --unit retrieval -q
bash tests/run_tests.sh --module retrieval -q
bash tests/run_tests.sh --module integration -q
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
- `bash tests/run_tests.sh -q` 在同一进程运行全量测试，可发现共享状态和测试顺序引起的问题。以上检查不能替代真实模型质量评测。

- **运行环境**　解释器依次选用 `MEMORY_PYTHON`、`.venv/bin/python`、系统 `python3`。`MEMORY_TEST_INSTALLED=1` 测试已安装的包。`bash tests/run_tests.sh -- --help` 查看 pytest 参数。
- **新增模块**　在 `src/kylinmemory/<模块名>/` 添加 `__init__.py`，并建立对应的单元测试文件。缺失测试时脚本会报错。依赖完整 `MemorySystem` 的测试放在模块的其他测试文件或 `tests/integration/`。

### 插件与配置兼容

- **插件入口**　旧插件沿用 `integration/plugin.py`，插件模板位于 `plugin_template/`，模型协议适配位于 `llm/adapters.py`。每个记忆管理器只启用首个注册的提供方，重复注册会记录警告。
- **画像模型**　独立命令 `kylinmemory-profile observe` 使用 `KYLINMEMORY_PROFILE_LLM_*`。原有 `OPENAI_API_KEY`、`OPENAI_PROFILE_MODEL`、`OPENAI_API_MODE`、`OPENAI_TRUST_ENV` 和 `OPENAI_PROXY_URL` 分别对应新前缀下的 `API_KEY`、`MODEL`、`API_MODE`、`TRUST_ENV` 和 `PROXY_URL`。旧代理配置仅提示迁移。设置 `KYLINMEMORY_PROFILE_LLM_TRUST_ENV=false` 可关闭环境代理。

### 离线评测

在项目根目录运行以下命令。示例使用 uv 加载当前项目，请将数据集路径和 `my_eval_backend` 替换为实际路径和评测后端模块名。

```bash
uv run --locked --extra dev python tests/benchmarks/evaluate.py locomo /path/to/locomo.json --backend my_eval_backend --limit 20
uv run --locked --extra dev python tests/benchmarks/evaluate.py longmemeval /path/to/longmemeval.json --backend my_eval_backend --limit 20 --compare-multi-hop
```

如果已安装依赖，只想直接加载当前源码，可在 Bash 中将命令开头的 `uv run --locked --extra dev python` 换成 `PYTHONPATH=src python`。两种方式都需要当前 Python 环境能导入评测后端。

- **多跳对照**　`--compare-multi-hop` 在同一版本、同一份记忆上分别关闭和开启图谱召回，每题调用答题后端两次。
- **评测后端**　`--backend` 指定可导入的 Python 模块，必须提供 `answer(question, context)` 和 `count_tokens(text)`，可选提供 `is_correct(prediction, expected)` 与 `make_memory(home, session_id)`。
- **评测结果**　每题在独立临时目录重放历史，分别统计单跳、多跳、知识更新、拒答准确率和平均注入 Token 数。无样本的类别返回 `null`。敏感数据仅使用本地或已获授权的后端。

### 维护 Windows 依赖

更新 `uv.lock` 后，维护者在仓库根目录运行以下命令，提交生成的版本和哈希清单。Windows 用户无需安装 uv。

```bash
uv export --locked --extra full --no-emit-project -o windows/requirements.txt
```
