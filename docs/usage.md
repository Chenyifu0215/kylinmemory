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
    every_n_conversations: 5
    retrieval:
      llm_assist:
        enabled: false
        learn_keywords: false  # 开启后，改写成功时可保存查询词

user_profile:
  enabled: true
  batch_size: 5           # 待处理画像原子数
  max_pending_turns: 20   # 本次运行中自上次处理后累计的用户轮数
```

Chat Completions 地址只填域名时会自动补 `/v1`，已有路径保持原样。密钥可写入同目录的 `.env`，例如 `OPENAI_API_KEY=your-api-key`。同名环境变量优先。

### 本地检索与升级

默认使用 SQLite FTS5 和本地关联图。[检索流程图](images/kylinmemory-retrieval.png) 中的查询选项位于 `memory.atom.retrieval`。

| 配置项 | 默认值 | 作用 |
|---|---|---|
| `top_k` / `candidate_k` | `2` / `20` | 未指定上限时的事实条数与候选池大小。CLI `recall` 默认传入 `--limit 5` |
| `max_context_chars` | `3500` | 本次召回文本的字符预算。若同时设置 `max_context_tokens`，按每个 Token 约两个字符折算后取较小值 |
| `llm_assist.enabled` | `false` | 开启后，L1 零命中或单次检索证据薄弱时尝试改写 |
| `llm_assist.learn_keywords` | `false` | 改写找回事实后，允许将原问题中的词写入首条事实 |

**提取与检索**　L1 自动去重。提取间隔大于两轮时，从一轮开始逐步加倍至配置的间隔。检索时，全文命中与实体候选一起参与排序。单次检索限制高频实体扩散，支持多实体交集。请求多条结果时，前两条直接命中的记忆可以沿显式关系或同一 L2 事件补证，保留首位。额外多跳扩展由调用方指定。

**高频实体**　单次检索的全文和实体候选都已满，且问题包含高频实体时，系统可用剩余主题词补查一次全文索引。例如，检索“小林去过哪些地方”时，没写“小林”的相关话轮也有机会参与排序。对于列举、计数等问题，若多个场景都有主题命中，前两名保持原位，后面同一场景的重复命中会适当降权。该调整不增加返回条数，也不调用模型。

**原文注入**　遇到原话、报错码、路径或带单位的数字等线索时，优先查 L0 并反查关联事实。其他问题在事实不足时补查 L0。组装回答上下文时，普通查询可省略已被同来源 L1 明确覆盖的用户原文。追问原话、证据或精确标识时保留已召回的原文。未命中 L1、来源不一致或无法确认覆盖时也保留。原文仍受脱敏和上下文长度限制。

直接调用 `AtomStore.search` 或 `search_bundle` 时，省略 `session_id`、传入 `None` 或空字符串均表示不限定会话。非空 ID 只查询指定会话。`exact_scope=True` 仍会精确匹配团队、用户、智能体和任务，包括空任务 ID。

**关键词匹配**　写入时合并 `keywords`、`tags` 和 `aliases`。整词与实体相同的关键词会被剔除，比较时统一全半角、大小写和空白。只与正文重复的词仍可保留。模型可提供最多 6 个关键词，包括有依据的原词、口语别名和场景类别，不必凑数。最终没有关键词时 SQLite 存为 `NULL`。全文索引仍检索正文，不再从正文自动补词。中文按双字切分，代码标识符会拆分。L1 全文索引和查询由 SQLite FTS5 的 `porter unicode61` 统一处理英文词干。升级后首次打开已有数据库时，系统会自动重建 L1 全文索引，保留原始记忆和来源关联。L0 和 L2 沿用原有分词方式。

**时间匹配**　内置 L1 提取器按消息在配置时区的日历日期解析相对时间。多条来源或一条消息含多个事实时，只有与该事实匹配的日期唯一才补录。仅对模型误抄发言日期且原文有明确相对时间依据的情况尝试纠正，保留原文中的绝对日期和模型给出的日期范围。单独指定月份只调整已有候选的排名。查询历史有效版本用 `as_of`。

**时间问答**　`context()` 和评测的 `--qa` 模式会区分 L1 事件日期和 L0 的 `[sent]` 发言日期。问及事件时间时，原话旁可附上单一相对年月或上周的日历范围。例如，5 月 25 日说的“下个月”只标到 6 月，“上周”按周一至周日计算。该说明仅用于本次回答，不改写原文或已保存的事实。

顶层 `timezone` 可填 IANA 时区名，例如 `Asia/Shanghai`。留空时按 UTC 处理。系统需安装对应时区数据。提取提示词和“昨天”“上周一”等相对日期共用此设置，已保存的年月日按原精度保留。有效期和具体时刻按 UTC 存储。CLI 示例为 `kylinmemory recall 发布 --as-of 2026-12-28T00:30:00+08:00`，查询时间必须带偏移量或 `Z`。

**原词补录**　内置 L1 提取器在模型返回后，从该条记忆引用的已预处理用户消息里补录最多 8 个原词，与模型关键词合并存储。优先保留型号、引号内的中文名称、专名和数字。无引号中文片段排在普通英文词之前。同一优先级下，优先保留在本批次较少候选记忆中出现的词，同一条记忆内重复提及只算一次。通常按句子与候选正文、实体的词项交集确定唯一归属。多条记忆引用同一条中文消息时按分句判断。跳过归属不明、基本身份、隐私边界和指令类记忆。普通英文小写词从 5 个字母起参与筛选，过滤 playing 等高频词，保留 hiking、camping 等活动词。

无引号中文按常用口语边界提取 2–8 字的连续原文片段，每条记忆最多补 6 个，计入上述 8 个名额。正文、实体和已有关键词已覆盖全部双字词项时不补。例如“我不喝美式，早上通勤必点瑞幸的生椰拿铁”可补“瑞幸”和“生椰拿铁”。若模型完全改写原句，只有一条被引用的用户消息、一个候选和一个有效分句时，中英文都可给非否定摘要补词，无需匹配指定动词。含中文的句子最多 48 字，逗号分开的时间、地点等限定语可与单个事实一起处理。此规则可能误判归属。

含凭证等敏感标记的整条消息跳过补录。明确声明身份、更正或要求遗忘时跳过对应句子，普通否定只跳过所在分句。同一提取批次中，遗忘请求点名的原词也会从其他句子的自动补录候选中剔除。该规则只控制本地补词，不修改模型返回的关键词或已有记忆。筛选依赖文字匹配，可能遗漏专名或引入无关词。既有记录不会批量回填。

**辅助改写**　启用后，L1 零命中可触发一次改写。单次检索已有结果且允许返回至少两条时，以下条件同时满足也可改写。严格 AND 已执行且零命中，实测最高句内覆盖率低于 0.4，并且没有精确命中所在范围内提及次数不超过 8 的实体。显式配置 `confidence_threshold` 或 `min_results` 后，得分低于阈值（默认 0.0175）或结果不足（默认 1 条）也会触发。阈值使用问题重排前首位记录的句级加权前得分，避免仅因重排换了首位就多调用模型。

偏好查询沿用本地 persona 召回和通用改写条件。单跳检索保留本地首位，剩余位置按原查询与改写结果的倒数排名之和排序，同一条记忆只返回一次。能识别提问主体时，仅匹配主体、缺少主题词的本地候选可以补空位，不额外计票。明确查原文且单条有效用户原文覆盖至少 75% 查询词项时，跳过改写。每次最多使用 5 个词，`max_tokens` 默认 64、最高 128，`timeout_seconds` 默认 3。内置改写只向模型发送经过脱敏的查询，不带场景和实体列表。自定义改写回调仍能接收范围内的词表提示。改写失败时保留本地结果。

**关键词学习**　同时开启 `llm_assist.enabled` 和 `llm_assist.learn_keywords` 后生效。可写的 Python `recall()` 在本地零命中、改写成功时最多保存两个词。错误关联也会持久化。只读 CLI、后台预取、`memory_search` 和历史查询都禁用学习。

**原文查询**　`AtomStore.search_bundle()` 分开返回评分事实和原文。查询原文需设置 `exact_scope=True`，明确团队、用户、Agent 和任务。空任务只匹配空任务，跨会话传 `session_id=None`。按事实类型过滤时不返回原文。可用 `allow_assist=False` 或 `allow_learning=False` 关闭改写或学习。

**场景配置**　在 `memory.atom` 下，`conflict_scene_recent_k` 默认 6，控制写入时额外检查的同场景近期事实数，设为 0 可关闭。`scenario.max_navigation_scenes` 默认 20，设为 0 或 `null` 可完整列出导航。`scenario.event_window_days` 默认 7，控制自动续接事件的时间窗口。导航条数不限制档案总数。

**存储变更**　内置会话、L0、L1 和 L2 事件档案共用 `memory.db`。请使用新数据目录，旧库不会自动迁移。接入外部会话存储时，宿主仍管理自己的数据库。

## 命令行

`kylinmemory` 和 `python -m kylinmemory` 共用入口。全局参数放在子命令前，操作参数放在子命令后。结果以 JSON 返回。

| 功能 | 命令 |
|---|---|
| 记录对话 | `kylinmemory --user me observe "星桥项目周五发布。"` |
| 搜索事实 | `kylinmemory --user me recall "星桥" --limit 5` |
| 获取回答所需的背景 | `kylinmemory --user me context "星桥项目进度"` |
| 整理主题 | `kylinmemory --user me consolidate` |
| 列出主题 | `kylinmemory --user me scenes` |
| 按目录编号读取事件 | `kylinmemory --user me read-scene E12` |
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
- **上下文检索**　`context` 对简单寒暄跳过本次检索，其他有效问题都会查询当前范围内的 L2。系统按档案名称、关键词和命中的 L1 来源匹配，正文只在读取时组装。后台预取等待超过 300 毫秒时回退到本地检索。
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
| `commit` | 提交 L1 提取，处理待更新的画像信息 |
| `consolidate` | 显式执行场景整理 |
| `sleep_consolidate` | 检查过期临时记忆、疑似重复记忆、待确认场景和画像健康状况；只报告，不删除或合并记录 |
| `scenes` / `read_scene` | 列出场景或读取场景正文 |
| `status` | 查看当前会话和记忆状态 |
| `switch_session` | 提交旧会话并切换到新会话 |
| `skill_candidate` / `export_skill` | 预览及导出有用户验证记录的版本化工作方法 |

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
| 列出事件、按编号读取档案 | `scenes`、`memory_read_scene` |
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
- **立即整理**　`commit()` 提交事实并更新画像，不等待后台场景整理。L2 场景变更不会触发画像更新。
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
- **只读模式**　`write_policy="readonly"` 禁止公开写入操作。初始化仍可能建立数据库和索引。子实例不注入共享画像和全局场景导航，只查询本任务的场景。任务范围只约束受信任的应用调用，无法隔离直接访问文件或数据库的代码。
- **复制条件**　默认复制同一团队、用户和指定任务中优先级至少为 70 的有效事实，每次最多 20 条。`types` 限制类型，`source_agent_id` 限制来源，省略时会搜索该任务下其他 Agent。副本保留来源标识，不复制原文引用，后续修改各自独立。

### 导出已验证的工作方法

有效的 `method` 记忆有可核验的用户证据并通过确认后，可以导出为 JSON。Python 和 JSON Lines 均可调用。

- **预览版本**　`skill_candidate(filename, atom_id)` 返回工作方法、来源引用和确认码（`version`）。确认码由记忆 ID、方法正文和场景内容生成。移除 L1 版本编号之前生成的确认码需要重新获取并确认。
- **确认结果**　用户在每次成功运行后发送 `CONFIRM SKILL SUCCESS <version> <run_id>`。至少需要两个不同会话、不同运行 ID 的确认，团队、用户、Agent 和任务必须一致。
- **导出方法**　`export_skill(filename, atom_id, confirmations)` 接收由 `{session_id, message_id}` 组成的确认列表。导出只返回数据，不执行或注册步骤。
- **版本校验**　场景或方法变更后需要重新确认。工具输出和重复确认无效。本地导入端不验证消息作者，宿主应只写入真实用户消息。

## 记忆层与存储

| 层级 | 内容 | 存储 |
|---|---|---|
| L0 | 完整会话和供提取、检索使用的证据 | `memory.db` |
| L1 | 带类型、优先级和来源的结构化记忆 | `memory.db` |
| L2 | 事件目录及原子引用 | `memory.db` |
| L3 | 用户画像 | `user_profile/profiles/*.profile.enc` |

### 混合对话与记忆类型

日常对话和项目协作共用同一套提取和冲突处理规则。旧配置 `memory.atom.prompt_mode` 不再生效，可以删除。自定义提取器、冲突处理器和场景整合器不再接收 `mode` 参数。

内置会话和 L1 共用团队、用户、智能体、任务范围。同一范围内的会话名唯一。消息使用库内唯一的整数 ID，L1 直接引用它。原文只写入一次，清洗结果不同才另存。消息发生时间和采集批次时间分别用于还原历史和断点续提。

完整历史保留模型配置、系统提示、Token 用量及工具调用。模型返回的推理字段按需保存在消息扩展表中，可用于历史回放，不参与记忆提取和全文检索。历史和扩展内容均为明文，分享数据库或导出记录前请检查敏感信息。

L0 的记忆视图对工具输出和含代码块的助手回复保留脱敏摘要，最多 500 个字符。工具输出不能独立作为用户证据。每条 L1 记忆至少引用一条用户消息。

L1 按内容区分个人特征 `persona`、事实与事件 `fact`、行为指令 `instruction`、任务 `task`、可复用方法 `method` 和产物 `artifact`。同一条消息可以包含多种记忆。例如“我在做数据库项目，以后改代码先给我看方案”包含项目事实和行为指令，两者可以独立更新。

事实类统一使用 `fact`，最低分为 60。个人特征最低分为 50，其他类型最低分为 70，绝对指令仍可使用 -1。同一情境、正文及时间范围相同的候选只保留一条。新证据可以修正分类，替代关系保留在旧记录上。新分类面向新库，不会自动转换旧类型。

提取时沿用来源语言，保留多人对话各自的说话人标签、专名、数量、频率和条件。同一事实分散在多条新消息时，用 `source_message_ids` 引用所有提供细节的消息，最终至少需要一条有效用户来源。工具要求返回 `entities`，没有明确实体时填空列表。模型漏填优先级时，明确标为 `fact` 且直接列出来源的事实可以按 60 分进入校验。已给出的低分不会上调。

`metadata` 为可选字段。普通事实、个人特征、行为指令和方法省略该字段。事实中的对象和状态写在正文，明确的对象名称可放进 `entities`。任务的附加字段只有截止时间 `deadline` 和状态 `status`。明确由他人或团队负责时，将负责人写在正文和 `entities` 中。方法的适用条件和例外写在正文中。产物的类型和用途写在正文中，已知的路径或 URL 可填入 `artifact_ref`。系统生成的跨任务来源信息仍会保留。

没有附加信息时，SQLite 的 `metadata_json` 存为 `NULL`。L1 直接按当前结构建表，不再自动迁移旧库。旧版用户如果要从头开始，请使用新的数据目录。

L1 只写入 SQLite，不再生成或清理 `records/*.jsonl` 历史快照。原地更新前的内容和操作原因不另行保存。遗忘会标记记忆失效，原始对话仍保存在 L0。

内置 L1 冲突检测先从全文检索和近期同场景记录里筛选同一主体、对象和属性的候选，合计不超过 `conflict_recall_top_k`。明确的因果或从属描述也可作为关系候选。共享人物或场景本身不足以替换旧记忆。无候选时直接存储，语义字段完全一致时可在本地确认。其余记录由模型判断，请求中的整数编号仅在该批有效。自定义冲突处理器仍使用原始 ID。

`update` 和 `merge` 每次只能替换一条记忆。多个目标、主体不同、替换内容丢失关键细节或目标在判断期间发生变化时，独立保存新事实。同一用户提到的不同亲属、主题相近的不同活动分别保存。

单次事件的日期不一致或只有一方有日期时默认分存，明确更正或明确为同一事件补充日期的情况除外。对住址、工作单位、默认包管理器等持续状态，若能确认同一主体的同一属性已经改变，带日期的新值可通过 `update` 替换无日期的旧值。两边都有日期时须能确定新值更晚。状态变更不合并或继承旧值的证据。

模型提取使用工具返回的结构化 `scenes` 数组。自定义冲突处理器应返回决策列表或包含 `decisions` 的对象。系统不再从自由文本或 Markdown 代码块中解析这些结果。

### L1 归属和实体

SQLite 在 `l1_scopes` 中保存团队、用户、智能体和任务的唯一组合。记忆表 `l1_records`、实体关联表 `l1_entities` 和实体统计表 `l1_entity_counts` 共用整数 `scope_id`。空任务和指定任务分别存储。最后一条引用被物理删除或移到其他归属时，系统同时清理无人引用的归属。过期或被替代的记录仍保留原归属。

`scope_id` 只在本库内部使用。对外返回的记忆继续使用原有归属字段。每条记忆中的同名实体只存一次。`l1_entities` 保存 `atom_id`、`entity` 和 `scope_id`。更新时间只在记忆主表中维护。

### L1 关联检索

`l1_edges` 保存明确给出的 `CAUSES`、`PART_OF` 和 `RELATES_TO` 关系。每个情境的 `scenes[].relations` 只引用本情境 `memories` 数组的位置，从 1 开始。例如 `{"from":2,"to":1,"type":"PART_OF"}` 表示第 2 条记忆描述的部分属于第 1 条记忆描述的整体。因果边从原因指向结果。没有关系时返回空数组。

位置在过滤前确定。无效条目保留空位，越界、缺失目标和自环不建边。出现整数下标 0 时，整个情境的编号可能错位，因此只保留有效记忆。两端没有共同用户消息时，系统还会检查各自的用户原话里是否有明确的中英文关系表达。未识别的表述可能漏连。去重和冲突处理完成后，系统将两端解析为同一归属下有效的记忆 ID。跨批次仍可通过冲突处理补充关系。

检索时，系统在同一归属下通过共享实体动态寻找关联记忆。查询范围和有效期过滤在候选截断前执行。多个共享实体可以累加关联强度，常见实体的贡献较低。排序还会考虑查询词、记忆优先级和问题中的时间线索。

L1 查询会过滤部分英文疑问词和代词。如果过滤后没有词项，就沿用原词表。多个独立查询词在同一句中出现时，前 24 个候选可获得最高 25% 的加分。实体和关键词可补足句子中缺少的查询词。系统按当前候选中包含该词的记录数计算权重 `1 + 0.5 × ln((N + 1) / (df + 1))`，重复出现只计一条，较少见的词对得分影响更大。

单跳检索还会检查前 24 个候选正文里的主体、动作和主题。日期、数量、原因要与问题的主题相符才加分。例如，问小明何时报名陶艺课时，优先选择小明报名且带日期的记录。在带说话人标签的对话里，小明问别人是否上过陶艺课，不会因此被当作本人上课的陈述加分。只提到小明和陶艺的闲聊可能仍在结果中。识别依赖中英文句式，识别出并列主语时保留原有交集排序。

单跳结果已满且前两条缺少问题所需的词项、日期或数量时，可在原有 L0 预算内补一条未关联到返回结果的用户原话。只在完整归属范围内查找，遵守会话、查询时间和隐藏来源限制。按主题检索最多检查 3 条原话，单次匹配超过 256 条时放弃该组宽泛匹配。补充原话不参与 L1 计分，不会触发下一跳。明确查原文、查助手回复或 L1 未满时仍按原规则处理。

推荐类问题最多让 8 条匹配主题的 persona 参与重排。缺少主题命中时，按优先级补入的候选仍受原有的范围限制和 4 条上限约束。

共享实体的提及次数上限取当前作用域原子数的 15%，最低 32，最高 128。多实体交集超过 64 条或探测成本过高时，要求候选同时命中实体以外的查询词。L2 仅补充同一事件内前后各两条有效记忆，跳过超过 64 条的大事件。结果已满时，首位的因果或从属关系、证据不足时的同事件补充最多替换末位一条。

使用 `AtomStore.search_with_quality(query, **options)` 可同时取得评分结果、原文证据和原始查询的质量指标。指标包括首条得分 `top_score`、主排序结果最高句内覆盖率 `span_coverage`、候选池内严格匹配数 `strict_hit_count` 和单个作用域内最多精确匹配的实体数 `matched_entity_count`。`has_distinctive_entity` 表示是否精确命中了提及次数不超过 8 的实体。用 `strict_evaluated` 和 `span_evaluated` 判断相应的 0 是否实测得到。严格 AND 只在有 2–6 个有效词项时执行。改写结果不改变原始查询的指标。

启用额外多跳时，每跳用一条 SQL 最多取 512 条候选关联，先查明确关系，再查提及次数不超过 512 的实体。仍有空位时才展开更高频的实体。多跳扩展沿用两跳、64 个节点的上限，每个节点最多选取 12 个邻居。高频实体的候选可能被截断。这些计算在本地完成。

### L1 来源消息

SQLite 在 `l1_sources` 保存来源关联。主键是 `(atom_id, message_id)`。`link_kind` 对原始来源留空，合并继承和再次确认分别标为 `merge` 和 `confirm`，仅供内部校验。既有记录没有该标记，打开旧库时保留原有来源，不推测缺失的关联。

读取记忆时按消息 ID 升序返回去重后的 `source_message_ids`。同一团队、用户、智能体和任务内，已核实的附加证据可来自多个会话。按会话检索、整合或删除时，仍要求全部来源都能唯一归入该会话。来源缺失或跨会话时，可在完整归属范围内查询。

提取时，简短回答里的专名、数量范围、单位和频率应与所指对象一起保留。对带说话人标签的多人对话，如果陈述、追问和原说话人的回答在同一批次内连续出现，系统还会核对回答里的英文多词专名或带引号的中文名称。只有名称已逐字出现在唯一匹配的事实里、话题一致且没有敏感或撤回信号时，才补上回答的消息 ID。这个检查只修复引用，不生成新事实，也不改动已入库的记录。

- 同一事实的 `merge` 合并双方来源、实体和关键词，并按原方向继承当前仍有效的显式关系。旧关系留在历史版本上。
- 更正或进展使用 `update`，当前证据只保留本次来源。旧记录通过 `superseded_by` 指向新记录，旧值不作为现状回填。
- 已遗忘、删除、到期或被更正的来源继续屏蔽。只有旧版本因合并失效且同一来源确实由后继继承时，才可继续回填。

### L1 事实确认时间

`updatedAt` 保存最近一次写入或确认的系统时间。`skip` 明确指定一个确认目标且有新证据时，追加去重后的消息引用并刷新确认时间。重复回放同一条消息不会刷新。只提到某个话题时，`target_ids` 留空，不追加证据。

事件时间独立于确认时间和事实有效期。单次事件填 `event_start`，连续事件或明确的时间区间另填 `event_end`（含结束日）。保留原始精度，例如 `2025`、`2025-10` 或 `2025-10-03`。具体时刻需带时区，统一转为 UTC。模型根据原消息的当地日期解析相对时间。

本地解析器逐条核对用户来源。多条消息支持同一事实，或同一条消息包含多个事实时，用分句中的动作和对象判断日期归属。只有匹配结果指向唯一日期或区间才补填。对于模型已填的时间，只在明显照抄发言日期且原话可唯一确定另一时间时纠正。原话含绝对日期、已有明确起止区间、转述、否定或计划时保守跳过。

日期检索覆盖连续区间，不用更新时间代替事件日期。指定 `as_of` 时，有效期与新鲜度衰减以该时刻为准，相对日期用该时刻在配置时区的日历日计算。两天前指对应日期，两周前指以周一开始的那一周，两个月前指对应自然月，过去一个月的窗口从 30 天前开始，包含当天。

“两天前发生了什么”这类单独询问时间范围的问题可以直接按事件日期召回。带具体主题、多跳或仅含“最近”等模糊时间词的查询只对已召回的候选按相对时间加分。

### L2 事件档案

内置 L2 复用 L1 已有的场景名、实体、关键词和正文，全部在本地处理。调度器或显式 `consolidate()` 会把当前会话中尚未归档的有效原子与同一范围内的历史档案比较。L2 不调用模型，也不要求 L1 额外输出简介。

SQLite 的 `l2_events` 只保存编号、归属和名称，`l2_event_atoms` 保存档案和原子的多对多引用。引用本身标记处理进度，事务失败后可重试。更正、合并、遗忘和删除会在写入 L1 的同一事务内维护引用。同一原子可以被多个档案引用，合并原子不会合并这些档案。自然到期的原子会从目录和正文隐藏，没有有效来源的档案不展示。

**归并判据**

- 归档、正文排序和单次检索中的同事件补充共用一套时间规则。优先用精确到日或更细的事件时间，其次用同一归属下最早的直接用户原话时间，缺少两者时才用 L1 创建时间。重复确认不会延长窗口。
- 仅知道年份或月份时保留原精度。明确时间范围互不相交的粗粒度事件排除归并。例如“去年”和“今年”即使在同一天提到，也不会因此合并。相同年份本身不足以归并。逐条比较 7 天窗口内的有效原子，取每份档案的最高分，后续进展可以逐步续接。
- 场景名中的数字序列不同（如工单编号不同），或两边都有实体且完全不相交时排除。具体场景同名且引用同一条原始消息时记满分。其余情况按场景名、实体、关键词、正文词项的 Dice 相似度加权，权重分别为 35%、25%、30%、10%。正文去掉实体词项，缺失信号记零分。场景名不同时还要求至少两个共同名称词项、名称相似度至少 0.30，并有共同关键词或至少 0.25 的正文相似度。
- 最高分至少 0.65，且比第二名至少高 0.15 时追加引用。否则单独建档。历史档案之间不主动合并。运行 `python tests/benchmarks/l2_matching.py` 可复测人工构造的中英文边界样例。

**目录与读取**

系统提示词默认列出最近 20 份档案，每条包含编号、名称和最多 4 个动态聚合的实体或关键词。例子如下。

```text
[E12] 宠物就诊 | 年糕、星桥医院、肠胃炎、复查
```

`scenes()` 可列出完整目录。常规 `memory_search` 还会按目录词项和命中的 L1 原子返回至多两份关联档案。指定历史时刻、包含失效版本或限定类型时不附带当前档案。字段 `filename` 沿用现有接口名，值为 `E12` 这样的编号。将其交给 `read_scene()` 或 `memory_read_scene` 即可按时间读取完整事件。工具响应带 `next_offset` 时，将该值作为下一次的 `offset` 继续读取。

已有 Markdown 资料不会自动转换或删除。来源校验有效的旧资料仍可按文件名读取。Python 调用方仍可显式传入自定义整合器或手动正文。单独维护这些文档可调用 `MemoryPipelineManager.consolidate_documents()`，下次自动整理仍使用本地事件归并。

### 画像更新与证据

L1 仅为有长期个性化价值的记忆填写 `profile_group`。新记录必须有有效分类才能进入 L3，未分类的 `persona` 仅保存在 L1。自定义提取器也需要明确填写分类。替换待处理记忆时可沿用其已有分类。`memory.db` 的 `l3_pending` 保存原子 ID、类别和失败次数。L3 按类别把待处理的 L1 证据、相关旧画像和对应字段说明交给模型批量提取。旧画像只供比对，L2 目录和正文不参与提取。画像独立加密保存，用于系统提示词。

默认攒够 5 条或累计到 20 轮且有待处理内容时更新。识别到明确更正、删除或隐私限制会优先处理。`commit()` 和会话结束时处理尾批。正常可写启动时会重试积压项。轮数在内存中计数，队列可跨重启恢复。未入队的历史 L1 不会自动重跑。

空队列不调用画像模型。合法空更新直接完成该批。模型用批内编号 `source_id` 标识证据。单条更新格式、引用或分类错误时，同一条证据的操作一起暂缓，其他有效更新可先保存，结果标为 `partial`。无法定位来源时拆批重试。下次整理时单独处理失败项，普通项累计三次失败后停止自动重试并记录警告，L1 原文保留。隐私边界和识别出的删除请求不受三次上限限制。网络或整份响应解析失败会保留相应批次，不增加单条失败次数。手动使用 `kylinmemory-profile observe` 时仍可直接提供会话内容。

画像存储在内存中只缓存来源 ID 到分类的只读映射。L1 写入前准备映射，写事务内只核对画像文件状态，映射失效时保留入队机会。缓存适用于同机多进程读取，画像写入仍由一个实例负责。

物理删除 L1 时，同一事务将来源消息编号和作用域编号写入 `l1_hidden_sources`，不复制正文。普通检索、问答回填和证据追溯会跳过这些原文，同一消息还关联其他事实时也跳过。L0 历史仍保留。升级前已经删除且丢失关联的来源无法反推。

用户通过工具主动遗忘时，系统在同一笔事务中写入失效时间和 `l1_records.forgotten` 标记。L3 暂时离线或保存失败时，下次核对证据仍能识别主动遗忘。自然到期、普通替换和升级前原因未知的失效记录不带该标记，不会自动撤销隐私限制。

来自 L1 的画像证据保存来源 `atom_id`，真实 ID 由本地程序根据批内编号填写。队列确认后，系统仍能根据这些证据找到关联字段。普通对话和初始化录入的证据可以没有 ID，系统不会按原文猜测其来源。

| L1 变更 | 对画像的影响 |
|---|---|
| 同一事实再次得到确认 | 刷新关联字段的时间，保留证据原时间。已关联的分类无需重新提取。 |
| 原文完全相同的替换 | 将仍匹配原文的引用迁移到新 ID，去掉重复引用。 |
| 工具更正、改写、合并 | 旧值失去依据时暂时移出提示词。根据仍有效的证据和替代记录重建，合并新分类、原待处理分类和已关联分类。一个来源在队列中只占一行。 |
| 遗忘、删除、到期 | 移除失效引用。普通字段失去唯一依据时直接删除，多来源字段使用剩余有效证据重新评估。普通到期不会自动撤销隐私限制。 |

系统在写入后、启动时、处理队列前和构建画像提示词时核对来源。重新评估仍经过原有的批处理、字段校验与重试流程。只读模式仅过滤当前视图，不写入队列或更新画像。

每个字段记录当前值、来源、更新时间和证据。明确表达和初始化录入的事实受保护，推断不能覆盖它们。对已有推断，只有置信度更高的推断或用户明确表达才能改值。同值确认通常只刷新更新时间，出现新的有效 L1 来源时会更新证据关联。来源或置信度提升时会记录新的依据。每个字段最多保留 10 条证据，相同原文只保留最近一次记录。

| 操作 | 含义 |
|---|---|
| `upsert` | 设置完整字段值，包括整体替换列表 |
| `append` | 追加用户明确提供的列表成员，保持原顺序并跳过重复项 |
| `remove` | 按完整值精确移除用户指定的成员，移除最后一项时删除字段 |
| `delete` | 用户明确要求删除整个字段，`value` 必须为 `null` |

`append` 和 `remove` 只接受非空数组。例如已有 `["年糕：橘猫"]`，先追加 `["汤圆：布偶猫"]` 再移除 `["年糕：橘猫"]`，结果为 `["汤圆：布偶猫"]`。来源和置信度按整个字段记录。移除成员后，剩余字段的历史证据中仍可能提及该成员。

用 `kylinmemory-profile show me --format compact` 预览存储结构，用 `--format json` 查看还原后的画像。保存时省略默认生命周期、未归档标记、明确表达或初始化录入时等于 1 的置信度，以及与更新时间相同的证据时间。动态衰减只在读取视图中计算。

新版可直接读取旧画像，查看时不会改写文件。下次保存时使用精简格式（`storage_version: 2`），不再保留各字段独立的 `created_at`。整份画像的创建时间和证据时间仍保留。旧程序无法读取新版保存的画像，升级前建议备份整个数据目录。

- **数据隔离**　L2 事件按团队、用户、Agent 和任务隔离，L3 按用户隔离。完全隔离需使用独立数据目录，每个目录由一个实例负责调度。
- **来源校验**　事件档案读取时校验 L1 归属和有效期。旧 Markdown 文档额外校验场景修订与 L1 来源。只有历史批次日志或手动修改后缺少有效修订记录的场景仍可本地查看，无法通过自动校验。移动归档不改变修订记录。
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

### 检索评测与端到端问答

Eval60 使用固定的合成 L1 和 L0 数据，适合比较检索策略。它不运行 L1 提取，不能验证写入侧补词效果。默认返回 Top10，报告 R@1、R@5、R@10、MRR 和平均查询耗时。加 `--top-k 5` 可复现原有候选数量。

```bash
python tests/benchmarks/retrieval_eval.py --skip-scale
python tests/benchmarks/retrieval_eval.py --skip-scale --enable-p2
python tests/benchmarks/retrieval_eval.py --skip-scale --live-assist --threshold 0.0175
```

第一条使用本地检索，第二条使用预制改写，第三条调用当前配置的模型。真实改写关闭关键词学习，单次请求超时设置为 15 秒。仅在零命中或低置信时向模型发送脱敏查询，可能产生费用。报告单列请求次数、可用改写次数、错误、耗时和模型返回的 Token 用量，缺失用量时为 `null`。调用异常时保留本地结果并以非零状态退出。

在项目根目录运行以下命令。示例使用 uv 加载当前项目，请将数据集路径和 `my_eval_backend` 替换为实际路径和评测后端模块名。

```bash
uv run --locked --extra dev python tests/benchmarks/evaluate.py locomo /path/to/locomo.json --backend my_eval_backend --limit 20 --qa
uv run --locked --extra dev python tests/benchmarks/evaluate.py longmemeval /path/to/longmemeval.json --backend my_eval_backend --limit 20 --compare-multi-hop --qa
```

如果已安装依赖，只想直接加载当前源码，可在 Bash 中将命令开头的 `uv run --locked --extra dev python` 换成 `PYTHONPATH=src python`。两种方式都需要当前 Python 环境能导入评测后端。

- **问答模式**　`--qa` 使用同步检索，默认取 10 条 L1，一次批量回查前 10 条的用户来源，与 L0 检索结果合计最多保留 5 条原文。直接来源优先为前 3 条记忆保留最多 3 个位置。后续候选需能补充问题所需的时间、数量、频率或摘要遗漏的查询词。仍有空位时，如果原话和摘要里带引号的名称一致，且原话能补充该条摘要缺少的查询词，可再选一条。例如，摘要只说喜欢某本书，原话还明确推荐了这本书。原话排序不改变 L1 评分。
- **历史问答**　普通查询优先保留用户原话，剩余位置能容纳同一轮提问和回答时才补入匹配的助手回复。明确追问助手历史时优先保留问答对。任一端失效时屏蔽该回复。仍有空位时，优先补充前 10 条事实的提问原话之后紧邻的用户消息，再按同一会话内的时间和消息编号补邻近原文。有多个追问时，优先选问句本身与当前主题更相关的回复。助手插话或未收录的消息会中断提问与紧邻用户消息的配对。上下文标明角色和已知的当地发言日期，助手回复不独立作为用户事实或画像依据。
- **问答预算**　默认总预算为 4000 Token，含静态内容，按后端计数。可用 `--top-k 5` 和 `--budget 4000` 调整候选数和上下文预算。静态内容超出预算时停止。加 `--live-assist` 使用真实改写，自动开启问答模式。即使关闭改写，历史提取与回答也可能调用模型。
- **历史回放**　LongMemEval 有 `question_date` 时会排除提问后的消息。问答模式用该时刻作为 `as_of`，在隔离的临时库中按原文时间校准导入时间和替换时刻，保留显式生效时间。无时区的数据集时间按 UTC 解释。
- **多跳对照**　`--compare-multi-hop` 在同一版本、同一份记忆上对照单跳检索与额外多跳扩展，每题调用答题后端两次。

已有逐题问答日志时，可离线复核裁判。输入为 JSONL，每条含唯一的 `id` 以及 `category`、`question`、`reference`、`prediction`、布尔值 `correct`。第一条命令导出不含原判和检索上下文的表。逐题填写布尔值 `strict_correct`，并在 `reason` 中说明理由。第二条命令核对每题的原文、参考答案和实际回答，输出两套分数和改判记录。任何改判都必须说明原因，原始日志保持不变。

```bash
python3 tests/benchmarks/qa_review.py questions.jsonl > review-sheet.jsonl
python3 tests/benchmarks/qa_review.py questions.jsonl --review review-sheet.jsonl
```
- **评测后端**　`--backend` 指定可导入的 Python 模块，必须提供 `answer(question, context)` 和 `count_tokens(text)`，可选提供 `is_correct(prediction, expected)` 与 `make_memory(home, session_id)`。
- **评测结果**　默认沿用逐题隔离的旧评测。问答模式按 LoCoMo 原始类别编号和 LongMemEval 原始题型分别统计准确率，另报总体准确率、上下文生成耗时与平均注入 Token 数。同一段 LoCoMo 历史只提取一次，问题和答案不写回记忆。无样本的类别返回 `null`。敏感数据仅使用本地或已获授权的后端。

### 维护 Windows 依赖

更新 `uv.lock` 后，维护者在仓库根目录运行以下命令，提交生成的版本和哈希清单。Windows 用户无需安装 uv。

```bash
uv export --locked --extra full --no-emit-project -o windows/requirements.txt
```
