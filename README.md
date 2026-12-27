# kylinmemory

**给 AI 助手加上跨会话记忆。** 用户今天说「以后请叫我小王」，明天打开新对话，应用仍能查到这个称呼，也能追溯它来自哪条消息。

kylinmemory 是一个可嵌入 Python 应用的本地记忆组件。它负责记录对话、提取事实、整理主题，并在下一次提问时返回相关上下文。你的应用负责把这些信息交给模型，生成回复。

[快速上手](#快速上手) · [离线记录](#离线记录与补提交) · [接入应用](#接入应用) · [功能详解](#功能详解) · [如何选择记忆方案](#如何选择记忆方案) · [按模块验证](#按模块验证) · [完整使用参考](docs/usage.md)

## 它能记住什么？

| 用户的需求 | kylinmemory 怎么做 | 应用可以怎么用 |
|---|---|---|
| 「以后叫我小王，回答尽量简短。」 | 从对话提取带来源的事实，将稳定偏好写入用户画像 | 换会话后沿用称呼和表达偏好 |
| 「原定周五发布，现在改到下周一。」 | 检测新旧事实的冲突，记录有效时间和替代关系 | 查询当前计划，或按时间回查之前的安排 |
| 「上次讨论的发布方案进展如何？」 | 将相关事实按主题整理成场景，回顾时补充有来源可核对的摘要 | 同时提供具体决定和项目背景 |
| 「你为什么认为我同意了？」 | 保留原始消息，并为结构化记忆记录来源消息 ID | 回查用户原话，核实模型的提取结果 |

## 快速上手

安装需要 **Python 3.11+**。只想保存对话，可以在安装后直接[离线记录](#离线记录与补提交)。要从对话中提取事实和更新画像，再配置支持工具调用的聊天模型。下面使用全文检索，无需额外部署向量服务。

### 1. 安装

在项目根目录执行。以下命令适用于 Bash 或 Zsh。

```bash
python -m pip install .
kylinmemory --help
```

也可以用 `python -m kylinmemory` 运行相同的命令。例如，`python -m kylinmemory observe --help` 会显示写入选项。

### 2. 配置模型

为演示创建独立的数据目录。在同一个终端中执行以下命令，把密钥替换为自己的值。

```bash
export KYLINMEMORY_HOME="$HOME/.kylinmemory-demo"
mkdir -p "$KYLINMEMORY_HOME"
export OPENAI_API_KEY='your-api-key'
```

将以下内容保存到 `$KYLINMEMORY_HOME/config.yaml`，把 `your-model-name` 换成模型名，`base_url` 换成服务的 API 基础地址。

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
    embedding:
      mode: disabled

user_profile:
  enabled: true
```

数据文件保存在本地。使用远程模型时，相关对话和记忆内容会发给你配置的服务。建议先用示例对话试跑。

### 3. 写入一轮对话，换个会话查回来

```bash
kylinmemory --user demo --session first observe '请记住，以后叫我小王。' --assistant '好的，小王。'
kylinmemory --user demo --session second recall '小王' --limit 3
```

两条命令使用同一个用户和数据目录，只改变会话名。模型可用时，第一条命令退出时会提交记忆。第二条返回 JSON 数组，提取成功后可以在 `content` 中看到称呼，在 `source_message_ids` 中看到来源消息编号。

如果返回 `[]`，先运行 `kylinmemory --user demo --session first status`。若 `l0` 大于 0 而 `l1` 为 0，说明已有对话证据，但还没有结构化记忆。检查模型地址、密钥、工具调用支持和终端日志。开新终端后记得重新设置上面的环境变量。

### 离线记录与补提交

无需额外参数。未指定数据目录时默认使用 `~/.kylinmemory/`。找不到可用的提取模型时，`observe` 和 `ingest`（含 `--backfill`）会在本地保存对话和 L0 证据，提示稍后提交，跳过本轮模型重试。配置好模型后，沿用原来的数据目录、用户和会话名。

```bash
kylinmemory --user demo --session offline observe '请记住，我喜欢简短的周报。'
kylinmemory --user demo --session offline status
# 配置好模型后再执行
kylinmemory --user demo --session offline commit
kylinmemory --user demo --session offline recall '周报'
```

[查询命令](docs/usage.md#查询已有记忆)不会触发积压对话的提取。离线写入后，`status` 可以看到 L0 记录，`recall` 要等提取完成后才能搜到新事实。

如果已经配好模型，但这一次只想保存对话，可以给 `observe` 或 `ingest` 加上 `--no-flush` 跳过模型检测和调用。[查看离线使用说明](docs/usage.md#离线记录与补提交)

## 接入应用

在生成回复**之前**调用 `context()`，在一轮对话**结束后**调用 `observe()`。下面的 Python 示例沿用上面的演示数据，助手回复用固定文本代替。

```python
from kylinmemory import MemorySystem

with MemorySystem(user_id="demo", session_id="third") as memory:
    question = "你还记得我希望你怎么称呼我吗？"
    context = memory.context(question)
    print(context["system"])           # 用户画像和场景导航
    print(context["request_context"])  # 仅供本次回答参考的记忆

    # 接入时，将上述上下文和问题交给你的模型，再记录实际回复。
    memory.observe(question, "你希望我叫你小王。")
```

这个例子里，称呼可能已经出现在 `system` 的画像中。全文检索依赖关键词，问题里没出现「小王」时，`request_context` 可能为空。想直接查看匹配的事实，可以调用 `memory.recall("小王")`。

需要在同一个实例中立即查看新记忆时，在 `observe()` 后调用 `memory.commit()`。场景整理另行调度，需要立即生成时调用 `memory.consolidate()`。

| 你正在使用 | 接入方式 |
|---|---|
| 其他语言或常驻进程 | 用 [JSON Lines](docs/usage.md#json-lines-服务) 通过标准输入输出连续读写 |
| 支持 MCP 的客户端 | 安装 `python -m pip install '.[mcp]'`，按 [MCP 配置](docs/usage.md#mcp) 启动 |
| 已有聊天记录 | 用 [`ingest()`](docs/usage.md#python-api) 或 [CLI](docs/usage.md#导入历史对话) 导入，首次回填可保留历史时间戳 |
| 需要按语义搜索 | 参考 [向量检索配置](examples/config.yaml) 接入 Embeddings 服务 |

## 功能详解

[四层记忆](#从对话到长期记忆) · [检索与上下文](#从问题到回答上下文) · [调度、技能与集成](#持续运行与应用集成)

以项目助手为例。周一，用户说「星桥项目周五发布」。周三又说「支付联调还没完成，发布改到下周一」。应用需要回答三个问题。现在什么时候发布？为什么延期？最初的发布日期出自哪条消息？

下面按功能目录介绍这条信息如何被记录、更新和检索。点击模块名可查看对应源码。

### 从对话到长期记忆

#### L0 · 会话记录与证据追溯 — [conversation](src/kylinmemory/conversation/)

- **保留原始对话。** `observe()` 写入一轮消息，`ingest()` 可批量导入已有聊天记录。完整消息存入 `state.db`，支持按会话读取和全文搜索。
- **增量采集证据。** 记录器从上次采集位置继续处理，过滤已注入的记忆片段和部分消息元数据，将清理后的文本与消息编号写入 `l0_memory.db`。这一步无需调用向量模型。
- **回查用户原话。** 拿到一条记忆的 ID 后，可通过 `memory_trace_evidence` 查找对应的用户消息和时间。复盘延期原因时，可以核对用户究竟说了什么。

#### L1 · 事实提取与版本管理 — [atom](src/kylinmemory/atom/)

模型通过工具调用把对话拆成可单独检索的记录。每条记录可携带类型、优先级、实体、来源消息编号和有效期。

| 提取模式 | 提取内容 | 适用场景 |
|---|---|---|
| `chat` | 用户特征、事件经历、长期指令 | 个人助理、长期对话 |
| `code` | 工作事实、任务、方法、产物 | 编程助手、项目协作 |

写入前，系统查找可能重复或冲突的旧记录，支持新增、跳过、更新和合并。若模型将改期识别为更新，新记录会关联被替代的版本。默认查询获取当前有效事实，复盘时可用 `as_of` 查询指定时刻，或用 `include_superseded=True` 检索已被替代的记录。

#### L2 · 主题整理与场景归档 — [scene](src/kylinmemory/scene/)

场景把分散在多次对话里的相关事实整理为 Markdown 文档。例如，「星桥发布」可以同时包含原定日期、支付联调进度和改期决定。

- **持续整理。** 支持新建、更新和合并场景。`scenes()` 返回导航列表，`read_scene(filename)` 读取正文。活跃场景达到容量上限时，系统将冷门场景移入归档，保留全文。
- **核对来源。** 在工具读取、请求级召回和画像更新时，系统核对场景修订记录与来源事实。手动修改的 Markdown 仍可在本地查看，但缺少匹配的修订记录时，无法通过这些校验。

#### L3 · 用户画像与偏好管理 — [user_profile](src/kylinmemory/user_profile/)

用户说「项目周报先给结论，再列风险」，这是后续多个项目都可能用到的偏好。画像模块从已有记忆中提取偏好，按用户保存，并将适用字段提供给后续会话。

- **明确表达优先。** 低置信度推断会被拒绝。与用户明确填写或确认的信息冲突时，推断不能直接覆盖原值。
- **动态信息随时间调整。** 生成画像视图时，部分动态字段的推断置信度会随时间衰减。用户明确声明的值不参与这项衰减。
- **控制画像内容。** 支持按字段限制存储或推断。限制作用于画像层，原始聊天记录需要单独管理。

### 从问题到回答上下文

#### 混合检索与多跳关联 — [retrieval](src/kylinmemory/retrieval/) · [atom/storage.py](src/kylinmemory/atom/storage.py)

| 查询方式 | 实现方法 | 适合的问题 |
|---|---|---|
| 全文检索 | SQLite FTS5 匹配关键词，无需向量服务 | 已知项目名「星桥」或具体术语「支付联调」 |
| 混合检索 | 启用向量后，按加权倒数排名融合（RRF）合并关键词与语义候选，再结合优先级和新近程度排序 | 用「上线推迟」查找原文中写作「发布改期」的记录 |
| 多跳检索 | 从直接命中的事实出发，沿共享实体、因果或从属关系最多扩展两跳，按图关联度补充一条相关记录 | 从发布计划查找关联的阻塞任务，即使两条记录的措辞不同 |

多跳检索需要已有直接命中和关联关系，且返回上限至少为 2。可用 `memory.recall("星桥", limit=5, multi_hop=True)` 开启。

**核实一条记忆的来源。** 下面沿用快速上手的「小王」示例，逐条对照提取结果和用户原话。检索按相关性排序，第一条不一定是最早的记录。

```python
import json
from kylinmemory import MemorySystem

with MemorySystem(user_id="demo", session_id="review") as memory:
    hits = memory.recall("小王", limit=3)
    for hit in hits:
        result = memory.call_memory_tool(
            "memory_trace_evidence", {"atom_id": hit["id"]}
        )
        print(hit["content"], json.loads(result))
```

#### 按请求构建上下文 — [memory](src/kylinmemory/memory/) · [runtime.py](src/kylinmemory/runtime.py)

`context()` 会根据当前问题选择检索策略。纯寒暄或简单确认会跳过本次检索，事实类问题查找具体记录，回顾和规划类问题还可补充通过来源校验的场景摘要。

| 返回字段 | 内容 | 建议用途 |
|---|---|---|
| `system` | 用户画像和场景导航 | 提供相对稳定的背景 |
| `request_context` | 已标明用途的本次召回内容 | 随当前问题提供给模型，作为参考资料 |
| `recall` | 包装前的召回文本 | 调试或自行组织提示词，避免与 `request_context` 重复传入 |

### 持续运行与应用集成

| 功能模块 | 工作方式与使用建议 |
|---|---|
| [pipeline](src/kylinmemory/pipeline/) · 调度与恢复 | 按对话轮数或空闲时间触发提取，单独调度场景整理。持久化处理进度和待办状态，重启后可恢复调度。提取和场景请求遇到临时错误时按配置退避重试。 |
| [llm](src/kylinmemory/llm/) · 模型接入 | 支持单独配置聊天模型和嵌入模型。已有应用可用 `client=` 复用兼容客户端，或用 `main_runtime=` 回调提供当前模型配置。 |
| [skills](src/kylinmemory/skills/) · 工作方法导出 | 在 `code` 模式下预览有证据的工作方法。导出同一版本需两个不同会话、不同运行 ID 的用户成功确认。方法或场景变化后需重新确认。导出结果为 JSON，不会执行步骤。[查看确认流程](docs/usage.md#导出已验证的工作方法) |
| [interfaces](src/kylinmemory/interfaces/) · 外部接口 | 命令行适合单次操作，JSON Lines 适合常驻进程，MCP 提供工具调用。已有宿主可通过[插件模板](src/kylinmemory/plugin_template/)注册记忆服务。[旧插件入口](src/kylinmemory/integration/)保留兼容。 |
| [security](src/kylinmemory/security/) · 上下文与工具防护 | 清理嵌套的记忆标记，对工具输出和部分错误日志中的敏感字段脱敏。配合[记忆工具](src/kylinmemory/memory/layered.py)限制修改权限。纠正或遗忘需要宿主明确授权，纠正还需当前会话的用户消息作为证据。 |
| [common](src/kylinmemory/common/) · 运行配置与诊断 | 统一处理数据目录、配置、时区和诊断日志。SQLite 无法启用 WAL 时，对已知兼容性错误回退到传统日志模式。 |

日常维护可运行 `kylinmemory --user demo sleep-consolidate`，检查过期临时记忆、疑似重复项和画像状态。巡检仅生成报告，不会自动删除或合并记录。重复项检查依赖已有向量索引，范围和限制见[巡检说明](docs/usage.md#json-lines-服务)。

## 如何选择记忆方案

| 常见做法 | 什么时候已经够用 | kylinmemory 增加了什么 |
|---|---|---|
| 只保留最近几轮对话 | 问题都围绕当前会话 | 换会话或重启后仍可查找旧事实，无需每次重放整段历史 |
| 持续改写一份摘要 | 只关心大致进展 | 将事实和主题摘要分开保存，方便核对原话、追踪修订和回查历史 |
| 只按向量相似度找对话片段 | 主要需求是找到语义相近的原文 | 支持全文检索、可选向量检索和关联图多跳召回，还能按用户、任务和有效时间筛选事实 |

这些能力需要额外的模型调用和本地存储。事实提取、冲突判断和摘要质量取决于所选模型。对于一次性问答，直接保留最近几轮对话通常更简单。

## 数据与隐私

- 默认数据目录为 `~/.kylinmemory/`，可用 `KYLINMEMORY_HOME` 或 `--home` 指定。一个目录由一个运行实例负责调度。
- 用户画像加密保存，原始对话和其他记忆文件不在该加密范围内。备份时请一并保存画像密钥。
- 同一团队和助手的场景由多个用户共享。需要完全隔离时，请使用不同的数据目录，详见[存储与隔离说明](docs/usage.md#记忆层与存储)。

## 按模块验证

在源码仓库根目录安装开发依赖后，可直接选择要验证的模块。以下以检索模块为例。

```bash
uv sync --locked --extra dev
bash scripts/run_tests.sh --list
bash scripts/run_tests.sh --unit retrieval -q
bash scripts/run_tests.sh --module retrieval -q
```

`--unit` 检查模块本身的行为，`--module` 覆盖该目录下的全部测试。将模块名换成 `all`，脚本会为每组测试启动独立进程。[查看模块清单与验证范围](docs/usage.md#按模块验证) · [完整使用参考](docs/usage.md)

kylinmemory 基于 Kylin Agent 的记忆子系统独立封装，采用 [MIT 许可证](LICENSE)。
