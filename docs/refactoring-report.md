# 源码与测试目录重组

**兼容性**　保留 Python、CLI 和宿主插件入口。会话数据库结构和全文索引定义保持不变。

**测试结果**　源码与隔离安装的 wheel 均通过 819 项测试，另有 2 项基线预期失败。

基线为 `1676af7`，验证环境为 Linux、Python 3.11.11。项目版本保持 0.2.0，未发布安装包。

## 模块分工

- **会话管理**　`conversation/` 接管原 `ingestion/` 的对话记录、消息搜索和任务恢复。
- **应用接入**　`interfaces/` 集中管理 CLI、JSON Lines、MCP 和宿主插件。`memory/` 负责记忆服务。
- **公共组件**　原 `support/` 按职责拆入 `common/`、`security/`、`llm/` 和 `memory/`。
- **测试目录**　原 `tests/ported/` 和测试根目录的用例按功能迁移。跨模块测试共用 `tests/helpers.py` 的模拟模型与宿主。保留原有测试函数，新增会话重启和旧插件兼容测试。

[模块测试说明](usage.md#按模块验证)

## 记忆存储和流程拆分

| 原文件 | 主要去向 |
|---|---|
| `pipeline/memory_layers.py`（1760 行） | `atom/models.py`、`atom/storage.py`、`scene/models.py`、`scene/storage.py`、`llm/embedding.py` |
| `pipeline/memory_pipeline.py`（2058 行） | `pipeline/manager.py`（562 行）、`pipeline/scheduler.py`、`pipeline/checkpoint.py`、`atom/conflict.py`、`scene/sources.py` |
| `ingestion/state.py`（3933 行） | `conversation/storage.py`（799 行）以及同包的 schema、sessions、messages、search、tasks、topics、handoff 模块 |

**场景与检索**　场景生成日志索引由 `scene/provenance.py` 维护，来源校验与画像投影放在 `scene/sources.py`。检索路由、图排序和当时的向量索引归入 `retrieval/`，技能导出归入 `skills/export.py`。

## 会话存储和兼容性

**会话存储**　会话数据库继续通过 `SessionDB` 访问。各功能通过混入类共用原连接、锁和事务，保留任务恢复、话题绑定和跨平台交接。SQLite 日志模式选择集中在 `common/sqlite.py`。静态核对覆盖了 SessionDB 的 91 个方法及 MemoryPipelineManager 的 54 个方法，方法名全部保留。标题校验改用类方法读取标题长度限制，调用参数不变。

- **公开接口**　Python 入口仍为 `from kylinmemory import MemorySystem`。两个 CLI 命令及 layered 提供者入口均能加载。
- **内部导入**　已安装宿主插件可通过 `integration/plugin.py` 使用新实现。其余内部导入路径已变更，例如 `Atom` 现从 `kylinmemory.atom.models` 导入，`MemoryPipelineManager` 从 `kylinmemory.pipeline.manager` 导入。
- **数据格式**　会话数据库版本、会话建表 SQL、两套全文检索 SQL 和 L0 建表 SQL 与基线一致。未修改用户数据、依赖锁文件或第三方源码。

## 验证结果

| 范围 | 通过 | 预期失败 | 失败 |
|---|---:|---:|---:|
| 重构前 | 817 | 2 | 0 |
| 工作区源码 | 819 | 2 | 0 |
| 隔离环境安装 wheel 后 | 819 | 2 | 0 |

**预期失败**　两项均来自基线。提取器收到有效空结果时停止，原测试期望重试。NVIDIA 计费来源头发送 KylinAgent，原测试期望 HermesAgent。未放宽断言或新增跳过条件。

**打包与接入**　源码分发包和 wheel 均构建成功。已验证 CLI、画像命令、JSON Lines、插件安装及旧插件兼容。MCP 在沙箱内握手超时，在沙箱外使用本机标准输入输出完成握手，发现 7 个工具，空库调用 `memory_search` 成功。Ruff 的 F821、F811 检查和 `git diff --check` 通过。

**验证范围**　使用临时数据目录和模拟模型，未调用真实模型做质量评测，也未对生产数据库执行迁移或性能压测。
