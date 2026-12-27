# 按功能重组源码与测试

基线为 `1676af7`，验证环境为 Linux、Python 3.11.11。三轮重构均已完成。项目版本保持 0.2.0，未发布安装包。

## 一、功能目录与入口

原来的 `ingestion/` 归入 `conversation/`。命令行、JSON Lines、MCP 与宿主插件归入 `interfaces/`。记忆服务归入 `memory/`。原来的 `support/` 按职责拆入 `common/`、`security/`、`llm/` 和 `memory/`。完整目录说明见 [README 开发章节](../README.md#开发)。

`tests/ported/` 和原来直接放在测试根目录的用例已按功能迁移。跨模块测试共用 `tests/helpers.py` 的模拟模型与宿主。原有测试函数全部保留，新增会话存储重启和旧插件入口两项测试。

## 二、记忆存储和流程拆分

| 原文件 | 主要去向 |
|---|---|
| `pipeline/memory_layers.py`（1760 行） | `atom/models.py`、`atom/storage.py`、`scene/models.py`、`scene/storage.py`、`llm/embedding.py` |
| `pipeline/memory_pipeline.py`（2058 行） | `pipeline/manager.py`（562 行）、`pipeline/scheduler.py`、`pipeline/checkpoint.py`、`atom/conflict.py`、`scene/sources.py` |
| `ingestion/state.py`（3933 行） | `conversation/storage.py`（799 行）以及同包的 schema、sessions、messages、search、tasks、topics、handoff 模块 |

场景生成日志索引由 `scene/provenance.py` 维护，来源校验与画像投影放在 `scene/sources.py`。检索路由、图排序和向量索引归入 `retrieval/`，技能导出归入 `skills/export.py`。

## 三、会话存储和兼容性

会话数据库继续通过 `SessionDB` 访问。各功能通过混入类共用原连接、锁和事务，保留任务恢复、话题绑定和跨平台交接。SQLite 日志模式选择集中在 `common/sqlite.py`。静态核对覆盖了 SessionDB 的 91 个方法及 MemoryPipelineManager 的 54 个方法，方法名全部保留。标题校验改用类方法读取标题长度限制，调用参数不变。

- 公开 Python 入口仍为 `from kylinmemory import MemorySystem`。两个 CLI 命令及 layered 提供者入口均能加载。
- 已安装宿主插件可通过 `integration/plugin.py` 使用新实现。其余内部导入路径已变更，例如 `Atom` 现从 `kylinmemory.atom.models` 导入，`MemoryPipelineManager` 从 `kylinmemory.pipeline.manager` 导入。
- 会话数据库版本、会话建表 SQL、两套全文检索 SQL 和 L0 建表 SQL 与基线一致。未修改用户数据、依赖锁文件或第三方源码。

## 验证结果

| 范围 | 通过 | 预期失败 | 失败 |
|---|---:|---:|---:|
| 重构前 | 817 | 2 | 0 |
| 工作区源码 | 819 | 2 | 0 |
| 隔离环境安装 wheel 后 | 819 | 2 | 0 |

两项预期失败均来自基线。提取器收到有效空结果时停止，原测试期望重试。NVIDIA 计费来源头发送 KylinAgent，原测试期望 HermesAgent。未放宽断言或新增跳过条件。

源码分发包和 wheel 均构建成功。已验证 CLI、画像命令、JSON Lines、插件安装及旧插件兼容。MCP 在沙箱内握手超时，在沙箱外使用本机标准输入输出完成握手，发现 7 个工具，空库调用 `memory_search` 成功。Ruff 的 F821、F811 检查和 `git diff --check` 通过。

本次使用临时数据目录和模拟模型，未调用真实模型做质量评测，也未对生产数据库执行迁移或性能压测。
