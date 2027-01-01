# KylinMemory for DSH NEXT

**为 DSH NEXT 提供按工作目录隔离的跨会话记忆。** 插件在回答前查找项目背景，在对话正常结束后保存记录。默认沿用当前会话模型，无需另配密钥或向量服务。

[快速上手](#快速上手) · [快捷设置](#快捷设置) · [插件使用说明](plugins/dsh-kylinmemory/README.md) · [工作流程](#工作流程)

## 核心功能

- **跨会话记忆**　自动提取项目进度、任务状态和重要决定，供同一工作目录下的其他会话使用。
- **记忆更新**　识别重复和冲突信息，保留历史版本，优先提供当前有效的事实。
- **事件档案**　本地关联近期的原子记忆，目录列出名称和关键词。按编号读取时，按时间顺序展示有效事实。
- **用户画像**　加密保存称呼、表达习惯和长期偏好，优先采用用户明确确认的信息。
- **原文检索**　结合关键词、实体和日期查找相关事实，补充其他会话中的用户原话。
- **工作区隔离**　按 DSH 配置和工作目录分别存储记忆，不同项目目录各自维护一份记忆库。

内置会话、L0、L1 和 L2 事件档案共用 `memory.db`。新版请使用新数据目录，旧库不会自动迁移。详见[存储说明](docs/usage.md#记忆层与存储)。

## 快速上手

1. 安装 **Windows x64 版 Python 3.11+**，确保系统能找到 `py.exe` 或 `python.exe`。
2. 下载并保留完整的 `dsh-kylinmemory` 分支。在 DSH「插件 → 添加插件」中选择仓库内的 `plugins\dsh-kylinmemory` 目录。
3. 启用插件，按管理器提示重启 DSH。首次启动会联网安装依赖。

启用后，插件自动处理当前 DSH 配置下有工作目录的主会话。只记录正常完成的对话，不导入安装前的聊天记录。

## 快捷设置

日常对话和项目工作可以在同一轮对话中提取，无需切换模式。

| 设置 | 操作 |
|---|---|
| 跟随会话模型 | 默认启用，切换模型后从下一轮开始生效 |
| 仅在本地记录和检索 | 在数据根目录创建 `offline.flag`，重启 DSH |
| 指定独立模型 | 在对应配置目录添加 `model.yaml`，重启 DSH |
| 更改数据目录 | 设置环境变量 `KYLINMEMORY_DSH_ROOT` 为可写的绝对路径，重启 DSH |
| 暂停记录和检索 | 在 DSH 插件管理器中停用插件，保留已有数据 |

默认数据目录为 `%LOCALAPPDATA%\KylinMemory\DSH`。[模型切换与离线设置](plugins/dsh-kylinmemory/README.md#模型与离线设置) · [数据备份与升级](plugins/dsh-kylinmemory/README.md#数据备份与升级)

**费用与隐私**　自动整理记忆可能产生额外模型费用。离线设置只关闭记忆插件的模型调用。检索结果仍会进入 DSH 会话日志和聊天请求。仅用户画像加密保存。

## 工作流程

![四层记忆总体流程](docs/images/kylinmemory-architecture.png)

<details>
<summary>查看通用引擎的检索流程</summary>

DSH 默认查询同一工作目录下的历史事实和用户原文，补充场景与画像。通用引擎的查询改写和多跳扩展在默认 DSH 模式下关闭。

![检索与上下文构建](docs/images/kylinmemory-retrieval.png)

</details>

[独立引擎使用参考](docs/usage.md) · [Python API](docs/usage.md#python-api) · [MCP](docs/usage.md#mcp) · [MIT 许可证](LICENSE)
