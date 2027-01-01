# kylinmemory

**给 AI 助手加上可追溯的跨会话记忆。** kylinmemory 保存对话中的偏好、决定和项目进展，在助手回答前提供相关背景。

[快速上手](#快速上手) · [快捷设置](#快捷设置) · [管理记忆](#管理记忆) · [使用参考](docs/usage.md)

## 核心功能

- **跨会话记忆**　从对话中提取项目进度、任务状态和重要决定，在后续会话中按需提供给助手。
- **用户画像**　整理称呼、表达习惯和长期偏好，优先保留用户明确确认的信息。
- **记忆更新**　识别重复和冲突信息，默认返回当前有效的记录，保留旧版本供历史查询。
- **事件档案**　本地关联近期的原子记忆，目录列出名称和关键词。按编号读取时，按时间顺序展示有效事实。
- **关联检索**　结合关键词、实体和日期查找记忆，还能沿事实之间的关联补充背景。默认在本地运行，无需向量服务。
- **来源追溯**　为提取的事实保留来源消息编号，可回查原话和时间，核对记录是否准确。

内置会话、L0、L1 和 L2 事件档案共用 `memory.db`。新版请使用新数据目录，旧库不会自动迁移。详见[存储说明](docs/usage.md#记忆层与存储)。

## 快速上手

运行环境需要 **Python 3.11+**。可选择 Hermes 插件或 MCP 客户端运行。

### Hermes 记忆插件

在助手的 Python 环境中打开项目根目录，将安装路径换成助手的插件目录。

```bash
python -m pip install .
kylinmemory install-plugin "/path/to/plugins/layered_memory"
```

在助手中启用 `layered_memory` 插件，选择 `kylinmemory` 作为记忆提供方。插件沿用助手的模型配置，用户画像由助手管理。

### MCP 客户端

在项目根目录执行 `python -m pip install '.[crypto,mcp]'`，按[模型配置示例](docs/usage.md#配置)填好模型和密钥，再在客户端添加一个 **stdio** 服务。

| 名称 | 启动命令 | 参数 |
|---|---|---|
| kylinmemory | `kylinmemory` | `--user me mcp` |

Windows x64 可跳过 pip 安装，用仓库里的 `kylinmemory.cmd` 完整路径作为启动命令，首次运行会联网安装依赖。

MCP 通过 `context` 读取相关记忆，通过 `observe` 保存对话。助手只会记录主动提交给插件的内容。

## 快捷设置

日常对话和项目工作可以在同一轮对话中提取，无需切换模式。插件用户修改助手的 `config.yaml`，独立使用时默认修改 `~/.kylinmemory/config.yaml`。下面是默认值，只改需要的项即可。

```yaml
memory:
  atom:
    every_n_conversations: 5   # 预热结束后每 5 轮触发一次记忆提取
    retrieval:
      top_k: 2                 # 回答前最多查找 2 条事实
      enable_l0_recall: true   # 改为 false，检索时不查对话原文
```

Hermes 用户可在配置中将 `plugins.layered_memory.enabled` 设为 `false`，暂停插件的记忆提取。

[更多检索设置](docs/usage.md#本地检索与升级) · [导入已有聊天记录](docs/usage.md#导入历史对话)

## 管理记忆

命令示例使用与 MCP 相同的用户 `me`。Windows 启动器的命令写法见[安装说明](docs/usage.md#安装)。

| 功能 | 命令 |
|---|---|
| 填写称呼、年龄和职业 | `kylinmemory-profile onboard me` |
| 查看个人画像 | `kylinmemory-profile show me` |
| 搜索项目记忆 | `kylinmemory --user me recall "星桥"` |
| 查找关联事项 | `kylinmemory --user me recall "星桥" --multi-hop` |
| 查看已整理的主题 | `kylinmemory --user me scenes` |

记忆保存在本地。用户画像加密存储，原始对话和其他记忆文件未加密。使用远程模型时，相关内容会发送给配置的模型服务。

## 工作流程

![四层记忆总体流程](docs/images/kylinmemory-architecture.png)

<details>
<summary>查看详细检索流程</summary>

![检索与上下文构建](docs/images/kylinmemory-retrieval.png)

</details>

[Python API](docs/usage.md#python-api) · [JSON Lines](docs/usage.md#json-lines-服务) · [数据与备份](docs/usage.md#记忆层与存储) · [MIT 许可证](LICENSE)
