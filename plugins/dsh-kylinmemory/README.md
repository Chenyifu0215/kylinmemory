# DSH NEXT 插件使用说明

[功能概览](../../README.md#核心功能) · [安装](#安装) · [模型与离线设置](#模型与离线设置) · [数据备份与升级](#数据备份与升级) · [常见问题](#常见问题)

插件版本 **0.6.0**，面向 Windows x64 和 DSH NEXT 2.0.24-next。默认启用四层记忆，使用当前会话模型。

## 安装

**运行环境**　标准版 CPython 3.11+（Windows x64），系统能通过 PATH 找到 `py.exe` 或 `python.exe`。首次启动自动安装依赖，无需安装 MCP、Skill 或额外的 Node 包。

**插件目录**　已有完整分支时，直接在 DSH「插件 → 添加插件」中选择 `plugins\dsh-kylinmemory`。首次下载可在 PowerShell 中执行以下命令。

```powershell
git clone --depth 1 --branch dsh-kylinmemory --single-branch https://github.com/Chenyifu0215/kylinmemory.git dsh-kylinmemory
Set-Location .\dsh-kylinmemory
(Resolve-Path .\plugins\dsh-kylinmemory).Path
```

**插件管理器**　DSH AI 可通过 `plugin_manager` 调用 `install_bundle`，将 `target` 设为上面输出的绝对路径。已有同名插件时核对路径并更新。插件通过目录链接加载，需保留仓库中的 `src` 和 `windows` 目录。

**首次启动**　确认插件已启用，按管理器提示重启 DSH。依赖安装在 `%LOCALAPPDATA%\KylinMemory\envs`，后续自动复用。安装期间可以继续聊天，记忆检索可能暂时不可用。

## 模型与离线设置

默认数据根目录为 `%LOCALAPPDATA%\KylinMemory\DSH`。修改以下设置后重启 DSH，优先级从高到低排列。

| 模式 | 生效条件 | 功能 |
|---|---|---|
| 本地记录 | 根目录存在 `offline.flag` | 对所有 DSH 配置生效。保存原文，检索已有事实和用户原话，暂停模型提取、场景整理和画像更新 |
| 独立模型 | 当前配置目录存在 `model.yaml` | 使用指定模型和独立引擎配置 |
| 会话模型 | 两个文件均不存在 | 自动使用本轮首次输入时选中的 DSH 模型，认证由 DSH 管理 |

**开启本地记录**　以下命令适用于默认目录。使用自定义根目录时，将路径换成实际目录。

```powershell
New-Item -ItemType File -Force -Path "$env:LOCALAPPDATA\KylinMemory\DSH\offline.flag"
```

**恢复模型处理**　删除 `offline.flag` 并重启。若仍有 `model.yaml`，插件会使用独立模型。移走该文件并重启即可恢复会话模型。

**独立模型**　文件路径为 `profiles\<配置哈希>\model.yaml`，位于数据根目录下。按[模型配置示例](../../docs/usage.md#配置)填写 `model`，可选填 `memory` 和 `user_profile`。密钥通过环境变量引用，避免复制 DSH 私有凭据。

## 记录与检索

- **记录范围**　只保存有工作目录的主会话中正常完成的用户文本和最后一条助手回复，每侧最多 16,000 字符。排除子 Agent、中断轮次、推理内容、附件、工具消息和插件注入内容。
- **查询时机**　每轮首次用户输入触发一次检索，跳过简单寒暄和确认。查询最多取 4,000 字符，等待上限 1 秒，返回的参考内容最多 8,000 字符。
- **后台整理**　默认模式先保存对话，再串行提取事实、处理冲突、整理场景和更新画像。处理期间仍可查询已有记忆。每次模型请求最多等待 90 秒。
- **检索范围**　默认模式和本地记录模式都从同一工作目录的其他会话中筛选事实和用户原话。默认模式还会提供场景和画像。独立模型模式使用[通用引擎的上下文设置](../../docs/usage.md#本地检索与升级)。

DSH 参考消息的来源为 `kylinmemory`。默认模式按命中内容返回以下字段。

| 字段 | 内容 |
|---|---|
| `facts` | 最多 2 条相关事实 |
| `earlier_user_messages` | 最多 3 条去重后的用户原话 |
| `scenes` / `navigation` | 通过来源校验的场景摘要及场景导航 |
| `profile` | 达到置信度要求的用户画像 |

**费用与隐私**　事实提取、冲突处理、场景整理和画像更新可能触发多次模型请求。模型服务可能收到相关对话、历史事实、场景正文、画像和证据。本地记录模式仍会把检索结果交给 DSH，内容可能进入会话日志和聊天模型请求。脱敏无法覆盖所有敏感信息。

## 数据备份与升级

- **存储范围**　数据位于 `profiles\<配置哈希>\workspaces\<工作目录哈希>`。配置标识依次取 `DSH_PROFILE_DIR`、`DSH_PROFILE`、`desktop`。工作目录取会话创建时的绝对路径，不自动合并仓库子目录或路径别名。
- **备份与迁移**　退出 DSH 后备份整个数据根目录，保留各工作区的 `user_profile\profile.key`。只有画像文件加密。更换位置时先复制数据，再将 Windows 用户环境变量 `KYLINMEMORY_DSH_ROOT` 指向新目录。
- **版本升级**　更新完整分支后重启。已有记忆和模式设置继续生效。当前会话的积压对话可能在下次提交时处理，其他旧会话不会批量回填。
- **停用与卸载**　通过 DSH 插件管理器操作。本地数据库保留，重新启用时可继续使用。

## 常见问题

| 现象 | 排查方式 |
|---|---|
| 首次启动没有记忆 | 检查插件激活状态、Python 路径、网络和目录权限。查看 DSH 日志中的 `[kylinmemory]` 提示 |
| 只有原话，没有事实或画像 | 确认是否启用本地记录、是否已选模型。模型处理超时或输出无效时，已保存的原话仍然保留 |
| 换会话后没有查到记录 | 核对 DSH 配置和工作目录。冷启动、查询超时或关键词不匹配也可能导致本轮没有结果 |
| 强制退出后缺少最后几轮 | 队列拥塞或进程异常时，未确认的记录可能丢失。插件不会自动重放这些轮次 |

## 开发验证

Node.js 20+ 可在仓库根目录运行 DSH 事件模拟和 JSON Lines 子进程测试。测试使用临时数据库与模拟模型。

```powershell
node --test .\plugins\dsh-kylinmemory\test\plugin.test.js
```

非 Windows 环境需将 `KYLIN_TEST_PYTHON` 设为已安装本项目和加密依赖的 Python 解释器路径。
