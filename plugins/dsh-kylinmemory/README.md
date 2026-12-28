# KylinMemory for DSH NEXT

Windows x64 的 DSH Host 插件。普通聊天自动检索和记录，无需 Skill、MCP 或额外的 Node 依赖。开发目标为 DSH NEXT 2.0.24-next。使用当前分支随附的 Python 引擎。

**安装前请确认记忆范围。** 插件启用后作用于当前 DSH 配置中的所有有工作目录的主会话。不同工作目录使用不同数据库，同一目录内的会话可以互相召回。它会在本地保存正常完成的用户文本和最后一条助手回复。命中片段会进入 DSH 会话日志和当前模型请求，可能随请求发送给模型提供方。内置脱敏仅尽力过滤常见敏感字段，请避免输入密钥或机密内容。

## 给 DSH AI 的安装步骤

1. 把仓库分支克隆到用户指定的**长期保留**目录。已有同名目录时先检查来源和未提交更改，切勿覆盖用户文件。无需修改 DSH 安装目录或手工编辑其配置。
2. 使用 Windows PowerShell 和 64 位 Python 3.11 或更高版本。在仓库根目录执行下列命令。安装脚本只创建独立的 Python 虚拟环境、安装本分支引擎依赖并用临时库自检。首次需能连接 Python 包索引。不会注册 DSH 插件。

```powershell
git clone --branch dsh-kylinmemory --single-branch https://github.com/Chenyifu0215/kylinmemory.git dsh-kylinmemory
Set-Location .\dsh-kylinmemory
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\plugins\dsh-kylinmemory\setup.ps1
```

若已有 checkout，跳过 clone，并在对应根目录运行最后一条。没有 py 启动器时，给脚本追加 `-Python "实际的 python.exe 绝对路径"`。不要安装到 DSH 内置 Python。仅当退出码为 0 且看到 `KylinMemory DSH offline self-test passed` 时继续。安装输出最后一行给出插件的绝对目录。

3. 通过 DSH 的 `plugin_manager` 调用 `install_bundle`，将 `target` 设为上一步输出的 **plugins\dsh-kylinmemory 绝对目录**，该目录含 package.json 和 cordis.patch.yml。若无法使用该工具，在「插件 → 添加插件」中选择同一目录。若已有同名插件，核对安装位置后按管理器提示更新。不要手工修改 Cordis 配置或重复安装。无须执行 npm install。
4. 检查插件管理器的实际激活结果和警告。如提示重启，先保存工作并重启 DSH。安装是目录链接，请保留仓库。不要仅凭安装命令成功就宣称功能已生效。
5. 用临时工作区 A 新建主会话，发送「星桥项目的验收代号为 KITE-4821」，等助手正常完成。随后在 A 新建会话，问「星桥项目的验收代号是什么？」并核对注入来源 `kylinmemory`。换到工作区 B 重问，应无来自 A 的注入。若无法控制新会话，请明确列出未实测部分。不要用真实敏感数据验收。

## 工作方式与边界

- 使用 DSH 的 `agent/pre-step` 读取真实用户输入，在本轮首次出现用户输入时查询一次。只在决策允许进入步骤时加入标注为参考数据的 `recall` 消息。每次最多 2,000 字符，等待上限 500 ms。冷启动或繁忙时本轮可能无召回。
- 根据实时 `session/event` 获取已提交的正文，只有 `turn/end` 结果为 completed 时才异步保存。排除子 Agent、无工作目录会话、推理块、附件块、工具消息、插件注入及中断轮次。每侧最多 16,000 字符。不导入安装前的历史记录。
- **默认离线模式**使用 KylinMemory 会话库及 L0 采集，通过 SQLite 搜索同一工作目录内其他会话的用户关键词。没有额外的模型 API 调用。关键词未命中、模糊指代、换词或没有共享工作目录时可能无法召回。结果为历史原话片段，可能已经过期。
- 插件使用专用 JSONL 适配器调用 Python SDK。一个独立进程按工作区和会话管理最多 6 个活动实例。会话释放、淘汰或正常退出时关闭实例。进程异常退出后下次请求可重新拉起，冷却 3 秒。队列拥塞、进程异常、强制退出时尚未确认的轮次可能丢失，不自动重放以免重复写入。检查 DSH 主机日志中的 `[kylinmemory]`。
- 默认目录为 `%LOCALAPPDATA%\KylinMemory\DSH`，虚拟环境位于 venv。数据在 profiles 下按 DSH_PROFILE_DIR、DSH_PROFILE 或缺省 desktop 的 SHA-256 分目录，再按规范化工作目录分库。路径散列用于命名，**对话数据库未加密**。工作区划分按会话创建时的 cwd，不识别仓库根、联接或别名。相同 Windows 账户下需要严格隔离的身份请勿混用同一配置和目录。
- **可选模型模式**仅在对应 profile 哈希目录存在 model.yaml 时开启。它接受 KylinMemory 的模型、memory 和 user_profile 配置，格式见仓库 README。请仅在用户明确要求后设置，密钥通过环境变量引用，不要读取或复制 DSH 私有凭据。重启后会调用独立模型进行事实提取，可按配置启用画像、场景和向量功能，可能产生费用或将历史数据发给服务商。没有自动复用 DSH 模型。移除配置并重启回到离线模式。
- 停用或卸载请使用 DSH 插件管理器。停用不会删除记忆，卸载后仍可保留本地数据库。需要清理时先关闭 DSH、备份并确认正确的 profile 目录。

## 开发验证

仓库根目录下，在安装脚本完成后，可使用独立 Node.js 20+ 运行事件模拟和真实 JSONL 子进程测试。测试只访问临时库。

```powershell
$env:KYLIN_TEST_PYTHON = Join-Path $env:LOCALAPPDATA 'KylinMemory\DSH\venv\Scripts\python.exe'
node --test .\plugins\dsh-kylinmemory\test\plugin.test.js
```
