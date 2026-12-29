# KylinMemory for DSH NEXT

Windows x64 的 DSH Host 插件。普通聊天自动检索和记录，无需 Skill、MCP 或额外的 Node 依赖。开发目标为 DSH NEXT 2.0.24-next。使用当前分支随附的 Python 引擎。

**0.4.0 默认启用四层记忆。** 插件在本地保存 L0 对话，复用当前 DSH 会话模型进行 L1 事实提取与冲突消解、L2 场景归纳、L3 用户画像更新。无需另配密钥或 Embedding。L3 画像加密保存，安装脚本默认安装加密依赖。

**升级前请注意费用和数据范围。** 一轮对话可能发起多次额外请求。当前模型服务商可能收到相关对话、历史事实、场景摘要或正文、画像内容和证据。加密保护磁盘中的画像文件，画像用于推理时仍会解密。若只想在本地保存和检索，请在启动前建立下文的 `offline.flag`。

**从旧版升级**请先退出 DSH 并备份数据目录，更新本分支后重新运行 `setup.ps1`，再启动 DSH。请保留每个工作区的 `user_profile/profile.key`。脚本从临时源码目录构建。已有数据会沿用，当前会话尚未处理的对话可能在下次提交时补提取。不会批量回填所有旧会话。原有 `offline.flag` 和 `model.yaml` 仍按原优先级生效。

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

默认模式无需 OpenAI SDK。以前的 `-WithCrypto` 参数仍然兼容。独立模型模式使用 Responses 时，请追加 `-WithOpenAI`。

安装目录默认是 `%LOCALAPPDATA%\KylinMemory\DSH`。如果 Python 在该目录收到拒绝访问错误，请选择当前账户可写的专用绝对路径，并在安装和启动 DSH 的环境中设置相同的 `KYLINMEMORY_DSH_ROOT`。例如在 PowerShell 中执行 `$env:KYLINMEMORY_DSH_ROOT = 'D:\KylinMemory\DSH'`，再从同一终端安装和启动。需要从桌面启动时，请在 Windows 用户环境变量中设置同名路径并重新启动 DSH。单独指定脚本的 `-InstallRoot` 只影响那次安装。更改根目录会切换数据位置，请先备份原数据。若系统临时目录也不可写，请在安装和测试时将 `TEMP`、`TMP` 指向可写的临时目录。

3. 通过 DSH 的 `plugin_manager` 调用 `install_bundle`，将 `target` 设为上一步输出的 **plugins\dsh-kylinmemory 绝对目录**，该目录含 package.json 和 cordis.patch.yml。若无法使用该工具，在「插件 → 添加插件」中选择同一目录。若已有同名插件，核对安装位置后按管理器提示更新。不要手工修改 Cordis 配置或重复安装。无须执行 npm install。
4. 检查插件管理器的实际激活结果和警告。如提示重启，先保存工作并重启 DSH。安装是目录链接，请保留仓库。不要仅凭安装命令成功就宣称功能已生效。
5. 用临时工作区 A 新建主会话，发送「星桥项目的验收代号为 KITE-4821」，等助手正常完成。随后在 A 新建会话，问「星桥项目的验收代号是什么？」并核对注入来源 `kylinmemory`。换到工作区 B 重问，应无来自 A 的注入。若无法控制新会话，请明确列出未实测部分。不要用真实敏感数据验收。
6. 分层验收。先在 A 告诉助手「请记住，以后叫我小王」，等待后台处理后开新会话，询问称呼和项目背景。查看参考消息中的 `facts`、`scenes` 或 `navigation`、`profile`。仅出现 `earlier_user_messages` 只能证明原文召回。模型可能判断无需记录或更新，不能仅凭最终回答判定四层是否都已工作。安装自检不调用真实模型。

## 模型和费用

- 每轮首次输入时记录 `agent.model.current()` 选中的服务商和模型。经 `ctx.llm.prepareCall` 调用该模型，认证配置只留在 DSH。Python 核心提供任务提示词和参数结构，插件使用流式文本接收 JSON 参数。模型输出只交给相应记忆处理步骤，不执行 DSH 工具。
- 成功完成的对话先写入 L0，再通过独立队列串行执行主干记忆流程。L1 可提取多条事实并在有候选时处理冲突。L2 根据有效事实整理场景。L3 先判断是否需要变更，再根据来源证据更新加密画像。实际调用次数取决于内容、候选、分批和重试。每次模型请求的超时为 90 秒。
- 整理期间仍可查询旧记忆和已保存的原文。未选模型、超时或模型返回无效内容时，已写入的原文保留，后续层可能尚未更新。检查 DSH 日志中的 `[kylinmemory]` 提示。
- 要停止额外调用，在 Windows PowerShell 中运行以下命令并重启 DSH。此开关覆盖本机该安装的所有 profile，包括自配模型。使用自定义根目录时，在该根目录创建文件。删除该文件并重启可恢复原模式。开关不影响 DSH 自身的聊天请求和历史注入。

```powershell
New-Item -ItemType File -Force -Path "$env:LOCALAPPDATA\KylinMemory\DSH\offline.flag"
```

## 工作方式与边界

- 使用 DSH 的 `agent/pre-step` 读取真实用户输入，在本轮首次出现用户输入时查询一次。只在决策允许进入步骤时加入标注为参考数据的 `recall` 消息。每次最多 8,000 字符，等待上限 1 秒。冷启动或繁忙时本轮可能无召回。
- 根据实时 `session/event` 获取已提交的正文，只有 `turn/end` 结果为 completed 时才异步保存。排除子 Agent、无工作目录会话、推理块、附件块、工具消息、插件注入及中断轮次。每侧最多 16,000 字符。不导入安装前的历史记录。
- **本地检索**使用 SQLite 搜索同一工作目录内其他会话的事实和用户原文，分别标为 `facts` 和 `earlier_user_messages`。复用主干的中文切分、英文词干、实体和时间排序，已知别名也可命中。同时提供匹配的场景摘要、导航和达到置信度的画像。默认查询不调用模型改写，不回写查询词。未提供关键词时换词仍可能漏召回。
- 插件使用专用 JSONL 适配器调用 Python SDK。一个独立进程按工作区和会话管理最多 6 个活动实例。会话释放、淘汰或正常退出时关闭实例。进程异常退出后下次请求可重新拉起，冷却 3 秒。队列拥塞、进程异常、强制退出时尚未确认的轮次可能丢失，不自动重放以免重复写入。检查 DSH 主机日志中的 `[kylinmemory]`。
- 虚拟环境位于安装根目录下的 venv。数据在 profiles 下按 DSH_PROFILE_DIR、DSH_PROFILE 或缺省 desktop 的 SHA-256 分目录，再按规范化工作目录分库。路径散列用于命名，**对话、事实和场景文件未加密**。工作区划分按会话创建时的 cwd，不识别仓库根、联接或别名。相同 Windows 账户下需要严格隔离的身份请勿混用同一配置和目录。
- **可选独立模型模式**仅在对应 profile 哈希目录存在 model.yaml 时开启。它接受 KylinMemory 的模型、memory 和 user_profile 配置，格式见仓库 README。请仅在用户明确要求后设置，密钥通过环境变量引用，不要读取或复制 DSH 私有凭据。重启后会调用独立模型进行事实提取，可在配置中调整画像、场景和查询改写，可能产生费用或将历史数据发给服务商。此模式取代 DSH 原生提取。移除配置并重启回到默认模式。
- 停用或卸载请使用 DSH 插件管理器。停用不会删除记忆，卸载后仍可保留本地数据库。需要清理时先关闭 DSH、备份并确认正确的 profile 目录。

## 开发验证

安装脚本完成后，可在仓库根目录使用 Node.js 20+ 运行 DSH 事件模拟和真实 JSONL 子进程测试。模型由本地测试替身提供。测试只访问临时库。

```powershell
$root = if ($env:KYLINMEMORY_DSH_ROOT) { $env:KYLINMEMORY_DSH_ROOT } else { Join-Path $env:LOCALAPPDATA 'KylinMemory\DSH' }
$env:KYLIN_TEST_PYTHON = Join-Path $root 'venv\Scripts\python.exe'
node --test .\plugins\dsh-kylinmemory\test\plugin.test.js
```
