# 连接一个本地 C# 仓库

这个入口为一个已有的、受信任的 SDK-style C# 仓库生成 RepoForge 执行配置。准备阶段会核对仓库文件、所选 `dotnet` 可执行文件的哈希、项目引用和原执行入口需要的参数。它在目标仓库之外写出 `repository-profile.json`、`worker.json` 和 `execution.json`。

## 准备配置

在 RepoForge 仓库根目录执行。把以下路径换成目标仓库中的真实位置。项目、测试项目、NuGet 配置、允许编辑的文件和预期构建产物均使用相对于目标仓库的 `/` 分隔路径。`--dotnet` 指向能使用目标框架的本地可执行文件。`--output` 使用短且尚不存在的目录，它的父目录须已存在。

```powershell
python -m scripts.prepare_repository_pilot `
  --repo 'D:/work/MyLibrary' `
  --dotnet 'C:/Program Files/dotnet/dotnet.exe' `
  --project 'src/MyLibrary/MyLibrary.csproj' `
  --test-project 'tests/MyLibrary.Tests/MyLibrary.Tests.csproj' `
  --nuget-config 'NuGet.Config' `
  --edit 'src/MyLibrary/Calculator.cs' `
  --artifact 'src/MyLibrary/bin/Release/net8.0/MyLibrary.dll' `
  --output 'D:/rf/pilot-library' `
  --allow-build
```

默认使用 RepoForge 自带的 `config/settings.yaml`、本机 `http://127.0.0.1:11434` 上已安装的 `qwen3:4b-instruct`、`Release` 和 `dotnet test` 的 TRX 报告。用 `--model`、`--ollama-url`、`--configuration` 或 `--settings` 指定现有配置。已有控制台测试程序如果接收报告路径并写出 `csharp-test-report.v1`，可明确选 `--report-format json_assertions`。为什么要有它？已有 .NET 测试项目可直接声明产物和证据格式，项目的 NuGet 配置按原字节使用。

`--edit` 可按文件重复，许可仅用于隔离候选。传 `--allow-build` 时，后续任务可以运行已选仓库的真实 SDK 构建、测试及 NuGet 还原。省略它可以准备只读调查配置。候选仍通过现有延后审批交付。为什么要有它？编辑范围、SDK 执行和正式 Apply 各自沿用原入口的权限。

生成器检查主项目和测试项目中直接或传递出现的字面量 `ProjectReference`。目标必须能解析到仓内已有文件。动态引用、外部项目和其他复杂布局可按团队审查流程手写 [CSharpRepositoryProfile](../src/mod_agent/domain/csharp_repository_backend.py#L323)，继续使用同一入口。实际构建会执行受信仓库及其依赖中的 MSBuild 目标和测试代码，须使用符合该仓库权限要求的运行环境。为什么要有它？项目路径检查只覆盖可见引用，真正的脚本行为与依赖访问由执行环境和仓库权限约束。

## 启动会话

使用生成的 `execution.json` 启动已有的 RepoForge DSH 入口。`--dsh-package` 指向已安装的 `@deepseek-ai/dsh` `0.1.2-rc.1` 包目录，`--home` 使用独立的会话目录。

```powershell
python -m scripts.start_repository_chat `
  --execution-config 'D:/rf/pilot-library/execution.json' `
  --dsh-package 'D:/tools/node_modules/@deepseek-ai/dsh' `
  --home 'D:/rf/dsh-library'
```

准备配置无需启动 Ollama。运行会话时需启动本地 Ollama 并准备所选模型、Node.js 24 及 `rg`。可以先在界面中要求定位一个方法的现有行为，再提交有明确范围的修复任务。配置中的绝对路径对应本机，移动目标仓库、SDK 或 RepoForge 后重新生成。改变项目引用、测试命令或编辑权限时也重新准备。为什么要有它？配置记录的是本次要测试的仓库、工具和授权，不从另一个环境推断它们。

只想依据源码调查时，可发「请解释这个方法。只看源码。」或「请查清这个问题，不要运行命令。」。宿主识别这类中英文直接限制，保存用户原话，并从本次任务配置移除 SDK 执行权限。「不要修改文件」仍允许调查使用配置中已经授权的公开复现。同一次澄清保留用户先前提出的执行限制；需要恢复原配置允许的复现时，可新开调查。对整次试用都要求禁止 SDK 的场景，准备配置时省略 `--allow-build`。为什么要有它？自然语言入口仅覆盖约定的直接表达，配置级限制适用于每一种措辞。

## 在同一会话审阅补丁

先描述故障、要求查因并说明是否允许复现。明确要求修复刚调查的问题后，RepoForge 在当前仓库创建独立的修复任务。补丁生成后，在同一会话发送 `/repo --review` 可以重新查看对应补丁的差异、公开检查、已观测的改前及改后报告；较长差异附完整原件路径。没有实际运行、未启动或失败的检查分别显示对应状态。

已配置独立验收的试用环境，可在启动时用 `--review-registration <登记文件>` 指定宿主选定的验收登记。收到独立检查结果后再查看同一份补丁，可核对结果与源码、补丁版本和原始测试记录是否一致。为什么要有它？维护者要看清这份补丁通过了哪些检查；查看审阅卡只读取结果，应用补丁沿用原审批流程。

仓库模式下，`/repo-cancel` 请求停止当前会话的活动后端，并等待后端退出。命令显示已确认的停止范围。已经开始的 SDK 或外部操作以各自的进程记录和回执核对。

审阅时发现公开测试失败，可在原会话发送 `/repo --revise <修复任务编号> -- <公开返修意见>`。启动器可用 `--revision-config` 指定下一次尝试的资源额度。新任务在隔离区继承已审阅候选，保留原始源码快照以计算累计差异和重新验收。为什么要有它？维护者能从失败的补丁继续工作，并分别核对两次尝试的资源消耗和结果。

维护者可将当前证据导出至仓库之外的本地 ZIP，包含候选差异、可验证的报告原件和检查结果。已经正式应用到隔离区的版本也支持撤销预览。

```powershell
python -m scripts.package_repository_review --execution-config <本次配置> --workspace <目标仓库> --run-id <修复任务编号> --registration-path <独立验收登记> --registration-sha256 <登记哈希> --output <本地ZIP路径>
python -m scripts.revert_repository_patch --artifact-store-root <产物目录> --apply-ref <应用回执> --operation-id <本次操作编号>
```

审阅撤销预览中的路径和 `binding_hash` 后，用相同参数附加 `--approval <批准文件>`。批准文件记录 `decision`（`approve`）、`reviewer` 和预览返回的 `binding_hash`。操作会生成恢复原源码内容的新副本，返回其路径和回执。

## 在原会话提交后台修复

在原生审阅卡上核对某个候选后，重开原会话可直接发“接着改这一版”。有确定的公开失败并能核验同一候选时，宿主沿用现有返修预算配置创建一次新尝试；已通过、已接受、暂缓或无法确认的版本先回显状态、请维护者说明新要求。其他会话无法用这句话选择这里的候选。

继续刚调查的问题时可用 `/repo --background --from <原调查run_id> -- 继续修复这个问题`。后台执行器核对来源会话、仓库、相同配置及调查原件，带入已验证公开观察和有来源的工单信息。单独发送 `--background <新修复需求>` 则使用该需求原话。

使用同机的 [FastAPI、Redis 与独立 Worker](../deployment/service/README.md)，在服务端将 `SERVICE_AGENT_PROFILES` 中的一个 ID 绑定到本次启动器的同一份 `execution.json`。DSH 宿主从环境变量 `SERVICE_API_TOKEN` 读取该服务的凭据。设置服务的 `SERVICE_MAX_JOB_SECONDS` 至少覆盖启动器的 `--run-timeout-seconds`。例如服务允许 600 秒时，启动命令附加 `--background-service-url http://127.0.0.1:8080 --background-profile my-library --run-timeout-seconds 600`。

在当前仓库会话发送 `/repo --background <明确的后台修复需求>`，宿主先保存提交身份，再入服务队列，返回作业编号。此命令授权在该登记配置允许的范围内修复。维护者可关闭浏览器或继续对话；重新进入同一原生 DSH 会话后，宿主读取持久状态，完成结果显示在该会话中，也可主动发送 `/repo --jobs`。状态卡中的任务编号可用 `/repo --review <run_id>` 核验。关闭浏览器或 DSH 宿主不停止独立 API、Redis 和 Worker。若 Worker 在效果可能已经发生时失去租约，作业显示 `indeterminate`，可查看原任务后决定如何继续。`/repo-cancel` 只影响当前宿主管理的前台请求。为什么要有它？队列接单、业务修复结果和是否可安全重试有各自的原件。

## 选择工具菜单与连接器

对 C# 补丁做静态分析时，准备配置可传 `--static-analysis`。下一次已获准的构建会运行 .NET SDK 分析器，读取仓库中配置的规则和严重度，并把告警保存在本次构建日志中。

新建配置默认使用 `--tool-menu-mode full`，显示该任务在当前状态下获准使用的工具。要对照按需发现，可在另一个新配置中选择 `on_demand`。模型先用 `tool_search` 查询，再从当前仍获准的集合中调用工具。原有配置继续按绑定的接口运行。新菜单将公开复现、实际测试发现、执行测试组和探针执行拆为固定参数的操作。宿主可用 `--external-tools <配置文件>` 登记仓库、CI 或日志资源。[100 项能力及其入口](repository-tool-catalog.md) · [连接器配置](repository-external-tools.md)

第一次 14 题本地 4B 对照中，全量菜单的首次业务动作选对 12 题，按需菜单选对 4 题；累计菜单定义从 77,324 字节降至 46,662 字节。两组初始菜单实际分别有 9–16 和 4–6 项，实验使用已配置的工具子集。为什么要有它？按需发现有上下文收益，也有额外调用和误选成本；本轮根据真实选择表现保留全量模式作为新配置默认值。配对评分（本地归档）

优化工具描述后，另取 4 道留出题。两种菜单分别选对 4/4 与 3/4，累计定义为 22,604 与 19,790 字节，总输入为 7,880 与 8,150 token。按需模式仍在读取当前补丁时误选源码搜索。两批次都记录了选对工具后仍未得到所需结果的情况。留出题逐项结果（本地归档）
