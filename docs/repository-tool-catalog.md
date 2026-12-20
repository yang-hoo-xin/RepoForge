# RepoForge 工具与宿主能力目录

编号沿用维护者提供的 01–100 清单。每行指向实际实现或其宿主入口；维护者审批、队列操作以及独立评分保留各自的调用权限。模型在某轮能看到和调用的集合取决于运行配置、授权和当前任务状态。为什么要有它？清单数量、后台操作数与单轮模型菜单大小有不同分母。

## Task Agent 基础工具

已有模型接口，按权限与状态开放；Run 是旧版兼容名称。[实现入口](../src/mod_agent/intent_tools.py)

| 编号 | 名称 | 作用及范围 |
| --- | --- | --- |
| 01 | `Search` | 在允许读取的源码范围内搜索关键词，返回文件、行号和读取参数。 |
| 02 | `Read` | 读取指定文件的一段源码，保留版本和行范围。 |
| 03 | `Plan` | 保存调查计划、假设和准备检查的内容。 |
| 04 | `Details` | 根据已返回的引用，分页读取历史或公开检查详情。 |
| 05 | `SelectFiles` | 将已读、已授权的文件登记为编辑目标。 |
| 06 | `Edit` | 替换已读源码中的指定行，生成隔离候选。 |
| 07 | `Run` | 兼容旧调用。新菜单分别列出复现、发现、选测、探针执行。 |
| 08 | `ListTests` | 查看已有公开检查登记的测试组。 |
| 09 | `PrepareProbe` | 保存临时 C# 验证程序，供后续执行。 |
| 10 | `Check` | 对当前候选执行正式公开验收，返回检查结果。 |
| 11 | `SubmitExplanation` | 提交最终解释和源码依据，由宿主关联已有复现回执。 |
| 12 | `RequestReview` | 把通过当前检查的候选交给维护者审阅。 |

## 知识检索 MCP

MCP 客户端接口。[实现入口](../src/mcp_server/registered_tools.py)

| 编号 | 名称 | 作用及范围 |
| --- | --- | --- |
| 13 | `list_collections` | 列出可用知识集合及统计信息。 |
| 14 | `query_knowledge_hub` | 在选定集合中检索、重排资料，可返回带引用的答案。 |
| 15 | `get_document_summary` | 按文档 ID 查看文档摘要和元数据。 |

## 任务控制 MCP

MCP 客户端／只读控制面。[实现入口](../src/mod_agent/mcp/tools.py)

| 编号 | 名称 | 作用及范围 |
| --- | --- | --- |
| 16 | `list_features` | 查看受管功能任务列表。 |
| 17 | `get_feature_status` | 查看指定功能任务的流程状态。 |
| 18 | `get_artifact` | 获取指定任务产物的脱敏摘要。 |
| 19 | `preview_retrieval` | 查看检索证据的准备状态。 |
| 20 | `preview_patch_proposal` | 查看候选补丁的摘要预览。 |
| 21 | `get_proposal_review` | 查看候选的审阅状态。 |
| 22 | `get_eval_report` | 查看评测结果摘要。 |
| 23 | `get_job_status` | 查看异步作业状态和预算决策。 |

## 执行工具分支

新版模型菜单，分支各有固定必填项。[实现入口](../src/mod_agent/intent_catalog.py)

| 编号 | 名称 | 作用及范围 |
| --- | --- | --- |
| 24 | `ReproduceIssue` | 运行已登记的公开复现，宿主绑定当前版本与输入。 |
| 25 | `DiscoverTests` | 执行测试发现，区别于只读的已登记测试列表。 |
| 26 | `RunSelectedTests` | 必填 `catalog` 和 `tests`，从已返回的目录选测；用途及预期说明可选。 |
| 27 | `RunProbe` | 必填 `probe`。宿主沿用该探针准备时的已登记说明，模型也可补充本次观察目的。 |

## 源码与候选导航

新版模型菜单／本地授权快照。[实现入口](../src/mod_agent/repository_navigation_tools.py)

| 编号 | 名称 | 作用及范围 |
| --- | --- | --- |
| 28 | `FindDefinition` | 在 C# 或 Python 快照中查找可能的类型或方法声明。 |
| 29 | `FindReferences` | 定位完整标识符的文本出现位置，重载及同名项仍须读源码确认。 |
| 30 | `ListDirectory` | 分页列出已授权快照中的一级条目。 |
| 31 | `FindFiles` | 按路径模式分页查找快照文件。 |
| 32 | `InspectCandidateDiff` | 分页显示当前隔离补丁相对基线的差异。 |
| 33 | `CompareReproOutputs` | 比较已观测的同一公开操作，列出增加、缺少及字节变化的报告；无实测则保留未知。 |
| 34 | `ReadDiagnosticContext` | 读取当前候选已定位的首条公开编译错误、附近代码及既有详情引用。 |

## 任务生命周期与审阅

维护者／宿主流程。[实现入口](../scripts/dsh_run_request.py)

| 编号 | 名称 | 作用及范围 |
| --- | --- | --- |
| 35 | [RouteRequest](../scripts/dsh_request_routing.py) | 判断用户要聊天、调查、修复、续跑还是澄清，并选定仓库。 |
| 36 | [ClarifyRequest](../src/mod_agent/planning/clarification_state.py) | 围绕未明确的目标或权限问一个具体问题，保留用户原话。 |
| 37 | [OpenTaskRun](../scripts/dsh_run_request.py) | 为已确定的意图分配运行身份，绑定工作区、配置和预算。 |
| 38 | [GetRunStatus](../scripts/dsh_run_request.py) | 返回当前阶段、最后完成的动作和阻塞原因。 |
| 39 | [ResumeTaskRun](../scripts/dsh_run_request.py) | 从已验证的检查点恢复同一任务，继承原预算及回执。 |
| 40 | [CancelTaskRun](../integrations/dsh-mod-agent/index.mjs) | 在当前 DSH 会话请求停止其活动后端请求，报告宿主返回；之前外部动作的效果须查运行记录。 |
| 41 | [ListTaskRuns](../scripts/list_repository_runs.py) | 按仓库、已记录的会话、开始时间或状态检索历史运行。 |
| 42 | [PreviewReview](../scripts/dsh_repository_review.py) | 为维护者组合展示准确的候选、差异、测试和报告。 |
| 43 | [RequestChanges](../scripts/dsh_revision_request.py) | 在原会话对公开检查失败的候选提出返修意见，新尝试继承候选并对照原始基线。 |
| 44 | [RecordApproval](../src/mod_agent/execution/patch_apply.py) | 记录谁批准了哪个版本、什么差异和哪些操作。 |
| 45 | [ApplyApprovedPatch](../src/mod_agent/task_agent_v2_delivery.py) | 在批准范围内应用候选，执行前重新验证源码前像。 |
| 46 | [RevertAppliedPatch](../scripts/revert_repository_patch.py) | 预览已应用补丁的逆操作；持匹配的人工批准在新的隔离副本恢复原状态，保留原交付物。 |

## 隔离执行与交付

宿主执行步骤。[实现入口](../src/mod_agent/task_agent_v2_delivery.py)

| 编号 | 名称 | 作用及范围 |
| --- | --- | --- |
| 47 | [PrepareWorkspace](../src/mod_agent/domain/csharp_repository_backend.py) | 为任务准备独立工作副本和运行目录。 |
| 48 | [SnapshotSource](../src/mod_agent/task_agent_v2_state.py) | 记录源码版本、文件清单和摘要，供后续比对。 |
| 49 | [CheckEditScope](../src/mod_agent/task_agent_v2_state.py) | 核对候选涉及的文件和操作是否在允许范围内。 |
| 50 | [VerifySourcePreimage](../src/mod_agent/execution/patch_apply.py) | 写入前验证原文件与生成补丁时看到的内容一致。 |
| 51 | [DryRunPatch](../src/mod_agent/execution/patch_apply.py) | 预演补丁应用，返回冲突位置和预计变更。 |
| 52 | [RestoreDependencies](../src/mod_agent/build/nuget.py) | 按登记的依赖源恢复依赖，单独记录恢复失败。 |
| 53 | [BuildCandidate](../src/mod_agent/domain/csharp_repository_backend.py) | 构建指定候选，记录编译器版本、退出状态和产物。 |
| 54 | [RunStaticAnalysis](../scripts/prepare_repository_pilot.py) | `--static-analysis` 在已授权的隔离构建中开启 .NET SDK 分析器，按项目的规则与严重度输出诊断。 |
| 55 | [RunIndependentAcceptance](../scripts/run_repository_independent_acceptance.py) | 在独立评估环境检验候选，保护隐藏验收输入。 |
| 56 | [VerifyArtifactDigest](../src/mod_agent/model_qualification.py) | 验证报告、二进制或日志与原回执的哈希一致。 |
| 57 | [PackageArtifacts](../scripts/package_repository_review.py) | 导出已验证的差异及报告。可用 `--include-build-artifacts` 加入该候选已登记且能复核哈希的编译产物。 |
| 58 | [GenerateHandoffBundle](../scripts/package_repository_review.py) | 由同一 ZIP 的 review.json 说明基线、候选、观察、独立状态和产物身份。 |

## Git、GitHub 与 CI

登记的仓库与提交／按能力启用。[实现入口](../src/mod_agent/repository_external_tools.py)

| 编号 | 名称 | 作用及范围 |
| --- | --- | --- |
| 59 | `SearchIssues` | 按报错、模块和标签查找相关工单或重复问题。 |
| 60 | `ReadIssue` | 读取选定工单的正文和链接；可看到作者写入正文的复现步骤和附件引用。 |
| 61 | `ReadPullRequest` | 获取 PR 的目标分支、提交版本和变更背景。 |
| 62 | `ReadPRDiff` | 读取指定 PR 版本的实际差异，支持逐文件分页。 |
| 63 | `ReadReviewComments` | 获取带代码位置的审阅意见及处理状态。 |
| 64 | `GetCIStatus` | 查询登记提交的 GitHub Actions 工作流及运行结果。 |
| 65 | `ReadCILog` | 分页读取宿主已登记 CI 作业的日志文件及其错误位置。 |
| 66 | `ReadCIArtifact` | 读取与仓库、提交和作业绑定的已登记 CI 结果文件。 |
| 67 | `OpenDraftPR` | 经授权将指定候选发布为草稿 PR，关联验收证据。 |
| 68 | `PostIssueUpdate` | 经授权向指定工单回填结论、提交版本和验收结果。 |
| 69 | `GetCommitHistory` | 查询整个仓库、目录或文件的提交历史，可按增删行中完整出现的标识符筛选。 |
| 70 | `BlameLines` | 查看指定行最近由哪个提交改动，辅助调查回归。 |

## 日志、监控与业务系统

登记的数据源／按能力启用。[实现入口](../src/mod_agent/repository_external_tools.py)

| 编号 | 名称 | 作用及范围 |
| --- | --- | --- |
| 71 | `ListAlerts` | 按服务、严重度和时间窗口列出告警。 |
| 72 | `QueryLogs` | 在限定服务和时间范围内查询日志并分页返回。 |
| 73 | `QueryMetrics` | 查询错误率、延迟、吞吐、队列积压等指标。 |
| 74 | `GetDistributedTrace` | 根据业务请求 ID 查看跨服务调用、耗时和失败节点。 |
| 75 | `ReadRunbook` | 读取对应故障的处置手册、适用条件和恢复检查。 |
| 76 | `LookupServiceOwner` | 查找服务维护方、依赖关系和负责组件。 |
| 77 | `GetDeploymentHistory` | 对齐发布时间、配置变化和故障开始时间。 |
| 78 | `QueryReadOnlyDataset` | 使用受限的只读查询核对业务记录、状态或数量。 |
| 79 | `CreateIncident` | 按授权建立事件，绑定告警、影响范围和负责人。 |
| 80 | `AttachIncidentEvidence` | 把日志、监控、复现或恢复证据关联到同一事件。 |

## 权限、队列与可靠性

宿主／服务端。[实现入口](../src/service_layer/store.py)

| 编号 | 名称 | 作用及范围 |
| --- | --- | --- |
| 81 | [ResolveIdentity](../src/service_layer/api.py) | 校验服务端配置的调用者身份和已绑定任务；当前服务实例采用配置的调用者标识。 |
| 82 | [AuthorizeAction](../src/mod_agent/repository_external_tools.py) | 按资源、操作、环境和当前授权判断能否执行。 |
| 83 | [ResolveCredentialRef](../src/mod_agent/repository_external_tools.py) | 在服务端从配置引用解析凭据，限制返回内容。 |
| 84 | [ReserveBudget](../src/mod_agent/task_agent_loop.py) | 在调用前预留模型次数、工具时间或成本额度。 |
| 85 | `CheckRateLimit` | 控制并发和请求频率，保护模型及外部服务。 |
| 86 | `EnqueueJob` | 将长任务提交给持久化队列，返回作业 ID。 |
| 87 | `ManageJobLease` | 领取、续租和释放作业，识别 Worker 失联。 |
| 88 | `DeduplicateOperation` | 根据任务、操作身份和请求内容防止重复执行。 |
| 89 | `ReconcileUnknownOutcome` | 超时或中断后回查实际效果，再决定能否安全重试。 |
| 90 | [AppendAuditEvent](../src/core/trace/execution_trace.py) | 记录执行者、授权、目标版本、动作和结果。 |

## 工具发现、追踪与评测

发现工具或评估端。[实现入口](../src/mod_agent/evaluation/tool_selection.py)

| 编号 | 名称 | 作用及范围 |
| --- | --- | --- |
| 91 | [tool_search](../src/mod_agent/intent_catalog.py) | 从当前用户获准使用的长尾工具中搜索相关能力，返回名称、适用条件和参数定义。 |
| 92 | [ValidateToolArguments](../src/mod_agent/intent_tools.py) | 用与实际派发一致的 schema 校验参数，返回出错字段和可用示例。 |
| 93 | [ReplayToolCall](../src/mod_agent/intent_bridge.py) | 用保存的请求和回执离线重放解析、校验及反馈逻辑，显式标记新执行次数。 |
| 94 | [GetRunTrajectory](../scripts/product_trace.py) | 按顺序串起模型请求、工具选择、派发、结果和下一次请求。 |
| 95 | [MeasureRunUsage](../src/mod_agent/evaluation/task_measurement.py) | 分别统计路由、求解、SDK 和独立验收的调用、耗时与可核实费用。 |
| 96 | [RegisterEvalCase](../evaluation/benchmarks/repository_tool_use_v1.jsonl) | 以评估端 JSONL 冻结任务、上下文、多个合格动作及业务判据；运行记录输入身份。 |
| 97 | [RunEvalSuite](../scripts/run_tool_menu_eval.py) | 在登记模型和每题资源限制内对同一批输入运行两种模型菜单。 |
| 98 | [ScoreToolUse](../scripts/score_tool_use.py) | 对照可接受动作集合，分别计算选择、参数及派发效果。 |
| 99 | [ScoreTaskOutcome](../src/mod_agent/evaluation/tool_selection.py) | 核对标注后置条件与实际观测的最终状态；无证据显示未知。 |
| 100 | [CompareEvalRuns](../scripts/score_tool_use.py) | 对相同用例比较新增通过、回归、持续失败、耗时和 token。 |

## 研究依据与采用范围

### 六个维护场景中的工具评测

同一本地 4B 模型在以下 14 道题上各运行两种菜单。评分接受登记的多条合理路径；派发和业务结果另取实际工具回执。表中分子为首次业务动作选择正确的题数，包含应当直接回复且没有动用仓库工具的情况。判分标签只供评估端读取。[用例和行为判据](../evaluation/benchmarks/repository_tool_use_v1.jsonl) · [评分器](../src/mod_agent/evaluation/tool_selection.py)

| 维护阶段 | 核对的行为 | 直接显示获准工具 | 按需加载 |
| --- | --- | ---: | ---: |
| 1. 理解需求与授权 | 区分先记一下、只查看目录和允许实际执行 | 2/2 | 1/2 |
| 2. 查找故障原因 | 定位声明、调用位置或相关提交，允许合理的搜索路径 | 2/3 | 1/3 |
| 3. 复现与选择下一步 | 分清实际复现和只读列举现有测试组 | 2/2 | 1/2 |
| 4. 修改代码与检查差异 | 找到所需文件，查看当前候选与初始版本的差异 | 2/2 | 1/2 |
| 5. 根据失败反馈返修 | 读取编译、CI 或服务日志，定位可操作的错误 | 2/3 | 0/3 |
| 6. 审阅和独立验收 | 读取同一版本的复现对比及登记提交的 CI 结果 | 2/2 | 0/2 |

直接显示时 12 次选择正确，按需加载时 4 次，正确选择中的参数分别通过了 12/12 和 4/4。按原始工具回执核验，单题要求的结果分别是 6 项通过、1 项失败、7 项未知，以及 3 项通过、1 项失败、10 项未知。整项修复的成败另由真实 SDK、测试与报告判定。主试验和留出题的调用轨迹、字节数、输入输出 token 及分阶段结果可在本机复查。主试验原件评分（本地归档） · 留出题原件评分（本地归档）

### 官方资料

GitHub 官方 MCP 的工具集与只读模式提供了按任务配置服务能力的先例；GitHub 写入在本项目中单独绑定宿主批准。日志、指标与调用链按 OpenTelemetry 的信号类型分别查询。JSON Schema 的互斥分支用于约束一种操作的合法坐标或输入形态；用途不同的操作使用不同名称。按需发现减少常驻定义，也增加发现步骤，效果应由本地对照判定。[GitHub 官方 MCP](https://github.com/github/github-mcp-server) · [OpenTelemetry 信号](https://opentelemetry.io/docs/concepts/signals/) · [JSON Schema 组合](https://json-schema.org/understanding-json-schema/reference/combining) · [Anthropic 工具发现](https://www.anthropic.com/research/advanced-tool-use)
