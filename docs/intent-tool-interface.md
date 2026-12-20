# 模型工具界面 intent-v2

`intent-v2` 是技术执行器 `task_agent` 使用协议 `v2` 时的可选模型界面。宿主继续使用已有候选、公开检查、任务权限和维护者交接逻辑。默认界面为 `legacy`。为什么要有它：新版要能作为完整界面比较，旧任务仍需按原定义解释。

## 启用

在正常入口 `mod-agent run-request` 现有的 `--patch-worker-config` 所指 JSON 顶层增加 `"tool_surface": "intent-v2"`。保留 worker 原有的 policy、behavior_evaluator 和运行参数。缺省或显式 `legacy` 使用旧工具。设置随 worker 进入该任务保存的配置；切换其他任务或重放旧证据时须以各自绑定的配置为准。

## 模型如何工作

可在上述 worker 中显式设置 `"tool_menu_mode": "full"` 或 `"tool_menu_mode": "on_demand"`。两种模式使用同一授权目录。`full` 将当前可用定义直接交给模型；`on_demand` 先提供源码搜索、读取、编辑、检查等当前已获准的常用操作。两种模式都可调用 `tool_search({"query":"复现"})`；返回名称、说明和参数 schema。按需菜单在下一轮展示已发现且仍有资格的工具。省略该配置会保留原来的 `Run` 菜单。为什么要有它？可在相同模型和任务配置下比较菜单开销、额外轮数及选择质量，工具发现本身不能授予执行权限。

| 新菜单中的操作 | 必填参数 | 执行条件 |
|---|---|---|
| `ReproduceIssue` | 无 | 已登记且允许执行的当前问题复现 |
| `DiscoverTests` | 无 | 已配置测试发现；可能触发 SDK |
| `RunSelectedTests` | `catalog`、`tests`、`why`、`expect` | 已取得可选择的测试目录；目录和测试 ID 由执行器复核 |
| `RunProbe` | `probe`、`why`、`expect` | 当前版本有已准备的探针，执行时核对运行环境 |

下表中 `Run` 的调用示例适用于未设置 `tool_menu_mode` 的原界面。新菜单的 Read 公开行与字符两组互斥坐标；Edit 仅接受一组单项字段或一个批量 `changes` 数组。

| 意图 | 示例 | 效果 |
|---|---|---|
| 找实现 | `Search({"query":"AddDelegate"})` | 只查允许的源码；结果可给出 Read 所需参数和下一页游标。 |
| 看当前文件 | `Read({"path":"src/Example.cs"})` | 默认当前版本；指定 version 才查历史。可选择行窗口或字符窗口。 |
| 替换一段 | `Edit({"path":"src/Example.cs","start_line":4,"end_line":4,"text":"    return value;\n"})` | 使用一个已读的当前文件窗口，两端均包含；text 是所选旧行的精确替换，换行也是内容。可用 changes 数组提交同进同退的多项修改。宿主核对前像与权限后生成隔离候选。 |
| 跑用户场景 | `Run({"target":"repro"})` | 宿主已登记公开复现时才提供该目标。返回实际版本、操作是否启动、结果；执行证据不足时显示未知。 |
| 验当前候选 | `Check({})` | 执行当前候选已登记的正式公开检查。 |
| 交维护者评审 | `RequestReview({})` | 将当前候选及同版本通过的检查交给已有交接流程；实际 Apply 另按原权限进行。 |

解释型工单通过自然语言路由进入同一个 Task Run。模型在 legacy 使用 `submit_explanation`，在 intent-v2 使用 `SubmitExplanation`，提交答复与本次请求中实际展示过的源码阅读依据。没有可核对的复现结果时，用户答复标注「实际行为未验证」。为什么要有它？用户可以在原入口收到有来源的答复，运行结果也能保留实际证据的范围。

宿主授权且预算允许时，解释型工单也可调用已登记的 `Run` 复现目标。Agent 提交解释前仍未尝试该操作时，宿主最多提醒一次。提醒与复现回执沿用同一次任务的预算与运行身份。解释中的复现证据关联当前源码版本、运行产物和实际发送给模型的请求。为什么要有它？用户能核对解释依据，运行结果也能区分主动复现、提醒后复现和没有观察到结果。

公开历史或失败详情可用 `Details`，登记的测试可用 `ListTests` 和 `Run`（`discover_tests` 或 `tests`）；配置了可供验证的临时程序环境时可 `PrepareProbe` 后 `Run`（`probe`）。`Plan` 保存计划，`SelectFiles` 用于需要在不编辑时预先登记已授权且已观察目标的情形。它们的出现取决于宿主能力和当前任务的可见材料。普通 Edit 会自行绑定目标。为什么要有它：列测试、执行测试、创建候选以及批准应用需要不同的证据和副作用边界。

### 注册公开复现

在受信 C# 仓库 profile 中登记独立的 `public_reproduction`，两个工具界面都会公开 `Run({"target":"repro"})`。例如，以下配置让指定的 C# 可执行项目把报告写入本次专用目录。

```json
{
  "public_reproduction": {
    "kind": "dotnet_console",
    "operation": "BenchmarkDotNet dual Markdown export",
    "project_path": ".repoforge-t01/ExportProbe.csproj",
    "assembly_name": "ExportProbe",
    "arguments": ["{artifacts_dir}"],
    "measurement": "RecordOneMeasurement",
    "reports": [
      {"path": "results/ExportProbe-report-github.md", "format": "github_markdown"},
      {"path": "results/ExportProbe-report-atlassian.md", "format": "atlassian_markdown"}
    ]
  }
}
```

复现项目放在固定输入目录，该目录中的文件不进入候选编辑范围。为什么要有它：基线和候选必须执行同一份复现驱动。

宿主用当次模型请求中的版本和资源配置运行复现，`{artifacts_dir}` 由宿主绑定，模型选择复现意图。回执记录程序是否启动、报告格式以及是否找到指定的测量。正式回归仍由 `test_command` 和 `test_report` 配置。为什么要有它：复现要观察用户实际遇到的产物，正式回归要保留原有的验证范围。

原有具名 .NET 用例登记仍受支持。

```json
{
  "public_reproduction": {
    "test": "Example.PublicTests.ReportedOperation",
    "operation": "example command",
    "passing_assertions": {"callback_count": 1, "app_exit_code": 0}
  }
}
```

该 profile 的 `test_command` 必须对同一个完整测试名使用唯一的 `--filter FullyQualifiedName=…` 与 TRX。成功时可选的 `passing_assertions` 是注册用例真实检查的条件，应能由该用例证明，并标明来源。未给出执行证据时保留未知。失败时可使用有绑定的测试错误详情；编译或还原失败时报告用户操作未启动。模型只能选择注册目标，不能传任意 shell。为什么要有它：测试框架开始运行、用户操作实际执行和本次工单通过是三个不同结论。

## 验证与证据

`provider_turns` 保留内部执行请求/响应与新版公开请求/响应的独立引用。请求投影和公开调用到后台实参的转换可复核。编号、显示裁剪和简短 Diff 用于展示，候选编辑仍以正确版本的原始源码为准。离线测试和受控正常入口只能证明工具接线正确；真实模型采用率与维护工单正确交付要以独立评测结果报告。
