# RepoForge 进阶工作流

[返回项目首页](../README.md) · [配置 C# 仓库](repository-chat-pilot.md) · [服务部署](../deployment/service/README.md)

示例以仓库根目录为工作目录。完成[本地环境安装](../README.md#快速开始)后，可以在 Python 或 `repoforge-agent` 命令前加 `uv run --frozen` 来使用项目环境。

## C# 仓库的审批与任务恢复

已有 SDK-style C# 仓库也可从同一入口使用 `repoforge-agent run-request --repository-profile <配置文件>`，并沿用目标工程、模型和隔离执行选项。配置明确 SDK、项目或 solution、允许修改的源码、测试项目、测试命令／报告和预期工件。格式与完整使用流程见[真实双项目 CLI 验收](../tests/unit/test_csharp_repository_product_entry.py)及其[配置示例](../tests/unit/test_csharp_repository_backend.py)。当前支持 TRX 或明确的 JSON 断言报告，不自动替任意仓库推断构建方式。

候选和正式交付使用同一套构建／测试。`apply-patch --resume-approval` 后，`apply-patch --continue-build --allow-build` 从原检查点恢复配置，无需另写较弱的 BuildProfile。该通路已用真实 SDK 验证失败、修订、复验及恢复交付。验收中的模型与审批为测试脚本，不作为模型自主修复成绩。原工程不被修改，构建在本地工作副本内执行，并非操作系统安全沙箱。

连续任务 Agent 的 **v2 协议正在集成验证，尚非默认**。在上述显式 C# 仓库配置、本地 Ollama、隔离构建及延期审批入口上，使用 `--technical-executor task_agent --task-agent-protocol v2`。模型可以先调查，再在已授权文件范围内选择修改目标、修订当前候选和选择公开测试。技术计划不授予权限。经验通过可选的 `--task-agent-experience-config` 接入，临时探针没有合格隔离执行环境时不可运行。工具的输入、输出与启用条件见[仓库工具说明](repository-tool-catalog.md)。

v2 中断任务使用 `repoforge-agent run-request --resume-task-agent <原检查点引用> --artifact-store-root <原工件目录>`，沿用原配置、权限与累计资源，不附加新任务参数。候选接管后的 `awaiting_delivery` 仍非交付：使用输出的 `v2_delivery_checkpoint_ref`，经 `apply-patch --v2-delivery-checkpoint <引用> --v2-delivery-action prepare|apply|build` 分别准备精确审批、执行 Apply 和构建。各阶段使用返回的当前引用及适用的批准参数，不能混用 v1 恢复参数。完整调用示例见[正常 CLI 回归](../tests/unit/test_task_agent_v2_product_entry.py)。为什么要有它：恢复必须继续同一任务，交付必须绑定实际候选和批准，不能靠重新运行领取新预算或沿用旧检查。

### 从待审候选提出返修

在本地 v2 CLI 里先用 `apply-patch --v2-delivery-action prepare` 查看待审 Diff，将输出中的 `displayed_binding` 对象保存为 UTF-8 JSON。另存一份 JSON，填写 `reviewer`（本地审阅者标识）、`candidate_ref`（从预览复制）和 `reason`（具体的范围内意见）。沿用这次预览对应的工件目录和交付检查点运行：

```text
repoforge-agent apply-patch --artifact-store-root <原工件目录> --v2-delivery-checkpoint <当前交付检查点> --v2-delivery-action request-changes --v2-displayed-binding <预览绑定.json> --v2-review-feedback <返修意见.json> --confirm
```

提交意见即在原任务的权限、资源和截止时间内继续。得到新候选后，从输出的交付检查点重新预览并对该版本作决定。接受后沿用上面的 `apply` 和 `build` 路径。若续接受阻，以返回的原因和对应原件核对下一步。为什么要有它？V1 的审阅记录应可追溯，返修后的 V2 需要与其实际 Diff 和检查相符的批准。

### 源码定位和探针

**源码调查中的分页搜索。** v2 的 `source_search` 优先返回一页完整命中，每条保留源码位置、版本证据及可直接用于 `source_read` 的 `read_args`。有后续结果时，用相同查询、源码版本、根和路径范围，将返回的 `next_cursor` 作为下一次调用的 `cursor`。匹配按原路径和行号排序，观察总账继续以完整工具结果的 UTF-8 字节计量。额度紧时可以先单独搜索，再选择命中读取。混合批次按全部实际结果一起准入。为什么要有它？这样能从首屏继续查到靠后的线索，同时保留权限、预算和真实源码版本。

**按行提交候选。** v2 原生 `candidate_submit` 每项编辑只接收 `source_view_ref`、`line_range` 和 `after_text`。宿主从当前源码视图确定文件路径，再核对权限、原有行内容与源码版本。历史原文仍可按引用读取，恢复任务时沿用累计资源并核查尚未完成的操作。为什么要有它：将编辑绑定到已经读过的版本，可以防止旧行号或过期内容覆盖新的修改。

可选的完整工程探针通过仓库配置中的 `probe_runner` 接入：`kind=docker_sdk_project_v1`，指定已在本机可用的官方 SDK 镜像 digest、准确 `sdk_version`、`target_framework` 和被引用的 `.csproj` 路径。需要依赖包时指定离线 `.nupkg` 目录及其清单哈希。平台生成引用所选候选工程的探针项目，分别在受限构建和运行容器中执行，不接受模型提交工程脚本。宿主资格检查未通过时返回能力不可用，不下载镜像、不启动 Docker Desktop、不回退到宿主执行。当前只有受控边界与接入验证，实际 Docker 隔离资格仍待环境成立。它不是独立业务验收。配置字段和受控示例见[探针执行器测试](../tests/unit/test_repository_probe_runner.py)。为什么要有它：完整依赖工程的实验、模型自建探针与正式验收用途不同，未验证的执行环境不能被接口存在掩盖。

### 经验提炼与对照

经验对照可在现有经验配置中提供可选 `trial_binding_ref`，绑定已冻结协议、任务、尝试及 B／B+ 组别。宿主会在首次模型调用前保存这一关联。已结束运行可通过 `repoforge-agent export-strategy-execution --execution-record <原execution.json> --call-id <实际调用ID> --output-root <新目录>` 导出供评测核验的原生证据，预登记信息从原配置派生。缺少前置关联的历史运行只能作为诊断材料，仍保留未知成本。该命令不运行模型或评测题。为什么要有它：模型真正看到了什么、执行了什么以及比较条件是否预先固定，需要从正常入口的原件判断。

从源码检出目录可通过 `python -m scripts.extract_strategy_experience prepare|preview|execute` 消费显式登记的公开经历输入。先准备冻结集合和零模型容量预检，再按已登记条件执行一次提炼。输入示例与失败处理见[入口测试](../tests/unit/test_extract_strategy_experience.py)，数据来源、动作顺序和省略范围见[过程投影测试](../tests/unit/test_process_trajectory.py)。这不自动读取任意历史目录，也不自动启用生成的策略。为什么要有它：真实消费入口、数据使用范围和实验结果需要一起说明，不能把提炼接口存在当作学习有效。

## SWE-bench Lite 评测交接

`repoforge-agent swebench-lite` 是本地评分交接入口。准备一条官方 Lite 实例的 JSON 和含有其 `base_commit` 的本地 Git 仓库。输入可以是数据集完整的一行，也可以只给 `instance_id`、`repo`、`base_commit`、`problem_statement`。从数据集的对应分区取得实例行。`--split` 默认 `test`，也支持 `dev`。[官方 Lite 数据集](https://huggingface.co/datasets/SWE-bench/SWE-bench_Lite)

```powershell
$task = repoforge-agent swebench-lite prepare --instance instance.json --repository ./repo --output ./snapshot | ConvertFrom-Json
$candidate = repoforge-agent swebench-lite submit --snapshot ./snapshot --contract-ref $task.contract_ref --edits edits.json | ConvertFrom-Json
$handoff = repoforge-agent swebench-lite export --snapshot ./snapshot --contract-ref $task.contract_ref --candidate-ref $candidate.candidate_ref --model-name local-control --output ./prediction.jsonl | ConvertFrom-Json
```

`prepare` 从提交对象读取公开 UTF-8 文本，返回题面和 `source_root`，可直接交给求解者。工作树的脏改动、Git 历史、链接和数据行里的参考修复、验收补丁及测试标签都留在快照之外。`submit` 接收已有 `.py` 文件上的精确文本替换。例如 `edits.json` 可以是 `[{"path":"counter.py","before":"return 1","after":"return 2"}]`。连续修订时用 `--parent` 指定上一次的候选引用。模型名填写实际来源，人工提供的改动可用 `local-control`。

`export` 返回预测文件、SHA-256 和只运行该实例的 `harness_argv`。在装有官方 `swebench==5.0.2` 并可用 Docker 的评分环境中执行以下命令。如果移至另一台机器，请同步 JSONL 并更新参数中的预测文件路径。官方报告给出该实例的 `resolved` 结果。[官方评分说明](https://www.swebench.com/SWE-bench/guides/evaluation/)

```powershell
$program, $arguments = $handoff.harness_argv
& $program @arguments
```

也可以让本地模型从一份新快照开始调查、修订并导出候选。准备 `editable-files.json`（获准修改的现有生产 Python 文件相对路径列表），以及独立宿主预先登记的 `public-check.json`（当前 `instance_id`、`base_commit`、本机 Docker 的精确 `image_id`、镜像内 Python 路径 `python` 和公开检查参数列表 `argv`）。将本机 Ollama 返回的真实模型摘要写入 `$digest`。

```powershell
$task = repoforge-agent swebench-lite prepare --instance instance.json --repository ./repo --output ./solver-snapshot | ConvertFrom-Json
repoforge-agent swebench-lite solve --snapshot ./solver-snapshot --contract-ref $task.contract_ref --editable-files ./editable-files.json --public-check ./public-check.json --model qwen3:4b-instruct --model-digest $digest --max-calls 36 --wall-seconds 1800 --output ./solver-run
```

每份快照供一次模型求解。求解器从本机 Ollama 选择检索、阅读、精确编辑、语法检查等动作。提供 `--public-check` 时可在离线 Docker 容器内执行登记的公开检查，首次运行前须准备对应镜像和 `desktop-linux` 上下文。输出目录保存逐次模型请求与响应、工具事件、公开检查日志及 `outcome.json`。存在非空候选时导出 `prediction.jsonl`，另记模型是否主动完成交接。最终 `resolved` 由隔离的官方评分器判定。

在上述 `solve` 命令中追加 `--prove-repair`，允许模型在登记的离线镜像里运行自拟 Python 复现。模型通过 `Run(test=...)` 提交以断言结尾的脚本。宿主锁定首份在原版实际触发断言失败的脚本，每次有效修改后重跑，断言通过再执行原有公开回归。两类执行共用 6 次额度。为什么要有它：公开回归可能没有覆盖用户报告的行为，导入错误、提前退出和仅生成补丁也不能证明修复。

`repoforge-agent swebench-lite review --outcome ./solver-run/outcome.json` 可查看本轮交付状态。追加 `--receipt <可信独立评分目录>/receipt.json` 可核对同一预测的独立结果。行为复现通过只表示自拟用例得到满足，不能替代独立验收。

## Windows 临时目录

Windows 上的深层文件路径有时会干扰测试。可以用 `--workspace-parent` 为演示指定已有的短路径目录，或者用 `--test-temp-root` 指定 pytest 的临时目录。

```powershell
uv run --frozen python -m scripts.run_v0_1_demo --output artifacts/v0_1_short --workspace-parent C:\tmp
uv run --frozen pytest tests/unit/test_task_agent_v2_context.py -q --test-temp-root C:\tmp
```

该选项同时约束 pytest 的 `tmp_path` 和仓库测试自建的保留型工作区。它只创建所选根下的测试目录，不修改用户级 `TEMP` / `TMP`，也不能与 pytest 原生 `--basetemp` 同时使用。为什么要有它：单一显式选择能把 Windows 权限与长路径问题从产品失败中分离，同时保留需要复核的测试证据。拒绝两个竞争根可避免两类 fixture 悄然分流。

## 在本机查看检索服务

环境需要 Docker Engine / Docker Desktop 与 Compose。将 [`.env.example`](../deployment/service/.env.example) 复制为 `deployment/service/.env`，设置两个不同的随机值：`SERVICE_API_TOKEN` 和 `SERVICE_REDIS_PASSWORD`。保留已有配置，凭据不提交 Git。为什么要有它：接口和队列使用独立凭据，公开仓库只保存可共享的模板。

```powershell
docker compose --env-file deployment/service/.env -f deployment/service/compose.yaml up -d --build --scale worker=2
curl.exe http://127.0.0.1:8080/health
```

Compose 自动初始化真实仓库源码的 BM25 / Chroma 示例语料，默认运行无需模型的纯检索服务。API 文档位于 `http://127.0.0.1:8080/docs`，Prometheus 位于 `http://127.0.0.1:9095`。请求格式、认证、Agent profile 注册和停止命令见[部署指南](../deployment/service/README.md)。
