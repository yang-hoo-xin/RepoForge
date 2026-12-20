# RepoForge 仓库与运维连接器

在本地 Ollama、Task Agent v2 的 worker 配置中选择 `tool_surface: "intent-v2"` 及 `tool_menu_mode: "full"` 或 `"on_demand"`，然后增加 `external_tools_ref`，取值为宿主登记 JSON 的绝对 `path` 及文件原字节的 `sha256`。宿主核对登记中的仓库路径与本次打开的仓库。登记文件放在目标源码树外。为什么要有它？凭据、地址、数据与权限由维护者设置，业务源码中的内容不能改变连接器的执行对象。

最小登记示例（路径及哈希替换为本机实际值）：

```json
{
  "schema": "repository-external-tools.v1",
  "repository_root": "D:/work/example",
  "approved_for_local_model": true,
  "allowed_tools": ["GetCommitHistory", "BlameLines", "ReadRunbook"],
  "git": {"commit": "<40位Git提交>"},
  "runbooks": {"queue-recovery": {"ref": {"path": "D:/operations/queue.md", "sha256": "<文件SHA256>"}}}
}
```

| 操作 | 宿主登记与实际 I/O |
| --- | --- |
| SearchIssues、ReadIssue、ReadPullRequest、ReadPRDiff、ReadReviewComments、GetCIStatus、GetDeploymentHistory | `github.repository` 为 `owner/repo`；可指定 `api`、`graphql_api`、`token_env` 和固定 `commit`。前四类工单与变更记录调用 GitHub REST，带解决状态的审阅线程走 GraphQL。PR 差异核对用户选择的原 head，CI 状态按登记 commit 读取；工单搜索在当前分页内查标题和正文。GraphQL 与 REST 使用同一主机。 |
| ReadCILog、ReadCIArtifact | `ci_logs`、`ci_artifacts` 是工件 ID→`{run_id,job_id,commit,ref:{path,sha256}}` 的映射。读取从 CI 导出的 UTF-8 文本、TRX/XML 或覆盖率报告，逐次核对文件哈希，分页显示；日志从首个错误附近展示。这两个接口读取已登记的本地导出文件。 |
| GetCommitHistory、BlameLines | `git.commit` 绑定提交。历史查询可选仓内文件、目录，或省略路径查看整个仓库。可选 `symbol` 按 Git `-G` 查找增删行中完整出现该 ASCII 标识符的提交，结果是文本匹配。逐行归责需要文件及起始行。 |
| ListAlerts、QueryMetrics | `monitoring` 登记 `url,service_label,service`，可附 `token_env`；`queries` 将指标名映射到维护者审核过的 PromQL，`public_labels` 指定可返回的标签。使用 Prometheus 的 `/api/v1/alerts` 和 `/api/v1/query_range`。 |
| QueryLogs | `logs` 可用 `{ref,service,public_fields}` 读取选定 JSONL 导出文件（每行含 `timestamp,service`），或用 `{url,service_label,service,token_env}` 接 Loki 的 `/loki/api/v1/query_range`。后者固定服务标签，限制查询间隔在 24 小时内，正文仅来自该登记服务。 |
| GetDistributedTrace | `tracing.url` 为 Jaeger Query HTTP 端点，`services` 指明允许显示的服务，`token_env` 可选。按 Trace ID 读取，过滤服务后返回操作、父子引用、开始时间和耗时。 |
| ReadRunbook、LookupServiceOwner | `runbooks` 将手册 ID 映射到 `{ref}`；`service_catalog.ref` 指向以服务名索引的 JSON。手册按页读取；服务目录只返回 `owner,dependencies,contact_route`。 |
| QueryReadOnlyDataset | `datasets` 将数据集名称映射到 `{path,table,columns,order_by,filter_column}`。SQLite 以只读 URI 打开，SQL 由宿主生成，模型只能选择数据集、分页、等值过滤。 |
| OpenDraftPR、PostIssueUpdate、CreateIncident、AttachIncidentEvidence | 写入使用 GitHub REST；创建事件以该仓库的 Issue 表示，并绑定标签与负责人。写入需要登记 `reviewers`、GitHub 凭据环境变量和被批准的操作文件，下文说明身份与重放边界。 |

维护者负责确认提供给本地模型的数据范围，尤其是 issue 正文、评论和运维日志。HTTPS 端点可以使用宿主的凭据环境变量，仅回环地址允许 HTTP。为什么要有它？连接器返回内容可能包含业务数据，凭据应停留在服务端。

### 外部写入的权限

登记的 `approvals` 将受控 ID 映射到宿主控制的绝对文件路径。批准文件使用 UTF-8 JSON，包含：

- `schema: "repository-external-approval.v1"`、`decision: "approve"`、`approval_id`、`tool`、`reviewer`、`repository`、本次 `task_id`、`candidate_ref` 与确切 `payload`。为什么要有它？模型仅可选择符合当前任务、当前候选及登记人身份的授权 ID。
- 工单回复和附加证据须指定数值 `issue`。附加证据另需 `evidence_ref`，其真实哈希应在已批准的正文中。创建事件的 payload 包含 `title,body,labels,assignees`。为什么要有它？把准确内容和目的地纳入授权才能核对外部可见的实际操作。
- 草稿 PR 对应已发布的待审分支，payload 包含 `title,body,base,head,draft:true`；额外指定 `candidate_source_id,base_sha,head_sha`。后端核对本地基线 Git 对象、登记 commit、远端 base/head、两提交间变更范围及每个修改文件的目标 Git blob。为什么要有它？创建草稿请求使用的是维护者已经审阅的变更和分支。

发送前会在同一批准目录独占写入消费记录。传输中断时返回结果未明，运维人员应先检查外部工单或 PR。为什么要有它？重复调用可能再次向团队发布同一条内容。

登记的 22 种能力由各后端提供，模型每轮只取得当前可用的条目。完整后端覆盖、当轮实际菜单、实际调用和线上接通情况应分别统计。定向验证使用真实临时 Git 仓库、SQLite 数据库、本地证据文件、受控 HTTP 端点响应；端到端测试使用替代模型在 Task Run 中真实读取已登记手册并检查回执。[连接器测试](../tests/unit/test_repository_external_tools.py) · [Task Run 正常入口](../tests/integration/test_repository_external_tool_entry.py)
