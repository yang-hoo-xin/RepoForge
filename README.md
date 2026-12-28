# RepoForge · C# 仓库修复助手

用自己的话描述故障和必须保留的行为。RepoForge 帮你定位代码、提出补丁，把改前和改后的测试结果放在一起，方便你决定是否采用。

### [⬇ 下载 Windows v0.0.1 预览版（x64 ZIP）](https://github.com/yang-hoo-xin/RepoForge/releases/download/windows-v0.0.1/RepoForge-Windows-x64-Preview16-r4.zip)

[发布说明](https://github.com/yang-hoo-xin/RepoForge/releases/tag/windows-v0.0.1) · [SHA-256 校验文件](https://github.com/yang-hoo-xin/RepoForge/releases/download/windows-v0.0.1/RepoForge-Windows-x64-Preview16-r4.zip.sha256) · [免密钥看示例](#如何试用) · [购物车实测](#一行代码修好购物车) · [公开源码](#公开源码)

Windows 10/11 x64 · .NET Framework 4.8 · 未签名 · 内部构建 Preview 16 r4

仅建议在可信项目的本地副本上试用。

## 测试通过后为何暂缓应用

**四张票应收 6 元，补丁却只收 1 元。** 用例只检查 `Price(4) > 0`，所以 1 元也能通过。在这项对照实测中，预览版 15 允许申请应用这份补丁，16 r4 暂缓应用，要求核实具体金额。

还有一种情况更容易忽略。目标写的是 6 元，用例却要求 7 元。即使用例通过，审阅页也会标出冲突，提醒你先确认预期。

![离线审阅示意。目标是 6 元，用例比较的是 7 元，RepoForge 提示暂不能采用。](docs/assets/windows-16-r4/conflict.png)

*上图是客户端自检生成的离线示意。前面的 1 元错价来自另一组实际编译和运行的测试。*

## 一行代码修好购物车

> 只有一件商品时也要能结账，原来的含税规则不能变。

循环在读完最后一件商品后又多走了一步。把 `i <= prices.Length` 改成 `i < prices.Length`，就能在数组末尾停下。

| 本地实测 | 修改前 | 修改后 |
| --- | --- | --- |
| 空购物车 | 越界中断 | 返回 0 元 |
| 一件 12.50 元的商品 | 越界中断 | 合计 12.50 元 |
| 100 元加 6% 税 | 106 元 | 仍为 106 元 |

这组测试从 **1 项通过、2 项失败** 变为 **3 项全过**，也实际验证了应用和撤回。另一次实测只保留项目的含税测试，原测试两次都通过。另加的独立用例才复现了空车和单件结账问题。大量商品和复杂折扣仍需另测。

## 如何试用

**先核对下载文件。** 下载上方 ZIP 和校验文件，放在同一目录。在该目录打开 PowerShell 运行以下命令。结果为 `True` 才继续，若为 `False` 或出现错误，请勿运行。GitHub 的 Source code 归档不含客户端。

```powershell
$zip = 'RepoForge-Windows-x64-Preview16-r4.zip'
$expected = (Get-Content -LiteralPath "$zip.sha256" -Raw).Split(' ')[0]
(Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -eq $expected
```

**先看示例，无需密钥。** 确认 Windows 10/11 x64 已有 .NET Framework 4.8，将 ZIP 完整解压到仓库外新的可写目录。双击 `RepoForge.exe`，点击 **先看示例 → 查看修改要点**，就能看见上面那行修改。这里回放已完成的检查，不访问你的仓库、不调用模型，也不重新跑测试。

**使用自己的项目时，先准备可信的 C# 仓库副本。**

1. **定位问题。** 连接自己的模型服务或本机 Ollama，选择本地项目。写下问题和需要保留的行为。先做只读快速检查，再核对准备发送的源码片段和接收方。外部服务可能收费。
2. **核对补丁。** 查看单文件差异，选择已有测试。若原测试无法复现，点击「生成复现用例」，审阅输入和断言后再运行。展开「逐项核对依据和实际断言」，检查目标是否先失败再通过、需要保留的行为是否一直通过。
3. **决定是否写入。** 可先导出 `fix.patch` 和 `review.txt`。证据充分后仍需确认「应用到本地项目」。保留原便携目录，重启后在「最近任务 → 查看并撤回」核对差异。若文件已有后续编辑，程序会停止覆盖，需人工合并。

> **使用边界**　客户端未签名，仅建议在可信仓库副本上做受控本地预览。运行测试另需匹配的 .NET SDK、测试工程和可还原的依赖。构建与测试会以当前用户权限执行代码，临时副本不能隔离恶意代码。请先审查项目、补丁和用例，勿分享运行后生成的 `data` 目录。

<details>
<summary><strong>16 r4 的验证结果与局限</strong></summary>

这版主要改进了对薄弱检查的识别。检查只比较范围或引用错误的预期时，客户端可能暂缓应用。遇到漏测，可保留原检查，指定能复现问题的现有项目用例，重新验证并核对断言。不能靠勾选跳过明确冲突、已知失败或过期结果。

| 3 个合成需求，9 份候选补丁，24 组配对运行 | 预览版 15 | 16 r4 |
| --- | ---: | ---: |
| 错误补丁获准申请应用 | 9/16 | 0/16 |
| 正确补丁直接获准申请应用 | 7/8 | 3/8 |

代价是更多正确补丁也需要补充证据。多次运行复用了同一批候选，不能推算真实仓库的误放率。另一次 20 道已知题回放中，同时通过隐藏检查和客户端验证并获准申请应用的结果仍为 **13/20**，没有提高。复杂条件、跨文件状态和歧义需求可能漏判，仍需人工审阅。

</details>

## 公开源码

下方为公开仓库的开发与命令行使用说明。Windows 客户端单独构建，此处的公开源码不包含本次桌面构建所需的完整代码。

<div align="center">
  <img src="docs/assets/repoforge-mark.svg" alt="RepoForge" width="840">
  <p><strong>面向代码仓库维护的 Coding Agent 平台</strong></p>
  <p>Investigate a failing test, review the patch, and verify the build.</p>
  <p>
    <a href="https://github.com/yang-hoo-xin/RepoForge/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/yang-hoo-xin/RepoForge/actions/workflows/ci.yml/badge.svg?branch=main"></a>
    <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square">
    <img alt="C# and .NET" src="https://img.shields.io/badge/C%23-.NET-512BD4?style=flat-square">
    <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-1C3C3C?style=flat-square">
    <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?style=flat-square">
    <img alt="Redis" src="https://img.shields.io/badge/Redis-DC382D?style=flat-square">
  </p>
  <p>
    <a href="#修复案例">修复案例</a> ·
    <a href="#快速开始">本地演示</a> ·
    <a href="docs/repository-chat-pilot.md">接入自己的仓库</a> ·
    <a href="#核心模块与工程取舍">工程取舍</a> ·
    <a href="deployment/service/README.md">服务部署</a>
  </p>
</div>

RepoForge 帮助 C#/.NET 仓库维护者从一条故障描述走到一份可审阅的补丁。Agent 定位相关源码，在隔离副本中修改代码，根据编译和测试反馈返修。维护者可以在同一会话里查看 **代码差异、修复前后的行为和仍未通过的检查**，再决定是否接受这一版。

## 修复案例

### Serilog · 从两次编译错误到通过验收

[原始需求](https://github.com/serilog/serilog/issues/1562)来自结构化日志。普通字典能按键值输出，自定义字典却可能被当成一串元素。开发者可以通过 `Destructure.AsDictionary<T>()` 指定哪些类型应当按字典处理。

在这道历史开发用例中，Agent 根据公开测试反馈修改了 **3 个生产文件**，自行纠正 **2 次编译错误**。同一版候选通过 **739/739 项公开检查**和 **739/739 项独立验收**，随后在隔离目录中构建并核验了 `Serilog.dll`。

[查看修订与交付记录](https://github.com/yang-hoo-xin/RepoForge/issues/25#issuecomment-6680496840) · [查看上游功能变更](https://github.com/serilog/serilog/pull/1906)

### BenchmarkDotNet · 退出码为零，为什么少了一份报告？

[维护者希望一次导出两种 Markdown 格式](https://github.com/dotnet/BenchmarkDotNet/issues/2394)。故障版和修复版都正常退出，只看退出码就会放过错误。RepoForge 用同一条复现命令执行两个版本，逐份核对文件名、格式和测量行。

| 验收项 | 故障版本 | 已知修复候选 |
| --- | --- | --- |
| 进程退出码 | 0 | 0 |
| 实际产出 | 仅 Atlassian | GitHub 和 Atlassian |
| 独立行为检查 | 1/2 通过 | **2/2 通过** |

这次工程验证用脚本控制模型决策，实际编译并运行了两个版本。[复现工程](tests/fixtures/t01_public_reproduction/) · [验收报告](https://github.com/yang-hoo-xin/RepoForge/issues/32#issuecomment-7124510262)

## 快速开始

### 跑一次完整修复

准备 Git、Python 3.10+、[uv](https://docs.astral.sh/uv/)、[ripgrep](https://github.com/BurntSushi/ripgrep) 和 [.NET 8 SDK](https://dotnet.microsoft.com/download/dotnet/8.0)。演示内置了模型回复和审批决策，无需模型密钥。

```powershell
git clone https://github.com/yang-hoo-xin/RepoForge.git
cd RepoForge
uv sync --frozen --extra dev
uv run --frozen python -m scripts.run_v0_1_demo --output artifacts/v0_1_demo
```

[示例方法](tests/unit/test_csharp_repository_product_entry.py) `Arithmetic.Double` 应返回输入的两倍。第一版补丁写成了加一，行为测试会失败。修订为乘二后，系统重新编译、测试，并通过原审批流程完成隔离构建。

查看 `artifacts/v0_1_demo/result.json`。成功时 `status` 为 `passed`，两条执行路径的结果保存在 `integration-results/`。再次运行时换一个新的输出目录，便于保留每次的报告。[演示源码](scripts/run_v0_1_demo.py) · [Windows 短路径配置](docs/advanced-workflows.md#windows-临时目录)

### 接入自己的仓库

[仓库会话指南](docs/repository-chat-pilot.md)以本机受信任的 SDK-style C# 工程为例，配置项目、测试、允许编辑的文件和预期产物。交互模式使用本地 Ollama、Node.js 24 和 DSH。可以先只读定位源码，再为需要复现的任务开放构建权限。构建会执行项目及依赖里的脚本，所以请先用受信任的项目试用。

### 从待审候选提出返修

在原会话发送 `/repo --review` 查看补丁和检查结果。如果这版补丁有可核实的公开行为测试失败，可以用 `/repo --revise <修复任务编号> -- <具体意见>` 从该版本继续。新补丁保留相对原始源码的完整差异，便于重新审阅。[审阅与返修](docs/repository-chat-pilot.md#在同一会话审阅补丁) · [命令行与任务恢复](docs/advanced-workflows.md)

## 核心模块与工程取舍

```mermaid
flowchart LR
    A[开发者工单] --> B[检索源码与复现]
    B --> C[生成隔离补丁]
    C --> D{编译与公开测试}
    D -->|失败反馈| C
    D -->|通过| E[审阅差异与验收结果]
    E -->|提出返修| C
    E -->|批准当前版本| F[应用与构建复验]
```

| 工程问题 | 设计选择与验证 |
| --- | --- |
| 已知文件名，为什么还找不到实现？ | 只查文件正文容易漏掉文件名。开启文件名导航后，Agent 先在当前快照中定位同名文件，再读取对应版本的代码。文档检索支持 BM25、向量检索与重排。[检索设计](docs/RETRIEVAL_ARCHITECTURE_DECISIONS.md) |
| 工具菜单越短越好吗？ | 在 14 个工具决策场景里，同一本地 4B 模型直接看到获准工具时，首次动作选对 **12/14（85.7%）**，按需加载时为 **4/14（28.6%）**。因此默认直接展示获准工具。[分场景对照](docs/repository-tool-catalog.md#六个维护场景中的工具评测) |
| 长任务怎样控制上下文？ | 将目标、源码版本和检查结果与历史对话分开保存，用引用复用重复内容，按需回读原文。在一份离线样本中，请求体从 61,195 字节降至 21,561 字节，**减少 64.8%**，还原后逐字段一致。[回放记录](https://github.com/yang-hoo-xin/RepoForge/blob/0e688f9cdfd25f155bcb74d14da535d4482978c8/docs/PROJECT_STATE.md#L83) |
| 失败后如何继续？ | LangGraph 编排调查、修复、验证与审批。Trace 关联工具调用、诊断和候选版本，检查点保存已完成操作和剩余预算。恢复时先核对原任务和版本。[任务恢复测试](tests/unit/test_task_agent_v2_recovery.py) |
| 后台进程退出怎么办？ | FastAPI 接收任务，Redis 记录队列和租约，独立 Worker 接管可重试任务。Prometheus 跟踪排队、重试与超时。Redis 中断、Worker 接管和短预算超时等 **11 项联调检查通过**。[服务实测](docs/PUBLIC_RESULTS.md#31-服务化与负载) |

## 进一步使用

- [部署 HTTP 服务](deployment/service/README.md) · [异步检索压测](scripts/service_load/README.md) · [MCP 工具](src/mcp_server/)
- [架构说明](docs/ARCHITECTURE_OVERVIEW.md) · [执行与授权边界](docs/ACTIVE_PRODUCT_CONTRACT.md) · [评测方法](docs/EVALUATION_DRIVEN_DEVELOPMENT.md)
- [SWE-bench Lite 评测交接与进阶工作流](docs/advanced-workflows.md) · [版本说明](docs/releases/v0.1.0.md) · [MIT 许可证](LICENSE)
