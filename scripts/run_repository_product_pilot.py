"""Bind and run a registered repository product pilot using existing owners.

No solver actions, repair hints or acceptance answers are selected here.
为什么要有它：产品对照需要同一公开任务与真实交付，控制脚本不能成为外层解题器。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

import yaml

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dsh_run_request import (
    OpenTaskRun,
    TaskRunCompleted,
    TaskRunSuspended,
    _configuration_arguments,
    _task_run_projection,
    evidence_locator,
    execute_task_run,
    validate_external_settings_credentials,
)
from scripts.run_benchmark_arm import codex_argv, codex_events, execute
from src.libs.llm import validate_loopback_http_base_url
from src.mod_agent.domain.csharp_repository_backend import (
    _IGNORED,
    CSharpRepositoryProfile,
    _relative,
    _snapshot,
)
from src.mod_agent.domain.full_project_compilation import _ref, _save
from src.mod_agent.evaluation.native_backend_admission import require_native_backend_admission
from src.mod_agent.evaluation.strategy_trial_preparation import verify_strategy_trials
from src.mod_agent.evaluation.trial_comparison_identity import platform_identity
from src.mod_agent.model_admission import read_ollama_model_identity
from src.mod_agent.model_qualification import canonical_hash, read_bound_json
from src.mod_agent.platform_execution_snapshot import FrozenExecution, prepare_snapshot
from src.mod_agent.task_agent_v2_state import _no_links

REPO = Path(__file__).resolve().parents[1]
MODEL = "qwen3-coder:30b"
DIGEST = "06c1097efce0431c2045fe7b2e5108366e43bee1b4603a7aded8f21689e90bca"
ORDER = ("Codex_local", "RepoForge_B")
NATIVE_ARM = "Codex_reference"
_NATIVE_CONFLICT_ENV = frozenset({
    "openai_api_key", "codex_api_key", "dashscope_api_key", "openai_base_url", "dashscope_base_url",
    "openai_api_base", "dashscope_api_base", "repoforge_openai_base_url",
})

# Scope: bootstrap one frozen Task Run child before importing any snapshot-owned module.
# 为什么要有它：未验证的snapshot源码不能获得执行权，Task Run seam必须保留原fresh-process身份约束。
FROZEN_CHILD_BOOTSTRAP = """
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
manifest = Path(sys.argv[2])
raw = manifest.read_bytes()
if hashlib.sha256(raw).hexdigest() != sys.argv[3]:
    raise ValueError("FROZEN_EXECUTION_MANIFEST_CHANGED")
document = json.loads(raw)
if root != Path(document["snapshot_root"]).resolve() or manifest.resolve().parent != root:
    raise ValueError("FROZEN_EXECUTION_BOOTSTRAP_OUTSIDE_SNAPSHOT")
for name, expected in document["files"].items():
    target = root / name
    if not target.resolve().is_relative_to(root) or target.is_symlink():
        raise ValueError("FROZEN_EXECUTION_SNAPSHOT_PATH_ESCAPE")
    if hashlib.sha256(target.read_bytes()).hexdigest() != expected["sha256"]:
        raise ValueError("FROZEN_EXECUTION_SOURCE_CHANGED: " + name)
sys.path.insert(0, str(root))
"""

TASK_RUN_CHILD_CODE = FROZEN_CHILD_BOOTSTRAP + """
from scripts.run_repository_product_pilot import run_task_run_snapshot
raise SystemExit(run_task_run_snapshot({"path": sys.argv[2], "sha256": sys.argv[3]}))
"""

DELIVERY_CHILD_CODE = FROZEN_CHILD_BOOTSTRAP + """
from scripts.run_repository_product_pilot import run_delivery_snapshot
raise SystemExit(run_delivery_snapshot({"path": sys.argv[2], "sha256": sys.argv[3]},
    {"path": sys.argv[4], "sha256": sys.argv[5]}))
"""


def frozen_task_run_command(platform_ref):
    root = Path(platform_ref["path"]).resolve().parent
    return [sys.executable, "-I", "-B", "-c", TASK_RUN_CHILD_CODE,
        str(root), platform_ref["path"], platform_ref["sha256"]]


def run_task_run_snapshot(platform_ref):
    """Invoke the shared Task Run seam from its frozen platform snapshot.

    Scope: Task Agent product arms whose original business argv is one registered run-request.
    为什么要有它：pilot必须保留冻结源码身份，同时不能继续成为第二个Task Run生命周期实现。
    """
    frozen = FrozenExecution(platform_ref)
    frozen.verify_files()
    business = frozen.document.get("business_argv")
    if (not isinstance(business, list) or business[:1] != ["run-request"]
            or business.count("--") != 1):
        raise ValueError("PILOT_TASK_RUN_BUSINESS_COMMAND_INVALID")
    separator = business.index("--")
    if len(business[separator + 1:]) != 1:
        raise ValueError("PILOT_TASK_RUN_INTENT_INVALID")
    arguments, intent = business[1:separator], business[separator + 1]
    matches = []
    for external in frozen.document.get("external_refs", []):
        if external.get("role") != "bound_input":
            continue
        reference = {key: external[key] for key in ("path", "sha256")}
        try:
            document = read_bound_json(reference)
        except (OSError, ValueError, TypeError):
            continue
        if isinstance(document, dict) and document.get("arguments") == arguments:
            matches.append(reference)
    if len(matches) != 1:
        raise ValueError("PILOT_TASK_RUN_CONFIGURATION_MISSING_OR_AMBIGUOUS")
    execution = execute_task_run(OpenTaskRun(execution_config_ref=matches[0], intent=intent))
    print(json.dumps(_task_run_projection(execution), ensure_ascii=False))
    # 为什么要有它：统一接口已完成的blocked/unknown结果也需传回父进程，传输完成不等于业务成功。
    return 0 if isinstance(execution, (TaskRunSuspended, TaskRunCompleted)) else 2


def _task_run_process_result(process, plan):
    """Validate the frozen child's reference-only Task Run result.

    Scope: normally returned Task Agent protocol results, including blocked outcomes.
    为什么要有它：pilot只能聚合与冻结execution config同一run/request的权威引用，不能信任子进程自报身份。
    """
    reference = process.get("stdout_ref")
    if not isinstance(reference, dict):
        raise ValueError("PILOT_TASK_RUN_STDOUT_REQUIRED")
    _verify(reference)
    try:
        value = json.loads(Path(reference["path"]).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError("PILOT_TASK_RUN_RESULT_INVALID") from error
    required = {"run_ref", "run_id", "request_id", "status"}
    if (not isinstance(value, dict) or not required <= set(value)
            or value["run_ref"] != plan["execution_config_ref"]
            or value["run_id"] != plan["run_id"]):
        raise ValueError("PILOT_TASK_RUN_RESULT_IDENTITY_CHANGED")
    _, options = _configuration_arguments(plan["execution_config_ref"]["path"])
    if value["request_id"] != options.get("--request-id"):
        raise ValueError("PILOT_TASK_RUN_RESULT_IDENTITY_CHANGED")
    for key in (("resume_ref", "progress_receipt_ref") if value["status"] == "suspended"
            else ("run_outcome_ref", "evidence_bundle_ref")):
        _verify(value.get(key))
    return value


def source_snapshot(root):
    return {row["path"]: row["sha256"] for row in _snapshot(root)}


def local_codex_command(executable, workspace, last_message, deny_roots, dotnet, allowed_edit_paths, *,
        native=False, dependency_root=None, received_markers=(), shell_runtime_root=None):
    command = codex_argv(executable, workspace, last_message, deny_roots)
    command[command.index("--model") + 1] = MODEL
    index = command.index('model_reasoning_effort="medium"')
    del command[index - 1:index + 1]
    # 为什么要有它：工具只能查看本臂公开材料，独立验收与其他臂不能成为解题上下文。
    filesystem = {":root": "read", ":workspace_roots": "read", "C:/tmp": "deny",
                  Path(workspace).resolve().as_posix(): "write",
                  Path(dotnet).resolve().parent.as_posix(): "read"}
    if native:
        # 为什么要有它：原生参考只读取本任务公开材料与运行依赖，不能沿用旧参考臂的系统根目录可读策略。
        filesystem.update({":root": "deny", ":minimal": "read", ":tmpdir": "write", ":slash_tmp": "deny",
            Path(workspace).resolve().as_posix(): "read"})
        # 为什么要有它：MXC将:tmpdir解析为子进程TEMP；该进程和shell均绑定任务temp，原宿主temp仍明确拒绝。
        for name in ("TEMP", "TMP"):
            if os.environ.get(name):
                filesystem[Path(os.environ[name]).resolve().as_posix()] = "deny"
        for output in (".build", ".checks"):
            filesystem[(Path(workspace) / output).resolve().as_posix()] = "write"
        filesystem[(Path(workspace) / ".build/temp").resolve().as_posix()] = "write"
        if dependency_root is not None:
            filesystem[Path(dependency_root).resolve().as_posix()] = "read"
        if shell_runtime_root is not None:
            filesystem[Path(shell_runtime_root).resolve().as_posix()] = {
                ".": "read", "profile.ps1": "deny", "Microsoft.PowerShell_profile.ps1": "deny"}
    filesystem.update({Path(path).resolve().as_posix(): "deny" for path in deny_roots})
    source = Path(workspace) / "source"
    filesystem[source.resolve().as_posix()] = "read"
    for relative in allowed_edit_paths:
        _relative(relative)
        parts = Path(relative).parts
        if Path(relative).is_absolute() or len(parts) < 3 or any(part in {".", ".."} for part in parts):
            raise ValueError("EXACT_ALLOWED_SOURCE_PATH_REQUIRED")
        group = source.joinpath(*parts[:2]).resolve().as_posix()
        filesystem.setdefault(group, {".": "read"})[Path(*parts[2:]).as_posix()] = "write"
    filesystem[(Path(workspace) / "materials").resolve().as_posix()] = "read"
    if native:
        # 为什么要有它：预期文件只读仍可被可写父目录整体搬走；诊断树默认只读，仅精确received输出可写。
        protected = {".": "read"}
        diagnostic_root = Path(workspace) / ".build/diagnostics"
        for expected in diagnostic_root.rglob("*.verified.*"):
            relative = expected.relative_to(diagnostic_root)
            for parent in relative.parents:
                if str(parent) != ".":
                    protected[parent.as_posix()] = "read"
            for marker in received_markers:
                protected[relative.with_name(expected.name.replace(".verified.", marker)).as_posix()] = "write"
        filesystem[diagnostic_root.resolve().as_posix()] = protected
    # Test files are read-only; generated build outputs remain writable.
    # 为什么要有它：公开测试允许执行，不允许改写测试答案；编译输出不是业务源码授权。
    for relative in ("test", "src"):
        for project in (source / relative).glob("*"):
            if project.is_dir():
                for output in ("bin", "obj", "TestResults"):
                    if native:
                        filesystem.setdefault(project.resolve().as_posix(), {".": "read"})[output] = "write"
                    else:
                        filesystem[(project / output).resolve().as_posix()] = "write"
    for project in source.rglob("*.csproj"):
        if native:
            # 为什么要有它：项目文件继承source只读；仅覆盖冲突的显式编辑项，避免重复绝对路径突破Windows命令长度。
            if project.relative_to(source).as_posix() in allowed_edit_paths:
                filesystem.setdefault(project.parent.resolve().as_posix(), {".": "read"})[project.name] = "read"
        else:
            filesystem[project.resolve().as_posix()] = "read"
    def string(value):
        if native and "'" not in value and all(ord(character) >= 32 and ord(character) != 127 for character in value):
            return "'" + value + "'"
        return json.dumps(value)
    def toml(value):
        if isinstance(value, dict):
            return "{" + ",".join(string(k) + "=" + toml(v) for k, v in value.items()) + "}"
        return string(value)
    table = toml(filesystem)
    index = next(i for i, value in enumerate(command) if value.startswith("permissions.benchmark.filesystem="))
    command[index] = "permissions.benchmark.filesystem=" + table
    command[-1:-1] = ["--oss", "--local-provider", "ollama", "--disable", "unbounded_connection_retries"]
    if not native and len(subprocess.list2cmdline(command)) >= 32767:
        raise ValueError("EXACT_PERMISSION_COMMAND_EXCEEDS_WINDOWS_LIMIT")
    return command


def native_reference_profile(config):
    """Bind the already observed ChatGPT route without reading authentication data.

    为什么要有它：原生参考是独立产品配置，不能把账号元数据当真实生成，也不能借此改写旧配对。
    """
    if config.get("mode") != "native_reference":
        if "native_reference_profile_ref" in config or "codex_model_availability_ref" in config:
            raise ValueError("NATIVE_PROFILE_REQUIRES_NATIVE_REFERENCE_MODE")
        return None
    if any(key in config for key in ("external_profile_ref", "settings_ref", "experience_config_ref", "task_agent_semantic_state")):
        raise ValueError("NATIVE_REFERENCE_PRODUCT_CONFIGURATION_CONFLICT")
    if any(str(key).casefold() in _NATIVE_CONFLICT_ENV for key in config.get("environment", {})):
        raise ValueError("PILOT_CREDENTIAL_VALUE_MUST_NOT_BE_FROZEN")
    profile = read_bound_json(config["native_reference_profile_ref"])
    if (set(profile) != {"schema_version", "model", "reasoning_effort", "authentication", "codex_home"}
            or profile.get("schema_version") != "codex_native_reference_profile_v1"
            or profile.get("model") != "gpt-5.6-sol" or profile.get("reasoning_effort") != "high"
            or profile.get("authentication") != "chatgpt"
            or not isinstance(profile.get("codex_home"), str) or not Path(profile["codex_home"]).is_absolute()):
        raise ValueError("NATIVE_REFERENCE_PROFILE_INVALID")
    current_home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex").resolve()
    if Path(profile["codex_home"]).resolve() != current_home:
        raise ValueError("NATIVE_REFERENCE_MUST_REUSE_CURRENT_CODEX_HOME")
    if any(str(key).casefold() == "codex_home" for key in config.get("environment", {})):
        raise ValueError("NATIVE_REFERENCE_HOME_OVERRIDE_DENIED")
    availability = read_bound_json(config["codex_model_availability_ref"])
    rows = [row for row in availability.get("models", []) if row.get("model") == profile["model"]]
    if (availability.get("status") != "listed" or availability.get("binary_ref") != config["codex_executable_ref"]
            or availability.get("model_generations") != 0 or availability.get("threads_created") != 0
            or len(rows) != 1 or rows[0].get("hidden") is not False
            or profile["reasoning_effort"] not in {row.get("reasoningEffort") for row in rows[0].get("supportedReasoningEfforts", [])}):
        raise ValueError("NATIVE_REFERENCE_MODEL_AVAILABILITY_INVALID")
    return profile


def native_user_configuration(reference, native_profile):
    """Inspect only the registered configuration; persist hashes and selected public settings.

    为什么要有它：加载命名权限层也会加载用户层，必须固定实际输入并拒绝未登记的提示或提供方覆盖，不能复制配置正文或凭据。
    """
    if not isinstance(reference, dict):
        raise ValueError("NATIVE_REFERENCE_USER_CONFIG_REQUIRED")
    _verify(reference)
    if Path(reference["path"]).resolve() != Path(native_profile["codex_home"]).resolve() / "config.toml":
        raise ValueError("NATIVE_REFERENCE_USER_CONFIG_LOCATION_INVALID")
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    data = tomllib.loads(Path(reference["path"]).read_text(encoding="utf-8"))
    allowed = {"desktop", "features", "marketplaces", "mcp_servers", "memories", "model",
        "model_auto_compact_token_limit", "model_context_window", "model_reasoning_effort", "notify",
        "personality", "plugins", "projects", "service_tier", "shell_environment_policy", "windows"}
    if set(data) - allowed:
        raise ValueError("NATIVE_REFERENCE_UNREGISTERED_USER_CONFIG_OVERRIDE")
    servers = data.get("mcp_servers", {})
    shell = data.get("shell_environment_policy", {})
    if (not isinstance(servers, dict) or set(servers) - {"openaiDeveloperDocs", "node_repl"}
            or not isinstance(shell, dict) or set(shell) - {"set"}
            or not isinstance(shell.get("set", {}), dict)
            or set(shell.get("set", {})) - {"NODE_REPL_TRUSTED_BROWSER_CLIENT_SHA256S"}):
        raise ValueError("NATIVE_REFERENCE_UNREGISTERED_USER_CONFIG_OVERRIDE")
    return {"user_config_ref": reference, "configuration_body_recorded": False,
        "retained_settings": {key: data[key] for key in ("model_context_window", "model_auto_compact_token_limit",
            "personality", "service_tier") if key in data},
        "disabled_mcp_servers": ["openaiDeveloperDocs", "node_repl"], "notify_disabled": True,
        "scope": "whole native configuration; retained context, compaction, personality and service tier are configuration differences"}


def native_reference_environment(environment, profile, *, workspace):
    # 为什么要有它：API变量只从本次子进程副本删除，既有ChatGPT凭据位置与用户全局设置保持不变。
    result = {key: value for key, value in environment.items() if str(key).casefold() not in _NATIVE_CONFLICT_ENV}
    result = {key: value for key, value in result.items() if str(key).casefold() not in {"codex_home", "temp", "tmp"}}
    result["CODEX_HOME"] = profile["codex_home"]
    result["TEMP"] = result["TMP"] = str(Path(workspace).resolve() / ".build/temp")
    return result


def native_denied_roots(config, profile, root, qualification):
    return [REPO, Path.home() / ".codex", Path(profile["codex_home"]), Path.home() / ".ssh", Path.home() / ".aws", root,
        Path(config["qualification_ref"]["path"]).parent, Path(qualification["evaluator_ref"]["path"]).parent]


def native_codex_command(executable, workspace, last_message, deny_roots, repository_profile, native_profile, *,
        native_user_config_ref=None, native_shell_ref=None, enforce_command_limit=True):
    native_user_configuration(native_user_config_ref, native_profile)
    if not isinstance(native_shell_ref, dict):
        raise ValueError("NATIVE_REFERENCE_SHELL_IDENTITY_REQUIRED")
    _verify(native_shell_ref)
    if Path(native_shell_ref["path"]).name.casefold() != "pwsh.exe":
        raise ValueError("NATIVE_REFERENCE_SHELL_IDENTITY_INVALID")
    dependency_root = repository_profile.get("probe_runner", {}).get("offline_packages")
    if dependency_root is not None:
        from src.mod_agent.domain.repository_probe_runner import offline_package_manifest
        # 为什么要有它：只读包目录也是模型可见输入，须复用已登记manifest并拒绝夹带目录外文件或非包材料。
        package_root = Path(dependency_root["path"])
        package_rows = offline_package_manifest(package_root)
        if canonical_hash(package_rows) != dependency_root["manifest_sha256"]:
            raise ValueError("NATIVE_REFERENCE_DEPENDENCIES_CHANGED")
        for path in package_root.rglob("*"):
            _no_links(path)
            if path.is_file() and path.suffix != ".nupkg":
                raise ValueError("NATIVE_REFERENCE_NON_PACKAGE_MATERIAL_DENIED")
    command = local_codex_command(executable, workspace, last_message, deny_roots,
        repository_profile["dotnet_ref"]["path"], repository_profile["allowed_edit_paths"], native=True,
        dependency_root=dependency_root["path"] if dependency_root is not None else None,
        received_markers=repository_profile.get("diagnostics", {}).get("received_markers", ()),
        shell_runtime_root=Path(native_shell_ref["path"]).parent)
    command[command.index("--model") + 1] = native_profile["model"]
    command[command.index('windows.sandbox="elevated"')] = 'windows.sandbox="mxc"'
    command.remove("--oss")
    command.remove("--ignore-user-config")
    index = command.index("--local-provider")
    del command[index:index + 2]
    command[-1:-1] = ["--ephemeral", "-c", 'model_provider="openai"',
        "-c", 'forced_login_method="chatgpt"', "-c", 'model_reasoning_effort="high"',
        "-c", "mcp_servers.openaiDeveloperDocs.enabled=false",
        "-c", "mcp_servers.node_repl.enabled=false", "-c", "notify=[]"]
    # 为什么要有它：shell只继承核心系统变量；构建缓存和诊断输出须显式指向本任务可写目录，不能回写用户缓存。
    build = Path(workspace) / ".build"
    shell_environment = {"DOTNET_ROOT": str(Path(repository_profile["dotnet_ref"]["path"]).parent),
        "DOTNET_CLI_HOME": str(build / "dotnet-home"), "DOTNET_NOLOGO": "1",
        "DOTNET_CLI_TELEMETRY_OPTOUT": "1", "DOTNET_SKIP_FIRST_TIME_EXPERIENCE": "1",
        "NUGET_PACKAGES": str(build / "packages"), "NUGET_HTTP_CACHE_PATH": str(build / "http-cache"),
        "NUGET_SCRATCH": str(build / "nuget-scratch"), "NUGET_PLUGINS_CACHE_PATH": str(build / "plugins-cache"),
        "TEMP": str(build / "temp"), "TMP": str(build / "temp"), "DOTNET_CLI_UI_LANGUAGE": "en-US",
        "REPOFORGE_DIAGNOSTIC_ROOT": str(build / "diagnostics"),
        "REPOFORGE_EXPECTATION_ROOT": str(Path(workspace) / "source" / repository_profile.get("diagnostics", {}).get("expectation_root", "test"))}
    table = "{" + ",".join(json.dumps(key) + "=" + json.dumps(value) for key, value in shell_environment.items()) + "}"
    command[-1:-1] = ["-c", "shell_environment_policy.set=" + table]
    if enforce_command_limit and len(subprocess.list2cmdline(command)) >= 32767:
        raise ValueError("EXACT_PERMISSION_COMMAND_EXCEEDS_WINDOWS_LIMIT")
    return command


def native_permission_profile(command, native_profile, *, create=False, reference=None):
    """Move the same permission table into the supported explicitly selected named profile.

    为什么要有它：Windows命令长度不能迫使放宽权限；独立命名文件只保存本任务权限，不改默认配置或登录凭据。
    """
    index = next(i for i, value in enumerate(command) if value.startswith("permissions.benchmark.filesystem="))
    document = command[index] + "\n"
    name = "repoforge-native-" + hashlib.sha256(document.encode("utf-8")).hexdigest()[:20]
    path = Path(native_profile["codex_home"]).resolve() / (name + ".config.toml")
    if create:
        _no_links(path.parent)
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(document)
        reference = _ref(path)
    if not isinstance(reference, dict) or Path(reference.get("path", "")).resolve() != path:
        raise ValueError("NATIVE_REFERENCE_PERMISSION_PROFILE_CHANGED")
    _verify(reference)
    if path.read_text(encoding="utf-8") != document:
        raise ValueError("NATIVE_REFERENCE_PERMISSION_PROFILE_CHANGED")
    result = list(command)
    if result[index - 1] != "-c":
        raise ValueError("NATIVE_REFERENCE_PERMISSION_ARGUMENT_INVALID")
    del result[index - 1:index + 1]
    result[-1:-1] = ["--profile", name]
    if len(subprocess.list2cmdline(result)) >= 32767:
        raise ValueError("EXACT_PERMISSION_COMMAND_EXCEEDS_WINDOWS_LIMIT")
    return result, reference


def external_pilot_profile(config):
    """Select the existing external profile only for one absolute TaskAgent attempt.

    为什么要有它：更换模型的参考运行不是同模型经验配对，也不能暗中改变Codex产品对照的共同条件。
    """
    reference = config.get("external_profile_ref")
    if "external_profile_ref" not in config:
        return None
    if config.get("mode") != "absolute_real_B":
        raise ValueError("EXTERNAL_PROFILE_REQUIRES_ABSOLUTE_TASK_AGENT")
    from src.mod_agent.external_patch import (
        ExternalOpenAIResponsesProfile,
        ExternalQwenPatchProfile,
        external_profile_from_document,
    )
    profile = external_profile_from_document(read_bound_json(reference))
    if not isinstance(profile, (ExternalOpenAIResponsesProfile, ExternalQwenPatchProfile)):
        raise ValueError("EXTERNAL_PILOT_REQUIRES_RESPONSES_PROFILE")
    # 为什么要有它：Windows环境变量名不区分大小写，换一种拼写仍不能把当前凭据值保存进计划。
    if any(str(key).casefold() == profile.credential_env.casefold() for key in config.get("environment", {})):
        raise ValueError("PILOT_CREDENTIAL_VALUE_MUST_NOT_BE_FROZEN")
    return profile


def external_pilot_identity(profile, expected=None):
    from src.mod_agent.external_patch import (
        ExternalOpenAIResponsesProfile,
        read_external_openai_model_identity,
        read_external_qwen_model_identity,
        validate_external_task_identity,
    )
    observed = (read_external_openai_model_identity(profile) if isinstance(profile, ExternalOpenAIResponsesProfile)
        else read_external_qwen_model_identity(profile))
    validate_external_task_identity(profile, observed, expected)
    return observed


def validate_navigation_experiment(execution_config_ref, requirements, *, wall_seconds):
    """Admit this registered experiment against the repository owner's resources.

    为什么要有它：只核对模型总次数会漏掉三次读取默认值；按资源分量留出触发后的行动空间，不修改权限或阈值。
    """
    from dataclasses import asdict

    from scripts.dsh_run_request import _configuration_arguments
    from src.mod_agent.local_entry import repository_task_agent_policy
    from src.mod_agent.patch_worker_configuration import PatchWorkerConfiguration
    from src.mod_agent.task_agent_v2_working_state import NAVIGATION_STAGNATION_THRESHOLD

    _verify(execution_config_ref)
    _, options = _configuration_arguments(execution_config_ref["path"])
    if options.get("--technical-executor") != "task_agent" or options.get("--task-agent-protocol") != "v2":
        raise ValueError("NAVIGATION_EXPERIMENT_REQUIRES_TASK_AGENT_V2")
    expected = {"evaluation_version", "threshold", "navigation_observation_bytes", "navigation_seconds", "post_trigger_reserve"}
    if (not isinstance(requirements, dict) or set(requirements) != expected
            or not isinstance(requirements["evaluation_version"], str) or not requirements["evaluation_version"].strip()
            or type(requirements["threshold"]) is not int or requirements["threshold"] != NAVIGATION_STAGNATION_THRESHOLD
            or "--repository-profile" not in options):
        raise ValueError("NAVIGATION_EXPERIMENT_REQUIREMENTS_INVALID")
    reserve = requirements["post_trigger_reserve"]
    if (not isinstance(reserve, dict) or set(reserve) != {"reads", "model_calls", "observation_bytes", "seconds"}
            or any(type(value) is not int or value < 1 for value in reserve.values())
            or any(type(requirements[key]) is not int or requirements[key] < 1
                   for key in ("navigation_observation_bytes", "navigation_seconds"))
            or type(wall_seconds) is not int or wall_seconds < 1):
        raise ValueError("NAVIGATION_EXPERIMENT_REQUIREMENTS_INVALID")
    worker = PatchWorkerConfiguration.load(options["--patch-worker-config"]) if "--patch-worker-config" in options else None
    policy = repository_task_agent_policy(
        model_call_budget_policy=options.get("--model-call-budget-policy", "stage_and_total"),
        task_model_call_limit=int(options["--task-model-call-limit"]) if "--task-model-call-limit" in options else None,
        selected_policy=worker.policy if worker else None)
    required = {"reads": NAVIGATION_STAGNATION_THRESHOLD + reserve["reads"],
        "model_calls": NAVIGATION_STAGNATION_THRESHOLD + reserve["model_calls"],
        "observation_bytes": requirements["navigation_observation_bytes"] + reserve["observation_bytes"],
        "seconds": requirements["navigation_seconds"] + reserve["seconds"]}
    capacity = {"reads": policy.max_tool_rounds, "model_calls": policy.max_total_model_turns,
                "observation_bytes": policy.max_observation_bytes, "seconds": wall_seconds}
    insufficient = [key for key in required if capacity[key] is not None and capacity[key] < required[key]]
    if insufficient:
        raise ValueError("NAVIGATION_EXPERIMENT_UNREACHABLE: " + ",".join(insufficient))
    return {"status": "admitted", "evaluation_version": requirements["evaluation_version"],
        "threshold": NAVIGATION_STAGNATION_THRESHOLD, "required": required, "capacity": capacity,
        "effective_policy": asdict(policy), "execution_config_ref": execution_config_ref,
        "worker_configuration_ref": worker.reference if worker else None,
        "scope": "Configured capacity for the registered sequence, not a prediction of model behavior or execution speed."}


def finalization_grace_seconds(document, wall_seconds):
    """Read an explicit reserve without changing historical plans' deadlines.

    为什么要有它：子进程收尾窗口必须预先绑定且小于总窗口，旧计划缺省仍为零。
    """
    value = document.get("finalization_grace_seconds", 0)
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or value >= wall_seconds):
        raise ValueError("PILOT_FINALIZATION_GRACE_INVALID")
    return value


def local_model_endpoint(config):
    """Select the registered local model for an absolute product arm.

    为什么要有它：显式本地选择必须保持单臂范围和回环边界，不能静默切回默认模型或混入其他提供方。
    """
    if "model_endpoint" not in config:
        return {"model": MODEL, "base_url": "http://127.0.0.1:11434", "digest": DIGEST}
    if (config.get("mode") != "absolute_real_B" or any(key in config for key in (
            "external_profile_ref", "native_reference_profile_ref", "codex_model_availability_ref"))):
        raise ValueError("PILOT_LOCAL_MODEL_REQUIRES_ABSOLUTE_LOCAL_MODE")
    model = config["model_endpoint"]
    if (not isinstance(model, dict) or set(model) != {"model", "base_url", "digest"}
            or not all(isinstance(value, str) and value and value == value.strip() for value in model.values())
            or len(model["digest"]) != 64 or any(char not in "0123456789abcdef" for char in model["digest"])):
        raise ValueError("PILOT_LOCAL_MODEL_IDENTITY_INVALID")
    try:
        normalized = validate_loopback_http_base_url(model["base_url"])
    except ValueError as error:
        raise ValueError("PILOT_LOCAL_MODEL_ENDPOINT_INVALID") from error
    if normalized != model["base_url"]:
        raise ValueError("PILOT_LOCAL_MODEL_ENDPOINT_INVALID")
    return dict(model)


def freeze(configuration_ref):
    config = read_bound_json(configuration_ref)
    mode = config.get("mode", "matched_product_pair")
    model_endpoint = local_model_endpoint(config)
    # 为什么要有它：显式实验要求不能在其他冻结分支被忽略，入口必须实际包含待测机制。
    if "navigation_feedback_experiment" in config and mode not in {"absolute_real_B", "matched_product_pair"}:
        raise ValueError("NAVIGATION_EXPERIMENT_MODE_UNSUPPORTED")
    repeated_return_guidance = config.get("task_agent_repeated_return_guidance_policy")
    if repeated_return_guidance is not None:
        from src.mod_agent.task_agent_v2_working_state import EARLY_REPEATED_RETURN_GUIDANCE_POLICY

        if (mode not in {"absolute_real_B", "matched_product_pair"}
                or repeated_return_guidance != EARLY_REPEATED_RETURN_GUIDANCE_POLICY):
            raise ValueError("PILOT_REPEATED_RETURN_GUIDANCE_POLICY_INVALID")
    native = native_reference_profile(config)
    native_user = native_user_configuration(config.get("native_user_config_ref"), native) if native is not None else None
    external = external_pilot_profile(config)
    external_settings = None
    if external is not None:
        # 为什么要有它：冻结配置不能复制其他provider凭据，拒绝应早于外部目录查询或文件写出；原用户配置不改写。
        _verify(config["settings_ref"])
        external_settings = yaml.safe_load(Path(config["settings_ref"]["path"]).read_text(encoding="utf-8"))
        validate_external_settings_credentials(external_settings)
    if "patch_worker_config_ref" in config:
        _verify(config["patch_worker_config_ref"])
    wall_seconds = config.get("wall_seconds", 1800)
    if type(wall_seconds) is not int or wall_seconds < 1:
        raise ValueError("PILOT_WALL_BUDGET_INVALID")
    grace = finalization_grace_seconds(config, wall_seconds)
    if grace and mode not in {"absolute_real_B", "strategy_pair"}:
        raise ValueError("PILOT_FINALIZATION_GRACE_REQUIRES_TASK_AGENT_MODE")
    if mode == "strategy_pair":
        return freeze_strategy_pair(configuration_ref, config)
    if mode not in {"matched_product_pair", "absolute_real_B", "native_reference"}:
        raise ValueError("EXPLICIT_PILOT_MODE_REQUIRED")
    semantic_state = config.get("task_agent_semantic_state", "enabled")
    if type(semantic_state) is not str or semantic_state not in {"enabled", "disabled"}:
        raise ValueError("PILOT_SEMANTIC_STATE_POLICY_INVALID")
    experience_ref = config.get("experience_config_ref")
    experience = None
    if "experience_config_ref" in config:
        experience = read_bound_json(experience_ref)
        if (experience.get("schema_version") != "task_agent_experience_config_v1"
                or not {"store_root", "snapshot_ref", "extract_on_terminal"} <= set(experience)
                or type(experience["extract_on_terminal"]) is not bool):
            raise ValueError("PILOT_EXPERIENCE_CONFIG_INVALID")
    # 为什么要有它：普通产品试跑的语义状态选择必须进入已绑定argv；经验配对仍保留其原冻结输入。
    for key in configuration_keys(config):
        read_bound_json(config[key]) if key in {"intent_ref", "public_profile_ref", "qualification_ref"} else _verify(config[key])
    qualification = read_bound_json(config["qualification_ref"])
    if qualification.get("qualified") is not True:
        raise ValueError("QUALIFIED_ACCEPTANCE_REQUIRED")
    qualified_inputs = validate_frozen_evaluator(qualification)
    root = Path(config["root"]).resolve()
    public = Path(config["public_source_root"]).resolve(strict=True)
    if root.exists() or root.is_relative_to(public) or public.is_relative_to(root):
        raise ValueError("FRESH_SEPARATE_PILOT_ROOT_REQUIRED")
    profile = CSharpRepositoryProfile(config["public_profile_ref"])
    profile.bind(public)
    original = validate_public_evaluator_compatibility(public, profile, qualified_inputs)["public_source_snapshot"]
    if native is not None:
        identity = {"provider": "codex_chatgpt", "model": native["model"], "reasoning_effort": native["reasoning_effort"],
            "model_digest": None, "availability_ref": config["codex_model_availability_ref"],
            "binary_ref": config["codex_executable_ref"], "scope": "listed availability; generation and model weights not independently verified"}
    elif external is None:
        identity = read_ollama_model_identity(model_endpoint["base_url"], model_endpoint["model"])
        if identity["digest"] != model_endpoint["digest"]:
            raise ValueError("MODEL_CHANGED")
    else:
        identity = external_pilot_identity(external)
    # Scope: keep admission, the actual copy and source_before on one public source identity.
    # 为什么要有它：目录查询期间的源码变化必须拒绝，不能把后读到的新字节当作已经通过准入的输入。
    if source_snapshot(public) != original:
        raise ValueError("PILOT_PUBLIC_SOURCE_CHANGED_DURING_FREEZE")
    root.mkdir(parents=True)
    public_contract = Path(config["public_contract_ref"]["path"]).read_text(encoding="utf-8")
    common = Path(config["public_problem_ref"]["path"]).read_text(encoding="utf-8") + "\n\n" + public_contract
    common_path = root / "common-request.txt"
    with common_path.open("x", encoding="utf-8") as stream:
        stream.write(common)
    common_ref = _ref(common_path)
    plans = {}
    arms = (NATIVE_ARM,) if native is not None else ORDER if mode == "matched_product_pair" else (ORDER[1],)
    for arm in arms:
        arm_root = root / arm
        workspace = arm_root / "workspace"
        source = workspace / "source"
        shutil.copytree(public, source, ignore=shutil.ignore_patterns(*_IGNORED))
        if source_snapshot(source) != original:
            raise ValueError("COMMON_SOURCE_COPY_CHANGED")
        materials = workspace / "materials"
        materials.mkdir()
        shutil.copyfile(common_path, materials / "request.txt")
        base = {"schema_version": "repository_product_arm_plan_v1", "arm": arm,
                "root": str(arm_root), "workspace": str(workspace), "source_root": str(source),
                "source_before": original, "common_request_ref": common_ref,
                "configuration_ref": configuration_ref, "wall_seconds": wall_seconds,
                "finalization_grace_seconds": grace,
                "model_identity": identity, "allowed_edit_paths": profile.data["allowed_edit_paths"],
                "public_profile_ref": profile.reference, "controller_ref": _ref(__file__),
                "environment": config["environment"], "evaluator_ref": qualification["evaluator_ref"]}
        if external is not None:
            base["external_profile_ref"] = config["external_profile_ref"]
        elif native is None:
            base["model_endpoint"] = model_endpoint
        if native is not None:
            deny = native_denied_roots(config, native, root, qualification)
            for output in (".build/temp", ".checks"):
                (workspace / output).mkdir(parents=True)
            # 为什么要有它：MXC只读父目录下不能首次创建授权子路径；先建立已有权限中的构建目录，不修改源码文件。
            for relative in ("test", "src"):
                for project in (source / relative).glob("*"):
                    if project.is_dir():
                        for output in ("bin", "obj", "TestResults"):
                            (project / output).mkdir(exist_ok=True)
            if "diagnostics" in profile.data:
                from src.mod_agent.domain.repository_diagnostics import prepare
                preparation_ref, _ = prepare(source, workspace / ".build", profile.data["diagnostics"], {
                    "source_root": str(source), "profile_ref": profile.reference, "source_inputs": _snapshot(source)})
                preparation = read_bound_json(preparation_ref)
                received_refs = []
                for relative in preparation["allowed_received"]:
                    path = workspace / ".build/diagnostics" / relative
                    with path.open("xb"):
                        pass
                    received_refs.append(_ref(path))
                base.update(native_diagnostic_preparation_ref=preparation_ref,
                    native_expected_refs=[pair["copy_ref"] for pair in preparation["expected_copies"].values()],
                    native_received_seed_refs=received_refs,
                    native_public_check_environment={
                        "received_initial_state": "precreated empty files at exact registered marker paths",
                        "initial_process_received_write_delete_recreate": "verified by zero-model MXC canary",
                        "new_process_recreate_after_delete": "known AccessDenied in zero-model MXC canary",
                        "classification": "repeated public-check output refusal is an environment limitation, not business failure",
                        "independent_acceptance": "unchanged fixed judge; no acceptance relaxation",
                        "why": "为什么要有它：先兑现真实候选实验，已证明的原生输出限制单列，不能伪称完整反馈通路或误归模型业务能力。"})
            else:
                (workspace / ".build/diagnostics").mkdir()
            public_profile_path = materials / "public-profile.json"
            shutil.copyfile(profile.reference["path"], public_profile_path)
            command = native_codex_command(config["codex_executable_ref"]["path"], workspace,
                arm_root / "last-message.txt", deny, profile.data, native,
                native_user_config_ref=config["native_user_config_ref"], native_shell_ref=config["native_shell_ref"],
                enforce_command_limit=False)
            command, permission_ref = native_permission_profile(command, native, create=True)
            permission_archive = arm_root / "native-permission-profile.config.toml"
            with permission_archive.open("xb") as stream:
                stream.write(Path(permission_ref["path"]).read_bytes())
            archive_ref = _ref(permission_archive)
            if archive_ref["sha256"] != permission_ref["sha256"]:
                raise ValueError("NATIVE_REFERENCE_PERMISSION_ARCHIVE_CHANGED")
            base.update(command=command, native_permission_profile_ref=permission_ref,
                native_permission_profile_archive_ref=archive_ref,
                native_permission_profile_cleanup="after independent result, remove only the exact hash-matched named profile; retain task archive",
                prompt_path=str(common_path),
                native_reference_profile_ref=config["native_reference_profile_ref"], native_denied_roots=[str(path) for path in deny],
                native_user_configuration=native_user, native_shell_ref=config["native_shell_ref"],
                product_kind="native_codex_reference", public_material_refs=[_ref(materials / "request.txt"), _ref(public_profile_path)],
                native_runtime_refs=[_ref(REPO / "scripts/run_benchmark_arm.py"), profile.data["dotnet_ref"], config["native_shell_ref"]],
                configuration_difference=f"Native Codex with existing ChatGPT login, {native['model']}/{native['reasoning_effort']}; ephemeral session; "
                    "native context/output policy; exact provider wire and send count not instrumented; not RepoForge TaskAgent or B/B+")
        elif arm == "Codex_local":
            deny = [REPO, Path.home() / ".codex", Path.home() / ".ssh", Path.home() / ".aws"]
            base["command"] = local_codex_command(config["codex_executable_ref"]["path"], workspace,
                arm_root / "last-message.txt", deny, profile.data["dotnet_ref"]["path"], profile.data["allowed_edit_paths"])
            base["prompt_path"] = str(common_path)
            base["configuration_difference"] = "native OSS adapter; probe context4096, sampling/output options not independently captured; final wire not instrumented"
        else:
            settings = (deepcopy(external_settings) if external is not None else
                yaml.safe_load(Path(config["settings_ref"]["path"]).read_text(encoding="utf-8")))
            settings["task_memory"] = {"enabled": False, "store_root": None, "max_context_chars": 3000}
            if external is None:
                settings["llm"].update(provider="ollama", model=model_endpoint["model"], base_url=model_endpoint["base_url"], max_tokens=4096)
                model_arguments = ["--local-ollama", "--ollama-model", model_endpoint["model"], "--ollama-base-url", model_endpoint["base_url"],
                    "--ollama-context-window", "65536", "--ollama-max-output-tokens", "4096", "--ollama-timeout-seconds", "600"]
                model_description = "explicit context65536/output4096/temperature0/seed0"
            else:
                settings["llm"].update(provider="openai", model=external.model,
                    base_url=external.base_url, max_tokens=external.output_budget)
                model_arguments = ["--external-patch-profile", config["external_profile_ref"]["path"],
                    "--api-key-env", external.credential_env, "--base-url-env", "REPOFORGE_OPENAI_BASE_URL",
                    "--allow-source-disclosure"]
                model_description = (f"{external.to_dict()['provider']} declared context{external.context_window}/output{external.output_budget}"
                    f"/reasoning {getattr(external, 'reasoning_effort', 'disabled')}; remote model ID without binary digest")
            settings_path = arm_root / "settings.yaml"
            with settings_path.open("x", encoding="utf-8") as stream:
                yaml.safe_dump(settings, stream, allow_unicode=True, sort_keys=False)
            arguments = ["--target-project", str(source), "--workspace-root", str(arm_root / "runs"),
                "--settings", str(settings_path), "--repository-profile", profile.reference["path"],
                *model_arguments, "--model-call-budget-policy", config.get("model_call_budget_policy", "meter_only"),
                "--source-retrieval", "rg_live", "--confirm-isolated-write", "--allow-build", "--defer-approval",
                "--technical-executor", "task_agent", "--task-agent-protocol", "v2",
                "--task-agent-semantic-state", semantic_state,
                "--constraint-policy", "source_priority_v1", "--task-agent-edit-paths", json.dumps(profile.data["allowed_edit_paths"])]
            if repeated_return_guidance is not None:
                arguments.extend(["--task-agent-repeated-return-guidance-policy", repeated_return_guidance])
            if experience_ref is not None:
                arguments.extend(["--task-agent-experience-config", experience_ref["path"]])
            if "task_model_call_limit" in config:
                arguments.extend(["--task-model-call-limit", str(config["task_model_call_limit"])])
            if "patch_worker_config_ref" in config:
                arguments.extend(["--patch-worker-config", config["patch_worker_config_ref"]["path"]])
            execution = _save(arm_root / "base-execution.json", {"arguments": arguments})
            open_command = OpenTaskRun(execution_config_ref=execution, intent=common).bind()
            selected = open_command.execution_config_ref["path"]
            business = list(open_command.business_argv)
            _, options = _configuration_arguments(selected)
            run_root = arm_root / "runs" / options["--run-id"]
            bound = [_ref(selected), _ref(settings_path), profile.reference, common_ref, configuration_ref, _ref(__file__)]
            if "--patch-worker-config" in options:
                copied_worker = _ref(options["--patch-worker-config"])
                if read_bound_json(copied_worker) != read_bound_json(config["patch_worker_config_ref"]):
                    raise ValueError("PILOT_WORKER_CONFIGURATION_CHANGED_DURING_BIND")
                bound.append(copied_worker)
            # 为什么要有它：预检必须绑定实际执行副本，不能记录旧worker容量却冻结已漂移的新配置。
            if "navigation_feedback_experiment" in config:
                admission = validate_navigation_experiment(open_command.execution_config_ref,
                    config["navigation_feedback_experiment"], wall_seconds=wall_seconds)
                if admission["worker_configuration_ref"] is not None and admission["worker_configuration_ref"] not in bound:
                    raise ValueError("PILOT_WORKER_CONFIGURATION_CHANGED_DURING_BIND")
                base["navigation_experiment_admission"] = admission
            if external is not None:
                bound.append(config["external_profile_ref"])
            if experience_ref is not None:
                bound.append(experience_ref)
            platform = prepare_snapshot(source_root=REPO, snapshot_root=root / "platform",
                business_argv=business, run_root=run_root, bound_inputs=[(r["path"], r["sha256"]) for r in bound])
            policy_id = "user_goal_disposable_product_pilot_compile_only"
            authorization = _save(arm_root / "host-delivery-authorization.json", {
                "origin": "task_delegation_policy", "decision": "approve", "policy_id": policy_id,
                "runtime": False, "deployment": False, "run_id": options["--run-id"], "request_id": options["--request-id"],
                "isolated_root": str(arm_root / "delivery"), "allowed_effects": ["isolated_apply", "build"],
                "human_semantic_review_completed": False,
                "authorization_source": "existing user continuous engineering delegation for scoped disposable repository writes and build/test; not model output or human technical review",
                "why": "为什么要有它：有效委托仍须核对精确候选、前像和交付范围，不能由模型授予权限。"})
            base.update(run_id=options["--run-id"], run_root=str(run_root), platform_ref=platform,
                execution_config_ref=_ref(selected), authorization_ref=authorization, policy_id=policy_id,
                inspection=evidence_locator(execution_config=selected, run_id=options["--run-id"]),
                bound_inputs=bound, task_agent_semantic_state=semantic_state,
                **({"task_agent_repeated_return_guidance_policy": repeated_return_guidance}
                   if repeated_return_guidance is not None else {}),
                configuration_difference=model_description + "; semantic working state="
                    + semantic_state + ("; host experience policy explicitly bound" if experience_ref is not None
                        else "; no injected strategy or terminal extraction configured"),
                command=frozen_task_run_command(platform))
            if experience_ref is not None:
                # 为什么要有它：显式配置须同时进入真实请求、冻结输入和可核验计划，不能静默漏传或在派发前变更。
                base.update(experience_config_ref=experience_ref,
                    experience_policy={key: experience.get(key) for key in ("snapshot_ref", "extract_on_terminal", "episode_catalog")})
        plans[arm] = _save(arm_root / "frozen-plan.json", base)
    result = _save(root / "frozen-pilot.json", {"configuration_ref": configuration_ref, "common_request_ref": common_ref,
        "order": list(arms), "plans": plans, "model_calls": 0, "mode": mode,
        "scope": "native Codex reference; not RepoForge TaskAgent or B/B+" if native is not None else
            "whole product configurations" if mode == "matched_product_pair" else "absolute real B result; product comparison not covered"})
    print(json.dumps({"pilot_ref": result, "arms_started": 0}))


def _verify(reference):
    # 为什么要有它：同一绝对路径的分隔符写法不应改变文件身份；仍拒绝链接、额外字段和实际字节变化。
    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise ValueError("BOUND_INPUT_CHANGED")
    path = Path(reference["path"])
    if not path.is_absolute():
        raise ValueError("BOUND_INPUT_CHANGED")
    _no_links(path)
    if _ref(path)["sha256"] != reference["sha256"]:
        raise ValueError("BOUND_INPUT_CHANGED")


def validate_frozen_evaluator(qualification):
    """Consume qualification with its original adapter, not the mutable checkout.

    为什么要有它：资格绑定的是实际执行版本及路径，消费端不能改写原件或放宽身份检查。
    """
    reference = qualification["evaluator_ref"]
    snapshot = qualification.get("snapshot_ref", qualification.get("platform_ref"))
    if not snapshot or (qualification.get("snapshot_ref") and qualification.get("platform_ref")
            and qualification["snapshot_ref"] != qualification["platform_ref"]):
        raise ValueError("QUALIFIED_PLATFORM_IDENTITY_REQUIRED")
    evaluator = read_bound_json(reference)
    frozen = FrozenExecution(snapshot)
    frozen.verify_files()
    expected = _ref(frozen.root / "src/mod_agent/evaluation/strategy_repository_evaluator.py")
    if evaluator["adoption_adapter_ref"] != expected:
        raise ValueError("QUALIFIED_ADAPTER_OUTSIDE_FROZEN_PLATFORM")
    code = (
        "import json,sys; sys.path.insert(0,sys.argv[1]); "
        "from src.mod_agent.evaluation.strategy_repository_evaluator import _configuration,read_bound_json; "
        "config=_configuration(json.loads(sys.argv[2])); "
        "controls=read_bound_json(config['qualification_ref'])['controls']; "
        "correct=read_bound_json(controls['correct']); "
        "print(json.dumps({'production_paths':config['production_paths'], "
        "'allowed_edit_paths':config['fixed_inputs']['allowed_edit_paths'], "
        "'source_inputs':correct['source_inputs']}))"
    )
    # 为什么要有它：完整只读身份核验可能超过60秒；放宽到300秒仍保留原hash检查与执行失败，不替代或跳过核验。
    result = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(frozen.root), json.dumps(reference)],
        cwd=frozen.root, check=True, timeout=300, capture_output=True)
    frozen.verify_files()
    try:
        return json.loads(result.stdout)
    except (ValueError, TypeError) as error:
        raise ValueError("QUALIFIED_SOURCE_INPUTS_UNAVAILABLE") from error


def validate_public_evaluator_compatibility(public, profile, qualified_inputs):
    """Compare public fixed bytes with facts validated by the original evaluator.

    Scope: freeze admission only, before model directory queries and workspace
    creation. Production/test ownership comes from the frozen adapter's verified
    contract, never a new interpretation of private test contents.
    为什么要有它：私有控制通过不等于公开候选可被接收，禁止编辑的元数据或测试资产差异必须在运行前拒绝。
    """
    try:
        if (not isinstance(qualified_inputs, dict)
                or set(qualified_inputs) != {"production_paths", "allowed_edit_paths", "source_inputs"}
                or any(not isinstance(qualified_inputs[key], list) for key in qualified_inputs)):
            raise ValueError("SOURCE_CONTRACT_SHAPE")
        production = {_relative(path) for path in qualified_inputs["production_paths"]}
        admitted_edits = {_relative(path) for path in qualified_inputs["allowed_edit_paths"]}
        expected = {}
        for row in qualified_inputs["source_inputs"]:
            path, digest = _relative(row["path"]), row["sha256"]
            if (path in expected or not isinstance(digest, str) or len(digest) != 64
                    or any(value not in "0123456789abcdef" for value in digest)):
                raise ValueError("SOURCE_INPUT_INVALID")
            expected[path] = digest
        if not production or not admitted_edits <= production <= expected.keys():
            raise ValueError("SOURCE_CONTRACT_SCOPE")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("QUALIFIED_SOURCE_INPUTS_UNAVAILABLE") from error
    actual = source_snapshot(public)
    allowed = set(profile.data["allowed_edit_paths"])
    mismatches = [{"path": path, "reason": "edit_outside_evaluator_scope"}
        for path in sorted(allowed - admitted_edits)]
    for path in sorted(production):
        if path not in actual:
            mismatches.append({"path": path, "reason": "production_input_missing"})
        elif path not in allowed and actual[path] != expected[path]:
            mismatches.append({"path": path, "reason": "fixed_input_changed"})
    if mismatches:
        # Scope: developer admission errors expose only necessary relative paths and reason codes.
        # 为什么要有它：定位固定输入冲突不需要公开私有代码、测试答案或参考实现正文。
        raise ValueError("PILOT_PUBLIC_EVALUATOR_INCOMPATIBLE: " + json.dumps({
            "mismatches": mismatches[:20], "mismatch_count": len(mismatches)}, sort_keys=True))
    return {"status": "compatible", "production_input_count": len(production),
        "allowed_edit_count": len(allowed), "public_source_snapshot": actual}


def configuration_keys(config):
    if config.get("mode") == "native_reference":
        return ("intent_ref", "public_problem_ref", "public_contract_ref", "public_profile_ref", "qualification_ref",
            "codex_executable_ref", "codex_model_availability_ref", "native_reference_profile_ref",
            "native_user_config_ref", "native_shell_ref")
    if config.get("mode") == "strategy_pair":
        return ("intent_ref", "prepared_ref", "public_profile_ref", "qualification_ref")
    keys = ("intent_ref", "public_problem_ref", "public_contract_ref", "public_profile_ref", "qualification_ref", "settings_ref")
    if "experience_config_ref" in config:
        keys += ("experience_config_ref",)
    if "external_profile_ref" in config:
        keys += ("external_profile_ref",)
    if "patch_worker_config_ref" in config:
        keys += ("patch_worker_config_ref",)
    return (*keys, "codex_executable_ref") if config.get("mode", "matched_product_pair") == "matched_product_pair" else keys


def freeze_strategy_pair(configuration_ref, config):
    """Freeze already allocated B/B+ requests; never reconstruct their argv.

    为什么要有它：经验只改变已经登记的输入边界，派发不能另造一套技术流程或刷新原任务身份。
    """
    for key in configuration_keys(config):
        _verify(config[key])
    prepared = verify_strategy_trials(config["prepared_ref"])
    qualification = read_bound_json(config["qualification_ref"])
    if qualification.get("qualified") is not True:
        raise ValueError("QUALIFIED_ACCEPTANCE_REQUIRED")
    qualified_inputs = validate_frozen_evaluator(qualification)
    if qualification.get("profile_ref") != config["public_profile_ref"]:
        raise ValueError("QUALIFIED_PUBLIC_PROFILE_CHANGED")
    intent = read_bound_json(config["intent_ref"])
    wall = config.get("wall_seconds")
    if (type(wall) not in (int, float) or not math.isfinite(wall) or wall <= 0
            or intent.get("wall_seconds") != wall):
        raise ValueError("PREREGISTERED_ARM_DEADLINE_REQUIRED")
    trials = prepared["trials"]
    if (len(trials) != 2 or {t["arm"] for t in trials} != {"B", "B+"}
            or len({(t["task_id"], t["attempt"]) for t in trials}) != 1):
        raise ValueError("ONE_PREPARED_STRATEGY_PAIR_REQUIRED")
    protocol = read_bound_json(prepared["protocol_ref"])
    model = dict(protocol["invariants"]["model"])
    if model.get("name") and model.get("model") and model["name"] != model["model"]:
        raise ValueError("REGISTERED_MODEL_IDENTITY_CONFLICT")
    model["model"] = model.get("model", model.get("name"))
    if not all(isinstance(model.get(k), str) and model[k] for k in ("model", "base_url", "digest")):
        raise ValueError("REGISTERED_MODEL_IDENTITY_REQUIRED")
    profile = CSharpRepositoryProfile(config["public_profile_ref"])
    root = Path(config["root"]).resolve()
    if root.exists():
        raise ValueError("FRESH_SEPARATE_PILOT_ROOT_REQUIRED")
    rows, common_options, common_request = [], None, None
    for trial in trials:
        _, options = _configuration_arguments(trial["execution_config_ref"]["path"])
        source = Path(options["--target-project"]).resolve(strict=True)
        run_root = Path(trial["run_root"])
        arm_root = run_root.parent.parent
        if (root.is_relative_to(source) or source.is_relative_to(root)
                or root.is_relative_to(arm_root) or arm_root.is_relative_to(root)
                or run_root.exists() or (arm_root / "frozen-plan.json").exists()
                or (arm_root / "started.json").exists()):
            raise ValueError("FRESH_SEPARATE_PILOT_ROOT_REQUIRED")
        if (options.get("--repository-profile") != profile.reference["path"]
                or options.get("--ollama-model") != model["model"]
                or options.get("--ollama-base-url", "http://127.0.0.1:11434") != model["base_url"]
                or "--local-ollama" not in options):
            raise ValueError("PREPARED_MODEL_OR_PROFILE_CHANGED")
        if not {"--confirm-isolated-write", "--allow-build", "--defer-approval"} <= options.keys():
            raise ValueError("PREPARED_ISOLATED_DELIVERY_AUTHORITY_REQUIRED")
        for key, option in (("context_window", "--ollama-context-window"),
                ("output_tokens", "--ollama-max-output-tokens")):
            if key in model and str(model[key]) != options.get(option):
                raise ValueError("PREPARED_MODEL_RESOURCE_CHANGED")
        qualified_source = qualification.get("public_source_root")
        if not qualified_source or source_snapshot(source) != source_snapshot(qualified_source):
            raise ValueError("QUALIFIED_PUBLIC_SOURCE_CHANGED")
        # Allocation and experience are the only permitted arm differences.
        # 为什么要有它：两臂必须面对同一源码、请求、工具、权限和资源，不把其他配置差异计作经验收益。
        comparison = {k: v for k, v in options.items() if k not in {
            "--workspace-root", "--run-id", "--request-id", "--task-agent-experience-config", "--patch-worker-config"}}
        request = read_bound_json(trial["request_ref"])["description"]
        if common_options is not None and (comparison != common_options or request != common_request):
            raise ValueError("STRATEGY_PAIR_COMMON_CONDITIONS_CHANGED")
        common_options, common_request = comparison, request
        profile.bind(source)
        original = validate_public_evaluator_compatibility(source, profile, qualified_inputs)["public_source_snapshot"]
        rows.append((trial, options, source, run_root, arm_root, original))
    identity = read_ollama_model_identity(model["base_url"], model["model"])
    if identity.get("digest") != model["digest"]:
        raise ValueError("MODEL_CHANGED")
    if any(source_snapshot(source) != original for _, _, source, _, _, original in rows):
        raise ValueError("PILOT_PUBLIC_SOURCE_CHANGED_DURING_FREEZE")
    root.mkdir(parents=True, exist_ok=False)
    plans, common_platform_files = {}, None
    for trial, options, source, run_root, arm_root, original in rows:
        arm = trial["arm"]
        platform_root = root / arm / "platform"
        bound = [configuration_ref, config["prepared_ref"], config["intent_ref"],
            config["qualification_ref"], profile.reference, _ref(__file__),
            *prepared["input_refs"], *trial["generated_refs"]]
        platform = prepare_snapshot(source_root=REPO, snapshot_root=platform_root,
            business_argv=trial["argv"], run_root=run_root,
            bound_inputs=[(r["path"], r["sha256"]) for r in bound])
        # 为什么要有它：两臂的输入配置与输出位置本来不同，平台一致性应复用源码身份而不是比较绑定输入字节。
        files = platform_identity(read_bound_json(platform))["platform_files_sha256"]
        if common_platform_files is not None and files != common_platform_files:
            raise ValueError("STRATEGY_PAIR_PLATFORM_CHANGED_DURING_FREEZE")
        common_platform_files = files
        policy_id = "user_goal_disposable_strategy_pair_compile_only"
        authorization = _save(arm_root / "host-delivery-authorization.json", {
            "origin": "task_delegation_policy", "decision": "approve", "policy_id": policy_id,
            "runtime": False, "deployment": False, "run_id": trial["run_id"],
            "request_id": options["--request-id"], "isolated_root": str(arm_root / "delivery"),
            "allowed_effects": ["isolated_apply", "build"], "human_semantic_review_completed": False,
            "authorization_source": "existing user continuous engineering delegation for scoped disposable repository writes and build/test; not model output or technical review",
            "why": "为什么要有它：经验不授予权限，交付仍核验真实委托、精确候选和前像。"})
        plan = {"schema_version": "repository_product_arm_plan_v1", "arm": arm,
            "task_id": trial["task_id"], "attempt": trial["attempt"], "root": str(arm_root),
            "workspace": str(arm_root), "source_root": str(source), "source_before": original,
            "common_request_ref": trial["request_ref"], "configuration_ref": configuration_ref,
            "prepared_ref": config["prepared_ref"], "wall_seconds": wall, "model_identity": identity,
            "finalization_grace_seconds": finalization_grace_seconds(config, wall),
            "model_endpoint": model, "allowed_edit_paths": profile.data["allowed_edit_paths"],
            "public_profile_ref": profile.reference, "controller_ref": _ref(__file__),
            "environment": config["environment"], "evaluator_ref": qualification["evaluator_ref"],
            "run_id": trial["run_id"], "run_root": str(run_root), "platform_ref": platform,
            "execution_config_ref": trial["execution_config_ref"], "authorization_ref": authorization,
            "policy_id": policy_id, "bound_inputs": bound,
            "inspection": evidence_locator(execution_config=trial["execution_config_ref"]["path"], run_id=trial["run_id"]),
            "configuration_difference": "frozen strategy snapshot only; original prepared argv retained",
            "command": frozen_task_run_command(platform)}
        plans[arm] = _save(arm_root / "frozen-plan.json", plan)
    result = _save(root / "frozen-pilot.json", {"configuration_ref": configuration_ref,
        "prepared_ref": config["prepared_ref"], "order": [t["arm"] for t in trials],
        "plans": plans, "model_calls": 0, "mode": "strategy_pair",
        "scope": "internal frozen B/B+ strategy comparison; no external product superiority claim"})
    print(json.dumps({"pilot_ref": result, "arms_started": 0}))


def _delivery_deadline(plan):
    started = json.loads((Path(plan["root"]) / "started.json").read_bytes())
    if read_bound_json(started["plan_ref"]) != plan:
        raise ValueError("PILOT_ACCEPTANCE_STARTED_PLAN_CHANGED")
    deadline = float(started["deadline_utc"])
    inherited = os.environ.get("REPOFORGE_TASK_DEADLINE_UTC")
    if inherited is not None:
        inherited = float(inherited)
        if not math.isfinite(inherited):
            raise ValueError("PILOT_ACCEPTANCE_DEADLINE_CHANGED")
        deadline = min(deadline, inherited)
    if not math.isfinite(deadline) or deadline - time.time() > plan["wall_seconds"]:
        raise ValueError("PILOT_ACCEPTANCE_DEADLINE_CHANGED")
    return deadline


def _independent_acceptance(plan, checkpoint_ref):
    """Judge the exact final candidate with its original qualified platform.

    Scope: native Task Agent pilot, within its already started common deadline.
    为什么要有它：冻结judge、候选和授权须在SDK前验证，独立验收不能成为任务预算之外的隐含重试。
    """
    from scripts.run_repository_independent_acceptance import run_acceptance
    from src.mod_agent.task_agent_v2_delivery import _checkpoint

    result = {"schema_version": "repository_independent_acceptance_result_v1",
        "status": "infrastructure_failure", "selected_judge_ref": plan["evaluator_ref"],
        "task_success": None, "preservation_passed": None, "evidence_roots": [],
        "model_calls": 0, "sdk_runs": None, "money": None}
    try:
        _store, checkpoint, handoff, _proposal, _review, _dry = _checkpoint(
            Path(plan["run_root"]) / "a", checkpoint_ref)
        if checkpoint["run_id"] != plan["run_id"]:
            raise ValueError("PILOT_ACCEPTANCE_RUN_CHANGED")
        native_ref = handoff.execution_ref
        native = read_bound_json(native_ref)
        result.update(native_execution_ref=native_ref, candidate_source_id=handoff.candidate_source_id)
        config = read_bound_json(plan["configuration_ref"])
        qualification = read_bound_json(config["qualification_ref"])
        if qualification["evaluator_ref"] != plan["evaluator_ref"]:
            raise ValueError("PILOT_ACCEPTANCE_JUDGE_CHANGED")
        authority = read_bound_json(plan["authorization_ref"])
        if (authority.get("decision") != "approve" or authority.get("run_id") != plan["run_id"]
                or not authority.get("authorization_source") or "build" not in authority.get("allowed_effects", [])):
            raise ValueError("PILOT_ACCEPTANCE_AUTHORIZATION_REQUIRED")
        if "prepared_ref" in plan:
            prepared = verify_strategy_trials(plan["prepared_ref"])
            inputs = read_bound_json(prepared["input_ref"])
            binding = {"protocol_ref": inputs["protocol_ref"], "task_id": plan["task_id"],
                "attempt": plan["attempt"], "arm": plan["arm"]}
        else:
            intent = read_bound_json(config["intent_ref"])
            binding = {key: intent[key] for key in ("protocol_ref", "task_id", "attempt")}
            binding["arm"] = "B+" if plan["arm"] == "B+" else "B"
        records = native.get("completed_tool_records", [])
        if not records or not native.get("candidate_ref") or native.get("termination") is None:
            raise ValueError("PILOT_ACCEPTANCE_FINAL_NATIVE_REQUIRED")
        remaining = _delivery_deadline(plan) - time.time()
        if not math.isfinite(remaining) or remaining <= 0 or remaining > plan["wall_seconds"]:
            raise ValueError("PILOT_ACCEPTANCE_DEADLINE_EXHAUSTED_OR_CHANGED")
        dispatch = {"run_ended": True, "sdk_authorized": True,
            "authorization_origin": authority["authorization_source"], "authorization_ref": plan["authorization_ref"],
            "qualification_ref": config["qualification_ref"], "solver_platform_ref": plan["platform_ref"],
            "native_execution_ref": native_ref, "candidate_ref": native["candidate_ref"],
            "call_id": records[-1]["call_id"], "export_kwargs": binding,
            "output_root": str(Path(plan["root"]) / "independent-acceptance"), "wall_seconds": remaining}
        dispatch_ref = _save(Path(plan["root"]) / "independent-dispatch.json", dispatch)
        observed = run_acceptance(dispatch_ref, wall_seconds=remaining)
        result.update(observed, dispatch_ref=dispatch_ref)
        if result.get("verdict_ref"):
            verdict = read_bound_json(result["verdict_ref"])
            execution = read_bound_json(verdict["execution_ref"])
            if (verdict["evaluator_ref"] != plan["evaluator_ref"]
                    or verdict["candidate_source_id"] != handoff.candidate_source_id
                    or execution["native_execution_ref"] != native_ref):
                raise ValueError("PILOT_ACCEPTANCE_VERDICT_IDENTITY_CHANGED")
    except Exception as error:
        # 为什么要有它：已开始的SDK效果可能未知；保存失败后停止，不能用异常猜测通过或清空原件。
        result.update(status="infrastructure_failure", task_success=None, preservation_passed=None,
            error_type=type(error).__name__, reason=str(error))
    result_path = Path(plan["root"]) / "independent-result.json"
    result["evidence_roots"] = sorted(set([*result.get("evidence_roots", []), str(result_path)]))
    result["result_ref"] = _save(result_path, result)
    return result


def _acceptance_boundary(plan, checkpoint_ref, acceptance, result, event):
    from src.mod_agent.run_outcome_finalization import finalize_continuation

    payload = {**result, "candidate_source_id": acceptance.get("candidate_source_id"),
        "selected_judge_ref": plan.get("evaluator_ref"),
        "independent_verdict_ref": acceptance.get("verdict_ref"),
        "independent_result_ref": acceptance.get("result_ref"),
        "task_agent_outcome": {"execution_ref": acceptance.get("native_execution_ref")}}
    receipt = payload.get("receipt_ref")
    if isinstance(receipt, str) and receipt.startswith("v2/"):
        store = (Path(plan["run_root"]) / "a").resolve(strict=True)
        path = store / receipt
        _no_links(path)
        if not path.resolve(strict=True).is_relative_to(store):
            raise ValueError("PILOT_DELIVERY_RECEIPT_OUTSIDE_STORE")
        # 为什么要有它：a外的结果边界须携带精确原件引用，读取端不能猜测相对路径属于哪个store。
        payload["receipt_ref"] = _ref(path)
    return finalize_continuation(artifact_store_root=Path(plan["run_root"]) / "a", event=event,
        result=payload, checkpoint_ref=checkpoint_ref, evidence_roots=acceptance.get("evidence_roots", ()))


def run_delivery_snapshot(platform_ref, plan_ref):
    frozen = FrozenExecution(platform_ref)
    frozen.verify_files()
    plan = read_bound_json(plan_ref)
    if plan["platform_ref"] != platform_ref:
        raise ValueError("PILOT_DELIVERY_PLATFORM_CHANGED")
    native = json.loads((Path(plan["run_root"]) / "run_result.json").read_bytes())
    result = _deliver_candidate(plan, native["v2_delivery_checkpoint_ref"], _delivery_deadline(plan))
    frozen.verify_files()
    print(json.dumps({"delivery_ref": _save(Path(plan["root"]) / "delivery-owned-result.json", result)}))
    return 0


def _run_owned_delivery(plan_ref, plan, checkpoint, deadline):
    """Keep even a direct delivery entry under the existing process owner.

    为什么要有它：Build内部超时可能长于剩余任务时间，阶段前检查仍须由进程owner保证硬截止。
    """
    platform_ref = plan["platform_ref"]
    platform_root = Path(platform_ref["path"]).resolve().parent
    output = Path(plan["root"]) / "delivery-effects-process"
    command = [sys.executable, "-I", "-B", "-c", DELIVERY_CHILD_CODE,
        str(platform_root), platform_ref["path"], platform_ref["sha256"], plan_ref["path"], plan_ref["sha256"]]
    process = execute(command, cwd=platform_root, stdin_path=None, output=output,
        deadline=time.monotonic() + max(0.0, deadline - time.time()), environment=dict(os.environ))
    process_ref = _ref(output / "process.json")
    if process.get("started") is True and process.get("timeout") is False and process.get("exit_code") == 0:
        response = read_bound_json(process["stdout_ref"])
        reference = response["delivery_ref"]
        if Path(reference["path"]).resolve() != (Path(plan["root"]) / "delivery-owned-result.json").resolve():
            raise ValueError("PILOT_DELIVERY_RESULT_OUTSIDE_ARM")
        return {**read_bound_json(reference), "delivery_effect_process_ref": process_ref}
    not_started = process.get("started") is False
    result = {"status": "delivery_not_started" if not_started else "delivery_effects_unknown",
        "delivered": False if not_started else None,
        "effects_unknown": not not_started, "delivery_effect_process_ref": process_ref}
    acceptance_path = Path(plan["root"]) / "independent-result.json"
    if acceptance_path.is_file():
        acceptance = read_bound_json(_ref(acceptance_path))
        acceptance["result_ref"] = _ref(acceptance_path)
        destination = Path(plan["root"]) / "delivery"
        if destination.is_dir():
            _no_links(destination)
            acceptance["evidence_roots"] = [*acceptance.get("evidence_roots", []), str(destination.resolve())]
        return {**result, "independent_acceptance": acceptance,
            **_acceptance_boundary(plan, checkpoint, acceptance, result, "independent_delivery_return")}
    return result


def deliver(plan_ref):
    plan = read_bound_json(plan_ref)
    FrozenExecution(plan["platform_ref"]).verify_files()
    result_path = Path(plan["run_root"]) / "run_result.json"
    if not result_path.is_file():
        return {"status": "native_result_missing", "delivered": False}
    native = json.loads(result_path.read_bytes())
    checkpoint = native.get("v2_delivery_checkpoint_ref")
    if not checkpoint:
        return {"status": "no_product_handoff", "delivered": False}
    deadline = _delivery_deadline(plan)
    previous = os.environ.get("REPOFORGE_TASK_DEADLINE_UTC")
    # Scope: this delivery invocation and its existing Build owner only.
    # 为什么要有它：独立deliver入口也继承原期限；阶段检查不能替代Build子进程的剩余时间约束。
    os.environ["REPOFORGE_TASK_DEADLINE_UTC"] = str(deadline)
    try:
        return _run_owned_delivery(plan_ref, plan, checkpoint, deadline)
    finally:
        if previous is None:
            os.environ.pop("REPOFORGE_TASK_DEADLINE_UTC", None)
        else:
            os.environ["REPOFORGE_TASK_DEADLINE_UTC"] = previous


def _deliver_candidate(plan, checkpoint, deadline):
    from src.mod_agent.reviewed_patch_continuation import continue_v2_delivery
    from src.mod_agent.task_agent_v2_delivery import (
        prepare_v2_task_delegation,
        read_completed_v2_delivery,
    )

    root = Path(plan["root"])
    acceptance = _independent_acceptance(plan, checkpoint)
    accepted = (acceptance.get("status") == "independent_verdict_verified"
        and acceptance.get("selected_judge_ref") == plan.get("evaluator_ref")
        and isinstance(acceptance.get("verdict_ref"), dict)
        and isinstance(acceptance.get("native_execution_ref"), dict)
        and isinstance(acceptance.get("candidate_source_id"), str)
        and bool(acceptance["candidate_source_id"])
        and acceptance.get("task_success") is True and acceptance.get("preservation_passed") is True)
    projection = _acceptance_boundary(plan, checkpoint, acceptance,
        {"status": acceptance["status"], "whole_task_delivered": False}, "independent_acceptance_return")
    if not accepted:
        rejected = (acceptance.get("status") == "independent_verdict_verified"
            and (acceptance.get("task_success") is False or acceptance.get("preservation_passed") is False))
        return {"status": "independent_acceptance_failed" if rejected else "independent_acceptance_unavailable",
            "delivered": False, "independent_acceptance": acceptance, **projection}

    def expired(receipt_ref=None):
        result = {"status": "delivery_deadline_exhausted", "delivered": False,
            "whole_task_delivered": False, "receipt_ref": receipt_ref}
        return {**result, "independent_acceptance": acceptance,
            **_acceptance_boundary(plan, checkpoint, acceptance, result, "independent_delivery_return")}

    if time.time() >= deadline:
        return expired()
    destination = root / "delivery"
    destination.mkdir()
    # Scope: only the exact delegated isolated destination, after its creation.
    # 为什么要有它：验收原件的读取范围不包含未来交付目录；验证实际产物须显式授予该确定目录的只读范围。
    acceptance["evidence_roots"] = [*acceptance.get("evidence_roots", []), str(destination.resolve())]
    store = str(Path(plan["run_root"]) / "a")
    prepared = continue_v2_delivery(artifact_store_root=store, checkpoint_ref=checkpoint, action="prepare",
        isolated_root=str(destination), operation_id="registered-product-pilot-delivery")
    _save(root / "delivery-preview.json", prepared)
    delegation = prepare_v2_task_delegation(artifact_store_root=store,
        displayed_binding=prepared["displayed_binding"], policy_id=plan["policy_id"],
        authorization_ref=plan["authorization_ref"], allow_build=True)
    if time.time() >= deadline:
        return expired()
    applied = continue_v2_delivery(artifact_store_root=store, checkpoint_ref=checkpoint, action="apply",
        displayed_binding=prepared["displayed_binding"], task_delegation_ref=delegation)
    _save(root / "apply-result.json", applied)
    if applied.get("status") != "applied_in_isolation":
        result = {"status": applied["status"], "delivered": False, "whole_task_delivered": False}
        return {**result, "independent_acceptance": acceptance,
            **_acceptance_boundary(plan, checkpoint, acceptance, result, "independent_delivery_return")}
    if time.time() >= deadline:
        return expired(applied["receipt_ref"])
    built = continue_v2_delivery(artifact_store_root=store, checkpoint_ref=applied["receipt_ref"], action="build",
        operation_id="registered-product-pilot-build", allow_build=True, task_delegation_ref=delegation)
    _save(root / "build-result.json", built)
    if built.get("status") != "built":
        result = {"status": built["status"], "delivered": False, "whole_task_delivered": False,
            "receipt_ref": built.get("receipt_ref")}
        return {**result, "independent_acceptance": acceptance,
            **_acceptance_boundary(plan, checkpoint, acceptance, result, "independent_delivery_return")}
    delivered = read_completed_v2_delivery(artifact_store_root=store, receipt_ref=built["receipt_ref"],
        native_execution_ref=acceptance["native_execution_ref"])
    if (delivered["candidate_source_id"] != acceptance["candidate_source_id"]
            or delivered["native_execution_ref"] != acceptance["native_execution_ref"]):
        raise ValueError("PILOT_DELIVERED_ACCEPTANCE_IDENTITY_CHANGED")
    projection = _acceptance_boundary(plan, checkpoint, acceptance,
        {**delivered, "receipt_ref": built["receipt_ref"], "whole_task_delivered": True}, "independent_delivery_return")
    return {**delivered, "independent_acceptance": acceptance, **projection}


def _read_delivery_projection(plan, process):
    """Consume the frozen child's bound owner summary, never native success flags.

    为什么要有它：验收与交付后的最新运行结果必须回到正常pilot返回值，不能一直保留初始未知字段。
    """
    if (not process or process.get("started") is not True or process.get("timeout") is not False
            or process.get("exit_code") != 0 or not process.get("stdout_ref")):
        return {}
    response = read_bound_json(process["stdout_ref"])
    reference = response["delivery_ref"]
    if Path(reference["path"]).resolve() != (Path(plan["root"]) / "delivery-result.json").resolve():
        raise ValueError("PILOT_DELIVERY_RESULT_OUTSIDE_ARM")
    delivered = read_bound_json(reference)
    summary_ref = delivered.get("outcome_summary_ref")
    if summary_ref is None:
        return {"delivery_ref": reference, "delivery_status": delivered["status"]}
    manifest_path = Path(plan["run_root"]) / "run_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    summary = read_bound_json(summary_ref)
    if (manifest.get("run_id") != plan["run_id"] or summary.get("run_id") != plan["run_id"]
            or summary.get("request_id") != manifest.get("request_id")
            or manifest.get("outcome_summary_ref") != summary_ref):
        raise ValueError("PILOT_DELIVERY_OUTCOME_IDENTITY_CHANGED")
    acceptance = delivered.get("independent_acceptance", {})
    outcome = summary["outcome"]["result"]
    verified = [row for row in outcome.get("independent_acceptance", [])
        if row.get("verification_status") == "verified_independent_acceptance"
        and row.get("verified_judge_ref") == plan.get("evaluator_ref")
        and row.get("native_execution_ref") == acceptance.get("native_execution_ref")
        and row.get("candidate_source_id") == acceptance.get("candidate_source_id")]
    business = (verified[0]["independent_acceptance_passed"] and verified[0]["preservation_suite_passed"]
        if len(verified) == 1 else None)
    if outcome["correct_delivery"] is True and (business is not True or delivered["status"] != "delivered"):
        raise ValueError("PILOT_DELIVERY_OUTCOME_PROOF_MISSING")
    return {"delivery_ref": reference, "delivery_status": delivered["status"],
        "independent_business_result": business, "correct_delivery": outcome["correct_delivery"],
        "run_outcome_ref": summary_ref, "evidence_bundle_ref": _ref(manifest_path),
        "inspection": evidence_locator(execution_config=plan["execution_config_ref"]["path"],
            run_id=plan["run_id"], evidence_roots=acceptance.get("evidence_roots", ())),
        "scope": "normal pilot outcome from original acceptance/delivery owner evidence; missing proofs remain unknown"}


def seal_stopped_process(plan, process_ref, *, plan_ref):
    """Seal only the known completed prefix; never resume or call a model.

    为什么要有它：外层硬停止不能跳过过程经历；缺失或歧义只保留缺口，不能猜测最新任务或重发动作。
    """
    if "platform_ref" not in plan or not plan.get("run_root") or not plan.get("run_id"):
        return {"status": "not_applicable", "model_calls": 0}
    try:
        from src.mod_agent.task_agent_v2_experience import seal_saved_public_episode
        from src.mod_agent.task_agent_v2_state import _no_links, load_v2_artifact

        if read_bound_json(plan_ref) != plan:
            raise ValueError("STOP_PLAN_CHANGED")
        process_path = Path(plan["root"]) / "execution/process.json"
        _no_links(process_path)
        if Path(process_ref["path"]).resolve(strict=True) != process_path.resolve(strict=True):
            raise ValueError("STOP_PROCESS_OUTSIDE_ARM")
        process = read_bound_json(process_ref)
        timeout = process.get("timeout") is True or process.get("status") == "timed_out"
        failed = process.get("exit_code") not in (None, 0)
        if not timeout and not failed:
            return {"status": "not_required", "model_calls": 0}
        if (process.get("started") is not True or process.get("argv") != plan["command"]
                or Path(process.get("cwd", "")).resolve(strict=True) != Path(plan["workspace"]).resolve(strict=True)):
            raise ValueError("STOP_PROCESS_EXECUTION_CHANGED")
        run_root = Path(plan["run_root"]).absolute()
        _no_links(run_root)
        if not run_root.resolve(strict=True).is_relative_to(Path(plan["root"]).resolve(strict=True)):
            raise ValueError("STOP_RUN_OUTSIDE_ARM")
        manifest_path = run_root / "run_manifest.json"
        _no_links(manifest_path)
        manifest = json.loads(manifest_path.read_bytes())
        if manifest.get("run_id") != plan["run_id"]:
            raise ValueError("STOP_RUN_IDENTITY_CHANGED")
        store = run_root / "a"
        pointers_root = store / "v2/session-checkpoints"
        _no_links(pointers_root)
        pointers = list(pointers_root.glob("*.json"))
        if len(pointers) != 1:
            raise ValueError("STOP_CHECKPOINT_MISSING_OR_AMBIGUOUS")
        _no_links(pointers[0])
        checkpoint_ref = json.loads(pointers[0].read_bytes())["checkpoint_ref"]
        checkpoint = load_v2_artifact(store, checkpoint_ref)
        details = checkpoint["details"]
        if details.get("run_id") != plan["run_id"] or details.get("request_id") != manifest.get("request_id"):
            raise ValueError("STOP_CHECKPOINT_IDENTITY_CHANGED")
        stop = {"schema": "task-agent-process-stop.v1", "checkpoint_ref": checkpoint_ref,
            "task_contract_ref": checkpoint["task_contract_ref"], "run_id": plan["run_id"],
            "request_id": manifest["request_id"], "stop_kind": "timed_out" if timeout else "process_failed",
            "status": process.get("status"), "exit_code": process.get("exit_code"), "source_ref": process_ref,
            "plan_ref": plan_ref,
            "model_calls": 0, "resumed": False}
        stop_path = run_root / "process-stops" / (canonical_hash(stop) + ".json")
        _no_links(stop_path)
        stop_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with stop_path.open("x", encoding="utf-8") as stream:
                json.dump(stop, stream, ensure_ascii=False, indent=2)
        except FileExistsError:
            if json.loads(stop_path.read_bytes()) != stop:
                raise ValueError("STOP_RECORD_CHANGED") from None
        stop_ref = _ref(stop_path)
        episode_ref = seal_saved_public_episode(artifact_store_root=store,
            checkpoint_ref=checkpoint_ref, stop_ref=stop_ref)
        from src.mod_agent.run_outcome_finalization import finalize_continuation
        terminal_status = "timed_out" if timeout else "process_failed"
        finalized = finalize_continuation(artifact_store_root=store,
            event="process_timed_out" if timeout else "process_failed", checkpoint_ref=checkpoint_ref,
            result={"status": terminal_status, "run_id": plan["run_id"],
                "request_id": manifest["request_id"], "new_task_created": False,
                "replayed": False, "whole_task_delivered": False,
                "v2_checkpoint_ref": checkpoint_ref})
        return {"status": "sealed", "episode_ref": episode_ref, "stop_ref": stop_ref,
            "model_calls": 0, "resumed": False, **finalized}
    except Exception as error:
        return {"status": "unavailable", "error_type": type(error).__name__, "reason": str(error),
            "model_calls": 0, "resumed": False}


def run(pilot_ref, arm, *, native_admission_ref=None):
    pilot = read_bound_json(pilot_ref)
    plan_ref = pilot["plans"][arm]
    plan = read_bound_json(plan_ref)
    _verify(plan["configuration_ref"])
    _verify(plan["controller_ref"])
    config = read_bound_json(plan["configuration_ref"])
    registered_model = local_model_endpoint(config)
    grace = finalization_grace_seconds(plan, plan["wall_seconds"])
    if grace != finalization_grace_seconds(config, plan["wall_seconds"]):
        raise ValueError("PILOT_FINALIZATION_GRACE_CHANGED")
    for key in configuration_keys(config):
        _verify(config[key])
    native = native_reference_profile(config)
    root = Path(plan["root"])
    if (root / "started.json").exists() or source_snapshot(plan["source_root"]) != plan["source_before"]:
        raise ValueError("ALREADY_STARTED_OR_SOURCE_CHANGED")
    for previous in pilot["order"][:pilot["order"].index(arm)]:
        if not (Path(pilot["plans"][previous]["path"]).parent / "result.json").is_file():
            raise ValueError("SERIAL_ARM_ORDER_REQUIRED")
    if pilot.get("mode") == "strategy_pair":
        verify_strategy_trials(plan["prepared_ref"])
    if "platform_ref" in plan:
        FrozenExecution(plan["platform_ref"]).verify_files()
        for reference in plan["bound_inputs"]:
            _verify(reference)
        # Scope: Task Agent product arms only; native Codex has its separately validated command below.
        # 为什么要有它：签名plan也不能把冻结Task Run child替换为另一条执行路径或未验证bootstrap。
        if native is None and plan.get("command") != frozen_task_run_command(plan["platform_ref"]):
            raise ValueError("PILOT_TASK_RUN_COMMAND_CHANGED")
    external = external_pilot_profile(config)
    if native is not None:
        # 为什么要有它：实际派发须复核冻结的权限、二进制及公开输入；元数据验证不派发模型，也不从环境继承另一提供方。
        if pilot.get("mode") != "native_reference" or arm != NATIVE_ARM or plan.get("native_reference_profile_ref") != config["native_reference_profile_ref"]:
            raise ValueError("NATIVE_REFERENCE_PLAN_CHANGED")
        profile = CSharpRepositoryProfile(config["public_profile_ref"])
        profile.bind(plan["source_root"])
        qualification = read_bound_json(config["qualification_ref"])
        deny = native_denied_roots(config, native, Path(config["root"]).resolve(), qualification)
        expected_command = native_codex_command(config["codex_executable_ref"]["path"], plan["workspace"],
            root / "last-message.txt", deny, profile.data, native,
            native_user_config_ref=config["native_user_config_ref"], native_shell_ref=config["native_shell_ref"],
            enforce_command_limit=False)
        expected_command, _ = native_permission_profile(expected_command, native, reference=plan.get("native_permission_profile_ref"))
        _verify(plan["native_permission_profile_archive_ref"])
        if plan["native_permission_profile_archive_ref"]["sha256"] != plan["native_permission_profile_ref"]["sha256"]:
            raise ValueError("NATIVE_REFERENCE_PERMISSION_ARCHIVE_CHANGED")
        if (plan["command"] != expected_command or plan["allowed_edit_paths"] != profile.data["allowed_edit_paths"]
                or plan.get("product_kind") != "native_codex_reference" or plan["environment"] != config["environment"]
                or plan.get("native_user_configuration") != native_user_configuration(config["native_user_config_ref"], native)
                or plan.get("native_shell_ref") != config["native_shell_ref"]
                or plan.get("native_runtime_refs") != [_ref(REPO / "scripts/run_benchmark_arm.py"), profile.data["dotnet_ref"], config["native_shell_ref"]]):
            raise ValueError("NATIVE_REFERENCE_PLAN_CHANGED")
        for reference in [plan["common_request_ref"], *plan["public_material_refs"], *plan["native_runtime_refs"]]:
            _verify(reference)
        if "native_diagnostic_preparation_ref" in plan:
            _verify(plan["native_diagnostic_preparation_ref"])
            for reference in [*plan["native_expected_refs"], *plan.get("native_received_seed_refs", [])]:
                _verify(reference)
        if Path(plan["prompt_path"]).resolve() != Path(plan["common_request_ref"]["path"]).resolve():
            raise ValueError("NATIVE_REFERENCE_PROMPT_CHANGED")
        if not isinstance(native_admission_ref, dict):
            raise ValueError("NATIVE_BACKEND_ADMISSION_REQUIRED")
        require_native_backend_admission(native_admission_ref, plan_ref=plan_ref,
            permission_profile_ref=plan["native_permission_profile_ref"],
            configuration_identity=plan_ref["sha256"])
    elif external is not None:
        if plan.get("external_profile_ref") != config["external_profile_ref"]:
            raise ValueError("PILOT_EXTERNAL_PROFILE_BINDING_CHANGED")
        external_pilot_identity(external, plan["model_identity"])
    else:
        if "external_profile_ref" in plan:
            raise ValueError("PILOT_EXTERNAL_PROFILE_BINDING_CHANGED")
        model = plan.get("model_endpoint", {"base_url": "http://127.0.0.1:11434", "model": MODEL, "digest": DIGEST})
        # 为什么要有它：重算plan哈希不能替换已登记的模型或端点，身份查询前须复核原配置绑定。
        if config.get("mode") != "strategy_pair" and model != registered_model:
            raise ValueError("PILOT_LOCAL_MODEL_BINDING_CHANGED")
        if read_ollama_model_identity(model["base_url"], model["model"])["digest"] != model["digest"]:
            raise ValueError("MODEL_CHANGED")
    clock, utc = time.monotonic(), time.time()
    deadline, deadline_utc = clock + plan["wall_seconds"], utc + plan["wall_seconds"]
    for inherited in (os.environ.get("REPOFORGE_TASK_DEADLINE_UTC"),
            plan["environment"].get("REPOFORGE_TASK_DEADLINE_UTC")):
        if inherited is not None:
            value = float(inherited)
            if not math.isfinite(value):
                raise ValueError("INHERITED_DEADLINE_INVALID")
            deadline_utc = min(deadline_utc, value)
    deadline = clock + (deadline_utc - utc)
    if deadline <= clock:
        raise ValueError("INHERITED_DEADLINE_EXHAUSTED")
    task_deadline_utc = deadline_utc - grace
    if task_deadline_utc <= utc:
        raise ValueError("PILOT_TASK_WINDOW_EXHAUSTED")
    started = {"plan_ref": plan_ref, "deadline_utc": deadline_utc,
        "task_deadline_utc": task_deadline_utc, "finalization_grace_seconds": grace,
        **({"run_id": plan["run_id"]} if "run_id" in plan else {}),
        **({"native_admission_ref": native_admission_ref} if native is not None else {}),
        "human_active_seconds": None, "technical_hint_or_patch": False, "scope": "one registered attempt; no automatic retry"}
    # 为什么要有它：同一臂的并发派发也不能通过先检查后覆盖的竞态获得第二次执行。
    with (root / "started.json").open("x", encoding="utf-8") as stream:
        json.dump(started, stream, ensure_ascii=False, indent=2)
    environment = {**os.environ, **plan["environment"], "PYTHONUTF8": "1", "DOTNET_CLI_UI_LANGUAGE": "en-US",
                   "REPOFORGE_TASK_DEADLINE_UTC": str(deadline_utc)}
    if native is not None:
        environment = native_reference_environment(environment, native, workspace=plan["workspace"])
    process = execute(plan["command"], cwd=plan["workspace"], stdin_path=plan.get("prompt_path"),
        output=root / "execution", deadline=deadline, environment=environment,
        **({"task_deadline_utc": task_deadline_utc} if grace else {}))
    task_run_execution = None
    if ("platform_ref" in plan and process.get("started") is True and process.get("exit_code") == 0
            and process.get("timeout") is False):
        task_run_execution = _task_run_process_result(process, plan)
    delivery_process = None
    if ("platform_ref" in plan and not process.get("timeout") and deadline > time.monotonic()
            and task_run_execution is not None and task_run_execution["status"] in {
                "awaiting_approval", "awaiting_delivery", "candidate_ready"}):
        delivery_process = execute([sys.executable, "-B", str(Path(plan["platform_ref"]["path"]).parent /
            "scripts/run_repository_product_pilot.py"), "deliver", "--reference", plan_ref["path"], "--sha256", plan_ref["sha256"]],
            cwd=plan["workspace"], stdin_path=None, output=root / "delivery-process", deadline=deadline, environment=environment)
    after = source_snapshot(plan["source_root"])
    changed = sorted(path for path in after.keys() | plan["source_before"].keys() if after.get(path) != plan["source_before"].get(path))
    forbidden = [path for path in changed if path not in plan["allowed_edit_paths"]]
    process_ref = _ref(root / "execution/process.json")
    facts = {"plan_ref": plan_ref, "process_ref": process_ref,
        "delivery_process": delivery_process, "changed_source_paths": changed, "forbidden_source_changes": forbidden,
        "source_after": after, "task_wall_seconds": time.monotonic() - clock,
        "independent_business_result": None, "correct_delivery": None,
        "scope": "execution facts only; native claims do not prove independent acceptance or same-version delivery"}
    try:
        facts.update(_read_delivery_projection(plan, delivery_process))
    except (OSError, ValueError, TypeError, KeyError) as error:
        # 为什么要有它：收尾读取失败保留原执行事实和未知结果，不吞掉已经发生的任务与交付。
        facts["delivery_projection_error"] = {"type": type(error).__name__, "message": str(error)}
    if task_run_execution is not None:
        # Scope: pilot aggregates the shared interface's references and does not reinterpret run_result fields.
        # 为什么要有它：评测adapter必须消费唯一Run Outcome/Evidence Bundle，不能成为第二个结果所有者。
        facts["task_run_execution"] = {**task_run_execution,
            **{key: facts[key] for key in ("run_outcome_ref", "evidence_bundle_ref") if key in facts}}
    if arm in {ORDER[0], NATIVE_ARM} and process.get("started"):
        facts["native_events_ref"] = _save(root / "native-events.json", codex_events(process["stdout_ref"]["path"]))
    if native is not None:
        facts.update(product_kind="native_codex_reference", task_agent_success=None, experience_comparison=None,
            native_admission_ref=native_admission_ref,
            credential_values_recorded=False, authentication="existing ChatGPT login",
            provider_send_count=None, scope="native Codex reference execution; independent judge remains required; not RepoForge TaskAgent or B/B+")
        changed_expected = []
        for reference in plan.get("native_expected_refs", []):
            try:
                _verify(reference)
            except (ValueError, OSError):
                changed_expected.append(reference)
        facts["native_expected_copy_changes"] = changed_expected
    # 为什么要有它：先保存已发生的进程与源码事实；经历封存失败不能吞掉本次执行结果。
    facts["execution_facts_ref"] = _save(root / "execution-facts.json", facts)
    facts["process_episode"] = seal_stopped_process(plan, process_ref, plan_ref=plan_ref)
    print(json.dumps({"result_ref": _save(root / "result.json", facts)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("freeze", "run", "deliver"))
    parser.add_argument("--reference", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--arm", choices=(*ORDER, NATIVE_ARM, "B", "B+"))
    parser.add_argument("--native-admission-reference")
    parser.add_argument("--native-admission-sha256")
    args = parser.parse_args()
    reference = {"path": args.reference, "sha256": args.sha256}
    if args.mode == "freeze":
        freeze(reference)
    elif args.mode == "run":
        if args.arm is None:
            parser.error("--arm required for run")
        if bool(args.native_admission_reference) != bool(args.native_admission_sha256):
            parser.error("both native admission reference and sha256 are required")
        native_admission = ({"path": args.native_admission_reference, "sha256": args.native_admission_sha256}
            if args.native_admission_reference else None)
        run(reference, args.arm, native_admission_ref=native_admission)
    else:
        result = deliver(reference)
        plan = read_bound_json(reference)
        print(json.dumps({"delivery_ref": _save(Path(plan["root"]) / "delivery-result.json", result)}))


if __name__ == "__main__":
    main()
