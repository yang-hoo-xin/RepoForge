"""Prepare a local .NET repository for the existing RepoForge Task Run entry."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from xml.etree import ElementTree

from scripts.dsh_run_request import validate_product_profile
from src.mod_agent.domain.csharp_repository_backend import CSharpRepositoryProfile
from src.mod_agent.domain.full_project_compilation import _ref


_SETTINGS = Path(__file__).resolve().parents[1] / "config/settings.yaml"
_REVIEWED_PROFILE_HELP = "For other layouts, use a reviewed CSharpRepositoryProfile with the existing Task Run entry."


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _check_project_references(root: Path, projects: list[Path]) -> None:
    visited = set()
    while projects:
        project = projects.pop()
        if project in visited:
            continue
        visited.add(project)
        for item in ElementTree.parse(project).iter():
            include = item.get("Include") if item.tag.rsplit("}", 1)[-1] == "ProjectReference" else None
            if include is None:
                continue
            normalized = include.replace("\\", "/")
            if (not normalized or PurePosixPath(normalized).is_absolute() or PureWindowsPath(include).drive
                    or any(char in include for char in '$@%*?;"<>|')):
                raise ValueError(f"Cannot verify ProjectReference {include!r} in {project}. {_REVIEWED_PROFILE_HELP}")
            reference = (project.parent / normalized).resolve()
            # 为什么要有它：常规项目引用可在运行 SDK 前核对；本检查只覆盖此处读到的字面 ProjectReference。
            if not reference.is_relative_to(root) or not reference.is_file():
                raise ValueError(f"ProjectReference {include!r} in {project} must resolve to a file in {root}. "
                                 + _REVIEWED_PROFILE_HELP)
            projects.append(reference)


def _test_config(report_format: str) -> tuple[list[str], str]:
    if report_format == "json_assertions":
        return ["run", "--project", "{test_project}", "--configuration", "{configuration}", "--", "{report_path}"], "checks.json"
    return ["test", "{test_project}", "--configuration", "{configuration}",
            "--logger", "trx;LogFileName={report_path}"], "checks.trx"


def prepare_pilot(*, repo: Path, dotnet: Path, project: str, test_project: str, nuget_config: str,
                  edit: list[str], artifact: list[str], output: Path, settings: Path, model: str,
                  ollama_url: str, configuration: str, timeout: int, model_calls: int,
                  report_format: str, allow_build: bool, tool_menu_mode: str = "full",
                  external_tools: Path | None = None, static_analysis: bool = False,
                  reproduction_test: str | None = None, reproduction_name: str | None = None,
                  observation_bytes: int = 32768) -> Path:
    source, sdk, settings = (path.resolve(strict=True) for path in (repo, dotnet, settings))
    output = output.resolve()
    if not source.is_dir() or not sdk.is_file() or not settings.is_file():
        raise ValueError("Select an existing repository directory, dotnet executable and settings file.")
    if output.exists() or output.is_relative_to(source):
        raise ValueError("Choose a new pilot output directory outside the repository.")
    if not output.parent.is_dir():
        raise ValueError(f"The parent of the pilot output directory must exist: {output.parent}")
    if Path(project).suffix != ".csproj":
        raise ValueError(f"The pilot expects an SDK-style .csproj: {project}. {_REVIEWED_PROFILE_HELP}")

    test_command, report = _test_config(report_format)
    if bool(reproduction_test) != bool(reproduction_name) or reproduction_test and report_format != "trx":
        raise ValueError("Select both a public test name and operation name for a TRX repository profile")
    if type(observation_bytes) is not int or observation_bytes <= 0:
        raise ValueError("Observation byte budget must be positive")
    if reproduction_test:
        test_command.extend(["--filter", "FullyQualifiedName=" + reproduction_test])
    profile = {"profile_version": "csharp_repository_profile_v1", "dotnet_ref": _ref(sdk),
               "project_path": project, "test_project_path": test_project, "nuget_config_path": nuget_config,
               "configuration": configuration, "allowed_edit_paths": edit, "expected_artifacts": artifact,
               "test_command": test_command, "test_report": {"format": report_format, "path": report},
               "timeout_seconds": timeout}
    if static_analysis:
        profile["build_properties"] = {"EnableNETAnalyzers": "true", "RunAnalyzersDuringBuild": "true"}
    if reproduction_test:
        profile["public_reproduction"] = {"operation": reproduction_name, "test": reproduction_test}
    worker = {"schema_version": "patch_worker_configuration_v1", "enable_recovery_loop": False,
              "behavior_evaluator": None, "tool_surface": "intent-v2", "tool_menu_mode": tool_menu_mode,
              "policy": {"model_call_budget_policy": "task_total_only", "max_total_model_turns": model_calls,
                         "max_tool_rounds": model_calls, "max_observation_bytes": observation_bytes}}

    if external_tools:
        worker["external_tools_ref"] = _ref(external_tools.resolve(strict=True))

    def arguments(file_root: Path) -> list[str]:
        # 为什么要有它：--edit 明示的单文件用于隔离候选，Build 另由用户开启，正式 Apply 沿用原有延后批准。
        argv = ["--target-project", str(source), "--workspace-root", str(output / "runs"), "--settings", str(settings),
                "--repository-profile", str(file_root / "repository-profile.json"), "--local-ollama",
                "--ollama-model", model, "--ollama-base-url", ollama_url, "--ollama-context-window", "65536",
                "--ollama-max-output-tokens", "2048", "--model-call-budget-policy", "task_total_only",
                "--task-model-call-limit", str(model_calls), "--source-retrieval", "rg_live", "--defer-approval",
                "--confirm-isolated-write", "--technical-executor", "task_agent", "--task-agent-protocol", "v2",
                "--constraint-policy", "source_priority_v1", "--patch-worker-config", str(file_root / "worker.json"),
                "--task-agent-edit-paths", json.dumps(edit, ensure_ascii=False)]
        return [*argv, "--allow-build"] if allow_build else argv

    with tempfile.TemporaryDirectory(prefix="repoforge-profile-", dir=output.parent) as temporary:
        staging = Path(temporary) / "pilot"
        staging.mkdir()
        profile_path = staging / "repository-profile.json"
        _write_json(profile_path, profile)
        CSharpRepositoryProfile.load(profile_path).bind(source)
        _check_project_references(source, [(source / path).resolve() for path in (project, test_project)])
        _write_json(staging / "worker.json", worker)
        execution = staging / "execution.json"
        _write_json(execution, {"arguments": arguments(staging)})
        validate_product_profile(execution_config=str(execution), description="Local repository pilot preflight",
                                 allow_goal_selection=True)
        # 为什么要有它：先用现有入口校验草稿，再发布一套引用最终路径的完整配置。
        _write_json(execution, {"arguments": arguments(output)})
        staging.rename(output)
    return output / "execution.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Existing source repository directory")
    parser.add_argument("--dotnet", type=Path, required=True, help="Existing local dotnet executable")
    parser.add_argument("--project", required=True, help="Repository-relative SDK-style .csproj")
    parser.add_argument("--test-project", required=True, help="Repository-relative .csproj for separate tests")
    parser.add_argument("--nuget-config", required=True, help="Repository-relative NuGet config to use unchanged")
    parser.add_argument("--edit", action="append", required=True, help="An existing .cs file to permit in isolated edits. Repeat per file.")
    parser.add_argument("--artifact", action="append", required=True, help="Expected repository-relative build artifact. Repeat per file.")
    parser.add_argument("--output", type=Path, required=True, help="A new directory outside the repository")
    parser.add_argument("--settings", type=Path, default=_SETTINGS, help="RepoForge settings file (default: shipped config/settings.yaml)")
    parser.add_argument("--model", default="qwen3:4b-instruct", help="Name of the model already available in local Ollama")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434", help="Ollama loopback HTTP endpoint")
    parser.add_argument("--configuration", default="Release")
    parser.add_argument("--timeout", type=int, default=120, help="Seconds per SDK build/check")
    parser.add_argument("--model-calls", type=int, default=18)
    parser.add_argument("--observation-bytes", type=int, default=32768)
    parser.add_argument("--reproduction-test", help="Fully qualified public test for a dedicated pilot test project")
    parser.add_argument("--reproduction-name", help="Public description of the observed behavior")
    parser.add_argument("--tool-menu-mode", choices=("full", "on_demand"), default="full")
    parser.add_argument("--external-tools", type=Path, help="Host-selected, hash-bound repository connector registration")
    parser.add_argument("--static-analysis", action="store_true", help="Run SDK .NET analyzers during an authorized build using the repository's analysis policy")
    parser.add_argument("--report-format", choices=("trx", "json_assertions"), default="trx")
    parser.add_argument("--allow-build", action="store_true", help="Authorize isolated SDK build and tests for the trusted repository")
    try:
        print(prepare_pilot(**vars(parser.parse_args(argv))))
    except (ValueError, OSError, ElementTree.ParseError) as error:
        print(f"Repository pilot preflight failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
