"""DSH starts the real product owner and stops at its original approval boundary."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import socket
import stat
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from scripts import dsh_run_request as bridge
from src.mod_agent import cli, local_entry
from tests.unit.test_mod_agent_cli import _formal_coverage_model_response


@pytest.fixture
def execution_config(tmp_path):
    limits = tmp_path / "limits.json"
    limits.write_text(json.dumps({
        "requirement_projection": 2, "requirement_findings": 2,
        "planning": 1, "initial_patch": 2, "repair": 2,
    }), encoding="utf-8")
    arguments = [
        "--target-project", str(tmp_path / "Example"),
        "--workspace-root", str(tmp_path / "runs"),
        "--settings", str(Path("config/settings.yaml").resolve()),
        "--local-ollama", "--ollama-model", "qwen3:4b-instruct",
        "--ollama-context-window", "32768", "--ollama-timeout-seconds", "600",
        "--task-model-call-limit", "9", "--stage-model-call-limits", str(limits),
        "--model-call-budget-policy", "stage_and_total",
        "--defer-approval", "--confirm-isolated-write", "--allow-build",
    ]
    config = tmp_path / "execution.json"
    config.write_text(json.dumps({"arguments": arguments}), encoding="utf-8")
    return config


def _arguments(config, transform):
    value = json.loads(config.read_text(encoding="utf-8"))
    value["arguments"] = transform(value["arguments"])
    config.write_text(json.dumps(value), encoding="utf-8")


def _call(config, description, monkeypatch):
    monkeypatch.setattr(bridge.sys, "stdin", io.TextIOWrapper(io.BytesIO(description.encode("utf-8"))))
    return bridge.main(["--execution-config", str(config)])


@pytest.mark.parametrize("missing", [None, "request", "initial_task_authority_status",
    "initial_task_binding_status", "wrong_request"])
def test_task_run_failure_without_candidate_returns_completed(execution_config, monkeypatch, missing):
    def invoke(argv):
        parsed = cli.build_parser().parse_args(argv)
        run_root = Path(parsed.workspace_root) / parsed.run_id
        continuation = run_root / "run-continuations/failure.json"
        continuation.parent.mkdir(parents=True)
        continuation.write_text(json.dumps({"schema": "run_outcome_boundary_v1",
            "run_id": parsed.run_id, "request_id": parsed.request_id,
            "status": "blocked", "result": {"status": "blocked"}}), encoding="utf-8")
        boundary_ref = bridge._file_ref(continuation)
        outcome_path = run_root / "run-outcomes/failure.json"
        outcome_path.parent.mkdir()
        outcome_path.write_text(json.dumps({"schema": "run_outcome_summary_v1",
            "run_id": parsed.run_id, "request_id": parsed.request_id,
            "boundary_refs": [boundary_ref], "outcome": {}}), encoding="utf-8")
        outcome_ref = bridge._file_ref(outcome_path)
        terminal = run_root / "run_failure.json"
        terminal.write_text(json.dumps({"run_id": parsed.run_id,
            "request_id": parsed.request_id, "status": "blocked"}), encoding="utf-8")
        manifest = {"run_id": parsed.run_id,
            "request_id": parsed.request_id, "status": "blocked",
            "request": "Controlled failed task", "initial_task_authority_status": "not_established",
            "initial_task_binding_status": "source_revision_only",
            "terminal_record": bridge._file_ref(terminal), "outcome_summary_ref": outcome_ref}
        if missing == "wrong_request":
            manifest["request"] = "Forged different intent"
        elif missing is not None:
            manifest.pop(missing)
        (run_root / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        result = {"status": "blocked", "run_id": parsed.run_id,
            "request_id": parsed.request_id, "outcome_summary_ref": outcome_ref}
        return 2, result, json.dumps(result)

    monkeypatch.setattr(bridge, "_invoke_product", invoke)
    command = bridge.OpenTaskRun(
        execution_config_ref=bridge._file_ref(execution_config), intent="Controlled failed task")
    if missing is not None:
        with pytest.raises(ValueError, match=("INTENT_CHANGED" if missing in {"request", "wrong_request"}
                else "PREAUTHORITY_EVIDENCE_REQUIRED")):
            bridge.execute_task_run(command)
        return
    completed = bridge.execute_task_run(command)

    assert isinstance(completed, bridge.TaskRunCompleted)
    assert completed.status == "blocked"
    assert json.loads(Path(completed.evidence_bundle_ref["path"]).read_text(encoding="utf-8"))["status"] == "blocked"


def _dependency_api_config(execution_config):
    from tests.unit.test_dependency_api_config import configuration
    from tests.unit.test_local_entry import _game_folder_binding, _game_folder_dependency

    path, inspector = configuration(execution_config.parent)
    dependency = _game_folder_dependency(execution_config.parent)
    binding = execution_config.parent / "dependency.json"
    binding.write_text(json.dumps(_game_folder_binding(dependency).to_dict()), encoding="utf-8")
    _arguments(execution_config, lambda values: [*values,
        "--game-folder-build-binding", str(binding), "--dependency-api-config", str(path)])
    return path, inspector


@pytest.mark.parametrize("changed", ["config", "inspector"])
def test_prepared_dependency_api_binding_rejects_drift(execution_config, changed):
    path, inspector = _dependency_api_config(execution_config)
    selected = bridge.prepare_new_task(execution_config=str(execution_config), description="change Load")
    document = json.loads(Path(selected).read_text(encoding="utf-8"))
    assert document["dependency_api_binding"]["configuration_ref"] == bridge._file_ref(path)
    assert bridge.build_product_argv(execution_config=selected, description="change Load")
    if changed == "config":
        value = json.loads(path.read_text(encoding="utf-8"))
        value["max_method_inspections"] = 2
        path.write_text(json.dumps(value), encoding="utf-8")
    else:
        inspector.write_bytes(b"changed")
    with pytest.raises(ValueError, match="CHANGED"):
        bridge.build_product_argv(execution_config=selected, description="change Load")


def test_dependency_api_context_detects_valid_config_drift(execution_config):
    from scripts.dsh_request_routing import routing_context

    path, _ = _dependency_api_config(execution_config)
    before = routing_context(execution_config=str(execution_config))
    value = json.loads(path.read_text(encoding="utf-8"))
    value["max_method_inspections"] = 2
    path.write_text(json.dumps(value), encoding="utf-8")
    after = routing_context(execution_config=str(execution_config))
    assert before[0] == after[0]
    assert before[1]["dependency_api"] != after[1]["dependency_api"]


def _repository_config(execution_config):
    from tests.unit.test_csharp_repository_backend import _profile

    profile, source = _profile(execution_config.parent / "repository")
    def select(arguments):
        arguments[arguments.index("--target-project") + 1] = str(source)
        return [*arguments, "--repository-profile", profile.reference["path"]]
    _arguments(execution_config, select)
    return profile


def _registered_platform_template(execution_config):
    def select(arguments):
        selected = list(arguments)
        if "--target-project" in selected:
            index = selected.index("--target-project")
            del selected[index:index + 2]
        for option in ("--repository-profile", "--task-agent-edit-paths"):
            if option in selected:
                index = selected.index(option)
                del selected[index:index + 2]
        additions = {
            "--technical-executor": "task_agent",
            "--task-agent-protocol": "v2",
            "--constraint-policy": "source_priority_v1",
            "--source-retrieval": "rg_live",
        }
        for option, value in additions.items():
            if option not in selected:
                selected.extend([option, value])
        policy = selected.index("--model-call-budget-policy") + 1
        selected[policy] = "task_total_only"
        return selected
    _arguments(execution_config, select)
    return execution_config


def _registered_task_profile(root, variant):
    from src.mod_agent.domain.csharp_repository_backend import CSharpRepositoryProfile
    from tests.unit.test_csharp_repository_backend import _profile

    profile, source = _profile(root, target_framework="net7.0" if variant == "one" else "net8.0")
    if variant == "two":
        shutil.move(source / "Library", source / "Engine")
        project = source / "tests/Tests.csproj"
        project.write_text(project.read_text(encoding="utf-8").replace(
            "../Library/Library.csproj", "../Engine/Library.csproj"), encoding="utf-8")
        data = profile.data
        data.update({
            "project_path": "Engine/Library.csproj",
            "configuration": "Debug",
            "allowed_edit_paths": ["Engine/Arithmetic.cs"],
            "expected_artifacts": ["Engine/bin/Debug/net8.0/Library.dll"],
            "test_command": ["test", "{test_project}", "--configuration", "{configuration}",
                             "--logger", "trx;LogFileName={report_path}"],
            "test_report": {"path": "results/tests.trx", "format": "trx"},
        })
        Path(profile.reference["path"]).write_text(json.dumps(data), encoding="utf-8")
        profile = CSharpRepositoryProfile.load(profile.reference["path"])
    return profile, source


def _registered_repository_task(execution_config, *, task_id="task-one", problem="Correct behavior.",
                                variant="one"):
    _registered_platform_template(execution_config)
    profile, source = _registered_task_profile(execution_config.parent / ("repository-" + task_id), variant)
    problem_path = execution_config.parent / f"{task_id}-problem.txt"
    problem_path.write_text(problem, encoding="utf-8")
    task_path = execution_config.parent / f"{task_id}.json"
    task_path.write_text(json.dumps({
        "schema": "registered-windows-dotnet-repository-task.v1",
        "task_id": task_id,
        "task_type": "windows_dotnet_repository",
        "source_root": str(source),
        "problem_ref": bridge._file_ref(problem_path),
        "execution_config_ref": bridge._file_ref(execution_config),
        "repository_profile_ref": profile.reference,
        "authorization": {
            "allowed_edit_paths": profile.data["allowed_edit_paths"],
            "isolated_write": True,
            "repository_build_test": True,
            "original_source_apply": False,
        },
    }), encoding="utf-8")
    return task_path, profile


@pytest.mark.parametrize(("task_id", "problem", "variant"), [
    ("task-one", "Correct the first repository behavior.", "one"),
    ("task-two", "Correct the second repository behavior.", "two"),
])
def test_registered_windows_dotnet_task_prepares_once_and_dispatches_bound_config(
        execution_config, monkeypatch, task_id, problem, variant):
    task_path, _profile = _registered_repository_task(
        execution_config, task_id=task_id, problem=problem, variant=variant)

    command = bridge.prepare_registered_repository_task(str(task_path))
    prepared_ref = command.execution_config_ref
    prepared = json.loads(Path(prepared_ref["path"]).read_text(encoding="utf-8"))
    binding_ref = prepared["registered_repository_task_binding"]
    binding = json.loads(Path(binding_ref["path"]).read_text(encoding="utf-8"))
    assert binding["task_id"] == task_id
    assert binding["problem_ref"] == bridge._file_ref(
        task_path.parent / f"{task_id}-problem.txt")
    policy = binding["execution_policy"]
    assert policy["host_platform"] == "windows"
    assert policy["environment_name_comparison"] == "case_insensitive"
    assert {"DOTNET_CLI_HOME", "PATH"} <= set(policy["protected_environment_names"])

    monkeypatch.setattr(bridge, "prepare_new_task",
                        lambda **_kwargs: pytest.fail("prepared binding must not allocate again"))
    dispatched = []
    monkeypatch.setattr(bridge, "_invoke_product",
                        lambda argv: (dispatched.append(argv), (_ for _ in ()).throw(
                            RuntimeError("CONTROLLED_DISPATCH")))[1])
    with pytest.raises(RuntimeError, match="CONTROLLED_DISPATCH"):
        bridge.execute_task_run(command)

    assert len(dispatched) == 1
    parsed = cli.build_parser().parse_args(dispatched[0])
    assert parsed.run_id in prepared["arguments"]
    assert parsed.technical_executor == "task_agent" and parsed.task_agent_protocol == "v2"
    assert parsed.target_project == json.loads(task_path.read_text(encoding="utf-8"))["source_root"]
    assert parsed.repository_profile == _profile.reference["path"]
    assert parsed.registered_task_binding == binding_ref["path"]
    assert command.execution_config_ref == prepared_ref


def test_two_distinct_repository_tasks_share_one_platform_template(execution_config):
    template = _registered_platform_template(execution_config)
    first_path, first_profile = _registered_repository_task(
        template, task_id="layout-one", variant="one")
    second_path, second_profile = _registered_repository_task(
        template, task_id="layout-two", variant="two")

    first = bridge.prepare_registered_repository_task(str(first_path))
    second = bridge.prepare_registered_repository_task(str(second_path))
    _, first_options = bridge._configuration_arguments(first.execution_config_ref["path"])
    _, second_options = bridge._configuration_arguments(second.execution_config_ref["path"])

    assert first_options["--target-project"] != second_options["--target-project"]
    assert first_options["--repository-profile"] == first_profile.reference["path"]
    assert second_options["--repository-profile"] == second_profile.reference["path"]
    assert first_profile.data["project_path"] != second_profile.data["project_path"]
    assert first_profile.data["test_command"] != second_profile.data["test_command"]
    assert json.loads(first_path.read_text())["execution_config_ref"] == json.loads(
        second_path.read_text())["execution_config_ref"]


@pytest.mark.parametrize(("mutation", "error"), [
    ("missing", "SHAPE_INVALID"),
    ("edit_scope", "EDIT_SCOPE_CHANGED"),
    ("effects", "AUTHORIZATION_INVALID"),
    ("template_task_specific", "TEMPLATE_TASK_OPTIONS"),
    ("allocated", "TEMPLATE_ALREADY_ALLOCATED"),
])
def test_registered_windows_dotnet_task_rejects_invalid_data_before_allocation(
        execution_config, mutation, error):
    task_path, _profile = _registered_repository_task(execution_config)
    task = json.loads(task_path.read_text(encoding="utf-8"))
    if mutation == "missing":
        task.pop("problem_ref")
    elif mutation == "edit_scope":
        task["authorization"]["allowed_edit_paths"] = []
    elif mutation == "effects":
        task["authorization"]["original_source_apply"] = True
    elif mutation == "template_task_specific":
        other = execution_config.parent / "other-execution.json"
        other_document = json.loads(execution_config.read_text(encoding="utf-8"))
        other_document["arguments"].extend(["--target-project", task["source_root"]])
        other.write_text(json.dumps(other_document), encoding="utf-8")
        task["execution_config_ref"] = bridge._file_ref(other)
    else:
        allocated = execution_config.parent / "allocated-execution.json"
        allocated_document = json.loads(execution_config.read_text(encoding="utf-8"))
        allocated_document["arguments"].extend([
            "--run-id", "dsh_existing", "--request-id", "request_existing"])
        allocated.write_text(json.dumps(allocated_document), encoding="utf-8")
        task["execution_config_ref"] = bridge._file_ref(allocated)
    task_path.write_text(json.dumps(task), encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        bridge.prepare_registered_repository_task(str(task_path))
    assert not (execution_config.parent / "runs" / ".dsh-inputs").exists()


def test_registered_windows_dotnet_task_rejects_guard_capability_before_allocation(
        execution_config, monkeypatch):
    task_path, _profile = _registered_repository_task(execution_config)
    monkeypatch.setattr(bridge, "_registered_repository_execution_policy",
                        lambda: {"version": "unsupported"})

    with pytest.raises(ValueError, match="EXECUTION_GUARD_UNAVAILABLE"):
        bridge.prepare_registered_repository_task(str(task_path))
    assert not (execution_config.parent / "runs" / ".dsh-inputs").exists()


def test_registered_windows_dotnet_task_explicit_new_attempt_gets_new_identity(execution_config):
    task_path, _profile = _registered_repository_task(execution_config)

    first = bridge.prepare_registered_repository_task(str(task_path))
    second = bridge.prepare_registered_repository_task(str(task_path))
    _, first_options = bridge._configuration_arguments(first.execution_config_ref["path"])
    _, second_options = bridge._configuration_arguments(second.execution_config_ref["path"])

    assert first.execution_config_ref != second.execution_config_ref
    assert first_options["--run-id"] != second_options["--run-id"]
    assert first_options["--request-id"] != second_options["--request-id"]


def test_registered_windows_dotnet_task_binds_editable_initial_source_before_open(
        execution_config, monkeypatch):
    task_path, profile = _registered_repository_task(execution_config)
    command = bridge.prepare_registered_repository_task(str(task_path))
    source = Path(json.loads(task_path.read_text(encoding="utf-8"))["source_root"])
    Path(source / profile.data["allowed_edit_paths"][0]).write_text(
        "public static class Arithmetic { public static int Double(int value) => 999; }",
        encoding="utf-8")
    calls = []
    monkeypatch.setattr(bridge, "_invoke_product", lambda argv: calls.append(argv))

    with pytest.raises(ValueError, match="INITIAL_SOURCE_CHANGED"):
        bridge.execute_task_run(command)
    assert calls == []


@pytest.mark.parametrize(("option", "replacement"), [
    ("--ollama-model", "different-model"),
    ("--task-model-call-limit", "99"),
    ("--task-agent-protocol", "v1"),
])
def test_registered_windows_dotnet_task_rejects_prepared_execution_argument_drift(
        execution_config, option, replacement):
    task_path, _profile = _registered_repository_task(execution_config)
    command = bridge.prepare_registered_repository_task(str(task_path))
    selected = Path(command.execution_config_ref["path"])
    document = json.loads(selected.read_text(encoding="utf-8"))
    document["arguments"][document["arguments"].index(option) + 1] = replacement
    selected.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="EXECUTION_ARGUMENTS_CHANGED"):
        bridge._configuration_arguments(str(selected))


def test_registered_windows_dotnet_task_rederives_self_consistent_argument_forgery(
        execution_config):
    task_path, _profile = _registered_repository_task(execution_config)
    command = bridge.prepare_registered_repository_task(str(task_path))
    selected = Path(command.execution_config_ref["path"])
    document = json.loads(selected.read_text(encoding="utf-8"))
    binding_path = Path(document["registered_repository_task_binding"]["path"])
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    option = "--ollama-model"
    document["arguments"][document["arguments"].index(option) + 1] = "forged-model"
    binding["execution_options"][option] = "forged-model"
    binding_path.write_text(json.dumps(binding), encoding="utf-8")
    document["registered_repository_task_binding"] = bridge._file_ref(binding_path)
    selected.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="EXECUTION_ARGUMENTS_CHANGED"):
        bridge._configuration_arguments(str(selected))


def test_registered_windows_dotnet_task_rejects_non_v2_platform_template(execution_config):
    task_path, _profile = _registered_repository_task(execution_config)
    template = json.loads(execution_config.read_text(encoding="utf-8"))
    protocol = template["arguments"].index("--task-agent-protocol") + 1
    template["arguments"][protocol] = "v1"
    execution_config.write_text(json.dumps(template), encoding="utf-8")
    task = json.loads(task_path.read_text(encoding="utf-8"))
    task["execution_config_ref"] = bridge._file_ref(execution_config)
    task_path.write_text(json.dumps(task), encoding="utf-8")

    with pytest.raises(ValueError, match="PROTOCOL_UNSUPPORTED"):
        bridge.prepare_registered_repository_task(str(task_path))
    assert not (execution_config.parent / "runs" / ".dsh-inputs").exists()


def test_registered_windows_dotnet_task_rejects_custom_worker_template(execution_config):
    task_path, _profile = _registered_repository_task(execution_config)
    worker = execution_config.parent / "worker.json"
    worker.write_text(json.dumps({"policy": {"max_total_model_turns": 999}}), encoding="utf-8")
    template = json.loads(execution_config.read_text(encoding="utf-8"))
    template["arguments"].extend(["--patch-worker-config", str(worker)])
    execution_config.write_text(json.dumps(template), encoding="utf-8")
    task = json.loads(task_path.read_text(encoding="utf-8"))
    task["execution_config_ref"] = bridge._file_ref(execution_config)
    task_path.write_text(json.dumps(task), encoding="utf-8")

    with pytest.raises(ValueError, match="TEMPLATE_EXECUTION_OPTIONS_UNSUPPORTED"):
        bridge.prepare_registered_repository_task(str(task_path))
    assert not (execution_config.parent / "runs" / ".dsh-inputs").exists()


def test_registered_windows_dotnet_task_resume_allows_candidate_workspace_changes(execution_config):
    task_path, profile = _registered_repository_task(execution_config)
    command = bridge.prepare_registered_repository_task(str(task_path))
    _, options = bridge._configuration_arguments(command.execution_config_ref["path"])
    candidate = (Path(options["--workspace-root"]) / options["--run-id"] / "candidate"
                 / profile.data["allowed_edit_paths"][0])
    candidate.parent.mkdir(parents=True)
    candidate.write_text("legal candidate revision", encoding="utf-8")
    source = Path(json.loads(task_path.read_text(encoding="utf-8"))["source_root"])
    (source / "tests/Program.cs").write_text("original source changed after Open", encoding="utf-8")

    selected, run_id, request_id, _run_root, _store = bridge._task_run_location(
        command.execution_config_ref)
    assert selected == Path(command.execution_config_ref["path"])
    assert (run_id, request_id) == (options["--run-id"], options["--request-id"])


def test_direct_product_cli_rejects_registered_model_drift_before_owner(
        execution_config, monkeypatch, capsys):
    task_path, _profile = _registered_repository_task(execution_config)
    command = bridge.prepare_registered_repository_task(str(task_path))
    binding = json.loads(Path(command.execution_config_ref["path"]).read_text(encoding="utf-8"))[
        "registered_repository_task_binding"]
    argv = bridge.build_product_argv(
        execution_config=command.execution_config_ref["path"], description=command.intent)
    argv[argv.index("--ollama-model") + 1] = "different-model"
    monkeypatch.setattr(cli, "run_local_request",
                        lambda **_kwargs: pytest.fail("Drift reached the product owner"))

    assert cli.main(argv) == 2
    result = json.loads(capsys.readouterr().out)
    assert "REGISTERED_TASK_EXECUTION_OPTIONS_CHANGED" in result["reason"]
    assert Path(binding["path"]).is_file()


def test_direct_product_cli_rejects_registered_description_drift(
        execution_config, monkeypatch, capsys):
    task_path, _profile = _registered_repository_task(execution_config)
    command = bridge.prepare_registered_repository_task(str(task_path))
    argv = bridge.build_product_argv(
        execution_config=command.execution_config_ref["path"], description=command.intent)
    argv[-1] = "A different task description"
    monkeypatch.setattr(local_entry.LLMFactory, "create",
                        lambda *_args, **_kwargs: pytest.fail("Description drift reached provider setup"))

    assert cli.main(argv) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["reason"] == "RUN_REQUEST_REGISTERED_TASK_DESCRIPTION_CHANGED"


def test_direct_product_cli_rejects_effective_default_projection_drift(
        execution_config, monkeypatch, capsys):
    task_path, _profile = _registered_repository_task(execution_config)
    command = bridge.prepare_registered_repository_task(str(task_path))
    argv = bridge.build_product_argv(
        execution_config=command.execution_config_ref["path"], description=command.intent)
    selected = json.loads(Path(command.execution_config_ref["path"]).read_text(encoding="utf-8"))
    binding_path = Path(selected["registered_repository_task_binding"]["path"])
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    binding["effective_execution"]["values"]["ollama_max_output_tokens"] = 999
    binding_path.write_text(json.dumps(binding), encoding="utf-8")
    monkeypatch.setattr(local_entry.LLMFactory, "create",
                        lambda *_args, **_kwargs: pytest.fail("Effective drift reached provider setup"))

    assert cli.main(argv) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["reason"] == "RUN_REQUEST_REGISTERED_TASK_EFFECTIVE_EXECUTION_CHANGED"


def test_direct_product_cli_rejects_malformed_effective_binding_as_input_error(
        execution_config, monkeypatch, capsys):
    task_path, _profile = _registered_repository_task(execution_config)
    command = bridge.prepare_registered_repository_task(str(task_path))
    argv = bridge.build_product_argv(
        execution_config=command.execution_config_ref["path"], description=command.intent)
    selected = json.loads(Path(command.execution_config_ref["path"]).read_text(encoding="utf-8"))
    binding_path = Path(selected["registered_repository_task_binding"]["path"])
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    binding["effective_execution"]["values"] = []
    binding["effective_execution"]["configuration_refs"] = {"settings": []}
    binding_path.write_text(json.dumps(binding), encoding="utf-8")
    monkeypatch.setattr(local_entry.LLMFactory, "create",
                        lambda *_args, **_kwargs: pytest.fail("Malformed binding reached provider setup"))

    assert cli.main(argv) == 2
    result = json.loads(capsys.readouterr().out)
    assert "REGISTERED_EFFECTIVE_EXECUTION_INVALID" in result["reason"]


def test_direct_product_copy_rechecks_registered_initial_source(
        execution_config, monkeypatch, capsys):
    task_path, profile = _registered_repository_task(execution_config)
    command = bridge.prepare_registered_repository_task(str(task_path))
    argv = bridge.build_product_argv(
        execution_config=command.execution_config_ref["path"], description=command.intent)
    _target, roles, builds = _install_execution_boundaries(execution_config.parent, monkeypatch)
    source = Path(json.loads(task_path.read_text(encoding="utf-8"))["source_root"])
    editable = source / profile.data["allowed_edit_paths"][0]
    original_copytree = shutil.copytree
    mutated = []

    def change_before_copy(*args, **kwargs):
        if not mutated:
            editable.write_text("public static class Arithmetic { public static int Double(int value) => 999; }",
                                encoding="utf-8")
            mutated.append(True)
        return original_copytree(*args, **kwargs)

    monkeypatch.setattr(local_entry.shutil, "copytree", change_before_copy)
    assert cli.main(argv) == 2
    result = json.loads(capsys.readouterr().out)
    assert "INITIAL_SOURCE_CHANGED" in json.dumps(result)
    assert roles == [] and builds == []


@pytest.mark.parametrize("changed", ["schema", "source_root"])
def test_legacy_registered_binding_retains_exact_task_data_validation(execution_config, changed):
    task_path, profile = _registered_repository_task(execution_config)
    task = json.loads(task_path.read_text(encoding="utf-8"))
    source_binding_path = execution_config.parent / "legacy-source-binding.json"
    source_binding_path.write_text(json.dumps(profile.bind(task["source_root"])), encoding="utf-8")
    _, template = bridge._configuration_arguments(str(execution_config))
    options = {**template, "--target-project": task["source_root"],
               "--repository-profile": profile.reference["path"]}
    binding = {
        "schema": task["schema"], "task_id": task["task_id"], "task_type": task["task_type"],
        "task_data_ref": bridge._file_ref(task_path), "problem_ref": task["problem_ref"],
        "source_root": task["source_root"], "execution_template_ref": task["execution_config_ref"],
        "repository_profile_ref": task["repository_profile_ref"],
        "authorization": task["authorization"],
        "source_binding_ref": bridge._file_ref(source_binding_path),
        "execution_policy": bridge._registered_repository_execution_policy(),
    }
    task[changed] = ("forged-schema" if changed == "schema"
                     else str(execution_config.parent / "different-source"))
    task_path.write_text(json.dumps(task), encoding="utf-8")
    binding["task_data_ref"] = bridge._file_ref(task_path)

    with pytest.raises(ValueError, match="BINDING_CHANGED"):
        bridge._validate_registered_repository_task_binding(binding, options)


@pytest.mark.parametrize("changed", ["problem", "source"])
def test_registered_windows_dotnet_task_drift_stops_before_product_dispatch(
        execution_config, monkeypatch, changed):
    task_path, _profile = _registered_repository_task(execution_config)
    command = bridge.prepare_registered_repository_task(str(task_path))
    if changed == "problem":
        (task_path.parent / "task-one-problem.txt").write_text("changed", encoding="utf-8")
    else:
        source = Path(json.loads(task_path.read_text(encoding="utf-8"))["source_root"])
        (source / "tests/Program.cs").write_text("changed fixed input", encoding="utf-8")
    calls = []
    monkeypatch.setattr(bridge, "_invoke_product", lambda argv: calls.append(argv))

    with pytest.raises(ValueError, match="CHANGED"):
        bridge.execute_task_run(command)
    assert calls == []


@pytest.mark.parametrize("changed", ["configuration", "sdk"])
def test_prepared_repository_profile_is_forwarded_and_rejects_drift(execution_config, changed):
    profile = _repository_config(execution_config)
    prepared = bridge.prepare_new_task(execution_config=str(execution_config), description="Correct the library behavior.")
    document = json.loads(Path(prepared).read_text(encoding="utf-8"))
    assert document["repository_profile_binding"]["configuration_ref"] == profile.reference
    argv = bridge.build_product_argv(execution_config=prepared, description="Correct the library behavior.")
    assert cli.build_parser().parse_args(argv).repository_profile == profile.reference["path"]
    if changed == "configuration":
        path = Path(profile.reference["path"])
        value = json.loads(path.read_text(encoding="utf-8"))
        value["configuration"] = "Debug"
        path.write_text(json.dumps(value), encoding="utf-8")
    else:
        Path(profile.data["dotnet_ref"]["path"]).write_bytes(b"changed sdk")
    with pytest.raises(ValueError, match="CHANGED"):
        bridge.build_product_argv(execution_config=prepared, description="Correct the library behavior.")


def test_repository_routing_tracks_profile_but_never_initializes_a_game_project(execution_config):
    from scripts.dsh_request_routing import routing_context

    profile = _repository_config(execution_config)
    before = routing_context(execution_config=str(execution_config))
    path = Path(profile.reference["path"])
    value = json.loads(path.read_text(encoding="utf-8"))
    value["configuration"] = "Debug"
    path.write_text(json.dumps(value), encoding="utf-8")
    after = routing_context(execution_config=str(execution_config))
    assert before[0] == after[0]
    assert before[1]["repository_profile"] != after[1]["repository_profile"]
    with pytest.raises(ValueError, match="REQUIRES_EXISTING_REPOSITORY"):
        bridge.prepare_new_task(execution_config=str(execution_config), description="A new game plugin.", project_name="Plugin")
    assert not (execution_config.parent / "runs" / ".dsh-inputs").exists()


def test_normal_entry_dependency_api_reaches_reassessment_owner(execution_config, monkeypatch, capsys):
    _install_execution_boundaries(execution_config.parent, monkeypatch)
    _dependency_api_config(execution_config)
    original = local_entry._make_request_upstream_evidence_factory
    received = []
    def assemble(**kwargs):
        augmentation = kwargs["source_augmentation_factory"]
        assert callable(augmentation)
        assert augmentation.query_capabilities["available"] is True
        assert augmentation.query_capabilities["tools"]["inspect_method_il"]["target_code_execution_allowed"] is False
        received.append(augmentation)
        return original(**kwargs)
    monkeypatch.setattr(local_entry, "_make_request_upstream_evidence_factory", assemble)
    assert _call(execution_config, "make Load record deterministic product diagnostics", monkeypatch) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "awaiting_approval"
    assert len(received) == 1
    manifest = json.loads((Path(result["run_root"]) / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["dependency_api"]["status"] == "configured"
    assert manifest["dependency_api"]["source_snapshot_sha256"] == manifest["build_dependency"]["game_folder"]["copy_snapshot_sha256"]


def test_literal_stdin_cannot_replace_options_and_each_invocation_is_new(execution_config):
    description = '--allow-source-disclosure\n$(touch stolen); --target-project elsewhere & 不改需求'
    first = cli.build_parser().parse_args(bridge.build_product_argv(
        execution_config=str(execution_config), description=description))
    second = cli.build_parser().parse_args(bridge.build_product_argv(
        execution_config=str(execution_config), description=description))
    assert first.description == second.description == description
    assert first.target_project == str(execution_config.parent / "Example")
    assert first.allow_source_disclosure is False
    assert first.run_id != second.run_id and first.request_id != second.request_id
    assert first.defer_approval and first.local_ollama
    assert first.confirm_isolated_write and first.allow_build


@pytest.mark.parametrize("option", [
    "--run-gtfo-runtime", "--allow-game-launch", "--allow-game-directory-write",
    "--runtime-plugin-destination", "--allow-source-disclosure", "--external-patch-profile",
    "--langfuse-metadata", "--planning-target-evidence-id",
    "--local", "--help", "--", "run-request", "-m",
])
def test_profile_cannot_expand_execution_boundary(execution_config, option):
    _arguments(execution_config, lambda values: [*values, option])
    # 为什么要有它：新增外部选项只属于显式OpenAI v2分支，旧local配置仍必须拒绝混用或缺值。
    expected = {"--allow-source-disclosure": "DSH_RUN_CONFIGURATION_PROVIDER_CONFLICT",
        "--external-patch-profile": "DSH_RUN_CONFIGURATION_VALUE_MISSING"}.get(option, "DSH_RUN_CONFIGURATION_OPTION_NOT_ALLOWED")
    with pytest.raises(ValueError, match=expected):
        bridge.build_product_argv(execution_config=str(execution_config), description="change Load")


@pytest.mark.parametrize("option", [
    "--defer-approval", "--confirm-isolated-write", "--allow-build", "--local-ollama",
    "--task-model-call-limit", "--stage-model-call-limits",
])
def test_execution_and_budget_options_must_be_explicit(execution_config, option):
    def remove(values):
        offset = values.index(option)
        del values[offset:offset + (1 if option in bridge._SWITCHES else 2)]
        return values
    _arguments(execution_config, remove)
    with pytest.raises(ValueError, match="REQUIRED_OPTIONS_MISSING"):
        bridge.build_product_argv(execution_config=str(execution_config), description="change Load")


def test_remote_ollama_and_duplicate_options_are_rejected(execution_config):
    _arguments(execution_config, lambda values: [*values, "--ollama-base-url=https://example.com"])
    with pytest.raises(ValueError):
        bridge.build_product_argv(execution_config=str(execution_config), description="change Load")
    _arguments(execution_config, lambda values: [*values, "--local-ollama"])
    with pytest.raises(ValueError, match="OPTION_NOT_ALLOWED"):
        bridge.build_product_argv(execution_config=str(execution_config), description="change Load")


@pytest.mark.parametrize("description", ["", "\0", "界" * 10923], ids=["empty", "nul", "utf8-limit"])
def test_request_validation_does_not_enter_product(execution_config, description, monkeypatch, capsys):
    monkeypatch.setattr(cli, "main", lambda *_: pytest.fail("Invalid input reached the product"))
    assert _call(execution_config, description, monkeypatch) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "DSH_INPUT_ERROR"


def test_invalid_stage_budget_is_rejected_before_model_or_build(execution_config):
    (execution_config.parent / "limits.json").write_text(
        json.dumps({"planning": 9}), encoding="utf-8")
    with pytest.raises(ValueError, match="STAGE_LIMITS_INVALID"):
        bridge.build_product_argv(execution_config=str(execution_config), description="change Load")


def test_fixed_worker_configuration_is_forwarded_to_its_original_owner(execution_config):
    worker = execution_config.parent / "worker.json"
    worker.write_text("{}", encoding="utf-8")
    _arguments(execution_config, lambda values: [*values, "--patch-worker-config", str(worker)])
    parsed = cli.build_parser().parse_args(bridge.build_product_argv(
        execution_config=str(execution_config), description="change Load"))
    assert parsed.patch_worker_config == str(worker)
    worker.unlink()
    with pytest.raises(ValueError, match="WORKER_FILE_MISSING"):
        bridge.build_product_argv(execution_config=str(execution_config), description="change Load")


def test_explicit_run_layout_is_single_use_and_requires_complete_safe_identity(execution_config):
    _arguments(execution_config, lambda values: [*values, "--run-id", "dsh_bound"])
    with pytest.raises(ValueError, match="IDENTITY_PAIR_REQUIRED"):
        bridge.build_product_argv(execution_config=str(execution_config), description="change Load")
    _arguments(execution_config, lambda values: [*values, "--request-id", "request_bound"])
    parsed = cli.build_parser().parse_args(bridge.build_product_argv(
        execution_config=str(execution_config), description="change Load"))
    assert parsed.run_id == "dsh_bound" and parsed.request_id == "request_bound"
    (execution_config.parent / "runs" / "dsh_bound").mkdir(parents=True)
    with pytest.raises(ValueError, match="RUN_ALREADY_EXISTS"):
        bridge.build_product_argv(execution_config=str(execution_config), description="change Load")
    _arguments(execution_config, lambda values: ["../escape" if value == "dsh_bound" else value
                                                 for value in values])
    with pytest.raises(ValueError, match="IDENTITY_INVALID"):
        bridge.build_product_argv(execution_config=str(execution_config), description="change Load")


def test_new_task_allocates_independent_inputs_and_relocates_only_declared_paths(execution_config):
    worker_path = execution_config.parent / "worker-template.json"
    worker = {"behavior_evaluator": {"factory_ref": {"path": "unchanged.py", "sha256": "a" * 64},
              "kwargs": {"source_root": "old/source", "output_root": "old/checks", "preserve": "old/source"}}}
    worker_path.write_text(json.dumps(worker), encoding="utf-8")
    document = json.loads(execution_config.read_text())
    document["arguments"] += ["--run-id", "old", "--request-id", "old_request", "--patch-worker-config", str(worker_path)]
    document["worker_path_bindings"] = [
        {"path": ["behavior_evaluator", "kwargs", "source_root"], "relative_path": "generated_mods/Example"},
        {"path": ["behavior_evaluator", "kwargs", "output_root"], "relative_path": "checks"},
    ]
    execution_config.write_text(json.dumps(document), encoding="utf-8")
    original = execution_config.read_bytes(), worker_path.read_bytes()
    selected = [bridge.prepare_new_task(execution_config=str(execution_config), description="new task") for _ in range(2)]
    parsed = [cli.build_parser().parse_args(bridge.build_product_argv(execution_config=value, description="new task")) for value in selected]
    assert parsed[0].run_id != parsed[1].run_id
    assert parsed[0].request_id != parsed[1].request_id
    for path, args in zip(selected, parsed):
        run_root = Path(args.workspace_root) / args.run_id
        assert not run_root.exists()  # Public owner still performs exclusive mkdir.
        allocated = json.loads(Path(args.patch_worker_config).read_text())
        assert allocated["behavior_evaluator"]["kwargs"]["source_root"] == str(run_root / "generated_mods" / "Example")
        assert allocated["behavior_evaluator"]["kwargs"]["preserve"] == "old/source"
        assert args.task_model_call_limit == 9
        assert bridge.task_execution_config(execution_config=str(execution_config), run_id=args.run_id) == path
    assert (execution_config.read_bytes(), worker_path.read_bytes()) == original


def test_new_task_does_not_guess_evaluator_paths(execution_config):
    worker = execution_config.parent / "worker.json"
    worker.write_text(json.dumps({"behavior_evaluator": {"kwargs": {"source_root": "old"}}}))
    _arguments(execution_config, lambda values: [*values, "--patch-worker-config", str(worker)])
    with pytest.raises(ValueError, match="WORKER_PATH_BINDINGS_REQUIRED"):
        bridge.prepare_new_task(execution_config=str(execution_config), description="new task")


def _install_execution_boundaries(tmp_path, monkeypatch):
    """Replace only provider HTTP and baseline compiler; retain public owner/Graph."""
    target = tmp_path / "Example"
    target.mkdir()
    dependencies = tmp_path / "BepInEx"
    dependencies.mkdir()
    (target / "Example.csproj").write_text(
        "<Project><PropertyGroup><AssemblyName>Example</AssemblyName>"
        f"<BepInExDir>{dependencies}</BepInExDir></PropertyGroup></Project>", encoding="utf-8")
    (target / "Plugin.cs").write_text(
        "namespace Example; public sealed class Plugin { public void Load() {} }\n", encoding="utf-8")
    (target / "nuget.config").write_text("<configuration />", encoding="utf-8")
    roles = []

    def transport(_transport, request):
        assert str(request.url).startswith("http://127.0.0.1:11434/api/")
        if request.method == "GET":
            value = ({"version": "dsh-test"} if request.url.path == "/api/version" else {
                "models": [{"name": "qwen3:4b-instruct", "model": "qwen3:4b-instruct",
                            "digest": "1" * 64, "details": {"context_length": 40960},
                            "capabilities": ["completion", "tools"]}]})
            return httpx.Response(200, request=request, json=value)
        assert request.method == "POST" and request.url.path == "/api/chat"
        payload = json.loads(request.content)
        contexts = []
        for message in payload["messages"]:
            if message["role"] != "user":
                continue
            try:
                context = json.loads(message["content"])
            except (ValueError, TypeError):
                continue
            if "patch_agent_context_encoding" in context:
                context = local_entry._restore_patch_agent_context(context)
            contexts.append(context)
        context = next(value for value in contexts if value.get("message_type") in {
            "product_requirement_projection", "product_requirement_findings",
        } or "allowed_edit_evidence_ids" in value or "required_change_units" in value)
        content = _formal_coverage_model_response(context)
        if content is not None:
            roles.append(context["message_type"])
        elif "allowed_edit_evidence_ids" in context:
            roles.append("planning")
            content = {"decision": "select_targets",
                       "selected_evidence_ids": context["allowed_edit_evidence_ids"],
                       "rationale": "DSH transport fixture selected the available source evidence.",
                       "missing_evidence": []}
        else:
            roles.append("patch")
            changes = []
            for unit in context["required_change_units"]:
                binding_id = unit["edit_binding_id"]
                before = context["edit_binding_contexts"][binding_id]["source_excerpt"]
                changes.append({"edit_binding_id": binding_id, "rationale": "Test-only edit.",
                                "rollback_hint": "Restore prior bytes.",
                                "after_text": before.replace("{}", "{ /* DSH_TEST_CHANGE */ }", 1)})
            content = {"changes": changes}
        return httpx.Response(200, request=request, json={
            "model": payload["model"], "message": {"role": "assistant", "content": json.dumps(content)},
            "done": True, "done_reason": "stop", "prompt_eval_count": 10, "eval_count": 20,
        })

    builds = []

    def build(profile):
        builds.append(profile)
        artifact = profile.working_directory / "bin" / "Debug" / "Example.dll"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(b"deterministic baseline compilation")
        return local_entry.NuGetIsolatedBuildExecution(
            restore_exit_code=0, build_exit_code=0, restore_stdout="restore ok", restore_stderr="",
            build_stdout="build ok", build_stderr="", duration_ms=1)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", transport)
    monkeypatch.setattr(socket.socket, "connect", lambda *_: pytest.fail("No actual model/network"))
    monkeypatch.setattr(local_entry, "_run_nuget_isolated_build", build)
    monkeypatch.setattr(cli, "_read_exact_diff_approval_from_stdin",
                        lambda *_: pytest.fail("DSH must not request or consume an approval"))
    return target, roles, builds


def test_real_cli_owner_graph_reaches_patch_review_and_deferred_approval(
    execution_config, monkeypatch, capsys,
):
    target, roles, builds = _install_execution_boundaries(execution_config.parent, monkeypatch)
    original = (target / "Plugin.cs").read_bytes()
    exit_code = _call(execution_config, "make Load record deterministic product diagnostics", monkeypatch)
    result = json.loads(capsys.readouterr().out)
    assert exit_code == 0, result.get("blockers")
    assert result["status"] == "awaiting_approval"
    assert result["graph_invoked"] is True
    assert result["patch_payload_parser_entered"] is True
    assert result["actual_write_performed"] is False
    assert result["canonical_source_unchanged"] is True
    assert roles == ["product_requirement_projection", "product_requirement_findings", "planning", "patch"]
    assert len(builds) == 1  # Baseline compiler only, no approved post-Apply Build.
    assert (target / "Plugin.cs").read_bytes() == original
    assert result["model_call_budget"]["maximum"] == 9
    assert result["model_call_count"] == 4
    envelopes = [json.loads(path.read_text(encoding="utf-8"))
                 for path in (Path(result["run_root"]) / "a").rglob("*.json")]
    types = {value.get("artifact_type") for value in envelopes}
    assert {"implementation_plan", "patch_proposal", "proposal_review", "dry_run_result"} <= types
    assert "isolated_apply_result" not in types
    assert "build_result" not in types
    feature = next(value["data"] for value in envelopes if value.get("artifact_type") == "feature_spec")
    assert "log marker or startup evidence" not in feature["evidence_requirements"]
    assert {"startup_loaded", "diagnostic marker observed"} <= set(feature["runtime_verification_plan"])
    pack = next(value["data"] for value in envelopes if value.get("artifact_type") == "evidence_pack")
    assert pack["can_generate_patch"] is True
    assert pack["requirement_coverage"]["sufficiency"] == {"status": "sufficient", "reasons": []}
    runtime = [row for row in pack["requirement_coverage"]["input_obligations"]
               if row["origin"]["field"] == "runtime_verification_plan"]
    assert runtime and all(row["required_before_patch"] is False for row in runtime)
    plan = next(value["data"] for value in envelopes if value.get("artifact_type") == "implementation_plan")
    assert "diagnostic marker observed" in plan["test_plan"]


def test_real_product_blocked_result_is_not_replaced_with_bridge_success(
    execution_config, monkeypatch, capsys,
):
    _install_execution_boundaries(execution_config.parent, monkeypatch)
    exit_code = _call(execution_config, "test", monkeypatch)
    result = json.loads(capsys.readouterr().out)
    assert exit_code == 1
    assert result["product_execution_result"]["execution_disposition"] == "domain_blocked"
    assert result["product_execution_result"]["terminal_node"] == "blocked"
    assert result.get("status") != "DSH_INPUT_ERROR"


def test_two_new_tasks_use_real_public_graph_and_remain_queryable(execution_config, monkeypatch, capsys):
    target, roles, builds = _install_execution_boundaries(execution_config.parent, monkeypatch)
    results = []
    before = (target / "Plugin.cs").read_bytes()
    for _ in range(2):
        monkeypatch.setattr(bridge.sys, "stdin", io.TextIOWrapper(io.BytesIO(
            b"make Load record deterministic product diagnostics")))
        assert bridge.main(["--execution-config", str(execution_config), "--new-task"]) == 0
        results.append(json.loads(capsys.readouterr().out))
    assert results[0]["run_id"] != results[1]["run_id"]
    assert results[0]["request_id"] != results[1]["request_id"]
    for result in results:
        assert result["status"] == "awaiting_approval" and result["graph_invoked"] is True
        assert result["model_call_budget"]["maximum"] == 9
        record = bridge.inspect_run(execution_config=str(execution_config), run_id=result["run_id"])
        assert Path(record["execution_config_path"]).is_file()
        assert record["result"]["workflow_checkpoint"] == result["workflow_checkpoint"]
    assert {row["run_id"] for row in bridge.list_runs(execution_config=str(execution_config))["records"]} == {
        result["run_id"] for result in results}
    assert (target / "Plugin.cs").read_bytes() == before


def _record_run(config, *, run_id="dsh_recorded", manifest=None, result=None):
    run_root = config.parent / "runs" / run_id
    run_root.mkdir(parents=True)
    for name, content in (("run_manifest.json", manifest), ("run_result.json", result)):
        if content is not None:
            (run_root / name).write_text(json.dumps(content), encoding="utf-8")
    return run_root


def test_inspect_preserves_public_upstream_failure_without_patch_or_new_execution(
    execution_config, monkeypatch, capsys,
):
    run_id = "dsh_recorded"
    manifest = {"run_id": run_id, "model_call_count": 3, "status": "partial"}
    result = {"run_id": run_id, "patch_execution_receipts": [], "blockers": [
        {"code": "SEMANTIC_MISMATCH", "owner": "platform"}], "actual_write_performed": False}
    run_root = _record_run(execution_config, manifest=manifest, result=result)
    before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in run_root.iterdir()}
    _arguments(execution_config, lambda values: [*values, "--run-id", run_id,
                                                "--request-id", "request_recorded"])
    # Execution dependencies may no longer exist; inspection must still work.
    (execution_config.parent / "limits.json").unlink()
    monkeypatch.setattr(bridge.sys, "stdin", object())
    monkeypatch.setattr(cli, "main", lambda *_: pytest.fail("Inspection ran CLI execution"))
    monkeypatch.setattr(local_entry, "_run_nuget_isolated_build",
                        lambda *_: pytest.fail("Inspection ran Build"))
    monkeypatch.setattr(socket.socket, "connect", lambda *_: pytest.fail("Inspection used network"))
    assert bridge.main(["--execution-config", str(execution_config), "--inspect-run", run_id]) == 0
    wrapper = json.loads(capsys.readouterr().out)
    assert wrapper == {"entry": "run-request-status", "read_only": True,
                       "run_id": run_id, "run_root": str(run_root.resolve()),
                       "manifest": manifest, "result": result, "status": "recorded",
                       "model_calls_performed": 0, "execution_config_path": str(execution_config)}
    assert {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in run_root.iterdir()} == before
    assert not (run_root / "a").exists()


def test_inspect_distinguishes_not_found_from_recorded_but_unfinished(execution_config):
    missing = bridge.inspect_run(execution_config=str(execution_config), run_id="absent")
    assert missing["status"] == "not_found"
    assert missing["result"] is None and missing["manifest"] is None
    assert not (execution_config.parent / "runs").exists()
    _record_run(execution_config, manifest={"run_id": "dsh_recorded", "status": "admitted"})
    unfinished = bridge.inspect_run(execution_config=str(execution_config), run_id="dsh_recorded")
    assert unfinished["status"] == "recorded"
    assert unfinished["result"] is None
    assert unfinished["manifest"]["status"] == "admitted"


@pytest.mark.parametrize("run_id", ["../escape", "..", "/escape", r"C:\escape", r"nested\escape",
                                    "nested/escape", "name:stream", "--workspace-root=x"])
def test_inspect_rejects_path_syntax(execution_config, run_id):
    with pytest.raises(ValueError, match="INSPECTION_IDENTITY_INVALID"):
        bridge.inspect_run(execution_config=str(execution_config), run_id=run_id)


@pytest.mark.parametrize("link_location", ["run", "record"])
def test_inspect_rejects_directory_and_file_links(execution_config, link_location, monkeypatch):
    outside = execution_config.parent / "outside"
    outside.mkdir()
    (outside / "run_manifest.json").write_text('{"run_id":"dsh_recorded"}', encoding="utf-8")
    workspace = execution_config.parent / "runs"
    workspace.mkdir()
    run_root = workspace / "dsh_recorded"
    link = run_root if link_location == "run" else run_root / "run_manifest.json"
    try:
        if link_location == "run":
            run_root.symlink_to(outside, target_is_directory=True)
        else:
            run_root.mkdir()
            (run_root / "run_manifest.json").symlink_to(outside / "run_manifest.json")
    except OSError:
        # Windows without symlink privilege still exercises the actual reparse
        # guard with an injected lstat result; no outside target is ever opened.
        original_lstat = Path.lstat

        def lstat(path):
            if path == link:
                return SimpleNamespace(st_mode=stat.S_IFDIR if link_location == "run" else stat.S_IFREG,
                                       st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
            return original_lstat(path)

        monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(ValueError, match="LINK_NOT_ALLOWED"):
        bridge.inspect_run(execution_config=str(execution_config), run_id="dsh_recorded")


def test_inspect_rejects_oversized_or_wrong_identity_records(execution_config, monkeypatch):
    run_root = _record_run(execution_config, manifest={"run_id": "different"})
    with pytest.raises(ValueError, match="RECORD_IDENTITY_INVALID"):
        bridge.inspect_run(execution_config=str(execution_config), run_id="dsh_recorded")
    path = run_root / "run_manifest.json"
    path.write_bytes(b"x" * 101)
    monkeypatch.setattr(bridge, "MAX_RUN_RECORD_BYTES", 100)
    with pytest.raises(ValueError, match="RECORD_SIZE_OR_TYPE_INVALID"):
        bridge.inspect_run(execution_config=str(execution_config), run_id="dsh_recorded")
