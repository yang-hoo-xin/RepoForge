"""Controlled external providers through the real Task Run and terminal owners.

为什么要有它：预检通过不代表运行采用了同一预算；零模型入口反例必须覆盖真实终态写入而非手造结果。
"""
import json
from pathlib import Path

import httpx
import pytest

from scripts import dsh_run_request as bridge
from scripts import run_repository_product_pilot as pilot
from src.mod_agent import local_entry
from src.mod_agent.build.adapter import BuildCommandResult
from src.mod_agent.build.nuget import NuGetIsolatedBuildExecution
from src.mod_agent.domain import csharp_repository_backend as backend
from src.mod_agent.domain.full_project_compilation import _ref
from src.mod_agent.model_qualification import read_bound_json
from tests.unit.test_csharp_repository_backend import _profile
from tests.unit.test_csharp_repository_product_entry import (
    repository_workspace as repository_workspace,
)
from tests.unit.test_navigation_experiment_admission import requirement


def controlled_entry(root, monkeypatch, *, navigation=False, model_calls=1, reads=None,
                     repeated_navigation=False, next_action=None, repeated_return_guidance_policy=None,
                     tool_surface=None, tool_menu_mode=None, external_tools_ref=None, public_reproduction=None, reproduction_native_id=None,
                     routed_request=None, allow_build=True, meter_decisions=True):
    profile, source = _profile(root)
    profile_path = Path(profile.reference["path"])
    if public_reproduction is not None:
        registration = {**profile.data, "public_reproduction": public_reproduction}
        profile_path.write_text(json.dumps(registration), encoding="utf-8")
    requests, saved = [], {}
    original = (source / "Library/Arithmetic.cs").read_bytes()

    def build(selected):
        if routed_request is not None and routed_request[1].get("delivery_goal") == "explain":
            pytest.fail("A source explanation must be available without a working SDK build.")
        directory = selected.working_directory
        artifact = directory / "Library/bin/Release/net8.0/Library.dll"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(b"CONTROLLED BUILD BOUNDARY; NOT A REAL DLL")
        capture = next((part.split("=", 1)[1] for part in selected.build_command
                        if "RepositoryCompileInputs=" in part), None)
        if capture:
            Path(capture).write_text(f"{directory / 'Library/Library.csproj'}|{directory / 'Library/Arithmetic.cs'}\n", encoding="utf-8")
        return NuGetIsolatedBuildExecution(0, 0, "", "", "", "", 1)

    def verify(selected, command):
        text = (selected.working_directory / "Library/Arithmetic.cs").read_text(encoding="utf-8")
        passed = "value * 2" in text
        Path(command[-1]).write_text(json.dumps({"schema_version": "csharp-test-report.v1", "tests": [
            {"name": "double", "passed": passed, "expected": 6, "actual": 6 if passed else 3}]}), encoding="utf-8")
        return BuildCommandResult(0, "controlled check", "", 1)

    monkeypatch.setattr(local_entry, "_run_nuget_isolated_build", build)
    monkeypatch.setattr(backend.nuget, "_run_nuget_isolated_build", build)
    monkeypatch.setattr(backend.nuget, "_run_nuget_isolated_verification_command", verify)
    model = "qwen3:4b-instruct"

    def transport(_transport, request):
        if request.method == "GET":
            value = {"version": "controlled"} if request.url.path == "/api/version" else {"models": [
                {"name": model, "model": model, "digest": "1" * 64,
                 "details": {"context_length": 65536}, "capabilities": ["completion", "tools"]}]}
            return httpx.Response(200, request=request, json=value)
        payload = json.loads(request.content)
        requests.append(payload)
        current = next(json.loads(row["content"])["current_task_state"] for row in reversed(payload["messages"])
            if row["role"] == "user" and '"current_task_state"' in row["content"])
        tool_names = {item["function"]["name"] for item in payload["tools"]}
        if "decision_phase" in current:
            assert tool_names == {item["function"]["name"] for item in requests[0]["tools"]}
            assert current["decision_phase"]["advisory_only"] is True
            assert not {"allowed_model_actions", "candidate_required_for_progress",
                "revision_required_for_progress"}.intersection(current["decision_phase"])
        outputs = [json.loads(row["content"]) for row in payload["messages"] if row["role"] == "tool"]
        last = outputs[-1].get("value", outputs[-1]) if outputs else None
        turn, revision = len(requests), current["current_revision_ref"]
        if next_action is not None:
            name, args = next_action(turn, current, last)
        elif repeated_navigation:
            if turn > 5:
                raise AssertionError("Repeated unchanged search must suspend before another model request")
            if repeated_return_guidance_policy is not None and turn in {3, 5}:
                assert "Repeated returns have added no distinct recorded observation" in (
                    current["working_state"]["stagnation"]["guidance"])
            if repeated_return_guidance_policy is not None and turn == 3:
                assert current["working_state"]["stagnation"]["triggered"] is False
            name, args = "source_search", {"parent_revision_ref": revision,
                "root_id": "target", "path_prefix": "Library/Arithmetic.cs", "query": "Dictionary<string, T>"}
        elif navigation and (turn <= 5 or 7 <= turn <= 9):
            name, args = "source_search", {"parent_revision_ref": revision, "query": f"controlled_missing_{turn}"}
        elif navigation and turn == 6:
            name, args = "plan_update", {"plan": {"hypothesis": "Advisory plan without code or experiment progress"}}
        elif not navigation or turn == 10:
            if navigation:
                assert current["working_state"]["stagnation"]["navigation_only"] is True
                assert current["decision_phase"]["mode"] == "edit_or_specific_blocker"
                assert {"source_search", "source_read", "candidate_submit", "experiment_run"} <= tool_names
            name, args = "source_read", {"parent_revision_ref": revision, "path": "Library/Arithmetic.cs"}
        elif turn == 11:
            assert current["decision_phase"]["mode"] == "edit_or_specific_blocker"
            assert {"source_search", "source_read", "candidate_submit", "experiment_run"} <= tool_names
            saved["view"] = last["source_view_ref"]
            name, args = "candidate_submit", {"edits": [{
                "source_view_ref": saved["view"],
                "line_range": {"start_line": 1, "line_count": 1},
                "after_text": "public static class Arithmetic { public static int Double(int value) => value * 2; }"}]}
        elif turn == 12:
            assert last["candidate_ref"] == revision
            assert "decision_phase" not in current and "candidate_check" in tool_names
            name, args = "candidate_check", {"candidate_ref": revision}
        else:
            assert turn == 13 and last["status"] == "passed"
            name, args = "finish", {"candidate_ref": revision, "check_ref": last["check_ref"]}
        identifier = reproduction_native_id if name == "Run" and args == {"target": "repro"} else f"controlled-{turn}"
        call_id = {"id": identifier} if identifier is not None else {}
        return httpx.Response(200, request=request, json={"model": model, "done": True, "done_reason": "stop",
            "message": {"role": "assistant", "content": "", "tool_calls": [
                {**call_id, "function": {"name": name, "arguments": args}}]},
            "prompt_eval_count": 10, "eval_count": 20})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", transport)
    arguments = ["--target-project", str(source), "--repository-profile", profile.reference["path"],
        "--workspace-root", str(root / "runs"), "--settings", str(Path("config/settings.yaml").resolve()),
        "--local-ollama", "--ollama-model", model, "--ollama-context-window", "65536",
        "--model-call-budget-policy", "task_total_only", "--task-model-call-limit", "16" if navigation else str(model_calls),
        "--constraint-policy", "source_priority_v1", "--technical-executor", "task_agent",
        "--task-agent-protocol", "v2", "--task-agent-semantic-state", "enabled",
        "--source-retrieval", "rg_live", "--defer-approval", "--confirm-isolated-write"]
    if allow_build:
        arguments.append("--allow-build")
    if tool_surface is not None:
        assert not navigation and reads is None
        worker = root / "tool-surface.json"
        worker.write_text(json.dumps({"schema_version": "patch_worker_configuration_v1",
            "enable_recovery_loop": False, "behavior_evaluator": None,
            "policy": {"model_call_budget_policy": "meter_only"}, "tool_surface": tool_surface,
            **({"tool_menu_mode": tool_menu_mode} if tool_menu_mode else {}),
            **({"external_tools_ref": external_tools_ref} if external_tools_ref else {})}), encoding="utf-8")
        arguments += ["--patch-worker-config", str(worker)]
    elif navigation or reads is not None:
        worker = root / "policy.json"
        worker.write_text(json.dumps({"schema_version": "patch_worker_configuration_v1",
            "enable_recovery_loop": False, "behavior_evaluator": None, "policy": {
                "model_call_budget_policy": "task_total_only", "max_total_model_turns": 16 if navigation else model_calls,
                "max_tool_rounds": 12 if navigation else reads, "max_observation_bytes": 131072}}), encoding="utf-8")
        arguments += ["--patch-worker-config", str(worker)]
    if meter_decisions and (repeated_navigation or next_action is not None):
        arguments[arguments.index("--model-call-budget-policy") + 1] = "meter_only"
        index = arguments.index("--task-model-call-limit")
        del arguments[index:index + 2]
    if repeated_return_guidance_policy is not None:
        arguments += ["--task-agent-repeated-return-guidance-policy", repeated_return_guidance_policy]
    configuration = root / "execution.json"
    configuration.write_text(json.dumps({"arguments": arguments}), encoding="utf-8")
    if routed_request is not None:
        from scripts import dsh_request_routing
        from tests.unit.test_dsh_request_routing import Model

        description, decision = routed_request
        result = dsh_request_routing.run_natural_request(
            execution_config=str(configuration), description=description, llm=Model(decision),
            identity_reader=lambda *_: {"model": model, "digest": "1" * 64},
        )
        assert (source / "Library/Arithmetic.cs").read_bytes() == original
        return result, requests
    command = bridge.OpenTaskRun(execution_config_ref=_ref(configuration), intent="Make Double return twice its input.")
    bound = command.bind()
    if navigation:
        pilot.validate_navigation_experiment(bound.execution_config_ref, requirement(), wall_seconds=900)
    result = bridge.execute_task_run(bridge.OpenTaskRun(bound.execution_config_ref, command.intent))
    assert (source / "Library/Arithmetic.cs").read_bytes() == original
    return result, requests


@pytest.mark.parametrize("surface", ["legacy", "intent-v2"])
def test_natural_explanation_delivers_source_evidence_without_candidate(repository_workspace, monkeypatch, surface):
    modern = surface == "intent-v2"
    answer = "Double currently returns its input because its source returns value directly."

    def decide(turn, current, last):
        assert current["delivery_goal"] == "explain"
        if turn == 1:
            return ("Read" if modern else "source_read"), {"path": "Library/Arithmetic.cs"}
        assert turn == 2 and "=> value;" in last["text"]
        return ("SubmitExplanation" if modern else "submit_explanation"), {
            "answer": answer, "evidence_refs": [last["source_view_ref"]],
        }

    result, requests = controlled_entry(
        repository_workspace, monkeypatch, next_action=decide, tool_surface=surface,
        routed_request=("Why does Double return its original argument?", {
            "action": "modify_project", "target_id": "configured_project", "project_name": "",
            "clarification": "", "delivery_goal": "explain",
        }),
    )
    assert result["status"] == "explained", result.get("reason")
    assert result["decision"]["delivery_goal"] == "explain"
    assert len(requests) == 2
    menu = {tool["function"]["name"] for tool in requests[0]["tools"]}
    assert ("SubmitExplanation" if modern else "submit_explanation") in menu
    assert not menu.intersection({"Edit", "candidate_submit", "Check", "candidate_check", "RequestReview", "finish"})
    product = result["product_result"]
    assert product["explanation"]["answer"] == answer
    assert product["explanation"]["verification_label"] == "实际行为未验证"
    assert product["explanation"]["evidence"][0]["path"] == "Library/Arithmetic.cs"
    assert read_bound_json(product["explanation_ref"]) == product["explanation"]
    assert product["actual_write_performed"] is False
    assert product["task_agent_outcome"]["candidate_ref"] is None
    assert product["task_agent_outcome"]["check_ref"] is None
    outcome_reference = product["outcome_summary_ref"]
    outcome = read_bound_json(outcome_reference)
    assert outcome["run_id"] == product["run_id"]
    assert outcome["outcome"]["result"]["terminal"]["explanation_ref"] == product["explanation_ref"]
    assert list(Path(outcome_reference["path"]).parent.glob("*.json")) == [Path(outcome_reference["path"])]


def test_paused_natural_explanation_resumes_to_one_answer(repository_workspace, monkeypatch):
    answer = "Double returns value directly in the current source."

    def decide(turn, current, last):
        assert current["delivery_goal"] == "explain"
        if turn <= 4:
            return "source_search", {"query": "UnmatchedType", "path_prefix": "Library/Arithmetic.cs"}
        if turn == 5:
            return "source_read", {"path": "Library/Arithmetic.cs"}
        assert turn == 6
        return "submit_explanation", {"answer": answer, "evidence_refs": [last["source_view_ref"]]}

    routed, requests = controlled_entry(
        repository_workspace, monkeypatch, next_action=decide,
        routed_request=("Why does Double return its original argument?", {
            "action": "modify_project", "target_id": "configured_project", "project_name": "",
            "clarification": "", "delivery_goal": "explain",
        }),
    )
    assert routed["status"] == "suspended" and len(requests) == 4
    paused = routed["product_result"]
    result = bridge.execute_task_run(bridge.ResumeTaskRun(
        run_ref=_ref(Path(routed["execution_config_path"])), resume_ref=paused["resume_ref"],
    ))
    assert isinstance(result, bridge.TaskRunExplained) and len(requests) == 6
    assert result.run_id == paused["run_id"]
    assert result.explanation["answer"] == answer
    assert result.explanation["verification_label"] == "实际行为未验证"
    manifest = read_bound_json(result.evidence_bundle_ref)
    assert manifest["outcome_summary_ref"] == result.run_outcome_ref
    outcome_files = list(Path(result.run_outcome_ref["path"]).parent.glob("*.json"))
    assert outcome_files == [Path(result.run_outcome_ref["path"])]


def test_repeated_zero_match_search_suspends_before_more_model_spend(repository_workspace, monkeypatch):
    """Replay the observed failure pattern at normal entry with controlled model/SDK boundaries."""
    result, requests = controlled_entry(repository_workspace, monkeypatch, repeated_navigation=True)
    assert isinstance(result, bridge.TaskRunSuspended), result
    assert len(requests) == 4  # One distinct return followed by the existing three-repeat signal.


def test_early_repeated_return_guidance_reaches_model_before_same_suspension(
    repository_workspace,
    monkeypatch,
):
    result, requests = controlled_entry(
        repository_workspace,
        monkeypatch,
        repeated_navigation=True,
        repeated_return_guidance_policy="early_repeated_return_guidance_v1",
    )

    assert isinstance(result, bridge.TaskRunSuspended), result
    assert len(requests) == 4


def test_normal_cli_inspects_pauses_and_resumes_to_candidate_without_replaying_tools(
    repository_workspace, monkeypatch, capsys,
):
    saved = {}

    def decide(turn, current, last):
        revision = current["current_revision_ref"]
        if turn <= 5:
            return "source_search", {"parent_revision_ref": revision,
                "root_id": "target", "path_prefix": "Library/Arithmetic.cs", "query": "Dictionary<string, T>"}
        if turn == 6:
            return "source_read", {"parent_revision_ref": revision, "path": "Library/Arithmetic.cs"}
        if turn == 7:
            saved["view"] = last["source_view_ref"]
            return "candidate_submit", {"edits": [{
                "source_view_ref": saved["view"],
                "line_range": {"start_line": 1, "line_count": 1},
                "after_text": "public static class Arithmetic { public static int Double(int value) => value * 2; }"}]}
        if turn == 8:
            return "candidate_check", {"candidate_ref": revision}
        assert turn == 9 and last["status"] == "passed"
        return "finish", {"candidate_ref": revision, "check_ref": last["check_ref"]}

    paused, requests = controlled_entry(repository_workspace, monkeypatch, next_action=decide)
    assert isinstance(paused, bridge.TaskRunSuspended) and len(requests) == 4
    inspected = bridge.inspect_run(execution_config=paused.run_ref["path"], run_id=paused.run_id)
    assert inspected["status"] == "suspended" and inspected["model_calls_performed"] == 0
    assert inspected["suspension"]["reason"] == "TASK_AGENT_REPEATED_ZERO_MATCH_SEARCH"
    assert len(requests) == 4
    trace = inspected["manifest"]["execution_observations"]
    assert any(row["name"] == "task.agent.suspended" for row in trace.values())
    capsys.readouterr()
    args = ["--execution-config", paused.run_ref["path"], "--advance-task", paused.run_id]
    assert bridge.main(args) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["status"] == "suspended" and second["run_id"] == paused.run_id
    assert second["resume_ref"] != paused.resume_ref and len(requests) == 5
    assert bridge.main(args) == 0
    final = json.loads(capsys.readouterr().out)
    assert final["status"] == "awaiting_delivery" and final["run_id"] == paused.run_id
    assert final["request_id"] == paused.request_id and len(requests) == 9
    outcome = read_bound_json(final["run_outcome_ref"])
    assert outcome["run_id"] == paused.run_id
    manifest = read_bound_json(final["evidence_bundle_ref"])
    assert manifest["outcome_summary_ref"] == final["run_outcome_ref"]
    runtime = outcome["outcome"]["costs"]["task_runtime"]
    assert runtime["unique_requests"] == runtime["reserved_budget_calls"] == 9
    from src.mod_agent.task_agent_v2_recovery import load_task_agent_checkpoint

    store = Path(paused.resume_ref["path"]).parents[2]
    pointer = json.loads(next((store / "v2/session-checkpoints").glob("*.json")).read_bytes())
    completed = load_task_agent_checkpoint(artifact_store_root=store, checkpoint_ref=pointer["checkpoint_ref"])
    assert completed["checkpoint"]["loop"]["completion"]["accepted"] is True


def test_pause_preserves_failed_candidate_and_baseline_for_takeover(repository_workspace, monkeypatch):
    from src.mod_agent.task_agent_v2_recovery import load_task_agent_checkpoint

    def decide(turn, current, last):
        revision = current["current_revision_ref"]
        if turn == 1:
            return "source_read", {"parent_revision_ref": revision, "path": "Library/Arithmetic.cs"}
        if turn == 2:
            return "candidate_submit", {"edits": [{
                "source_view_ref": last["source_view_ref"],
                "line_range": {"start_line": 1, "line_count": 1},
                "after_text": "public static class Arithmetic { public static int Double(int value) => value * 3; }"}]}
        if turn == 3:
            return "candidate_check", {"candidate_ref": revision}
        assert turn <= 7
        return "source_search", {"parent_revision_ref": revision,
            "path_prefix": "Library/Arithmetic.cs", "query": "Dictionary<string, T>"}

    paused, requests = controlled_entry(repository_workspace, monkeypatch, next_action=decide)
    assert isinstance(paused, bridge.TaskRunSuspended) and len(requests) == 7
    summary = paused.suspension
    assert summary["current_candidate_ref"] and summary["current_check_ref"]
    store = Path(paused.resume_ref["path"]).parents[2]
    loaded = load_task_agent_checkpoint(artifact_store_root=store, checkpoint_ref=paused.resume_ref["path"])
    state = loaded["state"]
    assert "=> value * 3;" in state.materialize(summary["current_candidate_ref"])["Library/Arithmetic.cs"]
    assert "=> value;" in state.materialize(state.contract["baseline_manifest_ref"])["Library/Arithmetic.cs"]
    check = state.load(summary["current_check_ref"])
    assert check["status"] == "behavior_failed"
    assert summary["whole_task_delivered"] is False


def test_admitted_budget_reaches_feedback_candidate_and_check(repository_workspace, monkeypatch):
    result, requests = controlled_entry(repository_workspace, monkeypatch, navigation=True)
    assert isinstance(result, bridge.TaskRunCompleted)
    assert result.status == "awaiting_delivery"
    assert len(requests) == 13


def test_navigation_phase_keeps_search_available_before_candidate(repository_workspace, monkeypatch):
    def decide(turn, current, last):
        revision = current["current_revision_ref"]
        if turn <= 8:
            return "source_search", {"parent_revision_ref": revision, "query": f"missing_{turn}"}
        if turn == 9:
            assert current["decision_phase"]["mode"] == "edit_or_specific_blocker"
            return "source_search", {"parent_revision_ref": revision, "query": "Double"}
        if turn == 10:
            assert "Arithmetic.cs" in json.dumps(last) and last.get("status") != "rejected_not_executed"
            return "source_read", {"parent_revision_ref": revision, "path": "Library/Arithmetic.cs"}
        if turn == 11:
            return "candidate_submit", {"edits": [{"source_view_ref": last["source_view_ref"],
                "line_range": {"start_line": 1, "line_count": 1},
                "after_text": "public static class Arithmetic { public static int Double(int value) => value * 2; }"}]}
        if turn == 12:
            return "candidate_check", {"candidate_ref": revision}
        assert turn == 13 and last["status"] == "passed"
        return "finish", {"candidate_ref": revision, "check_ref": last["check_ref"]}

    result, requests = controlled_entry(repository_workspace, monkeypatch, next_action=decide)
    assert isinstance(result, bridge.TaskRunCompleted) and result.status == "awaiting_delivery"
    assert len(requests) == 13


def test_public_failure_phase_keeps_search_and_experiment_tools_before_revision(repository_workspace, monkeypatch):
    def decide(turn, current, last):
        revision = current["current_revision_ref"]
        if turn in {1, 8}:
            if turn == 8:
                assert last["status"] == "capability_unavailable" and last["executed"] is False
            return "source_read", {"parent_revision_ref": revision, "path": "Library/Arithmetic.cs"}
        if turn in {2, 9}:
            multiplier = 3 if turn == 2 else 2
            return "candidate_submit", {"edits": [{"source_view_ref": last["source_view_ref"],
                "line_range": {"start_line": 1, "line_count": 1},
                "after_text": "public static class Arithmetic { public static int Double(int value) => value * "
                    + str(multiplier) + "; }"}]}
        if turn in {3, 10}:
            return "candidate_check", {"candidate_ref": revision}
        if 4 <= turn <= 7:
            assert current["decision_phase"]["mode"] == "repair_after_public_failure"
        if turn == 4:
            assert last["status"] == "behavior_failed"
            return "source_search", {"parent_revision_ref": revision, "query": "Double"}
        if turn == 5:
            assert "Arithmetic.cs" in json.dumps(last) and last.get("status") != "rejected_not_executed"
            return "test_catalog", {}
        if turn == 6:
            return "probe_submit", {"source_revision_ref": revision,
                "files": [{"relative_path": "probe/Program.cs", "content": "System.Console.WriteLine(1);"}],
                "entrypoint_id": "csharp_console", "rationale": "Check the remaining hypothesis",
                "expected_observation": "One console line"}
        if turn == 7:
            assert last["executed"] is False
            return "experiment_run", {"source_revision_ref": revision, "kind": "temporary_probe",
                "probe_artifact_ref": last["probe_artifact_ref"], "hypothesis": "Check the remaining hypothesis",
                "expected_observation": "One console line"}
        assert turn == 11 and last["status"] == "passed"
        return "finish", {"candidate_ref": revision, "check_ref": last["check_ref"]}

    result, requests = controlled_entry(repository_workspace, monkeypatch, next_action=decide)
    assert isinstance(result, bridge.TaskRunCompleted) and result.status == "awaiting_delivery"
    assert len(requests) == 11


@pytest.mark.parametrize("via_router", [False, True], ids=["task-run", "natural-request"])
def test_observed_line_range_forms_candidate_and_check_through_normal_task_run(
    repository_workspace, monkeypatch, via_router,
):
    """Scope: source-backed range selection through the existing TaskRun interface.

    为什么要有它：省去模型抄写旧代码必须仍能形成真实候选和检查，并保留可重算的原始调用来源。
    """
    saved = {}

    def decide(turn, current, last):
        revision = current["current_revision_ref"]
        if turn == 1:
            return "source_read", {"path": "Library/Arithmetic.cs", "start_line": 1, "line_count": 1}
        if turn == 2:
            saved["old"] = last["text"].removeprefix("1:")
            return "candidate_submit", {"edits": [{
                "source_view_ref": last["source_view_ref"],
                "line_range": {"start_line": 1, "line_count": 1},
                "after_text": "public static class Arithmetic { public static int Double(int value) => value * 2; }",
            }]}
        if turn == 3:
            assert last["candidate_ref"] == revision, last
            return "candidate_check", {"candidate_ref": revision}
        assert turn == 4 and last["status"] == "passed"
        return "finish", {"candidate_ref": revision, "check_ref": last["check_ref"]}

    route = ("Fix Double to return twice its input.", {
        "action": "modify_project", "target_id": "configured_project", "project_name": "",
        "clarification": "", "delivery_goal": "repair",
    }) if via_router else None
    result, requests = controlled_entry(repository_workspace, monkeypatch, next_action=decide, routed_request=route)
    if via_router:
        assert result["status"] == "awaiting_delivery", result.get("reason")
        assert result["decision"]["delivery_goal"] == "repair"
        product = result["product_result"]
        manifest = json.loads((Path(product["run_root"]) / "run_manifest.json").read_bytes())
        run_id, outcome_ref = product["run_id"], product["outcome_summary_ref"]
    else:
        assert result.status == "awaiting_delivery"
        manifest = read_bound_json(result.evidence_bundle_ref)
        run_id, outcome_ref = result.run_id, result.run_outcome_ref
    assert len(requests) == 4
    terminal = read_bound_json(manifest["terminal_record"])
    execution = read_bound_json(terminal["task_agent_outcome"]["execution_ref"])
    origin = next(row for row in execution["completed_tool_records"] if row["name"] == "candidate_submit")
    raw = read_bound_json(origin["arguments_ref"])
    assert "before_text" not in raw["edits"][0]
    assert raw["edits"][0]["line_range"] == {"start_line": 1, "line_count": 1}
    assert "path" not in raw["edits"][0]
    assert origin["effective_arguments"]["edits"][0]["path"] == "Library/Arithmetic.cs"
    assert origin["effective_arguments"]["edits"][0]["before_text"] == saved["old"]
    assert "line_range" not in origin["effective_arguments"]["edits"][0]
    outcome = read_bound_json(outcome_ref)
    assert outcome["run_id"] == manifest["run_id"] == run_id
    assert outcome["outcome"]["costs"]["task_runtime"]["unique_requests"] == 4


@pytest.mark.parametrize("model_calls,reads", [(1, None), (3, 1)])
def test_budget_stop_without_candidate_returns_blocked_evidence(repository_workspace, monkeypatch, model_calls, reads):
    result, requests = controlled_entry(repository_workspace, monkeypatch, model_calls=model_calls, reads=reads)
    assert isinstance(result, bridge.TaskRunCompleted)
    assert result.status == "blocked"
    assert len(requests) == model_calls
    manifest = read_bound_json(result.evidence_bundle_ref)
    terminal = read_bound_json(manifest["terminal_record"])
    outcome = read_bound_json(result.run_outcome_ref)
    assert terminal["status"] == terminal["current_stage"] == "blocked"
    assert outcome["run_id"] == result.run_id and outcome["request_id"] == result.request_id
    assert terminal["actual_write_performed"] is False
    assert terminal["model_call_budget"]["consumed"] == model_calls
    assert terminal["task_agent_outcome"]["candidate_ref"] is None
    assert terminal["task_agent_outcome"]["check_ref"] is None
    assert any("BUDGET" in row["code"] for row in terminal["blockers"])
    loop = read_bound_json(terminal["task_agent_outcome"]["loop_result_ref"])
    assert loop["read_units"] == 1
    assert sum(row["status"] == "completed" for row in loop["call_records"].values()) == 1
    if reads is not None:
        rejected = [row for row in loop["call_records"].values() if row["status"] == "not_dispatched"]
        assert len(rejected) == 1
        assert rejected[0]["result"]["output"]["code"] == "TASK_AGENT_READ_BUDGET_EXCEEDED"


def test_normal_task_run_preserves_identity_and_evidence_for_incomplete_range_rejection(
    repository_workspace, monkeypatch
):
    """Scope: OpenTaskRun through execute_task_run with one rejected current-source edit.

    为什么要有它：会话内反馈通过不能替代正常产品入口，Run身份、预算、权限、无候选和证据包必须在同一条真实终态链上成立。
    """
    saved = {}

    def decide(turn, current, last):
        revision = current["current_revision_ref"]
        if turn == 1:
            saved.update(
                task_contract_ref=current["task_contract_ref"],
                binding_registry_ref=current["binding_registry_ref"],
                revision=revision,
            )
            return "source_read", {"parent_revision_ref": revision, "path": "Library/Arithmetic.cs"}
        if turn == 2:
            saved["view"] = last["source_view_ref"]
        else:
            assert turn == 3
            assert last["status"] == "rejected_not_executed"
            assert last["code"] == "TASK_AGENT_CANDIDATE_ARGUMENTS_INVALID"
            message = "\n".join(last["argument_errors"])
            assert "line_range must select complete lines" in message
            assert current["task_contract_ref"] == saved["task_contract_ref"]
            assert current["binding_registry_ref"] == saved["binding_registry_ref"]
            assert revision == saved["revision"]
            assert current["cumulative_resources"]["model_calls"] == 2
            assert current["cumulative_resources"]["reads"] == 1
        return "candidate_submit", {"edits": [{
            "source_view_ref": saved["view"],
            "line_range": {"start_line": 2, "line_count": 1},
            "after_text": "public static class Arithmetic { public static int Double(int value) => value * 2; }\n",
        }]}

    result, requests = controlled_entry(repository_workspace, monkeypatch, next_action=decide)
    assert isinstance(result, bridge.TaskRunCompleted) and result.status == "blocked"
    assert len(requests) == 3
    manifest = read_bound_json(result.evidence_bundle_ref)
    terminal = read_bound_json(manifest["terminal_record"])
    outcome = read_bound_json(result.run_outcome_ref)
    assert manifest["run_id"] == outcome["run_id"] == result.run_id
    assert outcome["request_id"] == result.request_id
    assert terminal["actual_write_performed"] is False
    task = terminal["task_agent_outcome"]
    assert task["candidate_ref"] is None and task["check_ref"] is None
    assert task["task_contract_ref"] == saved["task_contract_ref"]
    assert task["binding_registry_ref"] == saved["binding_registry_ref"]
    runtime = outcome["outcome"]["costs"]["task_runtime"]
    assert runtime["unique_requests"] == runtime["reserved_budget_calls"] == 3
