"""Exercise explanation evidence using the normal reproduction transaction and retained requests."""

import json
from pathlib import Path

import pytest

from src.mod_agent.domain.full_project_compilation import _ref
from src.mod_agent.task_agent_v2_experiment_tools import public_reproduction_dispatch_binding
from src.mod_agent.task_agent_v2_experiments import TaskAgentExperiments
from src.mod_agent.task_agent_v2_reproduction_evidence import reproduction_evidence
from src.mod_agent.task_agent_v2_state import TaskAgentV2State
from src.mod_agent.task_agent_v2_tools import resolve_tool_arguments
from tests.unit.test_run_public_reproduction_projection import (
    console_experiment as console_experiment,
)


@pytest.mark.parametrize("outcome,feedback,reminder,verified", [
    ("observed", "delivered", None, True),
    ("observed", "delivered", "delivered", True),
    ("observed", "delivered", "wrong_call", True),
    ("observed", "delivered", "missing", True),
    ("observed", "stale", None, False),
    ("observed", "missing", "delivered", False),
    ("observed", "wire_missing", None, False),
    ("observed", "wire_unavailable", None, False),
    ("observed", "previous", "delivered", True),
    ("build_failed", "delivered", None, False),
    ("unknown", "delivered", None, False),
])
def test_explanation_counts_only_bound_and_delivered_reproduction(console_experiment, monkeypatch, tmp_path,
        outcome, feedback, reminder, verified):
    backend = console_experiment.test_runner.backend
    profile = backend.profile.reference
    prior = console_experiment.state
    authority = prior.save("authority", {"schema": "task-agent-authority.v2", "scope": "file",
        "operation": "modify_existing", "public_reproduction_allowed": True, "execution_profile_ref": profile,
        "allowed_edit_paths": [], "read_roots": {"target": str(backend.source_root)}})
    state = TaskAgentV2State.create(prior.store_root, "explanation", backend.source_root,
        authority_ref=authority, contract_fields={"delivery_goal": "explain", "execution_profile_ref": profile,
            "resource_policy_ref": prior.save("resource", {})})
    experiments = TaskAgentExperiments(state=state, test_runner=console_experiment.test_runner)

    def save(name, data):
        path = tmp_path / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return _ref(path)

    revision = state.current_revision_ref
    registration = backend.profile.data["public_reproduction"]
    budget = {"policy": "task_total_only", "maximum": 10, "consumed": 1, "remaining": 9,
        "by_stage": {"initial_patch": {"consumed": 1}},
        "count_basis": "reserved_provider_invocations_not_transport_proof"}
    current = {"origin": "execution_host", "delivery_goal": "explain", "task_contract_ref": state.contract_ref,
        "current_revision_ref": revision, "execution_window": {"deadline_utc": None}, "model_call_budget": budget}
    messages = [{"role": "user", "content": {"current_task_state": current}}]
    notice = {"name": "submit_explanation", "call_id": "notice", "output": {
        "origin": "execution_host", "message_type": "task_agent_reproduction_reminder",
        "code": "TASK_AGENT_REPRODUCTION_NOT_ATTEMPTED", "status": "rejected_not_executed",
        "executed": False, "read_cost": 0, "source_revision_ref": revision, "operation": registration["operation"],
        "message": "还有公开复现尚未尝试。你可以在本次任务的权限和预算内选择是否执行。"}}
    run_request = save("run-request.json", {"messages": messages, "tool_results": [notice] if reminder else [],
        "tools": [{"name": "Run", "parameters": {"properties": {"target": {"enum": ["repro"]}}}}]})
    run_wire = save("run-provider-request.json", {"messages": [*messages, *([
        {"role": "assistant", "tool_calls": [{"id": "other" if reminder == "wrong_call" else notice["call_id"],
            "function": {"name": notice["name"], "arguments": {}}}]},
        {"role": "tool", "tool_name": notice["name"], "content": json.dumps(notice["output"])},
    ] if reminder in {"delivered", "wrong_call"} else [])]})
    arguments = {"target": "repro"}
    response = {"tool_calls": [{"call_id": "run", "name": "Run", "arguments": arguments}]}
    origin = {"name": "Run", "call_id": "run", "turn": 1, "request_ref": run_request, "arguments": arguments,
        "response_ref": save("run-response.json", response),
        "arguments_ref": save("arguments.json", arguments)}
    origin["effective_arguments"], origin["argument_resolution"] = resolve_tool_arguments("Run", arguments, run_request)

    def launch(_backend, *, run, **_kwargs):
        path = Path(run) / "public.md"
        path.write_text("original report", encoding="utf-8")
        reports = ([{"name": path.name, "format": "github_markdown", "format_matches": True,
            "measurement_present": True, "artifact_ref": _ref(path)}] if outcome == "observed" else None)
        return {"status": outcome, "reason": None, "command_started": {
            "observed": True, "build_failed": False, "unknown": None}[outcome],
            "reports": reports, "application_exit_code": 0 if reports else None, "process_refs": {}}

    monkeypatch.setattr("src.mod_agent.domain.public_reproduction.run_console_reproduction", launch)
    binding = public_reproduction_dispatch_binding(state, origin, profile, revision)
    output = experiments.public_reproduction_run(source_revision_ref=revision, operation_id="run",
        model_origin={key: origin[key] for key in ("call_id", "response_ref", "arguments_ref")}, dispatch_binding=binding)
    origin["execution_receipt_ref"] = save("run-receipt.json", {"origin": origin, "output": output,
        "task_head": state.head})
    value = {**output, **({"version_ref": "another-version"} if feedback == "stale" else {})}
    exposure = {"execution": "executed", "value": value}
    following = save("explain-request.json", {"messages": messages, "tool_results": [] if feedback == "missing" else [
        {"name": "Run", "call_id": "run", "output": exposure}]})
    wire = save("provider-request.json", {"messages": [] if feedback == "wire_missing" else [
        {"role": "tool", "tool_name": "Run", "content": json.dumps(exposure)}]})
    turns = [{"status": "responded", "turn": 1, "request_ref": run_request, "response_ref": save("turn-response.json", response),
         "provider_request_ref": run_wire},
        {"status": "responded", "turn": 2, "request_ref": following, "response_ref": save("answer-response.json", {}),
         **({} if feedback == "wire_unavailable" else {"provider_request_ref": wire})}]
    delivered = following if feedback in {"delivered", "previous"} else None
    if feedback == "previous":
        following = save("later-request.json", {"messages": messages, "tool_results": []})
        turns.append({"status": "responded", "turn": 3, "request_ref": following,
                      "response_ref": save("later-response.json", {})})
        origin.update(role="upstream", event={"call_id": "run"}, result_ref=save("result.json", exposure))

    evidence, actual = reproduction_evidence(state, following, calls=[origin], turns=turns)
    assert actual is verified
    assert evidence["attempted"] is True and evidence["command_started"] is output["command_started"]
    assert evidence["initiator"] == ("reminded" if reminder == "delivered" else "autonomous")
    assert evidence["feedback_delivered"] is (delivered is not None)
    assert evidence["feedback_request_ref"] == delivered
    assert evidence["feedback_provider_request_ref"] == (wire if delivered else None)
    assert evidence["result_ref"] == output["result_ref"]
    if outcome == "observed":
        report, = evidence["reports"]
        assert Path(report["artifact_ref"]["path"]).read_text(encoding="utf-8") == "original report"
