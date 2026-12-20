"""Intentional pauses retain real task evidence and resume without another allowance.

为什么要有它：受控正常入口需要验证安全暂停、只读接管与累计恢复，而不产生真实模型费用。
"""
import json
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.libs.llm.agent_turn import (
    AgentMessage,
    AgentToolExchange,
    AgentToolResult,
    AgentTurnRequest,
)
from src.mod_agent.model_qualification import canonical_hash, read_bound_json
from src.mod_agent.task_agent_loop import TaskAgentSuspended
from src.mod_agent.task_agent_v2_execution import (
    NAVIGATION_PROGRESS_POLICY,
    TaskAgentExecutionV2,
    assess_v2_navigation_progress,
)
from src.mod_agent.task_agent_v2_recovery import (
    TaskAgentRecoveryJournal,
    inspect_v2_suspension,
    load_task_agent_checkpoint,
    resume_v2_task_agent,
)
from src.mod_agent.task_agent_v2_tools import TaskAgentSessionV2
from src.mod_agent.task_agent_v2_working_state import update_working_state
from tests.unit.test_csharp_repository_product_entry import (
    repository_workspace as repository_workspace,
)
from tests.unit.test_navigation_task_run_entry import controlled_entry


def _search(identifier, *, query="missing", matches=None, executed=True):
    matches = [] if matches is None else matches
    result = AgentToolResult(identifier, "source_search", {"execution": "executed" if executed else "reused",
        "value": {"matches": matches, "total_matches": len(matches)}})
    native = {"content": "", "tool_calls": [{"id": identifier, "function": {
        "name": "source_search", "arguments": {"query": query, "parent_revision_ref": "revision"}}}]}
    return AgentToolExchange((result,), native, 1)


def _request(exchanges):
    return AgentTurnRequest((AgentMessage("user", "repair"),), historical_tool_exchanges=tuple(exchanges))


def test_progress_assessment_is_narrow_and_does_not_mutate_last_request_state():
    boundary = {"task_contract_ref": "task", "current_revision_ref": "revision",
        "registry_ref": "bindings", "current_check_ref": None}
    history = [_search(str(index)) for index in range(4)]
    before = update_working_state(None, _request(history[:3]), **boundary)
    retained = deepcopy(before)
    assessment = assess_v2_navigation_progress(before, _request(history), **boundary)
    assert assessment["should_suspend"] is True
    assert assessment["consecutive_repeated_returns"] == 3
    assert before == retained
    assert assess_v2_navigation_progress(before, _request(history),
        **{**boundary, "current_revision_ref": "new-source"})["should_suspend"] is False
    for changed in (_search("changed", query="other"), _search("changed", matches=[{"text": "new evidence"}]),
                    _search("changed", executed=False)):
        assert assess_v2_navigation_progress(before, _request([*history, changed]), **boundary)["should_suspend"] is False
    distinct = [_search(str(index), query=f"different-{index}") for index in range(12)]
    assert assess_v2_navigation_progress(None, _request(distinct), **boundary)["should_suspend"] is False


@pytest.mark.parametrize("pattern", ["alternating_queries", "reads_between_searches"])
def test_only_four_consecutive_identical_searches_may_suspend(pattern):
    boundary = {"task_contract_ref": "task", "current_revision_ref": "revision",
        "registry_ref": "bindings", "current_check_ref": None}
    if pattern == "alternating_queries":
        history = [_search(str(index), query=query) for index, query in enumerate(["A", "B", "A", "B", "A"])]
    else:
        history = [_search("first")]
        for index in range(3):
            native = {"content": "", "tool_calls": [{"id": f"read-{index}", "function": {
                "name": "source_read", "arguments": {"path": "same.cs", "parent_revision_ref": "revision"}}}]}
            history.append(AgentToolExchange((AgentToolResult(f"read-{index}", "source_read",
                {"execution": "executed", "value": {"text": "same source"}}),), native, 1))
        history.append(_search("last"))
    assert assess_v2_navigation_progress(None, _request(history), **boundary)["should_suspend"] is False


def _paused(root, monkeypatch, *, repeated_return_guidance_policy=None):
    result, requests = controlled_entry(root, monkeypatch, repeated_navigation=True,
        repeated_return_guidance_policy=repeated_return_guidance_policy)
    checkpoint = Path(result.resume_ref["path"])
    store = checkpoint.parents[2]
    return result, requests, store


def test_early_repeated_return_guidance_policy_is_bound_and_restored(
    repository_workspace,
    monkeypatch,
):
    result, requests, store = _paused(
        repository_workspace,
        monkeypatch,
        repeated_return_guidance_policy="early_repeated_return_guidance_v1",
    )
    loaded = load_task_agent_checkpoint(
        artifact_store_root=store,
        checkpoint_ref=result.resume_ref["path"],
    )

    assert loaded["host"]["repeated_return_guidance_policy"] == "early_repeated_return_guidance_v1"
    with pytest.raises(TaskAgentSuspended) as resumed:
        resume_v2_task_agent(artifact_store_root=store, checkpoint_ref=result.resume_ref["path"])
    restored = load_task_agent_checkpoint(
        artifact_store_root=store,
        checkpoint_ref=resumed.value.checkpoint_ref,
    )
    assert restored["host"]["repeated_return_guidance_policy"] == "early_repeated_return_guidance_v1"
    assert len(requests) == 5


def test_intentional_pause_is_read_only_to_inspect_and_continue_keeps_resources(repository_workspace, monkeypatch):
    deadline = time.time() + 600
    monkeypatch.setenv("REPOFORGE_TASK_DEADLINE_UTC", str(deadline))
    result, requests, store = _paused(repository_workspace, monkeypatch)
    before = {str(path): path.read_bytes() for path in store.rglob("*") if path.is_file()}
    summary = inspect_v2_suspension(artifact_store_root=store, checkpoint_ref=result.resume_ref["path"])
    assert before == {str(path): path.read_bytes() for path in store.rglob("*") if path.is_file()}
    assert len(requests) == summary["model_call_budget"]["consumed"] == 4
    assert summary["current_candidate_ref"] is summary["current_check_ref"] is None
    assert summary["deadline_utc"] == deadline and summary["whole_task_delivered"] is False
    loaded = load_task_agent_checkpoint(artifact_store_root=store, checkpoint_ref=result.resume_ref["path"])
    assert loaded["host"]["progress_policy"] == NAVIGATION_PROGRESS_POLICY
    assert "repeated_return_guidance_policy" not in loaded["host"]
    initial = loaded["checkpoint"]
    assert initial["loop"]["terminal"] is initial["loop"]["completion"] is None
    assert initial["loop"]["phase"] == "ready"
    assert read_bound_json(summary["progress_receipt_ref"])["consecutive_repeated_returns"] == 3
    with pytest.raises(TaskAgentSuspended) as paused:
        resume_v2_task_agent(artifact_store_root=store, checkpoint_ref=result.resume_ref["path"])
    again = inspect_v2_suspension(artifact_store_root=store, checkpoint_ref=paused.value.checkpoint_ref)
    assert len(requests) == again["model_call_budget"]["consumed"] == 5
    assert again["run_id"] == result.run_id and again["request_id"] == result.request_id
    assert again["deadline_utc"] == deadline and again["cumulative_resources"]["reads"] == 5
    assert again["cumulative_resources"]["observation_bytes"] > summary["cumulative_resources"]["observation_bytes"]
    current = load_task_agent_checkpoint(artifact_store_root=store, checkpoint_ref=paused.value.checkpoint_ref)["checkpoint"]
    assert len(current["loop"]["call_records"]) == 5
    assert all(current["loop"]["call_records"][key] == value for key, value in initial["loop"]["call_records"].items())
    assert read_bound_json(again["progress_receipt_ref"])["consecutive_repeated_returns"] == 4
    assert not hasattr(paused.value, "outcome_finalization")


def test_forged_pause_assessment_is_rejected_without_new_model_requests(repository_workspace, monkeypatch):
    result, requests, store = _paused(repository_workspace, monkeypatch)
    loaded = load_task_agent_checkpoint(artifact_store_root=store, checkpoint_ref=result.resume_ref["path"])
    state, checkpoint = loaded["state"], deepcopy(loaded["checkpoint"])
    assessment = state.load(checkpoint["loop"]["suspension"]["progress_assessment_ref"])
    assessment["returned_call_count"] += 1
    checkpoint["loop"]["suspension"]["progress_assessment_ref"] = state.save("progress-assessment", assessment)
    forged = state.save("session-checkpoint", checkpoint)
    latest = state.root / "session-checkpoints" / (canonical_hash(state.contract_ref) + ".json")
    latest.write_text(json.dumps({"checkpoint_ref": forged, "host_config_ref": checkpoint["host_config_ref"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="SUSPENSION_ASSESSMENT_CHANGED"):
        inspect_v2_suspension(artifact_store_root=store, checkpoint_ref=forged)
    with pytest.raises(ValueError, match="SUSPENSION_ASSESSMENT_CHANGED"):
        resume_v2_task_agent(artifact_store_root=store, checkpoint_ref=forged)
    assert len(requests) == 4


def test_legacy_policy_remains_advisory_and_current_owner_must_match_recorded_bytes(monkeypatch):
    from src.mod_agent import task_agent_v2_recovery as recovery

    # The legacy missing selection must not consume even a ready repeated-return request.
    legacy = SimpleNamespace(_v2_progress_policy={}.get("progress_policy"))
    request = _request([_search(str(index)) for index in range(8)])
    assert TaskAgentExecutionV2.pause_v2_check(legacy, request, None) is None
    original = [{"path": "old-checkout/task_agent_loop.py", "sha256": "a" * 64},
        {"path": "old-checkout/task_agent_v2_execution.py", "sha256": "b" * 64}]
    current = [{**row, "path": "current-checkout/" + Path(row["path"]).name} for row in original]
    monkeypatch.setattr(recovery, "recovery_owner_references", lambda: current)
    recovery._validate_executing_owners({"owner_refs": original})
    current[1]["sha256"] = "c" * 64
    with pytest.raises(ValueError, match="EXECUTING_OWNER_CHANGED"):
        recovery._validate_executing_owners({"owner_refs": original})


@pytest.mark.parametrize("tamper", ["linked_counters", "duplicated_request_history", "latest_result_metadata"])
def test_linked_pause_evidence_forgery_cannot_replace_original_receipts(repository_workspace, monkeypatch, tamper):
    from src.mod_agent.interrupted_patch_admission import retained_request_from_document

    result, requests, store = _paused(repository_workspace, monkeypatch)
    loaded = load_task_agent_checkpoint(artifact_store_root=store, checkpoint_ref=result.resume_ref["path"])
    state, checkpoint = loaded["state"], deepcopy(loaded["checkpoint"])
    working = checkpoint["owner"]["working_state"]
    if tamper == "linked_counters":
        working["counts"]["repeated_returns"] += 10
        working["consecutive_repeated_returns"] += 10
        working["returned_evidence_fingerprints"].append("forged-evidence")
    elif tamper == "duplicated_request_history":
        history = checkpoint["loop"]["request"]["historical_tool_exchanges"]
        history.append(deepcopy(history[-1]))
    else:
        latest_result = checkpoint["loop"]["request"]["tool_results"][-1]
        record = checkpoint["loop"]["call_records"][latest_result["call_id"]]
        record["result"]["output"]["injected_metadata"] = "not returned by the tool"
        latest_result["output"] = deepcopy(record["result"]["output"])
        for event in checkpoint["loop"]["events"]:
            if event.get("event") == "tool_dispatch_completed" and event.get("call_id") == latest_result["call_id"]:
                event["output_sha256"] = canonical_hash(record["result"]["output"])
    request = retained_request_from_document(checkpoint["loop"]["request"])
    assessment = assess_v2_navigation_progress(working, request, task_contract_ref=state.contract_ref,
        current_revision_ref=state.current_revision_ref, registry_ref=state.registry_ref,
        current_check_ref=checkpoint["session"]["current_check"])
    checkpoint["loop"]["suspension"]["progress_assessment_ref"] = state.save("progress-assessment", assessment)
    forged = state.save("session-checkpoint", checkpoint)
    latest = state.root / "session-checkpoints" / (canonical_hash(state.contract_ref) + ".json")
    latest.write_text(json.dumps({"checkpoint_ref": forged, "host_config_ref": checkpoint["host_config_ref"]}), encoding="utf-8")
    error = {"linked_counters": "SUSPENSION_WORKING_COUNTERS_CHANGED",
        "duplicated_request_history": "SUSPENSION_REQUEST_HISTORY_CHANGED",
        "latest_result_metadata": "SUSPENSION_EXECUTION_RETURN_CHANGED"}[tamper]
    with pytest.raises(ValueError, match=error):
        inspect_v2_suspension(artifact_store_root=store, checkpoint_ref=forged)
    assert len(requests) == 4


@pytest.mark.parametrize("phase", ["response_ready", "dispatch_ready", "observations_charged"])
def test_received_fourth_search_can_recover_to_inspectable_pause_and_continue(repository_workspace, monkeypatch, phase):
    saved, turns, effects = [], [], []
    original_save, original_execute = TaskAgentRecoveryJournal.save, TaskAgentSessionV2._execute_owned

    def interrupt(journal, loop):
        reference = original_save(journal, loop)
        if not saved and loop["phase"] == phase and loop["model_turns"] == 4:
            saved.append((journal.state.store_root, reference))
            raise KeyboardInterrupt()
        return reference

    def record_effect(session, name, arguments, window=None):
        result = original_execute(session, name, arguments, window)
        if name == "source_search":
            effects.append(session._origin(name, arguments)["call_id"])
        return result

    def decide(turn, current, _last):
        turns.append(turn)
        assert turn <= 5
        return "source_search", {"parent_revision_ref": current["current_revision_ref"],
            "root_id": "target", "path_prefix": "Library/Arithmetic.cs", "query": "absent-fourth-search"}

    monkeypatch.setattr(TaskAgentRecoveryJournal, "save", interrupt)
    monkeypatch.setattr(TaskAgentSessionV2, "_execute_owned", record_effect)
    with pytest.raises(KeyboardInterrupt):
        controlled_entry(repository_workspace, monkeypatch, next_action=decide)
    store, reference = saved[0]
    assert turns == [1, 2, 3, 4]
    assert len(effects) == (4 if phase == "observations_charged" else 3)
    with pytest.raises(TaskAgentSuspended) as resumed:
        resume_v2_task_agent(artifact_store_root=store, checkpoint_ref=reference)
    summary = inspect_v2_suspension(artifact_store_root=store, checkpoint_ref=resumed.value.checkpoint_ref)
    assert summary["model_call_budget"]["consumed"] == summary["cumulative_resources"]["reads"] == 4
    assert turns == [1, 2, 3, 4] and effects == [f"controlled-{index}" for index in range(1, 5)]
    checkpoint = load_task_agent_checkpoint(artifact_store_root=store,
        checkpoint_ref=resumed.value.checkpoint_ref)["checkpoint"]
    origin = next(row for row in checkpoint["session"]["actual_calls"] if row["call_id"] == "controlled-4")
    request_directory = Path(origin["request_ref"]["path"]).parent
    receipt_directory = Path(origin["execution_receipt_ref"]["path"]).parent
    assert (request_directory != receipt_directory) is (phase != "observations_charged")
    with pytest.raises(TaskAgentSuspended) as continued:
        resume_v2_task_agent(artifact_store_root=store, checkpoint_ref=resumed.value.checkpoint_ref)
    final = inspect_v2_suspension(artifact_store_root=store, checkpoint_ref=continued.value.checkpoint_ref)
    assert final["run_id"] == summary["run_id"] and final["request_id"] == summary["request_id"]
    assert final["model_call_budget"]["consumed"] == final["cumulative_resources"]["reads"] == 5
    assert turns == [1, 2, 3, 4, 5] and effects == [f"controlled-{index}" for index in range(1, 6)]


def test_removing_suspension_marker_cannot_erase_retained_tool_history(repository_workspace, monkeypatch):
    result, requests, store = _paused(repository_workspace, monkeypatch)
    loaded = load_task_agent_checkpoint(artifact_store_root=store, checkpoint_ref=result.resume_ref["path"])
    state, checkpoint = loaded["state"], deepcopy(loaded["checkpoint"])
    checkpoint["loop"].pop("suspension")
    checkpoint["loop"]["request"].update(historical_tool_exchanges=[], tool_results=[], provider_state=None)
    forged = state.save("session-checkpoint", checkpoint)
    latest = state.root / "session-checkpoints" / (canonical_hash(state.contract_ref) + ".json")
    latest.write_text(json.dumps({"checkpoint_ref": forged, "host_config_ref": checkpoint["host_config_ref"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="SUSPENSION_REQUEST_HISTORY_CHANGED"):
        load_task_agent_checkpoint(artifact_store_root=store, checkpoint_ref=forged)
    assert len(requests) == 4


def test_deleting_final_call_cannot_hide_executed_provider_response(repository_workspace, monkeypatch):
    result, requests, store = _paused(repository_workspace, monkeypatch)
    loaded = load_task_agent_checkpoint(artifact_store_root=store, checkpoint_ref=result.resume_ref["path"])
    state, checkpoint = loaded["state"], deepcopy(loaded["checkpoint"])
    response = read_bound_json(checkpoint["details"]["provider_turns"][-1]["response_ref"])
    call_id = response["tool_calls"][-1]["call_id"]
    checkpoint["loop"].pop("suspension")
    checkpoint["loop"]["request"].update(historical_tool_exchanges=[], tool_results=[], provider_state=None)
    checkpoint["session"]["actual_calls"] = [row for row in checkpoint["session"]["actual_calls"]
        if row["call_id"] != call_id]
    checkpoint["loop"]["call_records"].pop(call_id)
    checkpoint["loop"]["events"] = [row for row in checkpoint["loop"]["events"]
        if not (row.get("event") == "tool_dispatch_completed" and row.get("call_id") == call_id)]
    forged = state.save("session-checkpoint", checkpoint)
    latest = state.root / "session-checkpoints" / (canonical_hash(state.contract_ref) + ".json")
    latest.write_text(json.dumps({"checkpoint_ref": forged, "host_config_ref": checkpoint["host_config_ref"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="READY_RESPONSE_CALL_RECORD_REQUIRED"):
        load_task_agent_checkpoint(artifact_store_root=store, checkpoint_ref=forged)
    assert len(requests) == 4
