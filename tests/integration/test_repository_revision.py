from pathlib import Path

from scripts import dsh_request_routing as routing
from src.mod_agent.model_qualification import read_bound_json
from tests.unit.test_navigation_task_run_entry import controlled_entry
from tests.unit.test_navigation_task_run_entry import repository_workspace as repository_workspace


def test_maintainer_revises_reviewed_candidate_in_reopened_conversation(
    repository_workspace, monkeypatch
):
    from src.mod_agent.task_agent_v2_state import TaskAgentV2State
    from tests.integration.test_intent_tool_surface import (
        _REPRODUCTION,
        _controlled_reproduction_process,
    )

    _controlled_reproduction_process(monkeypatch)

    source = repository_workspace / "source"
    mode = {
        "repository_workspace": str(source),
        "conversation_id": "original-chat",
        "explicit_repository_goal": "repair",
    }
    selected = routing.run_natural_request
    path = "Library/Arithmetic.cs"
    wrong = "public static class Arithmetic { public static int Double(int value) => value * 3; }"
    fixed = wrong.replace("* 3", "* 2")
    decision = {
        "action": "modify_project",
        "target_id": "configured_project",
        "project_name": "",
        "clarification": "",
        "delivery_goal": "repair",
    }

    def old_actions(turn, _current, _last):
        if turn > 6:
            return "Read", {"path": "missing/file.cs"}
        return [
            ("Run", {"target": "repro"}),
            ("Read", {"path": path}),
            ("Edit", {"path": path, "start_line": 1, "end_line": 1, "text": wrong}),
            ("Run", {"target": "repro"}),
            ("Check", {}),
            ("Plan", {"plan":{"hypothesis":"The runtime could have ignored the new assembly."}}),
        ][turn - 1]

    with monkeypatch.context() as first:
        first.setattr(
            routing, "run_natural_request", lambda **kw: selected(**kw, **mode, turn_id="original")
        )
        old, _ = controlled_entry(
            repository_workspace,
            first,
            tool_surface="intent-v2",
            public_reproduction=_REPRODUCTION,
            next_action=old_actions,
            routed_request=("Make Double return twice the input.", decision),
        )
    assert (
        old["status"] == "blocked"
        and old["product_result"]["repair_review"]["public_check_status"] == "behavior_failed"
    )
    old_run = old["product_result"]["run_id"]
    prior_stages = old["stage_ledger"]["stages"]
    assert (prior_stages[0]["status"], prior_stages[-1]["status"]) == ("unverified_hypothesis", "behavior_failed")
    observations = [row for row in prior_stages if row["stage"] == "reproduction"]
    assert [row["scope"] for row in observations] == ["baseline", "candidate"]
    for row in observations:
        report = old["product_result"]["repair_review"]["reports"]["before" if row["scope"] == "baseline" else "after"]
        assert row["report_count"] == len(report["reports"]) and row["status"] == "observed"
    current = {
        "execution_config": str(repository_workspace / "execution.json"),
        "description": "Fix the failed public case.",
        **mode,
        "revise_run_id": old_run,
    }
    denied = selected(**{**current, "conversation_id": "other-chat"}, turn_id="different")
    assert (
        denied["reason"] == "REPOSITORY_REVISION_PARENT_NOT_IN_CONVERSATION"
        and not denied["product_owner_invoked"]
    )
    old_source = (source / path).read_bytes()
    (source / path).write_bytes(old_source + b"\n// changed")
    denied = selected(**current, turn_id="changed")
    assert (
        denied["reason"] == "REPOSITORY_REVISION_SOURCE_CHANGED"
        and not denied["product_owner_invoked"]
    )
    (source / path).write_bytes(old_source)

    from scripts import dsh_run_request as bridge

    allocate = bridge.prepare_new_task
    worker = repository_workspace / "tool-surface.json"
    worker_bytes = worker.read_bytes()

    def change_before_allocation(**kwargs):
        worker.write_bytes(worker_bytes + b" ")
        return allocate(**kwargs)

    with monkeypatch.context() as replaced:
        replaced.setattr(bridge, "prepare_new_task", change_before_allocation)
        denied = selected(**current, turn_id="changed-worker-after-review")
    worker.write_bytes(worker_bytes)
    assert denied["status"] == "dispatch_failed" and denied["product_execution_started"] is False
    assert "CHANGED" in denied["reason"].upper() or "HASH" in denied["reason"].upper()

    def revise_actions(turn, current, last):
        if turn == 1:
            assert current["current_revision_ref"].startswith("v2/candidate/")
            return "Check", {}
        if turn == 2:
            assert last["status"] == "behavior_failed"
            return "Read", {"path": path}
        if turn == 3:
            assert wrong in last["text"]
            return "Edit", {"path": path, "start_line": 1, "end_line": 1, "text": fixed}
        return [("Check", {}), ("RequestReview", {})][turn - 4]

    monkeypatch.setattr(
        routing,
        "run_natural_request",
        lambda **kw: selected(**kw, **mode, revise_run_id=old_run, turn_id="revise"),
    )
    result, requests = controlled_entry(
        repository_workspace,
        monkeypatch,
        tool_surface="intent-v2",
        public_reproduction=_REPRODUCTION,
        next_action=revise_actions,
        routed_request=(current["description"], decision),
    )
    assert result["status"] == "awaiting_delivery", (
        result.get("reason"),
        result.get("product_result", {}).get("blockers"),
    )
    product = result["product_result"]
    assert product["run_id"] != old_run and (source / path).read_bytes() == old_source
    native = read_bound_json(product["task_agent_execution_ref"])
    state = TaskAgentV2State(Path(product["run_root"]) / "a", native["task_contract_ref"])
    assert state.materialize(native["imported_candidate_ref"])[path] == wrong
    assert state.materialize(native["candidate_ref"])[path] == fixed
    assert state.materialize(state.contract["baseline_manifest_ref"])[path] == old_source.decode()
    assert (
        read_bound_json(state.contract["revision_ref"])["parent_candidate_ref"]
        == old["product_result"]["repair_review"]["candidate_ref"]
    )
    assert product["repair_review"]["public_check_status"] == "passed"
    assert selected(**current, turn_id="revise")["product_result"]["run_id"] == product["run_id"]
    checks = [
        read_bound_json(row["result_ref"])["value"]
        for row in native["completed_tool_records"]
        if row["name"] == "candidate_check"
    ]
    assert [value["status"] for value in checks] == ["behavior_failed", "passed"]
    seed_check = state.load(checks[0]["check_ref"])
    context = read_bound_json(seed_check["request_ref"])
    origin = context["imported_submission"]
    assert (
        origin["run_id"] == old_run
        and origin["candidate_ref"] == old["product_result"]["repair_review"]["candidate_ref"]
    )
    assert (
        seed_check["report"]["imported_submission"] == origin
        and seed_check["candidate_ref"] == native["imported_candidate_ref"]
    )
    import pytest
    from scripts.dsh_repository_review import review_chat

    selection = dict(template=repository_workspace/"execution.json", workspace=source,
                     conversation_id=mode["conversation_id"],run_id=product["run_id"])
    archived = review_chat(**selection, candidate_ref=native["imported_candidate_ref"])
    assert archived["review"]["historical_candidate"] and archived["independent"] == {"status":"not_registered"}
    assert archived["review"]["public_check_status"] == "behavior_failed"
    assert "value * 3" in archived["review"]["unified_diff"]
    with pytest.raises(ValueError):
        review_chat(**selection, candidate_ref="v2/candidate/" + "0"*64 + ".json")

    from src.mod_agent.domain.csharp_repository_backend import validate_candidate_report_v2

    with pytest.raises(ValueError, match="CANDIDATE_IMPORT_ORIGIN_CHANGED"):
        validate_candidate_report_v2(
            seed_check["report"],
            context={**context, "imported_submission": {**origin, "run_id": product["run_id"]}},
        )
    assert "imported_submission" not in state.load(checks[1]["check_ref"])["report"]
    assert len(requests) == 5
    import json

    user_messages = [m["content"] for m in requests[0]["messages"] if m["role"] == "user"]
    assert "previous_stage_ledger" in json.dumps(user_messages)
    assert "unverified_hypothesis" in json.dumps(user_messages) and "ignored the new assembly" in json.dumps(user_messages)
    assert result["stage_ledger"]["stages"][-1]["status"] == "passed"
    from zipfile import ZipFile

    from scripts.dsh_repository_review import review, review_chat
    from scripts.package_repository_review import package_review

    history = result["historical_baseline"]
    assert (
        history["origin"] == "parent_repair_before"
        and history["status"] == "observed"
        and history["run_id"] == old_run
    )
    assert (
        history["reports"] == old["product_result"]["repair_review"]["reports"]["before"]["reports"]
    )
    assert old["product_result"]["repair_review"]["reports"]["after"]["status"] == "observed"
    selection = dict(
        run_id=product["run_id"], workspace=source, execution_config=result["execution_config_path"]
    )
    assert review(**selection)["historical_baseline"] == history
    reopened = dict(template=repository_workspace/"execution.json",workspace=source,conversation_id=mode["conversation_id"])
    assert review_chat(**reopened)["review"]["run_id"] == product["run_id"]
    assert review_chat(**reopened,run_id=old_run)["review"]["run_id"] == old_run
    with pytest.raises(ValueError):
        review_chat(**{**reopened,"conversation_id":"other-chat"},run_id=old_run)
    packed = package_review(repository_workspace / "revision.zip", **selection)
    with ZipFile(packed["path"]) as archive:
        archived = packed["observations"]["parent_repair_before"]
        assert archived["run_id"] == old_run and old_run in archive.read("README.md").decode()
        assert len(archived["files"]) == 1
        assert (
            archive.read(archived["files"][0]["member"])
            == Path(history["reports"][0]["artifact_ref"]["path"]).read_bytes()
        )
        assert (
            packed["observations"]["after"]["status"] == "not_observed"
            and packed["observations"]["after"]["files"] == []
        )
    for wrong_binding in ({"conversation_id": "other-chat"}, {"route_id": old["route_id"]}):
        assert (
            review(**selection, **wrong_binding)["historical_baseline"]["status"] == "unconfirmed"
        )
    saved_source = Path(state.load(state.contract["baseline_manifest_ref"])["source_root"]) / path
    old_bytes = saved_source.read_bytes()
    saved_source.write_bytes(old_bytes + b"\n// changed")
    assert review(**selection)["historical_baseline"]["status"] == "unconfirmed"
    saved_source.write_bytes(old_bytes)
    Path(history["reports"][0]["artifact_ref"]["path"]).write_bytes(b"changed")
    assert review(**selection)["historical_baseline"]["status"] == "unconfirmed"
