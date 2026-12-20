import json
from pathlib import Path

import pytest

from src.mod_agent.public_test_catalog import PAGED_CATALOG, catalog_page, discovery_feedback
from src.mod_agent.task_agent_v2_experiments import (
    ExperimentRejectedError,
    TaskAgentExperiments,
    _file_ref,
)
from src.mod_agent.task_agent_v2_state import TaskAgentV2State
from tests.unit.test_task_agent_v2_admission import action
from tests.unit.test_task_agent_v2_admission import session as session
from tests.unit.test_task_agent_v2_experiments import ControlledTests
from tests.unit.test_task_agent_v2_state import state as state


def test_catalog_page_uses_immutable_groups_and_ids_without_executing_again(state):
    runner = ControlledTests()
    original = runner.read_public_report("registered")
    original["checks"] = [
        {
            "check_id": f"{i}:{j}",
            "test_definitions": [{"class_name": "Suite.Mixed", "method_name": f"Scenario{i:03}"}],
        }
        for i in range(18)
        for j in range(250)
    ]
    runner.read_public_report = lambda _: original
    experiments = TaskAgentExperiments(state=state, test_runner=runner)
    entire = experiments.test_catalog("registered")
    ref = entire["catalog_ref"]
    first = catalog_page(state, ref)
    second = catalog_page(state, ref, offset=first["next_offset"])
    last = catalog_page(state, ref, offset=second["next_offset"])
    assert len(json.dumps(first).encode()) < 4096
    assert first["total_groups"] == 18 and last["next_offset"] is None
    assert [e["test_id"] for page in (first, second, last) for e in page["entries"]] == [
        e["test_id"] for e in entire["entries"]
    ]
    match = catalog_page(state, ref, query="sCeNaRiO009")
    assert match["matching_groups"] == 1 and match["entries"][0]["observed_cases"] == 250
    assert catalog_page(state, ref, query="unknown")["entries"] == []
    assert not runner.calls
    picked = match["entries"][0]["test_id"]
    result = experiments.registered_tests_run(
        source_revision_ref="baseline",
        catalog_ref=ref,
        test_ids=[picked],
        operation_id="found-on-page",
    )
    assert (
        result["executed"]
        and runner.calls[0][0]["source_check_ids"] == entire["entries"][9]["source_check_ids"]
    )
    with pytest.raises(ExperimentRejectedError, match="UNREGISTERED_TEST_ID"):
        experiments.registered_tests_run(
            source_revision_ref="baseline",
            catalog_ref=ref,
            test_ids=["fake"],
            operation_id="invalid",
        )
    payload = state.load(ref)
    payload["task_contract_ref"] = "different-contract"
    with pytest.raises(ExperimentRejectedError, match="CATALOG_TASK_MISMATCH"):
        catalog_page(state, state.save("test-catalog", payload))
    with pytest.raises(ExperimentRejectedError, match="CATALOG_REFERENCE_INVALID"):
        catalog_page(state, "../private")


def test_discovery_failure_projects_native_compiler_evidence(state, tmp_path):
    report = tmp_path / "discovery.json"
    diagnostic = {
        "severity": "error",
        "file": str(tmp_path / "source" / "A.cs"),
        "line": 3,
        "column": 7,
        "code": "CS1002",
        "message": "missing token",
    }
    warnings = [{"severity": "warning", "file": "A.cs", "message": "x" * 400} for _ in range(300)]
    report.write_text(
        json.dumps(
            {
                "source_root": str(tmp_path / "source"),
                "source_inputs": [{"path": "A.cs"}],
                "observations": [
                    {
                        "check_id": "repository_compilation",
                        "expected": "compiles",
                        "observed": {"status": "failed", "diagnostics": [*warnings, diagnostic]},
                    }
                ],
            }
        ),
        "utf-8",
    )
    native = {
        "schema": "task-agent-experiment-result.v2",
        "request": {
            "task_contract_ref": state.contract_ref,
            "source_revision_ref": state.current_revision_ref,
            "kind": "public_test_discovery",
        },
        "status": "failed",
        "executed": True,
        "grants_acceptance": False,
        "verification_scope": "exploration_only",
        "observations": {
            "tests_executed": 0,
            "passed": False,
            "exit_code": 1,
            "verification_ref": _file_ref(report),
            "observations": json.loads(report.read_bytes())["observations"],
        },
    }
    ref = state.save("experiment-result", native)
    before = {k: v for k, v in native.items() if k not in {"request", "schema"}}
    before.update(result_ref=ref, catalog_status="unavailable", catalog_reason="TESTS_NOT_EXECUTED")
    projected = discovery_feedback(state, before)
    compact = projected["discovery_receipt"]
    assert not projected.get("entries") and projected["catalog_status"] == "unavailable"
    assert compact["executed"] and compact["tests_executed"] == 0 and compact["result_ref"] == ref
    assert compact["first_compiler_error"] == {**diagnostic, "file": "A.cs"}
    assert compact["diagnostic_count"] == 301 and len(json.dumps(projected)) < 1700
    assert state.load(ref) == native
    with pytest.raises(ValueError, match="DISCOVERY_RESULT_CHANGED"):
        discovery_feedback(state, {**before, "status": "completed"})


def test_old_and_new_tool_contracts_keep_distinct_page_schemas(session, tmp_path):
    from dataclasses import asdict, replace
    from types import SimpleNamespace

    from jsonschema import Draft202012Validator

    from src.libs.llm.agent_turn import AgentTurnResponse
    from tests.unit.test_task_agent_v2_admission import response

    old = session.state
    native = action(session, "test_catalog").definition.parameters
    assert "catalog_ref" not in native["properties"]
    session.state = TaskAgentV2State.create(
        old.store_root,
        "paged",
        Path(tmp_path) / "source",
        {"dep": tmp_path / "dependency"},
        ["A.cs", "B.cs"],
        old.contract["authority_ref"],
        contract_fields={"test_catalog_feedback": PAGED_CATALOG},
    )
    session.owner._v2_state = session.state
    runner = ControlledTests()
    session._experiments = TaskAgentExperiments(state=session.state, test_runner=runner)
    catalog = session._experiments.test_catalog("public")
    schema = Draft202012Validator(action(session, "test_catalog").definition.parameters)
    lookup = {"catalog_ref": catalog["catalog_ref"], "query": "Existing", "offset": 0}
    assert schema.is_valid(lookup) and schema.is_valid({"execute_discovery": True})
    assert not schema.is_valid({"offset": 1}) and not schema.is_valid(
        {**lookup, "execute_discovery": True}
    )
    session.current_check = session.state.save(
        "check", {"report": {"verification_ref": "public"}, "status": "passed"}
    )
    turns = []

    def choose(name, arguments, key):
        return replace(
            response(name, arguments, key),
            provider_state={
                "content": "",
                "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
            },
        )

    def complete(request):
        bound = session.owner.prepare_decision_request(request, session)
        session.bind_actual_request(
            session.owner._save(f"page-turn-{len(turns)}.json", asdict(bound))
        )
        turns.append(bound)
        if len(turns) == 1:
            return choose("test_catalog", {}, "initial")
        actual = request.tool_results[-1].output["value"]
        if len(turns) == 2:
            assert actual["catalog_ref"] == catalog["catalog_ref"] and actual["total_groups"] == 2
            return choose("test_catalog", lookup, "lookup")
        if len(turns) == 3:
            assert actual["matching_groups"] == 1
            return choose(
                "experiment_run",
                {
                    "kind": "registered_test",
                    "catalog_ref": actual["catalog_ref"],
                    "test_ids": [actual["entries"][0]["test_id"]],
                    "hypothesis": "check",
                    "expected_observation": "same group",
                },
                "selection",
            )
        assert actual["executed"] and actual["status"] == "completed"
        return AgentTurnResponse(
            "ollama_chat_local", "local", "", (), stop_reason="refusal", provider_state={}
        )

    outcome = session.run(SimpleNamespace(complete_turn=complete), session.observe_dispatch_event)
    assert len(turns) == 4 and len(runner.calls) == 1, outcome
