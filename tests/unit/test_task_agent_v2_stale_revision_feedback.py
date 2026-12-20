"""A valid historical read remains readable but cannot anchor a repair to the active candidate."""
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from src.libs.llm.agent_turn import AgentTurnResponse
from src.mod_agent.task_agent_loop import TaskCandidateRevisionInputError
from tests.unit.test_task_agent_v2_admission import action, response
from tests.unit.test_task_agent_v2_line_endings import prepared_session


def test_historical_view_rejection_and_current_candidate_reread(tmp_path):
    session, _, _ = prepared_session(tmp_path, "baseline\n", legacy_exact=False)
    baseline = session.state.current_revision_ref
    requests = []

    def complete(request):
        actual = session.owner.prepare_decision_request(request, session)
        requests.append(actual)
        turn = len(requests)
        session.bind_actual_request(session.owner._save(f"repair-{turn}.json", asdict(actual)))
        if turn in (1, 3, 5):
            args = {"path": "A.cs"}
            if turn == 3:
                args["parent_revision_ref"] = baseline
            name = "source_read"
            if turn == 5:
                suggestion = actual.tool_results[0].output["current_read"]
                name, args = suggestion["name"], suggestion["arguments"]
        elif turn in (2, 4, 6):
            view = actual.tool_results[0].output["value"]
            edit = {"source_view_ref": view["source_view_ref"], "line_range": {"start_line": 1, "line_count": 1},
                    "after_text": "candidate\n" if turn == 2 else "fixed\n"}
            name, args = "candidate_submit", {"edits": [edit]}
        else:
            return AgentTurnResponse("ollama_chat_local", "local", "", (), stop_reason="length", provider_state={})
        return replace(response(name, args, f"call-{turn}"), provider_state={
            "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]})

    run = session.run(SimpleNamespace(complete_turn=complete), session.observe_dispatch_event)
    assert len(requests) == 7, run.termination
    assert requests[3].tool_results[0].output["value"]["parent_revision_ref"] == baseline
    rejection = requests[4].tool_results[0].output
    assert rejection["status"] == "rejected_not_executed"
    candidate = requests[2].tool_results[0].output["value"]["candidate_ref"]
    assert rejection["current_read"] == {
        "name": "source_read", "arguments": {"path": "A.cs", "parent_revision_ref": candidate}}
    assert list(rejection)[-2:] == ["selection_feedback", "current_read"]
    message = " ".join(rejection.get("selection_feedback", ()))
    assert all(text in message for text in ("source_view_ref", "earlier revision", "current candidate",
                                             "source_read", "omit parent_revision_ref", "A.cs")), rejection
    current = requests[5].tool_results[0].output["value"]
    assert current["parent_revision_ref"] == requests[2].tool_results[0].output["value"]["candidate_ref"]
    assert current["text"] == "candidate\n"
    assert session.state.materialize(session.state.current_revision_ref)["A.cs"] == "fixed\n"


@pytest.mark.parametrize("evidence", ["verified", "forged_parent", "foreign_contract", "not_observed",
                                      "multiple", "unknown_budget", "meter_only"])
def test_only_verified_historical_read_gets_budget_appropriate_recovery(tmp_path, evidence):
    session, _, old_view = prepared_session(tmp_path, "baseline\n", legacy_exact=False)
    session.state.submit(session.state.current_revision_ref, [{
        "path": "A.cs", "source_view_ref": old_view["source_view_ref"],
        "before_text": "baseline\n", "after_text": "candidate\n",
    }])
    request = asdict(session.owner.prepare_decision_request(session.initial_request(), session))
    request["tools"] = [asdict(tool.definition) for tool in session.actions()]
    request["tool_results"] = [{"name": "source_read", "call_id": "historical",
                                "output": {"execution": "executed", "value": old_view}}]
    if evidence == "forged_parent":
        old_view["parent_revision_ref"] = "v2/candidate/" + "0" * 64 + ".json"
    elif evidence == "foreign_contract":
        old_view["contract_ref"] = "v2/contract/" + "0" * 64 + ".json"
    elif evidence == "not_observed":
        request["tool_results"] = []
    session.bind_actual_request(session.owner._save("repair-with-no-reads.json", request))
    budgets = {"verified": {"remaining": 0}, "unknown_budget": {}, "meter_only": {"remaining": None, "policy": "meter_only"}}
    session.owner.read_budget_snapshot = lambda: budgets.get(evidence, {"remaining": 5})
    edit = {"source_view_ref": old_view["source_view_ref"],
            "line_range": {"start_line": 1, "line_count": 1}, "after_text": "fixed\n"}
    with pytest.raises(TaskCandidateRevisionInputError) as error:
        action(session, "candidate_submit").prepare({"edits": [edit, edit] if evidence == "multiple" else [edit]})
    if evidence == "meter_only":
        assert error.value.current_read == {"name": "source_read", "arguments": {
            "path": "A.cs", "parent_revision_ref": session.state.current_revision_ref}}
    else:
        assert error.value.current_read is None
    message = " ".join(error.value.selection_feedback)
    if evidence == "verified":
        assert "earlier revision" in message and "exhausted read budget" in message
        assert "Call source_read" not in message
    elif evidence == "multiple":
        assert "/edits/0/source_view_ref" in message and "/edits/1/source_view_ref" in message
    elif evidence in ("unknown_budget", "meter_only"):
        assert "earlier revision" in message
    else:
        assert not message
