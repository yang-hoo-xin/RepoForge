"""Observe the candidate rejection sent to the next model decision."""
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from src.libs.llm.agent_turn import AgentToolResult, AgentTurnResponse
from src.mod_agent.task_agent_loop import (
    TaskCandidateRevisionInputError,
    _safe_correction_signature,
)
from tests.unit.test_task_agent_v2_admission import action, response
from tests.unit.test_task_agent_v2_line_endings import prepared_session


@pytest.mark.parametrize(("start", "count", "expected"), [
    (2, 1, ('2..2', '3 matches', '"{"')),
    (3, 5, ('start_line=3', 'line_count=5', '3..7', '2..4', 'replacement')),
])
def test_selection_rejection_is_actionable_at_next_request(tmp_path, start, count, expected):
    session, initial, _ = prepared_session(tmp_path, "outside\n{\nbody\n}\n{\n{\n", legacy_exact=False)
    requests = []

    def complete(request):
        requests.append(request)
        saved = {**asdict(request), "messages": initial["messages"]}
        session.bind_actual_request(session.owner._save(f"selection-turn-{len(requests)}.json", saved))
        if len(requests) == 1:
            return response("source_read", {"path": "A.cs", "start_line": 2, "line_count": 3}, "read")
        if len(requests) == 2:
            ref = request.tool_results[0].output["value"]["source_view_ref"]
            return response("candidate_submit", {"edits": [{"source_view_ref": ref,
                "line_range": {"start_line": start, "line_count": count}, "after_text": "new method\n"}]}, "edit")
        return AgentTurnResponse("ollama_chat_local", "local", "", (), stop_reason="length", provider_state={})

    run = session.run(SimpleNamespace(complete_turn=complete), session.observe_dispatch_event)
    assert len(requests) == 3, run.termination
    refusal = requests[2].tool_results[0].output
    assert refusal["status"] == "rejected_not_executed"
    assert refusal["code"] == "TASK_AGENT_CANDIDATE_ARGUMENTS_INVALID"
    feedback = " ".join(refusal.get("selection_feedback", []))
    assert all(term in feedback for term in expected), refusal
    assert "outside" not in feedback
    assert session.state.current_candidate_ref is None
    records = {"edit": {"arguments_sha256": "same"}}
    item = AgentToolResult("edit", "candidate_submit", refusal)
    without = AgentToolResult("edit", "candidate_submit", {k: v for k, v in refusal.items()
                                                            if k != "selection_feedback"})
    assert _safe_correction_signature([item], records) == _safe_correction_signature([without], records)


@pytest.mark.parametrize("mode", ["unknown", "stale", "tampered"])
def test_unverified_selection_gets_no_view_details(tmp_path, mode):
    session, request, read = prepared_session(tmp_path, "visible\n", legacy_exact=False)
    request = deepcopy(request)
    view = request["tool_results"][0]["output"]["value"]
    ref = read["source_view_ref"]
    if mode == "unknown":
        ref = "v2/source-view/" + "0" * 64 + ".json"
    elif mode == "stale":
        view["parent_revision_ref"] = "stale"
    else:
        view["line_window"]["end_line"] += 1
    session.bind_actual_request(session.owner._save("unverified-window.json", request))
    with pytest.raises(TaskCandidateRevisionInputError) as error:
        action(session, "candidate_submit").prepare({"edits": [{"source_view_ref": ref,
            "line_range": {"start_line": 1, "line_count": 50}, "after_text": "x\n"}]})
    assert not error.value.selection_feedback
