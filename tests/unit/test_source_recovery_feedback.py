"""Regression for the source-recovery failures observed in the Autofac pair.

为什么要有它：失败反馈必须遵守公开编辑合同，模型首次决策前应看到真实读取额度。
"""
from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from src.libs.llm.agent_turn import AgentTurnResponse
from src.mod_agent.model_call_budget import as_meter_only
from src.mod_agent.task_agent_loop import TaskCandidateRevisionInputError, TaskReadBudgetError
from tests.unit.test_task_agent_v2_admission import action, response
from tests.unit.test_task_agent_v2_admission import session as session  # noqa: F401
from tests.unit.test_task_agent_v2_argument_resolution import saved_view_request
from tests.unit.test_task_agent_v2_candidate_line_range import _bind_saved, _range_edit
from tests.unit.test_task_agent_v2_state import state as state  # noqa: F401


@pytest.mark.parametrize("fault", ["missing_read", "outside_window"])
def test_unavailable_source_range_keeps_feedback_in_public_contract(session, fault):
    request, view = saved_view_request(session)
    raw = {"edits": [_range_edit(view, after_text="a = 2;\n")]}
    if fault == "missing_read":
        request["tool_results"] = []
    else:
        raw["edits"][0]["line_range"]["start_line"] = 999
    _bind_saved(session, "unavailable-source-request.json", request)
    before = session.state.head_path.read_bytes()
    original = deepcopy(raw)
    with pytest.raises(TaskCandidateRevisionInputError) as caught:
        action(session, "candidate_submit").prepare(raw)
    message = "\n".join(caught.value.argument_errors)
    assert "'line_range' was unexpected" not in message, message
    assert "'before_text' is a required property" not in message, message
    assert "source_view_ref" in message and "source_read" in message, message
    assert raw == original
    assert session.state.head_path.read_bytes() == before


def test_initial_v2_decision_exposes_enforced_read_budget(session):
    session.owner.policy.max_tool_rounds = 3
    prepared = session.owner.prepare_decision_request(session.initial_request(), session)
    current = prepared.messages[-1].content["current_task_state"]
    assert current.get("read_budget") == session.owner.read_budget_snapshot()
    assert current["read_budget"]["remaining"] == 3


def test_read_quota_is_enforced_without_consuming_rejected_reads(session):
    session.owner.policy.max_tool_rounds = 3
    for _ in range(3):
        session.owner._charge(reads=1, observation_bytes=0)
    with pytest.raises(TaskReadBudgetError):
        session.owner._charge(reads=1, observation_bytes=0)
    assert session.owner.read_budget_snapshot()["remaining"] == 0
    assert session.owner._reads == 3
    session.owner.policy.max_tool_rounds = 4
    session.owner._charge(reads=1, observation_bytes=0)
    assert session.owner._reads == 4


@pytest.mark.parametrize("policy", ["task_total_only", "meter_only"])
def test_next_decision_uses_live_read_usage_without_reset(session, policy):
    session.owner.policy.max_tool_rounds = 3
    if policy == "meter_only":
        budget = as_meter_only(session.owner.budget_snapshot())
        session.owner.budget_snapshot = lambda: deepcopy(budget)
    session.owner._charge(reads=3, observation_bytes=0)
    prepared = session.owner.prepare_decision_request(session.initial_request(), session)
    current = prepared.messages[-1].content["current_task_state"]
    assert current["read_budget"] == session.owner.read_budget_snapshot()
    assert current["read_budget"]["used"] == 3
    assert current["read_budget"]["remaining"] == (None if policy == "meter_only" else 0)


def test_exhausted_quota_does_not_suggest_an_impossible_new_read(session):
    request, view = saved_view_request(session)
    request["tool_results"] = []
    session.owner.policy.max_tool_rounds = 3
    session.owner._charge(reads=3, observation_bytes=0)
    _bind_saved(session, "no-read-budget.json", request)
    before = session.state.head_path.read_bytes()
    with pytest.raises(TaskCandidateRevisionInputError) as caught:
        action(session, "candidate_submit").prepare({"edits": [_range_edit(view)]})
    message = "\n".join(caught.value.argument_errors)
    assert "No source_read/source_search budget remains" in message
    assert "Call source_read" not in message
    assert "stop" in message
    assert session.owner._reads == 3
    assert session.state.head_path.read_bytes() == before


def test_loop_corrects_missing_view_by_reading_then_submitting_real_candidate(session):
    session.owner.policy.max_tool_rounds = 3
    requests = []

    def complete(request):
        actual = session.owner.prepare_decision_request(request, session)
        reference = session.owner._save(f"recovery-request-{len(requests)}.json", asdict(actual))
        session.bind_actual_request(reference)
        requests.append(actual)
        if len(requests) == 1:
            name = "candidate_submit"
            args = {"edits": [{"source_view_ref": "v2/source-view/" + "0" * 64 + ".json",
                "line_range": {"start_line": 1, "line_count": 1}, "after_text": "a = 2;\n"}]}
        elif len(requests) == 2:
            feedback = actual.tool_results[0].output
            message = "\n".join(feedback["argument_errors"])
            assert "source_read" in message and "'line_range' was unexpected" not in message
            name, args = "source_read", {"path": "A.cs"}
        elif len(requests) == 3:
            view = actual.tool_results[0].output["value"]
            current = actual.messages[-1].content["current_task_state"]
            assert current["read_budget"]["remaining"] == 2
            name, args = "candidate_submit", {"edits": [_range_edit(view, after_text="a = 2;\n")]}
        else:
            return AgentTurnResponse("ollama_chat_local", "local", "", (),
                stop_reason="refusal", provider_state={})
        return replace(response(name, args, f"recovery-call-{len(requests)}"),
            provider_state={"content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]})

    result = session.run(SimpleNamespace(complete_turn=complete), session.observe_dispatch_event)
    assert session.state.current_candidate_ref is not None, result.termination
    assert session.state.materialize(session.state.current_revision_ref)["A.cs"] == "a = 2;\n"
    assert session.owner._reads == 1
    submissions = [row for row in session.actual_calls if row["name"] == "candidate_submit"]
    assert len(submissions) == 2  # The rejected request remains part of the trace.
    assert sum(bool(row.get("execution_receipt_ref")) for row in submissions) == 1
    assert result.unknown_effects is False
