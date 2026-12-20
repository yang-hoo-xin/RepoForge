import json
from dataclasses import replace
from pathlib import Path

from src.libs.llm.agent_turn import AgentMessage
from src.mod_agent.intent_view import project_request
from src.mod_agent.task_agent_v2_context import (
    history_text,
    model_plan_view,
    project_history,
    stage_ledger,
)
from tests.unit.test_dsh_request_routing import (
    OrdinaryModel,
    _repository_agent_profile,
    capture_product,
    invoke,
)
from tests.unit.test_dsh_run_request import execution_config as execution_config
from tests.unit.test_task_agent_v2_context import configured_request, current_state
from tests.unit.test_task_agent_v2_state import edit, state as state


def test_chat_delegation_retains_grounded_issue_spans_without_new_authority(
    execution_config, monkeypatch
):
    profile = _repository_agent_profile(execution_config)
    calls = capture_product(monkeypatch)
    scope = {"ordinary_message": True, "conversation_id": "work-card"}
    note = "After export only one report appears. I expect two files. Do not run commands."
    chat = invoke(
        profile,
        OrdinaryModel.conversation("Can I help?"),
        description=note,
        turn_id="note",
        **scope,
    )
    latest = "Inspect this issue."
    proposal = {
        "symptom": "only one report appears",
        "trigger": "After export",
        "actual": "only one report appears",
        "expected": "two files",
        "missing_information": [],
    }
    model = OrdinaryModel(
        {
            "scope": "inspect",
            "intent": "explain",
            "text": "<select current turn>",
            "issue_card": proposal,
        }
    )
    assigned = invoke(profile, model, description=latest, turn_id="inspect", **scope)
    card = assigned["issue_card"]
    assert chat["status"] == "chat_reply" and card["validation"] == "validated"
    assert card == json.loads(Path(assigned["issue_card_ref"]["path"]).read_bytes())
    for name, span in card["fields"].items():
        assert span["request_ref"] == chat["request_ref"]
        assert note[span["offset"] : span["offset"] + len(span["text"])] == proposal[name]
    assert calls and "--allow-build" not in calls[-1]
    assert "only one report appears" in calls[-1][-1] and calls[-1][-1].endswith(latest)
    assert (
        invoke(profile, model, description=latest, turn_id="inspect", **scope)["issue_card"] == card
    )
    assert len(model.calls) == len(calls) == 1

    other = invoke(
        profile,
        model,
        description=latest,
        ordinary_message=True,
        conversation_id="other",
        turn_id="inspect",
    )
    assert other["issue_card"]["validation"] == "unbound_excerpt"
    assert all(v is None for v in other["issue_card"]["fields"].values())
    assert calls[-1][-1] == latest


def test_actual_fold_exposes_bound_public_check_and_keeps_guess_unverified(state):
    candidate = edit(state, "A.cs", "1", "2")["candidate_ref"]
    plan_ref = state.update_plan(
        {"hypothesis": "Maybe a missing configuration explains the failure."}
    )
    check = state.save("check", {"candidate_ref": candidate, "status": "behavior_failed"})
    ledger = stage_ledger(state, check, plan=model_plan_view(state))
    req = configured_request()
    current = {
        "origin": "execution_host",
        "stage_ledger": ledger,
        "current_revision_ref": candidate,
    }
    req = replace(
        req, messages=(*req.messages[:1], AgentMessage("user", {"current_task_state": current}))
    )
    projected, stats = project_history(req, state, context_window=14000, output_budget=4000)
    assert stats["archived_exchange_count"] == 1 and "o" * 18000 in history_text(
        state, stats["history_ref"]
    )
    wire_ledger = current_state(project_request(projected))["stage_ledger"]
    assert [(r["status"], r["evidence_ref"]) for r in wire_ledger["stages"]] == [
        ("unverified_hypothesis", plan_ref),
        ("candidate_saved", candidate),
        ("behavior_failed", check),
    ]
    assert wire_ledger["stages"][0]["statement"] == model_plan_view(state)["text"]
