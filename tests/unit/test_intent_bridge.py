"""Checks for the retained public request, deterministic dispatch and accounting at the intent boundary."""
from copy import deepcopy
from dataclasses import asdict, replace

import pytest

from src.libs.llm.agent_turn import AgentMessage, AgentToolDefinition, AgentToolResult
from src.mod_agent.intent_bridge import INVALID, IntentBridge, validate_turn_projection
from src.mod_agent.intent_view import project_result
from src.mod_agent.model_qualification import read_bound_json
from src.mod_agent.task_agent_loop import _observation_size
from tests.unit.test_task_agent_v2_admission import response
from tests.unit.test_task_agent_v2_admission import session as session
from tests.unit.test_task_agent_v2_state import state as state


def exercise(session, name, arguments):
    request = replace(session.initial_request(), tools=tuple(a.definition for a in session.actions()))
    request = session.owner.prepare_decision_request(request, session)
    state = next(m.content["current_task_state"] for m in request.messages
                 if isinstance(m.content, dict) and "current_task_state" in m.content)
    state["tool_surface"] = "intent-v2"
    save = session.owner._save
    event = {"request_ref": save("bridge-canonical.json", asdict(request))}
    bridge = IntentBridge(save, [])
    wire_request = bridge.prepare(request, event)
    raw = response(name, arguments, "model-call")
    native = bridge.decode(raw, request, event)
    event.update(status="responded", response_ref=save("bridge-semantic-response.json", asdict(native)))
    return bridge, event, wire_request, raw, native


def test_intent_roundtrip_raw_response_replay_and_charging(session):
    bridge, event, request, raw, normalized = exercise(session, "Read", {"path": "src/Foo.cs"})
    assert "Read" in {t.name for t in request.tools}
    assert "source_read" not in {t.name for t in request.tools}
    assert raw.tool_calls[0].name == "Read"
    assert normalized.tool_calls[0].name == "source_read"
    assert normalized.tool_calls[0].call_id == raw.tool_calls[0].call_id
    assert normalized.provider_state == raw.provider_state
    validate_turn_projection(event, read_bound_json)

    result = AgentToolResult("model-call", "source_read", {"execution": "executed", "value": {
        "path": "src/Foo.cs", "text": "public class C {}\n", "start_line": 12, "line_numbers": True}})
    expected = _observation_size(project_result(result, "Read"))
    restored = IntentBridge(session.owner._save, [event])
    assert bridge.observation_size(result) == restored.observation_size(result) == expected

    invalid = deepcopy(event)
    invalid["intent_response_ref"] = session.owner._save("unrelated-response.json", asdict(response("Check", {}, "model-call")))
    with pytest.raises(ValueError, match="INTENT_BINDING_CHANGED"):
        validate_turn_projection(invalid, read_bound_json)
    altered = read_bound_json(event["response_ref"])
    altered["tool_calls"][0]["name"] = "finish"
    invalid = {**event, "response_ref": session.owner._save("different-backend.json", altered)}
    with pytest.raises(ValueError, match="INTENT_RESPONSE_CHANGED"):
        validate_turn_projection(invalid, read_bound_json)


def test_bad_public_input_can_only_enter_nonexecuting_correction(session):
    bridge, event, _, _, normalized = exercise(session, "Read", {"bad": "field"})
    assert normalized.tool_calls[0].name == INVALID
    with pytest.raises(ValueError):
        bridge.rejection_action().prepare(normalized.tool_calls[0].arguments)
    validate_turn_projection(event, read_bound_json)


@pytest.mark.parametrize("guidance", [None, "source_cause_v1", "observe_and_trace_v2"])
def test_explanation_menu_preserves_goal_and_the_read_reference_for_submission(session, guidance):
    view = session.state.read_source("baseline", "A.cs")
    reference = view["source_view_ref"]
    initial = session.initial_request()
    task_state = {"origin": "execution_host", "delivery_goal": "explain", "experiment_capabilities": {
        "public_reproduction": {"status": "runnable", "operation": "Compare reports from one run",
            "registered_report_formats": ["atlassian_markdown", "github_markdown"]}}}
    if guidance:
        task_state["explanation_guidance"] = guidance
    request = replace(initial, messages=(*initial.messages,
        AgentMessage("user", {"current_task_state": task_state})),
        tools=(AgentToolDefinition("submit_explanation", "Submit the final answer with observed source evidence.", {
            "type": "object", "additionalProperties": False, "required": ["answer", "evidence_refs"],
            "properties": {"answer": {"type": "string", "maxLength": 2000}, "working_state": {"type": "object"},
                           "evidence_refs": {"type": "array", "items": {"type": "string"}}}}),),
        tool_results=(AgentToolResult("observed-read", "source_read", {"execution": "executed", "value": view}),),
        provider_state={"tool_calls": [{"id": "observed-read", "function": {"name": "Read"}}]})
    save = session.owner._save
    event = {"request_ref": save("explanation-canonical.json", asdict(request))}
    bridge = IntentBridge(save, [])
    public = bridge.prepare(request, event)
    declaration, = public.tools
    assert declaration.name == "SubmitExplanation"
    assert set(declaration.parameters["properties"]) == {"answer", "evidence_refs"}
    assert declaration.parameters["properties"]["answer"]["maxLength"] == 2000
    visible = public.messages[-1].content["current_task_state"]
    assert visible["delivery_goal"] == "explain"
    reproduction = visible["experiments"]["public_reproduction"]
    assert reproduction["operation"] == "Compare reports from one run"
    assert ("registered_report_formats" in reproduction) == bool(guidance)
    assert ("Trace the source decision" in public.messages[0].content) == (guidance == "source_cause_v1")
    assert ("first try the registered public reproduction" in public.messages[0].content) == (guidance == "observe_and_trace_v2")
    assert ("Separate observed results" in declaration.description) == bool(guidance)
    observed = public.tool_results[0]
    assert observed.name == "Read" and observed.output["value"]["source_view_ref"] == reference

    args = {"answer": "The source assigns 1 to a.", "evidence_refs": [reference]}
    native = bridge.decode(response("SubmitExplanation", args, "explain-call"), request, event)
    event.update(status="responded", response_ref=save("explanation-response.json", asdict(native)))
    call, = native.tool_calls
    assert call.name == "submit_explanation" and call.arguments == args
    validate_turn_projection(event, read_bound_json)

    original_goal_menu = replace(request, tools=())
    original_event = {}
    original_view = bridge.prepare(original_goal_menu, original_event)
    assert "source_view_ref" not in original_view.tool_results[0].output["value"]
    forged = bridge.decode(response("SubmitExplanation", args, "unoffered"), original_goal_menu, original_event)
    assert forged.tool_calls[0].name == INVALID

def test_dropping_both_public_bindings_does_not_hide_intent_call(session):
    _, event, _, _, _ = exercise(session, "Read", {"path": "a.cs"})
    canonical = read_bound_json(event["response_ref"])
    del canonical["provider_diagnostic"]["intent_binding"]
    stripped = {"request_ref": event["request_ref"],
                "response_ref": session.owner._save("dropped-binding.json", canonical)}
    with pytest.raises(ValueError, match="TASK_AGENT_INTENT_BINDING_CHANGED"):
        validate_turn_projection(stripped, read_bound_json)


def test_context_admission_uses_the_same_tool_surface_as_transport(session):
    from types import SimpleNamespace

    payloads = []

    def measure(payload):
        payloads.append(payload)
        return {"admitted": True}

    owner = session.owner
    owner.intent_bridge = IntentBridge(owner._save, [])
    owner._v2_client = SimpleNamespace(
        _request_payload=lambda req: {"names": [tool.name for tool in req.tools]},
        _context_admission=measure)
    request = replace(session.initial_request(), tools=tuple(a.definition for a in session.actions()))
    prepared = owner.prepare_decision_request(request, session)
    public = owner.intent_bridge.prepare(prepared, {})
    assert payloads
    assert all(measured["names"] == [t.name for t in public.tools] for measured in payloads)
    assert "Read" in payloads[0]["names"] and "source_read" not in payloads[0]["names"]

def test_resume_pins_additional_modules_only_for_intent_mode():
    from pathlib import Path

    from src.mod_agent.task_agent_v2_recovery import (
        _validate_executing_owners,
        recovery_owner_references,
    )

    legacy = recovery_owner_references()
    intent = recovery_owner_references("intent-v2")
    legacy_names = {Path(ref["path"]).name for ref in legacy}
    intent_names = {Path(ref["path"]).name for ref in intent}
    assert "public_reproduction.py" in legacy_names & intent_names
    assert intent_names - legacy_names == {
        "intent_bridge.py", "intent_catalog.py", "intent_view.py", "intent_tools.py",
        "repository_external_tools.py", "repository_navigation_tools.py", "task_agent_v2_decision_context.py"}
    _validate_executing_owners({"owner_refs": legacy})
    _validate_executing_owners({"owner_refs": intent, "tool_surface": "intent-v2"})
    with pytest.raises(ValueError, match="EXECUTING_OWNER_CHANGED"):
        _validate_executing_owners({"owner_refs": legacy, "tool_surface": "intent-v2"})

def test_host_output_correction_lists_and_charges_only_public_menu():
    import json

    from src.libs.llm.agent_turn import AgentTurnResponse
    from tests.unit.test_task_agent_loop import Budget, Client, Owners, run

    client = Client([AgentTurnResponse("scripted", "controlled", "a plan", stop_reason="stop"),
                     AgentTurnResponse("scripted", "controlled", "", stop_reason="refusal")])
    result = run(client, Owners(Budget()), visible_tool_names=lambda: ("Read", "RequestReview"))
    notice = client.requests[1].messages[-1]
    assert notice.content["available_actions"] == ["Read", "RequestReview"]
    assert "RequestReview" in notice.content["message"] and "finish" not in notice.content["message"]
    assert result.observation_bytes == len(json.dumps(asdict(notice), ensure_ascii=False, sort_keys=True,
                                                     separators=(",", ":")).encode("utf-8"))
