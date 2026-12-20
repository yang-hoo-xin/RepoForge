"""Bind the optional public tool interface to the unchanged execution contract."""
from dataclasses import asdict, replace
from uuid import uuid4

from src.libs.llm.agent_turn import AgentToolCall, AgentToolDefinition
from src.mod_agent.intent_tools import IntentToolError, decode_call
from src.mod_agent.intent_view import project_request, project_result
from src.mod_agent.model_qualification import canonical_hash
from src.mod_agent.task_agent_loop import (
    IntentInputRejectedError,
    TaskAgentAction,
    _observation_size,
)

SURFACE = "intent-v2"
INVALID = "intent_input_rejected"


def _canonical_call(call, request):
    try:
        return decode_call(call, request)
    except IntentToolError as error:
        # 为什么要有它：无效参数只产生纠正反馈，不能变成对后端的猜测性调用。
        return AgentToolCall(call.call_id, INVALID, {"reason": str(error)})


def _binding(event):
    return {key: event[key] for key in ("tool_surface", "intent_request_ref", "intent_response_ref")}


def validate_turn_projection(event, reader, *, required=False):
    """Recompute the public model view and its dispatch before accepting persisted evidence."""
    internal_response = reader(event["response_ref"])
    attestation = (internal_response.get("provider_diagnostic") or {}).get("intent_binding")
    request_doc = reader(event["request_ref"])
    marked = any(isinstance(m.get("content"), dict)
                 and m["content"].get("current_task_state", {}).get("tool_surface") == SURFACE
                 for m in request_doc["messages"] if m.get("role") == "user")
    if event.get("tool_surface") is None and attestation is None and not marked and not required:
        return
    if event.get("tool_surface") != SURFACE or not attestation or attestation != _binding(event):
        raise ValueError("TASK_AGENT_INTENT_BINDING_CHANGED")
    from src.mod_agent.interrupted_patch_admission import retained_request_from_document
    canonical = retained_request_from_document(request_doc, preserve_loop_state=True)
    if canonical_hash(reader(event["intent_request_ref"])) != canonical_hash(asdict(project_request(canonical))):
        raise ValueError("TASK_AGENT_INTENT_REQUEST_CHANGED")
    original = reader(event["intent_response_ref"])
    expected = dict(original)
    expected["tool_calls"] = [asdict(_canonical_call(AgentToolCall(**c), canonical)) for c in original["tool_calls"]]
    expected["provider_diagnostic"] = {**(original.get("provider_diagnostic") or {}), "intent_binding": attestation}
    if expected != internal_response:
        raise ValueError("TASK_AGENT_INTENT_RESPONSE_CHANGED")


class IntentBridge:
    """Keep original wire-facing names separate from backend calls and charge actual feedback."""

    project = staticmethod(project_request)

    def __init__(self, save, turns, *, reader=None):
        self.save = save
        self.names = {}
        self.available_actions = ()
        if reader is None:
            from src.mod_agent.model_qualification import read_bound_json
            reader = read_bound_json
        for event in turns:
            if event.get("status") != "responded":
                continue
            if event.get("tool_surface") != SURFACE:
                raise ValueError("TASK_AGENT_INTENT_MODE_CHANGED")
            validate_turn_projection(event, reader)
            self.available_actions = tuple(t["name"] for t in reader(event["intent_request_ref"])["tools"])
            for call in reader(event["intent_response_ref"])["tool_calls"]:
                self.names[call["call_id"]] = call["name"]

    def prepare(self, request, event):
        public = project_request(request)
        self.available_actions = tuple(tool.name for tool in public.tools)
        event["tool_surface"] = SURFACE
        event["intent_request_ref"] = self.save("intent-request-" + uuid4().hex + ".json", asdict(public))
        return public

    def decode(self, response, request, event):
        event["intent_response_ref"] = self.save("intent-response-" + uuid4().hex + ".json", asdict(response))
        calls = []
        for call in response.tool_calls:
            self.names[call.call_id] = call.name
            calls.append(_canonical_call(call, request))
        return replace(response, tool_calls=tuple(calls),
                       provider_diagnostic={**(response.provider_diagnostic or {}), "intent_binding": _binding(event)})

    def observation_size(self, result):
        return _observation_size(project_result(result, self.names[result.call_id],
            explaining="SubmitExplanation" in self.available_actions))

    @staticmethod
    def rejection_action():
        def reject(arguments):
            raise IntentInputRejectedError(arguments["reason"])

        definition = AgentToolDefinition(INVALID, "Internal decode failure; never dispatched.",
                                         {"type": "object", "properties": {}, "additionalProperties": False})
        return TaskAgentAction(definition, "upstream", reject, reject, False)
