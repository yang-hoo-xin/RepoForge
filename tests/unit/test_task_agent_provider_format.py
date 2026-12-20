"""Synthetic complete bad-JSON replies, never a replay of missing native bytes."""
import json
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256

import pytest

from src.libs.llm.agent_turn import (
    AgentMessage,
    AgentTurnProviderError,
    AgentTurnRequest,
    QwenChatAgentAdapter,
)
from src.mod_agent.task_agent_execution import _admitted_response
from tests.unit.test_task_agent_loop import Budget, Owners, run


def bad_reply():
    return {"id": "synthetic-bad-json", "model": "test-qwen", "choices": [{"finish_reason": "tool_calls",
        "message": {"role": "assistant", "content": None, "tool_calls": [{"id": "bad-call", "type": "function",
            "function": {"name": "source_read", "arguments": '{"binding_id": "one"'}}]}}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}}


def request(owners):
    return AgentTurnRequest(messages=(AgentMessage("user", "Synthetic format recovery"),),
        tools=tuple(a.definition for a in owners.actions()))


def adapter(reply, *, correct=True):
    return QwenChatAgentAdapter(api_key="controlled-secret", base_url="https://example.invalid/v1",
        model="test-qwen", max_completion_tokens=128, correct_tool_argument_errors=correct,
        request_sender=lambda *_args: deepcopy(reply))


@pytest.mark.parametrize("location", ["id", "tool_id", "tool_name", "content", "arguments"])
@pytest.mark.parametrize("correct", [False, True])
def test_parse_error_retains_native_reply_redacts_secret_and_never_corrects_echo(location, correct):
    reply = bad_reply()
    message = reply["choices"][0]["message"]
    if location == "id":
        reply["id"] = "echo-controlled-secret"
    elif location == "tool_id":
        message["tool_calls"][0]["id"] = "echo-controlled-secret"
    elif location == "tool_name":
        message["tool_calls"][0]["function"]["name"] = "echo-controlled-secret"
    elif location == "arguments":
        message["tool_calls"][0]["function"]["arguments"] = '{"value": "controlled-secret"'
    else:
        message["content"] = "controlled-secret"
    owners = Owners(Budget())
    with pytest.raises(AgentTurnProviderError) as error:
        adapter(reply, correct=correct).complete_turn(request(owners))
    diagnostic = error.value.diagnostic
    assert "controlled-secret" not in json.dumps(diagnostic)
    assert diagnostic["raw_response"]["model"] == reply["model"]
    assert diagnostic["raw_response"]["usage"] == reply["usage"]
    assert diagnostic["raw_response_redacted"] is True and diagnostic["measured_usage"]["input_tokens"] == 9


@pytest.mark.parametrize("change", ["wrong_model", "unknown_tool", "missing_id", "duplicate_id", "refusal"])
def test_only_complete_known_same_model_argument_errors_can_be_corrected(change):
    reply = bad_reply()
    call = reply["choices"][0]["message"]["tool_calls"][0]
    if change == "wrong_model":
        reply["model"] = "different"
    elif change == "unknown_tool":
        call["function"]["name"] = "outside_authority"
    elif change == "missing_id":
        call.pop("id")
    elif change == "duplicate_id":
        reply["choices"][0]["message"]["tool_calls"].append(deepcopy(call))
    else:
        reply["choices"][0]["message"]["refusal"] = "refused"
    owners = Owners(Budget())
    if change == "refusal":
        response = adapter(reply).complete_turn(request(owners))
        assert response.stop_reason == "refusal" and not response.tool_calls
    else:
        with pytest.raises(AgentTurnProviderError):
            adapter(reply).complete_turn(request(owners))


def test_repeated_bad_format_stops_after_single_budgeted_correction_across_resume():
    owners = Owners(Budget())
    client = adapter(bad_reply())
    saved = []
    def checkpoint(value):
        if value["phase"] == "ready" and value["output_correction_used"] and not saved:
            saved.append(deepcopy(value))
            raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        run(client, owners, initial_request=request(owners), checkpoint_callback=checkpoint)
    assert owners.budget.consumed == 1 and not owners.effects
    from src.mod_agent.interrupted_patch_admission import retained_request_from_document
    restored = retained_request_from_document(saved[0]["request"])
    result = run(client, owners, initial_request=restored, resume_checkpoint=saved[0])
    assert owners.budget.consumed == 2 and not owners.effects
    assert result.termination["code"] == "TASK_AGENT_TOOL_ARGUMENTS_INVALID_JSON"
    assert sum(e["event"] == "output_format_correction" for e in result.events) == 1
    assert [r["usage"]["input_tokens"] for r in result.usage_by_turn] == [9, 9]


def test_format_marker_cannot_turn_valid_or_wrong_model_output_into_correctable_reply():
    owners = Owners(Budget())
    response = asdict(adapter(bad_reply()).complete_turn(request(owners)))
    response["raw_response"]["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = '{}'
    with pytest.raises(ValueError, match="FORMAT_ERROR_CHANGED"):
        _admitted_response(response, {"profile_version": "external_qwen_patch_profile_v1", "model": "test-qwen"})


def test_partial_parse_success_does_not_publish_any_executable_prefix():
    reply = bad_reply()
    reply["choices"][0]["message"]["tool_calls"].insert(0, {"id": "valid-prefix", "type": "function",
        "function": {"name": "source_read", "arguments": '{"binding_id":"one"}'}})
    owners = Owners(Budget())
    response = adapter(reply).complete_turn(request(owners))
    assert response.tool_calls == ()
    assert response.provider_diagnostic["format_error"]["argument_errors"][0]["call_id"] == "bad-call"
    assert len(response.raw_response["choices"][0]["message"]["tool_calls"]) == 2


def test_error_reply_hash_recomputes_after_sorted_persistence_without_redaction():
    owners = Owners(Budget())
    with pytest.raises(AgentTurnProviderError) as error:
        adapter(bad_reply(), correct=False).complete_turn(request(owners))
    retained = json.loads(json.dumps(error.value.diagnostic, sort_keys=True))
    encoded = json.dumps(retained["raw_response"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert sha256(encoded.encode("utf-8")).hexdigest() == retained["native_response_json_sha256"]
    assert retained["raw_response_redacted"] is False


def test_redacted_reply_retains_only_original_canonical_hash_and_marks_recomputation_unavailable():
    reply = bad_reply()
    reply["id"] = "echo-controlled-secret"
    original = json.dumps(reply, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    owners = Owners(Budget())
    with pytest.raises(AgentTurnProviderError) as error:
        adapter(reply, correct=True).complete_turn(request(owners))
    diagnostic = error.value.diagnostic
    assert diagnostic["native_response_json_sha256"] == sha256(original).hexdigest()
    assert diagnostic["native_response_json_hash_scope"] == "original_unredacted_canonical_json"
    assert diagnostic["retained_response_hash_recomputable"] is False
