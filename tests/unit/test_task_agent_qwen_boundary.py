"""Qwen v2 disclosure, identity and deadline boundaries through the real adapter."""
import json
import time
from dataclasses import asdict

import httpx
import pytest

from src.libs.llm.agent_turn import (
    AgentMessage,
    AgentTurnRequest,
    AgentTurnResponse,
    agent_request_deadline,
)
from src.mod_agent.external_patch import (
    PATCH_FEEDBACK_DATA_CLASSES,
    ExternalPatchError,
    ExternalQwenPatchProfile,
    RunRequestExternalAssembly,
    read_external_qwen_model_identity,
    validate_external_task_identity,
)
from src.mod_agent.product_executor import SOURCE_DISCLOSURE_DATA_CLASSES
from src.mod_agent.task_agent_execution import _admitted_response


def profile():
    return ExternalQwenPatchProfile(base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="controlled-qwen", model_catalog_url="https://dashscope.aliyuncs.com/compatible-mode/v1/models",
        context_window=262144, output_budget=4096, timeout_seconds=180, credential_env="CONTROLLED_QWEN_KEY")


def disclosure(selected):
    return {"scope": "this_run_only", "approval_id": "controlled-explicit-user", "approved": True,
        "destination": {"provider": "qwen_chat", "model": selected.model, "base_url": selected.base_url,
            "request_url": selected.base_url + "/chat/completions"},
        "approved_data_classes": [*SOURCE_DISCLOSURE_DATA_CLASSES, *PATCH_FEEDBACK_DATA_CLASSES]}


@pytest.mark.parametrize("catalog_kind", ["standard", "legacy"])
def test_qwen_catalog_keeps_exact_model_and_stable_row_identity(monkeypatch, catalog_kind):
    selected = profile()
    monkeypatch.setenv(selected.credential_env, "fake-credential")
    def transport(_transport, request):
        assert request.method == "GET"
        body = ({"data": [{"id": selected.model}]} if catalog_kind == "standard"
                else {"output": {"models": [{"model": selected.model}]}})
        return httpx.Response(200, request=request, json=body)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", transport)
    observed = read_external_qwen_model_identity(selected)
    validate_external_task_identity(selected, observed)
    with pytest.raises(ExternalPatchError, match="QWEN_TASK_MODEL_IDENTITY_CHANGED"):
        validate_external_task_identity(selected, observed, {**observed, "catalog_model_sha256": "changed"})
    assert observed["provider"] == "qwen_chat" and observed["model_digest"] is None


@pytest.mark.parametrize("violation", ["revoked", "feedback", "destination", "deadline"])
def test_qwen_task_send_rechecks_disclosure_and_deadline_before_http(monkeypatch, violation):
    selected = profile()
    monkeypatch.setenv(selected.credential_env, "fake-credential")
    methods = []
    def transport(_transport, request):
        methods.append(request.method)
        assert request.method == "GET", "Rejected request must not reach external POST"
        return httpx.Response(200, request=request, json={"data": [{"id": selected.model}]})
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", transport)
    assembly = RunRequestExternalAssembly(profile=selected, source_disclosure=disclosure(selected))
    client = assembly.task_agent_client(selected)
    if violation == "revoked":
        assembly.disclosure["approved"] = False
    elif violation == "feedback":
        assembly.disclosure["approved_data_classes"].remove("verification_feedback")
    elif violation == "destination":
        assembly.disclosure["destination"]["model"] = "other-model"
    request = AgentTurnRequest(messages=(AgentMessage("user", "public source only"),))
    with agent_request_deadline(time.monotonic() - 1 if violation == "deadline" else None):
        with pytest.raises((ValueError, RuntimeError)):
            client.complete_turn(request)
    assert methods == ["GET"]


def test_qwen_task_response_requires_raw_identity_not_adapter_fallback():
    selected = profile()
    response = AgentTurnResponse("qwen_chat", selected.model, None, stop_reason="tool_calls",
        provider_state={"content": None, "tool_calls": []}, raw_response={"choices": [{"finish_reason": "tool_calls"}]})
    with pytest.raises(ValueError, match="RESPONSE_NATIVE_IDENTITY_CHANGED"):
        _admitted_response(asdict(response), selected.to_dict())


def test_qwen_task_identity_does_not_send_catalog_after_deadline_while_legacy_stays_fresh(monkeypatch):
    selected = profile()
    monkeypatch.setenv(selected.credential_env, "fake-credential")
    calls = []
    def transport(_transport, request):
        calls.append(request.method)
        return httpx.Response(200, request=request, json={"data": [{"id": selected.model}]})
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", transport)
    assembly = RunRequestExternalAssembly(profile=selected, source_disclosure=disclosure(selected))
    assembly.read_identity(selected.base_url, selected.model)
    assert calls == ["GET", "GET"]
    with agent_request_deadline(time.monotonic() - 1):
        observed = assembly.read_task_identity(selected.base_url, selected.model)
    assert calls == ["GET", "GET"]
    assert observed == assembly.identity and observed is not assembly.identity
    with pytest.raises(ExternalPatchError, match="PROFILE_MISMATCH"):
        assembly.read_task_identity(selected.base_url, "another-model")


def test_qwen_task_uses_same_wire_for_projection_and_send_without_body_capture(monkeypatch):
    selected = profile()
    monkeypatch.setenv(selected.credential_env, "fake-credential")
    posted = []
    def transport(_transport, request):
        if request.method == "GET":
            return httpx.Response(200, request=request, json={"data": [{"id": selected.model}]})
        posted.append(json.loads(request.content))
        return httpx.Response(200, request=request, json={"model": selected.model, "id": "reply",
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13}})
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", transport)
    assembly = RunRequestExternalAssembly(profile=selected, source_disclosure=disclosure(selected))
    client = assembly.task_agent_client(selected)
    request = AgentTurnRequest(messages=(AgentMessage("user", "public source only"),))
    projected = client._request_payload(request)
    response = client.complete_turn(request)
    assert posted == [projected] and posted[0]["enable_thinking"] is False
    assert response.usage.input_tokens == 11 and response.usage.output_tokens == 2
