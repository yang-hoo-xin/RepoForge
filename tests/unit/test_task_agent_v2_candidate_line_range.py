"""Objective code checks for the source-observed candidate line-range contract.

为什么要有它：合法范围必须从真实展示原件稳定复算，非法、歧义或历史输入必须在候选写入前被拒绝。
"""

from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator

from src.mod_agent.task_agent_loop import TaskCandidateRevisionInputError
from src.mod_agent.task_agent_v2_state import TaskAgentV2StateError
from src.mod_agent.task_agent_v2_tools import (
    resolve_tool_arguments,
    resolved_origin_arguments,
)
from tests.unit.test_task_agent_v2_admission import action, response
from tests.unit.test_task_agent_v2_admission import session as session  # noqa: F401
from tests.unit.test_task_agent_v2_argument_resolution import (
    _legacy_exact_candidate_schema,
    saved_view_request,
)
from tests.unit.test_task_agent_v2_line_endings import prepared_session
from tests.unit.test_task_agent_v2_state import state as state  # noqa: F401


def _range_edit(view, *, start_line=1, line_count=1, after_text="changed\n"):
    return {"source_view_ref": view["source_view_ref"],
        "line_range": {"start_line": start_line, "line_count": line_count},
        "after_text": after_text}


def _bind_saved(session, name, request):
    reference = session.owner._save(name, request)
    session.bind_actual_request(reference)
    return reference


def _legacy_s1_range_schema(request):
    definition = next(tool for tool in request["tools"] if tool["name"] == "candidate_submit")
    line_range = deepcopy(
        definition["parameters"]["properties"]["edits"]["items"]["properties"]["line_range"]
    )
    _legacy_exact_candidate_schema(request)
    item = definition["parameters"]["properties"]["edits"]["items"]
    item["properties"]["line_range"] = line_range
    item["required"] = ["after_text"]
    item["allOf"] = [{"oneOf": [
        {"required": ["before_text"]},
        {"required": ["source_view_ref", "line_range"]},
    ]}]
    return request


def test_public_schema_exposes_only_minimal_observed_range(session):
    schema = action(session, "candidate_submit").definition.parameters["properties"]["edits"]["items"]
    validator = Draft202012Validator(schema)
    exact = {"path": "A.cs", "before_text": "old", "after_text": "new"}
    ranged = {"source_view_ref": "view",
        "line_range": {"start_line": 1, "line_count": 1}, "after_text": "new"}
    assert validator.is_valid(ranged)
    assert set(schema["properties"]) == {"source_view_ref", "line_range", "after_text"}
    assert schema["required"] == ["source_view_ref", "line_range", "after_text"]
    assert not validator.is_valid(exact)
    assert not validator.is_valid({**ranged, "path": "A.cs"})
    assert not validator.is_valid({**ranged, "binding_id": "file-1"})
    assert not validator.is_valid({**ranged, "before_text": "old"})
    assert not validator.is_valid({key: value for key, value in ranged.items() if key != "source_view_ref"})
    assert not validator.is_valid({"path": "A.cs", "after_text": "new"})
    assert not validator.is_valid({**ranged, "unknown": True})


def test_minimal_saved_request_rejects_hidden_exact_form(session):
    request, view = saved_view_request(session)
    _bind_saved(session, "minimal-rejects-exact.json", request)
    raw = {"edits": [{"path": "A.cs", "source_view_ref": view["source_view_ref"],
        "before_text": "a = 1;\n", "after_text": "a = 2;\n"}]}
    before = session.state.head_path.read_bytes()
    with pytest.raises(TaskCandidateRevisionInputError) as observed:
        action(session, "candidate_submit").prepare(raw)
    message = "\n".join(observed.value.argument_errors)
    assert "source_view_ref, line_range and after_text" in message
    assert session.state.head_path.read_bytes() == before


def test_unknown_saved_schema_rejects_complete_hidden_exact_form(session):
    request, view = saved_view_request(session)
    definition = next(tool for tool in request["tools"] if tool["name"] == "candidate_submit")
    definition["parameters"]["allOf"] = [{"required": ["future_contract_field"]}]
    _bind_saved(session, "unknown-schema-rejects-exact.json", request)
    raw = {"edits": [{"path": "A.cs", "source_view_ref": view["source_view_ref"],
        "before_text": "a = 1;\n", "after_text": "a = 2;\n"}]}
    before = session.state.head_path.read_bytes()
    with pytest.raises(TaskCandidateRevisionInputError) as observed:
        action(session, "candidate_submit").prepare(raw)
    assert "not a recognized version" in "\n".join(observed.value.argument_errors)
    assert session.state.head_path.read_bytes() == before


def test_observed_range_derivation_is_replayable_and_proof_bound(session):
    request, view = saved_view_request(session)
    reference = _bind_saved(session, "range-proof-request.json", request)
    raw = {"parent_revision_ref": session.state.current_revision_ref,
        "edits": [_range_edit(view, after_text="a = 2;\n")]}
    effective, resolution = resolve_tool_arguments("candidate_submit", raw, reference)
    assert raw["edits"][0]["line_range"] == {"start_line": 1, "line_count": 1}
    assert "path" not in raw["edits"][0]
    assert effective["edits"][0]["path"] == "A.cs"
    assert effective["edits"][0]["before_text"] == view["text"]
    assert "line_range" not in effective["edits"][0]
    proof = resolution["derived_fields"]["/edits/0/before_text"]
    assert proof["line_range"] == raw["edits"][0]["line_range"]
    assert proof["source_view_ref"] == view["source_view_ref"]
    assert proof["source_text_locator"] == ["tool_results", 0, "output", "value", "text"]
    assert resolution["derived_fields"]["/edits/0/path"]["value"] == "A.cs"
    origin = {"name": "candidate_submit", "arguments": deepcopy(raw), "request_ref": reference,
        "effective_arguments": effective, "argument_resolution": resolution,
        "execution_receipt_ref": {"path": "completed-receipt"}}
    assert resolved_origin_arguments(origin) == effective
    forged = deepcopy(origin)
    forged["argument_resolution"]["derived_fields"]["/edits/0/before_text"]["line_range"]["start_line"] = 2
    with pytest.raises(ValueError, match="RESOLUTION_CHANGED"):
        resolved_origin_arguments(forged)
    stripped = {key: value for key, value in origin.items()
        if key not in {"request_ref", "effective_arguments", "argument_resolution"}}
    with pytest.raises(ValueError, match="REQUEST_REQUIRED"):
        resolved_origin_arguments(stripped)


def test_legacy_s1_range_keeps_explicit_path_and_replays(session):
    request, view = saved_view_request(session)
    _legacy_s1_range_schema(request)
    reference = _bind_saved(session, "legacy-s1-range-request.json", request)
    raw = {"edits": [{**_range_edit(view, after_text="a = 2;\n"), "path": "A.cs"}]}
    effective, resolution = resolve_tool_arguments("candidate_submit", raw, reference)
    assert effective["edits"][0]["path"] == "A.cs"
    assert effective["edits"][0]["before_text"] == view["text"]
    assert "/edits/0/path" not in resolution["derived_fields"]
    assert resolution["defaulted_fields"]["line_ending_policy"]["value"] == "preserve_source_v1"
    origin = {"name": "candidate_submit", "arguments": deepcopy(raw),
        "request_ref": reference, "effective_arguments": effective,
        "argument_resolution": resolution}
    assert resolved_origin_arguments(origin) == effective


@pytest.mark.parametrize("mode", [
    "no_read", "forged_ref", "old_schema", "unknown_field", "mixed_form",
    "tampered_window", "conflicting_duplicate",
])
def test_invalid_or_unproven_ranges_never_derive_or_write(session, mode):
    request, view = saved_view_request(session)
    raw = {"edits": [_range_edit(view, after_text="a = 2;\n")]}
    definition = next(tool for tool in request["tools"] if tool["name"] == "candidate_submit")
    if mode == "no_read":
        request["tool_results"] = []
    elif mode == "forged_ref":
        raw["edits"][0]["source_view_ref"] = "v2/source-view/" + "0" * 64 + ".json"
    elif mode == "old_schema":
        item = definition["parameters"]["properties"]["edits"]["items"]
        text = {"type": "string", "minLength": 1}
        item.clear()
        item.update({"type": "object", "additionalProperties": False,
            "properties": {"path": text, "binding_id": text, "source_view_ref": text,
                "before_text": text, "after_text": {"type": "string"}, "rationale": text},
            "required": ["before_text", "after_text"],
            "oneOf": [{"required": ["path"]}, {"required": ["binding_id"]}]})
    elif mode == "unknown_field":
        raw["edits"][0]["unknown"] = True
    elif mode == "mixed_form":
        raw["edits"][0]["before_text"] = "a = 1;\n"
    elif mode == "tampered_window":
        view["read_window"]["end"] += 1
    else:
        conflicting = deepcopy(request["tool_results"])
        conflicting[0]["output"]["value"]["text"] = "a = 9;\n"
        request["historical_tool_exchanges"] = [{"tool_results": conflicting}]
    reference = _bind_saved(session, mode + "-range-request.json", request)
    effective, resolution = resolve_tool_arguments("candidate_submit", raw, reference)
    assert "line_range" in effective["edits"][0]
    assert ("before_text" in effective["edits"][0]) is (mode == "mixed_form")
    if mode == "old_schema":
        assert "derived_fields" not in resolution
    else:
        assert set(resolution["derived_fields"]) == {"line_ending_policy"}
    before = session.state.head_path.read_bytes()
    with pytest.raises((TaskCandidateRevisionInputError, TaskAgentV2StateError)):
        action(session, "candidate_submit").prepare(raw)
    assert session.state.head_path.read_bytes() == before


@pytest.mark.parametrize(("offset", "limit", "start_line", "accepted"), [
    (2, 10, 1, False),
    (5, 3, 2, False),
    (5, 7, 2, True),
])
def test_character_windows_only_admit_fully_displayed_lines(
    tmp_path, offset, limit, start_line, accepted
):
    session, request, _ = prepared_session(
        tmp_path, "head\nmiddle\ntail\n", legacy_exact=False
    )
    view = session.state.read_source(
        session.state.current_revision_ref, "A.cs", offset_chars=offset, limit_chars=limit
    )
    request["tool_results"][0]["output"]["value"] = view
    _bind_saved(session, f"character-window-{offset}-{limit}.json", request)
    raw = {"edits": [_range_edit(view, start_line=start_line, after_text="changed\n")]}
    if accepted:
        prepared = action(session, "candidate_submit").prepare(raw)
        assert prepared.value["edits"][0]["before_text"] == "middle\n"
    else:
        with pytest.raises(TaskCandidateRevisionInputError):
            action(session, "candidate_submit").prepare(raw)


@pytest.mark.parametrize("eol", ["\n", "\r\n"])
def test_line_range_preserves_observed_lf_or_crlf_and_retains_raw_call(tmp_path, eol):
    session, request, view = prepared_session(
        tmp_path, eol.join(["first", "second", ""]), legacy_exact=False
    )
    reference = _bind_saved(session, "range-eol-request.json", request)
    raw = {"edits": [_range_edit(view, after_text="changed\n")]}
    session.response_admission(response("candidate_submit", raw, "range-eol"))
    selected = action(session, "candidate_submit")
    prepared = selected.prepare(raw)
    assert prepared.value["edits"][0]["before_text"] == "first" + eol
    assert prepared.value["edits"][0]["after_text"] == "changed" + eol
    session.observe_dispatch_event({"event": "tool_dispatch_started", "call_id": "range-eol"})
    result = selected.execute(prepared.value)
    assert session.state.materialize(result["candidate_ref"])["A.cs"] == eol.join(
        ["changed", "second", ""]
    )
    origin = session.actual_calls[-1]
    assert origin["request_ref"] == reference
    assert origin["arguments"] == raw
    assert resolved_origin_arguments(origin) == prepared.value


def test_duplicate_selected_preimage_is_rejected_before_candidate_write(tmp_path):
    session, request, view = prepared_session(
        tmp_path, "same\nother\nsame\n", legacy_exact=False
    )
    _bind_saved(session, "duplicate-preimage-range.json", request)
    raw = {"edits": [_range_edit(view, after_text="changed\n")]}
    before = session.state.head_path.read_bytes()
    with pytest.raises(TaskCandidateRevisionInputError) as observed:
        action(session, "candidate_submit").prepare(raw)
    assert "before_text_not_unique" in observed.value.argument_errors
    assert session.state.head_path.read_bytes() == before


def test_non_list_edits_returns_correctable_schema_error(session):
    request, _ = saved_view_request(session)
    _bind_saved(session, "non-list-edits-request.json", request)
    with pytest.raises(TaskCandidateRevisionInputError) as observed:
        action(session, "candidate_submit").prepare({"edits": None})
    assert any(message.startswith("/edits:") for message in observed.value.argument_errors)
