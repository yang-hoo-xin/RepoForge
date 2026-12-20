"""Versioned newline representation at the normal candidate tool boundary.

为什么要有它：模型LF表示不能被误判为多重前像，转换也不能替代源码、窗口或授权核验。
"""

from copy import deepcopy
from dataclasses import asdict

import pytest

from src.mod_agent.task_agent_loop import TaskCandidateRevisionInputError
from src.mod_agent.task_agent_v2_state import (
    TaskAgentV2State,
    TaskAgentV2StateError,
    save_v2_artifact,
)
from src.mod_agent.task_agent_v2_tools import (
    resolve_tool_arguments,
    resolved_origin_arguments,
    validate_origin_request,
)
from tests.unit.test_task_agent_v2_admission import action, response
from tests.unit.test_task_agent_v2_admission import session as session_fixture
from tests.unit.test_task_agent_v2_argument_resolution import (
    _legacy_exact_candidate_schema,
    saved_view_request,
)
from tests.unit.test_task_agent_v2_state import edit


def prepared_session(tmp_path, text, *, legacy_exact=True):
    source = tmp_path / "source"
    source.mkdir()
    (source / "A.cs").write_bytes(text.encode("utf-8"))
    (source / "B.cs").write_bytes(text.encode("utf-8"))
    store = tmp_path / "artifacts"
    authority = save_v2_artifact(
        store,
        "authority",
        {
            "schema": "task-agent-authority.v2",
            "scope": "file",
            "operation": "modify_existing",
            "allowed_edit_paths": ["A.cs"],
            "read_roots": {"target": str(source)},
        },
    )
    state = TaskAgentV2State.create(store, "line-endings", source, {}, ["A.cs"], authority)
    session = session_fixture.__wrapped__(state, tmp_path)
    request, value = saved_view_request(session, legacy_exact=legacy_exact)
    return session, request, value


@pytest.mark.parametrize("source_eol,model_eol", [("\r\n", "\n"), ("\n", "\r\n")])
@pytest.mark.parametrize("explicit_ref", [True, False])
def test_saved_read_normalizes_only_line_endings_and_retains_raw_origin(
    tmp_path, source_eol, model_eol, explicit_ref
):
    source = source_eol.join(["first", r'literal "\n\r\n";', "second", ""])
    session, request, value = prepared_session(tmp_path, source)
    reference = session.owner._save("eol-request.json", request)
    session.bind_actual_request(reference)
    raw = {
        "edits": [
            {
                "path": "A.cs",
                "before_text": source.replace(source_eol, model_eol),
                "after_text": source.replace("first", "changed").replace(source_eol, model_eol),
            }
        ]
    }
    if explicit_ref:
        raw["edits"][0]["source_view_ref"] = value["source_view_ref"]
    unchanged = deepcopy(raw)
    session.response_admission(response("candidate_submit", raw, "eol-call"))
    selected = action(session, "candidate_submit")
    ready = selected.prepare(raw)
    session.observe_dispatch_event({"event": "tool_dispatch_started", "call_id": "eol-call"})
    result = selected.execute(ready.value)
    assert session.state.materialize(result["candidate_ref"])["A.cs"] == source.replace(
        "first", "changed"
    )
    origin = session.actual_calls[-1]
    assert origin["arguments"] == unchanged == raw
    assert origin["effective_arguments"]["line_ending_policy"] == "preserve_source_v1"
    assert set(origin["argument_resolution"]["normalized_fields"]) == {
        "/edits/0/before_text",
        "/edits/0/after_text",
    }
    assert resolved_origin_arguments(origin) == ready.value
    forged = deepcopy(origin)
    forged["argument_resolution"]["normalized_fields"]["/edits/0/before_text"][
        "source_text_locator"
    ][-1] = "other"
    with pytest.raises(ValueError, match="RESOLUTION_CHANGED"):
        resolved_origin_arguments(forged)
    stripped = {
        k: v
        for k, v in origin.items()
        if k not in {"request_ref", "effective_arguments", "argument_resolution"}
    }
    with pytest.raises(ValueError, match="REQUEST_REQUIRED"):
        validate_origin_request(
            stripped, [{"request_ref": reference, "response_ref": origin["response_ref"]}]
        )


@pytest.mark.parametrize(
    "mode",
    [
        "old_schema",
        "exact",
        "no_read",
        "wrong_path",
        "stale",
        "window",
        "mixed_source",
        "mixed_before",
        "mixed_after",
        "lone_cr_after",
        "ambiguous",
        "not_found",
    ],
)
def test_conversion_refuses_unsupported_or_unbound_inputs_without_writes(tmp_path, mode):
    source = "first\r\nsecond\r\n"
    if mode == "mixed_source":
        source = "first\r\nsecond\n"
    if mode == "ambiguous":
        source *= 2
    session, request, value = prepared_session(tmp_path, source)
    raw = {
        "edits": [
            {
                "path": "A.cs",
                "source_view_ref": value["source_view_ref"],
                "before_text": "first\nsecond\n",
                "after_text": "changed\nsecond\n",
            }
        ]
    }
    if mode == "old_schema":
        next(t for t in request["tools"] if t["name"] == "candidate_submit")["parameters"][
            "properties"
        ].pop("line_ending_policy")
    elif mode == "exact":
        raw["line_ending_policy"] = "exact"
    elif mode == "no_read":
        request["tool_results"] = []
    elif mode == "wrong_path":
        raw["edits"][0]["path"] = "B.cs"
    elif mode == "stale":
        edit(session.state, "A.cs", "first", "new-first")
        request = asdict(session.owner.prepare_decision_request(session.initial_request(), session))
        request["tools"] = [asdict(a.definition) for a in session.actions()]
        request["tool_results"] = [
            {"name": "source_read", "output": {"execution": "executed", "value": value}}
        ]
    elif mode == "window":
        value = session.state.read_source("baseline", "A.cs", offset_chars=0, limit_chars=5)
        raw["edits"][0]["source_view_ref"] = value["source_view_ref"]
        request["tool_results"][0]["output"]["value"] = value
    elif mode == "mixed_before":
        raw["edits"][0]["before_text"] = "first\r\nsecond\n"
    elif mode == "mixed_after":
        raw["edits"][0]["before_text"] = source
        raw["edits"][0]["after_text"] = "changed\r\nsecond\n"
    elif mode == "lone_cr_after":
        raw["edits"][0]["after_text"] = "changed\rsecond"
    elif mode == "not_found":
        raw["edits"][0]["before_text"] = "absent"
    reference = session.owner._save("rejected-eol-request.json", request)
    session.bind_actual_request(reference)
    before = session.state.head_path.read_bytes()
    with pytest.raises(
        (TaskCandidateRevisionInputError, TaskAgentV2StateError, ValueError)
    ) as error:
        action(session, "candidate_submit").prepare(raw)
    assert session.state.head_path.read_bytes() == before
    message = str(getattr(error.value, "argument_errors", error.value))
    if mode in {"not_found", "exact"}:
        assert "before_text_not_found" in message
    if mode in {"ambiguous", "old_schema"}:
        assert "before_text_not_unique" in message
    if mode in {"mixed_source", "mixed_before", "mixed_after", "lone_cr_after"}:
        assert "mixed_line_endings" in message
    if mode == "old_schema":
        effective, resolution = resolve_tool_arguments("candidate_submit", raw, reference)
        assert effective["edits"] == raw["edits"] and "line_ending_policy" not in effective
        assert "normalized_fields" not in resolution


@pytest.mark.parametrize(
    ("before_text", "expected_anchor"),
    [
        ("first\nlast\n", "first_anchor_line=2"),
        ("missing\nlast\n", "first_anchor_line=not_found"),
    ],
)
def test_missing_preimage_feedback_locates_the_edit_and_current_anchor(
    tmp_path, before_text, expected_anchor
):
    """Scope: correctable exact-preimage mismatches on an authorized current source view.

    为什么要有它：小模型需要知道整块文本不连续还是首个锚点就不存在，才能缩小当前前像而不由宿主代写补丁。
    """
    session, request, value = prepared_session(
        tmp_path, "head\nfirst\nintervening current text\nlast\ntail\n"
    )
    raw = {
        "edits": [
            {
                "path": "A.cs",
                "source_view_ref": value["source_view_ref"],
                "before_text": before_text,
                "after_text": "replacement\n",
            }
        ]
    }
    reference = session.owner._save("missing-preimage-request.json", request)
    session.bind_actual_request(reference)

    with pytest.raises(TaskCandidateRevisionInputError) as observed:
        action(session, "candidate_submit").prepare(raw)

    message = "\n".join(observed.value.argument_errors)
    assert "/edits/0/before_text: before_text_not_found" in message
    assert "path=A.cs" in message
    assert expected_anchor in message
    assert "copy a smaller exact contiguous span" in message


def test_missing_preimage_feedback_uses_authoritative_validation_without_extra_read(
    tmp_path, monkeypatch
):
    """Scope: located feedback from the authoritative validation pass.

    为什么要有它：纠错位置应复用真实失败项与工作文本，不能为了反馈在工具层再次读取和重放编辑。
    """
    session, request, value = prepared_session(tmp_path, "first\nlast\n")
    raw = {
        "edits": [
            {
                "path": "A.cs",
                "source_view_ref": value["source_view_ref"],
                "before_text": "missing\n",
                "after_text": "replacement\n",
            }
        ]
    }
    reference = session.owner._save("missing-preimage-lookup-failure.json", request)
    session.bind_actual_request(reference)
    original = session.state.materialize
    calls = 0

    def count_materialize(parent):
        nonlocal calls
        calls += 1
        return original(parent)

    monkeypatch.setattr(session.state, "materialize", count_materialize)
    with pytest.raises(TaskCandidateRevisionInputError) as observed:
        action(session, "candidate_submit").prepare(raw)
    assert calls == 2
    message = "\n".join(observed.value.argument_errors)
    assert "/edits/0/before_text: before_text_not_found" in message
    assert f"source_view_ref={value['source_view_ref']}" in message


def test_missing_preimage_feedback_replays_prior_edits_to_locate_consumed_span(tmp_path):
    """Scope: ordered edits to one authorized file in one never-dispatched submission.

    为什么要有它：后一编辑可能引用已被前一编辑消费的当前前像，诊断必须指出真实失败项而不是退回无位置错误。
    """
    session, request, value = prepared_session(tmp_path, "first\nlast\n")
    raw = {
        "edits": [
            {
                "path": "A.cs",
                "source_view_ref": value["source_view_ref"],
                "before_text": "first\n",
                "after_text": "changed\n",
            },
            {
                "path": "A.cs",
                "source_view_ref": value["source_view_ref"],
                "before_text": "first\n",
                "after_text": "changed again\n",
            },
        ]
    }
    reference = session.owner._save("consumed-preimage-request.json", request)
    session.bind_actual_request(reference)

    with pytest.raises(TaskCandidateRevisionInputError) as observed:
        action(session, "candidate_submit").prepare(raw)

    message = "\n".join(observed.value.argument_errors)
    assert "/edits/1/before_text: before_text_not_found" in message
    assert "first_anchor_line=1" in message
    assert "prior_edits_changed_preimage=true" in message


def test_binding_selector_uses_only_its_explicit_current_read(tmp_path):
    session, _, view = prepared_session(tmp_path, "first\r\nsecond\r\n")
    binding = session.state.add_binding(session.state.registry_ref, view["source_view_ref"], "A.cs")
    request = asdict(session.owner.prepare_decision_request(session.initial_request(), session))
    request["tools"] = [asdict(a.definition) for a in session.actions()]
    _legacy_exact_candidate_schema(request)
    request["tool_results"] = [
        {"name": "source_read", "output": {"execution": "executed", "value": view}}
    ]
    reference = session.owner._save("binding-eol-request.json", request)
    session.bind_actual_request(reference)
    raw = {
        "edits": [
            {
                "binding_id": binding["binding_id"],
                "source_view_ref": view["source_view_ref"],
                "before_text": "first\nsecond\n",
                "after_text": "changed\nsecond\n",
            }
        ]
    }
    prepared = action(session, "candidate_submit").prepare(raw)
    assert prepared.value["edits"][0]["before_text"] == "first\r\nsecond\r\n"
    assert prepared.value["edits"][0]["binding_id"] == binding["binding_id"]
    assert "path" not in prepared.value["edits"][0]
    for reference in [None, "v2/source-view/" + "0" * 64 + ".json"]:
        wrong = deepcopy(raw)
        if reference is None:
            wrong["edits"][0].pop("source_view_ref")
        else:
            wrong["edits"][0]["source_view_ref"] = reference
        with pytest.raises((TaskCandidateRevisionInputError, TaskAgentV2StateError, ValueError, OSError)):
            action(session, "candidate_submit").prepare(wrong)
