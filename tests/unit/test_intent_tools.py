"""Behavior of the intent-oriented tool catalog, independent of the model provider."""

from dataclasses import replace

import pytest

from src.libs.llm.agent_turn import AgentToolCall, AgentToolDefinition, AgentToolExchange, AgentToolResult
from src.mod_agent.intent_tools import IntentToolError, decode_call, public_tools
from tests.unit.test_task_agent_v2_line_endings import prepared_session


def setup_request(tmp_path, source_text="first\nsecond\nthird\n"):
    session, _, _ = prepared_session(tmp_path, source_text, legacy_exact=False)
    request = session.owner.prepare_decision_request(
        replace(session.initial_request(), tools=tuple(a.definition for a in session.actions())), session
    )
    state = session.state
    source = state.read_source(state.current_revision_ref, "A.cs", "target", start_line=1, line_count=3)
    result = AgentToolResult("r", "source_read", {"execution": "executed", "value": source})
    return session, replace(request, tool_results=(result,)), source


def call(request, name, **arguments):
    return decode_call(AgentToolCall("preserved-id", name, arguments), request)


def test_redundant_single_edit_requires_identical_fields_and_versioned_host_admission(tmp_path):
    _, request, _ = setup_request(tmp_path)
    edit = {"path": "A.cs", "start_line": 1, "end_line": 2, "text": "replacement"}
    dual = {**edit, "changes": [dict(edit)]}
    with pytest.raises(IntentToolError):
        call(request, "Edit", **dual)
    for msg in request.messages:
        if isinstance(msg.content, dict) and "current_task_state" in msg.content:
            msg.content["current_task_state"]["edit_arguments"] = "identical_single_edit_v1"
    ordinary = call(request, "Edit", **edit)
    assert ordinary == call(request, "Edit", changes=[edit]) == call(request, "Edit", **dual)
    for conflicting in (
        {**dual, "changes": [{**edit, "text": "other"}]},
        {**dual, "changes": [{**edit, "start_line": True}]},
        {**dual, "changes": [edit, edit]},
        {**dual, "changes": [{**edit, "extra": 1}]},
        {**dual, "extra": 1},
    ):
        with pytest.raises(IntentToolError):
            call(request, "Edit", **conflicting)


def test_explanation_citations_bind_only_visible_current_windows(tmp_path):
    from src.mod_agent.task_agent_v2_tools import _EXPLANATION_PROPERTIES

    session, request, first = setup_request(tmp_path)
    definition = AgentToolDefinition('submit_explanation', 'Finish', {
        'type': 'object', 'properties': _EXPLANATION_PROPERTIES, 'required': ['answer', 'evidence_refs']})
    other = session.state.read_source(session.state.current_revision_ref, 'A.cs', start_line=2, line_count=1)
    stale = {**first, 'parent_revision_ref': 'old-revision', 'path': 'historical.cs'}
    hidden = session.state.read_source(session.state.current_revision_ref, 'A.cs', start_line=3, line_count=1)
    messages = tuple(replace(m, content={'current_task_state': {**m.content['current_task_state'],
        'explanation_citations': 'read_paths_v1'}}) if isinstance(m.content, dict) and 'current_task_state' in m.content
        else m for m in request.messages)
    request = replace(request, messages=messages, tools=(definition,), historical_tool_exchanges=(AgentToolExchange((
        AgentToolResult('read-other', 'source_read', {'execution': 'executed', 'value': other}),
        AgentToolResult('read-stale', 'source_read', {'execution': 'executed', 'value': stale}),
    ), {}, 0),))
    bound = call(request, 'SubmitExplanation', answer='Two observed windows.', evidence_refs=['A.cs', first['source_view_ref']])
    assert set(bound.arguments['evidence_refs']) == {first['source_view_ref'], other['source_view_ref']}
    assert len(bound.arguments['evidence_refs']) == 2
    for bad in ['historical.cs', 'missing.cs', hidden['source_view_ref'], 'v2/experiment-result/' + 'a' * 64 + '.json']:
        with pytest.raises(IntentToolError):
            call(request, 'SubmitExplanation', answer='Unsupported citation', evidence_refs=[bad])


def test_explanation_files_select_an_observed_window_and_reject_mixed_fake_citations(tmp_path):
    from src.mod_agent.task_agent_v2_tools import _EXPLANATION_PROPERTIES

    session, request, first = setup_request(tmp_path, "\n".join(f"line{i}" for i in range(14)) + "\n")
    definition = AgentToolDefinition("submit_explanation", "Finish", {
        "type": "object", "properties": _EXPLANATION_PROPERTIES, "required": ["answer", "evidence_refs"]})
    views = [session.state.read_source(session.state.current_revision_ref, "A.cs", start_line=i, line_count=1)
             for i in range(4, 13)]
    messages = tuple(replace(m, content={"current_task_state": {**m.content["current_task_state"],
        "explanation_citations": "read_windows_v2"}}) if isinstance(m.content, dict) and "current_task_state" in m.content
        else m for m in request.messages)
    history = AgentToolExchange(tuple(AgentToolResult(f"read-{i}", "source_read", {"execution": "executed", "value": v})
                                      for i, v in enumerate(views)), {}, 0)
    request = replace(request, messages=messages, tools=(definition,), historical_tool_exchanges=(history,))

    menu, = public_tools(request)
    assert menu.parameters["required"] == ["answer", "files"]
    assert "A.cs:4-4" in menu.parameters["properties"]["files"]["items"]["enum"]
    assert call(request, "SubmitExplanation", answer="One read.", files=["A.cs:4-4"]).arguments == {
        "answer": "One read.", "evidence_refs": [views[0]["source_view_ref"]]}
    assert call(request, "SubmitExplanation", answer="Programmatic caller.", evidence_refs=[first["source_view_ref"]]).arguments == {
        "answer": "Programmatic caller.", "evidence_refs": [first["source_view_ref"]]}

    fake = "v2/source-view/" + "f" * 64 + ".json"
    for citations in (["A.cs:4-4", fake], ["v2/experiment-result/" + "a" * 64 + ".json"], ["A.cs"]):
        with pytest.raises(IntentToolError, match=r"A\.cs:4-4"):
            call(request, "SubmitExplanation", answer="Unsupported citation", files=citations)
    with pytest.raises(IntentToolError, match=r"A\.cs:4-4"):
        call(request, "SubmitExplanation", answer="Unsupported citation", evidence_refs=["A.cs", fake])


def test_edit_selects_observed_current_lines_and_preserves_bytes(tmp_path):
    _, request, view = setup_request(tmp_path)
    got = call(request, "Edit", path="A.cs", start_line=1, end_line=2, text="new\r\n")
    assert got == AgentToolCall(
        "preserved-id",
        "candidate_submit",
        {
            "edits": [
                {
                    "source_view_ref": view["source_view_ref"],
                    "line_range": {"start_line": 1, "line_count": 2},
                    "after_text": "new\r\n",
                }
            ]
        },
    )
    for args in ({"end_line": 4}, {"start_line": 3}, {"path": "other"}, {"start_line": True}):
        base = {"path": "A.cs", "start_line": 1, "end_line": 2, "text": ""}
        with pytest.raises(IntentToolError):
            call(request, "Edit", **{**base, **args})


def test_hidden_and_stale_reads_do_not_authorize_edits(tmp_path):
    _, request, view = setup_request(tmp_path)
    view = {**view, "parent_revision_ref": "old"}
    stale = AgentToolResult("r", "source_read", {"execution": "executed", "value": view})
    historical = replace(
        request, tool_results=(), historical_tool_exchanges=(AgentToolExchange((stale,), {}, 0),)
    )
    for doc in (replace(request, tool_results=()), historical):
        with pytest.raises(IntentToolError):
            call(doc, "Edit", path="A.cs", start_line=1, end_line=1, text="x")
    assert call(historical, "Read", path="A.cs", version="old").arguments["parent_revision_ref"] == "old"


def test_read_search_and_restricted_run(tmp_path):
    _, request, _ = setup_request(tmp_path)
    assert call(request, "Read", path="A.cs").arguments == {"path": "A.cs"}
    assert call(request, "Search", query="word", prefix="src").arguments == {
        "query": "word",
        "path_prefix": "src",
    }
    assert call(request, "Check").name == "candidate_check"
    assert call(request, "RequestReview").name == "finish"
    for name, args in [
        ("source_search", {"query": "a"}),
        ("Check", {"candidate_ref": "old"}),
        ("Run", {"target": "shell"}),
        ("Run", {"target": "repro"}),
    ]:
        with pytest.raises(IntentToolError):
            call(request, name, **args)
    aliases = {tool.name for tool in public_tools(request)}
    assert {"Search", "Edit", "Read", "Check", "RequestReview"} <= aliases
    assert "candidate_submit" not in aliases


def with_caps(request, *, probe=True):
    state = next(
        m for m in request.messages if isinstance(m.content, dict) and "current_task_state" in m.content
    )
    old = state.content["current_task_state"]
    new = {
        **old,
        "experiment_capabilities": {
            "registered_tests": {"status": "configured"},
            "probe_execution": {"status": "qualification_required" if probe else "unavailable"},
        },
    }
    messages = tuple(
        replace(m, content={**state.content, "current_task_state": new}) if m is state else m
        for m in request.messages
    )
    return replace(request, messages=messages)


def test_opt_in_registration_and_advanced_actions(tmp_path):
    from src.libs.llm.agent_turn import AgentToolDefinition

    _, request, _ = setup_request(tmp_path)
    request = with_caps(request)
    request = replace(request, tools=(*request.tools, AgentToolDefinition("Run", "registered", {})))
    assert call(request, "Run", target="repro").arguments == {"target": "repro"}
    assert call(request, "Run", target="discover_tests").arguments == {"execute_discovery": True}
    assert call(request, "ListTests").arguments == {}
    selected = call(
        request, "Run", target="tests", catalog="cat", tests=["tid"], why="compare", expect="pass"
    )
    assert selected.arguments == {
        "kind": "registered_test",
        "test_ids": ["tid"],
        "catalog_ref": "cat",
        "hypothesis": "compare",
        "expected_observation": "pass",
    }
    probe = call(
        request,
        "PrepareProbe",
        files=[{"relative_path": "Program.cs", "content": "return;"}],
        why="verify",
        expect="ok",
    )
    assert probe.name == "probe_submit" and probe.arguments["entrypoint_id"] == "csharp_console"
    assert call(request, "Run", target="probe", probe="ref", why="verify", expect="ok").arguments == {
        "kind": "temporary_probe",
        "probe_artifact_ref": "ref",
        "hypothesis": "verify",
        "expected_observation": "ok",
    }
    with pytest.raises(IntentToolError):
        call(with_caps(request, probe=False), "Run", target="probe", probe="ref", why="verify", expect="ok")
    for args in (
        {"target": "repro", "version": "old"},
        {"target": "repro", "why": "extra"},
        {"target": "tests"},
    ):
        with pytest.raises(IntentToolError):
            call(request, "Run", **args)


def test_registered_run_notes_cannot_select_another_operation_or_revision(tmp_path):
    _, request, _ = setup_request(tmp_path)
    request = with_caps(request)
    messages = tuple(replace(m, content={'current_task_state': {**m.content['current_task_state'],
        'registered_run_notes': True}}) if isinstance(m.content, dict) and 'current_task_state' in m.content
        else m for m in request.messages)
    request = replace(request, messages=messages, tools=(*request.tools, AgentToolDefinition('Run', 'registered', {})))
    for target, name, bound in [('repro', 'Run', {'target': 'repro'}),
                                ('discover_tests', 'test_catalog', {'execute_discovery': True})]:
        notes = {'target': target, 'why': 'observe', 'expect': 'review output'}
        assert call(request, 'Run', **notes) == AgentToolCall('preserved-id', name, bound)
        for extra in ({'tests': ['other']}, {'catalog': 'other'}, {'version': 'old'}, {'probe': 'other'}):
            with pytest.raises(IntentToolError):
                call(request, 'Run', **notes, **extra)


def test_batch_views_and_auxiliary_actions(tmp_path):
    session, request, first = setup_request(tmp_path)
    second = session.state.read_source(
        session.state.current_revision_ref, "B.cs", "target", start_line=1, line_count=3
    )
    request = replace(
        request,
        tool_results=(
            *request.tool_results,
            AgentToolResult("r2", "source_read", {"execution": "executed", "value": second}),
        ),
    )
    edits = [
        {"path": "A.cs", "start_line": 1, "end_line": 1, "text": ""},
        {"path": "B.cs", "start_line": 2, "end_line": 3, "text": "new"},
    ]
    raw = call(request, "Edit", changes=edits)
    assert [v["source_view_ref"] for v in raw.arguments["edits"]] == [
        first["source_view_ref"],
        second["source_view_ref"],
    ]
    # Translation binds the observed bytes; runtime admission retains authority over each target.
    assert (
        call(request, "SelectFiles", path="A.cs", why="inspect", expect="compile").arguments[
            "source_view_ref"
        ]
        == first["source_view_ref"]
    )
    assert call(request, "Plan", plan={"notes": ["derive failure"]}).arguments == {
        "plan": {"notes": ["derive failure"]}
    }
    with pytest.raises(IntentToolError):
        call(request, "Edit", changes=[edits[0], {**edits[1], "end_line": 100}])
    submitted = AgentToolResult(
        "c", "candidate_check", {"execution": "executed", "value": {"feedback_ref": "f"}}
    )
    request = replace(request, tool_results=(*request.tool_results, submitted))
    assert call(request, "Details", ref="f", offset=3).arguments == {"feedback_ref": "f", "offset": 3}
    with pytest.raises(IntentToolError):
        call(request, "Details", ref="private-ref")


def test_documented_navigation_catalog_can_be_read_without_check(tmp_path):
    _, request, _ = setup_request(tmp_path)
    task = next(
        m.content for m in request.messages if isinstance(m.content, dict) and "source_inventory" in m.content
    )
    ref = task["source_inventory"]["catalog_ref"]
    assert call(request, "Details", ref=ref).arguments == {"history_ref": ref}
    assert call(request, "Details", ref=task["edit_scope"]["catalog_ref"]).name == "history_read"


def test_overrun_uses_visible_bounds_and_honors_exhausted_read_budget(tmp_path):
    _, request, _ = setup_request(tmp_path)
    adjusted = []
    for message in request.messages:
        if isinstance(message.content, dict) and "current_task_state" in message.content:
            state = {**message.content["current_task_state"], "read_budget": {"remaining": 0}}
            message = replace(message, content={**message.content, "current_task_state": state})
        adjusted.append(message)
    with pytest.raises(IntentToolError) as caught:
        call(
            replace(request, messages=tuple(adjusted)),
            "Edit",
            path="A.cs",
            start_line=2,
            end_line=7,
            text="x",
        )
    assert "2..7" in str(caught.value) and "1..3" in str(caught.value)
    assert "No source reads remain" in str(caught.value)
