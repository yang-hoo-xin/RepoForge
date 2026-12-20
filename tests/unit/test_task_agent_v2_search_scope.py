"""Scoped search admission and snapshot evidence.

为什么要有它：目录范围只收窄已有权限，错误根标签的纠正不应执行被拒动作或抹去资源消耗。
"""
from types import SimpleNamespace

import pytest

from src.libs.llm.agent_turn import AgentTurnResponse
from src.mod_agent.task_agent_loop import TaskActionInputError
from src.mod_agent.task_agent_v2_state import (
    TaskAgentV2State,
    TaskAgentV2StateError,
    save_v2_artifact,
)
from tests.unit.test_task_agent_v2_admission import action, response
from tests.unit.test_task_agent_v2_admission import session as session  # noqa: F401
from tests.unit.test_task_agent_v2_admission import state as state  # noqa: F401
from tests.unit.test_task_agent_v2_state import edit


def scoped_state(tmp_path, *, file_search=False):
    source = tmp_path / "scoped"
    for path in ("test/A.cs", "testing/B.cs", "other/C.cs"):
        target = source / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"Dictionary = 1;\n")
    if file_search:
        (source / "other/A.cs").write_bytes(b"second declaration\n")
        (source / "notes.md").write_bytes(b"mentions A.cs in prose\n")
    store = tmp_path / "scoped-artifacts"
    authority = save_v2_artifact(store, "authority", {
        "schema": "task-agent-authority.v2", "scope": "file", "operation": "modify_existing",
        "allowed_edit_paths": ["test/A.cs"], "read_roots": {"target": str(source)}})
    return TaskAgentV2State.create(store, "scoped", source, {}, ["test/A.cs"], authority,
        contract_fields={"source_navigation": "file_names_v1"} if file_search else None)


def test_named_files_precede_literal_mentions_and_bm25_without_claiming_a_read(tmp_path):
    state = scoped_state(tmp_path, file_search=True)
    first = state.search_source("baseline", "A.cs", max_matches=1, paged=True)
    assert first["search_mode"] == "filename_and_literal" and first["total_matches"] == 3
    hit, = first["matches"]
    assert hit["path"] == "other/A.cs" and hit["match_kind"] == "filename"
    assert "source_view_ref" not in hit and "text" not in hit
    second = state.search_source("baseline", "A.cs", paged=True, cursor=first["next_cursor"])
    assert [row["path"] for row in second["matches"]] == ["test/A.cs", "notes.md"]
    named = state.search_source("baseline", "a.cs implementation", path_prefix="test")
    assert [row["path"] for row in named["matches"]] == ["test/A.cs"]
    assert state.read_source(**named["matches"][0]["read_args"])["text"] == "Dictionary = 1;\n"
    with pytest.raises(TaskAgentV2StateError, match="source_not_in_snapshot") as missing:
        state.validate_read_request("baseline", path="wrong/A.cs")
    assert "other/A.cs" in str(missing.value.argument_errors) and "test/A.cs" in str(missing.value.argument_errors)


def test_wrong_root_correction_then_explicit_scope_read_and_candidate(session, tmp_path, monkeypatch):
    session.state = session.owner._v2_state = scoped_state(tmp_path)
    state = session.state
    actual_searches = []
    original = state.search_source
    def search(*args, **kwargs):
        actual_searches.append((args, kwargs))
        return original(*args, **kwargs)
    monkeypatch.setattr(state, "search_source", search)
    requests = []
    wrong = {"parent_revision_ref": "baseline", "query": "Dictionary", "root_id": "test"}
    corrected = {"parent_revision_ref": "baseline", "query": "Dictionary", "root_id": "target", "path_prefix": "test/"}
    def complete(request):
        requests.append(request)
        turn = len(requests)
        if turn == 1:
            return response("source_search", wrong, "wrong-root")
        if turn == 2:
            error = request.tool_results[-1].output
            assert any("target" in item for item in error["argument_errors"])
            assert not actual_searches
            return response("source_search", corrected, "scoped-search")
        value = request.tool_results[-1].output["value"]
        if turn == 3:
            assert value["root_id"] == "target" and value["path_prefix"] == "test"
            assert [hit["path"] for hit in value["matches"]] == ["test/A.cs"]
            return response("source_read", value["matches"][0]["read_args"], "read-hit")
        if turn == 4:
            return response("candidate_submit", {"parent_revision_ref": state.current_revision_ref, "edits": [{"path": "test/A.cs",
                "source_view_ref": value["source_view_ref"], "before_text": "1", "after_text": "2"}]}, "edit-hit")
        return AgentTurnResponse("ollama_chat_local", "local", "", (), stop_reason="refusal", provider_state={})
    result = session.run(SimpleNamespace(complete_turn=complete), session.observe_dispatch_event)
    assert result.tool_argument_correction_used and not result.unknown_effects, result.termination
    assert len(actual_searches) == 1
    assert all(result.call_records[key]["status"] == "completed" for key in ("scoped-search", "read-hit", "edit-hit"))
    assert not any(event.get("call_id") == "wrong-root" and event["event"] == "tool_dispatch_started" for event in result.events)
    assert session.actual_calls[0]["arguments"] == wrong
    assert "execution_receipt_ref" not in session.actual_calls[0]
    assert session.actual_calls[1]["arguments"] == corrected
    assert state.head["resources"]["model_calls"] == 5
    assert state.head["resources"]["reads"] == 2
    assert state.head["resources"]["observation_bytes"] > 0
    assert state.materialize(state.current_revision_ref)["test/A.cs"] == "Dictionary = 2;\n"


@pytest.mark.parametrize("name", ["source_read", "candidate_read", "source_search"])
def test_registered_root_schema_rejects_label_before_state_lookup(session, monkeypatch, name):
    selected = action(session, name)
    assert selected.definition.parameters["properties"]["root_id"]["enum"] == ["dep", "target"]
    monkeypatch.setattr(session.state, "validate_read_request", lambda *a, **k: pytest.fail("state must not resolve malformed root"))
    args = {"parent_revision_ref": "baseline", "root_id": "test", **({"query": "a"} if name == "source_search" else {"path": "A.cs"})}
    with pytest.raises(TaskActionInputError):
        selected.prepare(args)


def test_prefix_boundaries_literal_matching_and_revision_identity(tmp_path):
    state = scoped_state(tmp_path)
    assert state.search_source("baseline", "DICTIONARY")["total_matches"] == 3
    baseline = state.search_source("baseline", "dictionary", path_prefix="test")
    trailing = state.search_source("baseline", "dictionary", path_prefix="test/")
    assert trailing == baseline
    assert [hit["path"] for hit in baseline["matches"]] == ["test/A.cs"]
    assert baseline["parent_revision_ref"] == state.contract["baseline_manifest_ref"]
    assert state.search_source("baseline", "Dict.*", path_prefix="test")["total_matches"] == 0
    changed = edit(state, "test/A.cs", "1", "2")
    current = state.search_source(changed["candidate_ref"], "2", path_prefix="test")
    assert current["parent_revision_ref"] == changed["candidate_ref"]
    assert current["matches"][0]["file_sha256"] != baseline["matches"][0]["file_sha256"]
    assert state.search_source("baseline", "2", path_prefix="test")["total_matches"] == 0
    assert state.search_source("baseline", "Dictionary", path_prefix="absent")["total_matches"] == 0


@pytest.mark.parametrize("prefix,code", [("../test", "invalid_path"), ("/test", "invalid_path"),
    ("C:/test", "invalid_path"), ("test/../test", "invalid_path"), ("test/.env", "read_path_denied"),
    (".git", "read_path_denied"), ("test/.AWS", "read_path_denied"),
    ("test//", "invalid_path"), ("../test/", "invalid_path"), ("test/../", "invalid_path"),
    ("/test/", "invalid_path"), ("test/.env/", "read_path_denied")])
def test_prefix_authority_rejection_stays_hard(session, prefix, code):
    args = {"parent_revision_ref": "baseline", "query": "a", "root_id": "target", "path_prefix": prefix}
    with pytest.raises(TaskAgentV2StateError, match=code):
        action(session, "source_search").prepare(args)
    with pytest.raises(TaskAgentV2StateError, match=code):
        session.state.search_source(**args)
    result = session.run(SimpleNamespace(complete_turn=lambda _: response("source_search", args)),
        session.observe_dispatch_event)
    assert result.status == "blocked" and not result.unknown_effects
    assert result.termination["code"] == "TASK_AGENT_BATCH_NOT_ADMITTED"
    assert not result.tool_argument_correction_used
    assert not any(event["event"] == "tool_dispatch_started" for event in result.events)


def test_direct_unknown_root_is_still_hard_and_dependency_scope_is_factual(state):
    with pytest.raises(TaskAgentV2StateError, match="read_root_denied"):
        state.search_source("baseline", "a", root_id="test", path_prefix="test")
    result = state.search_source("baseline", "dependency", root_id="dep", path_prefix="D.cs")
    assert result["root_id"] == "dep" and result["path_prefix"] == "D.cs"
    assert result["parent_revision_ref"] == state.contract["read_roots"]["dep"]


@pytest.mark.parametrize("args", [{"query": 7}, {"query": "a", "extra": True}, {"query": "a", "path_prefix": 4}])
def test_search_schema_errors_are_correctable(session, args):
    with pytest.raises(TaskActionInputError):
        action(session, "source_search").prepare({"parent_revision_ref": "baseline", **args})


def test_identical_bad_search_hits_existing_no_progress_guard(session):
    args = {"parent_revision_ref": "baseline", "query": "a", "root_id": "test"}
    replies = [response("source_search", args, "bad-1"), response("source_search", args, "bad-2")]
    result = session.run(SimpleNamespace(complete_turn=lambda _: replies.pop(0)), session.observe_dispatch_event)
    assert not replies, result.termination
    assert result.status == "blocked" and not result.unknown_effects
    assert result.termination["code"] == "TASK_AGENT_CORRECTION_NO_PROGRESS"
    assert session.state.head["resources"]["model_calls"] == 2
    assert session.state.head["resources"]["reads"] == 0
    assert not any(event["event"] == "tool_dispatch_started" for event in result.events)


def test_archived_scope_is_recorded_only_when_present_in_original_exchange(state):
    from dataclasses import asdict

    from src.mod_agent.task_agent_v2_context import _action_facts
    from tests.unit.test_task_agent_v2_context import exchange

    row = exchange("source_search", "scoped")
    row.provider_state["tool_calls"][0]["function"]["arguments"] = {
        "query": "Dictionary", "root_id": "target", "path_prefix": "test"}
    row.tool_results[0].output.update(value={"root_id": "target", "path_prefix": "test",
        "parent_revision_ref": "actual-revision", "total_matches": 0})
    facts, _ = _action_facts([asdict(row)])
    assert facts[0]["arguments"]["path_prefix"] == "test"
    assert facts[0]["observation"] == {"root_id": "target", "path_prefix": "test",
        "parent_revision_ref": "actual-revision", "total_matches": 0}
    row.tool_results[0].output["value"] = {"total_matches": 0}
    row.provider_state["tool_calls"][0]["function"]["arguments"] = {"query": "Dictionary"}
    old, _ = _action_facts([asdict(row)])
    assert old[0]["arguments"] == {"query": "Dictionary"}
    assert old[0]["observation"] == {"total_matches": 0}


def test_non_read_only_search_cannot_claim_safe_input_correction(session, monkeypatch):
    from dataclasses import replace

    actions = session.actions()
    monkeypatch.setattr(session, "actions", lambda: [replace(item, read_only=False)
        if item.definition.name == "source_search" else item for item in actions])
    args = {"parent_revision_ref": "baseline", "query": "a", "root_id": "test"}
    result = session.run(SimpleNamespace(complete_turn=lambda _: response("source_search", args)),
        session.observe_dispatch_event)
    assert result.termination["code"] == "TASK_AGENT_BATCH_NOT_ADMITTED"
    assert not result.tool_argument_correction_used and not result.unknown_effects
    assert not any(event["event"] == "tool_dispatch_started" for event in result.events)


def test_multiterm_fallback_returns_readable_source(session, tmp_path):
    source = tmp_path / "multiword"
    source.mkdir()
    (source / "Mapping.cs").write_text("class ClassMap {\n    Guid Id;\n}\n", encoding="utf-8")
    store = tmp_path / "artifacts-multiword"
    authority = save_v2_artifact(store, "authority", {"scope": "file", "operation": "modify_existing",
        "allowed_edit_paths": ["Mapping.cs"], "read_roots": {"target": str(source)}})
    session.state = session.owner._v2_state = TaskAgentV2State.create(
        store, "multiword", source, {}, ["Mapping.cs"], authority)
    observations = []

    def complete(request):
        if not request.tool_results:
            return response("source_search", {"parent_revision_ref": "baseline", "query": "ClassMap Guid"})
        result = request.tool_results[-1]
        value = result.output["value"]
        observations.append((result.name, value))
        if result.name == "source_search" and value.get("matches"):
            return response("source_read", value["matches"][0]["read_args"], "read-match")
        return AgentTurnResponse("ollama_chat_local", "local", "", (), stop_reason="refusal", provider_state={})

    session.run(SimpleNamespace(complete_turn=complete), session.observe_dispatch_event)
    search = observations[0][1]
    assert search["matches"], "Multiword query found no navigable source despite both terms in Mapping.cs"
    assert search["search_mode"] == "bm25" and search["literal_matches"] == 0
    assert search["matches"][0]["path"] == "Mapping.cs"
    assert observations[1][0] == "source_read" and "Guid Id;" in observations[1][1]["text"]


def test_fallback_paging_stays_in_snapshot_and_path_scope(tmp_path):
    state = scoped_state(tmp_path)
    query = "Dictionary lookup"
    first = state.search_source("baseline", query, max_matches=1, paged=True)
    second = state.search_source("baseline", query, cursor=first["next_cursor"], paged=True)
    rows = first["matches"] + second["matches"]
    assert {row["path"] for row in rows} == {"other/C.cs", "test/A.cs", "testing/B.cs"}
    assert len(rows) == first["total_matches"] == 3
    scoped = state.search_source("baseline", query, path_prefix="test", paged=True)
    assert [row["path"] for row in scoped["matches"]] == ["test/A.cs"]
    with pytest.raises(TaskAgentV2StateError, match="invalid_search_cursor"):
        state.search_source("baseline", query, path_prefix="test", cursor=first["next_cursor"], paged=True)
    exact = state.search_source("baseline", "Dictionary = 1", paged=True)
    assert exact["search_mode"] == "literal" and exact["total_matches"] == 3
    missing = state.search_source("baseline", "missing absent", paged=True)
    assert missing["total_matches"] == 0 and missing["matches"] == []


def paged_state(tmp_path):
    source = tmp_path / "many"
    source.mkdir()
    (source / "Many.cs").write_text("".join(f"var found{i} = \"信号\";\n" for i in range(41)), encoding="utf-8")
    store = tmp_path / "artifacts"
    authority = save_v2_artifact(store, "authority", {"scope": "file", "operation": "modify_existing",
        "allowed_edit_paths": ["Many.cs"], "read_roots": {"target": str(source)}})
    return TaskAgentV2State.create(store, "paged", source, {}, ["Many.cs"], authority)


def test_search_pages_reach_next_model_request_and_preserve_rank_32(session, tmp_path):
    session.state = session.owner._v2_state = paged_state(tmp_path)
    base = {"parent_revision_ref": "baseline", "query": "信号"}
    rows = []
    page = []
    requests = []

    def complete(request):
        requests.append(request)
        if not request.tool_results:
            return response("source_search", base, "search-1")
        value = request.tool_results[-1].output["value"]
        if request.tool_results[-1].name == "source_read":
            assert "found31" in value["text"]
            return AgentTurnResponse("ollama_chat_local", "local", "", (), stop_reason="refusal", provider_state={})
        page.append(len(value["matches"]))
        rows.extend(value["matches"])
        if value["truncated"]:
            return response("source_search", {**base, "cursor": value["next_cursor"]}, f"search-{len(requests)}")
        assert "next_cursor" not in value
        return response("source_read", rows[31]["read_args"], "read-32")

    outcome = session.run(SimpleNamespace(complete_turn=complete), session.observe_dispatch_event)
    assert not outcome.unknown_effects
    assert page == [8, 8, 8, 8, 8, 1]
    assert [row["line"] for row in rows] == list(range(1, 42))
    assert session.state.load(rows[31]["source_view_ref"])["file_sha256"] == rows[31]["file_sha256"]
    assert session.owner._reads == len(page) + 1


def test_search_cursor_rejects_wrong_query_scope_revision_and_unissued_reference(tmp_path):
    state = paged_state(tmp_path)
    cursor = state.search_source("baseline", "found", max_matches=3, paged=True)["next_cursor"]
    changed = edit(state, "Many.cs", "found0", "updated0")["candidate_ref"]
    for ref, query, prefix, token in (
        ("baseline", "var", None, cursor), ("baseline", "found", "Many.cs", cursor),
        (changed, "found", None, cursor), ("baseline", "found", None, "v2/search-cursor/" + "0"*64 + ".json"),
    ):
        with pytest.raises(TaskAgentV2StateError, match="invalid_search_cursor"):
            state.search_source(ref, query, path_prefix=prefix, cursor=token)
    assert state.search_source("baseline", "found", max_matches=3, cursor=cursor)["matches"][0]["line"] == 4


def test_search_batch_shares_observation_budget_and_retains_readable_unicode_hits(session, tmp_path):
    from dataclasses import asdict

    from src.libs.llm.agent_turn import AgentToolCall
    from src.mod_agent.task_agent_loop import _json

    session.state = session.owner._v2_state = paged_state(tmp_path)
    session.owner.policy.max_observation_bytes = 6000
    traffic = []

    def complete(request):
        traffic.append(request)
        if len(traffic) == 1:
            calls = tuple(AgentToolCall(f"search-{index}", "source_search",
                {"parent_revision_ref": "baseline", "query": term}) for index, term in enumerate(("信号", "found")))
            return AgentTurnResponse("ollama_chat_local", "local", "", calls, provider_state={"calls": ["search-0","search-1"]})
        return AgentTurnResponse("ollama_chat_local", "local", "", (), stop_reason="refusal", provider_state={})

    result = session.run(SimpleNamespace(complete_turn=complete), session.observe_dispatch_event)
    assert len(traffic) == 2, result.termination
    batch = traffic[-1].tool_results
    assert len(batch) == 2
    assert all(0 < len(row.output["value"]["matches"]) < 8 for row in batch)
    assert all(row.output["value"]["next_cursor"] for row in batch)
    size = sum(len(_json(asdict(row)).encode("utf-8")) for row in batch)
    assert size == result.observation_bytes < 6000


def test_search_with_tiny_window_has_no_nonadvancing_cursor(session, tmp_path):
    session.state = session.owner._v2_state = paged_state(tmp_path)
    session.owner.policy.max_observation_bytes = 440
    requests = []

    def complete(request):
        requests.append(request)
        if len(requests) == 1:
            return response("source_search", {"parent_revision_ref": "baseline", "query": "found"})
        value = request.tool_results[0].output["value"]
        assert value["status"] == "search_page_does_not_fit" and value["total_matches"] == 41
        assert "next_cursor" not in value and "matches" not in value
        return AgentTurnResponse("ollama_chat_local", "local", "", (), stop_reason="refusal", provider_state={})

    result = session.run(SimpleNamespace(complete_turn=complete), session.observe_dispatch_event)
    assert len(requests) == 2, result.termination



def test_oversized_mixed_batch_preserves_atomic_admission(session, tmp_path):
    from src.libs.llm.agent_turn import AgentToolCall

    session.state = session.owner._v2_state = paged_state(tmp_path)
    session.owner.policy.max_observation_bytes = 1400
    calls = (
        AgentToolCall("search", "source_search", {"parent_revision_ref": "baseline", "query": "信号"}),
        AgentToolCall("read", "source_read", {"parent_revision_ref": "baseline", "path": "Many.cs"}),
    )
    sent = []

    def complete(request):
        sent.append(request)
        assert len(sent) == 1
        return AgentTurnResponse("ollama_chat_local", "local", "", calls, provider_state={"calls": ["search", "read"]})

    result = session.run(SimpleNamespace(complete_turn=complete), session.observe_dispatch_event)
    assert result.termination["code"] == "TASK_AGENT_OBSERVATION_BUDGET_EXHAUSTED"
    assert len(sent) == 1 and result.observation_bytes == 0 and result.read_units == 2
    assert [row.name for row in result.unadmitted_tool_results] == ["source_search", "source_read"]
    assert all(row.output["execution"] == "executed" for row in result.unadmitted_tool_results)


def test_search_cursor_cannot_cross_a_second_authorized_root(state):
    # Same source identity still needs to be authorized for the selected root.
    query = "a"
    first = state.search_source("baseline", query, max_matches=1, paged=True)
    assert first["total_matches"] > 1
    with pytest.raises(TaskAgentV2StateError, match="invalid_search_cursor"):
        state.search_source("baseline", query, "dep", cursor=first["next_cursor"])
