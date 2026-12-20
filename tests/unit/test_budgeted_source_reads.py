"""The normal tool loop must only charge, cite and expose the budgeted part of a source read."""
from types import SimpleNamespace

import pytest

from src.libs.llm.agent_turn import AgentTurnResponse
from src.mod_agent.task_agent_v2_state import BOUNDED_READ_WINDOWS, TaskAgentV2State, save_v2_artifact
from tests.unit.test_task_agent_v2_admission import response
from tests.unit.test_task_agent_v2_admission import session as session  # noqa: F401
from tests.unit.test_task_agent_v2_admission import state as state  # noqa: F401


def selected_state(session, tmp_path, content):
    source = tmp_path / "wide"
    source.mkdir()
    (source / "Example.cs").write_bytes(content.encode("utf-8"))
    store = tmp_path / "read-store"
    auth = save_v2_artifact(store, "authority", {"scope": "file", "operation": "modify_existing",
        "allowed_edit_paths": ["Example.cs"], "read_roots": {"target": str(source)}})
    scoped = TaskAgentV2State.create(store, "bounded", source, {}, ["Example.cs"], auth,
        contract_fields={"read_paging": BOUNDED_READ_WINDOWS})
    session.state = session.owner._v2_state = scoped
    return scoped


@pytest.mark.parametrize("name", ["source_read", "candidate_read"])
def test_large_read_reaches_next_turn_with_exact_window_and_continuation(session, tmp_path, name):
    content = "".join(f'var line{i} = "{"界" * 45}";\r\n' for i in range(90))
    scoped = selected_state(session, tmp_path, content)
    session.owner.policy.max_observation_bytes = 6000
    pages = []

    def step(request):
        if not request.tool_results:
            return response(name, {"parent_revision_ref":"baseline","path":"Example.cs","start_line":4,"line_count":60})
        page = request.tool_results[-1].output["value"]
        pages.append(page)
        if len(pages) == 1:
            return response(name, page["next_read"], "continue-read")
        return AgentTurnResponse("ollama_chat_local", "local", "", (), stop_reason="refusal", provider_state={})

    result = session.run(SimpleNamespace(complete_turn=step), session.observe_dispatch_event)
    assert len(pages) == 2, result.termination
    assert pages[0]["line_window"]["start_line"] == 4 and pages[0]["line_window"]["end_line"] < 63
    assert not pages[0]["line_window"]["ends_mid_line"] and pages[0]["text"].endswith("\r\n")
    assert pages[1]["offset"] == pages[0]["read_window"]["end"]
    for page in pages:
        view = scoped.load(page["source_view_ref"])
        assert view["read_window"] == page["read_window"]
        assert content[view["read_window"]["offset"]:view["read_window"]["end"]] == page["text"]
    assert 0 < result.observation_bytes < session.owner.policy.max_observation_bytes


def test_partial_line_progress_and_no_false_read_claim_when_window_is_too_small(session, tmp_path):
    content = "a\r\n" + "界" * 3000
    scoped = selected_state(session, tmp_path, content)
    result = scoped.read_source("baseline", "Example.cs", start_line=2, line_count=1,
        fits_page=lambda page: len(page["text"].encode()) <= 99)
    assert result["text"] == "界" * 33 and result["next_read"]["offset_chars"] == 36
    assert result["line_window"]["start_line"] == 2 and result["line_window"]["ends_mid_line"]
    missing = scoped.read_source("baseline", "Example.cs", fits_page=lambda _: False)
    assert missing["status"] == "read_page_does_not_fit" and "source_view_ref" not in missing
