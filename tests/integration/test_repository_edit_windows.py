from copy import deepcopy
from dataclasses import replace

import pytest

from src.libs.llm.agent_turn import AgentMessage, AgentToolCall, AgentToolResult
from src.mod_agent.intent_tools import CONTIGUOUS_READS, IntentToolError, _edit_from_reads, decode_call
from tests.unit import test_navigation_task_run_entry as entry
from tests.unit.test_navigation_task_run_entry import repository_workspace as repository_workspace
from tests.unit.test_task_agent_v2_line_endings import prepared_session


@pytest.mark.parametrize(
    "case", ["covered", "gap", "partial", "other-version", "other-file", "legacy"]
)
def test_edit_requires_every_complete_line_on_one_file_version(tmp_path, case):
    session, _, _ = prepared_session(tmp_path, "first\r\nsecond\r\nthird\r\nfourth\r\n")
    state = session.state
    version = state.current_revision_ref
    path = "A.cs"
    a = state.read_source(version, path, start_line=1, line_count=2 if case != "gap" else 1)
    b = state.read_source(
        version, "B.cs" if case == "other-file" else path, start_line=3, line_count=2
    )
    if case == "partial":
        b = state.read_source(
            version, path, offset_chars=a["read_window"]["end"] + 1, limit_chars=100
        )
    if case == "other-version":
        b = {**b, "parent_revision_ref": "old"}
    current = {
        "origin": "execution_host",
        "task_contract_ref": state.contract_ref,
        "current_revision_ref": version,
    }
    if case != "legacy":
        current["edit_read_coverage"] = CONTIGUOUS_READS
    request = replace(
        session.initial_request(),
        messages=(AgentMessage("user", {"current_task_state": current}),),
        tool_results=tuple(
            AgentToolResult(str(n), "source_read", {"execution": "executed", "value": v})
            for n, v in enumerate((a, b))
        ),
    )
    edit = {"path": path, "start_line": 1, "end_line": 4, "text": "replacement"}
    if case == "covered":
        tail, head = _edit_from_reads(request, edit)
        assert (tail["source_view_ref"], tail["after_text"]) == (b["source_view_ref"], "")
        assert (head["source_view_ref"], head["after_text"]) == (
            a["source_view_ref"],
            "replacement",
        )
        tool = next(a.definition for a in session.actions() if a.definition.name == "candidate_submit")
        schema = deepcopy(tool.parameters)
        schema["properties"]["edits"]["maxItems"] = 1
        limited = replace(request, tools=(replace(tool, parameters=schema),))
        with pytest.raises(IntentToolError, match="declared number"):
            decode_call(AgentToolCall("call", "Edit", edit), limited)
    else:
        with pytest.raises(IntentToolError):
            _edit_from_reads(request, edit)


def test_normal_cli_applies_one_replacement_across_two_overlapping_reads(
    repository_workspace, monkeypatch
):
    path = "Library/Arithmetic.cs"
    rows = [
        "public static class Arithmetic",
        "{",
        "    // original",
        "    public static int Double(int value) => value;",
        "}",
    ]
    original = entry._profile

    def profile(*args, **kwargs):
        result, root = original(*args, **kwargs)
        (root / path).write_bytes("\r\n".join(rows).encode())
        return result, root

    monkeypatch.setattr(entry, "_profile", profile)
    fixed = rows.copy()
    fixed[2] = "    // revised"
    fixed[3] = fixed[3].replace("=> value;", "=> value * 2;")

    def choose(turn, _state, _last):
        return [
            ("Read", {"path": path, "start_line": 1, "line_count": 3}),
            ("Read", {"path": path, "start_line": 3, "line_count": 3}),
            ("Edit", {"path": path, "start_line": 1, "end_line": 5, "text": "\r\n".join(fixed)}),
            ("Check", {}),
            ("RequestReview", {}),
        ][turn - 1]

    decision = {
        "action": "modify_project",
        "target_id": "configured_project",
        "project_name": "",
        "clarification": "",
        "delivery_goal": "repair",
    }
    result, _ = entry.controlled_entry(
        repository_workspace,
        monkeypatch,
        tool_surface="intent-v2",
        routed_request=("Fix the calculation.", decision),
        next_action=choose,
    )
    assert result["status"] == "awaiting_delivery", result.get("product_result", {}).get("blockers")
    product = result["product_result"]
    from src.mod_agent.model_qualification import read_bound_json
    from src.mod_agent.task_agent_v2_state import TaskAgentV2State

    native = read_bound_json(product["task_agent_execution_ref"])
    state = TaskAgentV2State(
        repository_workspace / "runs" / product["run_id"] / "a", native["task_contract_ref"]
    )
    assert state.materialize(native["candidate_ref"])[path] == "\r\n".join(fixed)
