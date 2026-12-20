"""Controlled transports through the production Task Run and request-bound tool discovery."""

from dataclasses import replace

import pytest
from jsonschema import Draft202012Validator

from src.libs.llm.agent_turn import AgentToolDefinition, AgentToolResult
from src.mod_agent.intent_catalog import search_tools
from src.mod_agent.intent_tools import IntentToolError, eligible_tools, public_tools
from tests.integration.test_intent_tool_surface import (
    _REPRODUCTION,
    _controlled_reproduction_process,
    _explain_export_request,
)
from tests.unit.test_intent_tools import call, setup_request
from tests.unit.test_navigation_task_run_entry import (
    controlled_entry,
)
from tests.unit.test_navigation_task_run_entry import (
    repository_workspace as repository_workspace,
)


def test_split_actions_share_execution_and_validate_discovery_scope(tmp_path):
    _, request, _ = setup_request(tmp_path)
    current = next(
        m.content["current_task_state"]
        for m in request.messages
        if isinstance(m.content, dict) and "current_task_state" in m.content
    )
    current.update(
        tool_menu_mode="full",
        experiment_capabilities={
            "public_reproduction": {"status": "runnable"},
            "registered_tests": {"status": "configured"},
            "probe_execution": {"status": "qualification_required"},
        },
    )
    extra = (
        "Run",
        "test_catalog",
        "experiment_run",
        "tool_search",
        "ReadIssue",
        "private_operation",
    )
    present = {tool.name for tool in request.tools}
    request = replace(
        request,
        tools=request.tools
        + tuple(
            AgentToolDefinition(
                name,
                "Read current issue",
                {"type": "object", "properties": {}, "additionalProperties": False},
            )
            for name in extra
            if name not in present
        ),
    )
    checked = AgentToolResult(
        "c",
        "test_catalog",
        {"execution": "executed", "value": {"selection_available": True, "catalog_ref": "c"}},
    )
    probe = AgentToolResult(
        "p",
        "probe_submit",
        {
            "execution": "executed",
            "value": {
                "probe_artifact_ref": "p",
                "source_revision_ref": current["current_revision_ref"],
            },
        },
    )
    assert not {"RunProbe", "RunSelectedTests"} & {t.name for t in public_tools(request)}
    request = replace(request, tool_results=(*request.tool_results, checked, probe))
    full = {t.name: t for t in public_tools(request)}
    assert {
        "ReproduceIssue",
        "RunProbe",
        "RunSelectedTests",
        "DiscoverTests",
        "ReadIssue",
        "tool_search",
    } <= full.keys()
    assert not {"Run", "private_operation"} & full.keys()
    assert (
        full["ReproduceIssue"].parameters["required"]
        == full["DiscoverTests"].parameters["required"]
        == []
    )
    args = {"catalog": "c", "tests": ["T"], "why": "check", "expect": "pass"}
    assert call(request, "RunSelectedTests", **args).arguments == {
        "catalog_ref": "c",
        "test_ids": ["T"],
        "hypothesis": "check",
        "expected_observation": "pass",
        "kind": "registered_test",
    }
    assert (
        call(request, "RunProbe", probe="p", why="check", expect="pass").arguments["kind"]
        == "temporary_probe"
    )
    assert call(request, "DiscoverTests").arguments == {"execute_discovery": True}
    assert call(request, "ReproduceIssue").arguments == {"target": "repro"}
    with pytest.raises(IntentToolError):
        call(request, "RunSelectedTests", catalog="c", tests=["T"])
    assert not Draft202012Validator(full["Read"].parameters).is_valid(
        {"path": "X.cs", "start_line": 1, "limit_chars": 2}
    )
    single = {"path": "A.cs", "start_line": 1, "end_line": 1, "text": "replacement"}
    with pytest.raises(IntentToolError):
        call(request, "Edit", **single, changes=[single])
    current["tool_menu_mode"] = "on_demand"
    assert "ReadIssue" not in {t.name for t in public_tools(request)}
    with pytest.raises(IntentToolError):
        call(request, "ReadIssue")
    found = search_tools(eligible_tools(request), "ReadIssue")
    assert (
        found["tools"][0]["name"] == "ReadIssue"
        and not search_tools(eligible_tools(request), "private_operation")["tools"]
    )
    request = replace(
        request,
        tool_results=(
            AgentToolResult("s", "tool_search", {"execution": "executed", "value": found}),
        ),
    )
    assert call(request, "ReadIssue").name == "ReadIssue"
    revoked = replace(request, tools=tuple(t for t in request.tools if t.name != "ReadIssue"))
    with pytest.raises(IntentToolError):
        call(revoked, "ReadIssue")


@pytest.mark.parametrize("mode", ["full", "on_demand"])
def test_registered_reproduction_through_split_menu(repository_workspace, monkeypatch, mode):
    launches = _controlled_reproduction_process(monkeypatch)

    def decide(turn, _current, last):
        if mode == "on_demand" and turn == 1:
            return "tool_search", {"query": "ReproduceIssue"}
        if mode == "on_demand" and turn == 2:
            assert last["tools"][0]["name"] == "ReproduceIssue"
        step = turn - int(mode == "on_demand")
        if step == 1:
            return "ReproduceIssue", {}
        if step == 2:
            assert last["command_started"] and last["reports"]
            return "Read", {"path": "Library/Arithmetic.cs"}
        assert step == 3
        return "SubmitExplanation", {
            "files": ["Library/Arithmetic.cs"],
            "answer": "The source returns its input.",
        }

    result, requests = controlled_entry(
        repository_workspace,
        monkeypatch,
        next_action=decide,
        tool_surface="intent-v2",
        tool_menu_mode=mode,
        public_reproduction=_REPRODUCTION,
        routed_request=_explain_export_request(),
    )
    assert result["status"] == "explained", (
        result.get("product_result", {}).get("task_agent_outcome", {}).get("termination")
    )
    first = {t["function"]["name"] for t in requests[0]["tools"]}
    assert "tool_search" in first and "Run" not in first
    assert ("ReproduceIssue" in first) == (mode == "full")
    assert result["product_result"]["explanation"]["verification_status"] == "verified"
    assert len(requests) == 3 + int(mode == "on_demand") and launches == [
        "restore",
        "build",
        "operation",
    ]
