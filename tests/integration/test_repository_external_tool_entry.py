"""A real Task Run binds a host-approved file adapter and retains its call and response."""

import hashlib
import json

import pytest

from src.mod_agent.model_qualification import read_bound_json
from tests.unit.test_navigation_task_run_entry import (
    controlled_entry,
)
from tests.unit.test_navigation_task_run_entry import (
    repository_workspace as repository_workspace,
)


@pytest.mark.parametrize("mode", ["full", "on_demand"])
def test_selected_repository_runbook_appears_executes_and_returns_to_solver(
    repository_workspace, monkeypatch, mode
):
    root = repository_workspace
    data = root / "host-incident-guide.md"
    data.write_text("Keep the current source. Inspect the doubled value.", encoding="utf-8")

    def reference(path):
        return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    registration = root / "selected-connectors.json"
    registration.write_text(
        json.dumps(
            {
                "schema": "repository-external-tools.v1",
                "approved_for_local_model": True,
                "repository_root": str(root / "source"),
                "allowed_tools": ["ReadRunbook", "ReadIssue", "CreateIncident"],
                "runbooks": {"incident": {"ref": reference(data)}},
            }
        ),
        encoding="utf-8",
    )

    def decide(turn, current, last):
        if mode == "on_demand":
            if turn == 1:
                return "tool_search", {"query": "ReadRunbook"}
            turn -= 1
        if turn == 1:
            return "ReadRunbook", {"id": "incident"}
        if turn == 2:
            assert last["tool"] == "ReadRunbook" and last["data"]["lines"] == [
                data.read_text(encoding="utf-8")
            ]
            return "Read", {"path": "Library/Arithmetic.cs"}
        return "SubmitExplanation", {
            "answer": "The current implementation returns the input.",
            "files": ["Library/Arithmetic.cs"],
        }

    result, requests = controlled_entry(
        root,
        monkeypatch,
        tool_surface="intent-v2",
        tool_menu_mode=mode,
        external_tools_ref=reference(registration),
        allow_build=False,
        next_action=decide,
        routed_request=(
            "Inspect the calculation.",
            {
                "action": "modify_project",
                "target_id": "configured_project",
                "project_name": "",
                "clarification": "",
                "delivery_goal": "explain",
            },
        ),
    )
    assert result["status"] == "explained", result.get("product_result", {}).get("blockers")
    first_menu = {t["function"]["name"] for t in requests[0]["tools"]}
    assert ("ReadRunbook" in first_menu) == (mode == "full")
    assert first_menu.isdisjoint({"ReadIssue", "CreateIncident"})
    if mode == "on_demand":
        assert "tool_search" in first_menu
        assert "ReadRunbook" in {t["function"]["name"] for t in requests[1]["tools"]}
    product = result["product_result"]
    execution = read_bound_json(product["task_agent_execution_ref"])
    observed = [c for c in execution["completed_tool_records"] if c["name"] == "ReadRunbook"]
    assert (
        len(observed) == 1
        and read_bound_json(observed[0]["execution_receipt_ref"])["output"]["tool"] == "ReadRunbook"
    )
