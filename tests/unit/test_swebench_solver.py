"""Check the Lite tool loop on a tiny repository, without a model or private oracle."""

import json
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path

import pytest

from src.libs.llm.agent_turn import AgentToolCall, AgentTurnResponse
from src.mod_agent.swebench_solver import solve_snapshot
from tests.unit.test_swebench_snapshot_handoff import local_issue as local_issue
from tests.unit.test_swebench_snapshot_handoff import prepare, write_json
from tests.unit.test_swebench_snapshot_handoff import workspace as workspace


class Scripted:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.names = []

    def complete_turn(self, req):
        name, args = next(self.actions)
        self.names.append(name)
        assert name in {tool.name for tool in req.tools}
        assert "hidden_solution_marker" not in json.dumps(asdict(req))
        assert "hidden_test_marker" not in json.dumps(asdict(req))
        call = AgentToolCall("call-" + str(len(self.names)), name, args)
        return AgentTurnResponse(
            "ollama_chat_local",
            "fixture",
            "",
            (call,),
            stop_reason="tool_calls",
            provider_state={"content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]},
        )


@pytest.mark.parametrize("correct_first", [False, True])
def test_lite_solver_read_edit_and_export(workspace, local_issue, correct_first):
    repo, issue = local_issue
    root, contract = prepare(workspace, repo, issue)
    allowed = write_json(workspace / "scope.json", ["counter.py"])
    args = Namespace(
        snapshot=root,
        contract_ref=contract,
        editable_files=allowed,
        public_check=None,
        model="fixture:tiny",
        model_digest="0" * 64,
        max_calls=10,
        wall_seconds=30,
        observation_bytes=65536,
        output=workspace / "evidence",
    )
    edit = ("Edit", {"path": "counter.py", "before": "return 1", "after": "return 2"})
    steps = [
        ("Search", {"query": "def count"}),
        ("Read", {"path": "counter.py"}),
        edit,
        ("Check", {}),
        ("Finish", {}),
    ]
    if not correct_first:
        steps.insert(0, edit)
    result = solve_snapshot(args, client=Scripted(steps))
    assert result["explicit_finish"], result
    assert result["model_turns"] == len(steps)
    assert result["official_verdict"] is None
    assert result["candidate_ref"] and Path(result["prediction"]["output"]).exists()
    assert (repo / "counter.py").read_bytes() != b"def count():\n    return 2"
    report = json.loads((args.output / "prediction.jsonl").read_bytes())
    assert report["instance_id"] == issue["instance_id"] and "+    return 2" in report["model_patch"]
    assert report["model_name_or_path"] == "RepoForge/" + args.model.replace(":", "-")
    with pytest.raises(ValueError, match="pristine"):
        solve_snapshot(args, client=Scripted([]))


def test_lite_solver_no_candidate_on_budget_exhaustion(workspace, local_issue):
    repo, issue = local_issue
    root, contract = prepare(workspace, repo, issue)
    args = Namespace(
        snapshot=root,
        contract_ref=contract,
        editable_files=write_json(workspace / "scope.json", ["counter.py"]),
        public_check=None,
        model="fixture",
        model_digest="0" * 64,
        max_calls=1,
        wall_seconds=30,
        observation_bytes=65536,
        output=workspace / "evidence",
    )
    result = solve_snapshot(args, client=Scripted([("Read", {"path": "counter.py"})]))
    assert result["solver_status"] == "blocked" and not result["candidate_ref"]
    assert not (args.output / "prediction.jsonl").exists()
