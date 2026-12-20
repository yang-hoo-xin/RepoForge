"""Public tests are evidence. Repeated activity alone is not evidence."""
from argparse import Namespace

import pytest

from src.mod_agent.swebench_solver import solve_snapshot
from tests.unit.test_swebench_proof import READ, REPRODUCE, edit
from tests.unit.test_swebench_proof import exercise as exercise
from tests.unit.test_swebench_snapshot_handoff import git, prepare, write_json
from tests.unit.test_swebench_snapshot_handoff import local_issue as local_issue
from tests.unit.test_swebench_snapshot_handoff import workspace as workspace
from tests.unit.test_swebench_solver import Scripted


def test_cross_action_loop_stops_before_charging_the_rest_of_the_budget(exercise):
    unchanged = edit("return 1", "return 1")
    steps = [READ, REPRODUCE] + [READ, unchanged, ("Plan", {"hypothesis": "still investigating"}), REPRODUCE] * 3
    result, runs, feedback = exercise(steps, ["passed"])
    assert result["termination"]["code"] == "LITE_NO_PROGRESS"
    assert result["model_turns"] < len(steps)
    assert len(runs) == 1
    assert result["progress"]["last_evidence_turn"] == 2
    assert "candidate_has_no_changes" in str(feedback)
    assert not result["candidate_ref"]


def test_repeated_read_after_edit_is_a_new_revision(exercise):
    steps = [READ, READ, edit("return 1", "return 2"), READ]
    result, _, _ = exercise(steps)
    assert result["termination"]["code"] == "TASK_AGENT_MODEL_BUDGET_EXHAUSTED"
    assert result["prediction"]["candidate_ref"] == result["progress"]["candidate_ref"]
    assert result["progress"]["last_evidence_turn"] == 4


def test_narrowing_a_read_and_planning_leave_room_for_a_real_edit(exercise):
    # 为什么要有它：观察到的短暂停顿之后有真实编辑；读取范围缩小一次不能提前终止调查。
    steps = [READ, ("Read", {"path": "counter.py", "line": 1, "lines": 2}),
             ("Plan", {"hypothesis": "isolate the expression"}),
             ("Read", {"path": "counter.py", "line": 2, "lines": 1}), READ,
             edit("return 1", "return 2")]
    result, _, _ = exercise(steps)
    assert result["progress"]["last_evidence_turn"] == 6
    assert result["progress"]["redirects"] == 1
    assert result["delivery"]["has_patch"]


def test_new_search_results_are_not_a_cross_action_loop(exercise):
    steps = [("Search", {"query": "count"}), READ, ("Search", {"query": "return"}),
             ("Read", {"path": "extra counts.py"}), REPRODUCE, READ]
    result, calls, _ = exercise(steps, ["failed"])
    assert result["model_turns"] == len(steps)
    assert result["progress"]["last_evidence_turn"] == 5 and len(calls) == 1
    assert result["progress"]["test_sha256"] is not None


def _example(workspace, local_issue):
    repo, issue = local_issue
    (repo / "counter.py").write_bytes(git(repo, "show", issue["base_commit"] + ":counter.py"))
    tests = repo / "testing"
    tests.mkdir()
    (tests / "conftest.py").write_text("import pytest\n@pytest.fixture\ndef saved_value():\n    return 1\n")
    (tests / "specs.py").write_text(
        "from counter import count\n\ndef test_public_count(saved_value):\n    assert count() == saved_value\n"
    )
    (tests / "test_other.py").write_text("def test_other():\n    assert True\n")
    git(repo, "add", "testing", "counter.py")
    git(repo, "commit", "-qm", "existing public test")
    issue["base_commit"] = git(repo, "rev-parse", "HEAD").decode().strip()
    root, contract = prepare(workspace, repo, issue)
    check = write_json(workspace / "check.json", {
        "instance_id": issue["instance_id"], "base_commit": issue["base_commit"],
        "image_id": "sha256:" + "0" * 64, "argv": ["-m", "pytest", "-q", "testing/test_other.py"],
    })
    return Namespace(snapshot=root, contract_ref=contract, prove_repair=True, public_check=check,
                     editable_files=write_json(workspace / "allowed.json", ["counter.py"]),
                     model="test", model_digest="0" * 64, wall_seconds=60, max_calls=6,
                     observation_bytes=65536, output=workspace / "result")


def test_discover_public_test_then_reuse_its_fixture_and_runtime(local_issue, workspace, monkeypatch):
    args = _example(workspace, local_issue)
    returned, paths = [], []

    class Capture(Scripted):
        def complete_turn(self, request):
            returned.extend(row.output for row in request.tool_results)
            return super().complete_turn(request)

    def execute(**kw):
        paths.append(kw.get("test_path"))
        kw["log"].write_text("controlled")
        return {"status": "completed", "exit_code": 0, "assertion": "passed", "public_output_tail": "ok"}

    monkeypatch.setattr("src.mod_agent.swebench_solver.run_public_check", execute)
    client = Capture([("Search", {"query": "count"}), ("Read", {}),
                      ("Run", {"test": "from counter import count\ndef test_behavior(saved_value):\n    assert count() == 2"}),
                      READ])
    solve_snapshot(args, client=client)
    assert returned[0]["value"]["test_suggestions"][0]["path"] == "testing/specs.py"
    opened = returned[1]["value"]
    assert opened["path"] == "testing/specs.py" and "assert count()" in opened["text"]
    assert "testing/conftest.py" in str(opened) and "saved_value" in str(opened)
    assert "from counter import count" in opened["imports"]
    assert paths == ["testing/specs.py"]


def test_no_progress_keeps_last_real_candidate_and_check_identity(exercise, workspace):
    from src.mod_agent.swebench_review import review_outcome

    unchanged = edit("return 3", "return 3")
    steps = [REPRODUCE, READ, edit("return 1", "return 3")] + [READ, unchanged, ("Check", {})] * 4
    result, _, _ = exercise(steps, ["failed", "failed"])
    assert result["termination"]["code"] == "LITE_NO_PROGRESS"
    review = review_outcome(workspace / "evidence/outcome.json")
    assert review["task_status"] == "needs_revision"
    assert review["progress"]["candidate_ref"] == result["prediction"]["candidate_ref"]
    assert review["progress"]["remaining_calls"] > 0
    assert review["progress"]["remaining_public_runs"] == 4
    (workspace / "evidence/events.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="progress evidence"):
        review_outcome(workspace / "evidence/outcome.json")


def test_deleting_the_runner_cannot_hide_a_mismatched_test_path(exercise, workspace):
    from src.mod_agent.swebench_review import review_outcome

    result, _, _ = exercise([REPRODUCE, READ, edit("return 1", "return 2"), ("Finish", {})],
                            ["failed", "passed"])
    for row in result["verification_history"]:
        if row["event"] == "reproduction":
            row.pop("runner")
            row["test_path"] = "testing/other.py"
    path = write_json(workspace / "evidence/outcome.json", result)
    with pytest.raises(ValueError, match="test context"):
        review_outcome(path)


def test_named_example_can_be_checked_only_after_read_and_never_counts_as_proof(local_issue, workspace, monkeypatch):
    args = _example(workspace, local_issue)
    calls = []

    def execute(**kw):
        calls.append(kw["example"])
        kw["log"].write_text("sample passed")
        return {"status": "completed", "exit_code": 0, "public_output_tail": "1 passed"}

    monkeypatch.setattr("src.mod_agent.swebench_solver.run_public_check", execute)
    named = ("Run", {"test": "test_public_count"})
    result = solve_snapshot(args, client=Scripted([named, ("Read", {}), named, named, READ, ("Finish", {})]))
    assert calls == [("testing/specs.py", "test_public_count")]
    assert result["public_executions"] == 1 and not result["explicit_finish"]
    assert result["delivery"]["behavior_check"] == result["delivery"]["public_check"] == "not_run"


def test_ignore_sibling_class_fixture_in_favor_of_visible_one():
    from src.mod_agent.knowledge.snapshot_bm25 import related_tests

    files = {
        "tests/conftest.py": "@fixture\ndef base_value(): return 7",
        "tests/test_examples.py": """
class TestOther:
    @fixture
    def base_value(self): return 42
class TestWidget:
    def test_widget(self, base_value): assert widget() == base_value
""",
    }
    [row] = related_tests(files, "widget")
    assert row["fixtures"] == [{"name": "base_value", "path": "tests/conftest.py", "line": 2}]


def test_out_of_range_read_reports_limits_on_the_requested_file(exercise):
    _, _, seen = exercise([("Read", {"path": "counter.py", "line": 997}), READ])
    assert "counter.py" in str(seen[0]["argument_errors"]) and "2 lines" in str(seen[0]["argument_errors"])
