"""Regression sequences reduced from the four recorded Lite runs. No hidden tests or model."""
from argparse import Namespace

import pytest

from src.mod_agent import swebench_solver
from src.mod_agent.task_agent_loop import TaskCandidateReadinessError
from src.mod_agent.task_completion import RepairProgress
from tests.unit.test_swebench_snapshot_handoff import local_issue as local_issue
from tests.unit.test_swebench_snapshot_handoff import prepare, write_json
from tests.unit.test_swebench_snapshot_handoff import workspace as workspace
from tests.unit.test_swebench_solver import Scripted

READ = ("Read", {"path": "counter.py"})
RUN = ("Run", {})
CHECK = ("Check", {})
FINISH = ("Finish", {})


def edit(old, new):
    return ("Edit", {"path": "counter.py", "before": old, "after": new})


PATCH = edit("return 1", "return 2")


@pytest.fixture
def solve(local_issue, workspace, monkeypatch):
    repo, issue = local_issue
    snapshot, contract = prepare(workspace, repo, issue)
    scope = write_json(workspace / "edits.json", ["counter.py"])
    config = write_json(workspace / "public.json", {
        "instance_id": issue["instance_id"], "base_commit": issue["base_commit"],
        "image_id": "sha256:" + "0" * 64, "argv": ["-V"],
    })

    def run(steps, checks=(), *, public=True):
        calls = []
        replies = iter(checks)
        observed = []

        def public_check(**kwargs):
            calls.append((kwargs["source_root"] / "counter.py").read_text())
            result = next(replies)
            return {"status": result if isinstance(result, str) else "completed",
                    "exit_code": result if type(result) is int else None,
                    "public_output_tail": "public output"}

        class Capture(Scripted):
            def complete_turn(self, req):
                observed.extend(t.output for t in req.tool_results)
                return super().complete_turn(req)

        monkeypatch.setattr(swebench_solver, "run_public_check", public_check)
        args = Namespace(snapshot=snapshot, contract_ref=contract, editable_files=scope,
                         public_check=config if public else None, model="fixture", model_digest="0" * 64,
                         max_calls=len(steps), wall_seconds=60, observation_bytes=65536,
                         output=workspace / "evidence")
        result = swebench_solver.solve_snapshot(args, client=Capture(steps))
        return result, observed, calls

    return run


@pytest.mark.parametrize("checks", [[], [1], ["timeout"], ["unavailable"]])
def test_finish_cannot_claim_an_unchecked_or_failed_candidate(solve, checks):
    result, _, _ = solve([READ, PATCH, CHECK, *([RUN] if checks else []), FINISH], checks)
    assert not result["explicit_finish"]
    assert not result["delivery"]["ready_for_review"]
    assert result["prediction"] and result["official_verdict"] is None


def test_public_pass_is_not_independent_success_or_automatic_finish(solve):
    # Requests #2317 had a passing public check but no explicit handoff.
    result, _, _ = solve([READ, PATCH, RUN], [0])
    assert not result["explicit_finish"]
    assert result["delivery"]["public_check"] == "passed"
    assert result["delivery"]["independent"] == "not_evaluated"
    assert result["official_verdict"] is None


def test_passing_old_revision_cannot_qualify_a_new_edit(solve):
    result, _, _ = solve([READ, PATCH, RUN, READ, edit("return 2", "return 3"), FINISH], [0])
    assert not result["explicit_finish"]
    assert result["delivery"]["public_check"] == "not_run"


def test_syntax_error_feedback_is_an_editable_current_window(solve):
    # pytest #5221 saw a line number, then its next edit lacked a current source view.
    bad = edit("return 1", "return 2)")
    result, observed, calls = solve([READ, bad, CHECK, edit("return 2)", "return 2"), RUN, FINISH], [0])
    assert calls and calls[0].endswith("return 2")
    assert result["explicit_finish"] and result["delivery"]["ready_for_review"]
    assert any("return 2)" in str(row.get("value", {}).get("errors", [])) for row in observed)
    assert result["delivery"]["independent"] == "not_evaluated"


def test_human_requested_revision_has_recoverable_feedback():
    error = TaskCandidateReadinessError(("human_review_requires_revised_candidate",))
    assert error.argument_errors == ("human_review_requires_revised_candidate",)


def test_failed_run_requires_revision_and_new_public_result(solve):
    steps = [READ, PATCH, RUN, FINISH, READ, edit("return 2", "return 3"), RUN, FINISH]
    result, observed, calls = solve(steps, [1, 0])
    assert len(calls) == 2 and calls[0] != calls[1]
    assert result["model_turns"] == len(steps)
    assert result["delivery"]["ready_for_review"] and result["explicit_finish"]
    assert any("revise" in row.get("message", "") for row in observed)


def test_baseline_pass_does_not_qualify_a_patch(solve):
    result, _, _ = solve([RUN, READ, PATCH, FINISH], [0])
    assert not result["explicit_finish"]
    assert result["delivery"]["public_check"] == "not_run"


def test_reverting_to_the_baseline_cannot_be_submitted(solve):
    result, _, _ = solve([READ, PATCH, READ, edit("return 2", "return 1"), FINISH], public=False)
    assert not result["explicit_finish"] and not result["delivery"]["has_patch"]
    assert "prediction" not in result


def test_finish_with_no_edit_returns_the_current_action(solve):
    result, observed, _ = solve([FINISH, READ, PATCH, RUN, FINISH], [0])
    assert observed[0]["status"] == "not_ready"
    assert "Edit" in observed[0]["message"]
    assert result["explicit_finish"]


def test_check_only_snapshot_does_not_claim_a_public_test(solve):
    result, _, _ = solve([READ, PATCH, FINISH], public=False)
    assert result["explicit_finish"]
    assert result["delivery"]["public_check"] == "not_configured"
    assert not result["delivery"]["ready_for_review"]


def test_invalid_search_cursor_is_correctable_before_dispatch(solve):
    # Requests #2317 used a textual placeholder instead of a returned cursor.
    wrong = ("Search", {"query": "count", "cursor": "none"})
    result, observed, _ = solve([wrong, ("Search", {"query": "count"}), READ, PATCH, RUN, FINISH], [0])
    assert result["explicit_finish"]
    assert observed[0]["status"] == "rejected_not_executed" and observed[0]["read_cost"] == 0
    assert "next_cursor" in str(observed[0]["argument_errors"])
    assert result["read_units"] == 2


def test_edit_correction_names_the_tool_in_this_menu(solve):
    result, observed, _ = solve([PATCH, READ, PATCH, RUN, FINISH], [0])
    assert result["explicit_finish"]
    assert "Edit schema" in observed[0]["message"] and "candidate_submit" not in observed[0]["message"]


def test_exhausted_public_budget_cannot_recommend_another_run(solve):
    steps = [RUN] * 6 + [READ, PATCH, RUN, FINISH, READ]
    result, observed, calls = solve(steps, [0] * 6)
    assert len(calls) == 6 and not result["explicit_finish"]
    assert result["prediction"] and not result["delivery"]["ready_for_review"]
    refusal = next(row["value"] for row in observed if row.get("value", {}).get("status") == "limit")
    assert "exhausted" in refusal["next_step"] and "Call Run" not in refusal["next_step"]
    assert "exhausted" in observed[-1]["message"]


def test_stale_or_ambiguous_receipts_cannot_certify_a_revision():
    current = RepairProgress.initial(public=True).edited("v2", has_patch=True, errors=False)
    with pytest.raises(ValueError):
        current.checked("v1", {"status": "completed", "exit_code": 0})
    with pytest.raises(ValueError):
        current.checked("v2", {"status": "completed", "exit_code": False})
    with pytest.raises(ValueError):
        current.delivery(explicit_finish=True)
