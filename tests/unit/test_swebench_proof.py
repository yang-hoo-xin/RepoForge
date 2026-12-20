"""Counterexamples to treating a passing public command as a demonstrated repair."""

import json
from argparse import Namespace

import pytest

from src.mod_agent import swebench_solver
from src.mod_agent.swebench_proof import MARKER, behavior_state, observe, validate_test
from src.mod_agent.swebench_review import review_outcome
from tests.unit.test_swebench_snapshot_handoff import local_issue as local_issue
from tests.unit.test_swebench_snapshot_handoff import prepare, write_json
from tests.unit.test_swebench_snapshot_handoff import workspace as workspace
from tests.unit.test_swebench_solver import Scripted

READ = ("Read", {"path": "counter.py"})
RUN = ("Run", {})
FINISH = ("Finish", {})
TEST = "from counter import count\nassert count() == 2"
REPRODUCE = ("Run", {"test": TEST})


def edit(before, after):
    return ("Edit", {"path": "counter.py", "before": before, "after": after})


@pytest.fixture
def exercise(local_issue, workspace, monkeypatch):
    repo, issue = local_issue
    root, contract = prepare(workspace, repo, issue)
    config = write_json(workspace / "public.json", {
        "instance_id": issue["instance_id"], "base_commit": issue["base_commit"],
        "image_id": "sha256:" + "1" * 64, "argv": ["-V"],
    })

    def run(actions, probes=(), public_exit=0):
        calls, observations = [], []
        replies = iter(probes)

        def execute(*, source_root, check, log, deadline, reproduction=None):
            calls.append((reproduction, (source_root / "counter.py").read_text()))
            log.write_text("controlled observation", encoding="utf-8")
            if reproduction is not None:
                result = next(replies)
                facts = {"assertion": result, "reached": ["2:0"],
                         "failed_at": "2:0" if result == "failed" else None,
                         "project_files": ["counter.py"], "test_sha256": validate_test(reproduction)}
                log.write_text(MARKER + json.dumps(facts), encoding="utf-8")
                return {"status": "completed", "exit_code": 1 if result == "failed" else 0,
                        "assertion": result, "public_output_tail": "sample", "reached": ["2:0"],
                        "failed_at": "2:0" if result == "failed" else None}
            return {"status": "completed", "exit_code": public_exit, "public_output_tail": "regression"}

        class Capture(Scripted):
            def complete_turn(self, request):
                observations.extend(r.output for r in request.tool_results)
                return super().complete_turn(request)

        monkeypatch.setattr(swebench_solver, "run_public_check", execute)
        args = Namespace(snapshot=root, contract_ref=contract, public_check=config, prove_repair=True,
                         editable_files=write_json(workspace / "scope.json", ["counter.py"]),
                         model="fixture", model_digest="0" * 64, max_calls=len(actions), wall_seconds=60,
                         observation_bytes=65536, output=workspace / "evidence")
        result = swebench_solver.solve_snapshot(args, client=Capture(actions))
        return result, calls, observations
    return run


@pytest.mark.parametrize("new", [
    "return 1  # fixed",
    "return 1\n\ndef count():\n    return 2\n\ndef count():\n    return 1",
    "return 3",
])
def test_green_unrelated_suite_cannot_prove_a_repair(exercise, new):
    result, _, _ = exercise([READ, edit("return 1", new), RUN, FINISH])
    assert result["prediction"] and not result["explicit_finish"]
    assert not result["delivery"]["ready_for_review"]


def test_one_frozen_test_drives_a_second_edit_and_regression(exercise):
    result, calls, seen = exercise(
        [REPRODUCE, READ, edit("return 1", "return 3"), edit("return 3", "return 2"), FINISH],
        ["failed", "failed", "passed"],
    )
    assert result["explicit_finish"] and result["delivery"]["ready_for_review"]
    assert [test for test, _ in calls] == [TEST, TEST, TEST, None]
    assert [text[-1] for _, text in calls] == ["1", "3", "2", "2"]
    assert result["delivery"]["behavior_check"] == "passed"
    assert result["delivery"]["independent"] == "not_evaluated"
    assert result["public_executions"] == 4
    assert any("failed" in str(row.get("value", {})) for row in seen)


@pytest.mark.parametrize("artifact", ["test", "log", "event"])
def test_review_rechecks_actual_assertion_identity_and_rejects_drift(exercise, workspace, artifact):
    result, _, _ = exercise([REPRODUCE, READ, edit("return 1", "return 2"), FINISH], ["failed", "passed"])
    folder = workspace / "evidence"
    path = folder / "outcome.json"
    assert review_outcome(path)["task_status"] == "awaiting_independent_check"
    if artifact == "test":
        (folder / f"test-{validate_test(TEST)}.txt").write_text(TEST + "\n", encoding="utf-8")
    elif artifact == "log":
        (folder / "public-2.log").write_text("changed", encoding="utf-8")
    else:
        result["verification_history"][0]["failed_at"] = "3:0"
        write_json(path, result)
    with pytest.raises(ValueError):
        review_outcome(path)


@pytest.mark.parametrize("old,new,code", [
    ("return 1", "return 1  # edited", "no_executable_change"),
    ("def count():", "def count():\n    return 2\n\ndef count():", "shadowed_definition"),
])
def test_no_effect_feedback_points_to_the_code_a_revision_can_edit(exercise, old, new, code):
    out, _, seen = exercise([REPRODUCE, READ, edit(old, new), FINISH], ["failed", "failed"])
    assert not out["explicit_finish"]
    returned = seen[-1]["value"]
    assert returned["effects"][0]["code"] == code
    assert "return 1" in returned["current_source"]["text"]
    assert "Edit" in returned["next_step"]


@pytest.mark.parametrize("result", ["passed", "error", "no_project_code"])
def test_baseline_must_fail_at_the_behavior_assertion(exercise, result):
    out, calls, seen = exercise([REPRODUCE, READ, edit("return 1", "return 2"), FINISH], [result])
    assert len(calls) == 1 and not out["explicit_finish"]
    assert out["delivery"]["behavior_check"] != "passed"
    expected = {"passed": "already passes", "error": "invoke", "no_project_code": "public API"}
    assert expected[result] in seen[0]["value"]["message"]


def test_candidate_edited_after_success_must_replay_same_assertion(exercise):
    out, calls, _ = exercise(
        [REPRODUCE, READ, edit("return 1", "return 2"), READ, edit("return 2", "return 3"), FINISH],
        ["failed", "passed", "failed"],
    )
    assert [test for test, _ in calls] == [TEST, TEST, None, TEST]
    assert out["delivery"]["behavior_check"] == "failed"
    assert out["delivery"]["public_check"] == "not_run"
    assert not out["explicit_finish"]


def test_frozen_test_cannot_be_replaced_with_an_easier_one(exercise):
    easier = ("Run", {"test": "from counter import count\nassert count() > 0"})
    out, calls, seen = exercise(
        [REPRODUCE, READ, edit("return 1", "return 3"), easier, FINISH], ["failed", "failed"]
    )
    assert len(calls) == 2 and not out["explicit_finish"]
    assert any(r.get("value", {}).get("status") == "test_locked" for r in seen)


def test_malformed_probe_can_be_corrected_without_a_container_call(exercise):
    out, calls, seen = exercise(
        [("Run", {"test": None}), REPRODUCE, READ, edit("return 1", "return 2"), FINISH],
        ["failed", "passed"],
    )
    assert out["explicit_finish"] and len(calls) == 3
    assert seen[0]["status"] == "not_ready" and seen[0]["executed"] is False


def test_review_cannot_drop_a_registered_proof_requirement(exercise, workspace):
    from src.mod_agent.swebench_review import review_outcome

    outcome, _, _ = exercise([READ, edit("return 1", "return 2"), FINISH])
    outcome["delivery"].pop("behavior_check")
    path = write_json(workspace / "evidence" / "outcome.json", outcome)
    with pytest.raises(ValueError, match="behavior"):
        review_outcome(path)


def test_public_regression_required_after_a_discriminating_check(exercise):
    out, _, _ = exercise([READ, edit("return 1", "return 2"), REPRODUCE, FINISH], ["failed", "passed"], 1)
    assert out["delivery"]["public_check"] == "failed"
    assert out["delivery"]["behavior_check"] == "passed"
    assert not out["explicit_finish"]


def test_last_execution_cannot_pay_for_both_candidate_and_regression(exercise):
    different = [("Run", {"test": TEST + f"  # attempt {index}"}) for index in range(5)]
    out, calls, _ = exercise(
        different + [READ, edit("return 1", "return 2"), RUN, FINISH],
        ["error"] * 4 + ["failed", "passed"],
    )
    assert out["public_executions"] == len(calls) == 6
    assert not out["explicit_finish"] and not out["delivery"]["ready_for_review"]
    assert out["prediction"]


@pytest.mark.parametrize("status,exit_code", [("completed", 0), ("completed", 1), ("timeout", None)])
def test_process_result_alone_is_not_an_assertion(status, exit_code):
    receipt = {"status": status, "exit_code": exit_code, "public_output_tail": "plain log"}
    assert observe(receipt, TEST)["assertion"] == "error"
    receipt["public_output_tail"] = MARKER + json.dumps({
        "test_sha256": validate_test(TEST + "\n"), "assertion": "failed", "project_files": ["counter.py"],
    })
    assert observe(receipt, TEST)["assertion"] == "error"


@pytest.mark.parametrize("field", ["image_id", "test_sha256"])
def test_different_environment_or_test_never_proves_a_fix(field):
    original = dict(event="reproduction", revision="base", assertion="failed", exit_code=1,
                    status="completed", test_sha256="t", image_id="i", reached=["2:0"], failed_at="2:0")
    candidate = dict(original, revision="new", assertion="passed", exit_code=0, failed_at=None)
    assert behavior_state([original, candidate], "base", "new") == "passed"
    assert behavior_state([original, candidate], "base", "later") == "reproduced"
    with pytest.raises(ValueError):
        behavior_state([original, {**candidate, field: "other"}], "base", "new")


@pytest.mark.parametrize("suffix", ["print('done')", "resource = None", "assert count() > 0\nprint('ok')"])
def test_full_script_identity_includes_trailing_statements(suffix):
    import hashlib

    script = TEST + "\n" + suffix
    assert validate_test(script) == hashlib.sha256(script.encode()).hexdigest()


def test_different_branch_cannot_skip_the_original_failed_assertion():
    baseline = dict(event="reproduction", revision="base", assertion="failed", exit_code=1,
                    status="completed", test_sha256="test", image_id="image", failed_at="4:4", reached=["4:4"])
    other = dict(baseline, revision="new", assertion="passed", exit_code=0, reached=["7:0"], failed_at=None)
    assert behavior_state([baseline, other], "base", "new") != "passed"
    assert behavior_state([baseline, {**other, "reached": ["4:4", "7:0"]}], "base", "new") == "passed"


def test_unreached_assertion_is_not_a_pass():
    facts = {"test_sha256": validate_test(TEST), "project_files": ["counter.py"],
             "assertion": "passed", "reached": []}
    receipt = {"status": "completed", "exit_code": 0, "public_output_tail": MARKER + json.dumps(facts)}
    assert observe(receipt, TEST)["assertion"] == "error"


def test_repeating_non_reproducing_script_does_not_spend_the_same_budget_twice(exercise):
    out, calls, seen = exercise([REPRODUCE, REPRODUCE, READ], ["passed"])
    assert len(calls) == out["public_executions"] == 1
    assert seen[-1]["value"]["status"] == "unchanged_test"
    assert not out["explicit_finish"]
