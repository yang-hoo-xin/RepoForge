"""Read-only review of a local solve and a separately selected SWE-bench grade."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.mod_agent.swebench_review import review_outcome

CASE = "example__counter-123"
BASE = "a" * 40
CANDIDATE = "v2/candidate/" + "b" * 64 + ".json"
CONTRACT = "v2/contract/" + "c" * 64 + ".json"


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = value if isinstance(value, bytes) else json.dumps(value).encode()
    path.write_bytes(raw)
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}


def _read(path):
    return json.loads(path.read_bytes())


def _grade(root, *, passed=True, qualified=True, tested=True):
    solver = root / "solve"
    folder = root / "slot"
    run = folder / "logs/run_evaluation/slot/repoforge" / CASE
    instance = dict(instance_id=CASE, repo="example/counter", base_commit=BASE, split="test")
    registration = _save(solver / "registration.json", dict(instance=instance, contract_ref=CONTRACT, model="local"))
    patch = "diff --git a/counter.py b/counter.py\n"
    pred = _save(solver / "prediction.jsonl", dict(
        instance_id=CASE, model_name_or_path="RepoForge/local", model_patch=patch,
    ))
    prediction = dict(**instance, candidate_ref=CANDIDATE, contract_ref=CONTRACT,
                      sha256=pred["sha256"], output=pred["path"])
    delivery = dict(candidate_ref=CANDIDATE, has_patch=True, syntax="passed",
                    public_check="passed", ready_for_review=True, explicit_finish=True,
                    independent="not_evaluated")
    outcome = _save(solver / "outcome.json", dict(
        instance_id=CASE, solver_status="completed", explicit_finish=True,
        candidate_ref=CANDIDATE, prediction=prediction, delivery=delivery, official_verdict=None,
    ))
    summary = _save(folder / "repoforge.slot.json", dict(
        submitted_ids=[CASE], completed_ids=[CASE], resolved_ids=[CASE] if passed else [],
        unresolved_ids=[] if passed else [CASE], error_ids=[], infra_failure_ids=[],
    ))
    fields = dict(patch_successfully_applied=tested, resolved=passed, infra_failure=False,
                  patch_is_None=False, patch_exists=True)
    detail = dict(fields)
    statuses = {}
    if tested:
        statuses = {
            "FAIL_TO_PASS": {"success": ["target"] if passed else [], "failure": [] if passed else ["target"]},
            "PASS_TO_PASS": {"success": ["preserve"], "failure": []},
        }
        detail["tests_status"] = statuses
    report = _save(run / "report.json", {CASE: detail})
    checks = {group: {name: len(items) for name, items in row.items()} for group, row in statuses.items()}
    wire = _save(run / "patch.diff", patch.encode())
    script = _save(run / "eval.sh", b"private fixture marker")
    shared = dict(base_commit=BASE, harness="swebench 5.0.2", image_id="sha256:" + "d"*64,
                  dataset_sha256="e"*64, patch_sha256=wire["sha256"],
                  official_summary=summary, official_instance=report)
    verdict = "resolved" if passed else "unresolved"
    disposition = verdict if tested else "unconfirmed"
    receipt = _save(folder / "receipt.json", dict(
        **shared, case=CASE, arm="repoforge", run_id="slot", disposition=disposition,
        prediction_ref=pred, official_fields=fields, checks=checks,
        transferred=[dict(**wire, dst="/tmp/patch.diff"), dict(**script, dst="/eval.sh")],
        test_output=_save(run / "test_output.txt", b"private test output"),
    ))
    _save(folder / "binding.json", dict(
        **shared, instance_id=CASE, registration=registration, candidate_ref=CANDIDATE,
        contract_ref=CONTRACT, receipt=receipt, outcome=outcome, prediction=pred,
        prediction_sha256=pred["sha256"], official_resolution=verdict, controls_qualified=qualified,
        solver_status="completed", explicit_finish=True, harness_disposition=disposition,
        target=checks.get("FAIL_TO_PASS"), preservation=checks.get("PASS_TO_PASS"),
        business_decision=(verdict if tested else "unconfirmed") if qualified else "unconfirmed_control_mismatch",
    ))
    return Path(outcome["path"]), Path(receipt["path"])


@pytest.mark.parametrize("passed,qualified,tested,expected", [
    (True, True, True, "passed"),
    (False, True, True, "failed"),
    (False, True, False, "unconfirmed"),
    (True, False, True, "unconfirmed"),
])
def test_only_matching_behavior_evidence_changes_independent_state(tmp_path, passed, qualified, tested, expected):
    outcome, receipt = _grade(tmp_path, passed=passed, qualified=qualified, tested=tested)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    ungraded = review_outcome(outcome, None)
    assert ungraded["delivery"]["independent"] == "not_evaluated"
    assert ungraded["task_status"] == "awaiting_independent_check"
    view = review_outcome(outcome, receipt)
    assert view["task_status"] == {"passed": "verified", "failed": "needs_revision",
                                   "unconfirmed": "independent_unconfirmed"}[expected]
    assert view["delivery"]["independent"] == expected
    assert view["delivery"]["public_check"] == "passed"
    assert view["official_verdict"] == ("resolved" if passed else "unresolved")
    assert "private" not in json.dumps(view)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("artifact", [
    "solve/outcome.json", "solve/registration.json", "solve/prediction.jsonl", "slot/receipt.json",
    "slot/repoforge.slot.json", f"slot/logs/run_evaluation/slot/repoforge/{CASE}/report.json",
    f"slot/logs/run_evaluation/slot/repoforge/{CASE}/patch.diff",
])
def test_replaced_evidence_is_rejected(tmp_path, artifact):
    outcome, receipt = _grade(tmp_path)
    target = tmp_path / artifact
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(ValueError):
        review_outcome(outcome, receipt)


@pytest.mark.parametrize("key,value", [
    ("candidate_ref", "v2/candidate/" + "9"*64 + ".json"),
    ("instance_id", "example__counter-124"),
    ("base_commit", "f"*40),
    ("contract_ref", "other"),
    ("prediction_sha256", "0"*64),
    ("official_resolution", "unresolved"),
])
def test_crossed_judge_binding_cannot_upgrade_solver(tmp_path, key, value):
    outcome, receipt = _grade(tmp_path)
    path = receipt.with_name("binding.json")
    _save(path, {**_read(path), key: value})
    with pytest.raises(ValueError):
        review_outcome(outcome, receipt)


def test_legacy_outcome_and_unsupported_receipt_do_not_imply_success(tmp_path):
    outcome, receipt = _grade(tmp_path)
    receipt.with_name("binding.json").unlink()
    _save(receipt, {"resolved": True})
    with pytest.raises(ValueError):
        review_outcome(outcome, receipt)
    old = _read(outcome)
    old.pop("delivery")
    _save(outcome, old)
    delivery = review_outcome(outcome, None)["delivery"]
    assert delivery["syntax"] == delivery["public_check"] == "unknown"
    assert delivery["independent"] != "passed"


def test_missing_target_and_preservation_results_cannot_prove_a_positive_verdict(tmp_path):
    outcome, receipt = _grade(tmp_path, tested=False)
    with pytest.raises(ValueError):
        review_outcome(outcome, receipt)


def test_cannot_relabel_an_unqualified_judge_as_qualified(tmp_path):
    outcome, receipt = _grade(tmp_path, qualified=False)
    binding = receipt.with_name("binding.json")
    _save(binding, {**_read(binding), "controls_qualified": True})
    with pytest.raises(ValueError):
        review_outcome(outcome, receipt)


def test_reject_sibling_run_even_if_the_patch_is_identical(tmp_path):
    outcome, _ = _grade(tmp_path / "a")
    _, receipt = _grade(tmp_path / "b")
    with pytest.raises(ValueError):
        review_outcome(outcome, receipt)


def test_review_without_grade_rejects_a_solver_claiming_independent_success(tmp_path):
    outcome, _ = _grade(tmp_path)
    result = _read(outcome)
    result["delivery"]["independent"] = "passed"
    _save(outcome, result)
    with pytest.raises(ValueError):
        review_outcome(outcome, None)


def test_review_cli_only_reads_the_requested_slot(tmp_path):
    outcome, receipt = _grade(tmp_path)
    command = [sys.executable, "-B", "-m", "src.mod_agent.cli", "swebench-lite", "review", "--outcome", str(outcome)]
    for arguments, state in [([], "not_evaluated"), (["--receipt", str(receipt)], "passed")]:
        result = subprocess.run(command + arguments, capture_output=True, timeout=20, check=True)
        assert json.loads(result.stdout)["delivery"]["independent"] == state
    _save(receipt, {"resolved": True})
    blocked = subprocess.run(command + ["--receipt", str(receipt)], capture_output=True, timeout=20)
    assert blocked.returncode == 2 and not blocked.stdout
    assert json.loads(blocked.stderr)["status"] == "failed"
