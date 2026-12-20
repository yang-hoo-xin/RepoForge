"""Read bound native-check costs through the normal query; no model or real SDK.

为什么要有它：验收用量须能从原件读回，业务结果和不完整计量分别保留。
"""

import json
from pathlib import Path

import pytest

from scripts import dsh_run_request as bridge
from src.mod_agent.evaluation import strategy_repository_evaluator as owner
from src.mod_agent.evaluation.independent_check_costs import read_independent_check_cost
from src.observability.dashboard.services.run_evidence import EvidenceReader
from tests.unit.test_repository_independent_acceptance import (
    compilation_failure as compilation_failure,  # noqa: F401
)
from tests.unit.test_run_evidence_query import _save
from tests.unit.test_run_evidence_query import (
    independent_evidence as independent_evidence,  # noqa: F401
)
from tests.unit.test_run_evidence_query import (
    repository_evidence as repository_evidence,  # noqa: F401
)


@pytest.fixture
def metered_acceptance(independent_evidence):  # noqa: F811
    config, root, _kwargs, verdict_ref = independent_evidence
    verdict = json.loads(Path(verdict_ref["path"]).read_bytes())
    execution = json.loads(Path(verdict["execution_ref"]["path"]).read_bytes())
    native = execution["native_execution_ref"]
    receipt = {"schema_version": "repository_independent_native_check_receipt_v1",
        "native_execution_ref": native, "candidate_ref": execution["candidate_state"]["candidate_ref"],
        "candidate_source_id": verdict["candidate_source_id"], "evaluator_ref": verdict["evaluator_ref"],
        "execution_ref": verdict["execution_ref"], "report_ref": verdict["evaluator_result_ref"],
        "sdk_runs": 1, "sdk_runs_scope": "independent_backend_run_build_test_invocations",
        "model_calls": 0, "seconds": 6.5, "seconds_scope": "native_check_interval",
        "test_execution_status": "executed", "delivery_claim": False}
    receipt_ref = _save(root / "native-check-receipt.json", receipt)
    result = {"schema_version": "repository_independent_acceptance_result_v1", "status": "independent_verdict_verified",
        "native_execution_ref": native, "candidate_source_id": verdict["candidate_source_id"],
        "selected_judge_ref": verdict["evaluator_ref"], "verdict_ref": verdict_ref,
        "native_check_receipt_ref": receipt_ref, "sdk_runs": 999, "seconds": 999}
    result_ref = _save(root / "independent-result.json", result)
    terminal = json.loads((root / "run_result.json").read_bytes())
    terminal["independent_result_ref"] = result_ref
    terminal_ref = _save(root / "run_result.json", terminal)
    _save(root / "run_manifest.json", {"run_id": "one", "terminal_record": terminal_ref})
    return config, root, receipt, result


def query(config, tmp_path, capsys, extra=()):
    assert bridge.main(["--execution-config", str(config), "--inspect-run", "one", "--view", "evidence",
        "--evidence-root", str(tmp_path), "--evidence-root", str(Path(owner.__file__)), *extra]) == 0
    return json.loads(capsys.readouterr().out)


def refresh(root, receipt, result):
    result["native_check_receipt_ref"] = _save(root / "native-check-receipt.json", receipt)
    result_ref = _save(root / "independent-result.json", result)
    terminal = json.loads((root / "run_result.json").read_bytes())
    terminal["independent_result_ref"] = result_ref
    terminal_ref = _save(root / "run_result.json", terminal)
    _save(root / "run_manifest.json", {"run_id": "one", "terminal_record": terminal_ref})


def test_successful_acceptance_reads_original_cost_instead_of_copied_totals(metered_acceptance, tmp_path, capsys):
    config, _root, _receipt, _result = metered_acceptance
    report = query(config, tmp_path, capsys)
    costs = report["outcome"]["costs"]["independent_evaluation"]
    assert costs["sdk_runs"] == 1
    assert costs["sdk_runs_is_known_subtotal"] is True
    assert costs["unmetered_acceptance_records"] == 0
    observation = costs["observations"][0]
    assert observation["seconds"] == 6.5
    assert observation["seconds_scope"] == "native_check_interval"
    assert costs["complete"] is False and costs["money"] is None
    assert report["query_effects"] == {"model_calls": 0, "builds": 0, "tests": 0, "recoveries": 0, "writes": 0}


def test_external_unlinked_meter_record_cannot_change_run_costs(metered_acceptance, tmp_path, capsys):
    config, root, _receipt, _result = metered_acceptance
    terminal = json.loads((root / "run_result.json").read_bytes())
    external = terminal.pop("independent_result_ref")
    terminal_ref = _save(root / "run_result.json", terminal)
    _save(root / "run_manifest.json", {"run_id": "one", "terminal_record": terminal_ref})
    report = query(config, tmp_path, capsys, ["--evidence-context", external["path"]])
    assert report["outcome"]["result"]["independent_acceptance"][0]["independent_acceptance_passed"] is True
    costs = report["outcome"]["costs"]["independent_evaluation"]
    assert costs["sdk_runs"] is None
    assert costs["unmetered_acceptance_records"] == 1


@pytest.mark.parametrize("bad_hash", [{"invalid": True}, []])
def test_malformed_cost_pointer_never_interrupts_business_result(metered_acceptance, tmp_path, capsys, bad_hash):
    config, root, _receipt, _result = metered_acceptance
    terminal = json.loads((root / "run_result.json").read_bytes())
    terminal["independent_result_ref"]["sha256"] = bad_hash
    terminal_ref = _save(root / "run_result.json", terminal)
    _save(root / "run_manifest.json", {"run_id": "one", "terminal_record": terminal_ref})
    report = query(config, tmp_path, capsys)
    assert report["outcome"]["result"]["independent_acceptance"][0]["independent_acceptance_passed"] is True
    assert report["outcome"]["costs"]["independent_evaluation"]["sdk_runs"] is None


@pytest.mark.parametrize("mutation", ["native", "candidate", "judge", "report", "hash", "missing", "sdk_bool"])
def test_unbound_or_missing_cost_does_not_erase_acceptance_or_become_zero(
        metered_acceptance, tmp_path, capsys, mutation):
    config, root, receipt, result = metered_acceptance
    if mutation == "native":
        receipt["native_execution_ref"] = {"path": str(root / "other-native.json"), "sha256": "0" * 64}
    elif mutation == "candidate":
        receipt["candidate_source_id"] = "other-source"
    elif mutation == "judge":
        receipt["evaluator_ref"] = {"path": str(root / "other-judge.json"), "sha256": "0" * 64}
    elif mutation == "report":
        receipt["report_ref"] = {"path": str(root / "other-report.json"), "sha256": "0" * 64}
    elif mutation == "sdk_bool":
        receipt["sdk_runs"] = True
    refresh(root, receipt, result)
    if mutation == "hash":
        (root / "native-check-receipt.json").write_text("{}")
    elif mutation == "missing":
        (root / "native-check-receipt.json").unlink()
    report = query(config, tmp_path, capsys)
    assert report["outcome"]["result"]["independent_acceptance"][0]["independent_acceptance_passed"] is True
    costs = report["outcome"]["costs"]["independent_evaluation"]
    assert costs["sdk_runs"] is None
    assert costs["unmetered_acceptance_records"] == 1


@pytest.mark.parametrize("seconds", [None, -1, True, "6.5", float("nan"), float("inf")])
def test_invalid_or_missing_duration_keeps_known_count_and_unknown_time(
        metered_acceptance, tmp_path, capsys, seconds):
    config, root, receipt, result = metered_acceptance
    receipt["seconds"] = seconds
    refresh(root, receipt, result)
    costs = query(config, tmp_path, capsys)["outcome"]["costs"]["independent_evaluation"]
    assert costs["sdk_runs"] == 1
    assert costs["observations"][0]["seconds"] is None
    assert "seconds" in costs["observations"][0]["cost_unknown_fields"]


def test_legacy_compile_failure_cost_is_read_without_rewriting_originals(
        compilation_failure, tmp_path, capsys):  # noqa: F811
    from scripts import run_repository_independent_acceptance as acceptance

    references, verdict_owner = compilation_failure
    receipt = acceptance.checked(references["native_check_receipt_ref"])
    receipt["seconds"] = 6.063
    references["native_check_receipt_ref"] = _save(Path(references["native_check_receipt_ref"]["path"]), receipt)
    verdict = acceptance.compilation_failure_verdict(**references, owner=verdict_owner)
    export = acceptance.checked(verdict["execution_ref"])
    native_ref = export["native_execution_ref"]
    root = Path(native_ref["path"]).parents[2]
    terminal_ref = _save(root / "run_result.json", {"run_id": "one", "status": "blocked", "execution_ref": native_ref,
        "native_execution_ref": native_ref, "candidate_source_id": verdict["candidate_source_id"],
        "selected_judge_ref": verdict["evaluator_ref"], "independent_verdict_ref": _save(root / "verdict.json", verdict)})
    _save(root / "run_manifest.json", {"run_id": "one", "terminal_record": terminal_ref})
    config = _save(tmp_path / "query-config.json", {"arguments": ["--workspace-root", str(root.parent)]})
    before = {str(path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    report = query(config["path"], tmp_path, capsys)
    cost = report["outcome"]["costs"]["independent_evaluation"]
    assert cost["sdk_runs"] == 1
    assert cost["observations"][0]["seconds"] == 6.063
    assert cost["observations"][0]["seconds_scope"] is None
    assert "seconds_scope" in cost["observations"][0]["cost_unknown_fields"]
    accepted = report["outcome"]["result"]["independent_acceptance"][0]
    assert accepted["independent_acceptance_passed"] is False and accepted["tests_executed"] is False
    assert before == {str(path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}


@pytest.mark.parametrize("case", ["valid", "scope_denied", "changed", "malformed", "huge_seconds"])
def test_cost_reader_preserves_scoped_reads_and_optional_measurement_failure(tmp_path, case):
    """The business subject is a caller precondition; only receipt access is exercised here."""
    root = tmp_path / "run"
    root.mkdir()
    native = _save(root / "native.json", {})
    judge = _save(root / "judge.json", {})
    execution = _save(root / "export.json", {})
    report = _save(root / "report.json", {})
    verdict = {"execution_ref": execution, "evaluator_result_ref": report, "verdict_kind": "compilation_failed"}
    subject = {"native_execution_ref": native, "judge_ref": judge,
        "candidate_ref": "candidate", "candidate_source_id": "source"}
    receipt = {"schema_version": "repository_independent_native_check_receipt_v1",
        "native_execution_ref": native, "evaluator_ref": judge, "execution_ref": execution,
        "report_ref": report, "candidate_ref": "candidate", "candidate_source_id": "source",
        "sdk_runs": 1, "sdk_runs_scope": "independent_backend_run_build_test_invocations",
        "model_calls": 0, "delivery_claim": False, "seconds": 10**400 if case == "huge_seconds" else 2,
        "seconds_scope": "native_check_interval"}
    path = (tmp_path if case == "scope_denied" else root) / "receipt.json"
    reference = _save(path, receipt)
    verdict["native_check_receipt_ref"] = reference if case != "malformed" else {"path": [], "sha256": []}
    verdict_ref = _save(root / "verdict.json", verdict)
    if case == "changed":
        path.write_text("{}")
    reader = EvidenceReader(root)
    cost, issues = read_independent_check_cost(verdict=verdict, verdict_ref=verdict_ref,
        authoritative_contexts=[], subject=subject, read_reference=lambda ref: reader.reference(ref, root / "verdict.json"))
    if case in {"valid", "huge_seconds"}:
        assert cost["sdk_runs"] == 1 and issues == []
        assert cost["seconds"] == (None if case == "huge_seconds" else 2)
    else:
        assert cost is None and issues
