"""Cost projection contracts over verified facts, with no model or SDK execution.

为什么要有它：已知验收用量应可复算，缺证、重复回执和不同计时范围不能伪装成完整成本。
"""

import hashlib
from copy import deepcopy

import pytest

from src.mod_agent.evaluation.benchmark_outcome_ledger import project_native_outcome


def reference(name):
    return {"path": "/evidence/" + name, "sha256": hashlib.sha256(name.encode()).hexdigest()}


def inputs():
    return {
        "report": {
            "run_id": "run-one",
            "executions": [{"turns": [{
                "request_ref": reference("request"), "response_ref": reference("response"),
                "reservation_id": "reservation", "response_observed": True, "send_attempt_observed": True,
                "usage": {"input_tokens": 100, "output_tokens": 10, "cached_input_tokens": 60},
            }]}],
            "complete": True, "terminal": {"status": "blocked"}, "artifacts": [],
        },
        "native_facts": [{
            "ref": reference("native"),
            "value": {"run_id": "run-one", "request_id": "request-one", "candidate_ref": "candidate-one",
                "candidate_source_id": "source-one", "task_contract_ref": "contract-one",
                "budget_after": {"consumed": 1}},
        }],
        "context_facts": [],
    }


def metered_acceptance(name="verdict", *, passed=True, seconds=6.063, seconds_scope="native_check"):
    return {
        "ref": reference(name),
        "value": {
            "native_execution_ref": reference("native"), "candidate_ref": "candidate-one",
            "candidate_source_id": "source-one", "judge_ref": reference("judge"),
            "independent_acceptance_passed": passed, "preservation_suite_passed": True if passed else None,
            "tests_executed": passed, "model_calls": 0,
            **({"acceptance_failure_kind": "compilation_failed"} if not passed else {}),
            "independent_cost": {
                "receipt_ref": reference("native-check-receipt"), "report_ref": reference("native-check-report"),
                "sdk_runs": 1, "seconds": seconds, "seconds_scope": seconds_scope,
                "unknown_fields": (["seconds"] if seconds is None else [])
                    + (["seconds_scope"] if seconds_scope is None else []),
            },
        },
        "verification": {"status": "verified_independent_acceptance", "native_execution_ref": reference("native"),
            "candidate_source_id": "source-one", "judge_ref": reference("judge")},
    }


def evaluation_costs(source):
    return project_native_outcome(source)["costs"]["independent_evaluation"]


@pytest.mark.parametrize("passed", [True, False], ids=["accepted", "compilation_failed"])
def test_success_and_failed_compilation_both_retain_native_check_costs(passed):
    source = inputs()
    source["context_facts"] = [metered_acceptance(passed=passed)]
    before = deepcopy(source)
    outcome = project_native_outcome(source)
    costs = outcome["costs"]["independent_evaluation"]
    assert costs["sdk_runs"] == 1
    assert costs["sdk_runs_is_known_subtotal"] is True
    assert costs["unmetered_acceptance_records"] == 0
    assert costs["complete"] is False and costs["money"] is None
    observed = costs["observations"][0]
    assert observed["sdk_runs"] == 1
    assert observed["seconds"] == 6.063
    assert observed["seconds_scope"] == "native_check"
    assert observed["native_check_receipt_ref"] == reference("native-check-receipt")
    assert observed["report_ref"] == reference("native-check-report")
    assert observed["tests_executed"] is passed
    assert outcome["costs"]["task_runtime"]["total_tokens"] == 110
    assert outcome["interventions"]["human_active_seconds"] is None
    assert outcome["costs"]["platform_development"]["money"] is None
    assert source == before


def test_recheck_zero_is_not_substituted_for_the_original_sdk_cost():
    source = inputs()
    acceptance = metered_acceptance(passed=False)
    acceptance["value"].update(sdk_runs=0, seconds=0, recheck_effects={"sdk_runs": 0, "model_calls": 0})
    source["context_facts"] = [acceptance]
    costs = evaluation_costs(source)
    assert costs["sdk_runs"] == 1
    assert costs["observations"][0]["seconds"] == 6.063


@pytest.mark.parametrize("different_receipt", [False, True], ids=["same_receipt", "copied_receipt"])
def test_repeated_verdicts_for_one_native_report_do_not_double_count_sdk(different_receipt):
    source = inputs()
    first = metered_acceptance()
    repeated = deepcopy(first)
    repeated["ref"] = reference("rechecked-verdict")
    if different_receipt:
        repeated["value"]["independent_cost"]["receipt_ref"] = reference("copied-native-check-receipt")
    source["context_facts"] = [first, repeated, deepcopy(first)]
    costs = evaluation_costs(source)
    assert costs["sdk_runs"] == 1
    assert costs["unmetered_acceptance_records"] == 0
    assert costs["complete"] is False


def test_distinct_checks_are_counted_without_summing_different_timing_scopes():
    source = inputs()
    first = metered_acceptance(seconds=6.063, seconds_scope="native_check")
    second = metered_acceptance("second-verdict", seconds=12.5, seconds_scope="native_check_and_verdict")
    second["value"]["independent_cost"].update(
        report_ref=reference("second-report"), receipt_ref=reference("second-receipt"))
    source["context_facts"] = [first, second]
    costs = evaluation_costs(source)
    assert costs["sdk_runs"] == 2
    assert {(row["seconds_scope"], row["seconds"]) for row in costs["observations"]} == {
        ("native_check", 6.063), ("native_check_and_verdict", 12.5)}
    # A work-interval sum cannot be presented as one end-to-end or same-scope duration.
    # 为什么要有它：两个回执的起止点不同，直接相加会制造一个没有对应计时原件的总耗时。
    assert not isinstance(costs.get("seconds"), (int, float))
    assert not isinstance(costs.get("sdk_seconds"), (int, float))


@pytest.mark.parametrize("mismatch", ["unverified", "missing_verification", "native", "candidate", "judge", "unrelated_native"])
def test_unverified_or_mismatched_identity_cannot_contribute_sdk_cost(mismatch):
    source = inputs()
    acceptance = metered_acceptance()
    if mismatch == "unverified":
        acceptance["verification"]["status"] = "unconfirmed"
    elif mismatch == "missing_verification":
        acceptance.pop("verification")
    elif mismatch == "candidate":
        acceptance["verification"]["candidate_source_id"] = "other-source"
    elif mismatch == "judge":
        acceptance["verification"]["judge_ref"] = reference("other-judge")
    elif mismatch == "native":
        acceptance["verification"]["native_execution_ref"] = reference("other-native")
    else:
        acceptance["verification"]["native_execution_ref"] = reference("other-native")
        acceptance["value"]["native_execution_ref"] = reference("other-native")
    source["context_facts"] = [acceptance]
    assert evaluation_costs(source)["sdk_runs"] is None


@pytest.mark.parametrize("missing", ["absent_cost", "no_cost_reference", "no_report_reference"])
def test_verified_acceptance_without_bound_metering_stays_unmetered(missing):
    source = inputs()
    acceptance = metered_acceptance()
    if missing == "absent_cost":
        acceptance["value"].pop("independent_cost")
        acceptance["value"].update(sdk_runs=1, seconds=6.063)
    else:
        field = "receipt_ref" if missing == "no_cost_reference" else "report_ref"
        acceptance["value"]["independent_cost"][field].pop("sha256")
    source["context_facts"] = [acceptance]
    costs = evaluation_costs(source)
    assert costs["sdk_runs"] is None
    assert costs["unmetered_acceptance_records"] == 1
    assert costs["complete"] is False and costs["money"] is None


@pytest.mark.parametrize("amount", [None, True, -1, 1.5, "1", float("nan"), float("inf")])
def test_missing_or_invalid_sdk_counts_do_not_become_zero(amount):
    source = inputs()
    acceptance = metered_acceptance()
    acceptance["value"]["independent_cost"]["sdk_runs"] = amount
    source["context_facts"] = [acceptance]
    costs = evaluation_costs(source)
    assert costs["sdk_runs"] is None
    assert costs["unmetered_acceptance_records"] == 1


@pytest.mark.parametrize("seconds", [None, True, -1, "6.063", float("nan"), float("inf")])
def test_missing_or_invalid_duration_retains_count_without_inventing_seconds(seconds):
    source = inputs()
    source["context_facts"] = [metered_acceptance(seconds=seconds)]
    costs = evaluation_costs(source)
    assert costs["sdk_runs"] == 1
    observed = costs["observations"][0]
    assert observed["seconds"] is None
    assert "seconds" in observed["cost_unknown_fields"]


def test_legacy_unlabeled_interval_is_retained_without_inventing_its_scope():
    source = inputs()
    source["context_facts"] = [metered_acceptance(seconds_scope=None)]
    costs = evaluation_costs(source)
    observed = costs["observations"][0]
    assert costs["sdk_runs"] == 1
    assert observed["seconds"] == 6.063
    assert observed["seconds_scope"] is None
    assert "seconds_scope" in observed["cost_unknown_fields"]


@pytest.mark.parametrize("another_known_report", [False, True])
def test_conflicting_counts_for_one_native_report_remain_unknown(another_known_report):
    source = inputs()
    first = metered_acceptance()
    disputed = metered_acceptance("disputed-verdict")
    disputed["value"]["independent_cost"].update(sdk_runs=2, receipt_ref=reference("disputed-receipt"))
    source["context_facts"] = [first, disputed]
    if another_known_report:
        known = metered_acceptance("known-second-report")
        known["value"]["independent_cost"].update(
            report_ref=reference("known-second-report"), receipt_ref=reference("known-second-receipt"))
        source["context_facts"].append(known)
    costs = evaluation_costs(source)
    assert costs["sdk_runs"] == (1 if another_known_report else None)
    assert any("sdk" in reason and "conflict" in reason for reason in costs["unknown"])
    assert costs["complete"] is False
