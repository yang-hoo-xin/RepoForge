"""Evidence-bound progress admission for competitive-4b-pilot-v1."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .benchmark_outcome_ledger import validate_outcome_ledger
from .competitive_4b_contract import (
    EVALUATION_VERSION,
    P0_CHECKS,
    PilotContractError,
    fail,
    read_json_reference,
    require_exact_keys,
    require_mapping,
    selected_execution_config_reference,
    selected_formal_tasks,
    validate_protocol,
    validate_task_pool,
    verify_material_references,
)

PROGRESS_SCHEMA = "competitive-4b-pilot-progress.v1"
_PROGRESS_KEYS = {
    "schema",
    "evaluation_version",
    "outcome_ledger_ref",
    "p0_receipt_refs",
    "execution_state_ref",
    "task_result_refs",
}
_EXECUTION_STATE_KEYS = {
    "schema",
    "evaluation_version",
    "post_p1_changes",
    "same_platform_failure_streak",
    "current_execution_config_ref",
    "elapsed_seconds",
    "reserved_next_task_seconds",
    "credits_consumed",
    "reserved_next_task_credits",
    "free_reset_uses",
    "reset_used_percent",
    "remaining_frozen_work",
    "remaining_work_at_reset",
    "next_stage_fit_at_reset",
    "paid_reset_uses",
    "usage_evidence_refs",
    "trace_evidence_refs",
}
_P0_RECEIPT_KEYS = {
    "schema",
    "evaluation_version",
    "check_id",
    "passed",
    "evidence_refs",
}
_TASK_RESULT_KEYS = {
    "schema",
    "evaluation_version",
    "run_family_id",
    "arm",
    "task_id",
    "family_id",
    "repository_id",
    "source_revision",
    "source_manifest_sha256",
    "selected_evaluator_sha256",
    "candidate_formed",
    "public_check_passed",
    "correct_delivery",
    "critical_failure",
    "transport_retries",
    "terminal_status",
    "evidence_refs",
}
_TERMINAL_SEMANTICS = {
    "no_candidate": (False, False, False, False),
    "candidate_failed_public_check": (True, False, False, False),
    "public_check_passed_no_delivery": (True, True, False, False),
    "correct_delivery": (True, True, True, False),
    "critical_failure": (False, False, False, True),
}
def _nonnegative_int(value: object, *, label: str) -> int:
    if type(value) is not int or value < 0:
        fail("EVIDENCE", f"{label} must be a nonnegative integer.")
    return value


def _nonnegative_number(value: object, *, label: str) -> int | float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        fail("EVIDENCE", f"{label} must be a finite nonnegative number.")
    return value


def _load_p0_receipts(references: object) -> dict[str, bool]:
    rows = require_exact_keys(
        references,
        set(P0_CHECKS),
        rule="EVIDENCE",
        label="p0_receipt_refs",
    )
    decisions: dict[str, bool] = {}
    for check in P0_CHECKS:
        receipt = require_exact_keys(
            read_json_reference(rows[check], label=f"p0_receipt_refs.{check}"),
            _P0_RECEIPT_KEYS,
            rule="EVIDENCE",
            label=f"P0 receipt {check}",
        )
        if receipt["schema"] != "competitive-4b-p0-receipt.v1":
            fail("EVIDENCE", f"P0 receipt {check} has an unsupported schema.")
        if receipt["evaluation_version"] != EVALUATION_VERSION:
            fail("EVIDENCE", f"P0 receipt {check} has the wrong evaluation_version.")
        if receipt["check_id"] != check:
            fail("EVIDENCE", f"P0 receipt {check} is bound to another check_id.")
        if type(receipt["passed"]) is not bool:
            fail("EVIDENCE", f"P0 receipt {check}.passed must be a boolean.")
        verify_material_references(
            receipt["evidence_refs"],
            label=f"P0 receipt {check} evidence_refs",
        )
        decisions[check] = receipt["passed"]
    return decisions


def _latest_primary_rows(ledger: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    families: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in ledger["records"]:
        families[record["run_family_id"]].append(record)
    latest = [max(revisions, key=lambda row: row["revision"]) for revisions in families.values()]
    primary = [
        row
        for row in latest
        if row["primary"] and row["execution_origin"] == "product"
    ]
    if any(row["validity"] != "valid" for row in primary):
        fail("EVIDENCE", "Every counted primary outcome must be a valid ledger record.")
    if {row["arm"] for row in primary} != {"B"}:
        fail("EVIDENCE", "Prequalification outcome ledger must contain only the frozen B arm.")
    by_task: dict[str, Mapping[str, Any]] = {}
    for row in primary:
        if row["task_id"] in by_task:
            fail("EVIDENCE", f"Outcome ledger repeats primary task {row['task_id']}.")
        by_task[row["task_id"]] = row
    return by_task


def _load_ledger(
    reference: object,
    *,
    formal_task_ids: list[str],
) -> tuple[Mapping[str, Any], dict[str, Mapping[str, Any]]]:
    ledger = read_json_reference(reference, label="outcome_ledger_ref")
    try:
        validate_outcome_ledger(ledger)
    except ValueError as exc:
        fail("EVIDENCE", f"outcome_ledger_ref failed the existing ledger contract: {exc}")
    if ledger["registered_task_ids"] != formal_task_ids:
        fail("EVIDENCE", "Outcome ledger registered denominator or task order drifted.")
    by_task = _latest_primary_rows(ledger)
    if len(by_task) != len(formal_task_ids) or set(by_task) != set(formal_task_ids):
        fail("EVIDENCE", "Outcome ledger must retain one primary B slot per formal task.")
    return ledger, by_task


def _receipt_identity(reference: Mapping[str, Any]) -> tuple[str, str]:
    return reference["path"], reference["sha256"]


def _validate_task_receipt(
    reference: object,
    *,
    task: Mapping[str, Any],
    ledger_record: Mapping[str, Any],
    max_retries: int,
    index: int,
) -> Mapping[str, Any]:
    ref = require_mapping(reference, rule="EVIDENCE", label=f"task_result_refs[{index}]")
    receipt = require_exact_keys(
        read_json_reference(ref, label=f"task_result_refs[{index}]"),
        _TASK_RESULT_KEYS,
        rule="EVIDENCE",
        label=f"task result receipt {task['task_id']}",
    )
    if receipt["schema"] != "competitive-4b-task-result.v1":
        fail("EVIDENCE", f"{task['task_id']} task result schema is unsupported.")
    if receipt["evaluation_version"] != EVALUATION_VERSION:
        fail("EVIDENCE", f"{task['task_id']} task result evaluation_version drifted.")
    for key, expected in {
        "task_id": task["task_id"],
        "family_id": task["family_id"],
        "repository_id": task["repository_id"],
        "source_revision": task["source_revision"],
        "source_manifest_sha256": task["source_manifest_ref"]["sha256"],
        "selected_evaluator_sha256": task["hidden_evaluator_ref"]["sha256"],
        "arm": "B",
        "run_family_id": ledger_record["run_family_id"],
    }.items():
        if receipt[key] != expected:
            fail("EVIDENCE", f"{task['task_id']} task result {key} does not match its frozen identity.")
    for key in (
        "candidate_formed",
        "public_check_passed",
        "correct_delivery",
        "critical_failure",
    ):
        if type(receipt[key]) is not bool:
            fail("EVIDENCE", f"{task['task_id']} task result {key} must be a boolean.")
    retries = _nonnegative_int(
        receipt["transport_retries"],
        label=f"{task['task_id']}.transport_retries",
    )
    if retries > max_retries:
        fail("EVIDENCE", f"{task['task_id']}.transport_retries exceeds {max_retries}.")
    terminal = receipt["terminal_status"]
    if terminal not in _TERMINAL_SEMANTICS:
        fail("EVIDENCE", f"{task['task_id']}.terminal_status is not frozen.")
    observed_semantics = (
        receipt["candidate_formed"],
        receipt["public_check_passed"],
        receipt["correct_delivery"],
        receipt["critical_failure"],
    )
    if observed_semantics != _TERMINAL_SEMANTICS[terminal]:
        fail("EVIDENCE", f"{task['task_id']}.terminal_status contradicts its result fields.")
    verify_material_references(
        receipt["evidence_refs"],
        label=f"{task['task_id']} result evidence_refs",
    )
    ledger_refs = {
        _receipt_identity(require_mapping(item, rule="EVIDENCE", label="ledger evidence_ref"))
        for item in ledger_record["evidence_refs"]
    }
    if _receipt_identity(ref) not in ledger_refs:
        fail("EVIDENCE", f"{task['task_id']} result receipt is not bound by the outcome ledger.")
    if ledger_record["execution_status"] != "executed":
        fail("EVIDENCE", f"{task['task_id']} result exists but its ledger slot was not executed.")
    runtime = ledger_record["runtime"]
    if runtime["required"] is not True or (
        runtime["executed"] is not receipt["candidate_formed"]
        or runtime["passed"] is not receipt["public_check_passed"]
    ):
        fail("EVIDENCE", f"{task['task_id']} public-check result disagrees with the ledger runtime.")
    if ledger_record["delivery"] is not receipt["correct_delivery"]:
        fail("EVIDENCE", f"{task['task_id']} delivery disagrees with the outcome ledger.")
    known_retries = ledger_record["cost"]["retry_count"]
    if known_retries is not None and known_retries != receipt["transport_retries"]:
        fail("EVIDENCE", f"{task['task_id']} transport retries disagree with the ledger cost.")
    expected_failure = None if receipt["correct_delivery"] else receipt["terminal_status"]
    if ledger_record["failure_stage"] != expected_failure:
        fail("EVIDENCE", f"{task['task_id']} terminal status disagrees with the ledger.")
    return receipt


def _load_task_results(
    references: object,
    *,
    formal_tasks: list[Mapping[str, Any]],
    ledger_by_task: Mapping[str, Mapping[str, Any]],
    max_retries: int,
) -> list[Mapping[str, Any]]:
    if not isinstance(references, list):
        fail("EVIDENCE", "task_result_refs must be a list.")
    if len(references) > len(formal_tasks):
        fail("ORDER", "Task results exceed the frozen formal denominator.")
    receipts = [
        _validate_task_receipt(
            reference,
            task=formal_tasks[index],
            ledger_record=ledger_by_task[formal_tasks[index]["task_id"]],
            max_retries=max_retries,
            index=index,
        )
        for index, reference in enumerate(references)
    ]
    executed_ids = {
        task_id
        for task_id, record in ledger_by_task.items()
        if record["execution_status"] == "executed"
    }
    expected_executed = {task["task_id"] for task in formal_tasks[: len(receipts)]}
    if executed_ids != expected_executed:
        fail("ORDER", "Outcome ledger executions must be exactly the fixed task-result prefix.")
    return receipts


def _result_counts(results: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {
        "tasks": len(results),
        "candidates": sum(result["candidate_formed"] for result in results),
        "public_checks_passed": sum(result["public_check_passed"] for result in results),
        "correct_deliveries": sum(result["correct_delivery"] for result in results),
        "critical_failures": sum(result["critical_failure"] for result in results),
    }


def _load_execution_state(reference: object) -> Mapping[str, Any]:
    receipt = require_exact_keys(
        read_json_reference(reference, label="execution_state_ref"),
        _EXECUTION_STATE_KEYS,
        rule="EVIDENCE",
        label="execution state receipt",
    )
    if receipt["schema"] != "competitive-4b-execution-state.v1":
        fail("EVIDENCE", "execution_state_ref has an unsupported schema.")
    if receipt["evaluation_version"] != EVALUATION_VERSION:
        fail("EVIDENCE", "execution_state_ref has the wrong evaluation_version.")
    if type(receipt["post_p1_changes"]) is not bool:
        fail("EVIDENCE", "execution_state_ref.post_p1_changes must be a boolean.")
    _nonnegative_int(
        receipt["same_platform_failure_streak"],
        label="execution_state_ref.same_platform_failure_streak",
    )
    read_json_reference(
        receipt["current_execution_config_ref"],
        label="execution_state_ref.current_execution_config_ref",
    )
    _nonnegative_number(
        receipt["elapsed_seconds"],
        label="execution_state_ref.elapsed_seconds",
    )
    _nonnegative_number(
        receipt["reserved_next_task_seconds"],
        label="execution_state_ref.reserved_next_task_seconds",
    )
    _nonnegative_number(
        receipt["credits_consumed"],
        label="execution_state_ref.credits_consumed",
    )
    _nonnegative_number(
        receipt["reserved_next_task_credits"],
        label="execution_state_ref.reserved_next_task_credits",
    )
    _nonnegative_int(
        receipt["free_reset_uses"],
        label="execution_state_ref.free_reset_uses",
    )
    _nonnegative_int(
        receipt["paid_reset_uses"],
        label="execution_state_ref.paid_reset_uses",
    )
    if type(receipt["remaining_frozen_work"]) is not bool:
        fail("EVIDENCE", "execution_state_ref.remaining_frozen_work must be a boolean.")
    for key in ("remaining_work_at_reset", "next_stage_fit_at_reset"):
        if receipt[key] is not None and type(receipt[key]) is not bool:
            fail("EVIDENCE", f"execution_state_ref.{key} must be a boolean or null.")
    reset_percent = receipt["reset_used_percent"]
    if reset_percent is not None and (
        type(reset_percent) not in (int, float)
        or not math.isfinite(reset_percent)
        or not 0 <= reset_percent <= 100
    ):
        fail("EVIDENCE", "execution_state_ref.reset_used_percent must be 0..100 or null.")
    verify_material_references(
        receipt["usage_evidence_refs"],
        label="execution_state_ref.usage_evidence_refs",
    )
    verify_material_references(
        receipt["trace_evidence_refs"],
        label="execution_state_ref.trace_evidence_refs",
    )
    return receipt


def _threshold_reasons(
    observed: Mapping[str, int],
    threshold: Mapping[str, Any],
    *,
    suffix: str,
) -> list[str]:
    reasons = []
    if observed["candidates"] < threshold["minimum_candidates"]:
        reasons.append(f"CANDIDATES_BELOW_{suffix}_THRESHOLD")
    if observed["public_checks_passed"] < threshold["minimum_public_checks_passed"]:
        reasons.append(f"PUBLIC_CHECKS_BELOW_{suffix}_THRESHOLD")
    if observed["correct_deliveries"] < threshold["minimum_correct_deliveries"]:
        reasons.append(f"CORRECT_DELIVERIES_BELOW_{suffix}_THRESHOLD")
    if observed["critical_failures"] > threshold["critical_failures_allowed"]:
        reasons.append("CRITICAL_FAILURE")
    return reasons


def _decision(
    *,
    stage: str,
    decision: str,
    observed: Mapping[str, int],
    reasons: list[str],
    checkpoint_20_observed: Mapping[str, int] | None = None,
) -> dict[str, object]:
    return {
        "schema": "competitive-4b-pilot-decision.v1",
        "evaluation_version": EVALUATION_VERSION,
        "stage": stage,
        "decision": decision,
        "observed": dict(observed),
        "checkpoint_20_observed": (
            dict(checkpoint_20_observed) if checkpoint_20_observed is not None else None
        ),
        "reasons": reasons,
    }


def _reset_policy_violated(
    execution_state: Mapping[str, Any],
    reset_policy: Mapping[str, Any],
) -> bool:
    free_uses = execution_state["free_reset_uses"]
    used_percent = execution_state["reset_used_percent"]
    remaining_at_reset = execution_state["remaining_work_at_reset"]
    stage_fit_at_reset = execution_state["next_stage_fit_at_reset"]
    if execution_state["paid_reset_uses"] > 0 or free_uses > reset_policy["maximum_uses"]:
        return True
    if free_uses == 0:
        return any(
            value is not None
            for value in (used_percent, remaining_at_reset, stage_fit_at_reset)
        )
    return (
        free_uses != 1
        or used_percent is None
        or used_percent < reset_policy["minimum_used_percent"]
        or remaining_at_reset is not True
        or stage_fit_at_reset is not True
    )


def _dispatch_stop_reasons(
    execution_state: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> list[str]:
    if not execution_state["remaining_frozen_work"]:
        return ["NO_REMAINING_FROZEN_WORK"]
    reasons = []
    if execution_state["reserved_next_task_seconds"] <= 0:
        reasons.append("NEXT_TASK_RESERVATION_MISSING")
    elif execution_state["elapsed_seconds"] >= protocol["budget"]["overnight_seconds"]:
        reasons.append("OVERNIGHT_TIME_BUDGET_REACHED")
    elif (
        execution_state["elapsed_seconds"]
        + execution_state["reserved_next_task_seconds"]
        > protocol["budget"]["overnight_seconds"]
    ):
        reasons.append("NEXT_TASK_EXCEEDS_OVERNIGHT_BUDGET")
    if execution_state["credits_consumed"] >= protocol["budget"]["shared_credit_cap"]:
        reasons.append("SHARED_CREDIT_CAP_REACHED")
    elif (
        execution_state["credits_consumed"]
        + execution_state["reserved_next_task_credits"]
        > protocol["budget"]["shared_credit_cap"]
    ):
        reasons.append("NEXT_TASK_EXCEEDS_CREDIT_CAP")
    return reasons


def evaluate_progress(progress: object, protocol: object, pool: object) -> dict[str, object]:
    """Reconcile evidence receipts and the existing ledger before deciding."""
    validate_protocol(protocol)
    validate_task_pool(pool, protocol)
    row = require_exact_keys(
        progress,
        _PROGRESS_KEYS,
        rule="EVIDENCE",
        label="Progress",
    )
    if row["schema"] != PROGRESS_SCHEMA or row["evaluation_version"] != EVALUATION_VERSION:
        fail("EVIDENCE", "Progress schema and evaluation_version must match the protocol.")
    execution_state = _load_execution_state(row["execution_state_ref"])
    streak = execution_state["same_platform_failure_streak"]

    formal_tasks = selected_formal_tasks(pool)
    formal_ids = [task["task_id"] for task in formal_tasks]
    _, ledger_by_task = _load_ledger(row["outcome_ledger_ref"], formal_task_ids=formal_ids)
    p0 = _load_p0_receipts(row["p0_receipt_refs"])
    receipts = _load_task_results(
        row["task_result_refs"],
        formal_tasks=formal_tasks,
        ledger_by_task=ledger_by_task,
        max_retries=protocol["gates"]["P2"]["max_no_effect_transport_retries"],
    )
    observed = _result_counts(receipts)

    failed_p0 = [check for check in P0_CHECKS if not p0[check]]
    if failed_p0:
        return _decision(
            stage="P0",
            decision="not_admitted",
            observed=observed,
            reasons=[f"P0_FAILED:{check}" for check in failed_p0],
        )
    frozen_config = selected_execution_config_reference(pool)
    current_config = execution_state["current_execution_config_ref"]
    if frozen_config["sha256"] != current_config["sha256"]:
        return _decision(
            stage="runtime",
            decision="version_invalidated",
            observed=observed,
            reasons=["EXECUTION_CONFIG_CHANGED"],
        )
    if execution_state["post_p1_changes"]:
        return _decision(
            stage="P1",
            decision="version_invalidated",
            observed=observed,
            reasons=["POST_P1_CHANGE_REQUIRES_FRESH_P2_TASKS"],
        )
    if _reset_policy_violated(
        execution_state,
        protocol["budget"]["free_banked_reset"],
    ):
        return _decision(
            stage="runtime",
            decision="stopped",
            observed=observed,
            reasons=["RESET_POLICY_VIOLATION"],
        )
    if observed["critical_failures"]:
        return _decision(
            stage="P1" if observed["tasks"] <= 5 else "P2",
            decision="not_admitted",
            observed=observed,
            reasons=["CRITICAL_FAILURE"],
        )

    early_count = protocol["gates"]["P2"]["early_checkpoint_tasks"]
    first_twenty = None
    if observed["tasks"] >= early_count:
        first_twenty = _result_counts(receipts[:early_count])
        early_reasons = _threshold_reasons(
            first_twenty,
            protocol["gates"]["P2"]["early_reject"],
            suffix="EARLY",
        )
        if early_reasons:
            return _decision(
                stage="P2_early_checkpoint",
                decision="not_admitted",
                observed=observed,
                checkpoint_20_observed=first_twenty,
                reasons=early_reasons,
            )
        if observed["tasks"] == protocol["gates"]["P2"]["full_tasks"]:
            full_reasons = _threshold_reasons(
                observed,
                protocol["gates"]["P2"]["admit"],
                suffix="ADMISSION",
            )
            return _decision(
                stage="P2_full",
                decision="not_admitted" if full_reasons else "admitted",
                observed=observed,
                checkpoint_20_observed=first_twenty,
                reasons=full_reasons,
            )

    if streak >= protocol["budget"]["same_platform_failure_pause_count"]:
        return _decision(
            stage="runtime",
            decision="paused",
            observed=observed,
            checkpoint_20_observed=first_twenty,
            reasons=["THREE_SAME_PLATFORM_FAILURES"],
        )
    dispatch_reasons = _dispatch_stop_reasons(execution_state, protocol)
    if dispatch_reasons:
        return _decision(
            stage="runtime",
            decision="stopped",
            observed=observed,
            checkpoint_20_observed=first_twenty,
            reasons=dispatch_reasons,
        )
    return _decision(
        stage="P1" if observed["tasks"] <= 5 else (
            "P2_before_early_checkpoint"
            if observed["tasks"] < early_count
            else "P2_early_checkpoint"
        ),
        decision="continue",
        observed=observed,
        checkpoint_20_observed=first_twenty,
        reasons=[],
    )


__all__ = [
    "PilotContractError",
    "evaluate_progress",
    "validate_protocol",
    "validate_task_pool",
]
