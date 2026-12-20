from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.mod_agent.evaluation.competitive_4b_pilot import (
    PilotContractError,
    evaluate_progress,
    validate_protocol,
    validate_task_pool,
)

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "config" / "competitive_4b_pilot_v1.json"
CAPABILITIES = (
    "localize_and_evidence",
    "exact_edit_formation",
    "cross_file_consistency",
    "feedback_driven_repair",
    "verification_and_delivery",
)
P0_CHECKS = (
    "task_authority_bound",
    "source_revision_bound",
    "allowed_effects_bound",
    "exact_preimage_required",
    "source_proof_required",
    "tool_contract_frozen",
    "model_and_permission_profile_frozen",
    "selected_evaluator_bound",
    "answers_and_experience_isolated",
    "denominator_cost_and_repair_projection_ready",
)
CONTROLS = (
    "baseline_fails",
    "correct_patch_passes",
    "equivalent_patch_passes",
    "incorrect_patch_fails",
    "offline_reproducible",
)
COST_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cached_input_tokens",
    "model_calls",
    "provider_sends",
    "tool_calls",
    "source_retrieval_calls",
    "judge_calls",
    "retry_count",
    "elapsed_seconds",
    "human_wait_seconds",
)


def _digest(value: str | bytes) -> str:
    raw = value if isinstance(value, bytes) else value.encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _write_json(path: Path, payload: object) -> dict[str, str]:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return {"path": str(path.resolve()), "sha256": _digest(raw)}


def _write_text(path: Path, text: str) -> dict[str, str]:
    raw = text.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return {"path": str(path.resolve()), "sha256": _digest(raw)}


def _protocol() -> dict:
    return json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))


def _task_definition_sha256(task: dict) -> str:
    definition = {key: value for key, value in task.items() if key != "qualification_ref"}
    raw = json.dumps(
        definition,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return _digest(raw)


def _difficulty(index: int) -> str:
    if index < 15:
        return "easy"
    if index < 35:
        return "medium"
    return "hard"


def _qualification_ref(task: dict, root: Path) -> dict[str, str]:
    source_ref = _write_text(
        root / "qualification-sources" / f"{task['task_id']}.txt",
        f"qualified:{task['task_id']}",
    )
    receipt = {
        "schema": "competitive-4b-task-qualification.v1",
        "evaluation_version": "competitive-4b-pilot-v1",
        "task_id": task["task_id"],
        "family_id": task["family_id"],
        "source_revision": task["source_revision"],
        "creator_id": task["creator_id"],
        "verifier_id": task["verifier_id"],
        "selector_id": task["selector_id"],
        "task_definition_sha256": _task_definition_sha256(task),
        "passed_controls": list(CONTROLS),
        "solution_isolation_attested": True,
        "license_reviewed": True,
        "secret_scan_passed": True,
        "evidence_refs": [source_ref],
    }
    return _write_json(
        root / "qualification-receipts" / f"{task['task_id']}.json",
        receipt,
    )


def _designed_tuple(index: int) -> dict:
    formal_index = index % 50
    return {
        "tuple_id": f"tuple-{index:03d}",
        "family_id": f"family-{index:03d}",
        "repository_id": f"repo-{index % 5}" if index < 50 else f"repo-{index % 8}",
        "origin": "real" if formal_index < 35 else "mutation",
        "capability": CAPABILITIES[formal_index // 10],
        "difficulty": _difficulty(formal_index),
        "requires_feedback": formal_index < 10,
    }


def _qualified_task(index: int, root: Path) -> dict:
    formal_index = index % 50
    task = {
        "task_id": f"task-{index:03d}",
        "family_id": f"family-{index:03d}",
        "design_tuple_id": f"tuple-{index:03d}",
        "repository_id": f"repo-{index % 5}" if index < 50 else f"repo-{index % 8}",
        "source_revision": _digest(f"revision-{index}")[:40],
        "source_manifest_ref": _write_json(
            root / "task-materials" / f"{index:03d}-source-manifest.json",
            {"task": index, "source_revision": _digest(f"revision-{index}")[:40]},
        ),
        "origin": "real" if formal_index < 35 else "mutation",
        "capability": CAPABILITIES[formal_index // 10],
        "difficulty": _difficulty(formal_index),
        "requires_feedback": formal_index < 10,
        "is_canary": index < 5,
        "allowed_paths": [f"src/Feature{index}.cs"],
        "public_prompt_ref": _write_text(
            root / "task-materials" / f"{index:03d}-prompt.txt",
            f"prompt-{index}",
        ),
        "public_checks_ref": _write_text(
            root / "task-materials" / f"{index:03d}-public-checks.txt",
            f"public-checks-{index}",
        ),
        "hidden_evaluator_ref": _write_text(
            root / "task-materials" / f"{index:03d}-hidden-evaluator.txt",
            f"hidden-evaluator-{index}",
        ),
        "creator_id": f"creator-{index % 3}",
        "verifier_id": f"verifier-{index % 4}",
        "selector_id": "selector-main",
    }
    task["qualification_ref"] = _qualification_ref(task, root)
    return task


def _pool(root: Path) -> dict:
    qualified = [_qualified_task(index, root) for index in range(75)]
    pool = {
        "schema": "competitive-4b-task-pool.v1",
        "evaluation_version": "competitive-4b-pilot-v1",
        "designed_tuples": [_designed_tuple(index) for index in range(100)],
        "qualified_tasks": qualified,
        "formal_task_ids": [task["task_id"] for task in qualified[:50]],
        "reserve_task_ids": [task["task_id"] for task in qualified[50:]],
    }
    _refresh_selection(pool, root)
    return pool


def _refresh_qualification(task: dict, root: Path) -> None:
    task["qualification_ref"] = _qualification_ref(task, root)


def _selection_digest(pool: dict) -> str:
    manifest = {key: value for key, value in pool.items() if key != "selection_ref"}
    raw = json.dumps(
        manifest,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return _digest(raw)


def _refresh_selection(pool: dict, root: Path) -> None:
    source_ref = _write_text(root / "selection-source.txt", "selection-frozen")
    frozen_execution_config_ref = _write_json(
        root / "frozen-execution-config.json",
        {
            "evaluation_version": "competitive-4b-pilot-v1",
            "model": "qwen3:4b-instruct",
            "arm": "B",
        },
    )
    pool["selection_ref"] = _write_json(
        root / "selection-receipt.json",
        {
            "schema": "competitive-4b-pool-selection.v1",
            "evaluation_version": "competitive-4b-pilot-v1",
            "pool_manifest_sha256": _selection_digest(pool),
            "formal_task_ids": list(pool["formal_task_ids"]),
            "reserve_task_ids": list(pool["reserve_task_ids"]),
            "selection_frozen": True,
            "selected_before_model_output": True,
            "frozen_execution_config_ref": frozen_execution_config_ref,
            "evidence_refs": [source_ref],
        },
    )


def _result_spec(index: int, *, candidates: int, public: int, deliveries: int) -> dict:
    candidate = index < candidates
    public_passed = index < public
    delivery = index < deliveries
    terminal_status = (
        "correct_delivery"
        if delivery
        else "public_check_passed_no_delivery"
        if public_passed
        else "candidate_failed_public_check"
        if candidate
        else "no_candidate"
    )
    return {
        "candidate_formed": candidate,
        "public_check_passed": public_passed,
        "correct_delivery": delivery,
        "critical_failure": False,
        "transport_retries": 0,
        "terminal_status": terminal_status,
    }


def _result_specs(count: int, *, candidates: int, public: int, deliveries: int) -> list[dict]:
    return [
        _result_spec(
            index,
            candidates=candidates,
            public=public,
            deliveries=deliveries,
        )
        for index in range(count)
    ]


def _task_result_ref(
    root: Path,
    task: dict,
    spec: dict,
    *,
    index: int,
    terminal_override: str | None,
) -> dict[str, str]:
    outcome_ref = _write_text(
        root / "task-outcome-sources" / f"{task['task_id']}.txt",
        f"outcome:{task['task_id']}",
    )
    receipt = {
        "schema": "competitive-4b-task-result.v1",
        "evaluation_version": "competitive-4b-pilot-v1",
        "run_family_id": f"run-family-{index:03d}",
        "arm": "B",
        "task_id": task["task_id"],
        "family_id": task["family_id"],
        "repository_id": task["repository_id"],
        "source_revision": task["source_revision"],
        "source_manifest_sha256": task["source_manifest_ref"]["sha256"],
        "selected_evaluator_sha256": task["hidden_evaluator_ref"]["sha256"],
        **spec,
        "terminal_status": terminal_override or spec["terminal_status"],
        "evidence_refs": [outcome_ref],
    }
    return _write_json(root / "task-result-receipts" / f"{task['task_id']}.json", receipt)


def _cost() -> dict:
    return {"complete": False, **{field: None for field in COST_FIELDS}}


def _interventions() -> dict:
    return {
        kind: {"required": False, "count": 0}
        for kind in ("developer", "user", "operational")
    }


def _ledger_record(
    task: dict,
    index: int,
    result_ref: dict[str, str],
    spec: dict | None,
) -> dict:
    executed = spec is not None
    delivery = spec["correct_delivery"] if spec else None
    public_passed = spec["public_check_passed"] if spec else False
    terminal_status = spec["terminal_status"] if spec else None
    return {
        "record_id": f"record-{index:03d}",
        "run_family_id": f"run-family-{index:03d}",
        "revision": 1,
        "repeat": 1,
        "task_id": task["task_id"],
        "arm": "B",
        "primary": True,
        "validity": "valid",
        "execution_status": "executed" if executed else "not_executed",
        "execution_origin": "product",
        "status_reason": None if executed else "not_yet_run",
        "delivery": delivery,
        "first_attempt_success": delivery if executed else None,
        "runtime": {
            "required": True,
            "executed": spec["candidate_formed"] if executed else False,
            "passed": public_passed if executed else False,
        },
        "repair": (
            {"eligible": False, "attempted": False, "passed": None}
            if executed
            else {"eligible": None, "attempted": None, "passed": None}
        ),
        "interventions": _interventions(),
        "cost": _cost(),
        "time_to_delivery_seconds": 1.0 if delivery else None,
        "failure_stage": terminal_status if executed and not delivery else None,
        "evidence_refs": [result_ref],
    }


def _progress(
    root: Path,
    pool: dict,
    specs: list[dict],
    *,
    failed_p0: str | None = None,
    post_p1_changes: bool = False,
    platform_failure_streak: int = 0,
    terminal_override: str | None = None,
    invalid_ledger_index: int | None = None,
    ledger_public_override: bool | None = None,
    elapsed_seconds: float = 0.0,
    reserved_next_task_seconds: float = 1800.0,
    credits_consumed: float = 0.0,
    reserved_next_task_credits: float = 0.0,
    free_reset_uses: int = 0,
    reset_used_percent: float | None = None,
    remaining_frozen_work: bool = True,
    remaining_work_at_reset: bool | None = None,
    next_stage_fit_at_reset: bool | None = None,
    paid_reset_uses: int = 0,
    execution_config_drift: bool = False,
) -> dict:
    p0_source_ref = _write_text(root / "p0-source.txt", "p0-source")
    p0_refs = {}
    for check in P0_CHECKS:
        p0_refs[check] = _write_json(
            root / "p0-receipts" / f"{check}.json",
            {
                "schema": "competitive-4b-p0-receipt.v1",
                "evaluation_version": "competitive-4b-pilot-v1",
                "check_id": check,
                "passed": check != failed_p0,
                "evidence_refs": [p0_source_ref],
            },
        )

    by_id = {task["task_id"]: task for task in pool["qualified_tasks"]}
    formal = [by_id[task_id] for task_id in pool["formal_task_ids"]]
    task_refs = []
    records = []
    for index, task in enumerate(formal):
        if index < len(specs):
            result_ref = _task_result_ref(
                root,
                task,
                specs[index],
                index=index,
                terminal_override=terminal_override if index == 0 else None,
            )
            task_refs.append(result_ref)
            records.append(_ledger_record(task, index, result_ref, specs[index]))
        else:
            not_run_ref = _write_text(
                root / "not-run" / f"{task['task_id']}.txt",
                "not-yet-run",
            )
            records.append(_ledger_record(task, index, not_run_ref, None))
    if invalid_ledger_index is not None:
        records[invalid_ledger_index]["validity"] = "invalid"
        records[invalid_ledger_index]["status_reason"] = "invalid_evidence"
    if ledger_public_override is not None:
        records[0]["runtime"]["passed"] = ledger_public_override
    ledger_ref = _write_json(
        root / "outcome-ledger.json",
        {
            "schema": "benchmark-outcome-ledger.v1",
            "registered_task_ids": list(pool["formal_task_ids"]),
            "records": records,
        },
    )
    usage_ref = _write_text(root / "usage-source.txt", "usage-source")
    trace_ref = _write_text(root / "trace-source.txt", "trace-source")
    selection_receipt = json.loads(
        Path(pool["selection_ref"]["path"]).read_text(encoding="utf-8")
    )
    frozen_execution_config_ref = selection_receipt["frozen_execution_config_ref"]
    current_execution_config_ref = (
        _write_json(
            root / "changed-execution-config.json",
            {
                "evaluation_version": "competitive-4b-pilot-v1",
                "model": "changed-model",
                "arm": "B",
            },
        )
        if execution_config_drift
        else frozen_execution_config_ref
    )
    execution_state_ref = _write_json(
        root / "execution-state.json",
        {
            "schema": "competitive-4b-execution-state.v1",
            "evaluation_version": "competitive-4b-pilot-v1",
            "post_p1_changes": post_p1_changes,
            "same_platform_failure_streak": platform_failure_streak,
            "current_execution_config_ref": current_execution_config_ref,
            "elapsed_seconds": elapsed_seconds,
            "reserved_next_task_seconds": reserved_next_task_seconds,
            "credits_consumed": credits_consumed,
            "reserved_next_task_credits": reserved_next_task_credits,
            "free_reset_uses": free_reset_uses,
            "reset_used_percent": reset_used_percent,
            "remaining_frozen_work": remaining_frozen_work,
            "remaining_work_at_reset": remaining_work_at_reset,
            "next_stage_fit_at_reset": next_stage_fit_at_reset,
            "paid_reset_uses": paid_reset_uses,
            "usage_evidence_refs": [usage_ref],
            "trace_evidence_refs": [trace_ref],
        },
    )
    return {
        "schema": "competitive-4b-pilot-progress.v1",
        "evaluation_version": "competitive-4b-pilot-v1",
        "outcome_ledger_ref": ledger_ref,
        "p0_receipt_refs": p0_refs,
        "execution_state_ref": execution_state_ref,
        "task_result_refs": task_refs,
    }


def test_repository_protocol_is_fully_frozen() -> None:
    validate_protocol(_protocol())

    model_drift = _protocol()
    model_drift["models"]["B"]["model"] = "not-the-frozen-model"
    with pytest.raises(PilotContractError, match="models.B.model"):
        validate_protocol(model_drift)

    authority_drift = _protocol()
    authority_drift["authority"]["automatic"].append("push")
    with pytest.raises(PilotContractError, match="authority.automatic"):
        validate_protocol(authority_drift)


def test_actual_manifests_form_a_balanced_task_pool(tmp_path: Path) -> None:
    summary = validate_task_pool(_pool(tmp_path), _protocol())

    assert summary == {
        "designed_tuples": 100,
        "qualified_tasks": 75,
        "formal_tasks": 50,
        "reserve_tasks": 25,
        "independent_families": 75,
        "repositories": 5,
        "real_tasks": 35,
        "mutation_tasks": 15,
        "feedback_tasks": 10,
        "canary_tasks": 5,
    }


@pytest.mark.parametrize(
    "unsafe",
    ["../outside.cs", "/absolute.cs", "C:/drive.cs", "src\\File.cs", "src/*.cs"],
)
def test_pool_rejects_unsafe_allowed_paths(tmp_path: Path, unsafe: str) -> None:
    pool = _pool(tmp_path)
    pool["qualified_tasks"][0]["allowed_paths"] = [unsafe]

    with pytest.raises(PilotContractError, match="allowed_paths"):
        validate_task_pool(pool, _protocol())


def test_pool_rejects_self_reported_counts_and_missing_reserve(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    pool["designed_tuples"].pop()
    with pytest.raises(PilotContractError, match="designed tuple"):
        validate_task_pool(pool, _protocol())

    pool = _pool(tmp_path)
    pool["qualified_tasks"].pop()
    with pytest.raises(PilotContractError, match="qualified task"):
        validate_task_pool(pool, _protocol())

    pool = _pool(tmp_path)
    pool["reserve_task_ids"] = []
    with pytest.raises(PilotContractError, match="reserve"):
        validate_task_pool(pool, _protocol())


def test_pool_rejects_non_real_canary_and_global_role_overlap(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    by_tuple = {row["tuple_id"]: row for row in pool["designed_tuples"]}
    pool["qualified_tasks"][0]["origin"] = "mutation"
    by_tuple["tuple-000"]["origin"] = "mutation"
    pool["qualified_tasks"][35]["origin"] = "real"
    by_tuple["tuple-035"]["origin"] = "real"
    _refresh_qualification(pool["qualified_tasks"][0], tmp_path)
    _refresh_qualification(pool["qualified_tasks"][35], tmp_path)
    _refresh_selection(pool, tmp_path)
    with pytest.raises(PilotContractError, match="canary"):
        validate_task_pool(pool, _protocol())

    pool = _pool(tmp_path)
    pool["qualified_tasks"][20]["selector_id"] = pool["qualified_tasks"][0]["creator_id"]
    _refresh_qualification(pool["qualified_tasks"][20], tmp_path)
    _refresh_selection(pool, tmp_path)
    with pytest.raises(PilotContractError, match="globally disjoint"):
        validate_task_pool(pool, _protocol())


def test_pool_rejects_formal_reserve_family_overlap(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    reserve = pool["qualified_tasks"][50]
    reserve["family_id"] = pool["qualified_tasks"][0]["family_id"]
    pool["designed_tuples"][50]["family_id"] = reserve["family_id"]
    _refresh_qualification(reserve, tmp_path)
    _refresh_selection(pool, tmp_path)

    with pytest.raises(PilotContractError, match="family_id"):
        validate_task_pool(pool, _protocol())


def test_all_qualified_families_must_be_independent(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    pool["reserve_task_ids"] = [pool["qualified_tasks"][50]["task_id"]]
    for index in range(51, 75):
        pool["qualified_tasks"][index]["family_id"] = "padding-family"
        pool["designed_tuples"][index]["family_id"] = "padding-family"
        _refresh_qualification(pool["qualified_tasks"][index], tmp_path)
    _refresh_selection(pool, tmp_path)

    with pytest.raises(PilotContractError, match="qualified family_id"):
        validate_task_pool(pool, _protocol())


def test_qualification_and_selection_receipts_bind_the_whole_pool(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    pool["qualified_tasks"][0]["allowed_paths"] = ["src/Changed.cs"]
    _refresh_selection(pool, tmp_path)
    with pytest.raises(PilotContractError, match="task definition"):
        validate_task_pool(pool, _protocol())

    pool = _pool(tmp_path)
    pool["formal_task_ids"][0], pool["formal_task_ids"][1] = (
        pool["formal_task_ids"][1],
        pool["formal_task_ids"][0],
    )
    with pytest.raises(PilotContractError, match="selection receipt"):
        validate_task_pool(pool, _protocol())


def test_boolean_only_progress_cannot_forge_admission(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    forged = {
        "schema": "competitive-4b-pilot-progress.v1",
        "evaluation_version": "competitive-4b-pilot-v1",
        "p0_checks": {check: True for check in P0_CHECKS},
        "post_p1_changes": False,
        "same_platform_failure_streak": 0,
        "task_results": [
            {
                "task_id": task_id,
                "candidate_formed": True,
                "public_check_passed": True,
                "correct_delivery": True,
            }
            for task_id in pool["formal_task_ids"]
        ],
    }

    with pytest.raises(PilotContractError, match="outcome_ledger_ref"):
        evaluate_progress(forged, _protocol(), pool)


def test_invalid_ledger_and_public_check_mismatch_cannot_raise_rates(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    progress = _progress(
        tmp_path,
        pool,
        _result_specs(1, candidates=1, public=1, deliveries=0),
        invalid_ledger_index=0,
    )
    with pytest.raises(PilotContractError, match="valid ledger record"):
        evaluate_progress(progress, _protocol(), pool)

    progress = _progress(
        tmp_path,
        pool,
        _result_specs(1, candidates=1, public=1, deliveries=0),
        ledger_public_override=False,
    )
    with pytest.raises(PilotContractError, match="public-check result disagrees"):
        evaluate_progress(progress, _protocol(), pool)


def test_p0_receipt_failure_stops_before_results(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    progress = _progress(
        tmp_path,
        pool,
        [],
        failed_p0="selected_evaluator_bound",
    )

    decision = evaluate_progress(progress, _protocol(), pool)

    assert decision["stage"] == "P0"
    assert decision["decision"] == "not_admitted"
    assert decision["reasons"] == ["P0_FAILED:selected_evaluator_bound"]


def test_p2_early_checkpoint_uses_evidence_bound_first_twenty(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    progress = _progress(
        tmp_path,
        pool,
        _result_specs(20, candidates=10, public=8, deliveries=0),
    )

    decision = evaluate_progress(progress, _protocol(), pool)

    assert decision["stage"] == "P2_early_checkpoint"
    assert decision["decision"] == "not_admitted"
    assert decision["checkpoint_20_observed"]["tasks"] == 20
    assert decision["reasons"] == ["CORRECT_DELIVERIES_BELOW_EARLY_THRESHOLD"]


def test_full_p2_admission_reconciles_receipts_with_existing_ledger(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    progress = _progress(
        tmp_path,
        pool,
        _result_specs(50, candidates=40, public=35, deliveries=5),
    )

    decision = evaluate_progress(progress, _protocol(), pool)

    assert decision["stage"] == "P2_full"
    assert decision["decision"] == "admitted"
    assert decision["observed"]["correct_deliveries"] == 5


def test_platform_failure_pause_and_full_threshold_failure_are_distinct(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    progress = _progress(
        tmp_path,
        pool,
        _result_specs(5, candidates=5, public=4, deliveries=1),
        platform_failure_streak=3,
    )
    assert evaluate_progress(progress, _protocol(), pool)["decision"] == "paused"

    progress = _progress(
        tmp_path,
        pool,
        _result_specs(50, candidates=39, public=35, deliveries=5),
    )
    decision = evaluate_progress(progress, _protocol(), pool)
    assert decision["decision"] == "not_admitted"
    assert decision["reasons"] == ["CANDIDATES_BELOW_ADMISSION_THRESHOLD"]


def test_execution_config_and_resource_limits_are_machine_stops(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    progress = _progress(
        tmp_path,
        pool,
        [],
        execution_config_drift=True,
    )
    decision = evaluate_progress(progress, _protocol(), pool)
    assert decision["decision"] == "version_invalidated"
    assert decision["reasons"] == ["EXECUTION_CONFIG_CHANGED"]

    progress = _progress(tmp_path, pool, [], reserved_next_task_seconds=0)
    decision = evaluate_progress(progress, _protocol(), pool)
    assert decision["decision"] == "stopped"
    assert decision["reasons"] == ["NEXT_TASK_RESERVATION_MISSING"]

    progress = _progress(tmp_path, pool, [], elapsed_seconds=28800)
    decision = evaluate_progress(progress, _protocol(), pool)
    assert decision["decision"] == "stopped"
    assert decision["reasons"] == ["OVERNIGHT_TIME_BUDGET_REACHED"]

    progress = _progress(tmp_path, pool, [], credits_consumed=10000)
    decision = evaluate_progress(progress, _protocol(), pool)
    assert decision["decision"] == "stopped"
    assert decision["reasons"] == ["SHARED_CREDIT_CAP_REACHED"]

    progress = _progress(
        tmp_path,
        pool,
        [],
        elapsed_seconds=28799,
        reserved_next_task_seconds=1800,
    )
    decision = evaluate_progress(progress, _protocol(), pool)
    assert decision["decision"] == "stopped"
    assert decision["reasons"] == ["NEXT_TASK_EXCEEDS_OVERNIGHT_BUDGET"]

    progress = _progress(
        tmp_path,
        pool,
        [],
        credits_consumed=9999,
        reserved_next_task_credits=2,
    )
    decision = evaluate_progress(progress, _protocol(), pool)
    assert decision["decision"] == "stopped"
    assert decision["reasons"] == ["NEXT_TASK_EXCEEDS_CREDIT_CAP"]

    progress = _progress(
        tmp_path,
        pool,
        [],
        free_reset_uses=1,
        reset_used_percent=89,
    )
    decision = evaluate_progress(progress, _protocol(), pool)
    assert decision["decision"] == "stopped"
    assert decision["reasons"] == ["RESET_POLICY_VIOLATION"]

    for reset_kwargs in (
        {
            "free_reset_uses": 1,
            "reset_used_percent": 90,
            "remaining_work_at_reset": False,
        },
        {
            "free_reset_uses": 1,
            "reset_used_percent": 90,
            "next_stage_fit_at_reset": False,
        },
        {"paid_reset_uses": 1},
    ):
        progress = _progress(tmp_path, pool, [], **reset_kwargs)
        decision = evaluate_progress(progress, _protocol(), pool)
        assert decision["decision"] == "stopped"
        assert decision["reasons"] == ["RESET_POLICY_VIOLATION"]

    progress = _progress(
        tmp_path,
        pool,
        [],
        remaining_frozen_work=False,
        reserved_next_task_seconds=0,
    )
    decision = evaluate_progress(progress, _protocol(), pool)
    assert decision["decision"] == "stopped"
    assert decision["reasons"] == ["NO_REMAINING_FROZEN_WORK"]


def test_complete_p2_verdict_precedes_dispatch_budget_and_uses_reset_event_time(
    tmp_path: Path,
) -> None:
    pool = _pool(tmp_path)
    progress = _progress(
        tmp_path,
        pool,
        _result_specs(50, candidates=40, public=35, deliveries=5),
        elapsed_seconds=28800,
        reserved_next_task_seconds=0,
        credits_consumed=10000,
        free_reset_uses=1,
        reset_used_percent=90,
        remaining_frozen_work=False,
        remaining_work_at_reset=True,
        next_stage_fit_at_reset=True,
    )

    decision = evaluate_progress(progress, _protocol(), pool)

    assert decision["stage"] == "P2_full"
    assert decision["decision"] == "admitted"


def test_receipt_hash_and_terminal_semantics_are_verified(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    progress = _progress(
        tmp_path,
        pool,
        _result_specs(1, candidates=0, public=0, deliveries=0),
        terminal_override="correct_delivery",
    )
    with pytest.raises(PilotContractError, match="terminal_status"):
        evaluate_progress(progress, _protocol(), pool)

    progress = _progress(
        tmp_path,
        pool,
        _result_specs(1, candidates=0, public=0, deliveries=0),
    )
    receipt_path = Path(progress["task_result_refs"][0]["path"])
    receipt_path.write_text("tampered", encoding="utf-8")
    with pytest.raises(PilotContractError, match="sha256"):
        evaluate_progress(progress, _protocol(), pool)


def test_post_p1_change_invalidates_version(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    progress = _progress(
        tmp_path,
        pool,
        _result_specs(5, candidates=5, public=4, deliveries=1),
        post_p1_changes=True,
    )

    decision = evaluate_progress(progress, _protocol(), pool)

    assert decision["decision"] == "version_invalidated"
    assert decision["reasons"] == ["POST_P1_CHANGE_REQUIRES_FRESH_P2_TASKS"]
