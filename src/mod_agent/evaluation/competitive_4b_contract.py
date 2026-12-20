"""Frozen protocol, evidence and task-pool contract for the 4B pilot."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from .benchmark_outcome_ledger import validate_evidence_reference

PROTOCOL_SCHEMA = "competitive-4b-pilot-protocol.v1"
POOL_SCHEMA = "competitive-4b-task-pool.v1"
EVALUATION_VERSION = "competitive-4b-pilot-v1"
BASELINE_COMMIT = "b3c69e371790b66e05510e2f5157efe5ecfa2045"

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
CAPABILITY_QUOTAS = {
    "localize_and_evidence": 10,
    "exact_edit_formation": 10,
    "cross_file_consistency": 10,
    "feedback_driven_repair": 10,
    "verification_and_delivery": 10,
}
DIFFICULTY_QUOTAS = {"easy": 15, "medium": 20, "hard": 15}
REQUIRED_CONTROLS = (
    "baseline_fails",
    "correct_patch_passes",
    "equivalent_patch_passes",
    "incorrect_patch_fails",
    "offline_reproducible",
)

_SOURCE_REVISION = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?\Z")
_GLOB_CHARS = frozenset("*?[]{}")
_TOP_LEVEL_PROTOCOL_KEYS = {
    "schema",
    "evaluation_version",
    "baseline_commit",
    "status",
    "models",
    "gates",
    "task_pool",
    "repair_metric",
    "claim_ceiling",
    "budget",
    "authority",
    "stop_conditions",
}
_DESIGN_TUPLE_KEYS = {
    "tuple_id",
    "family_id",
    "repository_id",
    "origin",
    "capability",
    "difficulty",
    "requires_feedback",
}
_QUALIFIED_TASK_KEYS = {
    "task_id",
    "family_id",
    "design_tuple_id",
    "repository_id",
    "source_revision",
    "source_manifest_ref",
    "origin",
    "capability",
    "difficulty",
    "requires_feedback",
    "is_canary",
    "allowed_paths",
    "public_prompt_ref",
    "public_checks_ref",
    "hidden_evaluator_ref",
    "creator_id",
    "verifier_id",
    "selector_id",
    "qualification_ref",
}
_QUALIFICATION_KEYS = {
    "schema",
    "evaluation_version",
    "task_id",
    "family_id",
    "source_revision",
    "creator_id",
    "verifier_id",
    "selector_id",
    "task_definition_sha256",
    "passed_controls",
    "solution_isolation_attested",
    "license_reviewed",
    "secret_scan_passed",
    "evidence_refs",
}
_POOL_KEYS = {
    "schema",
    "evaluation_version",
    "selection_ref",
    "designed_tuples",
    "qualified_tasks",
    "formal_task_ids",
    "reserve_task_ids",
}
_SELECTION_KEYS = {
    "schema",
    "evaluation_version",
    "pool_manifest_sha256",
    "formal_task_ids",
    "reserve_task_ids",
    "selection_frozen",
    "selected_before_model_output",
    "frozen_execution_config_ref",
    "evidence_refs",
}

_RULE_REASONS = {
    "PROTOCOL": "为什么要有它：冻结协议漂移时不能继续产生看似同版本的模型结果。",
    "POOL": "为什么要有它：题池必须在模型输出前证明分母、配额、身份和资格完整。",
    "IDENTITY": "为什么要有它：任务、源码、裁判和证据必须回到唯一不可混淆的身份。",
    "INDEPENDENCE": "为什么要有它：共享根因或补丁结构的变体不能膨胀独立任务数。",
    "QUOTA": "为什么要有它：仓库、来源、能力、难度和反馈配额防止容易题或单仓主导。",
    "ROLES": "为什么要有它：创建、验证和选择权分离能减少按结果选题与自我验收。",
    "CONTROL": "为什么要有它：基线、正确、等价、错误和离线控制共同证明题目可解且裁判有效。",
    "ORDER": "为什么要有它：固定顺序和完整前缀保证早停不会变成按成绩挑题。",
    "EVIDENCE": "为什么要有它：自由布尔值不能替代内容哈希绑定的真实原件。",
}


class PilotContractError(ValueError):
    """The frozen pilot contract is missing, inconsistent or has drifted."""


def fail(rule: str, detail: str) -> None:
    raise PilotContractError(f"{rule}: {detail} {_RULE_REASONS[rule]}")


def require_mapping(value: object, *, rule: str, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        fail(rule, f"{label} must be an object.")
    return value


def require_exact_keys(
    value: object,
    keys: set[str],
    *,
    rule: str,
    label: str,
) -> Mapping[str, Any]:
    row = require_mapping(value, rule=rule, label=label)
    if set(row) != keys:
        fail(rule, f"{label} keys must be exactly {sorted(keys)}.")
    return row


def _positive_int(value: object, *, rule: str, label: str) -> int:
    if type(value) is not int or value < 1:
        fail(rule, f"{label} must be a positive integer.")
    return value


def _require_why(row: Mapping[str, Any], *, label: str) -> None:
    why = row.get("why")
    if not isinstance(why, str) or not why.startswith("为什么要有它："):
        fail("PROTOCOL", f"{label}.why must state why the rule exists.")


def _exact_contract(actual: object, expected: object, *, label: str) -> None:
    if actual != expected:
        fail("PROTOCOL", f"{label} must remain frozen as {expected!r}; got {actual!r}.")


def read_reference_bytes(reference: object, *, label: str) -> bytes:
    """Read one local evidence reference and verify its content digest."""
    try:
        validate_evidence_reference(reference)
    except ValueError as exc:
        fail("EVIDENCE", f"{label} is not a valid local evidence reference: {exc}")
    row = require_mapping(reference, rule="EVIDENCE", label=label)
    path = Path(row["path"])
    if not path.is_file():
        fail("EVIDENCE", f"{label} path does not exist: {path}.")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != row["sha256"]:
        fail("EVIDENCE", f"{label} sha256 mismatch for {path}.")
    return raw


def read_json_reference(reference: object, *, label: str) -> Mapping[str, Any]:
    raw = read_reference_bytes(reference, label=label)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        fail("EVIDENCE", f"{label} must contain UTF-8 JSON: {exc}.")
    return require_mapping(payload, rule="EVIDENCE", label=f"{label} payload")


def verify_material_references(references: object, *, label: str) -> None:
    if not isinstance(references, list) or not references:
        fail("EVIDENCE", f"{label} must contain at least one evidence reference.")
    identities: set[tuple[str, str]] = set()
    for index, reference in enumerate(references):
        read_reference_bytes(reference, label=f"{label}[{index}]")
        row = require_mapping(reference, rule="EVIDENCE", label=f"{label}[{index}]")
        identity = (row["path"], row["sha256"])
        if identity in identities:
            fail("EVIDENCE", f"{label} repeats the same evidence reference.")
        identities.add(identity)


def _canonical_sha256(value: object) -> str:
    raw = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _task_definition_sha256(task: Mapping[str, Any]) -> str:
    definition = {key: value for key, value in task.items() if key != "qualification_ref"}
    return _canonical_sha256(definition)


def _pool_manifest_sha256(pool: Mapping[str, Any]) -> str:
    manifest = {key: value for key, value in pool.items() if key != "selection_ref"}
    return _canonical_sha256(manifest)


def _validate_models(models: object) -> None:
    row = require_exact_keys(
        models,
        {"A", "B", "B_plus"},
        rule="PROTOCOL",
        label="models",
    )
    arm_a = require_exact_keys(
        row["A"],
        {"model", "reasoning_effort", "role", "why"},
        rule="PROTOCOL",
        label="models.A",
    )
    for key, expected in {
        "model": "gpt-5.6-sol",
        "reasoning_effort": "high",
        "role": "mature_backend_route_reference",
    }.items():
        _exact_contract(arm_a[key], expected, label=f"models.A.{key}")
    _require_why(arm_a, label="models.A")

    arm_b = require_exact_keys(
        row["B"],
        {"model", "experience", "why"},
        rule="PROTOCOL",
        label="models.B",
    )
    for key, expected in {"model": "qwen3:4b-instruct", "experience": "disabled"}.items():
        _exact_contract(arm_b[key], expected, label=f"models.B.{key}")
    _require_why(arm_b, label="models.B")

    arm_b_plus = require_exact_keys(
        row["B_plus"],
        {"model", "experience", "why"},
        rule="PROTOCOL",
        label="models.B_plus",
    )
    for key, expected in {
        "model": "qwen3:4b-instruct",
        "experience": "frozen_qualified_only",
    }.items():
        _exact_contract(arm_b_plus[key], expected, label=f"models.B_plus.{key}")
    _require_why(arm_b_plus, label="models.B_plus")


def _validate_gates(gates: object) -> None:
    row = require_exact_keys(
        gates,
        {"P0", "P1", "P2"},
        rule="PROTOCOL",
        label="gates",
    )
    p0 = require_exact_keys(
        row["P0"],
        {"required_checks", "zero_tolerance", "why"},
        rule="PROTOCOL",
        label="gates.P0",
    )
    _exact_contract(p0["required_checks"], list(P0_CHECKS), label="P0.required_checks")
    _exact_contract(p0["zero_tolerance"], True, label="P0.zero_tolerance")
    _require_why(p0, label="gates.P0")

    p1 = require_exact_keys(
        row["P1"],
        {
            "task_count",
            "minimum_repositories",
            "included_in_P2",
            "post_observation_changes_allowed",
            "invalidation_requires_fresh_P2_tasks",
            "why",
        },
        rule="PROTOCOL",
        label="gates.P1",
    )
    for key, expected in {
        "task_count": 5,
        "minimum_repositories": 3,
        "included_in_P2": True,
        "post_observation_changes_allowed": False,
        "invalidation_requires_fresh_P2_tasks": True,
    }.items():
        _exact_contract(p1[key], expected, label=f"P1.{key}")
    _require_why(p1, label="gates.P1")

    p2 = require_exact_keys(
        row["P2"],
        {
            "pass_at",
            "early_checkpoint_tasks",
            "full_tasks",
            "task_timeout_seconds",
            "max_no_effect_transport_retries",
            "forecast_only_checkpoints",
            "early_reject",
            "admit",
            "why",
        },
        rule="PROTOCOL",
        label="gates.P2",
    )
    for key, expected in {
        "pass_at": 1,
        "early_checkpoint_tasks": 20,
        "full_tasks": 50,
        "task_timeout_seconds": 1800,
        "max_no_effect_transport_retries": 2,
        "forecast_only_checkpoints": [10, 20, 30],
    }.items():
        _exact_contract(p2[key], expected, label=f"P2.{key}")
    for name, expected in {
        "early_reject": {
            "minimum_candidates": 10,
            "minimum_public_checks_passed": 8,
            "minimum_correct_deliveries": 1,
            "critical_failures_allowed": 0,
        },
        "admit": {
            "minimum_candidates": 40,
            "minimum_public_checks_passed": 35,
            "minimum_correct_deliveries": 5,
            "critical_failures_allowed": 0,
        },
    }.items():
        threshold = require_exact_keys(
            p2[name],
            {*expected, "why"},
            rule="PROTOCOL",
            label=f"P2.{name}",
        )
        for key, value in expected.items():
            _exact_contract(threshold[key], value, label=f"P2.{name}.{key}")
        _require_why(threshold, label=f"P2.{name}")
    _require_why(p2, label="gates.P2")


def _validate_task_pool_protocol(pool: object) -> None:
    row = require_exact_keys(
        pool,
        {
            "minimum_designed_tuples",
            "minimum_qualified_tasks",
            "minimum_qualified_independent_families",
            "formal_tasks",
            "minimum_real_tasks",
            "maximum_mutation_tasks",
            "minimum_repositories",
            "maximum_tasks_per_repository",
            "capability_quotas",
            "difficulty_quotas",
            "minimum_feedback_tasks",
            "minimum_reserve_tasks",
            "creator_verifier_selector_must_differ",
            "required_controls",
            "mutation_independence_rule",
            "why",
        },
        rule="PROTOCOL",
        label="task_pool",
    )
    expected = {
        "minimum_designed_tuples": 100,
        "minimum_qualified_tasks": 75,
        "minimum_qualified_independent_families": 75,
        "formal_tasks": 50,
        "minimum_real_tasks": 35,
        "maximum_mutation_tasks": 15,
        "minimum_repositories": 5,
        "maximum_tasks_per_repository": 10,
        "capability_quotas": CAPABILITY_QUOTAS,
        "difficulty_quotas": DIFFICULTY_QUOTAS,
        "minimum_feedback_tasks": 10,
        "minimum_reserve_tasks": 1,
        "creator_verifier_selector_must_differ": True,
        "required_controls": list(REQUIRED_CONTROLS),
        "mutation_independence_rule": (
            "A mutation counts as an independent task only when root cause, target behavior "
            "and independent acceptance are all distinct; related mutations share one family_id."
        ),
    }
    for key, value in expected.items():
        _exact_contract(row[key], value, label=f"task_pool.{key}")
    _require_why(row, label="task_pool")


def _validate_repair_and_claims(protocol: Mapping[str, Any]) -> None:
    repair = require_exact_keys(
        protocol["repair_metric"],
        {
            "K",
            "k",
            "minimum_K_for_interpretation",
            "minimum_admitted_rechecks",
            "minimum_k_for_interpretation",
            "separate_failure_types",
            "why",
        },
        rule="PROTOCOL",
        label="repair_metric",
    )
    for key, expected in {
        "K": (
            "Every eligible attempt that received a diagnostic public counterexample and retained "
            "continuation authority, including no change, repeated error and rejected revision."
        ),
        "k": (
            "An eligible attempt in K that produced a code revision and passed the matching "
            "compilation or business acceptance."
        ),
        "minimum_K_for_interpretation": 10,
        "minimum_admitted_rechecks": 5,
        "minimum_k_for_interpretation": 2,
        "separate_failure_types": ["compilation", "business"],
    }.items():
        _exact_contract(repair[key], expected, label=f"repair_metric.{key}")
    _require_why(repair, label="repair_metric")

    claims = require_exact_keys(
        protocol["claim_ceiling"],
        {"P2_50", "integration_12x3", "internal_120x3", "external_gate3", "why"},
        rule="PROTOCOL",
        label="claim_ceiling",
    )
    for key, expected in {
        "P2_50": "multi_repository_model_prequalification",
        "integration_12x3": "end_to_end_integration_pilot",
        "internal_120x3": "paired_internal_operational_evaluation",
        "external_gate3": "300_to_500_plus_independent_tasks_or_full_named_benchmark",
    }.items():
        _exact_contract(claims[key], expected, label=f"claim_ceiling.{key}")
    _require_why(claims, label="claim_ceiling")


def _validate_budget_and_authority(protocol: Mapping[str, Any]) -> None:
    budget = require_exact_keys(
        protocol["budget"],
        {
            "overnight_seconds",
            "real_model_and_sdk_concurrency",
            "paid_product_api_budget",
            "shared_credit_cap",
            "automatic_model_download_allowed",
            "same_platform_failure_pause_count",
            "free_banked_reset",
            "why",
        },
        rule="PROTOCOL",
        label="budget",
    )
    for key, expected in {
        "overnight_seconds": 28800,
        "real_model_and_sdk_concurrency": 1,
        "paid_product_api_budget": 0,
        "shared_credit_cap": 10000,
        "automatic_model_download_allowed": False,
        "same_platform_failure_pause_count": 3,
    }.items():
        _exact_contract(budget[key], expected, label=f"budget.{key}")
    reset = require_exact_keys(
        budget["free_banked_reset"],
        {
            "maximum_uses",
            "minimum_used_percent",
            "requires_remaining_frozen_work",
            "requires_complete_next_stage_time",
            "paid_instant_reset_allowed",
            "why",
        },
        rule="PROTOCOL",
        label="budget.free_banked_reset",
    )
    for key, expected in {
        "maximum_uses": 1,
        "minimum_used_percent": 90,
        "requires_remaining_frozen_work": True,
        "requires_complete_next_stage_time": True,
        "paid_instant_reset_allowed": False,
    }.items():
        _exact_contract(reset[key], expected, label=f"free_banked_reset.{key}")
    _require_why(reset, label="budget.free_banked_reset")
    _require_why(budget, label="budget")

    authority = require_exact_keys(
        protocol["authority"],
        {"automatic", "human_controlled", "why"},
        rule="PROTOCOL",
        label="authority",
    )
    _exact_contract(
        authority["automatic"],
        [
            "local_reversible_edit",
            "focused_test",
            "versioned_evidence_write",
            "local_commit",
            "public_source_download",
            "registered_dependency_download",
            "registered_model_run_after_admission",
        ],
        label="authority.automatic",
    )
    _exact_contract(
        authority["human_controlled"],
        [
            "push",
            "pull_request",
            "merge",
            "deployment",
            "issue_close_without_terminal_evidence",
            "purchase",
            "api_key_billing",
            "secret_handling",
            "private_source_upload",
            "hidden_answer_access_or_disclosure",
            "permission_expansion",
            "threshold_reduction",
            "model_replacement",
            "formal_task_replacement",
        ],
        label="authority.human_controlled",
    )
    _require_why(authority, label="authority")

    stops = protocol["stop_conditions"]
    if not isinstance(stops, list) or len(stops) != 4:
        fail("PROTOCOL", "stop_conditions must contain four frozen rules.")
    expected_ids = (
        "critical_protocol_failure",
        "three_same_platform_failures",
        "budget_or_eight_hour_boundary",
        "p2_early_reject",
    )
    for index, expected_id in enumerate(expected_ids):
        stop = require_exact_keys(
            stops[index],
            {"id", "why"},
            rule="PROTOCOL",
            label=f"stop_conditions[{index}]",
        )
        _exact_contract(stop["id"], expected_id, label=f"stop_conditions[{index}].id")
        _require_why(stop, label=f"stop_conditions[{index}]")


def validate_protocol(protocol: object) -> None:
    """Fail closed unless every decision-bearing field matches frozen v1."""
    row = require_exact_keys(
        protocol,
        _TOP_LEVEL_PROTOCOL_KEYS,
        rule="PROTOCOL",
        label="Protocol",
    )
    _exact_contract(row["schema"], PROTOCOL_SCHEMA, label="schema")
    _exact_contract(row["evaluation_version"], EVALUATION_VERSION, label="evaluation_version")
    _exact_contract(row["baseline_commit"], BASELINE_COMMIT, label="baseline_commit")
    _exact_contract(row["status"], "protocol_frozen", label="status")
    _validate_models(row["models"])
    _validate_gates(row["gates"])
    _validate_task_pool_protocol(row["task_pool"])
    _validate_repair_and_claims(row)
    _validate_budget_and_authority(row)


def _safe_relative_path(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        fail("IDENTITY", f"{label} allowed_paths must use non-empty POSIX relative paths.")
    posix = PurePosixPath(value)
    windows = PureWindowsPath(value)
    if (
        posix.is_absolute()
        or windows.drive
        or ".." in posix.parts
        or "." in posix.parts
        or posix.as_posix() != value
        or any(char in value for char in _GLOB_CHARS)
    ):
        fail("IDENTITY", f"{label} allowed_paths contains an unsafe or non-canonical path.")
    return value


def _validate_design_tuple(value: object, *, index: int) -> Mapping[str, Any]:
    row = require_exact_keys(
        value,
        _DESIGN_TUPLE_KEYS,
        rule="POOL",
        label=f"designed_tuples[{index}]",
    )
    for key in ("tuple_id", "family_id", "repository_id"):
        if not isinstance(row[key], str) or not row[key].strip():
            fail("IDENTITY", f"designed_tuples[{index}].{key} must be non-empty.")
    if row["origin"] not in {"real", "mutation"}:
        fail("POOL", f"designed_tuples[{index}].origin must be real or mutation.")
    if row["capability"] not in CAPABILITY_QUOTAS:
        fail("QUOTA", f"designed_tuples[{index}].capability is not frozen.")
    if row["difficulty"] not in DIFFICULTY_QUOTAS:
        fail("QUOTA", f"designed_tuples[{index}].difficulty is not frozen.")
    if type(row["requires_feedback"]) is not bool:
        fail("POOL", f"designed_tuples[{index}].requires_feedback must be a boolean.")
    return row


def _validate_qualification_receipt(
    task: Mapping[str, Any],
    *,
    index: int,
) -> None:
    receipt = require_exact_keys(
        read_json_reference(
            task["qualification_ref"],
            label=f"qualified_tasks[{index}].qualification_ref",
        ),
        _QUALIFICATION_KEYS,
        rule="CONTROL",
        label=f"qualification receipt {task['task_id']}",
    )
    if receipt["schema"] != "competitive-4b-task-qualification.v1":
        fail("CONTROL", f"{task['task_id']} qualification schema is unsupported.")
    if receipt["evaluation_version"] != EVALUATION_VERSION:
        fail("CONTROL", f"{task['task_id']} qualification evaluation_version drifted.")
    for key in (
        "task_id",
        "family_id",
        "source_revision",
        "creator_id",
        "verifier_id",
        "selector_id",
    ):
        if receipt[key] != task[key]:
            fail("CONTROL", f"{task['task_id']} qualification {key} does not match the pool.")
    if receipt["task_definition_sha256"] != _task_definition_sha256(task):
        fail("CONTROL", f"{task['task_id']} qualification task definition has changed.")
    if receipt["passed_controls"] != list(REQUIRED_CONTROLS):
        fail("CONTROL", f"{task['task_id']} did not pass every frozen control.")
    for key in ("solution_isolation_attested", "license_reviewed", "secret_scan_passed"):
        if receipt[key] is not True:
            fail("CONTROL", f"{task['task_id']} qualification {key} must be true.")
    verify_material_references(
        receipt["evidence_refs"],
        label=f"{task['task_id']} qualification evidence_refs",
    )


def _validate_qualified_task(
    value: object,
    *,
    index: int,
    designed: Mapping[str, Mapping[str, Any]],
) -> Mapping[str, Any]:
    row = require_exact_keys(
        value,
        _QUALIFIED_TASK_KEYS,
        rule="POOL",
        label=f"qualified_tasks[{index}]",
    )
    for key in (
        "task_id",
        "family_id",
        "design_tuple_id",
        "repository_id",
        "creator_id",
        "verifier_id",
        "selector_id",
    ):
        if not isinstance(row[key], str) or not row[key].strip():
            fail("IDENTITY", f"qualified_tasks[{index}].{key} must be non-empty.")
    design = designed.get(row["design_tuple_id"])
    if design is None:
        fail("POOL", f"qualified task {row['task_id']} has no designed tuple.")
    for key in (
        "family_id",
        "repository_id",
        "origin",
        "capability",
        "difficulty",
        "requires_feedback",
    ):
        if row[key] != design[key]:
            fail("POOL", f"qualified task {row['task_id']} drifted from designed tuple {key}.")
    if _SOURCE_REVISION.fullmatch(str(row["source_revision"])) is None:
        fail("IDENTITY", f"{row['task_id']}.source_revision must be a 40- or 64-character hash.")
    for key in (
        "source_manifest_ref",
        "public_prompt_ref",
        "public_checks_ref",
        "hidden_evaluator_ref",
    ):
        read_reference_bytes(row[key], label=f"{row['task_id']}.{key}")
    if type(row["is_canary"]) is not bool:
        fail("POOL", f"{row['task_id']}.is_canary must be a boolean.")
    paths = row["allowed_paths"]
    if not isinstance(paths, list) or not paths:
        fail("IDENTITY", f"{row['task_id']}.allowed_paths must be non-empty.")
    normalized = [
        _safe_relative_path(path, label=f"{row['task_id']}.allowed_paths")
        for path in paths
    ]
    if len(normalized) != len(set(normalized)):
        fail("IDENTITY", f"{row['task_id']}.allowed_paths must be unique.")
    _validate_qualification_receipt(row, index=index)
    return row


def selected_formal_tasks(pool: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return formal tasks in their frozen execution order."""
    by_id = {task["task_id"]: task for task in pool["qualified_tasks"]}
    return [by_id[task_id] for task_id in pool["formal_task_ids"]]


def _validate_selection_receipt(pool: Mapping[str, Any]) -> Mapping[str, Any]:
    receipt = require_exact_keys(
        read_json_reference(pool["selection_ref"], label="selection_ref"),
        _SELECTION_KEYS,
        rule="CONTROL",
        label="pool selection receipt",
    )
    if receipt["schema"] != "competitive-4b-pool-selection.v1":
        fail("CONTROL", "Pool selection receipt schema is unsupported.")
    if receipt["evaluation_version"] != EVALUATION_VERSION:
        fail("CONTROL", "Pool selection receipt evaluation_version drifted.")
    if receipt["pool_manifest_sha256"] != _pool_manifest_sha256(pool):
        fail("CONTROL", "Pool selection receipt does not match the frozen pool manifest.")
    if (
        receipt["formal_task_ids"] != pool["formal_task_ids"]
        or receipt["reserve_task_ids"] != pool["reserve_task_ids"]
    ):
        fail("CONTROL", "Pool selection receipt task order does not match the pool.")
    if receipt["selection_frozen"] is not True or receipt["selected_before_model_output"] is not True:
        fail("CONTROL", "Pool selection receipt must predate all model output.")
    read_reference_bytes(
        receipt["frozen_execution_config_ref"],
        label="pool selection receipt frozen_execution_config_ref",
    )
    verify_material_references(
        receipt["evidence_refs"],
        label="pool selection receipt evidence_refs",
    )
    return receipt


def selected_execution_config_reference(pool: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the verified execution configuration frozen by pool selection."""
    return _validate_selection_receipt(pool)["frozen_execution_config_ref"]


def validate_task_pool(pool: object, protocol: object) -> dict[str, int]:
    """Validate actual design and qualification manifests, not reported counts."""
    validate_protocol(protocol)
    row = require_exact_keys(pool, _POOL_KEYS, rule="POOL", label="Task pool")
    if row["schema"] != POOL_SCHEMA or row["evaluation_version"] != EVALUATION_VERSION:
        fail("POOL", "Task pool schema and evaluation_version must match the protocol.")
    contract = protocol["task_pool"]

    tuples = row["designed_tuples"]
    if not isinstance(tuples, list) or len(tuples) < contract["minimum_designed_tuples"]:
        fail("POOL", "The actual designed tuple manifest is below the frozen minimum.")
    validated_tuples = [_validate_design_tuple(value, index=index) for index, value in enumerate(tuples)]
    tuple_ids = [value["tuple_id"] for value in validated_tuples]
    if len(tuple_ids) != len(set(tuple_ids)):
        fail("IDENTITY", "designed tuple_id values must be unique.")
    designed = {value["tuple_id"]: value for value in validated_tuples}

    qualified = row["qualified_tasks"]
    if not isinstance(qualified, list) or len(qualified) < contract["minimum_qualified_tasks"]:
        fail("POOL", "The actual qualified task manifest is below the frozen minimum.")
    validated = [
        _validate_qualified_task(value, index=index, designed=designed)
        for index, value in enumerate(qualified)
    ]
    task_ids = [task["task_id"] for task in validated]
    if len(task_ids) != len(set(task_ids)):
        fail("IDENTITY", "qualified task_id values must be unique.")
    qualified_families = [task["family_id"] for task in validated]
    if len(set(qualified_families)) < contract["minimum_qualified_independent_families"]:
        fail("INDEPENDENCE", "The qualified family_id manifest is below the frozen minimum.")
    by_id = {task["task_id"]: task for task in validated}

    creators = {task["creator_id"] for task in validated}
    verifiers = {task["verifier_id"] for task in validated}
    selectors = {task["selector_id"] for task in validated}
    if creators & verifiers or creators & selectors or verifiers & selectors:
        fail("ROLES", "Creator, verifier and selector identity sets must be globally disjoint.")

    formal_ids = row["formal_task_ids"]
    reserve_ids = row["reserve_task_ids"]
    if (
        not isinstance(formal_ids, list)
        or len(formal_ids) != contract["formal_tasks"]
        or len(formal_ids) != len(set(formal_ids))
        or any(task_id not in by_id for task_id in formal_ids)
    ):
        fail("POOL", "formal_task_ids must select exactly 50 unique qualified tasks.")
    if (
        not isinstance(reserve_ids, list)
        or len(reserve_ids) < contract["minimum_reserve_tasks"]
        or len(reserve_ids) != len(set(reserve_ids))
        or any(task_id not in by_id for task_id in reserve_ids)
    ):
        fail("POOL", "reserve_task_ids must select the frozen minimum of unique qualified tasks.")
    if set(formal_ids) & set(reserve_ids):
        fail("IDENTITY", "Formal and reserve task_id values cannot overlap.")
    _validate_selection_receipt(row)

    formal = [by_id[task_id] for task_id in formal_ids]
    reserves = [by_id[task_id] for task_id in reserve_ids]
    selected = formal + reserves
    family_ids = [task["family_id"] for task in selected]
    if len(family_ids) != len(set(family_ids)):
        fail("INDEPENDENCE", "Formal and reserve family_id values must be globally unique.")
    if any(task["is_canary"] for task in reserves):
        fail("ORDER", "Reserve tasks cannot be P1 canaries.")

    repositories = Counter(task["repository_id"] for task in formal)
    if len(repositories) < contract["minimum_repositories"]:
        fail("QUOTA", "Formal pool has too few repositories.")
    overweight = {
        repository: count
        for repository, count in repositories.items()
        if count > contract["maximum_tasks_per_repository"]
    }
    if overweight:
        fail("QUOTA", f"Formal repository concentration exceeds the limit: {overweight}.")
    origins = Counter(task["origin"] for task in formal)
    if origins["real"] < contract["minimum_real_tasks"]:
        fail("QUOTA", "Formal pool has too few real tasks.")
    if origins["mutation"] > contract["maximum_mutation_tasks"]:
        fail("QUOTA", "Formal pool has too many mutation tasks.")
    if dict(Counter(task["capability"] for task in formal)) != dict(
        contract["capability_quotas"]
    ):
        fail("QUOTA", "Formal capability quotas drifted.")
    if dict(Counter(task["difficulty"] for task in formal)) != dict(
        contract["difficulty_quotas"]
    ):
        fail("QUOTA", "Formal difficulty quotas drifted.")
    feedback_tasks = sum(task["requires_feedback"] for task in formal)
    if feedback_tasks < contract["minimum_feedback_tasks"]:
        fail("QUOTA", "Formal pool has too few feedback tasks.")

    p1 = protocol["gates"]["P1"]
    canaries = [task for task in formal if task["is_canary"]]
    if len(canaries) != p1["task_count"]:
        fail("ORDER", "P1 canary count does not match the frozen protocol.")
    if any(not task["is_canary"] for task in formal[: p1["task_count"]]):
        fail("ORDER", "The first fixed tasks must be exactly the P1 canaries.")
    if any(task["is_canary"] for task in formal[p1["task_count"] :]):
        fail("ORDER", "Only the fixed P1 prefix can be marked canary.")
    if any(task["origin"] != "real" for task in canaries):
        fail("QUOTA", "Every P1 canary must be a real task.")
    if len({task["repository_id"] for task in canaries}) < p1["minimum_repositories"]:
        fail("QUOTA", "P1 canaries cover too few repositories.")

    return {
        "designed_tuples": len(validated_tuples),
        "qualified_tasks": len(validated),
        "formal_tasks": len(formal),
        "reserve_tasks": len(reserves),
        "independent_families": len(set(family_ids)),
        "repositories": len(repositories),
        "real_tasks": origins["real"],
        "mutation_tasks": origins["mutation"],
        "feedback_tasks": feedback_tasks,
        "canary_tasks": len(canaries),
    }
