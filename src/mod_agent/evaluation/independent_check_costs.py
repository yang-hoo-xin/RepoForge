"""Normalize native-check costs after acceptance originals have been verified.

为什么要有它：计量原件有自己的身份和单位，不能信任外层复制的总数或借引用扩大读取权限。
"""

from __future__ import annotations

import math
import re
from pathlib import Path

RECEIPT_SCHEMA = "repository_independent_native_check_receipt_v1"
SDK_SCOPE = "independent_backend_run_build_test_invocations"


def cost_reference_identity(reference):
    if (not isinstance(reference, dict) or not isinstance(reference.get("path"), str)
            or not reference["path"] or not isinstance(reference.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", reference["sha256"])):
        return None
    try:
        return str(Path(reference["path"]).absolute()).casefold(), reference["sha256"]
    except (OSError, ValueError):
        return None


def read_independent_check_cost(*, verdict, verdict_ref, authoritative_contexts, subject, read_reference):
    """Use caller-scoped reads and result contexts selected by manifest bindings.

    为什么要有它：成本原件缺失只降低计量完整性，不应抹掉已经核验的业务结果。
    """
    references, issues, costs = [], [], []
    if verdict.get("verdict_kind") == "compilation_failed" and verdict.get("native_check_receipt_ref") is not None:
        references.append((verdict["native_check_receipt_ref"], True))
    for context in authoritative_contexts:
        if (context.get("schema_version") != "repository_independent_acceptance_result_v1"
                or context.get("status") != "independent_verdict_verified"
                or cost_reference_identity(context.get("verdict_ref")) != cost_reference_identity(verdict_ref)):
            continue
        if (cost_reference_identity(context.get("native_execution_ref")) != cost_reference_identity(subject["native_execution_ref"])
                or context.get("candidate_source_id") != subject["candidate_source_id"]
                or cost_reference_identity(context.get("selected_judge_ref")) != cost_reference_identity(subject["judge_ref"])):
            issues.append({"status": "unconfirmed_independent_cost", "reason": "COST_RESULT_SUBJECT_CHANGED"})
            continue
        if context.get("native_check_receipt_ref") is not None:
            references.append((context["native_check_receipt_ref"], False))
    seen = set()
    for reference, legacy_allowed in references:
        key = cost_reference_identity(reference)
        if key is not None and key in seen:
            continue
        seen.add(key)
        try:
            receipt, row = read_reference(reference)
            if row.get("status") != "verified" or not isinstance(receipt, dict) or key is None:
                raise ValueError("COST_RECEIPT_UNAVAILABLE")
            if cost_reference_identity(receipt.get("report_ref")) != cost_reference_identity(verdict.get("evaluator_result_ref")):
                raise ValueError("COST_REPORT_CHANGED")
            if receipt.get("schema_version") == RECEIPT_SCHEMA:
                if (any(cost_reference_identity(receipt.get(field)) != cost_reference_identity(expected) for field, expected in (
                        ("native_execution_ref", subject["native_execution_ref"]),
                        ("evaluator_ref", subject["judge_ref"]), ("execution_ref", verdict["execution_ref"])))
                        or receipt.get("candidate_ref") != subject["candidate_ref"]
                        or receipt.get("candidate_source_id") != subject["candidate_source_id"]
                        or receipt.get("sdk_runs_scope") != SDK_SCOPE):
                    raise ValueError("COST_RECEIPT_SUBJECT_CHANGED")
            elif not legacy_allowed or receipt.get("schema_version") is not None:
                raise ValueError("COST_RECEIPT_SCHEMA_UNSUPPORTED")
            # Legacy compile-failure receipts were already bound and revalidated by that verdict owner.
            # 为什么要有它：历史计量不补写新身份字段，仍沿其已验证dispatch/report关系消费。
            if (type(receipt.get("sdk_runs")) is not int or receipt["sdk_runs"] != 1
                    or type(receipt.get("model_calls")) is not int or receipt["model_calls"] != 0
                    or receipt.get("delivery_claim") is not False):
                raise ValueError("COST_INVOCATION_COUNT_UNCONFIRMED")
            seconds = receipt.get("seconds")
            interval_scope = receipt.get("seconds_scope")
            unknown = []
            try:
                valid_seconds = type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0
            except OverflowError:
                valid_seconds = False
            if not valid_seconds:
                seconds = None
                unknown.append("seconds")
            if not isinstance(interval_scope, str) or not interval_scope.strip():
                interval_scope = None
                unknown.append("seconds_scope")
            costs.append({"receipt_ref": reference, "report_ref": receipt["report_ref"],
                "sdk_runs": 1, "sdk_runs_scope": SDK_SCOPE, "seconds": seconds, "seconds_scope": interval_scope,
                "unknown_fields": unknown})
        except (OSError, ValueError, KeyError, TypeError) as error:
            issues.append({"status": "unconfirmed_independent_cost", "reason": str(error), "ref": reference})
    if not costs:
        return None, issues
    result = costs[0]
    # Same report means one invocation; incompatible interval claims remain unknown.
    # 为什么要有它：多份验收结果可复用同一原件，不同计时范围或冲突值不能被静默相加或择优。
    result["receipt_refs"] = [cost["receipt_ref"] for cost in costs]
    if any((cost["seconds"], cost["seconds_scope"]) != (result["seconds"], result["seconds_scope"]) for cost in costs):
        result.update(seconds=None, seconds_scope=None,
            unknown_fields=sorted(set([*result["unknown_fields"], "conflicting_check_intervals"])))
    return result, issues
