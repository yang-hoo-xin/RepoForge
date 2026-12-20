"""Bounded public observations with retained, readable original details.

为什么要有它：失败名称和反例必须到达模型，完整来源仍受候选身份与公开报告范围约束。
"""
from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path

from src.mod_agent.model_qualification import read_bound_json


def _bounded(value, limit):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
    if len(text) <= limit:
        return deepcopy(value)
    return {"preview": text[:limit], "truncated": True, "total_chars": len(text)}


def _locations(details, source_root):
    root = Path(source_root).resolve()
    rows = []
    for match in re.finditer(r"(?:\bin\s+)([^\r\n]+?):line\s+(\d+)", details):
        path = Path(match.group(1).strip())
        if not path.is_absolute():
            continue
        resolved = path.resolve()
        if resolved.is_relative_to(root) and resolved.is_file():
            row = {"path": resolved.relative_to(root).as_posix(), "line": int(match.group(2)),
                "origin": "reported_public_stack_trace"}
            if row not in rows:
                rows.append(row)
    return rows[:8]


def project_failed_checks(checks, *, raw_report_ref, source_root):
    result = []
    for row in checks:
        if row["passed"]:
            continue
        projected = {"check_id": row["check_id"], "expected": _bounded(row["expected"], 2000),
            "observed": {"actual": _bounded(row["actual"], 2000), "passed": False},
            "raw_report_ref": deepcopy(raw_report_ref)}
        if "name" in row:
            projected["test_name"] = _bounded(row["name"], 1000)
        if "details" in row:
            details = row["details"]
            projected.update(details=details[:2000], details_truncated=len(details) > 2000,
                details_total_chars=len(details), source_locations=_locations(details, source_root))
        result.append(projected)
    return result


def failed_checks_text(checks):
    return json.dumps([row for row in checks if not row["passed"]], ensure_ascii=False, sort_keys=True, indent=2)


COMPILER_FEEDBACK_VERSION = "first_error_v1"


def compiler_failure_feedback(verification_ref):
    """Expose one actionable public compiler error. Keep the original diagnostics available for paged reads."""
    verification = read_bound_json(verification_ref)
    observations = verification["observations"]
    if len(observations) != 1 or observations[0].get("check_id") != "repository_compilation":
        return None
    observation = observations[0]
    diagnostics = observation["observed"].get("diagnostics", [])
    errors = [row for row in diagnostics if isinstance(row, dict) and row.get("severity") == "error"]
    if not errors:
        return None
    root = Path(verification["source_root"])
    sources = {item["path"] for item in verification["source_inputs"]}
    first = errors[0]
    file = None
    for error in errors:
        if not error.get("file") or not isinstance(error.get("line"), int) or error["line"] <= 0:
            continue
        path = Path(error["file"])
        if path.is_relative_to(root):
            path = path.relative_to(root)
        if path.as_posix() in sources:
            first, file = error, path.as_posix()
            break
    summary = {key: first[key] for key in ("severity", "code") if key in first}
    if file is not None:
        summary.update(file=file, line=first["line"])
        if first.get("column") is not None:
            summary["column"] = first["column"]
    message = str(first.get("message", "")).replace(str(root) + "/", "").replace(str(root) + "\\", "")
    raw = message.encode("utf-8")
    summary["message"] = raw[:512].decode("utf-8", errors="ignore")
    if len(raw) > 512:
        summary["message_truncated"] = True
    # 为什么要有它：先送达同一候选的可定位错误；完整公开诊断可按已有反馈引用分页读取。
    observed = {"status": observation["observed"]["status"], "diagnostics": [summary],
        "original_diagnostic_count": len(diagnostics), "diagnostics_truncated": len(diagnostics) > 1}
    return {"text": json.dumps(observations, ensure_ascii=False, sort_keys=True, indent=2),
        "observations": [{"check_id": observation["check_id"], "expected": observation["expected"], "observed": observed}]}


def project_compilation_observations(observations, *, raw_report_ref):
    """Deduplicate complete compiler diagnostics in the model-facing copy only.

    为什么要有它：构建摘要可能重复打印诊断，模型需要独特错误、出现次数和原件来源，原报告仍保留全部记录。
    """
    projected = deepcopy(observations)
    for observation in projected:
        if not isinstance(observation, dict) or observation.get("check_id") != "repository_compilation":
            continue
        observed = observation.get("observed")
        diagnostics = observed.get("diagnostics") if isinstance(observed, dict) else None
        if not isinstance(diagnostics, list) or not diagnostics or not all(isinstance(row, dict) for row in diagnostics):
            continue
        positions, unique, occurrences = {}, [], []
        for diagnostic in diagnostics:
            identity = json.dumps(diagnostic, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            if identity in positions:
                occurrences[positions[identity]] += 1
            else:
                positions[identity] = len(unique)
                unique.append(diagnostic)
                occurrences.append(1)
        if len(unique) == len(diagnostics):
            continue
        observed["diagnostics"] = unique
        observed["diagnostic_occurrences"] = occurrences
        observed["original_diagnostic_count"] = len(diagnostics)
        observation.setdefault("raw_report_ref", deepcopy(raw_report_ref))
    return projected


def public_test_execution_summary(report):
    # 为什么要有它：模型可见跳过与实际执行的区别，但跳过不是通过或用于指导修复的失败反例。
    metadata = report.get("test_execution_metadata")
    if not metadata:
        return {}
    return {"test_execution_summary": {"counts": deepcopy(metadata["counts"]),
        "skipped_status": "not_executed_not_passed", "report_ref": deepcopy(metadata["report_ref"]),
        "counter_discrepancies": deepcopy(metadata["counter_discrepancies"])}}


def validated_public_checks(reference):
    """Reparse existing public originals; no invented details or rerun.

    为什么要有它：旧报告重投影也要核验源码、固定输入及真实测试原件，不能只信汇总状态。
    """
    from src.mod_agent.domain.csharp_repository_backend import (
        CSharpRepositoryProfile,
        _snapshot,
        read_repository_tests,
        validate_diagnostic_integrity,
    )
    from src.mod_agent.domain.full_project_compilation import _ref

    report = read_bound_json(reference)
    profile = CSharpRepositoryProfile(report["profile_ref"])
    source = Path(report["source_root"]).resolve(strict=True)
    profile.verify_fixed_inputs(source, report["fixed_inputs"])
    if _snapshot(source) != report["source_inputs"]:
        raise ValueError("PUBLIC_FEEDBACK_SOURCE_CHANGED")
    execution = report["test_execution"]
    compilation = read_bound_json(report["compilation_report_ref"])
    if (report.get("execution_origin") != "executed" or report.get("status") not in {"passed", "behavior_failed"}
            or report["build_execution"].get("restore_exit_code") != 0
            or report["build_execution"].get("build_exit_code") != 0
            or compilation.get("source_inputs") != report["source_inputs"]
            or not report.get("built_artifact_refs")
            or compilation.get("built_artifact_refs") != report["built_artifact_refs"]
            or any(_ref(row["path"]) != row for row in report["built_artifact_refs"])
            or execution.get("exit_code") not in (0, 1)):
        raise ValueError("PUBLIC_FEEDBACK_EXECUTION_UNCONFIRMED")
    raw = execution.get("report_ref")
    if execution.get("status") != "executed" or not raw:
        raise ValueError("PUBLIC_FEEDBACK_TESTS_NOT_EXECUTED")
    path = Path(raw["path"]).resolve(strict=True)
    if not path.is_relative_to(Path(reference["path"]).parent / "test-output") or _ref(path) != raw:
        raise ValueError("PUBLIC_FEEDBACK_REPORT_CHANGED")
    checks, _ = read_repository_tests(path, profile.data, report=report)
    if checks != report["checks"]:
        raise ValueError("PUBLIC_FEEDBACK_CHECKS_CHANGED")
    if report["verification_summary"] != {"checks": len(checks), "failed_checks": sum(not row["passed"] for row in checks),
            "executions": 1, "test_command_executed": True}:
        raise ValueError("PUBLIC_FEEDBACK_SUMMARY_CHANGED")
    if report.get("integrity_ref"):
        integrity = read_bound_json(report["integrity_ref"])
        if integrity.get("status") != "validated":
            raise ValueError("PUBLIC_FEEDBACK_INTEGRITY_UNCONFIRMED")
    validate_diagnostic_integrity(report, profile_ref=profile.reference)
    return report, checks


def project_saved_candidate_failure(*, report_ref, state, candidate_ref, original_execution_ref=None):
    from src.mod_agent.task_agent_execution import _worker_binding

    if original_execution_ref is None:
        raise ValueError("PUBLIC_FEEDBACK_ORIGINAL_EXECUTION_REQUIRED")
    native = read_bound_json(original_execution_ref)
    if (native.get("schema_version") != "task-agent-product-execution.v2"
            or native.get("task_contract_ref") != state.contract_ref or native.get("candidate_ref") != candidate_ref):
        raise ValueError("PUBLIC_FEEDBACK_ORIGINAL_BINDING_CHANGED")
    binding = native["worker_binding"]
    worker_ref = binding["configuration_ref"]
    if _worker_binding(worker_ref) != binding:
        raise ValueError("PUBLIC_FEEDBACK_WORKER_CHANGED")
    selected = read_bound_json(worker_ref)["behavior_evaluator"]
    if (selected["factory_name"] != "make_csharp_repository_evaluator"
            or selected["kwargs"]["profile_ref"] != state.contract["execution_profile_ref"]):
        raise ValueError("PUBLIC_FEEDBACK_ORIGINAL_PROFILE_CHANGED")
    candidate = state.validate_candidate(candidate_ref)
    report, checks = validated_public_checks(report_ref)
    # 为什么要有它：公开来源由原任务冻结的完整输入集合界定，不能让报告自带的额外测试进入反馈。
    frozen = selected["kwargs"]["expected_fixed_inputs"]
    if (report["fixed_inputs"] != frozen
            or set(row["path"] for row in report["source_inputs"]) != set(frozen["source_paths"])):
        raise ValueError("PUBLIC_FEEDBACK_INPUTS_CHANGED")
    if report["profile_ref"] != state.contract["execution_profile_ref"]:
        raise ValueError("PUBLIC_FEEDBACK_PROFILE_CHANGED")
    source = Path(report["source_root"])
    if any((source / path).read_bytes() != text.encode("utf-8")
           for path, text in state.materialize(candidate_ref).items()):
        raise ValueError("PUBLIC_FEEDBACK_CANDIDATE_CHANGED")
    failed = project_failed_checks(checks, raw_report_ref=report["test_execution"]["report_ref"], source_root=source)
    return {"candidate_ref": candidate_ref, "candidate_source_id": candidate["candidate_source_id"],
        **({"test_execution_metadata": report["test_execution_metadata"]}
           if "test_execution_metadata" in report else {}),
        "report_ref": report_ref, "observations": failed[:8], "failed_checks": len(failed),
        "observations_truncated": len(failed) > 8, "complete_public_details": failed_checks_text(checks),
        "scope": "saved_public_report_projection_not_model_execution_or_delivery"}
