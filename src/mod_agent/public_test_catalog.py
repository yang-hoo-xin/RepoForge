"""Bounded, read-only views over native public test discovery and its registered test IDs."""

import re

from src.mod_agent.public_failure_feedback import compiler_failure_feedback
from src.mod_agent.task_agent_v2_experiments import ExperimentRejectedError

PAGED_CATALOG = "registered_method_pages_v1"
FEEDBACK_SCHEMA = "task-agent-test-discovery-feedback.v2"


def catalog_page(state, catalog_ref, *, query=None, offset=0):
    if not isinstance(catalog_ref, str) or not re.fullmatch(
        r"v2/test-catalog/[0-9a-f]{64}\.json", catalog_ref
    ):
        raise ExperimentRejectedError("CATALOG_REFERENCE_INVALID")
    try:
        catalog = state.load(catalog_ref)
    except FileNotFoundError as exc:
        raise ExperimentRejectedError("CATALOG_REFERENCE_NOT_FOUND") from exc
    if (
        catalog.get("schema") != "task-agent-test-catalog.v2"
        or catalog.get("task_contract_ref") != state.contract_ref
    ):
        raise ExperimentRejectedError("CATALOG_TASK_MISMATCH")
    if (
        type(offset) is not int
        or offset < 0
        or (query is not None and (not isinstance(query, str) or not 1 <= len(query) <= 160))
    ):
        raise ExperimentRejectedError("CATALOG_PAGE_ARGUMENTS_INVALID")
    needle = (query or "").casefold()
    matches = [row for row in catalog["entries"] if needle in row["method_group"].casefold()]
    entries = []
    for row in matches[offset : offset + 8]:
        group = row["method_group"].encode("utf-8")
        entry = {"test_id": row["test_id"], "observed_cases": row["observed_cases"]}
        if len(group) <= 320:
            entry["method_group"] = row["method_group"]
        else:
            entry["method_group_prefix"] = group[:320].decode("utf-8", errors="ignore")
        entries.append(entry)
    end = offset + len(entries)
    return {
        "schema": "task-agent-test-catalog-page.v2",
        "catalog_ref": catalog_ref,
        "selection_available": catalog["selection_available"],
        "selection_scope": "all_parameter_cases_in_method_group",
        "total_groups": len(catalog["entries"]),
        "matching_groups": len(matches),
        "entries": entries,
        "unselectable_check_count": len(catalog["unselectable_check_ids"]),
        "offset": offset,
        "next_offset": end if end < len(matches) else None,
        "grants_acceptance": False,
    }


def discovery_receipt_summary(original, result_ref):
    observed = original.get("observations", {})
    summary = {
        k: original[k] for k in ("status", "executed", "grants_acceptance", "verification_scope")
    }
    summary.update(
        result_ref=result_ref, source_revision_ref=original["request"]["source_revision_ref"]
    )
    for key in ("tests_executed", "exit_code"):
        if key in observed:
            summary[key] = observed[key]
    if observed.get("passed") is False and observed.get("verification_ref"):
        failure = compiler_failure_feedback(observed["verification_ref"])
        if failure is not None:
            diagnostic = failure["observations"][0]["observed"]
            summary["first_compiler_error"] = diagnostic["diagnostics"][0]
            summary["diagnostic_count"] = diagnostic["original_diagnostic_count"]
    return summary


def discovery_feedback(state, output):
    receipt = output.get("discovery_receipt", output)
    reference = receipt.get("result_ref")
    if not reference:
        return output
    original = state.load(reference)
    if (
        original.get("schema") != "task-agent-experiment-result.v2"
        or original["request"].get("kind") != "public_test_discovery"
        or original["request"].get("task_contract_ref") != state.contract_ref
    ):
        raise ValueError("DISCOVERY_RESULT_BINDING_CHANGED")
    if any(
        original.get(k) != receipt[k]
        for k in ("status", "executed", "grants_acceptance", "verification_scope", "observations")
        if k in receipt
    ):
        raise ValueError("DISCOVERY_RESULT_CHANGED")
    if output.get("catalog_ref"):
        result = catalog_page(state, output["catalog_ref"])
        if state.load(output["catalog_ref"])["verification_ref"] != original["observations"].get(
            "verification_ref"
        ):
            raise ValueError("DISCOVERY_CATALOG_REPORT_CHANGED")
    else:
        result = {key: output[key] for key in ("catalog_status", "catalog_reason") if key in output}
    return {
        **result,
        "schema": FEEDBACK_SCHEMA,
        "discovery_receipt": discovery_receipt_summary(original, reference),
        "grants_acceptance": False,
    }
