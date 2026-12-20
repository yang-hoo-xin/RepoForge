"""Recover the parent of a maintainer-requested revision from the DSH session ledger."""

from __future__ import annotations

import json
import re
from pathlib import Path

from scripts import dsh_run_request as bridge
from scripts.dsh_repository_review import review
from src.mod_agent.domain.csharp_repository_backend import (
    CSharpRepositoryProfile,
    validate_candidate_report_v2,
)
from src.mod_agent.model_qualification import canonical_hash, read_bound_json
from src.mod_agent.planning.clarification_state import read_reference, reference
from src.mod_agent.public_failure_feedback import project_saved_candidate_failure
from src.mod_agent.task_agent_v2_state import TaskAgentV2State


def _require(condition, code):
    if not condition:
        raise ValueError("REPOSITORY_REVISION_" + code)


def _same_scope(old_ref, new_ref):
    old = read_bound_json(old_ref)
    new = read_bound_json(new_ref)
    before = bridge._configuration_arguments(old_ref["path"])[1].copy()
    after = bridge._configuration_arguments(new_ref["path"])[1].copy()
    for options in (before, after):
        options.pop("--task-model-call-limit", None)
        worker = bridge.read_json_object(options.pop("--patch-worker-config"))
        options["worker_shape"] = {k: v for k, v in worker.items() if k != "policy"}
        options["worker_policy"] = {
            k: v
            for k, v in worker["policy"].items()
            if k not in {"max_total_model_turns", "max_tool_rounds", "max_observation_bytes"}
        }
        options["settings_sha256"] = reference(Path(options.pop("--settings")))["sha256"]
    return before == after and {k: v for k, v in old.items() if k != "arguments"} == {
        k: v for k, v in new.items() if k != "arguments"
    }


def prepare_revision(*, state, run_id, template_ref, workspace, message):
    _require(re.fullmatch(r"dsh_[0-9a-f]{32}", run_id or ""), "PARENT_ID_INVALID")
    # 为什么要有它：重开客户端时仍以原生会话的已派发记录鉴权，单凭一个可见的任务编号不能继承其源码。
    matches = []
    for claim in state.history:
        route = state.replay(claim)
        product = route.get("product_result") or {}
        if (
            product.get("run_id") == run_id
            and route.get("product_execution_started") is True
            and route.get("decision", {}).get("delivery_goal") == "repair"
            and not route.get("preview_only")
        ):
            matches.append(route)
    _require(len(matches) == 1, "PARENT_NOT_IN_CONVERSATION")
    route = matches[0]
    run_ref = reference(state.workspace / ".dsh-inputs" / run_id / "execution.json")
    route_root = Path(route["routing_record_path"]).parent
    request = read_reference(route["request_ref"], state.workspace)
    dispatch = bridge.read_json_object(route_root / "dispatch.json")
    _require(
        (request.get("ordinary_workspace") or request.get("repository_workspace")) == str(workspace)
        and request["conversation_id"] == state.conversation_id == route["conversation_id"]
        and _same_scope(request["bindings"]["execution_config_ref"], template_ref)
        and route["execution_config_path"] == run_ref["path"]
        and dispatch["execution_config_ref"] == run_ref,
        "PARENT_SCOPE_CHANGED",
    )
    run_root = state.workspace / run_id
    native_result_ref = reference(run_root / "run_result.json")
    result = read_bound_json(native_result_ref)
    outcome = result["task_agent_outcome"]
    _require(
        route["product_result"]["task_agent_execution_ref"] == outcome["execution_ref"]
        and outcome["status"] == "blocked"
        and outcome.get("unknown_effects") is False,
        "PARENT_NOT_BLOCKED",
    )
    card = review(execution_config=run_ref["path"], run_id=run_id, workspace=workspace)["review"]
    _require(
        card["public_check_status"] == "behavior_failed" and outcome["check_ref"],
        "PUBLIC_FAILURE_REQUIRED",
    )
    native = read_bound_json(outcome["execution_ref"])
    previous = TaskAgentV2State(run_root / "a", native["task_contract_ref"])
    candidate_ref = card["candidate_ref"]
    check = previous.load(outcome["check_ref"])
    _require(
        check["candidate_ref"] == candidate_ref
        and check["candidate_source_id"] == card["candidate_source_id"],
        "CHECK_CANDIDATE_CHANGED",
    )
    bridge._verify_ref(check["request_ref"], root=run_root / "a")
    context = read_bound_json(check["request_ref"])
    checked = validate_candidate_report_v2(check["report"], context=context, require_pass=False)
    public = project_saved_candidate_failure(
        report_ref=checked["verification_ref"],
        state=previous,
        candidate_ref=candidate_ref,
        original_execution_ref=outcome["execution_ref"],
    )
    _require(public["failed_checks"] > 0, "PUBLIC_FAILURE_REQUIRED")
    profile = CSharpRepositoryProfile(previous.contract["execution_profile_ref"])
    source = profile.bind_initial_source(workspace)
    hashes = {file["path"]: file["sha256"] for file in source["files"]}
    baseline = previous.load(card["baseline_ref"])["files"]
    worker = read_bound_json(native["worker_binding"]["configuration_ref"])
    new_worker_path = bridge._configuration_arguments(template_ref["path"])[1][
        "--patch-worker-config"
    ]
    new_worker_ref = reference(Path(new_worker_path))
    new_worker = read_bound_json(new_worker_ref)
    _require(
        worker.get("external_tools_ref") == new_worker.get("external_tools_ref")
        and not new_worker.get("revision_ref"),
        "PARENT_SCOPE_CHANGED",
    )
    fixed = worker["behavior_evaluator"]["kwargs"]["expected_fixed_inputs"]
    _require(
        profile.bind(workspace) == fixed
        and all(hashes.get(path) == row["sha256"] for path, row in baseline.items()),
        "SOURCE_CHANGED",
    )
    _, original_intent = bridge._task_run_intent(run_ref)
    _require(original_intent == dispatch["literal_description"], "ORIGINAL_REQUEST_CHANGED")
    diff = read_bound_json(card["diff_ref"])["unified_diff"]
    problem = request["description"]
    origin = request["bindings"].get("active_explanation")
    if origin:
        history = read_reference(origin["request_ref"], state.workspace)
        _require(
            history["conversation_id"] == state.conversation_id
            and (history.get("ordinary_workspace") or history.get("repository_workspace"))
            == str(workspace),
            "ORIGINAL_REQUEST_CHANGED",
        )
        problem = history["description"]
    binding = {
        "schema": "repository-requested-revision.v1",
        "conversation_id": state.conversation_id,
        "parent_run_id": run_id,
        "parent_route_id": route["route_id"],
        "parent_execution_config_ref": run_ref,
        "parent_native_execution_ref": outcome["execution_ref"],
        "parent_native_result_ref": native_result_ref,
        "parent_candidate_ref": candidate_ref,
        "parent_candidate_source_id": card["candidate_source_id"],
        "parent_contract_ref": previous.contract_ref,
        "parent_baseline_ref": card["baseline_ref"],
        "public_check_ref": outcome["check_ref"],
        "public_verification_ref": checked["verification_ref"],
        "parent_diff_ref": card["diff_ref"],
        "source_manifest_sha256": canonical_hash(source),
        "profile_ref": profile.reference,
        "parent_template_ref": request["bindings"]["execution_config_ref"],
        "revision_template_ref": template_ref,
        "revision_worker_template_ref": new_worker_ref,
    }
    public_rows = [
        {k: v for k, v in row.items() if k != "raw_report_ref"} for row in public["observations"]
    ]
    ledger = None
    if native.get("stage_ledger_ref"):
        ledger = previous.load(native["stage_ledger_ref"])
        _require(ledger.get("schema") == "repository-stage-ledger.v2"
                 and ledger.get("revision_ref") == candidate_ref
                 and ledger.get("task_contract_ref") == native["task_contract_ref"], "PARENT_STAGE_CHANGED")
    description = (
        "Revise the previously reviewed candidate in this same repository. The previous candidate "
        "and its public failure are recorded below. Work within the current request and verify the revised "
        "candidate against the public reproduction and checks. The current isolated version already contains "
        "the previous candidate. The original checkout remains the comparison baseline. A new task has its own budget.\n"
        + json.dumps(
            {
                "maintainer_request": message,
                "original_request": request["description"],
                "reported_problem": problem,
                "previous_candidate_diff": diff,
                "public_failed_checks": public_rows,
                **({"previous_stage_ledger": ledger} if ledger is not None else {}),
                "previous_candidate": candidate_ref,
            },
            ensure_ascii=False,
        )
    )
    _require(len(description.encode()) <= bridge.MAX_REQUEST_BYTES, "CONTEXT_TOO_LARGE")
    return description, binding
