"""Version-bound human review decisions and same-task v2 continuation."""
from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from src.mod_agent.model_qualification import canonical_hash
from src.mod_agent.task_agent_v2_state import TaskAgentV2State, _no_links, load_v2_artifact


def _decision_path(root, candidate_ref):
    path = Path(root) / "v2" / "review-decisions" / (canonical_hash(candidate_ref) + ".json")
    _no_links(path)
    return path


def review_decision(root, candidate_ref):
    path = _decision_path(root, candidate_ref)
    return json.loads(path.read_bytes()) if path.exists() else None


def _publish(path, document):
    from src.mod_agent.task_agent_v2_recovery import _write_bound

    temporary = path.with_name(path.name + "." + uuid4().hex)
    _write_bound(temporary, document)
    os.replace(temporary, path)


def review_feedback(state):
    """Locate the closest reviewed candidate in the current candidate lineage."""
    if not (state.root / "review-decisions").is_dir():
        return None
    ref = state.current_revision_ref
    while ref != state.contract["baseline_manifest_ref"]:
        decision = review_decision(state.store_root, ref)
        if decision and decision.get("feedback_ref"):
            feedback = state.load(decision["feedback_ref"])
            if feedback["candidate_ref"] != ref or feedback["task_contract_ref"] != state.contract_ref:
                raise ValueError("V2_REVIEW_FEEDBACK_UNBOUND")
            return feedback
        ref = state.load(ref)["parent_revision_ref"]
    return None


def review_reopened_finish(state, checkpoint, completion):
    decision = review_decision(state.store_root, completion["candidate_ref"])
    ref = checkpoint["details"].get("human_review_feedback_ref")
    if not decision or not ref or decision.get("feedback_ref") != ref:
        return False
    event = state.load(ref)
    prior = state.load(event["session_checkpoint_ref"])
    return (event["candidate_ref"] == completion["candidate_ref"]
            and event["task_contract_ref"] == state.contract_ref and prior["loop"]["completion"] == completion)


def _check_unapplied(root, task, candidate):
    # Scope: recognize earlier Apply intents under any destination or operation ID.
    # 为什么要有它：已开始的写入需要先核对效果，不能把已应用候选重新登记为待修改。
    folder = Path(root) / "v2" / "delivery-operations"
    _no_links(folder)
    for path in folder.glob("*.intent.json"):
        _no_links(path)
        intent = json.loads(path.read_bytes())
        binding = intent.get("arguments", {}).get("displayed_binding", {})
        if intent["kind"] == "apply" and binding.get("candidate_ref") == candidate:
            raise ValueError("V2_REVIEW_CANDIDATE_APPLY_STARTED")
    if task.current_candidate_ref != candidate or task.head.get("superseded_by_contract_ref"):
        raise ValueError("V2_REVIEW_CANDIDATE_SUPERSEDED")


def record_rejection(root, task, binding, decision):
    candidate = binding["candidate_ref"]
    path = _decision_path(root, candidate)
    existing = review_decision(root, candidate)
    value = {"status": "rejected", "decision": decision, "displayed_binding": binding}
    if existing == value:
        return
    if existing is not None:
        raise ValueError("V2_REVIEW_CANDIDATE_ALREADY_DECIDED")
    _check_unapplied(root, task, candidate)
    _publish(path, value)


def _accept(root, task, delivery, args, latest, decision_path):
    from src.mod_agent.task_agent_v2_delivery import prepare_v2_delivery
    from src.mod_agent.task_agent_v2_recovery import (
        _validate_executing_owners,
        load_task_agent_checkpoint,
    )

    feedback = args["feedback"]
    binding = args["displayed_binding"]
    candidate = delivery["handoff"]["candidate_ref"]
    prepared = prepare_v2_delivery(artifact_store_root=root, checkpoint_ref=binding["checkpoint_ref"],
        isolated_root=binding["isolated_root"], operation_id=binding["operation_id"])
    if prepared.get("displayed_binding") != binding:
        raise ValueError("V2_REVIEW_DISPLAY_BINDING_CHANGED")
    _check_unapplied(root, task, candidate)
    prior_ref = json.loads(latest.read_bytes())["checkpoint_ref"]
    loaded = load_task_agent_checkpoint(artifact_store_root=root, checkpoint_ref=prior_ref)
    prior = loaded["checkpoint"]
    _validate_executing_owners(loaded["host"])
    completion = prior["loop"].get("completion") or {}
    if (not completion.get("accepted") or completion.get("candidate_ref") != candidate
            or completion.get("check_ref") != delivery["handoff"]["check_ref"]
            or loaded["host"]["graph_state"]["run_id"] != delivery["run_id"]
            or loaded["host"]["graph_state"]["request_id"] != delivery["request_id"]):
        raise ValueError("V2_REVIEW_COMPLETED_CANDIDATE_REQUIRED")
    event = {"schema": "task-agent-human-review.v2", **feedback, "task_contract_ref": task.contract_ref,
        "candidate_source_id": delivery["candidate_source_id"], "session_checkpoint_ref": prior_ref,
        "delivery_checkpoint_ref": binding["checkpoint_ref"], "run_id": delivery["run_id"],
        "request_id": delivery["request_id"], "previous_feedback_ref": prior["details"].get("human_review_feedback_ref")}
    ref = task.save("human-review", event)
    record = {"status": "revision_requested", "argument_hash": canonical_hash(args), "feedback_ref": ref}
    _publish(decision_path, record)
    return record


def _prepare_resume(root, task, record, latest):
    event = task.load(record["feedback_ref"])
    prior = task.load(event["session_checkpoint_ref"])
    updated = deepcopy(prior)
    updated.update(previous_checkpoint_ref=event["session_checkpoint_ref"])
    updated["details"]["human_review_feedback_ref"] = record["feedback_ref"]
    updated["loop"].update(terminal=None, completion=None)
    resume_ref = task.save("session-checkpoint", updated)
    actual = json.loads(latest.read_bytes())["checkpoint_ref"]
    if actual == event["session_checkpoint_ref"]:
        if task.head != prior["task_head"]:
            raise ValueError("V2_REVIEW_TASK_HEAD_CHANGED")
        _publish(latest, {"checkpoint_ref": resume_ref, "host_config_ref": prior["host_config_ref"]})
        actual = resume_ref
    return resume_ref, actual


def request_candidate_changes(*, artifact_store_root, checkpoint_ref, displayed_binding, feedback):
    from src.mod_agent.task_agent_loop import TaskAgentSuspended
    from src.mod_agent.task_agent_v2_recovery import _resume_reporting, single_task_lock

    root = Path(artifact_store_root).resolve(strict=True)
    delivery = load_v2_artifact(root, checkpoint_ref)
    candidate = delivery["handoff"]["candidate_ref"]
    if (not isinstance(displayed_binding, dict) or displayed_binding.get("checkpoint_ref") != checkpoint_ref
            or not isinstance(feedback, dict) or set(feedback) != {"reviewer", "candidate_ref", "reason"}
            or feedback["candidate_ref"] != candidate
            or not all(isinstance(feedback[k], str) and feedback[k].strip() for k in ("reviewer", "reason"))):
        raise ValueError("V2_REVIEW_BOUND_FEEDBACK_REQUIRED")

    args = {"displayed_binding": displayed_binding, "feedback": feedback}
    task = TaskAgentV2State(root, delivery["handoff"]["task_contract_ref"])
    lock_key = "logical-task:" + delivery["run_id"] + ":" + delivery["request_id"]
    with single_task_lock(root, lock_key) as lock_handle:
        path = _decision_path(root, candidate)
        latest = task.root / "session-checkpoints" / (canonical_hash(task.contract_ref) + ".json")
        _no_links(latest)
        record = review_decision(root, candidate)
        if record is None:
            record = _accept(root, task, delivery, args, latest, path)
        elif record.get("argument_hash") != canonical_hash(args):
            raise ValueError("V2_REVIEW_OPERATION_ID_REUSED")
        event = task.load(record["feedback_ref"])
        if (event.get("schema") != "task-agent-human-review.v2"
                or any(event.get(key) != value for key, value in feedback.items())
                or event.get("delivery_checkpoint_ref") != checkpoint_ref
                or event.get("task_contract_ref") != task.contract_ref
                or event.get("candidate_source_id") != delivery["candidate_source_id"]
                or any(event.get(key) != delivery[key] for key in ("request_id", "run_id"))):
            raise ValueError("V2_REVIEW_FEEDBACK_UNBOUND")
        if record.get("result_ref"):
            result = task.load(record["result_ref"])
            if (result.get("schema") != "task-agent-human-review-result.v2"
                    or any(result.get(key) != delivery[key] for key in ("run_id", "request_id"))
                    or result.get("prior_candidate_ref") != candidate
                    or result.get("review_feedback_ref") != record["feedback_ref"]):
                raise ValueError("V2_REVIEW_RESULT_UNBOUND")
            return {**result, "receipt_ref": record["result_ref"], "replayed": True}

        resume_ref, current = _prepare_resume(root, task, record, latest)
        origin = {"schema": "task-agent-human-review-result.v2", "run_id": delivery["run_id"],
            "request_id": delivery["request_id"], "prior_candidate_ref": candidate,
            "review_feedback_ref": record["feedback_ref"], "review_continuation_ref": resume_ref}
        if current != resume_ref:
            # Scope: a prior owner advanced the journal before the final response could be recorded.
            # 为什么要有它：应从真实的最新现场核对已发请求，不能重派原模型或复制副作用。
            return {**origin, "status": "review_reconciliation_required", "v2_checkpoint_ref": current,
                "next_action": "Inspect the latest checkpoint and its effects before explicit task recovery."}
        try:
            result = _resume_reporting(artifact_store_root=root, checkpoint_ref=resume_ref, held_lock=lock_handle)
        except TaskAgentSuspended as pause:
            result = {"status": "suspended", "suspension": pause.suspension, "v2_checkpoint_ref": pause.checkpoint_ref}
        except (ValueError, OSError, RuntimeError) as error:
            result = {"status": "blocked", "reason": str(error), "v2_checkpoint_ref": json.loads(latest.read_bytes())["checkpoint_ref"]}
        result = {**result, **origin}
        result_ref = task.save("human-review-result", result)
        _publish(path, {**record, "result_ref": result_ref})
        return {**result, "receipt_ref": result_ref, "replayed": False}
