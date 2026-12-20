"""Content-bound checkpoints for the existing continuous task loop.

为什么要有它：恢复继续原任务和累计成本，已确认回执不重做，未知派发先对账。
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from src.mod_agent import repository_navigation_tools
from src.mod_agent.model_call_budget import validate_budget
from src.mod_agent.model_qualification import canonical_hash, read_bound_json
from src.mod_agent.task_agent_v2_state import (
    TaskAgentV2State,
    _no_links,
    load_v2_artifact,
)


def _require(value, code):
    if not value:
        raise ValueError("TASK_V2_RECOVERY_" + code)


def _ref(path):
    path = Path(path).resolve(strict=True)
    _no_links(path)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _write_bound(path, value):
    path = Path(path)
    _no_links(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    return _ref(path)


@contextmanager
def single_task_lock(store_root, contract_ref):
    path = Path(store_root) / "v2" / "session-locks" / (canonical_hash(contract_ref) + ".lock")
    _no_links(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("TASK_V2_RECOVERY_SESSION_ALREADY_RUNNING") from error
        yield handle
    finally:
        handle.close()


def session_snapshot(session):
    return {name: deepcopy(getattr(session, name)) for name in (
        "actual_calls", "submission_origins", "current_check", "public_checks", "_check_inflight")} | {
            "_actual_request_ref": deepcopy(getattr(session, "_actual_request_ref", None))}


def restore_session(session, snapshot):
    for name in ("actual_calls", "submission_origins", "current_check", "public_checks", "_check_inflight"):
        setattr(session, name, deepcopy(snapshot[name]))
    session._actual_request_ref = deepcopy(snapshot.get("_actual_request_ref"))


def recovery_owner_references(tool_surface=None):
    from src.libs.llm import agent_turn
    from src.mod_agent import (
        external_patch,
        patch_transport_bodies,
        public_failure_feedback,
        public_test_catalog,
        task_agent_execution,
        task_agent_loop,
        task_agent_v2_context,
        task_agent_v2_execution,
        task_agent_v2_experience,
        task_agent_v2_experiment_tools,
        task_agent_v2_experiments,
        task_agent_v2_explanation_guidance,
        task_agent_v2_model_view,
        task_agent_v2_reproduction_evidence,
        task_agent_v2_review_revision,
        task_agent_v2_semantic_state,
        task_agent_v2_state,
        task_agent_v2_tools,
        task_agent_v2_working_state,
    )
    from src.mod_agent.domain import public_reproduction
    from src.mod_agent.planning import (
        episode_catalog,
        learning_context,
        learning_request,
        strategy_experience,
    )

    owners = [_ref(module.__file__) for module in (
        task_agent_execution, task_agent_loop, task_agent_v2_execution, task_agent_v2_tools,
        task_agent_v2_state, task_agent_v2_experience, task_agent_v2_experiments,
        task_agent_v2_experiment_tools, task_agent_v2_reproduction_evidence, task_agent_v2_explanation_guidance,
        task_agent_v2_context, task_agent_v2_working_state,
        task_agent_v2_semantic_state, task_agent_v2_model_view, public_failure_feedback,
        strategy_experience, learning_request, episode_catalog, learning_context,
        external_patch, agent_turn, patch_transport_bodies, task_agent_v2_review_revision,
        public_reproduction, public_test_catalog)] + [_ref(__file__)]
    if tool_surface == "intent-v2":
        from src.mod_agent import (
            intent_bridge,
            intent_catalog,
            intent_tools,
            intent_view,
            repository_external_tools,
            task_agent_v2_decision_context,
        )
        # 为什么要有它：中断恢复须使用建立该公开界面时的编解码和预算呈现。
        owners.extend(_ref(module.__file__) for module in (
            intent_bridge, intent_catalog, intent_tools, intent_view, repository_external_tools,
            repository_navigation_tools, task_agent_v2_decision_context))
    return owners


def _validate_executing_owners(host):
    """Bind execution to the recorded module roles and bytes, independent of checkout path.

    为什么要有它：原文件未改不代表当前进程执行同版代码，同内容快照换目录也不应被误拒绝。
    """
    def identities(references):
        result = {Path(reference["path"]).name: reference["sha256"] for reference in references}
        _require(len(result) == len(references), "OWNER_ROLE_AMBIGUOUS")
        return result

    expected = recovery_owner_references("intent-v2") if host.get("tool_surface") == "intent-v2" else recovery_owner_references()
    _require(identities(host["owner_refs"]) == identities(expected), "EXECUTING_OWNER_CHANGED")


class TaskAgentRecoveryJournal:
    def __init__(self, owner, session, graph_state, original_budget, details, *, host_config_ref=None):

        self.owner, self.session, self.state, self.details = owner, session, session.state, details
        self.lock_key = "logical-task:" + graph_state["run_id"] + ":" + graph_state["request_id"]
        if host_config_ref is None:
            from src.mod_agent.task_agent_execution import _source_facts
            deadline = getattr(owner, "deadline_utc", None)
            if deadline is None and owner.deadline is not None:
                deadline = time.time() + (owner.deadline - time.monotonic())
            host = {"schema": "task-agent-host-recovery-config.v2", "task_contract_ref": self.state.contract_ref,
                "workspace_root": str(owner.workspace_root), "artifact_store_root": str(owner.store.root),
                "original_output_root": str(owner.output_root), "model_profile": asdict(owner.profile),
                "policy": asdict(owner.policy), "worker_configuration_ref": owner.worker_configuration_ref,
                "expected_model_identity": owner.expected_model_identity,
                "source_disclosure": deepcopy(getattr(owner, "source_disclosure", None)),
                "allowed_edit_paths": list(owner.allowed_edit_paths), "allowed_read_roots": [str(path) for path in owner.allowed_read_roots],
                "source_facts": _source_facts(owner.allowed_read_roots), "verification_identity": owner.expected_verification_identity,
                "graph_state": deepcopy(graph_state), "original_budget_before": validate_budget(original_budget),
                "logical_session_key": self.lock_key,
                "candidate_mode": owner.candidate_mode, "deadline_utc": deadline,
                "semantic_state_enabled": getattr(owner, "semantic_state_enabled", False),
                "progress_policy": getattr(owner, "_v2_progress_policy", None),
                **({"repeated_return_guidance_policy": owner.repeated_return_guidance_policy}
                   if getattr(owner, "repeated_return_guidance_policy", None) is not None else {}),
                "experience_configuration_ref": owner._experience.configuration_ref if owner._experience is not None else None,
                "task_timing_origin_ref": deepcopy(getattr(owner, "_task_timing_origin_ref", None)),
                **({"registered_task_binding_ref": deepcopy(owner.registered_task_binding_ref)}
                   if getattr(owner, "registered_task_binding_ref", None) is not None else {}),
                **({"tool_surface": "intent-v2"} if self.state.contract.get("tool_surface") == "intent-v2" else {}),
                **({"delivery_goal": "explain"} if self.state.contract.get("delivery_goal") == "explain" else {}),
                "initial_request_ref": owner._save("recovery-initial-request.json", asdict(session.initial_request())),
                "owner_refs": recovery_owner_references(self.state.contract.get("tool_surface"))}
            self.host_config_ref = self.state.save("host-recovery-config", host)
            with self.state._transaction("host-recovery-config", {"kind": "host_recovery_config", "host_config_ref": self.host_config_ref}) as (_head, result, _replay):
                result["host_config_ref"] = self.host_config_ref
        else:
            self.host_config_ref = host_config_ref
        self.latest_path = self.state.root / "session-checkpoints" / (canonical_hash(self.state.contract_ref) + ".json")
        self.latest_ref = None
        self.latest_loop_state = None

    def save(self, loop_state):
        from src.mod_agent.task_agent_v2_execution import task_timing_snapshot
        owner = self.owner
        decision_context = owner.decision_context.snapshot()
        payload = {"schema": "task-agent-session-checkpoint.v2", "host_config_ref": self.host_config_ref,
            "task_contract_ref": self.state.contract_ref, "task_head": self.state.head,
            "loop": deepcopy(loop_state), "session": session_snapshot(self.session), "details": deepcopy(self.details),
            "owner": {"output_root": str(owner.output_root), "reads": owner._reads, "observation_bytes": owner._observation_bytes,
                "deadline_utc": getattr(owner, "deadline_utc", None) if getattr(owner, "deadline_utc", None) is not None
                    else self.state.load(self.host_config_ref)["deadline_utc"],
                "turn_count": getattr(owner, "_v2_turn_count", 0), "tool_charge_count": getattr(owner, "_v2_tool_charge_count", 0),
                "reservation": deepcopy(getattr(owner, "_v2_reservation", None)),
                "suspension_acknowledgement_ref": getattr(owner, "_v2_suspension_acknowledgement_ref", None),
                "working_state": decision_context["working_state"],
                "context_projection": decision_context["context_projection"]},
            "terminal_learning_receipt": deepcopy(owner._experience._terminal_receipt) if owner._experience is not None else None,
            "task_timing_observation": task_timing_snapshot(getattr(owner, "_task_timing_origin_ref", None),
                "checkpoint_observed", loop_state["phase"]),
            "previous_checkpoint_ref": self.latest_ref}
        ref = self.state.save("session-checkpoint", payload)
        self.latest_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.latest_path.with_name(self.latest_path.name + "." + uuid4().hex)
        _write_bound(temporary, {"checkpoint_ref": ref, "host_config_ref": self.host_config_ref})
        _no_links(self.latest_path)
        os.replace(temporary, self.latest_path)
        self.latest_ref = ref
        self.latest_loop_state = deepcopy(loop_state)
        owner.v2_checkpoint_ref = ref
        return ref

    def refresh_after_learning(self, receipt):
        _require(self.latest_loop_state is not None, "LOOP_CHECKPOINT_REQUIRED")
        if not receipt.get("receipt_ref"):
            return self.latest_ref
        original = read_bound_json(receipt["receipt_ref"])
        _require(original == {key: value for key, value in receipt.items() if key != "receipt_ref"}
            and original["budget_after"] == validate_budget(self.owner.budget_snapshot()), "LEARNING_RECEIPT_CHANGED")
        updated = deepcopy(self.latest_loop_state)
        updated["post_loop_learning"] = {"receipt_ref": receipt["receipt_ref"],
            "original_execution_ref": original["original_execution_ref"],
            "loop_budget_before_learning": updated.get("post_loop_learning", {}).get("loop_budget_before_learning", updated["model_budget"])}
        updated["model_budget"] = validate_budget(self.owner.budget_snapshot())
        return self.save(updated)

    def assert_current(self):
        _no_links(self.latest_path)
        _require(json.loads(self.latest_path.read_bytes())["checkpoint_ref"] == self.latest_ref
            and self.state.head == self.state.load(self.latest_ref)["task_head"], "SESSION_ADVANCED")


def _trusted_read(reference, store_root):
    path = Path(reference["path"])
    _no_links(path)
    _require(path.resolve().is_relative_to(Path(store_root).resolve()), "EXECUTION_REFERENCE_OUTSIDE_STORE")
    return read_bound_json(reference)


def _validate_call_evidence(checkpoint, store_root, host=None):
    from src.mod_agent.task_agent_execution import _admitted_response
    from src.mod_agent.task_agent_v2_tools import (
        explanation_completion,
        resolved_origin_arguments,
        validate_origin_request,
    )

    calls = {}
    for row in checkpoint["session"]["actual_calls"]:
        calls.setdefault(row["call_id"], []).append(row)
    receipts_by_call = {}

    def validate_origin(call, record, error_code):
        response = _trusted_read(call["response_ref"], store_root)
        arguments = _trusted_read(call["arguments_ref"], store_root)
        _admitted_response(response, checkpoint["details"]["model_profile"])
        _require([item for item in response["tool_calls"] if item["call_id"] == call["call_id"]]
            == [{"call_id": call["call_id"], "name": call["name"], "arguments": arguments}]
            and arguments == call["arguments"] and canonical_hash(arguments) == record["arguments_sha256"],
            error_code)
        def reader(reference):
            return _trusted_read(reference, store_root)
        validate_origin_request(call, checkpoint["details"]["provider_turns"], reader=reader,
                                tool_surface=(host or {}).get("tool_surface"))
        resolved_origin_arguments(call, reader=reader)
        if "turn" in call:
            matches = [row for row in checkpoint["details"]["provider_turns"]
                if row.get("turn") == call["turn"] and row.get("request_ref") == call.get("request_ref")
                and row.get("response_ref") and reader(row["response_ref"]) == response]
            _require(len(matches) == 1, "CALL_OCCURRENCE_CHANGED")
        return response

    for call_id, record in checkpoint["loop"]["call_records"].items():
        if record["status"] not in {"completed", "not_dispatched"}:
            continue
        _require(call_id in calls, "CORRECTION_ORIGIN_MISSING" if record["status"] == "not_dispatched"
            else "COMPLETED_ORIGIN_MISSING")
        error_code = "CORRECTION_ARGUMENTS_CHANGED" if record["status"] == "not_dispatched" else "COMPLETED_ARGUMENTS_CHANGED"
        for origin in calls[call_id]:
            validate_origin(origin, record, error_code)
        if record["status"] == "not_dispatched":
            # Scope: validate retained correction evidence without replaying prepare or executing the call.
            # 为什么要有它：恢复须绑定模型原始参数和零派发事实，但不能为验证重新产生工具副作用。
            output = record.get("result", {}).get("output", {})
            from src.mod_agent.task_agent_loop import is_safe_task_correction_result
            _require(is_safe_task_correction_result(output), "CORRECTION_RESULT_CHANGED")
            _require(all(not origin.get("execution_receipt_ref") for origin in calls[call_id])
                and not any(event.get("event") == "tool_dispatch_started" and event.get("call_id") == call_id
                    for event in checkpoint["loop"]["events"])
                and not any(row.get("call_id") == call_id for row in checkpoint["details"]["completed_tool_records"]),
                "CORRECTION_WAS_DISPATCHED")
            continue
        executed = [origin for origin in calls[call_id] if origin.get("execution_receipt_ref")]
        _require(len(executed) == 1, "COMPLETED_EXECUTION_RECEIPT_REQUIRED")
        call = executed[0]
        receipt = _trusted_read(call["execution_receipt_ref"], store_root)
        receipts_by_call[call_id] = receipt
        _require(receipt["origin"] == {key: item for key, item in call.items() if key != "execution_receipt_ref"}
            and receipt["output"] == record["result"]["output"].get("value")
            and record["result"]["output"].get("execution") == "executed", "COMPLETED_EXECUTION_RECEIPT_CHANGED")
        _require(any(event.get("event") == "tool_dispatch_completed" and event.get("call_id") == call_id
            and event.get("output_sha256") == canonical_hash(record["result"]["output"])
            for event in checkpoint["loop"]["events"]), "COMPLETED_RECEIPT_MISSING")
        decision = record["result"]["output"].get("completion_check")
        if call["name"] == "finish":
            state = TaskAgentV2State(store_root, checkpoint["task_contract_ref"])
            output = receipt["output"]
            accepted = False
            if receipt["session"]["current_check"] == output["check_ref"]:
                check = state.load(output["check_ref"])
                accepted = (check["status"] == "passed" and check["candidate_ref"] == output["candidate_ref"]
                    and receipt["task_head"]["current_revision_ref"] == output["candidate_ref"])
            expected = {"accepted": accepted, "candidate_ref": output["candidate_ref"], "check_ref": output["check_ref"], "whole_task_delivered": False}
            _require(decision == expected, "FINISH_DECISION_CHANGED")
        elif call["name"] == "submit_explanation":
            state = TaskAgentV2State(store_root, checkpoint["task_contract_ref"])
            expected = explanation_completion(state, call, receipt["output"], reader=lambda ref: _trusted_read(ref, store_root),
                calls=checkpoint["session"]["actual_calls"], turns=checkpoint["details"]["provider_turns"])
            _require(decision == expected, "EXPLANATION_DECISION_CHANGED")
    completion = checkpoint["loop"].get("completion")
    completed = [event for event in checkpoint["loop"]["events"] if event.get("event") == "tool_dispatch_completed"]
    if completed:
        last = receipts_by_call[completed[-1]["call_id"]]
        if last["task_head"]["contract_ref"] == checkpoint["task_contract_ref"]:
            _require(checkpoint["session"]["current_check"] == last["session"]["current_check"]
                and checkpoint["session"]["public_checks"] == last["session"]["public_checks"], "SESSION_CHECK_STATE_CHANGED")
            if completed[-1]["role"] == "finish" and checkpoint["loop"]["phase"] == "ready":
                decision = checkpoint["loop"]["call_records"][completed[-1]["call_id"]]["result"]["output"]["completion_check"]
                if decision["accepted"] and completion != decision:
                    from src.mod_agent.task_agent_v2_review_revision import review_reopened_finish
                    _require(completion is None and "candidate_ref" in decision and review_reopened_finish(state, checkpoint, decision),
                        "COMPLETION_WAS_DROPPED")
        else:
            _require(host is not None and host.get("rebase_ref") and checkpoint["session"]["current_check"] is None,
                "SESSION_CONTEXT_CHANGED")
    if completion is not None:
        _require(completed and completed[-1]["role"] == "finish", "COMPLETION_EXECUTION_MISSING")
        record = checkpoint["loop"]["call_records"][completed[-1]["call_id"]]
        _require(record["result"]["output"]["completion_check"] == completion and completion["accepted"] is True,
            "COMPLETION_RESULT_CHANGED")
    if host is not None:
        initial = _trusted_read(host["initial_request_ref"], store_root)
        request = checkpoint["loop"]["request"]
        _require(request["messages"][:len(initial["messages"])] == initial["messages"], "INITIAL_REQUEST_CHANGED")
        transitions = host.get("source_context_messages", [])
        observed_transitions = [message for message in request["messages"] if isinstance(message.get("content"), dict)
            and "source_context_transition" in message["content"]]
        _require(observed_transitions == transitions, "SOURCE_CONTEXT_TRANSITION_CHANGED")
        ordinary_messages = [message for message in request["messages"] if message not in observed_transitions]
        from src.mod_agent.interrupted_patch_admission import retained_request_from_document
        from src.mod_agent.task_agent_loop import (
            _hash,
            _observation_size,
            _output_correction_in_history,
            provider_format_error,
            reproduction_reminder_in_history,
        )
        decoded = retained_request_from_document(request)
        corrected = _output_correction_in_history(decoded.messages)
        _require(corrected == checkpoint["loop"]["output_correction_used"], "OUTPUT_CORRECTION_CHANGED")
        reminder = reproduction_reminder_in_history(decoded)
        reminders = [event for event in checkpoint["loop"]["events"] if event.get("event") == "public_reproduction_reminder"]
        # 为什么要有它：同一次任务续接时用已保留的提醒、收费和模型调用来源核对提醒次数。
        _require(len(reminders) == int(reminder is not None)
            and checkpoint["loop"].get("reproduction_reminder_used", False) is (reminder is not None),
            "REPRODUCTION_REMINDER_CHANGED")
        if reminder is not None:
            event = reminders[0]
            projected = reminder
            if host.get("tool_surface") == "intent-v2":
                from src.mod_agent.intent_view import project_result

                projected = project_result(reminder, "SubmitExplanation", explaining=True)
            _require(host.get("delivery_goal") == "explain" and event.get("call_id") == reminder.call_id
                and event.get("output_sha256") == canonical_hash(reminder.output)
                and event.get("observation_bytes") == _observation_size(projected)
                and reminder.output["source_revision_ref"] == checkpoint["task_head"]["current_revision_ref"]
                and any(origin["name"] == "submit_explanation" and origin.get("turn") == event.get("turn")
                    and not origin.get("execution_receipt_ref") for origin in calls.get(reminder.call_id, [])),
                "REPRODUCTION_REMINDER_ORIGIN_CHANGED")
        format_notices = [row["content"] for row in ordinary_messages if isinstance(row.get("content"), dict)
            and row["content"].get("message_type") == "task_agent_output_correction"
            and row["content"].get("code") == "TASK_AGENT_TOOL_ARGUMENTS_INVALID_JSON"]
        if format_notices:
            _require(len(format_notices) == 1, "OUTPUT_CORRECTION_CHANGED")
            notice = format_notices[0]
            responses = [_trusted_read(turn["response_ref"], store_root)
                for turn in checkpoint["details"]["provider_turns"] if turn.get("response_ref")]
            matches = [reply for reply in responses if _hash(reply) == notice["provider_response_sha256"]]
            _require(len(matches) == 1 and provider_format_error(matches[0]) is not None
                and provider_format_error(matches[0])["argument_errors"] == notice["argument_errors"],
                "OUTPUT_FORMAT_ERROR_SOURCE_CHANGED")
        if len(ordinary_messages) > len(initial["messages"]):
            _require(corrected and len(ordinary_messages) == len(initial["messages"]) + (1 if format_notices else 2),
                "UNRECORDED_REQUEST_MESSAGE")
        native_text_positions = set()
        for exchange in [*request["historical_tool_exchanges"], {"tool_results": request["tool_results"], "provider_state": request["provider_state"]}]:
            if not exchange["tool_results"] and exchange["provider_state"] is not None:
                # 为什么要有它：纯文字纠正的opaque续接也必须来自真实响应，不能利用无工具结果的空隙注入历史。
                native = exchange["provider_state"]
                matches = [_trusted_read(event["response_ref"], store_root)
                    for event in checkpoint["details"]["provider_turns"] if event.get("response_ref")]
                position = exchange.get("insert_index")
                _require(isinstance(native, list) and native and type(position) is int
                    and 0 <= position < len(request["messages"]) and position not in native_text_positions
                    and request["messages"][position].get("role") == "assistant"
                    and any(reply.get("provider") == "openai_responses" and not reply.get("tool_calls")
                        and reply.get("provider_state") == native
                        and reply.get("content") == request["messages"][position].get("content") for reply in matches),
                    "REQUEST_NATIVE_TEXT_HISTORY_CHANGED")
                native_text_positions.add(position)
            for result in exchange["tool_results"]:
                from src.mod_agent.task_agent_loop import is_safe_task_correction_result
                record = checkpoint["loop"]["call_records"].get(result["call_id"], {})
                final_result = result == record.get("result")
                correction_result = is_safe_task_correction_result(result.get("output", {}))
                _require(final_result or correction_result, "REQUEST_TOOL_RESULT_CHANGED")
                sources = [source for source in calls.get(result["call_id"], [])
                    if _trusted_read(source["response_ref"], store_root)["provider_state"] == exchange["provider_state"]
                    and (not source.get("execution_receipt_ref") if correction_result
                        else record.get("status") != "completed" or bool(source.get("execution_receipt_ref")))]
                _require(sources, "REQUEST_PROVIDER_HISTORY_CHANGED")
        for index, event in enumerate(checkpoint["details"]["provider_turns"], 1):
            _require(event["turn"] == index, "PROVIDER_TURN_SEQUENCE_CHANGED")
            reference = _ref(Path(event["request_ref"]["path"]).parent / ("provider-outcome-" + event["reservation_id"] + ".json"))
            _require(_trusted_read(reference, store_root) == event, "PROVIDER_EXECUTION_RECORD_CHANGED")
        turns = checkpoint["details"]["provider_turns"]
        _require(len(turns) == checkpoint["loop"]["model_turns"], "LOOP_TURN_COUNT_CHANGED")
        pending = checkpoint["loop"].get("pending_response")
        if pending is not None:
            _require(turns and turns[-1].get("response_ref")
                and _trusted_read(turns[-1]["response_ref"], store_root) == pending, "PENDING_RESPONSE_CHANGED")


# Scope: compatibility for existing internal evidence consumers; new code uses the accurate broader name.
# 为什么要有它：重命名恢复校验不能迫使无关经验与轨迹模块在同一工单内一起迁移。
_validate_completed = _validate_call_evidence


def _validate_resource_chain(state, checkpoint, host):
    head = state.head
    current, sequence, ids, totals = head["event_ref"], head["sequence"], set(), {}
    while current is not None:
        event = state.load(current)
        operation_id = event["operation_id"]
        _require(event["schema"] == "task-agent-operation.v2" and event["contract_ref"] == state.contract_ref
            and event["sequence"] == sequence and operation_id not in ids
            and canonical_hash(event["request"]) == event["request_hash"]
            and head["operations"].get(operation_id) == {"request_hash": event["request_hash"], "result": event["result"]},
            "RESOURCE_OPERATION_CHAIN_CHANGED")
        ids.add(operation_id)
        if event["request"].get("kind") == "resource_record":
            for key, amount in event["request"]["usage"].items():
                _require(type(amount) in {int, float} and amount >= 0, "RESOURCE_AMOUNT_INVALID")
                totals[key] = totals.get(key, 0) + amount
        current, sequence = event["previous_event_ref"], sequence - 1
    _require(sequence == 0 and ids == set(head["operations"]) and totals == head["resources"], "RESOURCE_TOTAL_CHANGED")
    _require(checkpoint["loop"]["read_units"] == checkpoint["owner"]["reads"] == totals.get("reads", 0)
        and checkpoint["loop"]["observation_bytes"] == checkpoint["owner"]["observation_bytes"] == totals.get("observation_bytes", 0),
        "OBSERVATION_RESOURCE_CHANGED")
    budget, original = validate_budget(checkpoint["loop"]["model_budget"]), validate_budget(host["original_budget_before"])
    _require(budget["consumed"] == head["resources"].get("model_calls", 0)
        and budget["maximum"] == original["maximum"] and budget.get("policy") == original.get("policy")
        and set(budget["by_stage"]) == set(original["by_stage"])
        and all(budget["by_stage"][key].get("maximum") == row.get("maximum")
            and budget["by_stage"][key]["consumed"] >= row["consumed"] for key, row in original["by_stage"].items()),
        "MODEL_BUDGET_CHANGED")
    learning = checkpoint["loop"].get("post_loop_learning")
    if learning is not None:
        receipt = _trusted_read(learning["receipt_ref"], state.store_root)
        execution = _trusted_read(learning["original_execution_ref"], state.store_root)
        _require(receipt["original_execution_ref"] == learning["original_execution_ref"]
            and receipt["budget_after"] == budget
            and execution["budget_after"] == learning["loop_budget_before_learning"]
            and receipt["budget_before"] == learning["loop_budget_before_learning"]
            and receipt["budget_before"]["consumed"] + receipt["model_calls"] == receipt["budget_after"]["consumed"],
            "LEARNING_BUDGET_RECEIPT_CHANGED")


def _validate_host_binding(state, checkpoint, host):
    from src.mod_agent.artifacts import ArtifactRef, ArtifactStore
    from src.mod_agent.external_patch import (
        EXTERNAL_PATCH_PROFILE_VERSION,
        OPENAI_TASK_PROFILE_VERSION,
        PATCH_FEEDBACK_DATA_CLASSES,
        _validate_external_disclosure,
        external_profile_from_document,
    )
    from src.mod_agent.product_executor import SOURCE_DISCLOSURE_DATA_CLASSES

    registered_task_binding_ref = host.get("registered_task_binding_ref")
    if registered_task_binding_ref is not None:
        from src.mod_agent.domain.csharp_repository_backend import (
            validate_registered_repository_execution_binding,
        )
        validate_registered_repository_execution_binding(registered_task_binding_ref)

    registered = state.head["operations"].get("host-recovery-config", {})
    _require(registered.get("result", {}).get("host_config_ref") == checkpoint["host_config_ref"], "HOST_CONFIG_NOT_REGISTERED")
    if host["model_profile"].get("profile_version") in {OPENAI_TASK_PROFILE_VERSION, EXTERNAL_PATCH_PROFILE_VERSION}:
        # 为什么要有它：恢复授权来自原合同绑定的披露原件，不能从新环境或模型响应补写外发权限。
        profile = external_profile_from_document(host["model_profile"])
        reference = state.contract.get("source_disclosure_ref")
        _require(isinstance(reference, str) and bool(reference), "SOURCE_DISCLOSURE_BINDING_REQUIRED")
        original = state.load(reference)
        _require(original.get("schema") == "task-agent-source-disclosure.v2"
            and original.get("record") == host.get("source_disclosure")
            and original.get("model_profile") == host["model_profile"], "SOURCE_DISCLOSURE_CHANGED")
        _validate_external_disclosure(profile, host["source_disclosure"],
            (*SOURCE_DISCLOSURE_DATA_CLASSES, *PATCH_FEEDBACK_DATA_CLASSES))
    else:
        _require(host.get("source_disclosure") is None, "UNEXPECTED_EXTERNAL_DISCLOSURE")
    if "deadline_utc" in checkpoint["owner"]:
        from src.mod_agent.task_agent_v2_execution import earliest_task_deadline_utc

        deadline = checkpoint["owner"]["deadline_utc"]
        previous = state.load(checkpoint["previous_checkpoint_ref"]) if checkpoint.get("previous_checkpoint_ref") else {}
        prior = previous.get("owner", {}).get("deadline_utc")
        _require(deadline == earliest_task_deadline_utc(host["deadline_utc"], prior, deadline), "DEADLINE_EXTENDED")
    authority = state.load(state.contract["authority_ref"])
    baseline = state.load(state.contract["baseline_manifest_ref"])
    acceptance = state.load(state.contract["public_acceptance_ref"])
    resource = state.load(state.contract["resource_policy_ref"])
    workspace, target = Path(host["workspace_root"]).resolve(), Path(baseline["source_root"]).resolve()
    expected = {str((target / path).resolve()) for path in state.contract["allowed_edit_paths"]}
    reads = {str(Path(state.load(ref)["source_root"]).resolve()) for ref in state.contract["read_roots"].values()}
    graph = host["graph_state"]
    if host.get("task_timing_origin_ref") is not None:
        timing = read_bound_json(host["task_timing_origin_ref"])
        _require(timing.get("schema") == "task-agent-entry-timing.v2" and timing["run_id"] == graph["run_id"]
            and timing["request_id"] == graph["request_id"], "TIMING_ORIGIN_CHANGED")
    feature = state.contract["feature_spec_ref"]
    _require(target.is_relative_to(workspace)
        and host.get("delivery_goal", "repair") == state.contract.get("delivery_goal", "repair")
        and host["logical_session_key"] == "logical-task:" + graph["run_id"] + ":" + graph["request_id"]
        and {str((workspace / path).resolve()) for path in host["allowed_edit_paths"]} == expected
        and {str(Path(path).resolve()) for path in host["allowed_read_roots"]} == reads
        and host["worker_configuration_ref"] == authority["worker_configuration_ref"]
        and host["verification_identity"] == acceptance["verification_identity"]
        and validate_budget(host["original_budget_before"]) == resource["initial_budget"]
        and authority["run_id"] == graph["run_id"] and authority["request_id"] == graph["request_id"]
        and state.contract["task_id"] == graph["request_id"]
        and feature == {"feature_id": graph["feature_id"], "artifact_type": "feature_spec",
            "path": graph["artifacts"]["feature_spec"], "artifact_hash": graph["artifact_hashes"]["feature_spec"]},
        "HOST_AUTHORITY_OR_TASK_CHANGED")
    envelope = ArtifactStore(state.store_root).semantic_read_immutable(ArtifactRef(**feature))
    _require(envelope["status"] == "success", "FEATURE_SPEC_NOT_ADMITTED")


def _validate_probe_receipt(state, origin, output, *, receipt_ref, model_profile, known_calls=()):
    """Recheck saved probe facts without constructing or invoking an execution runner.

    为什么要有它：工具回执先于循环检查点落盘，恢复只能核验既有原件，不能重做资格检查或容器执行。
    """
    from types import SimpleNamespace

    from src.mod_agent.task_agent_v2_experiments import (
        _PROBE_PROFILE,
        _source,
        normalize_probe_path,
    )
    from src.mod_agent.task_agent_v2_tools import resolved_origin_arguments

    arguments = resolved_origin_arguments(origin, reader=lambda reference: _trusted_read(reference, state.store_root))
    ref, identity, _files = _source(state, arguments["source_revision_ref"])
    model_origin = {key: origin[key] for key in ("call_id", "response_ref", "arguments_ref")}
    if origin["name"] == "probe_submit":
        _require(set(output) == {"probe_artifact_ref", "source_revision_ref", "source_identity", "executed", "path_mapping"}
            and output["source_revision_ref"] == ref and output["source_identity"] == identity
            and output["executed"] is False, "PROBE_SUBMISSION_RECEIPT_CHANGED")
        probe = state.load(output["probe_artifact_ref"])
        profile = state.load(probe["profile_ref"])
        _require(profile == _PROBE_PROFILE, "PROBE_PROFILE_CHANGED")
        files = arguments["files"]
        _require(isinstance(files, list) and 0 < len(files) <= profile["max_files"], "PROBE_FILES_CHANGED")
        rows, mapping = [], []
        for row in files:
            path = normalize_probe_path(row["relative_path"])
            _require(isinstance(row["content"], str) and len(row["content"].encode("utf-8")) <= profile["max_file_bytes"],
                "PROBE_FILES_CHANGED")
            rows.append({"relative_path": path, "content": row["content"],
                "sha256": hashlib.sha256(row["content"].encode("utf-8")).hexdigest()})
            mapping.append({"submitted_path": row["relative_path"], "artifact_path": path})
        _require(len({row["relative_path"].casefold() for row in rows}) == len(rows)
            and sum(len(row["content"].encode("utf-8")) for row in rows) <= profile["max_total_bytes"], "PROBE_FILES_CHANGED")
        _require(probe == {"schema": "task-agent-probe.v2", "task_contract_ref": state.contract_ref,
            "source_revision_ref": ref, "source_identity": identity, "profile_ref": probe["profile_ref"],
            "entrypoint_id": arguments["entrypoint_id"], "files": rows, "path_mapping": mapping,
            "rationale": arguments["rationale"], "expected_observation": arguments["expected_observation"],
            "model_origin": model_origin} and output["path_mapping"] == mapping
            and arguments["entrypoint_id"] == "csharp_console", "PROBE_SUBMISSION_CHANGED")
        return

    original = state.load(output["result_ref"])
    request = original["request"]
    operation = state.head["operations"].get("experiment:" + origin["call_id"])
    _require(original.get("schema") == "task-agent-experiment-result.v2" and operation is not None
        and operation["request_hash"] == canonical_hash(request)
        and request["task_contract_ref"] == state.contract_ref and request["model_origin"] == model_origin
        and request["source_revision_ref"] == ref and request["source_identity"] == identity
        and request["verification_scope"] == "exploration_only", "EXPERIMENT_OPERATION_CHANGED")
    kind = "probe" if arguments["kind"] == "temporary_probe" else "registered_tests"
    selection = ("probe_artifact_ref",) if kind == "probe" else ("catalog_ref", "test_ids")
    _require(request["kind"] == kind and all(request[key] == arguments[key] for key in selection),
        "EXPERIMENT_SELECTION_CHANGED")
    probe = None
    if kind == "probe":
        from src.mod_agent.task_agent_v2_experience import _validated_action

        probe = state.load(request["probe_artifact_ref"])
        _require(probe.get("task_contract_ref") == state.contract_ref and probe.get("source_revision_ref") == ref
            and probe.get("source_identity") == identity and probe.get("profile_ref") == request["profile_ref"],
            "EXPERIMENT_PROBE_CHANGED")
        submissions = [call for call in known_calls if call["name"] == "probe_submit"
            and {key: call[key] for key in ("call_id", "response_ref", "arguments_ref")} == probe["model_origin"]]
        _require(len(submissions) == 1, "EXPERIMENT_PROBE_SUBMISSION_MISSING")
        submission = submissions[0]
        session = SimpleNamespace(state=state,
            owner=SimpleNamespace(profile=SimpleNamespace(to_dict=lambda: model_profile)))
        _response, _index, submitted = _validated_action(submission, session)
        _require(submitted["output"].get("probe_artifact_ref") == request["probe_artifact_ref"], "EXPERIMENT_PROBE_CHANGED")
        _validate_probe_receipt(state, submission, submitted["output"],
            receipt_ref=submission["execution_receipt_ref"], model_profile=model_profile)
    if output.get("executed") is True:
        from src.mod_agent.task_agent_v2_experience import _experiment_evidence

        _require(operation["result"] == output, "EXPERIMENT_RECEIPT_CHANGED")
        session = SimpleNamespace(state=state, actual_calls=[{**origin, "execution_receipt_ref": receipt_ref}],
            owner=SimpleNamespace(profile=SimpleNamespace(to_dict=lambda: model_profile)))
        evidence = _experiment_evidence(session, {origin["call_id"]})
        _require(len(evidence) == 1 and evidence[0]["result_ref"] == output["result_ref"], "EXPERIMENT_EVIDENCE_MISSING")
        observed = evidence[0]["observations"]
        logs = state.load(observed["logs_ref"])
        if kind == "probe":
            if observed["execution_kind"] == "controlled":
                _require(("operation_id" not in logs or logs["operation_id"] == origin["call_id"])
                    and ("observations" not in logs or logs["observations"] == observed.get("observations")),
                    "CONTROLLED_PROBE_LOG_CHANGED")
            else:
                _require(observed["execution_kind"] == "isolated" and logs.get("schema") == "task-agent-probe-execution.v2"
                    and logs.get("operation_id") == origin["call_id"]
                    and logs.get("source_revision_ref") == ref and logs.get("source_identity") == identity
                    and logs.get("probe") == probe and logs.get("runner_identity") == observed["runner_identity"],
                    "PROBE_LOG_BINDING_CHANGED")
                executed = logs["execution"]
                runtime = executed["runtime_execution"]
                _require(observed["exit_code"] == executed["exit_code"] and observed["passed"] == executed["passed"]
                    and observed["compiled_project_path"] == logs["project_path"]
                    and observed["source_manifest_sha256"] == canonical_hash(executed["source_manifest"])
                    and observed["dependency_manifest_sha256"] == canonical_hash(executed["dependency_manifest"])
                    and observed["observations"] == {"compiled": executed["compiled"], "build_status": executed.get("build_status"),
                        "dependency_failure": executed.get("dependency_failure"),
                        "build_diagnostics": executed.get("build_diagnostics"), "stdout": runtime["stdout"] if runtime else "",
                        "stderr": runtime["stderr"] if runtime else executed["compile_execution"]["stderr"]},
                    "PROBE_LOG_OBSERVATIONS_CHANGED")
                for run in [executed["compile_execution"], *([runtime] if runtime else [])]:
                    _require(read_bound_json(run["receipt_ref"]) == {key: value for key, value in run.items() if key != "receipt_ref"}
                        and run["policy_verified"] is True, "PROBE_CONTAINER_RECEIPT_CHANGED")
                    for field in ("create_ref", "inspect_before_ref", "inspect_after_ref"):
                        read_bound_json(run[field])
                _require(bool(logs["qualification_refs"]), "PROBE_QUALIFICATION_MISSING")
                for reference in logs["qualification_refs"]:
                    proof = read_bound_json(reference)
                    _require(proof.get("status") == "qualified" and proof.get("profile_ref") == request["profile_ref"]
                        and proof.get("runner_identity") == observed["runner_identity"] and proof.get("execution_kind") == "isolated"
                        and proof.get("boundaries") == {"filesystem": "isolated", "network": "denied", "process": "isolated"},
                        "PROBE_QUALIFICATION_CHANGED")
                    for reference in proof["execution_refs"]:
                        read_bound_json(reference)
    else:
        capability = request.get("capability")
        expected = {**operation["result"],
            "capability_reason": capability.get("reason", "qualified_runner_not_configured") if isinstance(capability, dict)
                else "qualified_runner_not_configured",
            "qualification_attempt_ref": capability.get("qualification_attempt_ref") if isinstance(capability, dict) else None}
        _require(kind == "probe" and output == expected and output["status"] == "capability_unavailable"
            and output["executed"] is False and output["grants_acceptance"] is False
            and "dispatched_ref" not in original
            and all(original.get(key) == value for key, value in operation["result"].items() if key != "result_ref"),
            "EXPERIMENT_UNEXECUTED_RECEIPT_CHANGED")


def _validate_public_reproduction_receipt(state, origin, arguments, output, reader):
    from src.mod_agent.domain.public_reproduction import (
        console_reproduction_feedback,
        public_reproduction_result,
    )
    from src.mod_agent.task_agent_v2_experiment_tools import public_reproduction_dispatch_binding

    revision = arguments["source_revision_ref"]
    model_origin = {key: origin[key] for key in ("call_id", "response_ref", "arguments_ref")}
    operation = state.head["operations"].get("experiment:" + origin["call_id"])
    if operation is None:
        rejection = state.load(output["rejection_ref"])
        reason = output.get("reason")
        _require(rejection == {"schema": "task-agent-reproduction-rejection.v2",
            "status": "rejected_before_execution", "reason": reason, "request_ref": origin["request_ref"],
            "source_revision_ref": revision, "model_origin": model_origin}
            and output.get("status") == "rejected" and output.get("executed") is False
            and output.get("version_ref") == revision and output.get("command_started") is False
            and isinstance(reason, str) and bool(reason)
            and (reason != "PUBLIC_REPRODUCTION_REVISION_CHANGED" or revision != state.current_revision_ref),
            "PUBLIC_REPRODUCTION_OUTCOME_UNCONFIRMED")
        return
    result_ref = operation["result"]["result_ref"]
    receipt = state.load(result_ref)
    request = receipt["request"]
    profile_ref = state.contract["execution_profile_ref"]
    binding = public_reproduction_dispatch_binding(state, origin, profile_ref, revision, reader=reader)
    registration = read_bound_json(profile_ref)["public_reproduction"]
    _require(receipt["schema"] == "task-agent-experiment-result.v2"
        and all(receipt.get(key) == value for key, value in operation["result"].items() if key != "result_ref")
        and canonical_hash(request) == operation["request_hash"]
        and request["source_revision_ref"] == revision and request["require_current_revision"] is True
        and request["model_origin"] == model_origin and request["dispatch_binding"] == binding,
        "PUBLIC_REPRODUCTION_RECEIPT_CHANGED")
    if registration.get("kind") == "dotnet_console":
        _require(request["kind"] == "public_reproduction" and request["registration"] == registration,
            "PUBLIC_REPRODUCTION_REGISTRATION_CHANGED")
        expected = console_reproduction_feedback(receipt, result_ref=result_ref)
    else:
        _require(request["kind"] == "public_test_discovery", "PUBLIC_REPRODUCTION_REGISTRATION_CHANGED")
        expected = public_reproduction_result(registration, revision, receipt)
    _require(output == expected, "PUBLIC_REPRODUCTION_OBSERVATION_CHANGED")
    return receipt


def _reconcile_checkpoint(state, checkpoint_ref, checkpoint, latest_path):
    from src.mod_agent.task_agent_execution import _admitted_response
    from src.mod_agent.task_agent_loop import measured_turn_usage

    value = deepcopy(checkpoint)
    loop, owner = value["loop"], value["owner"]
    receipts = []
    output_root = Path(owner["output_root"])
    _require(output_root.resolve().is_relative_to(state.store_root), "RECEIPT_DIRECTORY_OUTSIDE_STORE")
    if loop["phase"] == "provider_pending":
        reservation = owner["reservation"]
        reference = _ref(output_root / ("provider-outcome-" + reservation["reservation_id"] + ".json"))
        event = read_bound_json(reference)
        _require(event.get("status") == "responded" and event["reservation_id"] == reservation["reservation_id"]
            and event["turn"] == reservation["turn"] and event["reserved_ref"] == reservation["reserved_ref"],
            "PROVIDER_OUTCOME_UNCONFIRMED")
        response = read_bound_json(event["response_ref"])
        _admitted_response(response, value["details"]["model_profile"])
        if state.contract.get("tool_surface") == "intent-v2" or event.get("tool_surface") or (response.get("provider_diagnostic") or {}).get("intent_binding"):
            from src.mod_agent.intent_bridge import validate_turn_projection
            validate_turn_projection(event, lambda reference: _trusted_read(reference, state.store_root),
                                     required=state.contract.get("tool_surface") == "intent-v2")
        from src.mod_agent.interrupted_patch_admission import retained_request_from_document
        from src.mod_agent.task_agent_v2_context import validate_projected_request
        from src.mod_agent.task_agent_v2_working_state import (
            retain_model_statement,
            update_working_state,
        )
        effective = read_bound_json(event["request_ref"])
        expected = loop["request"]
        projection = validate_projected_request(expected, effective, state)
        current = projection["current_task_state"]
        boundary = {key: current.get(key) for key in ("task_contract_ref", "current_revision_ref",
            "binding_registry_ref", "current_check_ref")}
        _require(boundary == {"task_contract_ref": state.contract_ref,
            "current_revision_ref": value["task_head"]["current_revision_ref"],
            "binding_registry_ref": value["task_head"]["registry_ref"],
            "current_check_ref": value["session"]["current_check"]}, "PROVIDER_WORKING_BOUNDARY_CHANGED")
        # 为什么要有它：新请求的候选事实须由原源码状态复算；旧请求缺少该字段时保留原边界，不补写历史。
        if "current_candidate_ref" in current:
            _require(current["current_candidate_ref"] == state.current_candidate_ref,
                "PROVIDER_CANDIDATE_BOUNDARY_CHANGED")
        # 为什么要有它：provider_pending在请求准备前落盘，恢复应重建实际请求的观察状态而不是沿用旧边界。
        working = update_working_state(owner.get("working_state"), retained_request_from_document(expected),
            task_contract_ref=boundary["task_contract_ref"], current_revision_ref=boundary["current_revision_ref"],
            registry_ref=boundary["binding_registry_ref"], current_check_ref=boundary["current_check_ref"])
        owner["working_state"] = retain_model_statement(working, response,
            response_ref=event["response_ref"], source_boundary=boundary)
        if state.load(value["host_config_ref"]).get("semantic_state_enabled", False):
            from src.mod_agent.task_agent_v2_semantic_state import record_semantic_state
            # 为什么要有它：收到响应后的中断重建同一模型声明，不新增调用，也不按未投影历史扩大可引用范围。
            owner["working_state"] = record_semantic_state(owner["working_state"], response,
                actual_request=effective, request_ref=event["request_ref"], response_ref=event["response_ref"])
        owner["context_projection"] = deepcopy(current.get("context_budget"))
        measured = measured_turn_usage(response)
        usage = measured if measured is not None else {"unknown_usage_calls": 1}
        old_head, new_head = value["task_head"], state.head
        operation_id = "model-usage:" + reservation["reservation_id"]
        _require(set(new_head["operations"]) == set(old_head["operations"]) | {operation_id}
            and new_head["operations"][operation_id]["request_hash"] == canonical_hash({"kind": "resource_record", "usage": usage})
            and new_head["resources"] == {key: old_head["resources"].get(key, 0) + usage.get(key, 0)
                for key in set(old_head["resources"]) | set(usage)}
            and all(new_head[key] == old_head[key] for key in ("registry_ref", "current_revision_ref", "plan_ref")),
            "PROVIDER_RESOURCE_RECONCILIATION_FAILED")
        for call in response["tool_calls"]:
            arguments_ref = _write_bound(state.root / "reconciled" / (uuid4().hex + ".json"), call["arguments"])
            from src.mod_agent.task_agent_v2_tools import resolve_tool_arguments
            effective_args, resolution = resolve_tool_arguments(call["name"], call["arguments"], event["request_ref"])
            value["session"]["actual_calls"].append({**call, "response_ref": event["response_ref"], "arguments_ref": arguments_ref,
                "request_ref": event["request_ref"], "effective_arguments": effective_args, "argument_resolution": resolution})
        value["session"]["_actual_request_ref"] = deepcopy(event["request_ref"])
        value["details"]["provider_turns"].append(event)
        loop["usage_by_turn"].append({"turn": loop["model_turns"], "provider": response["provider"], "model": response["model"],
            "request_id": response.get("request_id"), "stop_reason": response.get("stop_reason"),
            "usage": measured, "usage_available": measured is not None})
        loop.update(phase="response_ready", pending_response=response, terminal=None)
        owner["reservation"].update(request_ref=event["request_ref"], response_ref=event["response_ref"],
            call_ids=[call["call_id"] for call in response["tool_calls"]])
        receipts.append(reference)
    elif loop["phase"] == "tool_pending":
        pending = [key for key, row in loop["call_records"].items() if row["status"] == "pending"]
        _require(len(pending) == 1, "PENDING_TOOL_IDENTITY_INVALID")
        call_id = pending[0]
        receipt_path = output_root / ("tool-receipt-" + canonical_hash(call_id) + ".json")
        _require(receipt_path.is_file(), "TOOL_OUTCOME_UNCONFIRMED")
        reference = _ref(receipt_path)
        receipt = read_bound_json(reference)
        origin = next(row for row in value["session"]["actual_calls"] if row["call_id"] == call_id)
        _require(receipt["origin"] == {key: item for key, item in origin.items() if key != "execution_receipt_ref"}
            and receipt["task_head"] == state.head, "TOOL_RECEIPT_CHANGED")
        from src.mod_agent.task_agent_v2_tools import (
            explanation_completion,
            resolved_origin_arguments,
            validate_origin_request,
        )
        def reader(reference):
            return _trusted_read(reference, state.store_root)
        validate_origin_request(origin, value["details"]["provider_turns"], reader=reader,
                                tool_surface=state.contract.get("tool_surface"))
        output, arguments, name = receipt["output"], resolved_origin_arguments(origin, reader=reader), origin["name"]
        if name == "plan_update":
            operation = state.head["operations"].get(call_id)
            expected = {"technical_plan_ref": state.head["plan_ref"], "binding_registry_ref": state.registry_ref}
            _require(operation is not None and operation["result"] == {"plan_ref": expected["technical_plan_ref"]}
                and operation["request_hash"] == canonical_hash({"kind": "plan_update", "plan": arguments["plan"]}),
                "MUTATION_RECEIPT_MISSING")
            actual_request = reader(origin["request_ref"]) if origin.get("request_ref") else {}
            new_candidate_fact = any("current_candidate_ref" in row.get("content", {}).get("current_task_state", {})
                for row in actual_request.get("messages", []) if isinstance(row.get("content"), dict))
            # 为什么要有它：新回执区分源码与候选；历史回执仍按当时的源码引用验真，不能追认其为真实候选。
            if new_candidate_fact or "current_revision_ref" in output:
                expected.update(current_revision_ref=state.current_revision_ref, candidate_ref=state.current_candidate_ref)
            else:
                expected["candidate_ref"] = state.current_revision_ref
            _require(output == expected, "PLAN_RECEIPT_BOUNDARY_CHANGED")
        elif name in {"candidate_submit", "binding_add"}:
            operation = state.head["operations"].get(call_id)
            _require(operation is not None and all(output.get(key) == item for key, item in operation["result"].items()),
                "MUTATION_RECEIPT_MISSING")
            if name == "candidate_submit":
                candidate = state.validate_candidate(output["candidate_ref"])
                _require(candidate["model_origin"] == {key: origin[key] for key in ("call_id", "response_ref", "arguments_ref")},
                    "CANDIDATE_ORIGIN_CHANGED")
        elif name == "candidate_check":
            from src.mod_agent.domain.csharp_repository_backend import validate_candidate_report_v2
            checked = state.load(output["check_ref"])
            _require(checked["candidate_ref"] == arguments["candidate_ref"], "CHECK_CANDIDATE_CHANGED")
            validate_candidate_report_v2(checked["report"], context=read_bound_json(checked["request_ref"]))
        elif name in {"probe_submit", "experiment_run"}:
            _validate_probe_receipt(state, origin, output, receipt_ref=reference,
                model_profile=value["details"]["model_profile"], known_calls=value["session"]["actual_calls"])
        elif name == "Run":
            _validate_public_reproduction_receipt(state, origin, arguments, output, reader)
        elif state.contract.get("external_tools_ref") and output.get("tool") == name:
            from src.mod_agent.repository_external_tools import EXTERNAL_TOOL_NAMES, load_registration
            external_ref = state.contract["external_tools_ref"]
            _require(name in EXTERNAL_TOOL_NAMES and name in load_registration(external_ref)["allowed_tools"]
                     and output.get("registration_sha256") == external_ref["sha256"], "EXTERNAL_TOOL_RECEIPT_CHANGED")
        elif name == "tool_search":
            from src.mod_agent.intent_catalog import discover_from_request

            _require(output == discover_from_request(reader(origin["request_ref"]), arguments), "TOOL_DISCOVERY_RECEIPT_CHANGED")
        elif state.contract.get("tool_menu_mode") and name in repository_navigation_tools.NAMES:
            _require(not state.contract.get("source_disclosure_ref"), "NAVIGATION_DISCLOSURE_CHANGED")
        elif name not in {"source_read", "candidate_read", "source_search", "check_feedback_read", "history_read", "finish",
                          "submit_explanation"}:
            raise ValueError("TASK_V2_RECOVERY_TOOL_REQUIRES_SPECIALIZED_RECONCILIATION")
        previous = loop["call_records"][call_id]
        projected = {"value": output, "execution": "executed", "version_identity": previous["version_identity"]}
        if name == "finish":
            checked = state.load(output["check_ref"])
            _require(receipt["session"]["current_check"] == output["check_ref"]
                and output["candidate_ref"] == state.current_revision_ref
                and checked["report"]["status"] == "passed", "FINISH_NOT_ACCEPTED")
            projected["completion_check"] = {"accepted": True, "candidate_ref": output["candidate_ref"],
                "check_ref": output["check_ref"], "whole_task_delivered": False}
        elif name == "submit_explanation":
            projected["completion_check"] = explanation_completion(state, origin, output, reader=reader,
                calls=value["session"]["actual_calls"], turns=value["details"]["provider_turns"])
        result = {"call_id": call_id, "name": name, "output": projected}
        previous.update(status="completed", result=result, output_format="task_agent_tool_result_v1")
        role = next(event["role"] for event in reversed(loop["events"])
            if event.get("event") == "tool_dispatch_started" and event.get("call_id") == call_id)
        event = {"event": "tool_dispatch_completed", "call_id": call_id, "role": role,
            "output_sha256": canonical_hash(projected), "model_budget": loop["model_budget"], "reconciled_receipt_ref": reference}
        loop["events"].append(event)
        origin["execution_receipt_ref"] = reference
        value["details"]["completed_tool_records"].append({**origin, "role": role, "event": event})
        value["session"] = receipt["session"]
        next(row for row in value["session"]["actual_calls"] if row["call_id"] == call_id)["execution_receipt_ref"] = reference
        loop.update(phase="dispatch_ready", terminal=None)
        receipts.append(reference)
    elif loop["phase"] in {"response_ready", "dispatch_ready"}:
        before, after = value["task_head"], state.head
        extra = set(after["operations"]) - set(before["operations"])
        expected_id = owner["reservation"]["reservation_id"] + ":tools:" + str(owner["tool_charge_count"] + 1)
        _require(extra == {expected_id} and all(after[key] == before[key]
            for key in ("registry_ref", "current_revision_ref", "plan_ref")), "CHARGE_RECONCILIATION_CHANGED")
        matched = []
        for path in output_root.glob("tool-resource-intent-*.json"):
            reference = _ref(path)
            intent = read_bound_json(reference)
            if intent.get("charge_id") == expected_id:
                matched.append((reference, intent))
        _require(len(matched) == 1, "CHARGE_INTENT_NOT_UNIQUE")
        reference, intent = matched[0]
        usage = intent["usage"]
        _require(intent["reservation"] == owner["reservation"]
            and after["operations"][expected_id]["request_hash"] == canonical_hash({"kind": "resource_record", "usage": usage})
            and set(usage) == {"reads", "observation_bytes"}
            and all(type(amount) is int and amount >= 0 for amount in usage.values())
            and after["resources"] == {key: before["resources"].get(key, 0) + usage.get(key, 0)
                for key in set(before["resources"]) | set(usage)}, "CHARGE_RECEIPT_CHANGED")
        owner["reads"] += usage["reads"]
        owner["observation_bytes"] += usage["observation_bytes"]
        owner["tool_charge_count"] += 1
        loop["read_units"] += usage["reads"]
        loop["observation_bytes"] += usage["observation_bytes"]
        if usage["observation_bytes"] == 0:
            loop["reads_charged"] = True
            loop["phase"] = "dispatch_ready"
        else:
            loop["pending_charge_replay"] = usage
        loop["terminal"] = None
        receipts.extend([reference, {"state_operation_ref": after["event_ref"]}])
    else:
        raise ValueError("TASK_V2_RECOVERY_UNKNOWN_ADVANCE_REQUIRES_RECONCILIATION")
    value["task_head"] = state.head
    value["reconciliation_ref"] = state.save("session-reconciliation", {"schema": "task-agent-session-reconciliation.v2",
        "previous_checkpoint_ref": checkpoint_ref, "receipts": receipts, "new_task_head": state.head,
        "actions_reexecuted": False, "model_calls_reissued": False})
    value["previous_checkpoint_ref"] = checkpoint_ref
    ref = state.save("session-checkpoint", value)
    temporary = latest_path.with_name(latest_path.name + "." + uuid4().hex)
    _write_bound(temporary, {"checkpoint_ref": ref, "host_config_ref": value["host_config_ref"]})
    os.replace(temporary, latest_path)
    return ref, value


def _bound_suspension_request(state, checkpoint):
    """Rebuild the ready request from the last send's immutable input and actual receipts.

    为什么要有它：检查点与assessment同时改hash仍不能改写实际发送历史，复制旧返回也不能制造四次执行。
    """
    from src.mod_agent.interrupted_patch_admission import retained_request_from_document

    root = state.store_root
    turns = checkpoint["details"]["provider_turns"]
    _require(bool(turns), "SUSPENSION_PROVIDER_EVIDENCE_REQUIRED")
    turn = turns[-1]
    directory = Path(turn["request_ref"]["path"]).parent
    original_turn = _trusted_read(_ref(directory / ("provider-outcome-" + turn["reservation_id"] + ".json")), root)
    _require(original_turn == turn, "SUSPENSION_PROVIDER_RECORD_CHANGED")
    audit = _trusted_read(turn["technical_input_audit_ref"], root)
    _require(audit["host_config_ref"] == checkpoint["host_config_ref"]
        and audit["actual_request_ref"] == turn["request_ref"], "SUSPENSION_REQUEST_BINDING_CHANGED")
    expected = _trusted_read(audit["loop_request_ref"], root)
    actual = _trusted_read(turn["request_ref"], root)
    states = [row["content"]["current_task_state"] for row in actual["messages"]
        if isinstance(row.get("content"), dict) and "current_task_state" in row["content"]]
    _require(len(states) == 1, "SUSPENSION_WORKING_STATE_REQUIRED")
    working_ref = states[0]["working_state_ref"]
    working = _trusted_read({"path": str(root / working_ref), "sha256": Path(working_ref).stem}, root)
    retained = checkpoint["owner"].get("working_state") or {}
    _require(all(retained.get(key) == working.get(key) for key in (
        "counts", "observed_call_ids", "returned_evidence_fingerprints", "consecutive_repeated_returns")),
        "SUSPENSION_WORKING_COUNTERS_CHANGED")
    response = _trusted_read(turn["response_ref"], root)
    _require(bool(response["tool_calls"]), "SUSPENSION_EXECUTED_RETURN_REQUIRED")
    results = []
    for call in response["tool_calls"]:
        # Scope: execution may resume in another directory after the original response was received.
        # 为什么要有它：模型请求与工具执行保留各自的真实原件，恢复不能靠旧请求目录猜测新执行回执位置。
        executions = [row for row in checkpoint["session"]["actual_calls"]
            if row.get("execution_receipt_ref") and row.get("request_ref") == turn["request_ref"]
            and all(row.get(key) == call[key] for key in ("call_id", "name", "arguments"))
            and _trusted_read(row["response_ref"], root) == response]
        _require(len(executions) == 1, "SUSPENSION_EXECUTION_RECEIPT_REQUIRED")
        executed = executions[0]
        receipt = _trusted_read(executed["execution_receipt_ref"], root)
        origin = receipt["origin"]
        _require(origin == {key: value for key, value in executed.items() if key != "execution_receipt_ref"}
            and origin.get("turn", turn["turn"]) == turn["turn"] and origin.get("request_ref") == turn["request_ref"]
            and all(origin[key] == call[key] for key in ("call_id", "name", "arguments"))
            and _trusted_read(origin["response_ref"], root) == response, "SUSPENSION_EXECUTION_ORIGIN_CHANGED")
        result = checkpoint["loop"]["call_records"][call["call_id"]]["result"]
        original_result = {"call_id": call["call_id"], "name": call["name"], "output": {
            "execution": "executed", "version_identity": canonical_hash({
                "contract": states[0]["task_contract_ref"], "revision": states[0]["current_revision_ref"]}),
            "value": receipt["output"]}}
        if call["name"] == "finish":
            output = receipt["output"]
            checked = state.load(output["check_ref"])
            accepted = (receipt["session"]["current_check"] == output["check_ref"]
                and checked["status"] == "passed" and checked["candidate_ref"] == output["candidate_ref"]
                and receipt["task_head"]["current_revision_ref"] == output["candidate_ref"])
            original_result["output"]["completion_check"] = {"accepted": accepted,
                "candidate_ref": output["candidate_ref"], "check_ref": output["check_ref"], "whole_task_delivered": False}
        elif call["name"] == "submit_explanation":
            from src.mod_agent.task_agent_v2_tools import explanation_completion

            original_result["output"]["completion_check"] = explanation_completion(
                state, origin, receipt["output"], reader=lambda ref: _trusted_read(ref, root),
                calls=checkpoint["session"]["actual_calls"], turns=checkpoint["details"]["provider_turns"])
        _require(result == original_result, "SUSPENSION_EXECUTION_RETURN_CHANGED")
        results.append(original_result)
    if expected["tool_results"]:
        expected["historical_tool_exchanges"].append({"tool_results": expected["tool_results"],
            "provider_state": expected["provider_state"], "insert_index": len(expected["messages"])
                if expected["tool_result_insert_index"] is None else expected["tool_result_insert_index"]})
    expected.update(tool_results=results, provider_state=response["provider_state"],
        tool_result_insert_index=len(expected["messages"]), response_format=None, tool_choice="auto", parallel_tool_calls=False)
    _require(expected == checkpoint["loop"]["request"], "SUSPENSION_REQUEST_HISTORY_CHANGED")
    return retained_request_from_document(expected)


def _ready_executed_batch(checkpoint, store_root):
    """Recognize a completed actual batch independently of retained history or pause flags.

    为什么要有它：删掉暂停标记不能免除原件完整性核验，未执行纠正和新源码上下文仍保留原恢复入口。
    """
    if checkpoint["loop"]["phase"] != "ready":
        return False
    turns = checkpoint["details"]["provider_turns"]
    if not turns or not turns[-1].get("response_ref"):
        return False
    turn = turns[-1]
    response = _trusted_read(turn["response_ref"], store_root)
    if not response["tool_calls"]:
        return False
    executed = []
    for call in response["tool_calls"]:
        # Scope: the original response declares calls even when checkpoint indexes were deleted.
        # 为什么要有它：缺少执行来源是证据损坏，不能被当成合法未执行批次而跳过完整历史核验。
        record = checkpoint["loop"]["call_records"].get(call["call_id"])
        _require(record is not None and record.get("name") == call["name"], "READY_RESPONSE_CALL_RECORD_REQUIRED")
        origins = [row for row in checkpoint["session"]["actual_calls"]
            if row.get("request_ref") == turn["request_ref"]
            and all(row.get(key) == call[key] for key in ("call_id", "name", "arguments"))
            and _trusted_read(row["response_ref"], store_root) == response]
        _require(bool(origins), "READY_RESPONSE_CALL_ORIGIN_REQUIRED")
        executed.append(any(row.get("execution_receipt_ref") for row in origins))
    if not all(executed):
        return False
    audit = _trusted_read(turn["technical_input_audit_ref"], store_root)
    return audit["host_config_ref"] == checkpoint["host_config_ref"]


def _validate_v2_suspension(state, checkpoint):
    from src.mod_agent.task_agent_v2_execution import (
        NAVIGATION_PROGRESS_POLICY,
        assess_v2_navigation_progress,
    )

    loop, suspension = checkpoint["loop"], checkpoint["loop"].get("suspension")
    _require(state.load(checkpoint["host_config_ref"]).get("progress_policy") == NAVIGATION_PROGRESS_POLICY,
        "SUSPENSION_POLICY_NOT_BOUND")
    _require(isinstance(suspension, dict) and set(suspension) == {
        "schema", "reason", "progress_assessment_ref"}
        and suspension["schema"] == "task-agent-suspension.v2", "SUSPENSION_REQUIRED")
    _require(loop["phase"] == "ready" and loop.get("pending_response") is None
        and loop.get("terminal") is None and loop.get("completion") is None
        and not any(row.get("status") in {"pending", "unknown"} for row in loop["call_records"].values())
        and not checkpoint["session"]["_check_inflight"] and not checkpoint["task_head"].get("pending_operation"),
        "SUSPENSION_BOUNDARY_INVALID")
    assessment = state.load(suspension["progress_assessment_ref"])
    expected = assess_v2_navigation_progress(None,
        _bound_suspension_request(state, checkpoint), task_contract_ref=state.contract_ref,
        current_revision_ref=checkpoint["task_head"]["current_revision_ref"],
        registry_ref=checkpoint["task_head"]["registry_ref"], current_check_ref=checkpoint["session"]["current_check"])
    _require(assessment == expected and assessment["should_suspend"] is True
        and suspension["reason"] == assessment["reason"], "SUSPENSION_ASSESSMENT_CHANGED")
    return assessment


def _validate_suspension_acknowledgement(state, checkpoint):
    reference = checkpoint["owner"].get("suspension_acknowledgement_ref")
    if reference is None:
        return
    # Scope: explicit continue consumes one existing pause; counters remain cumulative.
    # 为什么要有它：一次人工继续只放过已经确认的暂停点，不能伪造较新进度或抹掉重复记录。
    prior, visited = checkpoint.get("previous_checkpoint_ref"), set()
    while prior is not None and prior != reference:
        _require(prior not in visited, "CHECKPOINT_CHAIN_CYCLIC")
        visited.add(prior)
        prior = state.load(prior).get("previous_checkpoint_ref")
    _require(prior == reference, "SUSPENSION_ACKNOWLEDGEMENT_NOT_ANCESTOR")
    acknowledged = state.load(reference)
    _require(acknowledged["task_contract_ref"] == checkpoint["task_contract_ref"], "SUSPENSION_TASK_CHANGED")
    assessment = _validate_v2_suspension(state, acknowledged)
    _require(all(checkpoint["loop"]["call_records"].get(key) == value
        for key, value in acknowledged["loop"]["call_records"].items()), "SUSPENSION_ACKNOWLEDGEMENT_HISTORY_CHANGED")
    _require(assessment["returned_call_count"] <= len(checkpoint["loop"]["call_records"]),
        "SUSPENSION_ACKNOWLEDGEMENT_COUNT_CHANGED")


def inspect_v2_suspension(*, artifact_store_root, checkpoint_ref):
    """Read the exact intentional pause without reconciling or executing anything.

    为什么要有它：普通查询和接管需要可信保存状态，查看暂停不能偷偷恢复模型或追加副作用。
    """
    loaded = load_task_agent_checkpoint(artifact_store_root=artifact_store_root, checkpoint_ref=checkpoint_ref)
    state, checkpoint, host = loaded["state"], loaded["checkpoint"], loaded["host"]
    _validate_v2_suspension(state, checkpoint)
    suspension = checkpoint["loop"]["suspension"]
    return {"status": "suspended", "run_id": host["graph_state"]["run_id"],
        "request_id": host["graph_state"]["request_id"], "reason": suspension["reason"],
        "resume_ref": _ref(state.store_root / loaded["checkpoint_ref"]),
        "progress_receipt_ref": _ref(state.store_root / suspension["progress_assessment_ref"]),
        "task_contract_ref": state.contract_ref, "current_candidate_ref": state.current_candidate_ref,
        "current_check_ref": checkpoint["session"]["current_check"],
        "deadline_utc": checkpoint["owner"].get("deadline_utc", host["deadline_utc"]),
        "cumulative_resources": deepcopy(state.head["resources"]),
        "model_call_budget": deepcopy(checkpoint["loop"]["model_budget"]), "whole_task_delivered": False}


def load_task_agent_checkpoint(*, artifact_store_root, checkpoint_ref, reconcile=False):
    from src.mod_agent.task_agent_execution import _source_facts

    root = Path(artifact_store_root).resolve(strict=True)
    if Path(checkpoint_ref).is_absolute():
        checkpoint_ref = Path(checkpoint_ref).resolve(strict=True).relative_to(root).as_posix()
    checkpoint = load_v2_artifact(root, checkpoint_ref)
    _require(checkpoint.get("schema") == "task-agent-session-checkpoint.v2", "CHECKPOINT_SCHEMA_INVALID")
    state = TaskAgentV2State(root, checkpoint["task_contract_ref"])
    _require(not state.head.get("superseded_by_contract_ref"), "TASK_CONTRACT_SUPERSEDED")
    latest = state.root / "session-checkpoints" / (canonical_hash(state.contract_ref) + ".json")
    _no_links(latest)
    _require(json.loads(latest.read_bytes())["checkpoint_ref"] == checkpoint_ref, "CHECKPOINT_SUPERSEDED")
    host = state.load(checkpoint["host_config_ref"])
    from src.mod_agent.task_agent_v2_execution import NAVIGATION_PROGRESS_POLICY
    from src.mod_agent.task_agent_v2_working_state import EARLY_REPEATED_RETURN_GUIDANCE_POLICY

    _require(host.get("progress_policy") in {None, NAVIGATION_PROGRESS_POLICY}, "PROGRESS_POLICY_INVALID")
    _require(host.get("repeated_return_guidance_policy") in {None, EARLY_REPEATED_RETURN_GUIDANCE_POLICY},
        "REPEATED_RETURN_GUIDANCE_POLICY_INVALID")
    _require(type(host.get("semantic_state_enabled", False)) is bool, "SEMANTIC_STATE_FLAG_INVALID")
    _require(host["task_contract_ref"] == state.contract_ref and Path(host["artifact_store_root"]).resolve() == root, "HOST_TASK_CHANGED")
    _validate_host_binding(state, checkpoint, host)
    _require(all(_ref(ref["path"]) == ref for ref in host["owner_refs"]), "OWNER_CODE_CHANGED")
    read_bound_json(host["worker_configuration_ref"])
    if host["experience_configuration_ref"] is not None:
        read_bound_json(host["experience_configuration_ref"])
    _require(_source_facts(tuple(Path(path) for path in host["allowed_read_roots"])) == host["source_facts"], "SOURCE_CHANGED")
    _require(not state.head.get("pending_operation"), "STATE_OPERATION_REQUIRES_RECONCILIATION")
    if state.head != checkpoint["task_head"] or checkpoint["loop"]["phase"] in {"provider_pending", "tool_pending"}:
        _require(reconcile, "PENDING_DISPATCH_REQUIRES_RECONCILIATION")
        checkpoint_ref, checkpoint = _reconcile_checkpoint(state, checkpoint_ref, checkpoint, latest)
    _require(not checkpoint["session"]["_check_inflight"], "CHECK_REQUIRES_RECONCILIATION")
    _validate_resource_chain(state, checkpoint, host)
    _validate_call_evidence(checkpoint, root, host)
    _validate_suspension_acknowledgement(state, checkpoint)
    if checkpoint["loop"].get("suspension") is not None:
        _validate_v2_suspension(state, checkpoint)
    elif host.get("progress_policy") == NAVIGATION_PROGRESS_POLICY and _ready_executed_batch(checkpoint, root):
        _bound_suspension_request(state, checkpoint)
    from src.mod_agent.task_agent_v2_working_state import validate_working_state
    navigation_source = None
    working = checkpoint["owner"].get("working_state")
    if isinstance(working, dict) and "consecutive_navigation_returns" in working:
        # 为什么要有它：恢复导航窗口只信实际请求绑定的工作状态，不能用检查点自报起点证明自身。
        turns = checkpoint["details"]["provider_turns"]
        _require(bool(turns), "NAVIGATION_REQUEST_MISSING")
        actual_request = _trusted_read(turns[-1]["request_ref"], root)
        states = [row["content"]["current_task_state"] for row in actual_request["messages"]
            if isinstance(row.get("content"), dict) and "current_task_state" in row["content"]]
        _require(len(states) == 1, "NAVIGATION_REQUEST_AMBIGUOUS")
        working_ref = states[0]["working_state_ref"]
        navigation_source = _trusted_read({"path": str(root / working_ref), "sha256": Path(working_ref).stem}, root)
    validate_working_state(checkpoint["owner"].get("working_state"),
        responses=[_trusted_read(row["response_ref"], root) for row in checkpoint["details"]["provider_turns"]
            if row.get("response_ref")], call_records=checkpoint["loop"]["call_records"], navigation_source=navigation_source)
    if host.get("semantic_state_enabled", False):
        from src.mod_agent.task_agent_v2_semantic_state import validate_semantic_state
        validate_semantic_state(checkpoint["owner"].get("working_state"), [
            {"request_ref": row["request_ref"], "response_ref": row["response_ref"],
             "request": _trusted_read(row["request_ref"], root), "response": _trusted_read(row["response_ref"], root)}
            for row in checkpoint["details"]["provider_turns"] if row.get("response_ref")])
    return {"checkpoint_ref": checkpoint_ref, "checkpoint": checkpoint, "host": host, "state": state}


def _activate_delivery_rebase(root, rebase_ref):
    from src.mod_agent.task_agent_v2_delivery import validate_v2_delivery_rebase

    record = validate_v2_delivery_rebase(artifact_store_root=root, rebase_ref=rebase_ref)
    state = TaskAgentV2State(root, record["new_task_contract_ref"])
    latest = state.root / "session-checkpoints" / (canonical_hash(state.contract_ref) + ".json")
    _no_links(latest)
    if latest.exists():
        return json.loads(latest.read_bytes())["checkpoint_ref"]
    prior = state.load(record["prior_checkpoint_ref"])
    old_host = state.load(record["prior_host_config_ref"])
    _require(prior["host_config_ref"] == record["prior_host_config_ref"]
        and prior["task_contract_ref"] == record["prior_task_contract_ref"]
        and all(_ref(reference["path"]) == reference for reference in old_host["owner_refs"]), "REBASE_PRIOR_HOST_CHANGED")
    _validate_call_evidence(prior, root, old_host)
    overrides = record["host_overrides"]
    host = {**deepcopy(old_host), **{key: deepcopy(value) for key, value in overrides.items() if key != "model_budget"},
        "rebase_ref": rebase_ref, "prior_host_config_ref": record["prior_host_config_ref"]}
    feedback = state.load(record["failure_feedback_ref"]) if record.get("failure_feedback_ref") else None
    message = {"role": "user", "content": {"source_context_transition": {
        "origin": "execution_host", "rebase_ref": rebase_ref, "prior_task_contract_ref": record["prior_task_contract_ref"],
        "task_contract_ref": state.contract_ref, "current_revision_ref": state.current_revision_ref,
        "binding_registry_ref": state.registry_ref, "public_delivery_feedback": feedback,
        "old_source_views_valid": False, "old_check_valid": False, "new_apply_approval_granted": False,
        "reason": "为什么要有它：交付失败后的修订以已核验的实际源码为起点，历史观察保留，旧前像和精确diff批准不沿用。"}}}
    host["source_context_messages"] = [*host.get("source_context_messages", []), message]
    host_ref = state.save("host-recovery-config", host)
    with state._transaction("host-recovery-config", {"kind": "host_recovery_config", "host_config_ref": host_ref}) as (_head, result, _replay):
        result["host_config_ref"] = host_ref
    checkpoint = deepcopy(prior)
    checkpoint.update(host_config_ref=host_ref, task_contract_ref=state.contract_ref,
        task_head=state.head, previous_checkpoint_ref=record["prior_checkpoint_ref"], rebase_ref=rebase_ref)
    checkpoint["loop"]["request"]["messages"].append(message)
    checkpoint["loop"].update(phase="ready", pending_response=None, reads_charged=False, observations_charged=False,
        pending_charge_replay=None, completion=None, terminal=None, model_budget=deepcopy(overrides["model_budget"]))
    checkpoint["session"].update(current_check=None, _check_inflight=False)
    checkpoint["details"].update(workspace_root=host["workspace_root"], allowed_edit_paths=host["allowed_edit_paths"],
        source_before=host["source_facts"], rebase_ref=rebase_ref,
        historical_execution_ref=record["historical_execution_ref"])
    ref = state.save("session-checkpoint", checkpoint)
    latest.parent.mkdir(parents=True, exist_ok=True)
    temporary = latest.with_name(latest.name + "." + uuid4().hex)
    _write_bound(temporary, {"checkpoint_ref": ref, "host_config_ref": host_ref})
    os.replace(temporary, latest)
    return ref


@contextmanager
def _recovery_execution_trace(owner, host, checkpoint_ref):
    """Retain one recovery invocation without replacing the original run trace.

    为什么要有它：恢复模型的真实发送内容及新增用量也必须可核验，不能由旧调用的真实性代替。
    """
    from src.mod_agent.patch_execution_trace import PatchExecutionTraceConfiguration
    from src.mod_agent.task_agent_loop import TaskAgentSuspended

    graph = host["graph_state"]
    configuration = PatchExecutionTraceConfiguration()
    observations, returned = {}, {}
    trace = configuration.make_trace(run_id=graph["run_id"], request_id=graph["request_id"],
        feature_id=graph["feature_id"], artifact_store_root=owner.store.root,
        recorder=lambda row: observations.update({row["id"]: row}), root_name="product.recovery")
    trace.context.metadata["local_body_root"] = str(owner.output_root)
    failure = None
    try:
        with trace.activate():
            yield returned
    except BaseException as error:
        failure = error
        raise
    finally:
        summary = configuration.finish(trace)
        summary.update(trace_id=trace.context.trace_id, session_id=trace.session_id, environment=trace.environment)
        receipt = getattr(owner, "_receipt", None)
        document = {"schema_version": "task_agent_recovery_execution_v1",
            "run_id": graph["run_id"], "request_id": graph["request_id"],
            "resumed_from_checkpoint_ref": checkpoint_ref,
            "v2_checkpoint_ref": owner.v2_checkpoint_ref,
            "native_execution_ref": receipt.execution_ref if receipt is not None else None,
            "status": "suspended" if isinstance(failure, TaskAgentSuspended) else "failed" if failure else "returned",
            "error_type": type(failure).__name__ if failure else None,
            "execution_trace": summary, "execution_observations": observations,
            "model_calls_performed": sum(row.get("kind") == "generation" for row in observations.values()),
            "model_call_count_basis": "observed_transport_started_in_this_invocation_not_cumulative_budget"}
        try:
            returned["recovery_execution_ref"] = owner._save("recovery-execution.json", document)
            if failure is not None:
                failure.recovery_execution_ref = returned["recovery_execution_ref"]
        except Exception as error:
            returned["recovery_execution_status"] = "unavailable"
            returned["recovery_execution_error"] = type(error).__name__


def resume_v2_task_agent(*, artifact_store_root, checkpoint_ref):
    return _resume_reporting(artifact_store_root=artifact_store_root, checkpoint_ref=checkpoint_ref)


def _resume_reporting(*, artifact_store_root, checkpoint_ref, held_lock=None):
    from src.mod_agent.run_outcome_finalization import finalize_continuation
    from src.mod_agent.task_agent_loop import TaskAgentSuspended

    try:
        result = _resume_v2_task_agent(artifact_store_root=artifact_store_root, checkpoint_ref=checkpoint_ref,
            **({"held_lock": held_lock} if held_lock is not None else {}))
    except TaskAgentSuspended:
        raise
    except Exception as error:
        error.outcome_finalization = finalize_continuation(artifact_store_root=artifact_store_root, event="recovery_return",
            checkpoint_ref=checkpoint_ref, error=error)
        raise
    return {**result, **finalize_continuation(artifact_store_root=artifact_store_root,
        event="recovery_return", checkpoint_ref=checkpoint_ref, result=result)}


def _resume_v2_task_agent(*, artifact_store_root, checkpoint_ref, held_lock=None):
    """Reconstruct the same trusted owner and shared loop; never allocate a task.

    为什么要有它：CLI恢复必须消耗原合同、原模型和原累计账本，而不是暗中重开一次尝试。
    """
    from src.mod_agent.artifacts import ArtifactStore
    from src.mod_agent.external_patch import (
        EXTERNAL_PATCH_PROFILE_VERSION,
        OPENAI_TASK_PROFILE_VERSION,
        RunRequestExternalAssembly,
        external_profile_from_document,
        validate_external_task_identity,
    )
    from src.mod_agent.local_entry import (
        LocalOllamaInitialPatchProfileV1,
        _reserve_request_model_call,
    )
    from src.mod_agent.model_admission import (
        assert_ollama_model_identity_stable,
        read_ollama_model_identity,
        validate_ollama_context_window,
        validate_ollama_model_identity,
    )
    from src.mod_agent.patch_worker_configuration import PatchWorkerConfiguration
    from src.mod_agent.task_agent_v2_execution import (
        TaskAgentExecutionV2,
        earliest_task_deadline_utc,
        task_deadline_utc_from_environment,
    )

    root = Path(artifact_store_root).resolve(strict=True)
    if Path(checkpoint_ref).is_absolute():
        checkpoint_ref = Path(checkpoint_ref).resolve(strict=True).relative_to(root).as_posix()
    initial = load_v2_artifact(root, checkpoint_ref)
    if initial.get("schema") == "task-agent-delivery-receipt.v2":
        _require(initial.get("status") == "build_failed", "CONFIRMED_DELIVERY_FAILURE_REQUIRED")
        from src.mod_agent.task_agent_v2_delivery import prepare_v2_delivery_rebase
        prepared = prepare_v2_delivery_rebase(artifact_store_root=root, receipt_ref=checkpoint_ref,
            operation_id="delivery-feedback:" + canonical_hash(checkpoint_ref))
        resumed = resume_v2_task_agent(artifact_store_root=root, checkpoint_ref=prepared["rebase_ref"])
        return {**resumed, "resumed_from_delivery_receipt_ref": checkpoint_ref}
    rebase_ref = checkpoint_ref if initial.get("schema") == "task-agent-delivery-rebase.v2" else None
    initial_host = load_v2_artifact(root, initial["prior_host_config_ref"] if rebase_ref else initial["host_config_ref"])
    _validate_executing_owners(initial_host)
    lock_key = initial_host["logical_session_key"]
    lock_path = root / "v2" / "session-locks" / (canonical_hash(lock_key) + ".lock")
    _require(held_lock is None or (not held_lock.closed and Path(held_lock.name).resolve() == lock_path),
        "RECOVERY_LOCK_MISMATCH")
    with single_task_lock(root, lock_key) if held_lock is None else nullcontext():
        if rebase_ref is not None:
            checkpoint_ref = _activate_delivery_rebase(root, rebase_ref)
        loaded = load_task_agent_checkpoint(artifact_store_root=artifact_store_root, checkpoint_ref=checkpoint_ref, reconcile=True)
        host, checkpoint = loaded["host"], loaded["checkpoint"]
        completion = checkpoint["loop"].get("completion")
        if completion and completion.get("accepted") and "candidate_ref" in completion:
            from src.mod_agent.task_agent_v2_review_revision import review_decision

            if review_decision(root, completion["candidate_ref"]):
                raise ValueError("TASK_V2_RECOVERY_REVIEW_ALREADY_DECIDED")
        deadline_utc = earliest_task_deadline_utc(host["deadline_utc"], checkpoint["owner"].get("deadline_utc"),
            task_deadline_utc_from_environment())
        _require(deadline_utc is None or time.time() < deadline_utc, "DEADLINE_EXPIRED")
        worker = PatchWorkerConfiguration.load(host["worker_configuration_ref"]["path"])
        _require(worker.reference == host["worker_configuration_ref"], "WORKER_CHANGED")
        evaluator = worker.behavior_evaluator()
        _require(evaluator.verification_identity() == host["verification_identity"], "VERIFIER_CHANGED")
        external = None
        if host["model_profile"].get("profile_version") in {OPENAI_TASK_PROFILE_VERSION, EXTERNAL_PATCH_PROFILE_VERSION}:
            profile = external_profile_from_document(host["model_profile"])
            external = RunRequestExternalAssembly(profile=profile, source_disclosure=host["source_disclosure"])
            validate_external_task_identity(profile, external.identity, host["expected_model_identity"])
            identity_reader = external.read_task_identity
        else:
            profile = LocalOllamaInitialPatchProfileV1(**host["model_profile"])
            observed = read_ollama_model_identity(profile.base_url, profile.model)
            validate_ollama_model_identity(observed, expected_base_url=profile.base_url, expected_model=profile.model)
            assert_ollama_model_identity_stable(expected=host["expected_model_identity"], observed=observed)
            validate_ollama_context_window(observed, requested_context_window=profile.context_window)
            identity_reader = read_ollama_model_identity
        budget = validate_budget(checkpoint["loop"]["model_budget"])

        def reserve(role):
            updated = _reserve_request_model_call(budget, role)
            budget.clear()
            budget.update(updated)

        def validate_providers():
            _require(PatchWorkerConfiguration.load(host["worker_configuration_ref"]["path"]).reference == worker.reference
                and evaluator.verification_identity() == host["verification_identity"], "PROVIDERS_CHANGED")

        output = Path(host["original_output_root"]) / ("resume-" + uuid4().hex)
        owner = TaskAgentExecutionV2(artifact_store=ArtifactStore(artifact_store_root), workspace_root=host["workspace_root"],
            profile=profile, policy=worker.policy,
            behavior_evaluator=evaluator, worker_configuration_ref=worker.reference,
            expected_model_identity=host["expected_model_identity"], identity_reader=identity_reader,
            client_factory=external.task_agent_client if external is not None else None,
            source_disclosure=deepcopy(host.get("source_disclosure")),
            providers={}, validate_providers=validate_providers, reserve_model_call=reserve,
            budget_snapshot=lambda: deepcopy(budget), allowed_edit_paths=tuple(host["allowed_edit_paths"]),
            allowed_read_roots=tuple(host["allowed_read_roots"]), output_root=output,
            deadline_utc=deadline_utc, candidate_mode=host["candidate_mode"],
            delivery_goal=host.get("delivery_goal", "repair"),
            experience_configuration_ref=host["experience_configuration_ref"],
            semantic_state_enabled=host.get("semantic_state_enabled", False),
            repeated_return_guidance_policy=host.get("repeated_return_guidance_policy"),
            **({"registered_task_binding_ref": deepcopy(host["registered_task_binding_ref"])}
               if host.get("registered_task_binding_ref") is not None else {}))
        _require(asdict(owner.policy) == host["policy"], "POLICY_CHANGED")
        owner._resume_v2 = loaded
        owner._resume_lock_held = True
        with _recovery_execution_trace(owner, host, loaded["checkpoint_ref"]) as recovery_trace:
            outcome = owner(deepcopy(host["graph_state"]))
            if outcome.status == "candidate_ready":
                from src.mod_agent.task_agent_v2_delivery import finish_resumed_v2_handoff
                result = finish_resumed_v2_handoff(owner=owner, outcome=outcome, state=deepcopy(host["graph_state"]))
            elif outcome.status == "explained":
                from src.mod_agent.task_agent_v2_handoff import validate_task_agent_explanation_v2

                graph_state = host["graph_state"]
                result = {"status": "explained", "current_stage": "explained",
                    "run_root": str(owner.workspace_root), "run_id": graph_state["run_id"],
                    "request_id": graph_state["request_id"], "feature_id": graph_state["feature_id"],
                    "task_agent_outcome": outcome.to_dict(), "task_agent_execution_ref": outcome.execution_ref,
                    "explanation": validate_task_agent_explanation_v2(outcome, store=owner.store),
                    "explanation_ref": outcome.explanation_ref, "model_call_count": outcome.budget_after["consumed"],
                    "actual_write_performed": False, "patch_payload_parser_entered": False}
            else:
                result = {"status": outcome.status, "run_id": host["graph_state"]["run_id"],
                    "request_id": host["graph_state"]["request_id"], "outcome": outcome.to_dict()}
            learning = owner.complete_terminal_learning()
            timing_ref = owner.observe_task_boundary("resumed_product_return", status=result["status"])
        result = {**result, "v2_checkpoint_ref": owner.v2_checkpoint_ref,
            **({"resumed_from_rebase_ref": rebase_ref} if rebase_ref else {}),
            "resumed_from_checkpoint_ref": loaded["checkpoint_ref"], "new_task_created": False,
            "strategy_learning": learning,
            "task_timing_ref": timing_ref, **recovery_trace,
            "cumulative_resources": loaded["state"].head["resources"]}
        if outcome.status == "explained":
            from src.mod_agent.local_entry import _persist_graph_terminal_result

            # 为什么要有它：恢复续接负责唯一 Run Outcome；同一个持久化入口仅登记解释终态和原件。
            _persist_graph_terminal_result(run_root=owner.workspace_root, run_id=result["run_id"],
                request_id=result["request_id"], summary=result, model_call_count=result["model_call_count"],
                patch_payload_parser_entered=False, actual_write_performed=False, finalize_outcome=False)
        return result
