"""Reconstruct current, delivered public reproduction evidence for an explanation."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from src.libs.llm.agent_turn import AgentTurnProviderError, _parse_ollama_tool_call
from src.mod_agent.model_qualification import read_bound_json
from src.mod_agent.task_agent_loop import _valid_reproduction_reminder


def _tool_results(request):
    yield from request.get("tool_results", ())
    for exchange in request.get("historical_tool_exchanges", ()):
        yield from exchange.get("tool_results", ())


def _after_reminder(request, provider_ref, revision, operation, wire_name, reader):
    for row in _tool_results(request):
        output = row.get("output", {})
        if (row.get("name") == "submit_explanation" and _valid_reproduction_reminder(output)
                and output.get("source_revision_ref") == revision and output.get("operation") == operation):
            if any(sent == output for sent in _wire_tool_outputs(provider_ref, row["call_id"], wire_name, reader,
                    bind_unlabelled_call=True)):
                return True
    return False


def _observed_in(request, call_id, displayed):
    return any(row.get("name") == "Run" and row.get("call_id") == call_id
        and isinstance(row.get("output"), dict) and row["output"].get("execution") == "executed"
        and row["output"].get("value") == displayed for row in _tool_results(request))


def _ollama_reminder_call(assistant, name, call_id):
    if assistant.get("role") != "assistant" or not isinstance(assistant.get("tool_calls"), list):
        return False
    # 为什么要有它：解释必须独立提交，Ollama 的工具回执可用前一条单工具原生消息绑定调用身份。
    if len(assistant["tool_calls"]) != 1:
        return False
    try:
        call = _parse_ollama_tool_call(assistant["tool_calls"][0])
    except (AgentTurnProviderError, ValueError, TypeError):
        return False
    return call.name == name and call.call_id == call_id


def _wire_tool_outputs(reference, call_id, name, reader, *, bind_unlabelled_call=False):
    if reference is None:
        return
    try:
        wire = reader(reference)
    except (OSError, ValueError, TypeError):
        return
    rows = wire.get("messages", wire.get("input", ()))
    for index, row in enumerate(rows):
        if row.get("type") == "function_call_output" and row.get("call_id") == call_id:
            content = row.get("output")
        elif (row.get("role") == "tool" and (row.get("tool_name") or row.get("name")) == name
                and row.get("tool_call_id", call_id) == call_id):
            if bind_unlabelled_call and "tool_call_id" not in row and (
                    index == 0 or not _ollama_reminder_call(rows[index - 1], name, call_id)):
                continue
            content = row.get("content")
        else:
            continue
        try:
            output = json.loads(content) if isinstance(content, str) else content
        except ValueError:
            continue
        if isinstance(output, dict):
            yield output


def _delivered_on_wire(reference, call_id, displayed, reader, wire_name="Run"):
    return any(output.get("execution") == "executed" and output.get("value") == displayed
        for output in _wire_tool_outputs(reference, call_id, wire_name, reader))


def _attempt(state, origin, *, turns, requests, reader, revision=None):
    from src.mod_agent.task_agent_v2_recovery import _validate_public_reproduction_receipt
    from src.mod_agent.task_agent_v2_tools import resolved_origin_arguments, validate_origin_request

    revision, call_id = revision or state.current_revision_ref, origin["call_id"]
    try:
        dispatch = [turn for turn in turns if turn["turn"] == origin["turn"]
            and turn.get("status") == "responded" and turn["request_ref"] == origin["request_ref"]
            and turn.get("response_ref")]
        if len(dispatch) != 1:
            return None
        response = reader(origin["response_ref"])
        expected = {"call_id": call_id, "name": "Run", "arguments": {"target": "repro"}}
        if ([row for row in response["tool_calls"] if row["call_id"] == call_id] != [expected]
                or reader(origin["arguments_ref"]) != expected["arguments"]):
            return None
        arguments = resolved_origin_arguments(origin, reader=reader)
        if arguments != {"target": "repro", "source_revision_ref": revision}:
            return None
        # 为什么要有它：轮次与工具来源各自保存同一响应的引用，按核验后的内容绑定这两个原件。
        validate_origin_request(origin, dispatch, reader=reader, tool_surface=state.contract.get("tool_surface"))
        receipt = reader(origin["execution_receipt_ref"])
        # 为什么要有它：产品执行原件另附派发事件和结果引用，回执原有调用身份仍须逐项相等。
        if (receipt["origin"] != {key: value for key, value in origin.items()
                if key not in {"execution_receipt_ref", "role", "event", "result_ref"}}
                or receipt["task_head"]["contract_ref"] != state.contract_ref
                or receipt["task_head"]["current_revision_ref"] != revision):
            return None
        displayed = receipt["output"]
        result = _validate_public_reproduction_receipt(state, origin, arguments, displayed, reader) or {}
        if result and result["request"].get("task_contract_ref") != state.contract_ref:
            return None
        entry = state.head["operations"].get("experiment:" + call_id)
        result_ref = entry["result"]["result_ref"] if entry is not None else None
        observations = result.get("observations", {})
        configuration = reader(origin["request_ref"])
    except (KeyError, OSError, ValueError, TypeError):
        return None
    delivered = next((turn for turn, request in requests if turn["turn"] > origin["turn"]
        and _observed_in(request, call_id, displayed)
        and _delivered_on_wire(turn.get("provider_request_ref"), call_id, displayed, reader,
                               "ReproduceIssue" if state.contract.get("tool_menu_mode") else "Run")), None)
    attempted = result.get("executed") is True
    operation = displayed.get("operation")
    if operation is None:
        facts = next((message["content"]["current_task_state"].get("experiment_capabilities", {})
            for message in configuration.get("messages", []) if message.get("role") == "user"
            and isinstance(message.get("content"), dict) and "current_task_state" in message["content"]), {})
        operation = (facts.get("public_reproduction") or {}).get("operation")
    wire_name = "SubmitExplanation" if state.contract.get("tool_surface") == "intent-v2" else "submit_explanation"
    reminded = any(turn["turn"] <= origin["turn"] and _after_reminder(
        request, turn.get("provider_request_ref"), revision, operation, wire_name, reader) for turn, request in requests)
    verified = bool(attempted and delivered and displayed.get("command_started") is True
        and displayed.get("status") in {"observed", "passed", "failed"})
    return {"attempted": attempted, "status": displayed["status"],
        "command_started": displayed.get("command_started"), "feedback_delivered": delivered is not None,
        "initiator": ("reminded" if reminded else "autonomous") if attempted else "none",
        "operation": operation, "source_revision_ref": revision, "result_ref": result_ref,
        "receipt_ref": deepcopy(origin["execution_receipt_ref"]),
        "feedback_request_ref": deepcopy(delivered["request_ref"]) if delivered else None,
        "feedback_provider_request_ref": deepcopy(delivered.get("provider_request_ref")) if delivered else None,
        "reason": displayed.get("reason"), "result": deepcopy(displayed.get("result")),
        **({"diagnostic_source_matches": deepcopy(displayed["diagnostic_source_matches"])}
           if displayed.get("diagnostic_source_matches") else {}),
        "reports": deepcopy(observations.get("reports")), "verification_ref": deepcopy(displayed.get("verification_ref"))}, verified


def reproduction_evidence(state, request_ref, *, calls=(), turns=(), reader=read_bound_json):
    """Return the strongest current observation, keeping attempt and delivery separate.

    为什么要有它：可追查的执行原件与模型实际收到的观察共同证明答复能依据本次复现，旧结果和未发送的摘要不具备该证明。
    """
    empty = {"attempted": False, "status": "not_attempted", "command_started": None,
        "feedback_delivered": False, "initiator": "none"}
    current = next((row for row in turns if row.get("request_ref") == request_ref
        and row.get("status") == "responded" and row.get("response_ref")), None)
    if current is None:
        return empty, False
    origins = [origin for origin in calls if origin.get("name") == "Run"
        and origin.get("execution_receipt_ref") and type(origin.get("turn")) is int and origin["turn"] < current["turn"]]
    if not origins:
        return empty, False
    requests = [(row, reader(row["request_ref"])) for row in turns if row["turn"] <= current["turn"]
        and row.get("status") == "responded" and row.get("response_ref")]
    selected, verified = empty, False
    for origin in origins:
        candidate = _attempt(state, origin, turns=turns, requests=requests, reader=reader)
        if candidate is None:
            continue
        observed, confirmed = candidate
        if confirmed or not verified and (observed["attempted"] or not selected["attempted"]):
            selected, verified = observed, confirmed
    return selected, verified


def stopped_explanation_observation(outcome, *, store_root, run_root):
    """Recover a verified observation for a stopped investigation, without completing its answer."""
    from src.mod_agent.task_agent_execution import _read
    from src.mod_agent.task_agent_v2_state import TaskAgentV2State

    if outcome.status != "blocked" or not outcome.task_contract_ref or not outcome.execution_ref:
        return None

    def read(ref):
        return _read(ref, store_root)

    try:
        execution = read(outcome.execution_ref)
        if any(execution.get(key) != value for key, value in outcome.to_dict().items() if key != "execution_ref"):
            return None
        calls = execution["completed_tool_records"]
        if not any(row["name"] == "Run" and row.get("execution_receipt_ref") for row in calls):
            return None
        state = TaskAgentV2State(store_root, outcome.task_contract_ref)
        if state.contract.get("delivery_goal") != "explain":
            return None
        turns = execution["provider_turns"]
        last = next((row for row in reversed(turns) if row["status"] == "responded"), None)
        if not last:
            return None
        observation, verified = reproduction_evidence(state, last["request_ref"], calls=calls, turns=turns, reader=read)
        if not verified:
            return None
        # 为什么要有它：停止原因仍保留；只有本次运行中仍能核对身份的复现产物才可单独展示。
        return observation if _reports_intact(observation, run_root) else None
    except (KeyError, OSError, ValueError, TypeError):
        return None


def _reports_intact(observation, run_root):
    from src.mod_agent.task_agent_execution import _ref
    from src.mod_agent.task_agent_v2_state import _no_links

    for report in observation.get("reports") or ():
        ref = report["artifact_ref"]
        path = Path(ref["path"])
        if not path.is_absolute() or not path.resolve().is_relative_to(Path(run_root).resolve()) or path.name != report["name"]:
            return False
        try:
            _no_links(path)
            if _ref(path) != ref:
                return False
        except (OSError, ValueError):
            return False
    return True


def repair_observations(state, execution, *, run_root, reader, baseline_only=False, candidate_ref=None):
    """Read the latest retained reproduction of each revision at the review boundary."""
    revisions = {state.contract["baseline_manifest_ref"]: "before"}
    if not baseline_only:
        revisions[candidate_ref or execution["candidate_ref"]] = "after"
    observations = {slot: {"status": "not_observed"} for slot in revisions.values()}
    calls = [origin for origin in execution["completed_tool_records"] if origin["name"] == "Run"
             and origin.get("effective_arguments", {}).get("source_revision_ref") in revisions
             and origin.get("execution_receipt_ref")]
    if not calls:
        return observations
    turns = execution["provider_turns"]
    requests = [(row, reader(row["request_ref"])) for row in turns
                if row.get("status") == "responded" and row.get("response_ref")]
    for origin in calls:
        revision = origin["effective_arguments"]["source_revision_ref"]
        slot = revisions[revision]
        # 为什么要有它：只展示基线及最终候选各自最后一次已执行的登记操作，旧候选不能充当修复结果。
        observed = _attempt(state, origin, turns=turns, requests=requests, reader=reader, revision=revision)
        observations[slot] = {"status": "unconfirmed", "source_revision_ref": revision}
        if observed is not None:
            value, _verified_for_model = observed
            if value.get("attempted") and _reports_intact(value, run_root):
                observations[slot] = value
    return observations
