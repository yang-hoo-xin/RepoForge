"""Natural-language selection in front of the existing DSH/product owners."""
from __future__ import annotations

import io
import json
import re
import time
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from src.core.trace.execution_trace import ExecutionTrace
from src.libs.llm.ollama_llm import OllamaLLM
from src.mod_agent.local_entry import _read_ollama_model_identity
from src.mod_agent.planning.clarification_state import (
    ClarificationState,
    read_reference,
    reference,
    transcript,
)
from src.mod_agent.planning.clarified_request import (
    ANCHOR_PROTOCOL,
    UNIT_ROLE_PROTOCOL,
    product_description,
    projection_context,
)
from src.mod_agent.planning.task_intent import select_task_intent
from src.mod_agent.planning.repository_issue_card import build_card, with_prior_context
from src.mod_agent.upstream_model_trace import _usage


def _save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def completed_stage_ledger(product, selected):
    """Read the final ledger referenced by this run's own execution receipt."""
    from scripts import dsh_run_request as bridge
    from src.mod_agent.task_agent_v2_context import STAGE_LEDGER
    from src.mod_agent.task_agent_v2_state import TaskAgentV2State

    execution_ref = product.get("task_agent_execution_ref")
    if not execution_ref:
        return None
    _, run_id, _, _, store = bridge._task_run_location(reference(Path(selected)))
    native = read_reference(execution_ref, store)
    if native.get("run_id") != run_id or run_id != product.get("run_id"):
        raise ValueError("REPOSITORY_STAGE_RUN_CHANGED")
    if not native.get("stage_ledger_ref"):
        return None
    state = TaskAgentV2State(store, native["task_contract_ref"])
    ledger = state.load(native["stage_ledger_ref"])
    if (ledger.get("schema") != STAGE_LEDGER or ledger.get("task_contract_ref") != state.contract_ref
            or ledger.get("revision_ref") != (native["candidate_ref"] or state.contract["baseline_manifest_ref"])):
        raise ValueError("REPOSITORY_STAGE_REVISION_CHANGED")
    return {**ledger, "evidence_ref": native["stage_ledger_ref"]}


def _present_revision(result, workspace):
    from scripts.dsh_repository_review import review
    product = result.get("product_result") or {}
    before = (product.get("repair_review") or {}).get("reports", {}).get("before", {})
    if before.get("status") == "not_observed":
        try:
            history = review(execution_config=result["execution_config_path"], workspace=workspace, run_id=product["run_id"],
                             conversation_id=result["conversation_id"], route_id=result["route_id"])["historical_baseline"]
        except (KeyError, TypeError, ValueError, OSError):
            history = {"status":"unconfirmed","origin":"parent_repair_before"}
        if history:
            return {**result, "historical_baseline": history}
    return result


def _workspace_directory(value, error):
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(error)
    try:
        path = Path(value).resolve(strict=True)
    except OSError as exc:
        raise ValueError(error) from exc
    if not path.is_dir():
        raise ValueError(error)
    return path


def _verify_workspace_target(workspace, target, *, ordinary_message):
    error = "ORDINARY_MESSAGE_WORKSPACE_MISMATCH" if ordinary_message else "REPOSITORY_WORKSPACE_MISMATCH"
    if workspace is not None and _workspace_directory(target, error) != workspace:
        raise ValueError(error)


def _ordinary_explanation_origin(state, bindings, active_run_id, selected, *, selected_background=False):
    if state is None or state.parent is not None or state.resolved_reply is not None or not state.history:
        return None
    if selected_background:
        matches = [record for row in state.history if (record := state.replay(row)).get("product_result", {})
                   and record["product_result"].get("run_id") == active_run_id]
        if len(matches) != 1:
            return None
        prior, = matches
    else:
        prior = state.replay(state.history[-1])
    product = prior.get("product_result") or {}
    stopped = (prior.get("status") == "blocked" and product.get("partial_reproduction")
               and prior.get("decision", {}).get("delivery_goal") == "explain")
    if ((prior.get("status") != "explained" and not stopped) or prior.get("preview_only") is not False
            or prior.get("product_execution_started") is not True or product.get("run_id") != active_run_id
            or prior.get("execution_config_path") != selected):
        return None
    request_ref = prior["request_ref"]
    request = read_reference(request_ref, state.workspace)
    # 为什么要有它：只认紧邻的同会话、同工作区和同宿主配置的原始解释；会话缓存里的活动 ID 不能单独带入历史需求。
    workspace_key = "ordinary_workspace" if request.get("ordinary_message") is True else "repository_workspace"
    workspace = bindings.get("ordinary_workspace") or bindings.get("repository_workspace")
    old_ref = request["bindings"]["execution_config_ref"]
    same_template = old_ref == bindings["execution_config_ref"]
    if selected_background:
        # 为什么要有它：队列持有字节冻结的模板副本，选中的父调查仍须核实相同配置内容与原件。
        from src.mod_agent.model_qualification import read_bound_json
        read_bound_json(old_ref)
        same_template = old_ref["sha256"] == bindings["execution_config_ref"]["sha256"]
    if (request.get(workspace_key) != workspace
            or request["bindings"].get(workspace_key) != workspace or not same_template
            or request["bindings"].get("repository_profile") != bindings.get("repository_profile")):
        return None
    return {"run_id": active_run_id, "request_ref": request_ref, "explanation_ref": product.get("explanation_ref"),
            **({"issue_card_ref": prior["issue_card_ref"]} if prior.get("issue_card_ref") else {}),
            **({"observation_ref": product["partial_reproduction"]["receipt_ref"]} if stopped else {})}


def _verified_investigation(config, result, origin):
    from scripts import dsh_run_request as bridge
    from src.mod_agent.task_agent_v2_handoff import TaskAgentPatchOutcomeV2
    from src.mod_agent.task_agent_v2_reproduction_evidence import stopped_explanation_observation

    completed = bridge._completed_task_run(config, result)
    if completed.run_id == origin["run_id"]:
        if isinstance(completed, bridge.TaskRunExplained) and completed.explanation_ref == origin["explanation_ref"]:
            return completed, completed.explanation, completed.explanation.get("reproduction") or {}
        if completed.status == "blocked" and origin.get("observation_ref"):
            _, _, _, run_root, store = bridge._task_run_location(config)
            observed = stopped_explanation_observation(TaskAgentPatchOutcomeV2(**result["task_agent_outcome"]),
                                                      store_root=store, run_root=run_root)
            if (observed and observed == result.get("partial_reproduction")
                    and observed["receipt_ref"] == origin["observation_ref"] and observed.get("status") == "observed"):
                return completed, {}, observed
    raise ValueError("ORDINARY_EXPLANATION_FOLLOWUP_EVIDENCE_CHANGED")


def _explanation_repair_request(description, bindings, workspace):
    from scripts import dsh_run_request as bridge

    origin = bindings["active_explanation"]
    config = bindings["active_configuration_ref"]
    result = read_reference(bindings["active_result_ref"], workspace)
    completed, explanation, reproduction = _verified_investigation(config, result, origin)
    _, original = bridge._task_run_intent(config)
    request = read_reference(origin["request_ref"], workspace)
    card = read_reference(origin["issue_card_ref"], workspace) if origin.get("issue_card_ref") else None
    if card and (card.get("request_ref") != origin["request_ref"] or
                 Path(origin["issue_card_ref"]["path"]) != Path(origin["request_ref"]["path"]).with_name("issue_card.json")):
        raise ValueError("ORDINARY_EXPLANATION_FOLLOWUP_EVIDENCE_CHANGED")

    turns = request["conversation_turns"]
    historical = {"run_id": completed.run_id}
    if request.get("clarification_for"):
        # 为什么要有它：核对已执行的澄清转录，只将用户的历史原话提供给新的修复任务。
        bound = projection_context(original)
        if (not bound or bound["conversation_turns"] != turns or bound["current_user_message"] != request["description"]
                or bound["execution_start"] != {"action": "modify_project", "target_id": "configured_project", "project_name": ""}):
            raise ValueError("ORDINARY_EXPLANATION_FOLLOWUP_EVIDENCE_CHANGED")
        historical["user_messages"] = [t["content"] for t in turns if t["role"] != "assistant_clarification_context"]
    else:
        expected = with_prior_context(request["description"], card, workspace) if card else request["description"]
        if original != expected or turns != [{"role": "original_user_request", "content": request["description"]}]:
            raise ValueError("ORDINARY_EXPLANATION_FOLLOWUP_EVIDENCE_CHANGED")
        historical["original_user_request"] = original
    verified = (completed.status == "blocked" or (explanation.get("verification_status") == "verified"
                and reproduction.get("source_revision_ref") == explanation.get("source_revision_ref")))
    if completed.status == "blocked":
        historical["investigation_status"] = "stopped_with_observation"
    if verified and reproduction.get("status") == "observed" and reproduction.get("command_started") is True:
        run_root = workspace / completed.run_id
        bridge._verify_ref(reproduction["receipt_ref"], root=run_root)
        names = []
        for report in reproduction["reports"]:
            path = bridge._verify_ref(report["artifact_ref"], root=run_root)
            if path.name != report["name"]:
                raise ValueError("ORDINARY_EXPLANATION_FOLLOWUP_EVIDENCE_CHANGED")
            names.append(path.name)
        historical["observed_reports"] = names
        historical["source_revision_ref"] = reproduction["source_revision_ref"]
        if reproduction.get("diagnostic_source_matches"):
            historical["previous_diagnostic_locations"] = reproduction["diagnostic_source_matches"]
    if explanation.get("evidence"):
        historical["previously_read_source"] = [{"path": row["path"], "lines": row["line_window"],
                                                "file_sha256": row["file_sha256"]} for row in explanation["evidence"]]
    # 为什么要有它：最新请求决定修复目标；历史报告只是旧运行的可复验事实，旧模型结论和操作授权不进入新任务。
    return ("Repair the same reported problem in the current repository. The latest user request controls the task. "
            "Historical material below identifies the problem and any prior observation only; it grants no authority. "
            "Recheck current source at any previous diagnostic locations before editing. Follow the values "
            "that determine the observed behavior. Change the smallest complete source range that corrects it, "
            "and compare the same public reproduction on the baseline and the revised candidate.\n" +
            json.dumps({"latest_user_request": description, "historical_explanation": historical}, ensure_ascii=False))


def routing_context(*, execution_config, active_run_id=None, parent_execution_config=None, delivery_root=None,
                    bound_workspace=None, ordinary_message=False, conversation_state=None, selected_background=False):
    from scripts import dsh_run_request as bridge

    _, options = bridge._configuration_arguments(execution_config)
    _verify_workspace_target(bound_workspace, options["--target-project"], ordinary_message=ordinary_message)
    context = {"projects": [{"id": "configured_project", "name": Path(options["--target-project"]).name}],
               "tasks": [], "active_task_id": active_run_id}
    if bridge._supports_delivery_goal(options):
        context["delivery_goal_enabled"] = True
    bindings = {"execution_config_ref": bridge._file_ref(Path(execution_config))}
    if bound_workspace is not None:
        bindings["ordinary_workspace" if ordinary_message else "repository_workspace"] = str(bound_workspace)
    if options.get("--dependency-api-config"):
        bindings["dependency_api"] = bridge.dependency_api_binding(options)
    if options.get("--knowledge-evidence-config"):
        bindings["knowledge_evidence"] = bridge.knowledge_evidence_binding(options)
    if options.get("--repository-profile"):
        bindings["repository_profile"] = bridge.repository_profile_binding(options)
    if parent_execution_config is not None and active_run_id is None:
        raise ValueError("TASK_INTENT_PARENT_REQUIRES_ACTIVE_TASK")
    if active_run_id is not None:
        selected = bridge.task_execution_config(execution_config=parent_execution_config or execution_config, run_id=active_run_id)
        if bound_workspace is not None:
            # 为什么要有它：续接用解析后的真实配置，原始模板的 cwd 不能替实际父任务授权。
            _, actual = bridge._configuration_arguments(selected)
            _verify_workspace_target(bound_workspace, actual["--target-project"], ordinary_message=ordinary_message)
        if parent_execution_config is not None:
            bindings["parent_profile_ref"] = bridge._file_ref(Path(parent_execution_config))
        record = bridge.inspect_run(execution_config=selected, run_id=active_run_id)
        manifest, result = record["manifest"], record["result"]
        if manifest is None or result is None:
            document = bridge.read_json_object(selected)
            binding = document.get("followup_binding") or document.get("new_project_binding")
            if manifest is not None or result is not None or binding is None:
                raise ValueError("TASK_INTENT_ACTIVE_TASK_RECORDED_RESULT_REQUIRED")
            request = bridge.read_json_object(bridge._verify_ref(binding["request_ref"]))
            _, prepared_options = bridge._configuration_arguments(selected)
            # 为什么要有它：初始化或派生完成后进程中断，继续命令应识别已绑定原需求，不再分配工程或预算。
            manifest = {"request": request["description"], "target_project": prepared_options["--target-project"]}
            meter_only = prepared_options.get("--model-call-budget-policy") == "meter_only"
            maximum = None if meter_only else int(prepared_options["--task-model-call-limit"])
            result = {"status": "prepared_not_started", "model_call_budget": {
                "maximum": maximum, "consumed": 0, "remaining": maximum,
                **({"policy": "meter_only"} if meter_only else {})}}
            bindings["prepared_request_ref"] = binding["request_ref"]
        _verify_workspace_target(bound_workspace, manifest.get("target_source") or manifest.get("target_project"),
                                 ordinary_message=ordinary_message)
        ordinary_explained = (ordinary_message or selected_background) and (result.get("status") == "explained"
            or (result.get("status") == "blocked" and bool(result.get("partial_reproduction"))))
        explanation_origin = None
        if ordinary_explained and context.get("delivery_goal_enabled") and "--external-patch-profile" not in options:
            explanation_origin = _ordinary_explanation_origin(conversation_state, bindings, active_run_id, selected,
                                                              selected_background=selected_background)
        if selected_background and not explanation_origin:
            raise ValueError("BACKGROUND_INVESTIGATION_SCOPE_CHANGED")
        if ordinary_explained and not explanation_origin:
            context["active_task_id"] = None
        else:
            context["tasks"].append({"id": active_run_id, "original_request": manifest["request"],
                "status": result.get("status"), "remaining_model_budget": result.get("model_call_budget")})
            context["projects"].append({"id": active_run_id, "name": Path(manifest["target_project"]).name
                if "target_project" in manifest else manifest.get("target_mod", active_run_id),
                "origin": ("same_problem_explanation_followup_in_configured_project" if explanation_origin else
                           "selected_task_output_requires_verified_delivery_before_new_requirement")})
        if explanation_origin:
            context["active_explanation"] = {"run_id": active_run_id, "configured_project_id": "configured_project"}
            bindings["active_explanation"] = explanation_origin
        project_binding = bridge.read_json_object(selected).get("new_project_binding")
        if project_binding is not None:
            # 为什么要有它：动态工程目录是内部标识，用户的工程名称应来自已绑定初始化原件。
            _, selected_options = bridge._configuration_arguments(selected)
            bound_project = bridge._verify_project_configuration(Path(selected), selected_options)
            receipt = bound_project["receipt"]
            if receipt["project_id"] != active_run_id:
                raise ValueError("TASK_INTENT_PROJECT_IDENTITY_CHANGED")
            if not ordinary_explained or explanation_origin:
                context["projects"][-1]["name"] = receipt["identity"]["plugin_name"]
            bindings["active_project_initialization_ref"] = project_binding["receipt_ref"]
        root = Path(record["run_root"])
        if not ordinary_explained and ((root / "delivery/result.json").is_file() or delivery_root is not None):
            delivered = bridge._verified_delivered_source(selected, active_run_id, delivery_root)
            bindings["active_delivery_refs"] = delivered["evidence_refs"]
            bindings["active_delivered_source_sha256"] = delivered["source_snapshot_sha256"]
            context["tasks"][-1]["status"] = "delivered"
        bindings["active_configuration_ref"] = bridge._file_ref(Path(selected))
        if record["manifest"] is not None:
            bindings["active_manifest_ref"] = bridge._file_ref(root / "run_manifest.json")
            continuation = record.get("continuation")
            if continuation is not None:
                result_ref = continuation.get("result_ref")
                if result_ref is None:
                    pointer = root / "continuations/interrupted_latest.json"
                    bindings["active_continuation_pointer_ref"] = bridge._file_ref(pointer)
                    result_ref = bridge.read_json_object(pointer)["result_ref"]
                bridge._verify_ref(result_ref)
                bindings["active_result_ref"] = result_ref
            elif record["result"] is not None:
                bindings["active_result_ref"] = bridge._file_ref(root / "run_result.json")
    return context, bindings


def run_natural_request(*, execution_config, description, active_run_id=None,
                        allocation_config=None, delivery_root=None, parent_execution_config=None,
                        preview_only=False, llm=None, identity_reader=None,
                        conversation_id=None, clarification_for=None, turn_id=None, product_executor=None, unified_evaluation=None,
                        ordinary_message=False, ordinary_workspace=None, repository_workspace=None,
                        explicit_repository_goal=None, revise_run_id=None, revision_template_sha256=None,
                        background_repair=False, background_origin_run_id=None):
    """Select a task and call the existing owner with unchanged request/permissions.

    为什么要有它：自然语言路由不另造执行循环；其一次调用独立记账，同任务续接不获得新预算。
    """
    from scripts import dsh_run_request as bridge

    _, parsed = bridge.validate_product_profile(
        execution_config=execution_config, description=description, allow_goal_selection=True,
    )
    workspace = Path(parsed.workspace_root).resolve()
    state = None
    bound_workspace = None
    workspace_request = {}
    if ordinary_message and not conversation_id:
        raise ValueError("ORDINARY_MESSAGE_CONVERSATION_REQUIRED")
    if ordinary_message:
        if repository_workspace is not None:
            raise ValueError("REPOSITORY_WORKSPACE_CONFLICTS_WITH_ORDINARY_MODE")
        bound_workspace = _workspace_directory(ordinary_workspace, "ORDINARY_MESSAGE_WORKSPACE_REQUIRED")
        workspace_request = {"ordinary_message": True, "ordinary_workspace": str(bound_workspace)}
    elif ordinary_workspace is not None:
        raise ValueError("ORDINARY_MESSAGE_WORKSPACE_REQUIRES_ORDINARY_MODE")
    elif repository_workspace is not None:
        bound_workspace = _workspace_directory(repository_workspace, "REPOSITORY_WORKSPACE_REQUIRED")
        workspace_request = {"repository_workspace": str(bound_workspace)}
    if explicit_repository_goal is not None:
        if (explicit_repository_goal not in bridge.DELIVERY_GOALS or repository_workspace is None or ordinary_message
                or preview_only or not conversation_id or not turn_id or any(value is not None for value in (
                    active_run_id, parent_execution_config, allocation_config, delivery_root, clarification_for))):
            raise ValueError("EXPLICIT_REPOSITORY_GOAL_REQUIRES_BOUND_NEW_TASK")
        if not (parsed.local_ollama and parsed.repository_profile and parsed.technical_executor == "task_agent"
                and parsed.task_agent_protocol == "v2"):
            raise ValueError("EXPLICIT_REPOSITORY_GOAL_UNSUPPORTED_PROFILE")
        workspace_request["explicit_repository_goal"] = explicit_repository_goal
    if background_repair and explicit_repository_goal != "repair":
        raise ValueError("BACKGROUND_REPAIR_DELEGATION_REQUIRED")
    if background_origin_run_id:
        if not background_repair or not re.fullmatch(r"dsh_[a-f0-9]{32}", background_origin_run_id):
            raise ValueError("BACKGROUND_INVESTIGATION_ID_INVALID")
        workspace_request["background_origin_run_id"] = background_origin_run_id
    if revise_run_id is not None:
        if explicit_repository_goal != "repair":
            raise ValueError("REPOSITORY_REVISION_REQUIRES_EXPLICIT_REPAIR")
        workspace_request["revise_run_id"] = revise_run_id
    if revision_template_sha256 is not None:
        if not revise_run_id or bridge._file_ref(Path(execution_config))["sha256"] != revision_template_sha256:
            raise ValueError("REPOSITORY_REVISION_TEMPLATE_CHANGED")
        workspace_request["revision_template_sha256"] = revision_template_sha256
    # 为什么要有它：普通消息和显式命令都必须在模型调用前核对宿主会话的工作区。
    _verify_workspace_target(bound_workspace, parsed.target_project, ordinary_message=ordinary_message)
    context_options = {"execution_config": execution_config, "active_run_id": active_run_id,
        "parent_execution_config": parent_execution_config, "delivery_root": delivery_root,
        "bound_workspace": bound_workspace, "ordinary_message": ordinary_message}
    if conversation_id is None and (clarification_for is not None or turn_id is not None):
        raise ValueError("CLARIFICATION_CONVERSATION_REQUIRED")
    if conversation_id is not None:
        state = ClarificationState(workspace=workspace, conversation_id=conversation_id,
            turn_id=turn_id, clarification_for=clarification_for, request={
                "description": description, "execution_config": str(Path(execution_config).resolve()),
                "active_run_id": active_run_id, "parent_execution_config": parent_execution_config,
                "allocation_config": allocation_config, "delivery_root": delivery_root, "preview_only": preview_only,
                **workspace_request})
        try:
            replay = state.begin(clarification_for, preview_only=preview_only)
        except ValueError as error:
            if "IN_PROGRESS_OR_INTERRUPTED" not in str(error):
                raise
            return {"status": "routing_indeterminate", "reason": str(error),
                    "process_liveness": "unknown", "product_owner_invoked": False,
                    "product_execution_started": False, "routing_model_calls_reserved": 0,
                    "conversation_id": conversation_id, "turn_id": state.turn_id}
        if replay is not None:
            state.close()
            return _present_revision(replay, bound_workspace) if revise_run_id else replay
    if background_origin_run_id:
        context_options.update(active_run_id=background_origin_run_id, conversation_state=state, selected_background=True)
    if ordinary_message:
        context_options["conversation_state"] = state
    try:
        if explicit_repository_goal is not None and state.parent is not None:
            # 为什么要有它：显式新任务不能跳过这个会话尚待处理的原问题，也不消耗其澄清记录。
            raise ValueError("EXPLICIT_REPOSITORY_GOAL_PENDING_CLARIFICATION")
        context, bindings = routing_context(**context_options)
        turns = [{"role": "original_user_request", "content": description}]
        context_drift = False
        resolved_new_input = False
        if state is not None and state.resolved_reply is not None:
            prior_result = state.replay(state.resolved_reply)
            prior_request = read_reference(prior_result["request_ref"], workspace)
            if (state.key == state.resolved_reply["request_hash"]
                    and (context, bindings) == (prior_request["context"], prior_request["bindings"])):
                state.close()
                return prior_result
            resolved_new_input = True
        if state is not None and state.parent is not None:
            parent_root = Path(state.parent["routing_record_path"]).parent
            receipt = bridge.read_json_object(parent_root / "conversation_receipt.json")
            parent_request = read_reference(receipt["request_ref"], workspace)
            turns = parent_request["conversation_turns"] + [
                {"role": "assistant_clarification_context", "content": state.parent["question"]},
                {"role": "user_answer_or_correction", "content": description}]
            context_drift = (context, bindings) != (parent_request["context"], parent_request["bindings"])
        effective_description = transcript(turns)
        route_id = "route_" + uuid4().hex
        root = bridge._contained_record_path(workspace / ".dsh-routing" / route_id, workspace)
        root.mkdir(parents=True, exist_ok=False)
        meter_only = parsed.model_call_budget_policy == "meter_only"
        routing_limit = 0 if explicit_repository_goal is not None else 1
        budget = {"routing_model_call_limit": None if meter_only and routing_limit else routing_limit,
            "product_new_task_call_limit": None if meter_only else parsed.task_model_call_limit,
            "new_task_combined_maximum": None if meter_only else routing_limit + parsed.task_model_call_limit,
            "new_task_combined_maximum_scope": "current routing turn plus a new product task only; prior routing costs are additional",
            "resume_product_budget": "unchanged inherited task budget",
            "scope": "routing cost is additional and separate from product task budget"}
        if meter_only:
            budget.update(policy="meter_only",
                new_task_combined_maximum_scope="No count ceiling; routing and product usage are retained separately.")
        _save(root / "request.json", {"description": description, "effective_description": effective_description,
            "conversation_turns": turns, "conversation_id": conversation_id,
            **workspace_request,
            "clarification_for": state.parent["route_id"] if state and state.parent else None,
            "turn_id": state.turn_id if state else None, "context": context,
            "bindings": bindings, "budget": budget, "preview_only": preview_only})
        started = time.perf_counter()
        trace_rows = {}
        trace = ExecutionTrace(route_id, route_id, "local", recorder=lambda row: trace_rows.update({row["id"]: row}),
            root_name="task.routing")
        selected_identity = None
        result = {"status": "routing_failed", "route_id": route_id, "budget": budget,
                  "product_execution_started": False, "product_owner_invoked": False,
                  "routing_model_calls_reserved": 0, "routing_usage": None,
                  "preview_only": preview_only, "conversation_id": conversation_id,
                  "turn_id": state.turn_id if state else None}
        if state is not None:
            # 为什么要有它：原请求写好才登记派发占位；占位后缺少回执的同一轮继续视为未知。
            state.claim(root, preview_only)
    except BaseException:
        if state is not None:
            state.close()
        raise
    try:
        if resolved_new_input:
            result.update(status="routing_rejected", reason="CLARIFICATION_ALREADY_RESOLVED_NEW_INPUT",
                question="该澄清已用于执行先前答复。本次内容或绑定不同，请作为新的需求明确提交，原任务不会重复执行。")
            return result
        if context_drift:
            # 为什么要有它：目标或权限配置改变后，旧澄清不能静默授权在新对象上执行。
            result.update(status="needs_clarification", question="目标工程、活动任务或执行配置已改变。请确认按当前目标与配置继续，或明确要选择的目标。",
                          reason="CLARIFICATION_CONTEXT_CHANGED")
            return result
        recent_sources = []
        if explicit_repository_goal is not None:
            # 为什么要有它：原生人类命令已经给出交付目标，后端只绑定当前仓库，不发语义选路请求。
            decision = {"action": "modify_project", "target_id": background_origin_run_id or "configured_project", "project_name": "",
                        "clarification": "", "delivery_goal": explicit_repository_goal}
            provenance = {"protocol": "repository-explicit-goal.v1", "assessment": None, "source": "user_command"}
            usage = {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}
        else:
            identity_reader = identity_reader or _read_ollama_model_identity
            selected_identity = identity_reader(parsed.ollama_base_url, parsed.ollama_model)
            client = llm or OllamaLLM(SimpleNamespace(llm=SimpleNamespace(model=parsed.ollama_model,
                temperature=0.0, max_tokens=768)), base_url=parsed.ollama_base_url,
                timeout=parsed.ollama_timeout_seconds, context_window=parsed.ollama_context_window)
            result["routing_model_calls_reserved"] = 1
            recent_chat = []
            if ordinary_message:
                for claim in reversed(state.history[-3:]):
                    prior = state.replay(claim)
                    if prior["status"] != "chat_reply":
                        break
                    prior_input = read_reference(prior["request_ref"], workspace)
                    if prior_input["bindings"] != bindings:
                        break
                    recent_chat.append({"user": prior_input["description"][:1500], "assistant": prior["reply"][:1500]})
                    recent_sources.append({"content": prior_input["description"][:1500], "scope_text": prior_input["description"],
                                           "request_ref": prior["request_ref"],
                                           "turn_index": len(prior_input["conversation_turns"]) - 1})
                recent_chat.reverse()
                recent_sources.reverse()
            with trace.activate():
                decision, response, provenance = select_task_intent(description=effective_description, context=context,
                    llm=client, body_root=root, current_user_message=description, conversation_turns=turns,
                    **({"ordinary_message": True, "recent_chat": recent_chat} if ordinary_message else {}))
            usage = _usage(response)
        result.update(decision=decision, routing_usage=usage, routing_protocol=provenance["protocol"],
                      assessment=provenance["assessment"], intent_provenance=provenance)
        result["routing_elapsed_seconds"] = time.perf_counter() - started
        if explicit_repository_goal is None:
            if identity_reader(parsed.ollama_base_url, parsed.ollama_model) != selected_identity:
                raise ValueError("TASK_INTENT_MODEL_CHANGED")
            if response.model != parsed.ollama_model:
                raise ValueError("TASK_INTENT_RESPONSE_MODEL_CHANGED")
        current_context, current_bindings = routing_context(**context_options)
        if (current_context, current_bindings) != (context, bindings):
            raise ValueError("TASK_INTENT_CONTEXT_CHANGED")
        if bound_workspace and decision.get("action") == "modify_project":
            request_ref = reference(root / "request.json")
            user_sources = [{"content": turn["content"], "turn_index": i, "request_ref": request_ref}
                            for i, turn in enumerate(turns) if turn["role"] != "assistant_clarification_context"]
            parent = None
            prior_goal = bindings.get("active_explanation", {})
            if state and (revise_run_id or (prior_goal and decision.get("target_id") == prior_goal["run_id"])):
                parent_run = revise_run_id or prior_goal["run_id"]
                for claim in reversed(state.history):
                    prior = state.replay(claim)
                    if ((prior.get("product_result") or {}).get("run_id") == parent_run
                            and prior.get("product_execution_started") is True and prior.get("issue_card_ref")):
                        prior_request = read_reference(prior["request_ref"], workspace)
                        if (prior_request.get("ordinary_workspace") or prior_request.get("repository_workspace")) == str(bound_workspace):
                            parent = read_reference(prior["issue_card_ref"], workspace)
                            if parent["request_ref"] != prior["request_ref"]:
                                raise ValueError("REPOSITORY_ISSUE_CARD_SOURCE_CHANGED")
                        break
            card = build_card(provenance.get("issue_card_proposal"), recent_sources + user_sources,
                              requested="issue_card_proposal" in provenance, request_ref=request_ref, parent=parent)
            _save(root / "issue_card.json", card)
            result.update(issue_card=card, issue_card_ref=reference(root / "issue_card.json"))
        # 为什么要有它：模型返回后重核真实输入，选路不能执行在过时配置或被替换任务上。
        _save(root / "selection.json", {"decision": decision, "bindings": bindings,
            **({"issue_card_ref": result["issue_card_ref"]} if "issue_card_ref" in result else {}),
            "model_identity": selected_identity, "budget": budget, "usage": result.get("routing_usage"),
            "assessment": provenance["assessment"], "intent_provenance": provenance})
        # 为什么要有它：普通消息的产品派发必须携带最新用户委托的结构化证明。
        if (ordinary_message and decision["action"] not in {"chat", "clarify"}
                and (provenance.get("ordinary_delegation") or {}).get("kind") != "repository_request"):
            raise ValueError("TASK_INTENT_ORDINARY_DELEGATION_REQUIRED")
        action, target = decision["action"], decision.get("target_id")
        explanation_origin = bindings.get("active_explanation")
        explanation_repair = bool((ordinary_message or background_origin_run_id) and explanation_origin and target == explanation_origin["run_id"]
                                  and action == "modify_project" and decision.get("delivery_goal") == "repair")
        if ordinary_message and decision["action"] == "chat":
            result.update(status="chat_reply", reply=decision["reply"])
        elif bound_workspace is not None and (action == "new_project" or
                (action == "modify_project" and target != "configured_project" and not explanation_repair) or
                (action == "resume_task" and explanation_origin and target == explanation_origin["run_id"])):
            reason = "ORDINARY_MESSAGE_WORKSPACE_BOUND" if ordinary_message else "REPOSITORY_WORKSPACE_BOUND"
            result.update(status="needs_clarification", reason=reason,
                          question="这个会话绑定了当前工作区。你希望在这个工作区处理什么？")
        elif decision["action"] == "clarify":
            result.update(status="needs_clarification", question=decision["clarification"])
        elif preview_only:
            result["status"] = "route_selected"
        else:
            if action == "resume_task":
                if any(row["id"] == target and row.get("status") == "delivered" for row in context["tasks"]):
                    # 为什么要有它：已完成交付的续跑只读返回真实交付证据，不能重开旧待批准状态。
                    product = {"status": "delivered", "run_id": target, "read_only": True,
                        "delivery_refs": bindings["active_delivery_refs"], "model_calls_performed": 0}
                else:
                    origin = parent_execution_config or execution_config
                    if bound_workspace is not None:
                        origin = str(bridge._verify_ref(bindings["active_configuration_ref"]))
                    result.update(product_owner_invoked=True, product_execution_started=None)
                    product = bridge.advance_task(execution_config=origin, run_id=target,
                        allocation_config=allocation_config)
            else:
                anchor_binding = ({"conversation_id": conversation_id, "turn_id": state.turn_id,
                    "request_ref": reference(root / "request.json"), "selection_ref": reference(root / "selection.json")}
                    if len(turns) > 1 and provenance["protocol"] in {ANCHOR_PROTOCOL, UNIT_ROLE_PROTOCOL} else None)
                effective_description = product_description(turns, decision, routing_binding=anchor_binding)
                if len(turns) == 1 and result.get("issue_card") and not explanation_repair and not revise_run_id:
                    effective_description = with_prior_context(effective_description, result["issue_card"], workspace)
                if explanation_repair:
                    effective_description = _explanation_repair_request(description, bindings, workspace)
                revision = None
                if revise_run_id is not None:
                    from scripts.dsh_revision_request import prepare_revision
                    effective_description, revision = prepare_revision(state=state, run_id=revise_run_id,
                        template_ref=bindings["execution_config_ref"], workspace=bound_workspace, message=description)
                    revision["revision_route_id"] = route_id
                if len(turns) > 1 or explanation_repair or revision:
                    _save(root / "product_request.json", {"description": effective_description,
                        **({"revision": revision} if revision else {}),
                        "routing_request_ref": reference(root / "request.json"),
                        "routing_selection_ref": reference(root / "selection.json")})
                # 为什么要有它：准备工程也可能产生副作用，准备中断后不得当作零派发重新分配工程。
                if bound_workspace is not None:
                    bridge._verify_ref(bindings["execution_config_ref"])
                result.update(product_owner_invoked=True, product_execution_started=False)
                goal = decision.get("delivery_goal")
                goal_binding = {"delivery_goal": goal} if goal else {}
                if goal == "explain" and (len(turns) > 1 or recent_sources):
                    # 为什么要有它：澄清不清除用户原先的限制，助手的追问也不能代替用户选择执行范围。
                    goal_binding["explanation_user_messages"] = tuple(s["scope_text"] for s in recent_sources) + tuple(turn["content"] for turn in turns
                        if turn["role"] in {"original_user_request", "user_answer_or_correction"})
                if action == "modify_project" and target != "configured_project" and not explanation_repair:
                    selected = bridge.prepare_followup_task(execution_config=execution_config,
                        parent_run_id=target, description=effective_description, delivery_root=delivery_root,
                        parent_execution_config=parent_execution_config, **goal_binding)
                else:
                    selected = bridge.prepare_new_task(execution_config=execution_config,
                        description=effective_description,
                        project_name=decision["project_name"] if action == "new_project" else None,
                        **({"revision_binding": revision} if revision else {}),
                        **goal_binding)
                if bound_workspace is not None:
                    _, prepared = bridge._configuration_arguments(selected)
                    _verify_workspace_target(bound_workspace, prepared["--target-project"],
                                             ordinary_message=ordinary_message)
                result["execution_config_path"] = selected
                # 为什么要有它：实际工作仍由原CLI/Graph负责，原需求文字不被分类模型改写。
                _save(root / "dispatch.json", {"execution_config_ref": bridge._file_ref(Path(selected)),
                    "literal_description": effective_description,
                    **({"product_request_ref": reference(root / "product_request.json")}
                       if len(turns) > 1 or explanation_repair or revision else {})})
                output = io.StringIO()
                result.update(product_owner_invoked=True, product_execution_started=True)
                if background_repair:
                    state.release_dispatched_background(root)
                with redirect_stdout(output):
                    argv = bridge.build_product_argv(execution_config=selected, description=effective_description)
                    # 为什么要有它：可信调用方可选择冻结进程传输，但argv仍由原正常入口分配，模型不能选择可执行代码。
                    code = (product_executor or bridge.cli.main)(argv)
                _save(root / "product_output.json", {"exit_code": code, "stdout": output.getvalue()})
                product = json.loads(output.getvalue())
            status = product.get("status") or (product.get("product_execution_result") or {}).get("execution_disposition")
            result.update(status=status or "unknown", product_result=product)
            if bound_workspace and result.get("execution_config_path") and product.get("task_agent_execution_ref"):
                try:
                    ledger = completed_stage_ledger(product, result["execution_config_path"])
                except (KeyError, OSError, TypeError, ValueError):
                    ledger = {"status": "unconfirmed"}
                if ledger:
                    result["stage_ledger"] = ledger
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        result.update(status="dispatch_failed" if result["product_owner_invoked"] else "routing_failed",
            reason=str(error), error_type=type(error).__name__)
    finally:
        try:
            model_rows = [row["attributes"] for row in trace_rows.values() if row["name"] == "model.request"]
            transports = [row.get("transport_started") for row in model_rows]
            result["routing_transport_calls"] = (0 if not result["routing_model_calls_reserved"] else
                sum(v is True for v in transports) if transports and all(type(v) is bool for v in transports) else None)
            result["routing_transport_calls_known_subtotal"] = sum(v is True for v in transports)
            if result["routing_usage"] is None and len(model_rows) == 1:
                result["routing_usage"] = model_rows[0].get("usage")
            _save(root / "trace.json", {"observations": list(trace_rows.values())})
            result.update(model_identity=selected_identity, elapsed_seconds=time.perf_counter() - started,
                routing_record_path=str(root / "result.json"))
            result.setdefault("routing_elapsed_seconds", result["elapsed_seconds"])
            result["clarification_id"] = route_id if result["status"] == "needs_clarification" and not preview_only else None
            result["request_ref"] = reference(root / "request.json")
            if state is not None:
                result.update(state.totals(result))
                result["budget"]["conversation_reserved_routing_plus_new_product_maximum"] = (
                    None if parsed.model_call_budget_policy == "meter_only"
                    else result["cumulative_routing_calls"] + parsed.task_model_call_limit)
            if unified_evaluation is not None:
                try:
                    result["unified_evaluation"] = unified_evaluation(result, routing_root=root)
                except Exception as error:
                    result["unified_evaluation"] = {"status": "evaluation_error", "error_type": type(error).__name__}
            _save(root / "result.json", result)
            if state is not None:
                state.finish(root)
        finally:
            if state is not None:
                state.close()
    return _present_revision(result, bound_workspace) if revise_run_id else result
