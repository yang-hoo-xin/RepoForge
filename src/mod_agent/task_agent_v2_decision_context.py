"""Own the model-visible Decision Context for one Task Agent v2 execution.

为什么要有它：单轮输入、跨轮工作状态、模型陈述和行动阶段必须位于同一seam，execution不应了解它们的排序细节。
"""
from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import asdict, replace

from src.libs.llm.agent_turn import AgentMessage
from src.mod_agent import task_agent_v2_context as context_owner
from src.mod_agent.intent_tools import CONTIGUOUS_READS, IDENTICAL_SINGLE_EDIT
from src.mod_agent.model_call_budget import validate_budget
from src.mod_agent.task_agent_v2_experiment_tools import experiment_configuration_facts
from src.mod_agent.task_agent_v2_explanation_guidance import GUIDANCE_BY_VERSION
from src.mod_agent.task_agent_v2_working_state import (
    EARLY_REPEATED_RETURN_GUIDANCE_POLICY,
    REPEATED_RETURN_GUIDANCE,
    update_working_state,
    working_state_view,
)
from src.mod_agent.task_agent_v2_working_state import (
    retain_model_statement as retain_statement,
)

# Scope: new platform versions at one unchanged task/revision/registry/check boundary, after eight
# consecutive executed navigation returns and before any candidate exists. Boundary change or a
# candidate exits the phase. 为什么要有它：提示重新评估调查收益，同时保留检验假设所需的原有工具和权限边界。
_EDIT_PHASE = {
    "mode": "edit_or_specific_blocker",
    "reason": "navigation_without_candidate",
    "advisory_only": True,
    "guidance": "Navigation has not produced a candidate. Reassess the hypothesis and choose the next "
        "useful investigation, experiment, edit, or specific blocker. A patch is not required before "
        "testing a remaining hypothesis; existing tool permissions and budgets still apply.",
}

# Scope: the current candidate and its same-bound public compilation/behavior failure only. A changed
# boundary invalidates the stored phase instance; if the same failed candidate/check remains applicable,
# a new phase is bound to the new boundary. Revision, pass or infrastructure-only status exits.
# 为什么要有它：公开失败应指导下一步判断，但修订前仍可能需要搜索或实验来验证根因。
_REPAIR_PHASE = {
    "mode": "repair_after_public_failure",
    "reason": "current_candidate_public_check_failed",
    "advisory_only": True,
    "guidance": "Use the current public failure to choose a useful next action: inspect feedback, "
        "investigate or test a hypothesis, revise the candidate, or report a specific blocker. "
        "Existing tool permissions and budgets still apply.",
}


def repeated_return_guidance(policy, assessment):
    if policy not in {None, EARLY_REPEATED_RETURN_GUIDANCE_POLICY}:
        raise ValueError("TASK_AGENT_REPEATED_RETURN_GUIDANCE_POLICY_INVALID")
    if (policy == EARLY_REPEATED_RETURN_GUIDANCE_POLICY
            and assessment.get("consecutive_repeated_returns", 0) >= 1):
        return REPEATED_RETURN_GUIDANCE
    return None


class DecisionContext:
    """Prepare and retain verified facts and the active decision phase through one interface."""

    def __init__(self, owner, *, experience=None):
        self._owner = owner
        self._experience = experience if experience is not None else getattr(owner, "_experience", None)
        self._working_state = None
        self._context_projection = None
        self._strategy_context_sources = None

    @property
    def working_state(self):
        return deepcopy(self._working_state)

    @property
    def strategy_context_sources(self):
        return deepcopy(self._strategy_context_sources)

    def record_strategy_context_sources(self, sources):
        self._strategy_context_sources = deepcopy(sources)

    def snapshot(self):
        """Return the existing checkpoint fields without introducing another artifact schema."""
        return {"working_state": deepcopy(self._working_state),
            "context_projection": deepcopy(self._context_projection)}

    def restore(self, snapshot):
        self._working_state = deepcopy(snapshot.get("working_state"))
        self._context_projection = deepcopy(snapshot.get("context_projection"))

    def record_model_response(self, response, *, response_ref=None, actual_request=None, request_ref=None):
        boundary = deepcopy(self._working_state.get("boundary")) if self._working_state is not None else None
        self._working_state = retain_statement(self._working_state, response,
            response_ref=response_ref, source_boundary=boundary)
        if getattr(self._owner, "semantic_state_enabled", True) and actual_request is not None:
            from src.mod_agent.task_agent_v2_semantic_state import record_semantic_state
            self._working_state = record_semantic_state(self._working_state, asdict(response),
                actual_request=actual_request, request_ref=request_ref, response_ref=response_ref)

    def _decision_phase(self, state, current_check):
        previous = self._working_state.get("decision_phase")
        boundary = self._working_state["boundary"]
        if previous is not None and previous.get("boundary") != boundary:
            self._working_state.pop("decision_phase", None)
            previous = None
        candidate = state.current_candidate_ref
        repair = (candidate is not None and isinstance(current_check, dict)
            and current_check.get("candidate_ref") == candidate
            and current_check.get("status") in {"behavior_failed", "compilation_failed"})
        if repair:
            self._working_state["decision_phase"] = {**deepcopy(_REPAIR_PHASE), "boundary": deepcopy(boundary)}
            return deepcopy(_REPAIR_PHASE)
        if candidate is not None:
            self._working_state.pop("decision_phase", None)
            return None
        navigation_only = (self._working_state.get("stagnation") or {}).get("navigation_only", False)
        previous_edit = previous is not None and previous.get("mode") == _EDIT_PHASE["mode"]
        if navigation_only or previous_edit:
            self._working_state["decision_phase"] = {**deepcopy(_EDIT_PHASE), "boundary": deepcopy(boundary)}
            return deepcopy(_EDIT_PHASE)
        self._working_state.pop("decision_phase", None)
        return None

    def prepare(self, request, session):
        from src.mod_agent.task_agent_v2_semantic_state import (
            semantic_contract,
            semantic_state_view,
            with_semantic_evidence,
        )

        owner, state = self._owner, session.state
        explain = state.contract.get("delivery_goal") == "explain"
        observation_facts = context_owner.investigation_observations(request, state.current_revision_ref)
        self._working_state = update_working_state(self._working_state, request,
            task_contract_ref=state.contract_ref, current_revision_ref=state.current_revision_ref,
            registry_ref=state.registry_ref, current_check_ref=session.current_check)
        current_check = state.load(session.current_check) if session.current_check is not None else None
        phase = None if explain else self._decision_phase(state, current_check)
        working_ref = state.save("working-state", self._working_state)
        statement_archive = state.save("context-archive", {"schema": "task-agent-context-archive.v2",
            "task_contract_ref": state.contract_ref, "exchanges": [
                {"model_statement": deepcopy(row)} for row in self._working_state["model_statements"]]})
        registry = state.validate_registry(state.registry_ref)
        working_view = working_state_view(self._working_state, statement_archive_ref=statement_archive)
        policy = getattr(owner, "repeated_return_guidance_policy", None)
        if policy is not None:
            from src.mod_agent.task_agent_v2_execution import assess_v2_navigation_progress

            assessment = assess_v2_navigation_progress(self._working_state, request,
                task_contract_ref=state.contract_ref, current_revision_ref=state.current_revision_ref,
                registry_ref=state.registry_ref, current_check_ref=session.current_check)
            guidance = repeated_return_guidance(policy, assessment)
            if guidance is not None:
                working_view["stagnation"]["guidance"] = guidance
        current = {"origin": "execution_host", "task_contract_ref": state.contract_ref,
            "current_revision_ref": state.current_revision_ref, "binding_registry_ref": state.registry_ref,
            "current_candidate_ref": state.current_candidate_ref,
            "valid_bindings": [{"binding_id": key, "path": item["canonical_path"]}
                for key, item in sorted(registry["bindings"].items())],
            "current_check_ref": session.current_check,
            "current_check_status": current_check["status"] if current_check else None,
            "technical_plan_ref": state.head["plan_ref"],
            "baseline_revision_ref": state.contract["baseline_manifest_ref"],
            "model_technical_plan": context_owner.model_plan_view(state), "history_projection": None,
            "working_state_ref": working_ref,
            "working_state": working_view,
            "investigation_observations": observation_facts,
            "cumulative_resources": deepcopy(state.head["resources"]),
            "model_call_budget": validate_budget(owner.budget_snapshot()),
            # Scope: the live owner quota, including restored usage and meter-only mode.
            # 为什么要有它：模型应在决策前看到真实读搜额度，不能只在被拒后才知道独立限制。
            "read_budget": owner.read_budget_snapshot(),
            "execution_window": {"deadline_utc": getattr(owner, "deadline_utc", None),
                "remaining_wall_seconds": max(0.0, owner.deadline - time.monotonic())
                    if owner.deadline is not None else None,
                "scope": "host_wall_window_not_tokens_or_success_estimate",
                "enforcement": "cooperative_between_actions; outer_controller_owns_hard_process_stop"},
            "experiment_capabilities": experiment_configuration_facts(owner),
            "baseline_usage": ("Current source reference for the explanation." if explain else
                "Historical source reference; editing must name current_revision_ref and a matching source_view_ref."),
            **({"delivery_goal": "explain"} if explain else {})}
        from src.mod_agent.task_agent_v2_review_revision import review_feedback
        feedback = review_feedback(state)
        if feedback:
            current["human_review_feedback"] = {"candidate_ref": feedback["candidate_ref"],
                "reason": feedback["reason"], "requires_new_candidate_and_check": True}
        if explain and state.contract.get("explanation_guidance") in GUIDANCE_BY_VERSION:
            # 为什么要有它：实际请求携带提示版本，历史工具投影按其原合约回放。
            current["explanation_guidance"] = state.contract["explanation_guidance"]
        if phase is not None:
            current["decision_phase"] = phase
        semantic_enabled = getattr(owner, "semantic_state_enabled", True)
        if semantic_enabled:
            current["semantic_state_contract"] = semantic_contract()
            current["semantic_work_state"] = semantic_state_view(
                self._working_state, self._working_state["boundary"])
        bridge = getattr(owner, "intent_bridge", None)
        if bridge is not None:
            current["tool_surface"] = "intent-v2"
            if state.contract.get("stage_ledger") == context_owner.STAGE_LEDGER:
                current["stage_ledger"] = context_owner.stage_ledger(
                    state, session.current_check, plan=current["model_technical_plan"], observation=observation_facts)
            if state.contract.get("tool_menu_mode"):
                current["tool_menu_mode"] = state.contract["tool_menu_mode"]
            if explain:
                # 为什么要有它：将引用方式随原请求保存，使旧请求的工具菜单仍可逐字重建。
                current["explanation_citations"] = "read_windows_v2"
            else:
                # 为什么要有它：已登记操作可附说明文字，历史请求继续按各自保存的参数契约回读。
                current["registered_run_notes"] = True
                if state.contract.get("edit_arguments") == IDENTICAL_SINGLE_EDIT:
                    current["edit_arguments"] = IDENTICAL_SINGLE_EDIT
                if state.contract.get("edit_read_coverage") == CONTIGUOUS_READS:
                    current["edit_read_coverage"] = CONTIGUOUS_READS
        prepared = replace(request, messages=(*request.messages,
            AgentMessage("user", {"current_task_state": current})))
        if self._experience is not None:
            prepared = self._experience.prepare_decision_request(prepared, session)
        prepared, projection = context_owner.project_history(prepared, state,
            context_window=getattr(owner.profile, "context_window", None),
            output_budget=getattr(owner.profile, "output_budget", None),
            provider=getattr(owner, "_v2_client", None),
            decorate=with_semantic_evidence if semantic_enabled else None,
            **({"wire_projection": bridge.project} if bridge is not None else {}))
        self._context_projection = projection
        prepared = context_owner.with_history_projection(prepared, projection) if projection is not None else prepared
        return with_semantic_evidence(prepared) if semantic_enabled else prepared
