"""Normal Task Agent tool adapters for registered experiments and probe artifacts.

为什么要有它：实验模块必须进入真实决策工具集合，执行结果继续使用独立的探索语义。
"""
from __future__ import annotations

import time
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from jsonschema import Draft202012Validator

from src.libs.llm.agent_turn import AgentToolDefinition
from src.mod_agent.domain.csharp_repository_backend import CSharpRepositoryBackend, _within
from src.mod_agent.domain.full_project_compilation import _ref
from src.mod_agent.domain.public_reproduction import validate_public_reproduction
from src.mod_agent.model_call_budget import call_allowance, is_meter_only, validate_budget
from src.mod_agent.model_qualification import (
    ModelQualificationError,
    canonical_hash,
    read_bound_json,
)
from src.mod_agent.public_test_catalog import PAGED_CATALOG, catalog_page, discovery_feedback
from src.mod_agent.task_agent_loop import (
    PreparedTaskAction,
    TaskAgentAction,
    TaskExperimentSelectionInputError,
)
from src.mod_agent.task_agent_v2_experiments import (
    OPTIONAL_RUN_NOTES,
    CSharpRegisteredTestRunner,
    ExperimentRejectedError,
    TaskAgentExperiments,
    _source,
    probe_submission_contract,
)
from src.mod_agent.task_agent_v2_explanation_guidance import GUIDANCE_BY_VERSION
from src.mod_agent.task_agent_v2_state import TaskAgentV2StateError


def _repository_profile(owner):
    reference = getattr(owner, "worker_configuration_ref", None)
    if reference is None:
        return None, {}, {}
    worker = read_bound_json(reference)
    evaluator = worker.get("behavior_evaluator")
    if not isinstance(evaluator, dict) or evaluator.get("factory_name") != "make_csharp_repository_evaluator":
        return None, {}, {}
    configuration = evaluator.get("kwargs", {})
    profile_ref = configuration.get("profile_ref")
    if profile_ref is None:
        return None, {}, {}
    profile = read_bound_json(profile_ref)
    if profile.get("profile_version") != "csharp_repository_profile_v1":
        return None, {}, {}
    return profile_ref, profile, configuration


def bind_public_reproduction_call_ids(response, request_ref, *, allow_notes=False, split_name=False):
    """Tie an Ollama reproduction to its saved request.

    为什么要有它：Ollama 可以复用原生 ID，缺 ID 时也会按参数生成同一回退 ID。复现必须区分新请求和原请求重放。
    """
    if response.provider != "ollama_chat_local" or not isinstance(response.provider_state, dict):
        return response
    native_calls = response.provider_state.get("tool_calls")
    if not isinstance(native_calls, list) or len(native_calls) != len(response.tool_calls):
        return response
    allowed = {"target", "why", "expect"} if allow_notes else {"target"}
    calls = tuple(
        replace(call, call_id="public-repro-" + canonical_hash({"request_ref": request_ref, "wire_id": call.call_id}))
        if isinstance(native, dict) and isinstance(call.arguments, Mapping) and (
            (call.name == "Run" and call.arguments.get("target") == "repro" and set(call.arguments) <= allowed)
            or (split_name and call.name == "ReproduceIssue" and not call.arguments))
        else call
        for call, native in zip(response.tool_calls, native_calls, strict=True)
    )
    return response if calls == response.tool_calls else replace(response, tool_calls=calls)


def public_reproduction_dispatch_binding(state, origin, profile_ref, revision, *, reader=read_bound_json):
    """Bind host-selected execution inputs to the admitted reproduction intent.

    为什么要有它：版本、隔离执行授权和时间额度来自同一任务请求，模型提供的参数不能改变这些边界。
    """
    authority_ref = state.contract["authority_ref"]
    authority = state.load(authority_ref)
    if not _public_reproduction_authorized(state, authority, profile_ref):
        raise ExperimentRejectedError("PUBLIC_REPRODUCTION_ISOLATED_BUILD_NOT_AUTHORIZED")
    request = reader(origin["request_ref"])
    current = next(message["content"]["current_task_state"] for message in request["messages"]
        if message.get("role") == "user" and isinstance(message.get("content"), dict)
        and "current_task_state" in message["content"])
    if current.get("task_contract_ref") != state.contract_ref or current.get("current_revision_ref") != revision:
        raise ExperimentRejectedError("PUBLIC_REPRODUCTION_TASK_REQUEST_CHANGED")
    if state.contract.get("delivery_goal") == "explain":
        if not any(tool.get("name") == "Run" and
                   "repro" in tool["parameters"]["properties"]["target"].get("enum", []) for tool in request["tools"]):
            raise ExperimentRejectedError("PUBLIC_REPRODUCTION_NOT_OFFERED_IN_REQUEST")
        if call_allowance(validate_budget(current["model_call_budget"]), "initial_patch") < 1:
            raise ExperimentRejectedError("PUBLIC_REPRODUCTION_MODEL_BUDGET_EXHAUSTED")
    return {"request_ref": origin["request_ref"], "authority_ref": authority_ref,
        "repository_profile_ref": profile_ref, "resource_policy_ref": state.contract["resource_policy_ref"],
        "deadline_utc": current["execution_window"]["deadline_utc"], "model_call_budget": current["model_call_budget"]}


def _public_reproduction_authorized(state, authority, profile_ref):
    capability = ("public_reproduction_allowed" if state.contract.get("delivery_goal") == "explain"
                  else "isolated_build_allowed")
    return (authority.get(capability) is True and profile_ref is not None
            and authority.get("execution_profile_ref") == profile_ref == state.contract.get("execution_profile_ref"))


def public_reproduction_eligibility(owner, state, *, minimum_model_calls=0):
    """Check the host's current registration, isolated authority and remaining resources.

    为什么要有它：模型菜单和提交提醒必须共用准入事实，判断可尝试时不启动 SDK 或额外预留资源。
    """
    unavailable = {"status": "unavailable", "grants_acceptance": False}
    try:
        profile_ref, profile, configuration = _repository_profile(owner)
        registration = profile.get("public_reproduction")
        if registration is None:
            return {**unavailable, "reason": "PUBLIC_REPRODUCTION_NOT_REGISTERED"}
        if not validate_public_reproduction(profile):
            return {**unavailable, "reason": "PUBLIC_REPRODUCTION_REGISTRATION_INVALID"}
    except (ValueError, OSError, KeyError):
        return {**unavailable, "reason": "PUBLIC_REPRODUCTION_REGISTRATION_UNAVAILABLE"}
    if state.contract.get("explanation_guidance") in GUIDANCE_BY_VERSION:
        # 为什么要有它：登记目标可供模型理解操作范围，实际结果仍由本轮执行回执提供。
        unavailable["operation"] = registration["operation"]
        if registration.get("kind") == "dotnet_console":
            unavailable["registered_report_formats"] = sorted({report["format"] for report in registration["reports"]})
    authority = state.load(state.contract["authority_ref"])
    if not _public_reproduction_authorized(state, authority, profile_ref):
        return {**unavailable, "reason": "PUBLIC_REPRODUCTION_ISOLATED_BUILD_NOT_AUTHORIZED"}
    if owner.deadline is not None and time.monotonic() >= owner.deadline:
        return {**unavailable, "reason": "PUBLIC_REPRODUCTION_WALL_BUDGET_EXHAUSTED"}
    budget = validate_budget(owner.budget_snapshot())
    if minimum_model_calls and call_allowance(budget, "initial_patch") < minimum_model_calls:
        return {**unavailable, "reason": "PUBLIC_REPRODUCTION_MODEL_BUDGET_EXHAUSTED"}
    if (not is_meter_only(budget)
            and state.head["resources"].get("observation_bytes", 0) >= owner.policy.max_observation_bytes):
        return {**unavailable, "reason": "PUBLIC_REPRODUCTION_OBSERVATION_BUDGET_EXHAUSTED"}
    if registration.get("kind") == "dotnet_console":
        project = registration["project_path"]
        fixed = configuration.get("expected_fixed_inputs", {})
        root = Path(authority["read_roots"]["target"])
        try:
            # 为什么要有它：正常入口懒加载评估器，准入直接核对 worker 已绑定的文件身份，无需启动评估器。
            expected = next((row["sha256"] for row in fixed.get("fixed_files", []) if row["path"] == project), None)
            ready = (fixed.get("profile_sha256") == profile_ref["sha256"] and expected is not None
                and Path(configuration["source_root"]).resolve() == root.resolve()
                and _ref(_within(root, project))["sha256"] == expected)
        except (ValueError, OSError, KeyError):
            ready = False
        if not ready:
            return {**unavailable, "reason": "PUBLIC_REPRODUCTION_PROJECT_NOT_REGISTERED_AS_FIXED_INPUT"}
    return {**unavailable, "status": "runnable", "reason": None, "operation": registration["operation"]}


def experiment_configuration_facts(owner):
    """Expose configured choices without starting discovery or runner qualification.

    为什么要有它：模型选择实验前应知道已确定的环境限制，配置存在仍不证明实际执行资格。
    """
    state = getattr(owner, "_v2_state", None)
    if state is not None and state.contract.get("delivery_goal") == "explain":
        return {"public_reproduction": public_reproduction_eligibility(owner, state, minimum_model_calls=1)}
    facts = {"scope": "configuration_only_not_runtime_qualification",
        "probe_submission": {"status": "available", "executes_code": False, "contract": probe_submission_contract()},
        "registered_tests": {"status": "configuration_unknown"},
        "probe_execution": {"status": "configuration_unknown"}}
    profile_ref, profile, _ = _repository_profile(owner)
    if profile_ref is None:
        return facts
    facts["repository_profile_ref"] = deepcopy(profile_ref)
    facts["registered_tests"] = {"status": "configured", "requires_current_revision_catalog": True,
        "grants_acceptance": False}
    registration = profile.get("public_reproduction")
    if registration is not None:
        facts["public_reproduction"] = {"status": "configured", "operation": registration["operation"],
            "grants_acceptance": False}
    configured = profile.get("probe_runner") is not None
    facts["probe_execution"] = {"status": "qualification_required" if configured else "unavailable",
        "reason": "runner_configuration_requires_actual_qualification" if configured else "qualified_runner_not_configured",
        "runtime_qualification_verified": False, "grants_acceptance": False}
    return facts


def _experiments(session):
    cached = getattr(session, "_experiments", None)
    if cached is None:
        worker = read_bound_json(session.owner.worker_configuration_ref)
        backend = CSharpRepositoryBackend(**worker["behavior_evaluator"]["kwargs"])
        probe_runner = None
        if backend.profile.data.get("probe_runner") is not None:
            from src.mod_agent.domain.repository_probe_runner import RepositoryProbeRunner
            probe_runner = RepositoryProbeRunner(state=session.state, backend=backend)
        cached = TaskAgentExperiments(state=session.state, test_runner=CSharpRegisteredTestRunner(backend),
            probe_runner=probe_runner)
        session._experiments = cached
    return cached


def experiment_actions(session, *, reproduction_only=False):
    profile_ref, profile, _ = _repository_profile(session.owner)
    registration = profile.get("public_reproduction")
    availability = None
    if reproduction_only:
        state = session.state
        authority = state.load(state.contract["authority_ref"])
        if registration is None or not _public_reproduction_authorized(state, authority, profile_ref):
            return []
        # 为什么要有它：固定登记与授权决定动作目录；预算减少只改变本轮能力说明与派发检查。
        availability = public_reproduction_eligibility(session.owner, state, minimum_model_calls=2)
    text = {"type": "string", "minLength": 1}
    paged_catalog = session.state.contract.get("test_catalog_feedback") == PAGED_CATALOG
    optional_notes = session.state.contract.get("experiment_notes") == OPTIONAL_RUN_NOTES
    run_note = {**text, "pattern": r"\S"} if optional_notes else text
    catalog_fields = ({"catalog_ref": {**text, "pattern": r"^v2/test-catalog/[0-9a-f]{64}\.json$"},
        "offset": {"type": "integer", "minimum": 0}, "query": {**text, "maxLength": 160}}
        if paged_catalog else {})
    probe_contract = probe_submission_contract()
    # 为什么要有它：解释只授予本工单既有复现，未授权测试目录、选测和临时程序。
    specs = [] if reproduction_only else [
        ("test_catalog", {"type": "object", "additionalProperties": False, "properties": {
            "source_revision_ref": text, "execute_discovery": {"type": "boolean"}, **catalog_fields},
            **({"dependentRequired": {"query": ["catalog_ref"], "offset": ["catalog_ref"]},
                "not": {"properties": {"execute_discovery": {"const": True}}, "required": ["execute_discovery", "catalog_ref"]}}
                if paged_catalog else {})},
         "Read registered method-group IDs from an executed public check. With execute_discovery=true, explicitly build and run the existing public suite at source_revision_ref (baseline is allowed) to register actual tests. Parameterized cases select the whole group; discovery does not grant finish."),
        ("probe_submit", {"type": "object", "additionalProperties": False,
            "properties": {"source_revision_ref": text, "files": {"type": "array", "minItems": 1, "maxItems": probe_contract["max_files"],
                "description": "C# source only; at most 32768 UTF-8 bytes per file and 65536 bytes total. No project files or build scripts.",
                "items": {"type": "object", "additionalProperties": False,
                    "properties": {"relative_path": {**text, "description": probe_contract["path_rule"],
                        "examples": probe_contract["path_examples"]}, "content": {"type": "string"}},
                    "required": ["relative_path", "content"]}}, "entrypoint_id": {"enum": ["csharp_console"]},
                "rationale": text, "expected_observation": text},
            "required": ["source_revision_ref", "files", "entrypoint_id", "rationale", "expected_observation"]},
         "Submit temporary C# console source at the exact revision. Use Program.cs or checks/Compare.cs; the host stores it privately under probe/. Already prefixed probe/*.cs is accepted. Submission does not run code or modify candidate/source. Execution requires a separate experiment_run with a qualified isolated runner."),
        ("experiment_run", {"type": "object", "additionalProperties": False,
            "properties": {"source_revision_ref": text, "kind": {"enum": ["registered_test", "temporary_probe"]},
                "catalog_ref": text, "test_ids": {"type": "array", "minItems": 1, "uniqueItems": True, "items": text},
                "probe_artifact_ref": text, "hypothesis": run_note, "expected_observation": run_note},
            "required": ["source_revision_ref", "kind"] + ([] if optional_notes else ["hypothesis", "expected_observation"]),
            "allOf": [
                {"if": {"properties": {"kind": {"const": "registered_test"}}, "required": ["kind"]},
                 "then": {"required": ["catalog_ref", "test_ids"]}},
                {"if": {"properties": {"kind": {"const": "temporary_probe"}}, "required": ["kind"]},
                 "then": {"required": ["probe_artifact_ref"]}}]},
         "Run selected registered test groups or a submitted probe at the exact revision. registered_test requires catalog_ref and explicit test_ids returned by test_catalog; temporary_probe requires probe_artifact_ref returned by probe_submit. Exploratory results never grant finish. An unavailable probe runner leaves other capabilities usable."),
    ]

    if registration is not None:
        if not validate_public_reproduction(profile):
            raise ValueError("PUBLIC_REPRODUCTION_REGISTRATION_INVALID")
        specs.append(("Run", {"type": "object", "additionalProperties": False,
            "properties": {"target": {"enum": ["repro"]}, "source_revision_ref": text},
            "required": ["target", "source_revision_ref"]},
            "Run the registered public reproduction on the current source version. "
            f"Operation: {registration['operation']}. Returns the version, command start, and observed result. "
            "Formal repository regression runs separately."
            + (f" Currently unavailable ({availability['reason']})." if availability and availability["status"] == "unavailable" else "")))

    def prepare(name, schema, args):
        if name == "Run" and (not isinstance(args, dict) or set(args) != {"target"}):
            raise ValueError("Run accepts only the registered target.")
        args = session.resolve_arguments(name, args)
        session.owner.check_experience_boundary()
        if "source_revision_ref" in args:
            session.state.materialize(args["source_revision_ref"])
        errors = list(Draft202012Validator(schema).iter_errors(args))
        if name == "experiment_run" and args.get("kind") in {"registered_test", "temporary_probe"}:
            needed = {"catalog_ref", "test_ids"} if args["kind"] == "registered_test" else {"probe_artifact_ref"}
            missing = needed - set(args)
            correctable = {"catalog_ref"} if args["kind"] == "registered_test" else {"probe_artifact_ref"}
            if missing == correctable and errors and all(error.validator == "required"
                    and set(error.validator_value) <= needed for error in errors):
                # Scope: only an absent catalog/probe reference is soft; other invalid selection fields stay hard.
                # 为什么要有它：缺引用反馈不应复制不完整的目录身份校验，也不能掩盖尚未确认的执行结果。
                if session.state.head.get("pending_operation"):
                    raise TaskAgentV2StateError("operation_outcome_unknown")
                raise TaskExperimentSelectionInputError(sorted(missing))
        if errors:
            raise ValueError("TASK_EXPERIMENT_ARGUMENTS_INVALID: " + errors[0].message)
        return PreparedTaskAction(deepcopy(args), 0, session.request_version_identity())

    def execute_owned(name, args):
        session.owner.check_experience_boundary()
        origin = session._origin(name, args)
        model_origin = {key: deepcopy(origin[key]) for key in ("call_id", "response_ref", "arguments_ref")}
        try:
            if name == "Run":
                from src.mod_agent.domain.public_reproduction import public_reproduction_result
                revision = args["source_revision_ref"]
                binding = public_reproduction_dispatch_binding(session.state, origin, profile_ref, revision)
                if reproduction_only:
                    eligibility = public_reproduction_eligibility(session.owner, session.state, minimum_model_calls=1)
                    if eligibility["status"] != "runnable":
                        raise ExperimentRejectedError(eligibility["reason"])
                try:
                    read_bound_json(profile_ref)
                    experiments = _experiments(session)
                except (ModelQualificationError, OSError, ValueError) as error:
                    raise ExperimentRejectedError("PUBLIC_REPRODUCTION_REGISTRATION_UNAVAILABLE") from error
                try:
                    if registration.get("kind") == "dotnet_console":
                        return experiments.public_reproduction_run(source_revision_ref=revision,
                            operation_id=origin["call_id"], model_origin=model_origin, dispatch_binding=binding)
                    discovery = _discover_catalog(session, experiments, revision, origin["call_id"], model_origin,
                        dispatch_binding=binding, deadline_utc=binding["deadline_utc"] if reproduction_only else None)
                    return public_reproduction_result(registration, revision, discovery)
                except TaskAgentV2StateError as error:
                    if error.code != "public_reproduction_revision_changed":
                        raise
                    raise ExperimentRejectedError("PUBLIC_REPRODUCTION_REVISION_CHANGED") from error
            experiments = _experiments(session)
            if name == "test_catalog":
                if args.get("execute_discovery") is True:
                    reference = args.get("source_revision_ref", session.state.current_revision_ref)
                    result = _discover_catalog(session, experiments, reference, origin["call_id"], model_origin)
                    return discovery_feedback(session.state, result) if paged_catalog else result
                if paged_catalog and "catalog_ref" in args:
                    return catalog_page(session.state, args["catalog_ref"], query=args.get("query"), offset=args.get("offset", 0))
                if session.current_check is None:
                    return {"status": "catalog_unavailable", "reason": "no_executed_public_check",
                        "discovery_available": True, "grants_acceptance": False}
                check = session.state.load(session.current_check)
                catalog = experiments.test_catalog(check["report"]["verification_ref"])
                return catalog_page(session.state, catalog["catalog_ref"]) if paged_catalog else catalog
            if name == "probe_submit":
                return experiments.probe_submit(**args, model_origin=model_origin)
            notes = {"operation_notes": args} if optional_notes else {}
            if not optional_notes:
                session.state.save("experiment-hypothesis", {"schema": "task-agent-experiment-hypothesis.v2",
                    "arguments": args, "model_origin": model_origin})
            if args["kind"] == "registered_test":
                result = experiments.registered_tests_run(source_revision_ref=args["source_revision_ref"],
                    catalog_ref=args["catalog_ref"], test_ids=args["test_ids"], operation_id=origin["call_id"],
                    model_origin=model_origin, **notes)
                _invalidate_check(session, args["source_revision_ref"], result)
                return result
            return experiments.experiment_run(source_revision_ref=args["source_revision_ref"],
                probe_artifact_ref=args["probe_artifact_ref"], operation_id=origin["call_id"], model_origin=model_origin, **notes)
        except ExperimentRejectedError as error:
            # 为什么要有它：该类型只表示已知准入拒绝，真正执行后未知异常仍交给共享循环保留unknown。
            rejected = {"status": "rejected", "reason": str(error), "executed": False, "grants_acceptance": False}
            if name == "Run":
                # 为什么要有它：构建前的已确认拒绝可恢复；没有执行回执的异常仍不得重跑。
                rejection = session.state.save("reproduction-rejection", {"schema": "task-agent-reproduction-rejection.v2",
                    "status": "rejected_before_execution", "reason": str(error),
                    "request_ref": origin["request_ref"], "source_revision_ref": args["source_revision_ref"],
                    "model_origin": model_origin})
                return {**rejected, "version_ref": args["source_revision_ref"],
                        "command_started": False, "result": "Command did not start; behavior was not measured.",
                        "rejection_ref": rejection}
            if name == "probe_submit":
                code = str(error)
                fields = {"PROBE_PATH_DENIED": "files[].relative_path", "PROBE_DUPLICATE_PATH": "files[].relative_path",
                    "PROBE_FILES_INVALID": "files", "PROBE_FILE_INVALID": "files[]", "PROBE_FILE_TOO_LARGE": "files[].content",
                    "PROBE_SUBMISSION_TOO_LARGE": "files", "PROBE_ENTRYPOINT_DENIED": "entrypoint_id",
                    "PROBE_HYPOTHESIS_REQUIRED": "rationale/expected_observation"}
                rejected["feedback"] = {"code": code, "field": fields.get(code), "repairable": code in fields,
                    "next_action": "Correct the indicated field using this contract and resubmit; no probe was executed."
                        if code in fields else "The host probe configuration requires repair before resubmission.",
                    "contract": probe_submission_contract()}
            return rejected

    def execute(name, args):
        output = execute_owned(name, args)
        recorder = getattr(session.owner, "record_v2_tool_receipt", None)
        if callable(recorder):
            # 为什么要有它：实验选择也需要独立调用回执，恢复与经验提炼不能仅相信检查点中的自述结果。
            origin = session._origin(name, args)
            reference = recorder(origin, output, session)
            if reference is not None:
                origin["execution_receipt_ref"] = reference
        return output

    result = []
    for name, schema, description in specs:
        public = deepcopy(schema)
        public["required"] = [key for key in schema.get("required", []) if key != "source_revision_ref"]
        if name == "Run":
            del public["properties"]["source_revision_ref"]
        else:
            description += " Omitted source_revision_ref binds to the saved current_task_state for this request."
        if name == "test_catalog" and paged_catalog:
            description += " For another page, pass its catalog_ref and next_offset as offset. An optional query filters method group names without running tests."
        result.append(TaskAgentAction(AgentToolDefinition(name, description, public), "upstream",
            lambda args, name=name, schema=schema: prepare(name, schema, args),
            lambda args, name=name: execute(name, args), False))
    return result


def _invalidate_check(session, revision, receipt):
    # 为什么要有它：同版本后续公开执行反例不能被旧全绿掩盖；失败原件保留，交付前须重新正式验收。
    current = session.state.current_revision_ref
    if revision == "baseline":
        revision = session.state.contract["baseline_manifest_ref"]
    if receipt.get("executed") is True and receipt.get("status") == "failed" and revision == current:
        session.state.save("check-invalidation", {"schema": "task-agent-check-invalidation.v2",
            "previous_check_ref": session.current_check, "experiment_ref": receipt.get("result_ref"),
            "reason": "later_public_experiment_failure", "candidate_ref": current})
        session.current_check = None


def _discover_catalog(session, experiments, revision, operation_id, model_origin, *, dispatch_binding=None, deadline_utc=None):
    from src.mod_agent.domain.csharp_repository_backend import (
        _copy_repository_source,
        _snapshot,
    )

    state, backend = session.state, experiments.test_runner.backend
    source_ref, source_id, files = _source(state, revision)
    baseline = state.load(state.contract["baseline_manifest_ref"])
    if Path(baseline["source_root"]).resolve() != backend.source_root:
        raise ExperimentRejectedError("DISCOVERY_SOURCE_MISMATCH")
    before = _snapshot(backend.source_root)
    request = {"kind": "public_test_discovery", "source_revision_ref": source_ref,
        "source_identity": source_id, "runner_identity": experiments.test_runner.identity(), "model_origin": model_origin}
    if dispatch_binding is not None:
        request.update(require_current_revision=True, dispatch_binding=dispatch_binding)

    def execute():
        scratch = backend.profile.task_work_root(backend.workspace_root) / "experiments" / uuid4().hex / "s"
        _copy_repository_source(backend.source_root, scratch)
        for path, text in files.items():
            if text != baseline["files"][path]["text"]:
                _within(scratch, path).write_bytes(text.encode("utf-8"))
        result = backend.run_build_test(scratch, session.feature_id, "preapproval_isolated_compilation",
            **({"deadline_utc": deadline_utc} if deadline_utc is not None else {}))
        if _snapshot(backend.source_root) != before:
            raise RuntimeError("DISCOVERY_ORIGINAL_SOURCE_CHANGED")
        logs_ref = state.save("experiment-logs", {"schema": "task-agent-experiment-logs.v2",
            "verification_ref": result["report_ref"], "build_execution": result["build_execution"],
            "test_execution": result["test_execution"]})
        return {"execution_origin": "executed", "execution_kind": "public_test_discovery",
            "verification_ref": result["report_ref"], "source_identity": source_id, "source_revision_ref": source_ref,
            "runner_identity": request["runner_identity"], "logs_ref": logs_ref,
            "exit_code": result["test_execution"].get("exit_code", result["build_execution"].get("exit_code", -1)),
            "tests_executed": result["verification_summary"]["checks"],
            "passed": result["status"] == "passed", "observations": result["observations"]}

    receipt = experiments._execute(operation_id, request, execute)
    _invalidate_check(session, source_ref, receipt)
    # 为什么要有它：目录来自真实测试定义；基线也可先执行观察，不强迫模型先修改代码才获得实验选择能力。
    report_ref = receipt.get("observations", {}).get("verification_ref")
    if report_ref is None and receipt.get("result_ref"):
        stored = state.load(receipt["result_ref"])
        report_ref = stored.get("observations", {}).get("verification_ref")
    if report_ref is None:
        return receipt
    try:
        catalog = experiments.test_catalog(report_ref)
    except ExperimentRejectedError as error:
        # 为什么要有它：构建失败或测试目录不合格发生在实际执行之后，不能被外层误报为未执行的准入拒绝。
        return {**receipt, "catalog_status": "unavailable", "catalog_reason": str(error)}
    return {**catalog, "discovery_receipt": receipt, "grants_acceptance": False}
