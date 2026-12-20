"""Qualified repository acceptance under the original solver and judge snapshots.

为什么要有它：独立验收只能消费已结束原生候选，不能用私有控制生产代码补模型答案。
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import stat
import sys
import time
from importlib.machinery import BYTECODE_SUFFIXES, all_suffixes
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace


def require(condition, message):
    if not condition:
        raise ValueError(message)


class AcceptanceStageError(RuntimeError):
    """Retained stage receipts determine whether effects are known."""


def _local_path(path):
    original = Path(path)
    require(original.is_absolute(), "LOCAL_ABSOLUTE_REFERENCE_REQUIRED")
    for part in (original, *original.parents):
        if part.exists():
            attributes = getattr(part.lstat(), "st_file_attributes", 0)
            require(
                not part.is_symlink()
                and not attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0),
                "REFERENCE_LINK_NOT_ALLOWED",
            )
    return original.resolve(strict=True)


def ref(path):
    p = _local_path(path)
    return {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def _bound_bytes(reference):
    # Scope: equivalent local absolute spellings only; bytes, links and shape stay strict.
    # 为什么要有它：分隔符或可解析的..不改变原件身份，已校验字节也必须就是随后解析的字节。
    require(
        isinstance(reference, dict)
        and set(reference) == {"path", "sha256"}
        and type(reference["path"]) is str
        and type(reference["sha256"]) is str,
        "BOUND_INPUT_CHANGED",
    )
    path = _local_path(reference["path"])
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(digest == reference["sha256"], "BOUND_INPUT_CHANGED")
    return {"path": str(path), "sha256": digest}, raw


def checked(r):
    _reference, raw = _bound_bytes(r)
    return json.loads(raw)


def bootstrap_snapshot(reference):
    """Verify the selected platform with stdlib before adding any import path.

    Scope: this prepared consumer's frozen platform only; later candidate and evaluator checks remain unchanged.
    为什么要有它：不能先执行快照模块再让该模块证明自己的身份。
    """

    def reject_link(path):
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
        if path.is_symlink() or attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
            raise ValueError("FROZEN_EXECUTION_SNAPSHOT_PATH_ESCAPE")

    manifest = Path(reference["path"])
    if not manifest.is_absolute() or manifest.is_symlink():
        raise ValueError("FROZEN_EXECUTION_BOOTSTRAP_OUTSIDE_SNAPSHOT")
    reject_link(manifest)
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference["sha256"]:
        raise ValueError("FROZEN_EXECUTION_MANIFEST_CHANGED")
    snapshot = json.loads(raw)
    selected = Path(snapshot["snapshot_root"])
    reject_link(selected)
    root = selected.resolve(strict=True)
    if not selected.is_absolute() or selected.is_symlink() or manifest.resolve().parent != root:
        raise ValueError("FROZEN_EXECUTION_BOOTSTRAP_OUTSIDE_SNAPSHOT")
    files = snapshot["files"]
    required = {
        "src/__init__.py",
        "src/mod_agent/__init__.py",
        "src/mod_agent/platform_execution_snapshot.py",
    }
    if not isinstance(files, dict) or not required <= set(files):
        raise ValueError("FROZEN_EXECUTION_BOOTSTRAP_SOURCE_MISSING")
    # Scope: only this snapshot; preserve the frozen owner's no-bytecode rule before any import.
    # 为什么要有它：-B仍会读取已有pyc，同名package或扩展模块也能抢先于已校验的.py执行。
    import_suffixes = tuple(suffix.lower() for suffix in all_suffixes())
    bytecode_suffixes = tuple(suffix.lower() for suffix in BYTECODE_SUFFIXES)

    def walk_error(error):
        raise error

    for directory, subdirectories, filenames in os.walk(
        root, topdown=True, followlinks=False, onerror=walk_error
    ):
        for name in (*subdirectories, *filenames):
            reject_link(Path(directory) / name)
        for name in filenames:
            path = Path(directory) / name
            if name.lower().endswith(bytecode_suffixes):
                raise ValueError("FROZEN_EXECUTION_BYTECODE_CACHE_NOT_ALLOWED")
            if (
                name.lower().endswith(import_suffixes)
                and path.relative_to(root).as_posix() not in files
            ):
                raise ValueError("FROZEN_EXECUTION_UNREGISTERED_IMPORTABLE_CODE")
    for name, expected in files.items():
        relative = PurePosixPath(name)
        target = root / name
        if (
            relative.is_absolute()
            or PureWindowsPath(name).drive
            or "\\" in name
            or ".." in relative.parts
            or target.is_symlink()
            or not target.resolve().is_relative_to(root)
        ):
            raise ValueError("FROZEN_EXECUTION_SNAPSHOT_PATH_ESCAPE")
        reject_link(target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != expected["sha256"]:
            raise ValueError("FROZEN_EXECUTION_SOURCE_CHANGED: " + name)
    return snapshot


def select_snapshots(dispatch):
    """Verify both identities before importing either version.

    为什么要有它：原生记录解释器可以更新，已资格化的业务裁判不能被静默替换。
    """
    qualification = checked(dispatch["qualification_ref"])
    require(qualification.get("qualified") is True, "QUALIFIED_ACCEPTANCE_REQUIRED")
    if qualification.get("snapshot_ref") and qualification.get("platform_ref"):
        require(
            qualification["snapshot_ref"] == qualification["platform_ref"],
            "QUALIFIED_PLATFORM_IDENTITY_REQUIRED",
        )
    judge_ref = qualification.get("platform_ref", qualification.get("snapshot_ref"))
    qualification = {**qualification, "platform_ref": judge_ref}
    solver = bootstrap_snapshot(dispatch["solver_platform_ref"])
    judge = bootstrap_snapshot(judge_ref)
    evaluator = checked(qualification["evaluator_ref"])
    require(
        evaluator.get("adoption_adapter_ref")
        == ref(
            Path(judge["snapshot_root"])
            / "src/mod_agent/evaluation/strategy_repository_evaluator.py"
        ),
        "QUALIFIED_ADAPTER_OUTSIDE_FROZEN_PLATFORM",
    )
    for name in (
        "src/mod_agent/domain/csharp_repository_backend.py",
        "src/mod_agent/evaluation/strategy_repository_evaluator.py",
    ):
        if solver["files"][name]["sha256"] != judge["files"][name]["sha256"]:
            raise ValueError("QUALIFIED_BACKEND_OR_EVALUATOR_CHANGED: " + name)
    native = checked(dispatch["native_execution_ref"])
    require(
        native.get("schema_version") == "task-agent-product-execution.v2",
        "NATIVE_EXECUTION_REQUIRED",
    )
    run_root = Path(dispatch["native_execution_ref"]["path"]).resolve().parents[2]
    if (
        Path(solver["selected_run_root"]).resolve() != run_root
        or native["candidate_ref"] != dispatch["candidate_ref"]
        or native.get("termination") is None
    ):
        raise ValueError("SOLVER_RUN_OR_CANDIDATE_BINDING_CHANGED")
    return qualification, solver, judge


def _stage_runner(snapshot):
    runner_path = Path(snapshot["snapshot_root"]) / "scripts/run_benchmark_arm.py"
    require(
        ref(runner_path)["sha256"] == snapshot["files"]["scripts/run_benchmark_arm.py"]["sha256"],
        "STAGE_RUNNER_CHANGED",
    )
    spec = importlib.util.spec_from_file_location("_verified_acceptance_stage_owner", runner_path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def run_stage(args, stage):
    """Use the verified solver's existing Windows Job owner for every stage.

    为什么要有它：验收超时必须终止自有编译子进程，不能只结束Python后继续写候选输出。
    """
    dispatch = checked(args.dispatch_ref)
    snapshot = bootstrap_snapshot(dispatch["solver_platform_ref"])
    runner_path = Path(snapshot["snapshot_root"]) / "scripts/run_benchmark_arm.py"
    require(
        ref(runner_path)["sha256"] == snapshot["files"]["scripts/run_benchmark_arm.py"]["sha256"],
        "STAGE_RUNNER_CHANGED",
    )
    # The standalone runner imports only stdlib; keep its module out of the judge's src/scripts namespace.
    # 为什么要有它：运行所有者可以复用新版本，而旧裁判进程仍须只加载其原资格中的项目模块。
    runner = _stage_runner(snapshot)
    consumer_ref = ref(__file__)
    bootstrap = (
        "import hashlib,pathlib,sys; p=pathlib.Path(sys.argv[1]); raw=p.read_bytes(); "
        "raw_hash=hashlib.sha256(raw).hexdigest(); "
        "raw_hash==sys.argv[2] or sys.exit('CONSUMER_CODE_CHANGED'); "
        "scope={'__name__':'consumer_owned_worker','__file__':str(p)}; "
        "exec(compile(raw,str(p),'exec'),scope); scope['run_worker']({'path':sys.argv[3],'sha256':sys.argv[4]},sys.argv[5],float(sys.argv[6]))"
    )
    argv = [
        sys.executable,
        "-I",
        "-B",
        "-X",
        "utf8",
        "-c",
        bootstrap,
        consumer_ref["path"],
        consumer_ref["sha256"],
        args.dispatch_ref["path"],
        args.dispatch_ref["sha256"],
        stage,
        str(args.deadline),
    ]
    root = Path(dispatch["output_root"]).resolve()
    output = root / ("process-" + stage)
    require(time.monotonic() < args.deadline, "ACCEPTANCE_DEADLINE_EXPIRED")
    result = runner.execute(argv, cwd=root, stdin_path=None, output=output, deadline=args.deadline)
    process_path = output / "process.json"
    sdk_receipt = root / "native-check-receipt.json"
    status = (
        "stage_timeout"
        if result.get("timeout")
        else "stage_completed"
        if result.get("started") and result.get("exit_code") == 0
        else "stage_failed"
    )
    sdk_ref = ref(sdk_receipt) if stage == "judge" and sdk_receipt.is_file() else None
    sdk_runs = (
        checked(sdk_ref)["sdk_runs"]
        if sdk_ref
        else None
        if stage == "judge" and result.get("started")
        else 0
    )
    with (root / ("stage-outcome-" + stage + ".json")).open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "stage": stage,
                "status": status,
                "process_ref": ref(process_path) if process_path.is_file() else None,
                "process_result": result if not process_path.is_file() else None,
                "consumer_ref": consumer_ref,
                "solver_platform_ref": dispatch["solver_platform_ref"],
                "stage_runner_ref": ref(runner_path),
                "sdk_receipt_ref": sdk_ref,
                "sdk_runs": sdk_runs,
                "model_calls": 0,
                "effects_unknown": bool(
                    stage == "judge" and result.get("started") and status != "stage_completed"
                ),
            },
            stream,
            indent=2,
        )
    if status != "stage_completed":
        if result.get("stderr_ref"):
            sys.stderr.write(
                Path(result["stderr_ref"]["path"]).read_text(encoding="utf-8", errors="replace")
            )
        raise AcceptanceStageError(status)
    return Path(result["stdout_ref"]["path"]).read_text(encoding="utf-8", errors="replace")


def solver_export(dispatch, root, *, verify_only):
    snapshot = bootstrap_snapshot(dispatch["solver_platform_ref"])
    sys.path.insert(0, snapshot["snapshot_root"])
    from src.mod_agent.evaluation.strategy_native_export import (
        export_strategy_execution,
        validate_native_strategy_execution,
    )
    from src.mod_agent.platform_execution_snapshot import FrozenExecution

    frozen = FrozenExecution(dispatch["solver_platform_ref"])
    frozen.activate()
    frozen.verify_files()
    if verify_only:
        receipt = checked(ref(root / "solver-export.json"))
        require(
            receipt["solver_platform_ref"] == dispatch["solver_platform_ref"],
            "SOLVER_EXPORT_PLATFORM_CHANGED",
        )
        require(
            receipt["dispatch_ref"] == dispatch["_dispatch_ref"], "SOLVER_EXPORT_DISPATCH_CHANGED"
        )
        execution_ref = receipt["execution_ref"]
    else:
        kwargs = dispatch.get("export_kwargs", {})
        require(
            set(kwargs)
            <= {
                "protocol_ref",
                "task_id",
                "arm",
                "attempt",
                "artifact_store_root",
                "learning_receipt_ref",
                "delivery_receipt_ref",
            },
            "UNREGISTERED_EXPORT_ARGUMENT",
        )
        execution_ref = export_strategy_execution(
            native_execution_ref=dispatch["native_execution_ref"],
            call_id=dispatch["call_id"],
            output_root=root / "export",
            **kwargs,
        )
    validate_native_strategy_execution(execution_ref)
    execution = checked(execution_ref)
    require(
        execution["native_execution_ref"] == dispatch["native_execution_ref"],
        "EXPORTED_NATIVE_CHANGED",
    )
    require(
        execution["candidate_state"]["candidate_ref"] == dispatch["candidate_ref"],
        "EXPORTED_CANDIDATE_MISMATCH",
    )
    request = checked(execution["native_export_request_ref"])
    require(request["call_id"] == dispatch["call_id"], "EXPORTED_CALL_CHANGED")
    for key, value in dispatch.get("export_kwargs", {}).items():
        require(request.get(key) == value, "EXPORTED_REQUEST_ARGUMENT_CHANGED: " + key)
    frozen.verify_files()
    frozen.verify_loaded_modules()
    if not verify_only:
        with (root / "solver-export.json").open("x", encoding="utf-8") as stream:
            json.dump(
                {
                    "dispatch_ref": dispatch["_dispatch_ref"],
                    "solver_platform_ref": dispatch["solver_platform_ref"],
                    "execution_ref": execution_ref,
                    "model_calls": 0,
                    "sdk_runs": 0,
                },
                stream,
                indent=2,
            )


def load_dispatch(dispatch_ref):
    dispatch = checked(dispatch_ref)
    require(
        dispatch.get("run_ended") is True
        and dispatch.get("sdk_authorized") is True
        and isinstance(dispatch.get("authorization_origin"), str)
        and bool(dispatch["authorization_origin"].strip()),
        "POST_RUN_AUTHORIZATION_REQUIRED",
    )
    require(dispatch.get("candidate_ref"), "NO_CANDIDATE_NO_SDK")
    require(
        isinstance(dispatch.get("call_id"), str) and bool(dispatch["call_id"]),
        "FINAL_CALL_REQUIRED",
    )
    qualification, solver, snapshot = select_snapshots(dispatch)
    dispatch["_dispatch_ref"] = dispatch_ref
    root = Path(dispatch["output_root"]).resolve()
    return dispatch, qualification, snapshot, root


def compilation_failure_verdict(*, dispatch_ref, execution_ref, evaluator_result_ref,
                                source_proof_ref, native_check_receipt_ref, owner):
    """Complete a negative decision from originals, without running an SDK.

    为什么要有它：编译失败已否定正确交付，未运行的业务和保留测试仍须未知。
    """
    dispatch = checked(dispatch_ref)
    qualification = checked(dispatch["qualification_ref"])
    execution = checked(execution_ref)
    report_root = Path(evaluator_result_ref["path"]).parent
    verdict = {"schema_version": "independent_strategy_verdict_v1", "independent": True,
        "batch_complete": True, "verdict_kind": "compilation_failed", "task_success": False,
        "preservation_passed": None, "tests_executed": False, "task_id": execution["task_id"],
        "candidate_source_id": execution["candidate_source_id"], "execution_ref": execution_ref,
        "evaluator_ref": qualification["evaluator_ref"], "dispatch_ref": dispatch_ref,
        "evaluator_result_ref": evaluator_result_ref, "source_proof_ref": source_proof_ref,
        "native_check_receipt_ref": native_check_receipt_ref,
        "solver_export_receipt_ref": ref(Path(dispatch["output_root"]) / "solver-export.json"),
        "compiler_output_refs": {name: ref(report_root / ("build." + name + ".txt"))
            for name in ("stdout", "stderr")}}
    validate_compilation_failure(verdict, owner=owner)
    return verdict


def validate_compilation_failure(verdict, *, owner):
    """Read-only verifier for the narrow completed source-compilation failure case.

    为什么要有它：非零退出码也可能来自环境或中断，不能单凭失败标签下结论。
    """
    from src.mod_agent.build.adapter import BuildErrorClassifier
    from src.mod_agent.build.baseline_repair import classify_source_compilation_failure
    from src.mod_agent.model_qualification import canonical_hash
    from src.mod_agent.task_agent_execution import _worker_binding
    from src.mod_agent.task_agent_v2_state import TaskAgentV2State

    def check(value, reason):
        require(value, "INDEPENDENT_EVIDENCE_COMPILE_FAILURE_" + reason)

    check(verdict.get("schema_version") == "independent_strategy_verdict_v1"
        and verdict.get("verdict_kind") == "compilation_failed" and verdict.get("independent") is True
        and verdict.get("batch_complete") is True and verdict.get("task_success") is False
        and "preservation_passed" in verdict and verdict["preservation_passed"] is None
        and verdict.get("tests_executed") is False, "FLAGS_CHANGED")
    config = owner._configuration(verdict["evaluator_ref"])
    backend = owner.backend
    dispatch = checked(verdict["dispatch_ref"])
    qualification = checked(dispatch["qualification_ref"])
    check(qualification.get("qualified") is True and qualification["evaluator_ref"] == verdict["evaluator_ref"]
        and dispatch.get("run_ended") is True, "JUDGE_CHANGED")
    solver_ref = dispatch["solver_platform_ref"]
    judge_ref = qualification.get("platform_ref", qualification.get("snapshot_ref"))
    solver, judge = checked(solver_ref), checked(judge_ref)
    # Only these already-qualified owners are consumed here; no snapshot code is executed.
    # 为什么要有它：只读结果查询核验必要原件，不能为未执行的整个平台引入额外读量或扩大权限。
    for reference, snapshot in ((solver_ref, solver), (judge_ref, judge)):
        check(snapshot.get("schema_version") == "frozen_product_execution_v1"
            and _local_path(reference["path"]).parent == _local_path(snapshot["snapshot_root"]), "SNAPSHOT_CHANGED")
    for name, original in (("src/mod_agent/domain/csharp_repository_backend.py", backend.__file__),
                           ("src/mod_agent/evaluation/strategy_repository_evaluator.py", owner.__file__)):
        check(solver["files"][name]["sha256"] == judge["files"][name]["sha256"] == ref(original)["sha256"],
            "OWNER_CHANGED")
        for snapshot in (solver, judge):
            check(ref(Path(snapshot["snapshot_root"]) / name)["sha256"] == snapshot["files"][name]["sha256"],
                "OWNER_CHANGED")
    execution = checked(verdict["execution_ref"])
    native = checked(dispatch["native_execution_ref"])
    native_root = Path(dispatch["native_execution_ref"]["path"]).resolve().parents[2]
    check(Path(solver["selected_run_root"]).resolve() == native_root
        and native.get("schema_version") == "task-agent-product-execution.v2"
        and native.get("termination") is not None
        and execution.get("schema_version") == "strategy_execution_receipt_v1"
        and execution["native_execution_ref"] == dispatch["native_execution_ref"]
        and execution["task_id"] == verdict["task_id"], "NATIVE_CHANGED")
    binding = execution["candidate_state"]
    check(binding["candidate_ref"] == native["candidate_ref"] == dispatch["candidate_ref"]
        and binding["task_contract_ref"] == native["task_contract_ref"]
        and _local_path(binding["artifact_store_root"]) == native_root / "a", "CANDIDATE_CHANGED")
    exporter = ref(Path(solver["snapshot_root"]) / "src/mod_agent/evaluation/strategy_native_export.py")
    check(execution["exporter_ref"] == exporter
        and exporter["sha256"] == solver["files"]["src/mod_agent/evaluation/strategy_native_export.py"]["sha256"],
        "EXPORTER_CHANGED")
    state = TaskAgentV2State(binding["artifact_store_root"], binding["task_contract_ref"])
    candidate = state.validate_candidate(binding["candidate_ref"])
    check(candidate["candidate_source_id"] == execution["candidate_source_id"] == verdict["candidate_source_id"]
        and native.get("candidate_source_id") in (None, candidate["candidate_source_id"]), "SOURCE_ID_CHANGED")
    materialized = state.materialize(binding["candidate_ref"])
    production = set(config["production_paths"])
    check(set(candidate["files"]) <= production, "PRODUCTION_SCOPE_CHANGED")
    worker_ref = native["worker_binding"]["configuration_ref"]
    check(_worker_binding(worker_ref) == native["worker_binding"], "WORKER_CHANGED")
    selected = checked(worker_ref)["behavior_evaluator"]
    check(selected["factory_name"] == "make_csharp_repository_evaluator"
        and selected["factory_ref"]["sha256"] == ref(backend.__file__)["sha256"], "BACKEND_CHANGED")
    public = backend.CSharpRepositoryProfile(selected["kwargs"]["profile_ref"])
    fixed = selected["kwargs"]["expected_fixed_inputs"]
    check(fixed["profile_sha256"] == public.reference["sha256"]
        and fixed["allowed_edit_paths"] == sorted(public.data["allowed_edit_paths"]), "PUBLIC_BINDING_CHANGED")
    fixed_hashes = {row["path"]: row["sha256"] for row in fixed["fixed_files"]}
    missing = production - set(materialized)
    check(missing <= set(fixed_hashes) and not missing & set(public.data["allowed_edit_paths"]), "SOURCE_MISSING")
    expected = {path: hashlib.sha256(materialized[path].encode("utf-8")).hexdigest()
        if path in materialized else fixed_hashes[path] for path in production}
    report = checked(verdict["evaluator_result_ref"])
    root = Path(verdict["evaluator_result_ref"]["path"]).resolve().parent
    dispatch_root = _local_path(dispatch["output_root"])
    exported = checked(verdict["solver_export_receipt_ref"])
    check(_local_path(verdict["solver_export_receipt_ref"]["path"]) == dispatch_root / "solver-export.json"
        and exported["dispatch_ref"] == verdict["dispatch_ref"]
        and exported["solver_platform_ref"] == dispatch["solver_platform_ref"]
        and exported["execution_ref"] == verdict["execution_ref"], "EXPORT_BINDING_CHANGED")
    request = checked(execution["native_export_request_ref"])
    check(request["native_execution_ref"] == dispatch["native_execution_ref"]
        and request["call_id"] == dispatch["call_id"]
        and all(request.get(key) == value for key, value in dispatch.get("export_kwargs", {}).items()),
        "EXPORT_REQUEST_CHANGED")
    check(Path(verdict["evaluator_result_ref"]["path"]).name == "report.json", "REPORT_SCOPE_CHANGED")
    source = _local_path(report["source_root"])
    check(root.parent == dispatch_root / "evaluation-only/reports"
        and source == dispatch_root / "evaluation-only/source"
        and Path(verdict["source_proof_ref"]["path"]).resolve() == dispatch_root / "pre-sdk-source-proof.json"
        and Path(verdict["native_check_receipt_ref"]["path"]).resolve() == dispatch_root / "native-check-receipt.json",
        "DISPATCH_SCOPE_CHANGED")
    profile = backend.CSharpRepositoryProfile(config["profile_ref"])
    data = profile.data
    profile.verify_fixed_inputs(source, config["fixed_inputs"])
    snapshot = backend._snapshot(source)
    hashes = {row["path"]: row["sha256"] for row in snapshot}
    check(snapshot == report["source_inputs"] and {path: hashes[path] for path in production} == expected,
        "SOURCE_CHANGED")
    correct = checked(checked(config["qualification_ref"])["controls"]["correct"])
    seed = {row["path"]: row["sha256"] for row in correct["source_inputs"]}
    check(set(hashes) == set(seed) and all(hashes[path] == seed[path] for path in hashes if path not in production),
        "PRIVATE_FIXTURE_CHANGED")
    proof = checked(verdict["source_proof_ref"])
    check(proof["native_execution_ref"] == dispatch["native_execution_ref"]
        and proof["execution_ref"] == verdict["execution_ref"] and proof["candidate_ref"] == binding["candidate_ref"]
        and proof["candidate_source_id"] == verdict["candidate_source_id"]
        and proof["source_snapshot"] == snapshot and proof["all_production_paths_overwritten"] is True
        and proof["private_fixture_unchanged"] is True, "PROOF_CHANGED")
    identity = {"validator_sha256": canonical_hash(backend.verification_owner_hashes(data)),
        "inputs_sha256": canonical_hash({"profile": profile.reference, "fixed_inputs": config["fixed_inputs"]}),
        "environment_sha256": canonical_hash(data["dotnet_ref"]), "deterministic_reuse_allowed": False}
    check(report.get("execution_origin") == "executed" and report["profile_ref"] == profile.reference
        and report["fixed_inputs"] == config["fixed_inputs"] and report["verification_identity"] == identity,
        "EXECUTION_IDENTITY_CHANGED")
    check(report["status"] == "behavior_failed" and report["failure_owner"] == "patch_implementation"
        and report["test_execution"] == {"status": "not_executed"} and report["checks"] == []
        and report["verification_summary"] == {"checks": 0, "failed_checks": 0, "executions": 0,
            "test_command_executed": False}, "NOT_A_COMPILATION_FAILURE")
    build = report["build_execution"]
    check(build.get("restore_exit_code") == 0 and type(build.get("build_exit_code")) is int
        and build["build_exit_code"] > 0 and build.get("exit_code") == build["build_exit_code"]
        and build.get("build_executed") is True, "BUILD_INCOMPLETE")
    compilation = checked(report["compilation_report_ref"])
    check(Path(report["compilation_report_ref"]["path"]).resolve() == root / "compilation.json"
        and compilation.get("status") == "failed" and compilation.get("execution_origin") == "executed"
        and all(compilation[key] == report[key] for key in ("source_inputs", "compile_inputs", "build_execution",
            "built_artifact_refs", "profile_ref")), "COMPILATION_CHANGED")
    build_profile = compilation["build_profile"]
    command = [data["dotnet_ref"]["path"], "build", str(backend._within(source, data["project_path"])),
        "--no-restore", "--configuration", data["configuration"], "-p:UseSharedCompilation=false",
        *(f"-p:{key}={value}" for key, value in sorted(data.get("build_properties", {}).items())),
        f"-p:CustomBeforeMicrosoftCommonTargets={root / 'compile-inputs.targets'}",
        f"-p:RepositoryCompileInputs={root / 'compile-inputs.txt'}", "-p:BuildProjectReferences=true", "-t:Rebuild", "-m:1"]
    check(build_profile == report["isolated_build_profile"] and build_profile["build_command"] == command
        and Path(build_profile["working_directory"]).resolve() == source
        and build_profile["restore_command"] == [data["dotnet_ref"]["path"], "restore",
            str(backend._within(source, data["project_path"])), "--configfile", build_profile["config_file"],
            "--packages", build_profile["packages_path"]]
        and Path(build_profile["config_file"]).read_bytes() == backend._within(source, data["nuget_config_path"]).read_bytes()
        and (root / "compile-inputs.targets").read_bytes() == backend._capture_targets(), "COMMAND_CHANGED")
    integrity = checked(report["integrity_ref"])
    context = integrity["context"]
    check(Path(report["integrity_ref"]["path"]).resolve() == root / "integrity.json"
        and integrity.get("status") == "validated" and integrity["stage_receipts"] == report["stage_receipts"]
        and integrity["checks"] == {name: {"status": "verified"} for name in backend.integrity_check_names(profile.reference)}
        and all(context[key] == report[key] for key in ("source_root", "source_inputs", "profile_ref", "verification_identity"))
        and set(report["stage_receipts"]) == {"build"}, "INTEGRITY_UNCONFIRMED")
    if "diagnostic_files" in integrity["checks"]:
        backend.validate_diagnostic_integrity(report)
    stage = checked(report["stage_receipts"]["build"])
    check(Path(report["stage_receipts"]["build"]["path"]).resolve() == root / "build-fact.json"
        and stage.get("schema_version") == "csharp_repository_stage_fact_v1" and stage["stage"] == "build"
        and stage["context"] == context and stage["execution"] == build
        and stage["commands"] == {"build": command, "restore": build_profile["restore_command"]}, "STAGE_CHANGED")
    receipt = checked(verdict["native_check_receipt_ref"])
    check(receipt["report_ref"] == verdict["evaluator_result_ref"] and receipt["sdk_runs"] == 1
        and receipt["model_calls"] == 0 and receipt["test_execution_status"] == "not_executed"
        and receipt["delivery_claim"] is False, "RECEIPT_CHANGED")
    output = []
    for name in ("stdout", "stderr"):
        reference, raw = _bound_bytes(verdict["compiler_output_refs"][name])
        check(Path(reference["path"]) == root / ("build." + name + ".txt")
            and Path(report["build_result"][name + "_path"]).resolve() == Path(reference["path"]), "OUTPUT_CHANGED")
        output.append(raw.decode("utf-8"))
    text = "\n".join(output)
    _, diagnostics = BuildErrorClassifier().classify(text)
    check([row.to_dict() for row in diagnostics] == report["build_result"]["diagnostics"], "DIAGNOSTICS_CHANGED")
    source_errors = classify_source_compilation_failure(execution=build, output=text, project_root=source,
        expected_sources={path: digest for path, digest in hashes.items() if path in production})
    check(bool(source_errors), "SOURCE_ERROR_UNCONFIRMED")
    return {"status": "verified_repository_csharp", "failure_kind": "compilation_failed", "tests_executed": False,
        "verification_identity": identity, "qualification_ref": config["qualification_ref"],
        "report_ref": verdict["evaluator_result_ref"], "scope": config["execution_scope"]}


def run_worker(dispatch_ref, stage, deadline):
    """Internal entry selected by run_stage's hashed bootstrap, never a direct CLI SDK path."""
    dispatch, qualification, snapshot, root = load_dispatch(dispatch_ref)
    selection = checked(ref(root / "selection.json"))
    require(
        selection
        == {
            "dispatch_ref": dispatch["_dispatch_ref"],
            "solver_platform_ref": dispatch["solver_platform_ref"],
            "judge_platform_ref": qualification["platform_ref"],
        },
        "CONSUMER_SELECTION_CHANGED",
    )
    if stage in ("export", "verify-export"):
        solver_export(dispatch, root, verify_only=stage == "verify-export")
        return
    # Scope: even a directly invoked judge stage must revalidate the real export with the solver version.
    # 为什么要有它：摘要JSON不能自证求解器已执行验证，SDK前必须实际重验原生来源。
    require(stage == "judge", "UNKNOWN_CONSUMER_STAGE")
    run_stage(SimpleNamespace(dispatch_ref=dispatch_ref, deadline=deadline), "verify-export")
    sys.path.insert(0, snapshot["snapshot_root"])
    import contextlib
    import io

    from src.mod_agent import cli
    from src.mod_agent.domain import csharp_repository_backend as backend
    from src.mod_agent.domain.full_project_compilation import _save
    from src.mod_agent.evaluation import strategy_repository_evaluator as verdict_owner
    from src.mod_agent.evaluation.strategy_repository_evaluator import (
        _configuration,
        validate_repository_strategy_verdict,
    )
    from src.mod_agent.model_qualification import read_bound_json
    from src.mod_agent.platform_execution_snapshot import FrozenExecution
    from src.mod_agent.task_agent_execution import _worker_binding
    from src.mod_agent.task_agent_v2_state import TaskAgentV2State

    frozen = FrozenExecution(qualification["platform_ref"])
    frozen.activate()
    frozen.verify_files()
    config = _configuration(qualification["evaluator_ref"])
    native = checked(dispatch["native_execution_ref"])
    require(native["candidate_ref"] == dispatch["candidate_ref"], "NATIVE_CANDIDATE_MISMATCH")
    require(native.get("termination") is not None, "NATIVE_TERMINAL_REQUIRED")
    execution_ref = checked(ref(root / "solver-export.json"))["execution_ref"]
    execution = read_bound_json(execution_ref)
    binding = execution["candidate_state"]
    require(binding["candidate_ref"] == dispatch["candidate_ref"], "EXPORTED_CANDIDATE_MISMATCH")
    state = TaskAgentV2State(binding["artifact_store_root"], binding["task_contract_ref"])
    candidate = state.validate_candidate(binding["candidate_ref"])
    materialized = state.materialize(binding["candidate_ref"])
    production = set(config["production_paths"])
    require(set(candidate["files"]) <= production, "CANDIDATE_SCOPE_CHANGED")
    worker_ref = native["worker_binding"]["configuration_ref"]
    require(_worker_binding(worker_ref) == native["worker_binding"], "NATIVE_WORKER_CHANGED")
    selected = read_bound_json(worker_ref)["behavior_evaluator"]
    require(
        selected["factory_name"] == "make_csharp_repository_evaluator"
        and selected["factory_ref"]["sha256"] == ref(backend.__file__)["sha256"],
        "NATIVE_BACKEND_VERSION_MISMATCH",
    )
    native_kwargs = selected["kwargs"]
    public_profile = backend.CSharpRepositoryProfile(native_kwargs["profile_ref"])
    fixed = native_kwargs["expected_fixed_inputs"]
    public_source = Path(native_kwargs["source_root"])
    public_profile.verify_fixed_inputs(public_source, fixed)
    fixed_hashes = {row["path"]: row["sha256"] for row in fixed["fixed_files"]}
    missing = production - set(materialized)
    require(
        missing <= set(fixed_hashes)
        and (not missing & set(public_profile.data["allowed_edit_paths"])),
        "NATIVE_FIXED_BINARY_BINDING_MISSING",
    )
    controls = read_bound_json(config["qualification_ref"])["controls"]
    correct = read_bound_json(controls["correct"])
    seed = Path(correct["source_root"])
    seed_rows = backend._snapshot(seed)
    require(seed_rows == correct["source_inputs"], "PRIVATE_FIXTURE_CHANGED")
    source = root / "evaluation-only" / "source"
    source.mkdir(parents=True)
    for row in seed_rows:
        dest = source / row["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(seed / row["path"], dest)
    expected = {}
    origins = {}
    for path in sorted(production):
        target = source / path
        require(target.resolve().is_relative_to(source.resolve()), "OUTSIDE_SOURCE")
        if path in materialized:
            data = materialized[path].encode("utf-8")
            origin = "native_candidate_materialized_utf8"
        else:
            binary = public_source / path
            data = binary.read_bytes()
            require(
                hashlib.sha256(data).hexdigest() == fixed_hashes[path],
                "FROZEN_PUBLIC_BYTES_CHANGED",
            )
            origin = "native_worker_frozen_public_fixed_bytes"
        target.write_bytes(data)
        expected[path] = hashlib.sha256(data).hexdigest()
        origins[path] = origin
    after = backend._snapshot(source)
    after_map = {row["path"]: row["sha256"] for row in after}
    seed_map = {row["path"]: row["sha256"] for row in seed_rows}
    require(set(after_map) == set(seed_map), "FIXTURE_PATH_SET_CHANGED")
    require(
        {p: after_map[p] for p in production} == expected, "PRODUCTION_SOURCE_NOT_EXACT_CANDIDATE"
    )
    require(
        all((after_map[p] == digest for p, digest in seed_map.items() if p not in production)),
        "PRIVATE_INPUT_CHANGED",
    )
    profile = backend.CSharpRepositoryProfile(config["profile_ref"])
    profile.verify_fixed_inputs(source, config["fixed_inputs"])
    _save(
        root / "pre-sdk-source-proof.json",
        {
            "native_execution_ref": dispatch["native_execution_ref"],
            "candidate_ref": dispatch["candidate_ref"],
            "execution_ref": execution_ref,
            "candidate_source_id": candidate["candidate_source_id"],
            "production_manifest": expected,
            "production_origins": origins,
            "source_snapshot": after,
            "all_production_paths_overwritten": True,
            "private_fixture_unchanged": True,
            "sdk_runs": 0,
            "model_calls": 0,
        },
    )
    # Exactly one native independent check follows a complete source-binding proof.
    # 为什么要有它：任何候选缺失或身份错误必须在消耗SDK前拒绝，禁止使用私有参考实现残留。
    require(time.monotonic() < deadline, "ACCEPTANCE_DEADLINE_EXPIRED")
    started = time.monotonic()
    runner = backend.CSharpRepositoryBackend(
        profile_ref=config["profile_ref"],
        source_root=source,
        workspace_root=root,
        output_root=root / "evaluation-only" / "reports",
        expected_fixed_inputs=config["fixed_inputs"],
    )
    result = runner.run_build_test(
        source, execution["task_id"] + "-independent-candidate", "independent_control"
    )
    report = read_bound_json(result["report_ref"])
    require(backend._snapshot(source) == after, "SOURCE_CHANGED_AFTER_SDK")
    frozen.verify_files()
    _save(
        root / "native-check-receipt.json",
        {
            "schema_version": "repository_independent_native_check_receipt_v1",
            "native_execution_ref": dispatch["native_execution_ref"],
            "candidate_ref": dispatch["candidate_ref"],
            "candidate_source_id": candidate["candidate_source_id"],
            "evaluator_ref": qualification["evaluator_ref"],
            "execution_ref": execution_ref,
            "report_ref": result["report_ref"],
            "sdk_runs": 1,
            "sdk_runs_scope": "independent_backend_run_build_test_invocations",
            "model_calls": 0,
            "seconds": time.monotonic() - started,
            "seconds_scope": "before_backend_initialization_through_post_build_source_and_frozen_file_validation",
            "test_execution_status": report["test_execution"].get("status"),
            "delivery_claim": False,
        },
    )
    output = root / "verdict.json"
    argv = [
        "evaluate-repository-strategy",
        "--evaluator-record",
        qualification["evaluator_ref"]["path"],
        "--execution-record",
        execution_ref["path"],
        "--evidence-record",
        result["report_ref"]["path"],
        "--output",
        str(output),
    ]
    if report.get("status") == "behavior_failed" and report.get("test_execution") == {"status": "not_executed"}:
        verdict = compilation_failure_verdict(dispatch_ref=dispatch_ref, execution_ref=execution_ref,
            evaluator_result_ref=result["report_ref"], source_proof_ref=ref(root / "pre-sdk-source-proof.json"),
            native_check_receipt_ref=ref(root / "native-check-receipt.json"), owner=verdict_owner)
        cli_result = {"verdict_ref": _save(output, verdict)}
    else:
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            code = cli.main(argv)
        cli_result = json.loads(capture.getvalue())
        _save(root / "verdict-command.json", {"argv": argv, "exit_code": code, "result": cli_result})
        require(code == 0, "NATIVE_CHECK_NOT_ADMISSIBLE_AS_COMPLETE_VERDICT")
        verdict = read_bound_json(cli_result["verdict_ref"])
        validate_repository_strategy_verdict(verdict)
    print(
        json.dumps(
            {
                "status": "independent_verdict_verified",
                "verdict_ref": cli_result["verdict_ref"],
                "task_success": verdict["task_success"],
                "preservation_passed": verdict["preservation_passed"],
                "tests_executed": verdict.get("tests_executed", True),
                "failure_kind": verdict.get("verdict_kind"),
                "delivery_claim": False,
                "sdk_runs": 1,
                "model_calls": 0,
                "native_check_receipt_ref": ref(root / "native-check-receipt.json"),
                "execution_ref": execution_ref,
                "seconds": time.monotonic() - started,
                "seconds_scope": "independent_backend_build_test_and_verdict_validation_excludes_export_qualification_materialization_and_evidence_root_collection",
                "evidence_roots": acceptance_evidence_roots(
                    dispatch, qualification, config, correct, execution, root
                ),
            }
        )
    )


def acceptance_evidence_roots(dispatch, qualification, config, correct, execution, root):
    """Collect the qualified validator's data dependencies, not historical metadata.

    为什么要有它：验收仍须核验真实控制、源码与产物，冻结记录中的旧live开发文件不构成新的验收条件。
    """
    roots = {
        str(Path(root).resolve()),
        str(Path(dispatch["native_execution_ref"]["path"]).resolve().parents[2]),
    }
    seen = set()
    report_fields = {
        "profile_ref",
        "compilation_report_ref",
        "integrity_ref",
        "stage_receipts",
        "built_artifact_ref",
        "built_artifact_refs",
        "build_execution",
        "build_result",
        "test_execution",
        "test_result",
        "report_ref",
        "stdout_ref",
        "stderr_ref",
        "execution",
        "context",
        "raw_report_ref",
        "raw_test_result",
        "diagnostic_integrity_ref",
    }

    def include(reference):
        canonical, raw = _bound_bytes(reference)
        roots.add(canonical["path"])
        key = (canonical["path"], canonical["sha256"])
        if key in seen:
            return None
        seen.add(key)
        try:
            document = json.loads(raw)
        except (UnicodeError, ValueError):
            return None
        if (
            isinstance(document, dict)
            and document.get("schema_version") == "frozen_product_execution_v1"
        ):
            snapshot = bootstrap_snapshot(reference)
            roots.add(str(Path(snapshot["snapshot_root"]).resolve()))
            # Snapshot bytes and its registered files were verified above. Its original live
            # external_refs describe preparation history, not inputs read by the judge.
            return None
        return document

    def config_files(document):
        for field in ("isolated_build_profile", "build_profile"):
            profile = document.get(field, {})
            if isinstance(profile, dict):
                for name in ("config_file", "user_config_file"):
                    path = Path(profile.get(name, "."))
                    if path.is_absolute() and path.is_file():
                        roots.add(ref(path)["path"])

    def evidence_refs(value):
        if isinstance(value, dict):
            if (
                set(value) == {"path", "sha256"}
                and isinstance(value.get("path"), str)
                and Path(value["path"]).is_absolute()
            ):
                document = include(value)
                if isinstance(document, dict):
                    if document.get("profile_version") == "csharp_repository_profile_v1":
                        # Repository profile owns SDK/test/diagnostic file references.
                        for field in ("dotnet_ref", "test_command", "test_report", "diagnostics"):
                            evidence_refs(document.get(field))
                    else:
                        report_document(document, value)
                return
            for item in value.values():
                evidence_refs(item)
        elif isinstance(value, list):
            for item in value:
                evidence_refs(item)

    def report_document(document, reference=None):
        if (
            document.get("execution_origin") == "executed"
            and {"profile_ref", "source_root", "source_inputs", "compilation_report_ref"}
            <= document.keys()
        ):
            from src.mod_agent.domain.csharp_repository_backend import _snapshot

            source = Path(document["source_root"]).resolve(strict=True)
            require(_snapshot(source) == document["source_inputs"], "SOURCE_CHANGED")
            roots.add(str(source))
            if reference is not None:
                roots.add(str(Path(reference["path"]).resolve().parent))
        config_files(document)
        for field in report_fields:
            evidence_refs(document.get(field))

    # Scope: these two exact verified platforms, never snapshot.external_refs live locations.
    # 为什么要有它：允许重验冻结代码与原件，不让旧controller后续改动阻断一个已经完成的独立验收。
    include(dispatch["solver_platform_ref"])
    include(qualification["platform_ref"])
    include(dispatch["qualification_ref"])
    evaluator = include(qualification["evaluator_ref"])
    require(isinstance(evaluator, dict), "EVALUATOR_CONFIGURATION_REQUIRED")
    for selected in (evaluator, config):
        evidence_refs(selected.get("adoption_adapter_ref"))
        evidence_refs(selected.get("profile_ref"))
        controls_ref = selected.get("qualification_ref")
        if controls_ref:
            controls = include(controls_ref)
            if controls is not None:
                require(
                    isinstance(controls, dict) and isinstance(controls.get("controls"), dict),
                    "QUALIFICATION_REQUIRED",
                )
                for reference in controls["controls"].values():
                    evidence_refs(reference)

    # The final report is in the new acceptance root; historical read-only probes can supply
    # an already completed root. Read only its selected verdict/report fields.
    verdict_path = Path(root) / "verdict.json"
    if verdict_path.is_file():
        verdict = include(ref(verdict_path))
        if isinstance(verdict, dict):
            evidence_refs(verdict.get("evaluator_result_ref"))

    native = include(dispatch["native_execution_ref"])
    require(isinstance(native, dict), "NATIVE_EXECUTION_REQUIRED")
    worker_ref = native.get("worker_binding", {}).get("configuration_ref")
    if worker_ref:
        worker = include(worker_ref)
        if isinstance(worker, dict):
            selected = worker.get("behavior_evaluator", {})
            evidence_refs(selected.get("factory_ref"))
            kwargs = selected.get("kwargs", {})
            evidence_refs(kwargs.get("profile_ref"))
            public_source = kwargs.get("source_root")
            if public_source:
                source = Path(public_source).resolve(strict=True)
                roots.add(str(source))

    binding = execution.get("candidate_state", {})
    store = binding.get("artifact_store_root")
    if store:
        roots.add(str(Path(store).resolve(strict=True)))
    # Exporter/request bytes bind the native source; their protocol/controller metadata is
    # not consumed by validate_repository_strategy_verdict and is intentionally not followed.
    for field in ("exporter_ref", "native_export_request_ref"):
        if execution.get(field):
            include(execution[field])
    # Scope: the exact delegation authorization, not the containing arm directory.
    # 为什么要有它：交付验真会重读原授权，依赖收集既不能漏掉它，也不能扩大到同目录其他私有文件。
    if "authorization_ref" in dispatch:
        include(dispatch["authorization_ref"])
    delivery_ref = dispatch.get("export_kwargs", {}).get("delivery_receipt_ref")
    if delivery_ref is not None:
        from src.mod_agent.task_agent_v2_state import load_v2_artifact

        native_store = Path(dispatch["native_execution_ref"]["path"]).resolve().parents[1]
        built = load_v2_artifact(native_store, delivery_ref)
        require(
            built.get("schema") == "task-agent-delivery-receipt.v2"
            and built.get("stage") == "build"
            and built.get("status") == "built"
            and built.get("candidate_ref") == dispatch["candidate_ref"],
            "DELIVERY_CANDIDATE_CHANGED",
        )
        applied = load_v2_artifact(native_store, built["apply_ref"])
        require(
            applied.get("schema") == "task-agent-delivery-receipt.v2"
            and applied.get("status") == "applied_in_isolation"
            and applied.get("candidate_ref") == built["candidate_ref"],
            "APPLIED_RECEIPT_REQUIRED",
        )
        approval = applied.get("approval", {})
        if approval.get("origin") == "task_delegation_policy":
            delegated = load_v2_artifact(native_store, approval["delegation_ref"])
            require(
                delegated.get("schema") == "task-agent-delivery-delegation.v2"
                and delegated.get("origin") == "task_delegation_policy",
                "APPLY_DELEGATION_CHANGED",
            )
            include(delegated["authorization_ref"])
    return sorted(roots)


def run_acceptance(dispatch_ref, *, wall_seconds):
    """Consume one delegated final candidate inside one caller-supplied deadline.

    为什么要有它：导出、来源重验和独立构建共用剩余预算，阶段不能重新领取时限。
    """
    require(
        type(wall_seconds) in (int, float) and math.isfinite(wall_seconds) and wall_seconds > 0,
        "ACCEPTANCE_WALL_BUDGET_INVALID",
    )
    deadline = time.monotonic() + wall_seconds
    dispatch, qualification, _snapshot, root = load_dispatch(dispatch_ref)
    ceiling = dispatch.get("wall_seconds")
    require(
        type(ceiling) in (int, float) and math.isfinite(ceiling) and 0 < wall_seconds <= ceiling,
        "ACCEPTANCE_WALL_BUDGET_ENLARGED",
    )
    require(not root.exists(), "NEW_OUTPUT_ROOT_REQUIRED")
    root.mkdir(parents=True)
    with (root / "selection.json").open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "dispatch_ref": dispatch_ref,
                "solver_platform_ref": dispatch["solver_platform_ref"],
                "judge_platform_ref": qualification["platform_ref"],
            },
            stream,
            indent=2,
        )
    args = SimpleNamespace(dispatch_ref=dispatch_ref, deadline=deadline)
    run_stage(args, "export")
    return json.loads(run_stage(args, "judge"))


def complete_existing_compilation_failure(dispatch_ref, output_path):
    """Read retained originals and save a new verdict; never rerun or overwrite them.

    为什么要有它：补齐历史失败结论不应重新领取SDK预算，也不能覆盖首次准备和执行失败。
    """
    dispatch, qualification, snapshot, root = load_dispatch(dispatch_ref)
    sys.path.insert(0, snapshot["snapshot_root"])
    from src.mod_agent.evaluation import strategy_repository_evaluator as owner
    from src.mod_agent.platform_execution_snapshot import FrozenExecution

    frozen = FrozenExecution(qualification["platform_ref"])
    frozen.activate()
    frozen.verify_files()
    execution_ref = checked(ref(root / "solver-export.json"))["execution_ref"]
    receipt_ref = ref(root / "native-check-receipt.json")
    verdict = compilation_failure_verdict(dispatch_ref=dispatch_ref, execution_ref=execution_ref,
        evaluator_result_ref=checked(receipt_ref)["report_ref"], source_proof_ref=ref(root / "pre-sdk-source-proof.json"),
        native_check_receipt_ref=receipt_ref, owner=owner)
    from src.mod_agent.domain.full_project_compilation import _save
    verdict_ref = _save(Path(output_path), verdict)
    config = owner._configuration(qualification["evaluator_ref"])
    correct = checked(checked(config["qualification_ref"])["controls"]["correct"])
    roots = acceptance_evidence_roots(dispatch, qualification, config, correct, checked(execution_ref), root)
    stage_path = root / "stage-outcome-judge.json"
    stage_ref = ref(stage_path) if stage_path.is_file() else None
    return {"status": "independent_verdict_verified", "verdict_ref": verdict_ref,
        "task_success": False, "preservation_passed": None, "tests_executed": False,
        "failure_kind": "compilation_failed", "recheck_effects_unknown": False,
        "original_stage_ref": stage_ref,
        "original_stage_effects_unknown": checked(stage_ref).get("effects_unknown") if stage_ref else None,
        "recheck_effects": {"model_calls": 0, "sdk_runs": 0}, "original_sdk_runs": 1,
        "evidence_roots": sorted(set([*roots, dispatch_ref["path"], verdict_ref["path"]]))}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dispatch", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--wall-seconds", type=float)
    parser.add_argument("--execute-authorized", action="store_true")
    parser.add_argument("--complete-existing-output")
    args = parser.parse_args(argv)
    dispatch_ref = {"path": str(Path(args.dispatch).resolve()), "sha256": args.sha256}
    if args.complete_existing_output:
        require(not args.execute_authorized and args.wall_seconds is None, "READ_ONLY_COMPLETION_HAS_NO_EXECUTION_BUDGET")
        result = complete_existing_compilation_failure(dispatch_ref, args.complete_existing_output)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    require(args.execute_authorized, "EXPLICIT_POST_RUN_DISPATCH_REQUIRED")
    result = run_acceptance(
        dispatch_ref,
        wall_seconds=args.wall_seconds,
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
