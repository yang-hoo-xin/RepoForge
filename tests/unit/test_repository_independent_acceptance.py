"""Owned independent acceptance dispatch, with no SDK or model in these tests.

为什么要有它：正常入口需要绑定实际候选和共同截止时间，测试不能借私有参考代码制造成功。
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.mod_agent.domain.full_project_compilation import _save
from tests.unit.test_strategy_repository_evaluator import (
    evidence as repository_evidence,  # noqa: F401
)


def _platform(root, run_root):
    files = {}
    for name in (
        "src/__init__.py",
        "src/mod_agent/__init__.py",
        "src/mod_agent/platform_execution_snapshot.py",
        "src/mod_agent/domain/csharp_repository_backend.py",
        "src/mod_agent/evaluation/strategy_repository_evaluator.py",
        "scripts/run_benchmark_arm.py",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# frozen test source\n", encoding="utf-8")
        files[name] = {"sha256": _ref(path)["sha256"]}
    return _save(
        root / "execution_snapshot.json",
        {
            "schema_version": "frozen_product_execution_v1",
            "snapshot_root": str(root),
            "selected_run_root": str(run_root),
            "files": files,
        },
    )


def _ref(path):
    import hashlib

    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.fixture
def compilation_failure(repository_evidence, tmp_path, monkeypatch):  # noqa: F811
    """Real evidence owners with controlled compiler transport, no SDK/model.

    为什么要有它：失败出口必须重验原件，不能靠注入一个失败布尔值证明正确。
    """
    from src.mod_agent.build.nuget import NuGetIsolatedBuildExecution
    from src.mod_agent.evaluation import strategy_repository_evaluator as owner
    from src.mod_agent.task_agent_execution import _worker_binding
    from src.mod_agent.task_agent_v2_state import TaskAgentV2State, save_v2_artifact
    from tests.unit.test_task_agent_v2_state import edit

    kwargs, public = repository_evidence
    evaluator = owner.qualify_repository_strategy_evaluator(**kwargs)
    profile = owner.backend.CSharpRepositoryProfile(kwargs["profile_ref"])
    run = tmp_path / "runs/one"
    store = run / "a"
    authority = save_v2_artifact(store, "authority", {"schema": "task-agent-authority.v2", "scope": "file",
        "operation": "modify_existing", "allowed_edit_paths": ["Library/Arithmetic.cs"],
        "read_roots": {"target": str(public)}})
    state = TaskAgentV2State.create(store, "task", public, {}, ["Library/Arithmetic.cs"], authority)
    candidate = edit(state, "Library/Arithmetic.cs", "=> value;", "=> ;")
    worker = _save(run / "worker.json", {"behavior_evaluator": {
        "factory_ref": _ref(Path(owner.backend.__file__)), "factory_name": "make_csharp_repository_evaluator",
        "kwargs": {"profile_ref": kwargs["profile_ref"], "source_root": str(public),
            "expected_fixed_inputs": profile.bind(public)}}})
    native = _save(run / "a/task-agent-execution/execution.json", {
        "schema_version": "task-agent-product-execution.v2", "run_id": "one", "termination": "blocked",
        "task_contract_ref": state.contract_ref,
        "candidate_ref": candidate["candidate_ref"], "candidate_source_id": candidate["candidate_source_id"],
        "worker_binding": _worker_binding(worker)})
    platforms = []
    for label in ("solver", "judge"):
        manifest = _platform(tmp_path / label, run)
        data = owner.read_bound_json(manifest)
        for name, original in (("src/mod_agent/domain/csharp_repository_backend.py", owner.backend.__file__),
                               ("src/mod_agent/evaluation/strategy_repository_evaluator.py", owner.__file__),
                               ("src/mod_agent/evaluation/strategy_native_export.py", owner.__file__)):
            target = tmp_path / label / name
            target.write_bytes(Path(original).read_bytes())
            data["files"][name] = {"sha256": _ref(target)["sha256"]}
        platforms.append(_save(Path(manifest["path"]).with_name("bound-snapshot.json"), data))
    qualified = _save(tmp_path / "qualified.json", {
        "qualified": True, "evaluator_ref": evaluator, "platform_ref": platforms[1]})
    root = tmp_path / "acceptance"
    source = root / "evaluation-only/source"
    import shutil
    shutil.copytree(public, source)
    for name, text in state.materialize(candidate["candidate_ref"]).items():
        (source / name).write_bytes(text.encode("utf-8"))
    before = owner.backend._snapshot(source)
    request = _save(root / "export-request.json", {"task_id": "task", "native_execution_ref": native,
        "call_id": "final", "attempt": 8})
    execution = _save(root / "execution.json", {"task_id": "task", "native_execution_ref": native,
        "schema_version": "strategy_execution_receipt_v1",
        "exporter_ref": _ref(tmp_path / "solver/src/mod_agent/evaluation/strategy_native_export.py"),
        "native_export_request_ref": request,
        "candidate_source_id": candidate["candidate_source_id"], "candidate_state": {
            "artifact_store_root": str(store), "task_contract_ref": state.contract_ref,
            "candidate_ref": candidate["candidate_ref"]}})
    dispatch = _save(tmp_path / "dispatch.json", {"run_ended": True, "sdk_authorized": True,
        "authorization_origin": "Controlled test", "qualification_ref": qualified,
        "solver_platform_ref": platforms[0], "native_execution_ref": native,
        "candidate_ref": candidate["candidate_ref"], "call_id": "final", "output_root": str(root),
        "export_kwargs": {"task_id": "task", "attempt": 8}})
    _save(root / "solver-export.json", {"dispatch_ref": dispatch, "solver_platform_ref": platforms[0],
        "execution_ref": execution})
    proof = _save(root / "pre-sdk-source-proof.json", {"native_execution_ref": native,
        "candidate_ref": candidate["candidate_ref"], "candidate_source_id": candidate["candidate_source_id"],
        "execution_ref": execution, "source_snapshot": before,
        "all_production_paths_overwritten": True, "private_fixture_unchanged": True})
    monkeypatch.setattr(owner.backend.nuget, "_run_nuget_isolated_build", lambda _profile:
        NuGetIsolatedBuildExecution(0, 1, "", "", f"{source / 'Library/Arithmetic.cs'}(1,1): error CS1525: Invalid expression", "", 1))
    report = owner.backend.CSharpRepositoryBackend(profile_ref=profile.reference, source_root=source,
        workspace_root=root, output_root=root / "evaluation-only/reports").run_build_test(
            source, "failure", "controlled")["report_ref"]
    receipt = _save(root / "native-check-receipt.json", {"report_ref": report, "sdk_runs": 1,
        "model_calls": 0, "test_execution_status": "not_executed", "delivery_claim": False})
    return {"dispatch_ref": dispatch, "execution_ref": execution, "evaluator_result_ref": report,
        "source_proof_ref": proof, "native_check_receipt_ref": receipt}, owner


def test_completed_source_compile_failure_is_a_negative_verdict(compilation_failure):
    from scripts import run_repository_independent_acceptance as acceptance
    references, owner = compilation_failure
    verdict = acceptance.compilation_failure_verdict(**references, owner=owner)
    observed = acceptance.validate_compilation_failure(verdict, owner=owner)
    assert verdict["task_success"] is False
    assert verdict["preservation_passed"] is None
    assert observed["tests_executed"] is False
    assert observed["failure_kind"] == "compilation_failed"


@pytest.mark.parametrize("mutation", ["candidate", "native", "judge", "receipt", "stage", "integrity",
    "source", "proof", "missing", "timeout", "restore", "environment", "logs", "preservation", "success",
    "attempt", "call", "protocol", "export_dispatch"])
def test_compile_failure_keeps_unconfirmed_originals_unconfirmed(compilation_failure, mutation, tmp_path):
    from scripts import run_repository_independent_acceptance as acceptance
    references, owner = compilation_failure
    verdict = acceptance.compilation_failure_verdict(**references, owner=owner)
    report = acceptance.checked(verdict["evaluator_result_ref"])

    def replace(reference, **changes):
        path = Path(reference["path"])
        value = {**acceptance.checked(reference), **changes}
        path.write_text(__import__("json").dumps(value), encoding="utf-8")
        return acceptance.ref(path)

    if mutation == "candidate":
        verdict["candidate_source_id"] = "wrong-candidate"
    elif mutation == "native":
        execution = acceptance.checked(verdict["execution_ref"])
        execution["native_execution_ref"] = _save(tmp_path / "different-native.json", {"run_id": "other"})
        verdict["execution_ref"] = _save(tmp_path / "different-export.json", execution)
    elif mutation == "judge":
        verdict["evaluator_ref"] = {**verdict["evaluator_ref"], "sha256": "0" * 64}
    elif mutation == "receipt":
        verdict["native_check_receipt_ref"] = replace(verdict["native_check_receipt_ref"], report_ref={})
    elif mutation in {"stage", "integrity"}:
        reference = report["stage_receipts"]["build"] if mutation == "stage" else report["integrity_ref"]
        Path(reference["path"]).write_text("{}", encoding="utf-8")
    elif mutation == "source":
        (Path(report["source_root"]) / "Library/Arithmetic.cs").write_text("other candidate")
    elif mutation == "proof":
        verdict["source_proof_ref"] = replace(verdict["source_proof_ref"], candidate_source_id="other")
    elif mutation == "missing":
        Path(verdict["native_check_receipt_ref"]["path"]).unlink()
    elif mutation in {"timeout", "restore", "environment"}:
        if mutation == "timeout":
            report["build_execution"]["build_exit_code"] = None
        elif mutation == "restore":
            report["build_execution"]["restore_exit_code"] = 1
        else:
            report["failure_owner"] = "environment"
        path = Path(verdict["evaluator_result_ref"]["path"])
        path.write_text(__import__("json").dumps(report), encoding="utf-8")
        verdict["evaluator_result_ref"] = acceptance.ref(path)
    elif mutation == "logs":
        # Even an updated digest cannot turn MSBuild/environment errors into source errors.
        path = Path(verdict["compiler_output_refs"]["stdout"]["path"])
        path.write_text("error MSB1001: Unknown switch", encoding="utf-8")
        verdict["compiler_output_refs"]["stdout"] = acceptance.ref(path)
    elif mutation == "preservation":
        verdict["preservation_passed"] = False
    elif mutation in {"attempt", "call", "protocol", "export_dispatch"}:
        dispatch = acceptance.checked(verdict["dispatch_ref"])
        if mutation == "call":
            dispatch["call_id"] = "wrong-call"
        elif mutation == "attempt":
            dispatch["export_kwargs"]["attempt"] = 1
        elif mutation == "protocol":
            dispatch["export_kwargs"]["protocol_ref"] = {"path": "wrong-protocol", "sha256": "0" * 64}
        else:
            dispatch["authorization_origin"] = "other dispatch with same candidate"
        verdict["dispatch_ref"] = _save(tmp_path / "new-dispatch.json", dispatch)
        if mutation != "export_dispatch":
            verdict["solver_export_receipt_ref"] = replace(verdict["solver_export_receipt_ref"],
                dispatch_ref=verdict["dispatch_ref"])
    else:
        verdict["task_success"] = True
    with pytest.raises((ValueError, OSError, KeyError)):
        acceptance.validate_compilation_failure(verdict, owner=owner)


@pytest.mark.parametrize("original_effects_unknown", [None, True, False])
def test_existing_failure_completion_preserves_original_effect_uncertainty(
        compilation_failure, monkeypatch, tmp_path, original_effects_unknown):
    from scripts import run_repository_independent_acceptance as acceptance
    from src.mod_agent import platform_execution_snapshot
    references, owner = compilation_failure
    dispatch = acceptance.checked(references["dispatch_ref"])
    qualification = acceptance.checked(dispatch["qualification_ref"])
    root = Path(dispatch["output_root"])
    if original_effects_unknown is not None:
        _save(root / "stage-outcome-judge.json", {"status": "stage_timeout" if original_effects_unknown else "stage_failed",
            "effects_unknown": original_effects_unknown})
    monkeypatch.setattr(acceptance, "load_dispatch", lambda _reference: (
        dispatch, qualification, acceptance.checked(qualification["platform_ref"]), root))
    monkeypatch.setattr(platform_execution_snapshot, "FrozenExecution", lambda _reference:
        SimpleNamespace(activate=lambda: None, verify_files=lambda: None))
    monkeypatch.setattr(owner.backend.CSharpRepositoryBackend, "run_build_test", lambda *_args, **_kwargs:
        pytest.fail("Existing failure completion must not rerun SDK"))
    before = {str(path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    result = acceptance.complete_existing_compilation_failure(references["dispatch_ref"], tmp_path / "completed.json")
    assert result["task_success"] is False and result["tests_executed"] is False
    assert result["recheck_effects"] == {"model_calls": 0, "sdk_runs": 0}
    assert result["original_stage_effects_unknown"] is original_effects_unknown
    assert all(Path(path).read_bytes() == raw for path, raw in before.items())


def test_read_only_completion_never_accepts_execution_budget_or_authorization(tmp_path):
    from scripts import run_repository_independent_acceptance as acceptance
    for extra in (["--execute-authorized"], ["--wall-seconds", "1"]):
        with pytest.raises(ValueError, match="READ_ONLY_COMPLETION_HAS_NO_EXECUTION_BUDGET"):
            acceptance.main(["--dispatch", str(tmp_path / "not-read.json"), "--sha256", "0" * 64,
                "--complete-existing-output", str(tmp_path / "not-written.json"), *extra])
    assert not list(tmp_path.iterdir())


def test_equivalent_absolute_spelling_keeps_exact_content_binding(tmp_path):
    from scripts import run_repository_independent_acceptance as acceptance

    reference = _save(tmp_path / "reference.json", {"value": "original"})
    (tmp_path / "detour").mkdir()
    aliases = [
        reference,
        {**reference, "path": Path(reference["path"]).as_posix()},
        {**reference, "path": (tmp_path / "detour/../reference.json").as_posix()},
    ]
    for alias in aliases:
        assert acceptance.checked(alias) == {"value": "original"}
    Path(reference["path"]).write_text('{"value":"changed"}')
    for alias in aliases:
        with pytest.raises(ValueError, match="BOUND_INPUT_CHANGED"):
            acceptance.checked(alias)
    for invalid in ({**reference, "extra": True}, {**reference, "path": "reference.json"}):
        with pytest.raises(ValueError):
            acceptance.checked(invalid)


@pytest.fixture
def dispatch(tmp_path):
    run_root = tmp_path / "runs/one"
    candidate = _save(
        run_root / "a/candidate-input.json", {"candidate_source_id": "candidate-source"}
    )
    candidate_path = run_root / "a/v2/candidate" / (candidate["sha256"] + ".json")
    candidate_path.parent.mkdir(parents=True)
    Path(candidate["path"]).rename(candidate_path)
    candidate_ref = candidate_path.relative_to(run_root / "a").as_posix()
    native = _save(
        run_root / "a/task-agent-execution/execution.json",
        {
            "schema_version": "task-agent-product-execution.v2",
            "run_id": "one",
            "candidate_ref": candidate_ref,
            "candidate_source_id": "candidate-source",
            "termination": "completed",
        },
    )
    solver = _platform(tmp_path / "solver", run_root)
    judge = _platform(tmp_path / "judge", run_root)
    evaluator = _save(
        tmp_path / "evaluator.json",
        {
            "adoption_adapter_ref": _ref(
                tmp_path / "judge/src/mod_agent/evaluation/strategy_repository_evaluator.py"
            )
        },
    )
    qualification = _save(
        tmp_path / "qualification.json",
        {"qualified": True, "platform_ref": judge, "evaluator_ref": evaluator},
    )
    return _save(
        tmp_path / "dispatch.json",
        {
            "run_ended": True,
            "sdk_authorized": True,
            "authorization_origin": "Explicit controlled test delegation",
            "qualification_ref": qualification,
            "solver_platform_ref": solver,
            "native_execution_ref": native,
            "candidate_ref": candidate_ref,
            "call_id": "final-call",
            "output_root": str(tmp_path / "acceptance"),
            "wall_seconds": 30,
            "export_kwargs": {"task_id": "task-one", "arm": "B", "attempt": 1},
        },
    )


def test_bound_dispatch_preserves_exact_candidate_and_frozen_judge(dispatch):
    from scripts import run_repository_independent_acceptance as acceptance

    value, qualification, judge, root = acceptance.load_dispatch(dispatch)
    assert value["_dispatch_ref"] == dispatch
    assert qualification["qualified"] is True
    assert judge["snapshot_root"] == str(root.parent / "judge")


@pytest.mark.parametrize(
    "failure", ["hash", "authorization", "no_candidate", "candidate", "native", "judge"]
)
def test_invalid_dispatch_stops_before_stage_or_sdk(dispatch, monkeypatch, failure):
    from scripts import run_repository_independent_acceptance as acceptance

    value = acceptance.checked(dispatch)
    if failure == "hash":
        dispatch = {**dispatch, "sha256": "0" * 64}
    else:
        if failure == "authorization":
            value["sdk_authorized"] = False
        elif failure == "no_candidate":
            value["candidate_ref"] = None
        elif failure == "candidate":
            value["candidate_ref"] = "v2/candidate/" + "f" * 64 + ".json"
        elif failure == "native":
            Path(value["native_execution_ref"]["path"]).write_text("{}")
        elif failure == "judge":
            qualification = acceptance.checked(value["qualification_ref"])
            judge = acceptance.checked(qualification["platform_ref"])
            path = (
                Path(judge["snapshot_root"])
                / "src/mod_agent/evaluation/strategy_repository_evaluator.py"
            )
            path.write_text("# changed judge\n")
        dispatch = _save(Path(dispatch["path"]).with_name("invalid-dispatch.json"), value)
    stages = []
    monkeypatch.setattr(acceptance, "run_stage", lambda *args, **kwargs: stages.append(args))
    with pytest.raises((ValueError, KeyError)):
        acceptance.run_acceptance(dispatch, wall_seconds=20)
    assert stages == []
    assert not Path(value["output_root"]).exists()


def test_export_and_judge_share_one_deadline(dispatch, monkeypatch):
    from scripts import run_repository_independent_acceptance as acceptance

    deadlines = []
    clock = iter((100.0, 102.0, 104.0))
    monkeypatch.setattr(acceptance.time, "monotonic", lambda: next(clock))

    def run_stage(args, stage):
        deadlines.append((stage, args.deadline))
        acceptance.time.monotonic()
        return '{"status":"independent_verdict_verified","sdk_runs":1,"model_calls":0}'

    monkeypatch.setattr(acceptance, "run_stage", run_stage)
    assert (
        acceptance.run_acceptance(dispatch, wall_seconds=20)["status"]
        == "independent_verdict_verified"
    )
    assert deadlines == [("export", 120.0), ("judge", 120.0)]


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), float("inf"), 31, True])
def test_invalid_or_enlarged_budget_never_starts_stage(dispatch, monkeypatch, seconds):
    from scripts import run_repository_independent_acceptance as acceptance

    monkeypatch.setattr(acceptance, "run_stage", lambda *_args: pytest.fail("stage started"))
    with pytest.raises(ValueError):
        acceptance.run_acceptance(dispatch, wall_seconds=seconds)


def test_stage_owner_receives_shared_deadline_and_records_timeout(dispatch, monkeypatch):
    from scripts import run_repository_independent_acceptance as acceptance

    value = acceptance.checked(dispatch)
    root = Path(value["output_root"])
    root.mkdir()
    observed = []

    def execute(argv, **kwargs):
        observed.append((argv, kwargs))
        return {"started": True, "timeout": True, "exit_code": None}

    monkeypatch.setattr(
        acceptance, "_stage_runner", lambda _snapshot: SimpleNamespace(execute=execute)
    )
    monkeypatch.setattr(acceptance.time, "monotonic", lambda: 100.0)
    with pytest.raises(acceptance.AcceptanceStageError):
        acceptance.run_stage(SimpleNamespace(dispatch_ref=dispatch, deadline=123.0), "judge")
    assert observed[0][1]["deadline"] == 123.0
    outcome = acceptance.checked(acceptance.ref(root / "stage-outcome-judge.json"))
    assert outcome["effects_unknown"] is True and outcome["sdk_runs"] is None
    assert outcome["status"] == "stage_timeout"
    assert observed[0][0][-1] == "123.0"


def test_evidence_roots_follow_bound_controls_without_promoting_large_parent(dispatch, tmp_path):
    from scripts import run_repository_independent_acceptance as acceptance
    from src.mod_agent.domain.csharp_repository_backend import _snapshot

    value, qualification, _judge, root = acceptance.load_dispatch(dispatch)
    source = tmp_path / "private-controls/source"
    source.mkdir(parents=True)
    (source / "Production.cs").write_text("private control implementation")
    control = _save(
        tmp_path / "private-controls/reports/one/report.json",
        {
            "execution_origin": "executed",
            "profile_ref": qualification["evaluator_ref"],
            "source_root": str(source),
            "source_inputs": _snapshot(source),
            "compilation_report_ref": _save(
                tmp_path / "private-controls/reports/one/compilation.json", {}
            ),
        },
    )
    alias = {**control, "path": Path(control["path"]).as_posix()}
    nested = _save(
        tmp_path / "private-controls/qualification.json", {"controls": {"correct": alias}}
    )
    roots = acceptance.acceptance_evidence_roots(
        value,
        qualification,
        {
            "qualification_ref": nested,
            "production_paths": ["Production.cs"],
            "fixed": [{"path": "Production.cs", "sha256": "0" * 64}],
        },
        {"source_root": str(source)},
        {},
        root,
    )
    assert str(source) in roots
    assert str(Path(control["path"]).parent) in roots
    assert str(tmp_path) not in roots
    assert str(tmp_path / "private-controls") not in roots


@pytest.mark.parametrize("changed_required", [None, "control", "profile", "artifact"])
def test_roots_use_frozen_inputs_and_reject_changed_required_evidence(
    dispatch, tmp_path, changed_required
):
    """Frozen metadata's old controller is not a validator dependency.

    为什么要有它：旧live开发文件可以继续变化，实际验收原件及其必要依赖仍必须保持哈希绑定。
    """
    from scripts import run_repository_independent_acceptance as acceptance
    from src.mod_agent.domain.csharp_repository_backend import _snapshot

    value, qualification, _judge, root = acceptance.load_dispatch(dispatch)
    live = _save(tmp_path / "old-controller.json", {"version": "before freeze"})
    old_snapshot = acceptance.checked(qualification["platform_ref"])
    snapshot = _save(
        Path(qualification["platform_ref"]["path"]).with_name("bound-snapshot.json"),
        {**old_snapshot, "external_refs": [{"role": "bound_input", **live}]},
    )
    # The immutable manifest must remain immediately under its verified root.
    qualification = {**qualification, "platform_ref": snapshot}
    qualification["public_control_result_ref"] = _save(
        tmp_path / "historical-preparation.json", {"configuration_ref": live}
    )
    Path(live["path"]).write_text('{"version":"later development"}')
    source = tmp_path / "private/source"
    source.mkdir(parents=True)
    (source / "Production.cs").write_text("control source")
    artifact = _save(tmp_path / "private/reports/one/Serilog.dll.json", {"binary": "retained"})
    profile = _save(tmp_path / "profile.json", {"profile_version": "csharp_repository_profile_v1"})
    control = _save(
        tmp_path / "private/reports/one/report.json",
        {
            "execution_origin": "executed",
            "profile_ref": profile,
            "source_root": str(source),
            "source_inputs": _snapshot(source),
            "built_artifact_ref": artifact,
            "compilation_report_ref": _save(tmp_path / "private/reports/one/compilation.json", {}),
        },
    )
    controls = _save(
        tmp_path / "private/qualification.json",
        {
            "schema_version": "repository_strategy_qualification_v1",
            "controls": {"correct": control},
        },
    )
    config = {
        "schema_version": "strategy_repository_csharp_evaluator_v1",
        "profile_ref": profile,
        "qualification_ref": controls,
    }
    if changed_required:
        target = {"control": control, "profile": profile, "artifact": artifact}[changed_required]
        Path(target["path"]).write_text('{"changed":true}')
        with pytest.raises(ValueError, match="BOUND_INPUT_CHANGED"):
            acceptance.acceptance_evidence_roots(
                value, qualification, config, {"source_root": str(source)}, {}, root
            )
    else:
        roots = acceptance.acceptance_evidence_roots(
            value, qualification, config, {"source_root": str(source)}, {}, root
        )
        assert str(Path(snapshot["path"]).parent) in roots
        assert str(Path(live["path"])) not in roots
        assert control["path"] in roots and profile["path"] in roots and artifact["path"] in roots


@pytest.mark.parametrize("route", ["dispatch", "delivered_receipt"])
@pytest.mark.parametrize("tampered", [False, True])
def test_delivery_authorization_adds_exact_bound_file_only(dispatch, tmp_path, route, tampered):
    from scripts import run_repository_independent_acceptance as acceptance
    from src.mod_agent.task_agent_v2_state import save_v2_artifact

    value, qualification, _judge, root = acceptance.load_dispatch(dispatch)
    authorization = _save(
        tmp_path / "arm/host-delivery-authorization.json", {"decision": "approve"}
    )
    sibling = _save(tmp_path / "arm/unrelated-private.json", {"not_authorized": True})
    if route == "dispatch":
        value["authorization_ref"] = authorization
    else:
        store = Path(value["native_execution_ref"]["path"]).parents[1]
        delegation = save_v2_artifact(
            store,
            "delivery-delegation",
            {
                "schema": "task-agent-delivery-delegation.v2",
                "origin": "task_delegation_policy",
                "authorization_ref": authorization,
            },
        )
        applied = save_v2_artifact(
            store,
            "delivery-receipt",
            {
                "schema": "task-agent-delivery-receipt.v2",
                "stage": "applied",
                "status": "applied_in_isolation",
                "candidate_ref": value["candidate_ref"],
                "approval": {"origin": "task_delegation_policy", "delegation_ref": delegation},
            },
        )
        built = save_v2_artifact(
            store,
            "delivery-receipt",
            {
                "schema": "task-agent-delivery-receipt.v2",
                "stage": "build",
                "status": "built",
                "candidate_ref": value["candidate_ref"],
                "apply_ref": applied,
            },
        )
        value["export_kwargs"]["delivery_receipt_ref"] = built
    if tampered:
        Path(authorization["path"]).write_text('{"decision":"forged"}')
        with pytest.raises(ValueError, match="BOUND_INPUT_CHANGED"):
            acceptance.acceptance_evidence_roots(value, qualification, {}, {}, {}, root)
    else:
        roots = acceptance.acceptance_evidence_roots(value, qualification, {}, {}, {}, root)
        assert authorization["path"] in roots
        assert str(Path(authorization["path"]).parent) not in roots
        assert sibling["path"] not in roots


@pytest.mark.parametrize("stage,status", [("built", "built"), ("build", "failed")])
def test_delivery_authorization_rejects_nonowner_build_shape(dispatch, stage, status):
    from scripts import run_repository_independent_acceptance as acceptance
    from src.mod_agent.task_agent_v2_state import save_v2_artifact

    value, qualification, _judge, root = acceptance.load_dispatch(dispatch)
    store = Path(value["native_execution_ref"]["path"]).parents[1]
    receipt = save_v2_artifact(
        store,
        "delivery-receipt",
        {
            "schema": "task-agent-delivery-receipt.v2",
            "stage": stage,
            "status": status,
            "candidate_ref": value["candidate_ref"],
        },
    )
    value["export_kwargs"]["delivery_receipt_ref"] = receipt
    with pytest.raises(ValueError, match="DELIVERY_CANDIDATE_CHANGED"):
        acceptance.acceptance_evidence_roots(value, qualification, {}, {}, {}, root)


@pytest.mark.parametrize("outcome", ["passed", "compile_failed", "missing"])
def test_judge_worker_uses_model_production_and_never_seed_answer(
    dispatch, monkeypatch, tmp_path, capsys, outcome
):
    """Exercise materialization and pre-SDK proof with a controlled backend.

    为什么要有它：合法调度不证明候选真的覆盖了私有控制中的生产实现。
    """
    import json
    import time

    missing = outcome == "missing"

    from scripts import run_repository_independent_acceptance as acceptance
    from src.mod_agent import (
        cli,
        platform_execution_snapshot,
        task_agent_execution,
        task_agent_v2_state,
    )
    from src.mod_agent.domain import csharp_repository_backend as backend
    from src.mod_agent.evaluation import strategy_repository_evaluator as evaluator

    value = acceptance.checked(dispatch)
    native = acceptance.checked(value["native_execution_ref"])
    public = tmp_path / "public"
    public.mkdir()
    (public / "Production.cs").write_text("original public implementation")
    worker_ref = _save(
        tmp_path / "worker.json",
        {
            "behavior_evaluator": {
                "factory_name": "make_csharp_repository_evaluator",
                "factory_ref": acceptance.ref(backend.__file__),
                "kwargs": {
                    "profile_ref": {},
                    "expected_fixed_inputs": {"fixed_files": []},
                    "source_root": str(tmp_path / "public"),
                },
            }
        },
    )
    native["worker_binding"] = {"configuration_ref": worker_ref}
    value["native_execution_ref"] = _save(
        Path(value["native_execution_ref"]["path"]).with_name("final.json"), native
    )
    dispatch = _save(tmp_path / "worker-dispatch.json", value)
    value, qualification, _judge, root = acceptance.load_dispatch(dispatch)
    _save(
        root / "selection.json",
        {
            "dispatch_ref": dispatch,
            "solver_platform_ref": value["solver_platform_ref"],
            "judge_platform_ref": qualification["platform_ref"],
        },
    )
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "Production.cs").write_text("private reference answer")
    (seed / "Tests.cs").write_text("private test contract")
    correct = _save(
        tmp_path / "correct.json",
        {"source_root": str(seed), "source_inputs": backend._snapshot(seed)},
    )
    controls = _save(tmp_path / "controls.json", {"controls": {"correct": correct}})
    config = {
        "production_paths": ["Production.cs"],
        "qualification_ref": controls,
        "profile_ref": qualification["evaluator_ref"],
        "fixed_inputs": {},
    }
    (tmp_path / "store").mkdir()
    exported = {
        "native_execution_ref": value["native_execution_ref"],
        "task_id": "task-one",
        "candidate_source_id": "candidate-source",
        "candidate_state": {
            "artifact_store_root": str(tmp_path / "store"),
            "task_contract_ref": "contract",
            "candidate_ref": value["candidate_ref"],
        },
    }
    execution_ref = _save(root / "export/execution.json", exported)
    _save(root / "solver-export.json", {"execution_ref": execution_ref})
    monkeypatch.setattr(acceptance, "run_stage", lambda *_args: "")
    monkeypatch.setattr(
        platform_execution_snapshot,
        "FrozenExecution",
        lambda _ref: SimpleNamespace(activate=lambda: None, verify_files=lambda: None),
    )
    monkeypatch.setattr(evaluator, "_configuration", lambda _ref: config)
    monkeypatch.setattr(evaluator, "validate_repository_strategy_verdict", lambda _value: {})
    monkeypatch.setattr(
        task_agent_execution, "_worker_binding", lambda _ref: native["worker_binding"]
    )
    monkeypatch.setattr(
        task_agent_v2_state,
        "TaskAgentV2State",
        lambda *_args: SimpleNamespace(
            validate_candidate=lambda _ref: {
                "candidate_source_id": "candidate-source",
                "files": ["Production.cs"],
            },
            materialize=lambda _ref: {} if missing else {"Production.cs": "model authored edit"},
        ),
    )
    monkeypatch.setattr(
        backend,
        "CSharpRepositoryProfile",
        lambda _ref: SimpleNamespace(
            data={"allowed_edit_paths": ["Production.cs"]}, verify_fixed_inputs=lambda *_args: None
        ),
    )
    sdk_calls = []

    def build(source, *_args):
        sdk_calls.append(source)
        assert (source / "Production.cs").read_text() == "model authored edit"
        assert (source / "Tests.cs").read_text() == "private test contract"
        return {
            "report_ref": _save(root / "report.json", {"status": "behavior_failed" if outcome == "compile_failed" else "passed",
                "test_execution": {"status": "not_executed" if outcome == "compile_failed" else "executed"}})
        }

    monkeypatch.setattr(
        backend, "CSharpRepositoryBackend", lambda **_kwargs: SimpleNamespace(run_build_test=build)
    )

    def verdict_command(_args):
        assert outcome == "passed", "Compilation failure must not enter the successful-test-only judge"
        verdict = _save(root / "verdict.json", {"task_success": True, "preservation_passed": True})
        print(json.dumps({"verdict_ref": verdict}))
        return 0

    monkeypatch.setattr(cli, "main", verdict_command)
    if outcome == "compile_failed":
        def compile_verdict(**kwargs):
            assert kwargs["dispatch_ref"] == dispatch and kwargs["execution_ref"] == execution_ref
            assert acceptance.checked(kwargs["native_check_receipt_ref"])["report_ref"] == kwargs["evaluator_result_ref"]
            assert acceptance.checked(kwargs["source_proof_ref"])["candidate_source_id"] == "candidate-source"
            return {"task_success": False, "preservation_passed": None,
                "tests_executed": False, "verdict_kind": "compilation_failed"}
        monkeypatch.setattr(acceptance, "compilation_failure_verdict", compile_verdict)
    if missing:
        with pytest.raises(ValueError, match="NATIVE_FIXED_BINARY_BINDING_MISSING"):
            acceptance.run_worker(dispatch, "judge", time.monotonic() + 30)
        assert sdk_calls == []
    else:
        acceptance.run_worker(dispatch, "judge", time.monotonic() + 30)
        result = json.loads(capsys.readouterr().out)
        assert result["execution_ref"] == execution_ref
        assert result["sdk_runs"] == 1 and len(sdk_calls) == 1
        if outcome == "compile_failed":
            assert result["task_success"] is False and result["preservation_passed"] is None
            assert result["tests_executed"] is False
        proof = acceptance.checked(acceptance.ref(root / "pre-sdk-source-proof.json"))
        assert proof["all_production_paths_overwritten"] and proof["private_fixture_unchanged"]
