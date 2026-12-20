"""Retained fixture evidence queried through the normal read-only command."""
import hashlib
import json
from pathlib import Path

import pytest

from scripts import dsh_run_request as bridge
from tests.unit.test_repository_independent_acceptance import (
    compilation_failure as compilation_failure,  # noqa: F401
)
from tests.unit.test_strategy_repository_evaluator import (
    evidence as repository_evidence,  # noqa: F401
)
from tests.unit.test_task_agent_v2_admission import session as session
from tests.unit.test_task_agent_v2_delivery import delivery_case as delivery_case  # noqa: F401
from tests.unit.test_task_agent_v2_state import state as state  # noqa: F401


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, sort_keys=True).encode()
    path.write_bytes(raw)
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


def _fixture(tmp_path, *, status="delivered", native=None):
    workspace = tmp_path / "runs"
    root = workspace / "one"
    native = native or {"schema_version": "task-agent-product-execution.v2", "run_id": "one",
        "status": "candidate_checked", "provider_turns": [], "completed_tool_records": []}
    native["loop_result_ref"] = _save(root / "loop.json", {"call_records": {}})
    native_ref = _save(root / "native" / "execution.json", native)
    terminal = _save(root / "run_result.json", {"run_id": "one", "status": status, "execution_ref": native_ref})
    _save(root / "run_manifest.json", {"run_id": "one", "terminal_record": terminal})
    config = tmp_path / "config.json"
    _save(config, {"arguments": ["--workspace-root", str(workspace)]})
    return config, root


def _query(config, capsys, run_id="one"):
    assert bridge.main(["--execution-config", str(config), "--inspect-run", run_id,
        "--view", "evidence", "--format", "json"]) == 0
    return json.loads(capsys.readouterr().out)


@pytest.fixture
def independent_evidence(repository_evidence, tmp_path):  # noqa: F811
    """Retained controlled transport originals, never a real SDK/model dispatch.

    为什么要有它：查询应验证真实格式的控制与执行原件，不能靠直接注入verified事实绕过读取链。
    """
    from src.mod_agent.domain.full_project_compilation import _ref
    from src.mod_agent.evaluation import strategy_repository_evaluator as owner
    from src.mod_agent.task_agent_execution import _worker_binding
    from src.mod_agent.task_agent_v2_state import TaskAgentV2State, save_v2_artifact
    from tests.unit.test_task_agent_v2_state import edit

    kwargs, source = repository_evidence
    evaluator = owner.qualify_repository_strategy_evaluator(**kwargs)
    config, root = _fixture(tmp_path, status="awaiting_delivery")
    store = root / "a"
    authority = save_v2_artifact(store, "authority", {"schema": "task-agent-authority.v2", "scope": "file",
        "operation": "modify_existing", "allowed_edit_paths": ["Library/Arithmetic.cs"],
        "read_roots": {"target": str(source)}})
    task = TaskAgentV2State.create(store, "task", source, {}, ["Library/Arithmetic.cs"], authority)
    candidate = edit(task, "Library/Arithmetic.cs", "=> value;", "=> value * 2;")
    profile = owner.backend.CSharpRepositoryProfile(kwargs["profile_ref"])
    worker = _save(root / "worker.json", {"behavior_evaluator": {
        "factory_ref": _ref(owner.backend.__file__), "factory_name": "make_csharp_repository_evaluator",
        "kwargs": {"profile_ref": kwargs["profile_ref"], "expected_fixed_inputs": profile.bind(source)}}})
    native = _save(root / "native" / "execution.json", {"schema_version": "task-agent-product-execution.v2",
        "run_id": "one", "worker_binding": _worker_binding(worker),
        "candidate_source_id": candidate["candidate_source_id"], "candidate_ref": candidate["candidate_ref"],
        "provider_turns": [], "completed_tool_records": [], "loop_result_ref": _save(root / "loop.json", {})})
    export = _save(root / "export.json", {"task_id": "task", "candidate_source_id": candidate["candidate_source_id"],
        "native_execution_ref": native, "candidate_state": {"artifact_store_root": str(store),
            "task_contract_ref": task.contract_ref, "candidate_ref": candidate["candidate_ref"]}})
    verdict = owner.generate_repository_strategy_verdict(evaluator_ref=evaluator, execution_ref=export,
        evidence_bundle_ref=kwargs["controls"]["correct"], output_path=root / "verdict.json")
    terminal = _save(root / "run_result.json", {"run_id": "one", "status": "awaiting_delivery",
        "execution_ref": native, "native_execution_ref": native, "candidate_source_id": candidate["candidate_source_id"],
        "independent_verdict_ref": verdict, "selected_judge_ref": evaluator})
    _save(root / "run_manifest.json", {"run_id": "one", "terminal_record": terminal})
    return config, root, kwargs, verdict


@pytest.mark.parametrize("shape", ["terminal", "boundary", "frozen_owner"])
def test_normal_query_verifies_independent_originals_without_dispatch(independent_evidence, tmp_path, capsys, shape):
    from src.mod_agent.evaluation import strategy_repository_evaluator as owner
    config, root, kwargs, verdict = independent_evidence
    if shape == "frozen_owner":
        value = json.loads((root / "verdict.json").read_bytes())
        evaluator = json.loads(Path(value["evaluator_ref"]["path"]).read_bytes())
        retained = root / "frozen-platform" / "original-owner.py"
        retained.parent.mkdir()
        retained.write_bytes(Path(owner.__file__).read_bytes())
        evaluator["adoption_adapter_ref"] = {"path": str(retained), "sha256": hashlib.sha256(retained.read_bytes()).hexdigest()}
        value["evaluator_ref"] = _save(root / "selected-evaluator.json", evaluator)
        terminal = json.loads((root / "run_result.json").read_bytes())
        terminal["independent_verdict_ref"] = _save(root / "verdict.json", value)
        terminal["selected_judge_ref"] = value["evaluator_ref"]
        terminal_ref = _save(root / "run_result.json", terminal)
        _save(root / "run_manifest.json", {"run_id": "one", "terminal_record": terminal_ref})
    if shape == "boundary":
        terminal = json.loads((root / "run_result.json").read_bytes())
        binding = {key: terminal.pop(key) for key in (
            "independent_verdict_ref", "selected_judge_ref", "native_execution_ref", "candidate_source_id")}
        boundary = _save(root / "outcome-boundary.json", {"schema": "run_outcome_boundary_v1",
            "run_id": "one", "result": binding})
        terminal_ref = _save(root / "run_result.json", terminal)
        _save(root / "run_manifest.json", {"run_id": "one", "terminal_record": terminal_ref,
            "outcome_boundaries": [boundary]})
    before = {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert bridge.main(["--execution-config", str(config), "--inspect-run", "one", "--view", "evidence",
        "--evidence-root", str(tmp_path), "--evidence-root", str(Path(owner.__file__))]) == 0
    report = json.loads(capsys.readouterr().out)
    acceptances = report["outcome"]["result"]["independent_acceptance"]
    assert len(acceptances) == 1
    assert acceptances[0]["verification_status"] == "verified_independent_acceptance"
    assert acceptances[0]["tests_executed"] is True
    assert acceptances[0]["independent_acceptance_passed"] is True
    assert report["query_effects"] == {"model_calls": 0, "builds": 0, "tests": 0, "recoveries": 0, "writes": 0}
    assert before == {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_explicit_evidence_file_grants_no_sibling_access(tmp_path):
    from src.observability.dashboard.services.run_evidence import EvidenceReader

    run = tmp_path / "run"
    run.mkdir()
    granted = _save(tmp_path / "proofs" / "granted.json", {"selected": True})
    sibling = _save(tmp_path / "proofs" / "sibling.json", {"private": "UNSELECTED_SIBLING_SENTINEL"})
    reader = EvidenceReader(run, [granted["path"]])
    value, row = reader.reference(granted, run / "run_manifest.json")
    assert value == {"selected": True} and row["status"] == "verified"
    value, row = reader.reference(sibling, run / "run_manifest.json")
    assert value is None and row["status"] == "forbidden"
    assert "UNSELECTED_SIBLING_SENTINEL" not in json.dumps(list(reader.records.values()))


@pytest.mark.parametrize("mutation", [None, "source", "native", "judge", "missing", "restricted_root"])
def test_shared_query_verifies_compile_failure_without_claiming_tests_or_preservation(
        compilation_failure, tmp_path, capsys, mutation):  # noqa: F811
    from scripts import run_repository_independent_acceptance as acceptance
    references, owner = compilation_failure
    verdict = acceptance.compilation_failure_verdict(**references, owner=owner)
    export = acceptance.checked(verdict["execution_ref"])
    native_ref = export["native_execution_ref"]
    run = Path(native_ref["path"]).parents[2]
    if mutation == "source":
        verdict["candidate_source_id"] = "different-source"
    if mutation == "missing":
        Path(verdict["native_check_receipt_ref"]["path"]).unlink()
    selected = verdict["evaluator_ref"] if mutation != "judge" else {"path": "other", "sha256": "0" * 64}
    terminal = _save(run / "run_result.json", {"run_id": "one", "status": "blocked",
        "native_execution_ref": native_ref, "execution_ref": native_ref,
        "candidate_source_id": export["candidate_source_id"], "selected_judge_ref": selected,
        "independent_verdict_ref": _save(run / "completed-failure.json", verdict)})
    if mutation == "native":
        native = acceptance.checked(native_ref)
        native_ref = _save(run / "other-native.json", {**native, "run_id": "other"})
        terminal = _save(run / "different-terminal.json", {"run_id": "one", "status": "blocked",
            "execution_ref": native_ref, "independent_verdict_ref": acceptance.ref(run / "completed-failure.json")})
    _save(run / "run_manifest.json", {"run_id": "one", "terminal_record": terminal})
    config = _save(tmp_path / "query-config.json", {"arguments": ["--workspace-root", str(run.parent)]})
    args = ["--execution-config", config["path"], "--inspect-run", "one", "--view", "evidence"]
    if mutation != "restricted_root":
        args += ["--evidence-root", str(tmp_path), "--evidence-root", str(Path(owner.__file__))]
    assert bridge.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    accepted = result["outcome"]["result"]["independent_acceptance"]
    if mutation is None:
        assert len(accepted) == 1
        assert accepted[0]["verification_status"] == "verified_independent_acceptance"
        assert accepted[0]["independent_acceptance_passed"] is False
        assert accepted[0]["tests_executed"] is False
        assert accepted[0]["preservation_suite_passed"] is None
        assert accepted[0]["acceptance_failure_kind"] == "compilation_failed"
    else:
        assert accepted == []
    assert result["outcome"]["result"]["confirmed_correct_deliveries"] == 0
    assert result["query_effects"] == {"model_calls": 0, "builds": 0, "tests": 0, "recoveries": 0, "writes": 0}


@pytest.mark.parametrize("checkpoint_native", ["same", "different", "missing_checkpoint"])
def test_direct_receipt_context_requires_bound_checkpoint_native(tmp_path, capsys, checkpoint_native):
    from src.mod_agent.task_agent_v2_state import save_v2_artifact

    config, root = _fixture(tmp_path)
    native_ref = json.loads((root / "run_result.json").read_bytes())["execution_ref"]
    checkpoint_execution = native_ref
    if checkpoint_native == "different":
        checkpoint_execution = _save(root / "other-native.json", {"schema_version": "task-agent-product-execution.v2",
            "run_id": "different-run"})
    store = root / "a"
    checkpoint_ref = save_v2_artifact(store, "delivery-checkpoint", {"schema": "task-agent-delivery-checkpoint.v2",
        "handoff": {"execution_ref": checkpoint_execution}})
    if checkpoint_native == "missing_checkpoint":
        checkpoint_ref = "v2/delivery-checkpoint/" + "f" * 64 + ".json"
    receipt_ref = save_v2_artifact(store, "delivery-receipt", {"schema": "task-agent-delivery-receipt.v2",
        "status": "built", "whole_task_delivered": True, "checkpoint_ref": checkpoint_ref})
    context = str(store / receipt_ref)
    assert bridge.main(["--execution-config", str(config), "--inspect-run", "one", "--view", "evidence",
        "--evidence-context", context]) == 0
    report = json.loads(capsys.readouterr().out)
    # The intentionally incomplete receipt can establish relation, never actual delivery.
    # 为什么要有它：身份关联只决定是否交给owner检查，缺少交付原件仍须保持未确认。
    assert report["outcome"]["result"]["confirmed_correct_deliveries"] == 0
    unrelated = any(row["status"] == "unrelated_context" and row.get("context") == context
        for row in report["issues"])
    if checkpoint_native == "same":
        assert not unrelated
        assert any(row["status"] == "unconfirmed_delivery" for row in report["issues"])
    else:
        assert unrelated


@pytest.mark.parametrize("mutation", ["candidate", "native", "judge", "unexecuted", "tampered", "restricted_root"])
def test_independent_acceptance_requires_originals_and_exact_selected_binding(
        independent_evidence, tmp_path, capsys, mutation):
    from src.mod_agent.evaluation import strategy_repository_evaluator as owner
    config, root, kwargs, verdict_ref = independent_evidence
    verdict = json.loads((root / "verdict.json").read_bytes())
    terminal = json.loads((root / "run_result.json").read_bytes())
    if mutation == "candidate":
        verdict["candidate_source_id"] = "different-source"
    elif mutation == "native":
        export = json.loads((root / "export.json").read_bytes())
        other = json.loads(Path(export["native_execution_ref"]["path"]).read_bytes())
        other["run_id"] = "different-run"
        export["native_execution_ref"] = _save(root / "other-native.json", other)
        verdict["execution_ref"] = _save(root / "export.json", export)
    elif mutation == "judge":
        evaluator = json.loads(Path(verdict["evaluator_ref"]["path"]).read_bytes())
        terminal["selected_judge_ref"] = _save(root / "other-judge.json", evaluator)
    elif mutation == "unexecuted":
        report_path = Path(verdict["evaluator_result_ref"]["path"])
        report = json.loads(report_path.read_bytes())
        report["execution_origin"] = "incomplete"
        verdict["evaluator_result_ref"] = _save(root / "unexecuted" / "report.json", report)
    elif mutation == "tampered":
        Path(kwargs["controls"]["correct"]["path"]).write_text("{}", encoding="utf-8")
    terminal["independent_verdict_ref"] = _save(root / "verdict.json", verdict)
    terminal_ref = _save(root / "run_result.json", terminal)
    _save(root / "run_manifest.json", {"run_id": "one", "terminal_record": terminal_ref})
    args = ["--execution-config", str(config), "--inspect-run", "one", "--view", "evidence"]
    if mutation != "restricted_root":
        args += ["--evidence-root", str(tmp_path), "--evidence-root", str(Path(owner.__file__))]
    assert bridge.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert not report["outcome"]["result"]["independent_acceptance"]
    assert report["outcome"]["result"]["confirmed_correct_deliveries"] == 0
    assert any(row["status"] == "unconfirmed_independent_acceptance" for row in report["issues"])


@pytest.mark.parametrize("action", ["read", "file_sibling", "credential", "write", "process", "network"])
def test_independent_validator_guard_denies_unselected_reads_and_effects(tmp_path, action):
    """Guard only a trusted read-only verifier; these are controlled probes.

    为什么要有它：验收器复用不得把查询变成更宽文件读取、写入或执行入口。
    """
    import subprocess
    import sys
    from pathlib import Path

    selected = tmp_path / "selected"
    selected.mkdir()
    (selected / ".env").write_text("SECRET_GUARD_SENTINEL", encoding="utf-8")
    outside = tmp_path / "unselected.py"
    outside.write_text("PRIVATE_GUARD_SENTINEL", encoding="utf-8")
    granted = selected / "granted.json"
    granted.write_text("{}", encoding="utf-8")
    sibling = selected / "unselected.py"
    sibling.write_text("PRIVATE_GUARD_SENTINEL", encoding="utf-8")
    actions = {
        "read": f"Path({str(outside)!r}).read_text()",
        "file_sibling": f"Path({str(sibling)!r}).read_text()",
        "credential": f"Path({str(selected / '.env')!r}).read_text()",
        "write": f"Path({str(selected / 'created.txt')!r}).write_text('unexpected')",
        "process": "subprocess.run([sys.executable,'-c',''])",
        "network": "socket.socket()",
    }
    code_root = Path(__file__).resolve().parents[2]
    granted_root = granted if action == "file_sibling" else selected
    program = ("import sys,subprocess,socket;from pathlib import Path;"
        f"sys.path.insert(0,{str(code_root)!r});"
        "from src.observability.dashboard.services.run_evidence import _restrict_independent_verification_reads;"
        f"_restrict_independent_verification_reads([{str(granted_root)!r}]);\n"
        "try:\n " + actions[action] + "\nexcept PermissionError as e:\n print(str(e))\n")
    completed = subprocess.run([sys.executable, "-I", "-B", "-c", program],
        capture_output=True, text=True, timeout=10, check=False)
    assert completed.returncode == 0, completed.stderr
    assert "INDEPENDENT_EVIDENCE_" in completed.stdout
    assert "SENTINEL" not in completed.stdout
    assert not (selected / "created.txt").exists()


def test_normal_query_confirms_same_candidate_acceptance_and_actual_delivery(delivery_case, short_workspace, monkeypatch, capsys):
    import shutil

    from src.mod_agent.domain.full_project_compilation import _ref
    from src.mod_agent.evaluation import strategy_repository_evaluator as owner
    from src.mod_agent.model_qualification import read_bound_json
    from src.mod_agent.task_agent_v2_delivery import apply_v2_delivery, build_v2_delivery
    from src.mod_agent.task_agent_v2_state import TaskAgentV2State, load_v2_artifact
    from tests.unit.test_csharp_repository_backend import _backend, _fake_execution
    from tests.unit.test_task_agent_v2_delivery import approve

    store, checkpoint_ref, _, prepared = delivery_case
    applied = apply_v2_delivery(artifact_store_root=store,
        displayed_binding=prepared["displayed_binding"], human_semantic_decision=approve(prepared))
    built = build_v2_delivery(artifact_store_root=store, apply_ref=applied["receipt_ref"],
        operation_id="query-complete-delivery", allow_build=True)
    assert built["status"] == "built"
    checkpoint = load_v2_artifact(store, checkpoint_ref)
    native_ref = checkpoint["handoff"]["execution_ref"]
    native = read_bound_json(native_ref)
    task = TaskAgentV2State(store, checkpoint["handoff"]["task_contract_ref"])
    materialized = task.materialize(checkpoint["handoff"]["candidate_ref"])
    worker = read_bound_json(native["worker_binding"]["configuration_ref"])
    profile = owner.backend.CSharpRepositoryProfile(worker["behavior_evaluator"]["kwargs"]["profile_ref"])
    source = Path(checkpoint["source_root"])
    controls = {}
    controlled_build = owner.backend.nuget._run_nuget_isolated_build
    for role in ("correct", "equivalent", "wrong"):
        copied = short_workspace / ("independent-" + role)
        shutil.copytree(source, copied)
        for name, text in materialized.items():
            (copied / name).write_bytes(text.encode("utf-8"))
        code = copied / "Library/Arithmetic.cs"
        if role != "correct":
            expression = "value + value" if role == "equivalent" else "value"
            code.write_bytes(code.read_bytes().replace(b"value * Factor.Multiplier", expression.encode("utf-8")))
        _fake_execution(monkeypatch, tests=[
            {"name": "target", "passed": role != "wrong", "expected": 6, "actual": 4 if role == "wrong" else 6},
            {"name": "preserve", "passed": True, "expected": 0, "actual": 0}], test_exit=1 if role == "wrong" else 0)
        monkeypatch.setattr(owner.backend.nuget, "_run_nuget_isolated_build", controlled_build)
        controls[role] = _backend(short_workspace, profile, copied).run_build_test(
            copied, "controlled", "controlled_fixture")["report_ref"]
    production = [row["path"] for row in owner.backend._snapshot(source) if not row["path"].startswith("tests/")]
    evaluator = owner.qualify_repository_strategy_evaluator(profile_ref=profile.reference, controls=controls,
        production_paths=production, target_test_ids=["target"], preservation_test_ids=["preserve"],
        output_root=short_workspace / "independent-qualification")
    root = store.parent
    export = _save(root / "independent-export.json", {"task_id": "delivery-query", "candidate_source_id": built["candidate_source_id"],
        "native_execution_ref": native_ref, "candidate_state": {"artifact_store_root": str(store),
            "task_contract_ref": task.contract_ref, "candidate_ref": checkpoint["handoff"]["candidate_ref"]}})
    verdict = owner.generate_repository_strategy_verdict(evaluator_ref=evaluator, execution_ref=export,
        evidence_bundle_ref=controls["correct"], output_path=root / "independent-verdict.json")
    boundary = _save(root / "independent-boundary.json", {"schema": "run_outcome_boundary_v1",
        "run_id": native["run_id"], "result": {"native_execution_ref": native_ref, "candidate_source_id": built["candidate_source_id"],
            "independent_verdict_ref": verdict, "selected_judge_ref": evaluator,
            "receipt_ref": _ref(store / built["receipt_ref"])}})
    manifest = json.loads((root / "run_manifest.json").read_bytes())
    _save(root / "run_manifest.json", {**manifest, "outcome_boundaries": [*manifest.get("outcome_boundaries", []), boundary]})
    config = short_workspace / "query.json"
    _save(config, {"arguments": ["--workspace-root", str(root.parent)]})
    before = {str(p): _ref(p)["sha256"] for p in short_workspace.rglob("*") if p.is_file()}
    assert bridge.main(["--execution-config", str(config), "--inspect-run", native["run_id"], "--view", "evidence",
        "--evidence-root", str(short_workspace), "--evidence-root", str(Path(owner.__file__))]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["outcome"]["result"]["correct_delivery"] is True, {
        "outcome": report["outcome"]["result"], "issues": report["issues"]}
    assert report["outcome"]["result"]["confirmed_correct_deliveries"] == 1
    assert before == {str(p): _ref(p)["sha256"] for p in short_workspace.rglob("*") if p.is_file()}


def test_normal_delivery_readonly_and_no_dispatch(tmp_path, capsys, monkeypatch):
    config, root = _fixture(tmp_path)
    before = {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    monkeypatch.setattr(bridge.cli, "main", lambda *a: pytest.fail("execution attempted"))
    monkeypatch.setattr(bridge, "advance_task", lambda **k: pytest.fail("recovery attempted"))
    report = _query(config, capsys)
    assert report["terminal"]["status"] == "delivered"
    assert report["query_effects"] == {"model_calls": 0, "builds": 0, "tests": 0, "recoveries": 0, "writes": 0}
    assert len(report["executions"]) == 1
    assert before == {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("kind", ["missing", "tampered", "outside", "oversize"])
def test_untrustworthy_references_never_claim_complete(tmp_path, capsys, kind):
    config, root = _fixture(tmp_path)
    path = root / "detail.json"
    ref = _save(path, {"private_payload": "never deliver this as verified"})
    if kind == "missing":
        ref["path"] = str(root / "absent.json")
    elif kind == "tampered":
        path.write_text("{}", encoding="utf-8")
    elif kind == "outside":
        ref = _save(tmp_path / "outside.json", {"marker": "FORBIDDEN CONTENT"})
    else:
        path.write_bytes(b" " * (8 * 1024 * 1024 + 1))
        ref["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = json.loads((root / "run_manifest.json").read_text())
    _save(root / "run_manifest.json", {**manifest, "detail_ref": ref})
    report = _query(config, capsys)
    assert report["complete"] is False
    statuses = {row["status"] for row in report["issues"]}
    assert {"missing": "missing", "tampered": "hash_mismatch", "outside": "forbidden", "oversize": "truncated"}[kind] in statuses
    assert "FORBIDDEN CONTENT" not in json.dumps(report)
    if kind == "oversize":
        assert "truncated" in statuses
    if kind == "outside":
        assert "forbidden" in statuses


@pytest.mark.parametrize("record", ["terminal", "response"])
@pytest.mark.parametrize("value", [[], None, "not a record"])
def test_non_object_json_record_never_claims_complete(tmp_path, capsys, record, value):
    config, root = _fixture(tmp_path)
    if record == "terminal":
        ref = _save(root / "run_result.json", value)
        _save(root / "run_manifest.json", {"run_id": "one", "terminal_record": ref})
    else:
        response = _save(root / "response.json", value)
        native = {"schema_version": "task-agent-product-execution.v2", "run_id": "one",
            "provider_turns": [{"turn": 1, "reservation_id": "r-1",
                "request_ref": _save(root / "request.json", {"task": "investigate"}),
                "response_ref": response}],
            "completed_tool_records": [], "loop_result_ref": _save(root / "loop.json", {"call_records": {}})}
        native_ref = _save(root / "native" / "execution.json", native)
        terminal = _save(root / "run_result.json", {"run_id": "one", "status": "unknown", "execution_ref": native_ref})
        _save(root / "run_manifest.json", {"run_id": "one", "terminal_record": terminal})
    report = _query(config, capsys)
    assert report["complete"] is False
    assert report["status"] == "partial"
    assert any(row["status"] == "unreadable" and "JSON object" in row.get("reason", "")
        for row in report["issues"])
    if record == "response":
        assert not report["executions"][0]["turns"][0]["response_observed"]


def test_duplicate_business_id_is_ambiguous_and_bound_config_conflicts(tmp_path, capsys):
    config, root = _fixture(tmp_path)
    _save(root.parent / "copy" / "run_manifest.json", {"run_id": "one"})
    report = _query(config, capsys)
    assert report["status"] == "ambiguous" and not report["complete"]
    _save(config, {"arguments": ["--workspace-root", str(root.parent), "--run-id", "other"]})
    assert bridge.main(["--execution-config", str(config), "--inspect-run", "one", "--view", "evidence"]) == 2
    assert "IDENTITY_CONFLICT" in json.loads(capsys.readouterr().out)["reason"]


def test_distinct_request_reservations_count_but_native_copies_do_not(tmp_path, capsys):
    config, root = _fixture(tmp_path)
    turns = []
    for number in (1, 2):
        turns.append({"turn": number, "reservation_id": f"reserve-{number}",
            "request_ref": _save(root / f"request-{number}.json", {"same": "input"}),
            "response_ref": _save(root / f"response-{number}.json", {"usage": {"input_tokens": 10, "output_tokens": 2, "cached_input_tokens": 3}})})
    native = {"schema_version": "task-agent-product-execution.v2", "run_id": "one",
        "provider_turns": turns, "completed_tool_records": [], "loop_result_ref": _save(root / "loop.json", {"call_records": {}})}
    ref = _save(root / "native" / "execution.json", native)
    copy = _save(root / "snapshot" / "execution.json", native)
    terminal = _save(root / "run_result.json", {"run_id": "one", "status": "unknown", "execution_ref": ref, "snapshot_ref": copy})
    _save(root / "run_manifest.json", {"run_id": "one", "terminal_record": terminal})
    report = _query(config, capsys)
    assert len(report["executions"]) == 2
    assert report["cost"]["requests"] == 2
    assert report["cost"]["input_tokens"]["known_sum"] == 20
    assert report["cost"]["cached_input_tokens"]["known_sum"] == 6
    assert not report["cost"]["whole_task_cost_complete"]


def test_relative_source_identity_is_not_a_guessed_record_path(tmp_path, capsys):
    config, root = _fixture(tmp_path)
    _save(root / "run_manifest.json", {"run_id": "one", "source_inputs": [{"path": "src/Real.cs", "sha256": "a" * 64}]})
    report = _query(config, capsys)
    assert any(link["status"] == "identity_only" and link["target"] == "src/Real.cs" for link in report["links"])
    assert not any(row["path"].endswith("Real.cs") for row in report["records"])


def test_postcheck_unknown_preserves_fact_without_becoming_delivery(tmp_path, capsys):
    config, root = _fixture(tmp_path, status="unknown")
    fact = _save(root / "checks" / "test-fact.json", {"schema": "csharp_repository_stage_fact_v1", "stage": "test_execution",
        "context": {"candidate_ref": "candidate-A", "candidate_source_id": "source-A"}, "execution": {"exit_code": 1}})
    _save(root / "checks" / "integrity-error.json", {"schema": "csharp_repository_integrity_v1", "status": "unknown", "stage_receipts": [fact]})
    report = _query(config, capsys)
    assert report["terminal"]["status"] == "unknown"
    assert any(row["stage"] == "test_execution" and row["execution"]["exit_code"] == 1 for row in report["stage_facts"])
    assert all(row["claim"] == "recorded_execution_fact_not_acceptance" for row in report["stage_facts"])


def test_separate_diagnostic_and_checkpoint_not_merged_as_model_turns(tmp_path, capsys):
    config, root = _fixture(tmp_path, status="unknown")
    checkpoint = _save(root / "session-checkpoints" / "checkpoint.json", {"schema": "task-agent-checkpoint.v2"})
    _save(root / "diagnostic" / "execution.json", {"schema_version": "task-agent-product-execution.v2", "run_id": "diagnostic_other",
        "provider_turns": [], "resumed_from_checkpoint_ref": checkpoint})
    report = _query(config, capsys)
    assert len(report["executions"]) == 1
    assert any(row["kind"] == "separate_run_not_merged" and row["run_id"] == "diagnostic_other" for row in report["lineage"])
    assert any(row.get("claim") == "checkpoint_presence_does_not_prove_resume" for row in report["lineage"])


def test_product_tool_catalog_exposes_only_scoped_public_feedback(session):
    names = {action.definition.name for action in session.actions()}
    assert "check_feedback_read" in names
    assert not names & {"query_run_evidence", "inspect_evidence", "read_record", "inspect_run"}


def test_explicit_result_resume_reference_is_verified_not_new_success(tmp_path, capsys):
    config, root = _fixture(tmp_path, status="unknown")
    checkpoint = _save(root / "session-checkpoints" / "checkpoint.json", {"schema": "task-agent-checkpoint.v2"})
    result = json.loads((root / "run_result.json").read_text())
    terminal = _save(root / "run_result.json", {**result, "resumed_from_checkpoint_ref": checkpoint})
    _save(root / "run_manifest.json", {"run_id": "one", "terminal_record": terminal})
    report = _query(config, capsys)
    recorded = next(row for row in report["lineage"] if row["kind"] == "resumed_from_checkpoint_ref")
    assert recorded["status"] == "reference_verified"
    assert recorded["claim"] == "explicit_recorded_lineage_not_new_execution_or_success"
    assert report["terminal"]["status"] == "unknown" and report["cost"]["requests"] == 0


def test_duplicate_response_alias_is_ambiguous_not_guessed_turn(tmp_path, capsys):
    config, root = _fixture(tmp_path)
    call = {"call_id": "call-1", "name": "plan_update", "arguments": {"plan": {}}}
    response = {"tool_calls": [call]}
    turns = [{"turn": number, "reservation_id": f"r-{number}",
        "request_ref": _save(root / f"request-{number}.json", {"input": "same"}),
        "response_ref": _save(root / f"response-{number}.json", response)} for number in (1, 2)]
    native = {"schema_version": "task-agent-product-execution.v2", "run_id": "one", "provider_turns": turns,
        "loop_result_ref": _save(root / "loop.json", {"call_records": {}}),
        "completed_tool_records": [{**call, "response_ref": _save(root / "origin-response.json", response)}]}
    native_ref = _save(root / "native" / "execution.json", native)
    terminal = _save(root / "run_result.json", {"run_id": "one", "status": "unknown", "execution_ref": native_ref})
    _save(root / "run_manifest.json", {"run_id": "one", "terminal_record": terminal})
    report = _query(config, capsys)
    assert report["executions"][0]["actions"][0]["turn"] is None
    assert any(row["status"] == "ambiguous" and row.get("call_id") == "call-1" for row in report["issues"])


def test_context_roots_do_not_expand_business_run_discovery(tmp_path, capsys):
    config, root = _fixture(tmp_path)
    extra = tmp_path / "external"
    _save(extra / "duplicate" / "run_manifest.json", {"run_id": "one"})
    context = _save(extra / "context.json", {"run_id": "one", "model_calls": 0})
    assert bridge.main(["--execution-config", str(config), "--inspect-run", "one", "--view", "evidence",
        "--evidence-root", str(extra), "--evidence-context", context["path"]]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] != "ambiguous"
    assert any(row.get("sha256") == context["sha256"] for row in report["records"])
    assert not any("duplicate" in row.get("path", "") for row in report["records"])


def test_context_native_pointer_cannot_be_overridden_by_run_id_label(tmp_path, capsys):
    config, root = _fixture(tmp_path)
    other = _save(root / "other-native.json", {"schema_version": "task-agent-product-execution.v2", "run_id": "other"})
    context = _save(root / "wrong-context.json", {"run_id": "one", "native_execution_ref": other,
        "independent_acceptance_passed": True})
    assert bridge.main(["--execution-config", str(config), "--inspect-run", "one", "--view", "evidence",
        "--evidence-context", context["path"]]) == 0
    report = json.loads(capsys.readouterr().out)
    assert any(issue["status"] == "unrelated_context" for issue in report["issues"])
    assert report["linked_executions"] == []
    assert report["outcome"]["result"]["confirmed_correct_deliveries"] == 0


def test_context_does_not_authorize_its_directory_or_hidden_references(tmp_path, capsys):
    config, root = _fixture(tmp_path)
    extra = tmp_path / "external"
    private = _save(extra / "private.json", {"hidden_answer": "DO_NOT_READ"})
    context = _save(extra / "context.json", {"run_id": "one", "private_result_ref": private})
    args = ["--execution-config", str(config), "--inspect-run", "one", "--view", "evidence",
        "--evidence-context", context["path"]]
    assert bridge.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert any(row["status"] == "forbidden" for row in report["issues"])
    assert bridge.main([*args, "--evidence-root", str(extra)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert not any(row.get("path") == private["path"] for row in report["records"])
    assert "DO_NOT_READ" not in json.dumps(report)


def test_unrelated_context_and_derived_summary_are_not_adopted(tmp_path, capsys):
    config, root = _fixture(tmp_path)
    unrelated = _save(root / "unrelated.json", {"run_id": "other", "delivered": True})
    derived = _save(root / "run-outcomes" / "old.json", {"schema_version": "run_outcome_summary_v1",
        "run_id": "one", "native_execution_ref": {"path": "C:/forbidden/old.json", "sha256": "a" * 64}})
    manifest = json.loads((root / "run_manifest.json").read_text())
    _save(root / "run_manifest.json", {**manifest, "outcome_summary_ref": derived})
    assert bridge.main(["--execution-config", str(config), "--inspect-run", "one", "--view", "evidence",
        "--evidence-context", unrelated["path"]]) == 0
    report = json.loads(capsys.readouterr().out)
    assert any(row["status"] == "unrelated_context" for row in report["issues"])
    assert not any(row.get("path") == derived["path"] for row in report["records"])
    assert not any("C:/forbidden" in str(row) for row in report["issues"])


@pytest.mark.parametrize("other_args", [[], ["--new-task"], ["--inspect-run", "one"]])
def test_context_flags_require_evidence_view_without_actions(tmp_path, capsys, other_args):
    config, root = _fixture(tmp_path)
    assert bridge.main(["--execution-config", str(config), "--evidence-context", str(root / "run_result.json"),
        *other_args]) == 2
    assert "INSPECTION" in json.loads(capsys.readouterr().out)["reason"]


@pytest.mark.parametrize("mismatch", [None, "candidate", "provider"])
def test_initial_feedback_requires_launch_candidate_and_actual_provider_match(tmp_path, capsys, mismatch):
    config, root = _fixture(tmp_path, status="unknown")
    parent = tmp_path / "parent"
    candidate = {"schema": "task-agent-candidate.v2", "candidate_source_id": "code-A"}
    raw = json.dumps(candidate, sort_keys=True).encode()
    candidate_ref = "v2/candidate/" + hashlib.sha256(raw).hexdigest() + ".json"
    _save(parent / "a" / candidate_ref, candidate)
    previous = _save(parent / "a" / "task-agent-execution" / "execution.json",
        {"schema_version": "task-agent-product-execution.v2", "run_id": "parent", "candidate_ref": candidate_ref,
         "provider_turns": [], "completed_tool_records": [], "loop_result_ref": _save(parent / "loop.json", {})})
    public = {"verification_summary": {"checks": 1, "failed_checks": 1},
        "observations": [{"check_id": "opaque", "expected": "Passed", "observed": {"actual": "Failed"}}]}
    feedback = _save(parent / "public.json", public)
    payload = {"public_check": {"summary": public["verification_summary"], "observations": public["observations"]}}
    content = {"task_requirements": {"original_request": "Investigate\n" + json.dumps(payload)}}
    provider = {"messages": [{"role": "user", "content": json.dumps(content)}]}
    if mismatch == "provider":
        provider = {"messages": [{"role": "user", "content": "public_check Failed"}]}
    turn = {"turn": 1, "reservation_id": "new-call", "request_ref": _save(root / "request.json", content),
        "provider_request_ref": _save(root / "http.json", provider),
        "provider_request_capture_boundary": "loopback_httpx_request_event",
        "response_ref": _save(root / "response.json", {"usage": {"input_tokens": 10, "output_tokens": 2}})}
    native = _save(root / "native" / "execution.json", {"schema_version": "task-agent-product-execution.v2",
        "run_id": "one", "provider_turns": [turn], "completed_tool_records": [], "loop_result_ref": _save(root / "loop.json", {})})
    terminal = _save(root / "run_result.json", {"run_id": "one", "status": "unknown", "execution_ref": native})
    _save(root / "run_manifest.json", {"run_id": "one", "terminal_record": terminal})
    launch = _save(root / "launch.json", {"run_id": "one", "new_task": True, "original_task_resumed": False,
        "original_native_ref": previous, "starting_candidate_ref": candidate_ref,
        "starting_candidate_source_id": "wrong" if mismatch == "candidate" else "code-A", "public_feedback_ref": feedback})
    assert bridge.main(["--execution-config", str(config), "--inspect-run", "one", "--view", "evidence",
        "--evidence-context", launch["path"], "--evidence-root", str(parent)]) == 0
    report = json.loads(capsys.readouterr().out)
    links = report["executions"][0]["feedback_links"]
    assert bool(links) is (mismatch is None)
    if links:
        assert links[0]["missing_fields"] == ["test_name", "assertion_details", "location"]
        assert links[0]["included_in_provider_request"] and not links[0]["adoption_or_repair_proven"]
    assert report["terminal"]["status"] == "unknown"
    assert len(report["linked_executions"]) == 1


@pytest.mark.parametrize("shape", ["stages", "execution_observations"])
def test_actual_trace_intervention_is_consumed_without_inferring_active_time(tmp_path, capsys, shape):
    from src.core.trace.execution_trace import ExecutionTrace

    config, root = _fixture(tmp_path, status="unknown")
    trace = ExecutionTrace("trace", "session", "test")
    with trace.activate():
        trace.record_intervention(event_id="rescue-1", run_id="one", actor="outer_codex",
            kind="technical_hint", cost_scope="task_runtime", subject_ref="request-1")
        trace.record_intervention(event_id="review-1", run_id="one", actor="human",
            kind="review", cost_scope="task_runtime", subject_ref="candidate-1", person_id="person-1",
            active_seconds=90, timing_basis="declared")
    document = trace.context.to_dict() if shape == "stages" else {
        "execution_observations": {row["data"]["id"]: row["data"] for row in trace.context.stages}}
    ref = _save(root / "trace.json", document)
    assert bridge.main(["--execution-config", str(config), "--inspect-run", "one", "--view", "evidence",
        "--evidence-context", ref["path"]]) == 0
    report = json.loads(capsys.readouterr().out)
    interventions = report["outcome"]["interventions"]
    assert interventions["observed_event_count"] == 2
    assert interventions["technical_assistance_observed"] is True
    assert interventions["human_active_seconds"] == 90
    assert interventions["total_technical_assistance"] is None
    assert interventions["human_active_time_scope"] == "observed_explicit_events_only_not_whole_task"


def test_learning_usage_follows_semantically_verified_response_not_copied_usage(tmp_path, capsys):
    from dataclasses import asdict

    from src.mod_agent.artifacts import ArtifactStore

    config, root = _fixture(tmp_path, status="unknown")
    native_ref = _save(root / "native" / "execution.json", {"schema_version": "task-agent-product-execution.v2",
        "run_id": "one", "status": "unknown", "provider_turns": [], "completed_tool_records": [],
        "loop_result_ref": _save(root / "loop.json", {})})
    terminal = _save(root / "run_result.json", {"run_id": "one", "status": "unknown", "execution_ref": native_ref})
    _save(root / "run_manifest.json", {"run_id": "one", "terminal_record": terminal})
    usage = {"input_tokens": 40, "output_tokens": 3, "cached_input_tokens": 10}
    response = ArtifactStore(root / "memory").write(feature_id="learning_response", artifact_type="strategy_experience",
        payload={"kind": "response", "schema_version": "1.0", "response": {"usage": usage}})
    _save(root / "native" / "terminal-learning-receipt-unit.json", {
        "original_execution_ref": native_ref, "model_calls": 1, "budget_after": {"consumed": 1},
        "call_receipts": [{"response_ref": asdict(response), "usage": usage}]})
    report = _query(config, capsys)
    cost = report["outcome"]["costs"]["task_runtime"]
    assert cost["known_learning_responses"] == 1
    assert cost["unknown_learning_calls"] == 0
    assert cost["total_tokens"] == 43
    # A forged receipt cannot turn absent or altered response bytes into known usage.
    _save(root / "native" / "terminal-learning-receipt-unit.json", {
        "original_execution_ref": native_ref, "model_calls": 1, "budget_after": {"consumed": 1},
        "call_receipts": [{"response_ref": {**asdict(response), "artifact_hash": "f" * 64}, "usage": usage}]})
    report = _query(config, capsys)
    cost = report["outcome"]["costs"]["task_runtime"]
    assert cost["known_learning_responses"] == 0
    assert cost["unknown_learning_calls"] == 1



def _suspended_evidence(tmp_path):
    from src.mod_agent.model_qualification import canonical_hash
    from src.mod_agent.task_agent_v2_state import save_v2_artifact

    root = tmp_path / "runs" / "one"
    store = root / "a"
    contract = save_v2_artifact(store, "contract", {"schema": "task-agent-contract.v2", "task_id": "task"})
    host = save_v2_artifact(store, "host-recovery-config", {
        "schema": "task-agent-host-recovery-config.v2", "task_contract_ref": contract,
        "artifact_store_root": str(store), "graph_state": {"run_id": "one", "request_id": "req-one"}})
    turns = [{"turn": number, "reservation_id": f"reserve-{number}",
        "request_ref": _save(root / f"request-{number}.json", {"task": "investigate", "turn": number}),
        "response_ref": _save(root / f"response-{number}.json", {"usage": {
            "input_tokens": 10, "output_tokens": 2, "cached_input_tokens": 3}})} for number in (1, 2)]
    checkpoint = {"schema": "task-agent-session-checkpoint.v2", "host_config_ref": host,
        "task_contract_ref": contract, "task_head": {"contract_ref": contract},
        "details": {"run_id": "one", "request_id": "req-one", "provider_turns": turns},
        "loop": {"schema": "task-agent-loop-checkpoint.v2", "phase": "ready",
            "suspension": {"reason": "TASK_AGENT_REPEATED_ZERO_MATCH_SEARCH"},
            "model_budget": {"consumed": 2, "remaining": 18, "maximum": 20}}}
    checkpoint_ref = save_v2_artifact(store, "session-checkpoint", checkpoint)
    _save(store / "v2/heads" / (canonical_hash(contract) + ".json"), checkpoint["task_head"])
    pointer = store / "v2/session-checkpoints" / (canonical_hash(contract) + ".json")
    _save(pointer, {"checkpoint_ref": checkpoint_ref, "host_config_ref": host})
    _save(root / "run_manifest.json", {"run_id": "one", "request_id": "req-one", "status": "baseline_verified",
        "baseline_build": {"restore_exit_code": 0, "build_exit_code": 0, "build_executed": True,
            "duration_ms": 48873, "build_profile": {
                "restore_command": ["dotnet.exe", "restore", "Library.csproj"],
                "build_command": ["dotnet.exe", "build", "Library.csproj"]}}})
    config = tmp_path / "config.json"
    _save(config, {"arguments": ["--workspace-root", str(root.parent)]})
    return config, root, pointer, checkpoint_ref, checkpoint


def test_suspended_checkpoint_costs_use_bound_responses_without_terminal(tmp_path, capsys):
    config, root, _, checkpoint_ref, _ = _suspended_evidence(tmp_path)
    before = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    report = _query(config, capsys)
    assert report["cost"]["requests"] == 2
    assert report["cost"]["input_tokens"] == {"known_sum": 20, "unknown_requests": 0}
    assert report["cost"]["output_tokens"]["known_sum"] == 4
    assert report["cost"]["cached_input_tokens"]["known_sum"] == 6
    assert report["outcome"]["costs"]["task_runtime"]["total_tokens"] == 24
    assert report["outcome"]["costs"]["task_runtime"]["observed_responses"] == 2
    assert report["cost"]["recorded_run_budget"]["consumed"] == 2
    assert report["cost"]["money"] is None and report["cost"]["human_help"] == "not_inferred"
    baseline = report["cost"]["baseline_build"]
    assert baseline["known_sdk_commands"] == 2 and baseline["duration_ms"] == 48873
    assert baseline["add_to_task_elapsed"] is False
    assert baseline["manifest_ref"]["path"] == str(root / "run_manifest.json")
    projected = report["executions"][0]
    assert projected["execution_kind"] == "retained_session_checkpoint"
    assert projected["checkpoint_ref"]["path"] == str(root / "a" / checkpoint_ref)
    assert "native_ref" not in projected
    assert report["terminal"]["status"] is None
    assert report["outcome"]["result"]["correct_delivery"] is None
    assert report["query_effects"] == {"model_calls": 0, "builds": 0, "tests": 0, "recoveries": 0, "writes": 0}
    assert before == {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_resumed_native_and_checkpoint_share_request_cost_identity(tmp_path, capsys):
    config, root, _, _, checkpoint = _suspended_evidence(tmp_path)
    turns = checkpoint["details"]["provider_turns"] + [{"turn": 3, "reservation_id": "reserve-3",
        "request_ref": _save(root / "request-3.json", {"task": "continue"}),
        "response_ref": _save(root / "response-3.json", {"usage": {"input_tokens": 5, "output_tokens": 1}})}]
    native_ref = _save(root / "native/execution.json", {
        "schema_version": "task-agent-product-execution.v2", "run_id": "one",
        "provider_turns": turns, "completed_tool_records": [],
        "loop_result_ref": _save(root / "loop.json", {"call_records": {}})})
    terminal = _save(root / "run_result.json", {"run_id": "one", "status": "blocked", "execution_ref": native_ref})
    _save(root / "run_manifest.json", {"run_id": "one", "request_id": "req-one", "terminal_record": terminal})
    report = _query(config, capsys)
    assert report["cost"]["requests"] == 3
    assert report["cost"]["input_tokens"]["known_sum"] == 25
    assert report["outcome"]["costs"]["task_runtime"]["total_tokens"] == 30


@pytest.mark.parametrize("changed", ["checkpoint", "host", "run", "request", "pointer"])
def test_checkpoint_cost_rejects_changed_or_unrelated_binding(tmp_path, capsys, changed):
    from src.mod_agent.task_agent_v2_state import save_v2_artifact

    config, root, pointer, reference, checkpoint = _suspended_evidence(tmp_path)
    if changed == "checkpoint":
        (root / "a" / reference).write_text("{}")
    elif changed == "host":
        (root / "a" / checkpoint["host_config_ref"]).write_text("{}")
    elif changed == "pointer":
        pointer.rename(pointer.with_name("unrelated.json"))
    else:
        checkpoint["details"]["run_id" if changed == "run" else "request_id"] = "different"
        reference = save_v2_artifact(root / "a", "session-checkpoint", checkpoint)
        _save(pointer, {"checkpoint_ref": reference, "host_config_ref": checkpoint["host_config_ref"]})
    report = _query(config, capsys)
    assert report["cost"]["requests"] == 0
    assert not any(row.get("execution_kind") == "retained_session_checkpoint" for row in report["executions"])
    assert report["status"] == "partial"


def test_checkpoint_response_tampering_preserves_unknown_usage(tmp_path, capsys):
    config, root, _, _, _ = _suspended_evidence(tmp_path)
    (root / "response-1.json").write_text("{}")
    report = _query(config, capsys)
    assert report["cost"]["requests"] == 2
    assert report["cost"]["input_tokens"] == {"known_sum": 10, "unknown_requests": 1}
    assert report["outcome"]["costs"]["task_runtime"]["observed_responses"] == 1


def test_context_alone_does_not_admit_checkpoint_costs(tmp_path, capsys):
    config, root, pointer, reference, _ = _suspended_evidence(tmp_path)
    pointer.unlink()
    assert bridge.main(["--execution-config", str(config), "--inspect-run", "one", "--view", "evidence",
        "--format", "json", "--evidence-context", str(root / "a" / reference)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["cost"]["requests"] == 0


@pytest.mark.parametrize("restore,build,executed,commands,known,unknown", [
    (-1, None, False, True, 0, ["restore"]),
    (None, None, False, True, 0, ["restore"]),
    (0, None, False, True, 1, []),
    (0, -1, True, True, 1, ["build"]),
    (0, 0, True, False, 0, ["restore", "build"]),
])
def test_baseline_sdk_cost_preserves_unknown_or_not_executed(
        tmp_path, capsys, restore, build, executed, commands, known, unknown):
    config, root, _, _, _ = _suspended_evidence(tmp_path)
    manifest = json.loads((root / "run_manifest.json").read_bytes())
    baseline = manifest["baseline_build"]
    baseline.update(restore_exit_code=restore, build_exit_code=build, build_executed=executed)
    if not commands:
        baseline.pop("build_profile")
    _save(root / "run_manifest.json", manifest)
    result = _query(config, capsys)["cost"]["baseline_build"]
    assert result["known_sdk_commands"] == known
    assert result["unknown_stages"] == unknown
    if executed is False:
        assert result["stages"]["build"] == "not_executed"


def test_checkpoint_copy_cannot_restore_disputed_response_usage(tmp_path, capsys):
    config, root, _, checkpoint_ref, checkpoint = _suspended_evidence(tmp_path)
    first = checkpoint["details"]["provider_turns"][0]
    loop_ref = _save(root / "loop.json", {"call_records": {}})
    native = {"schema_version": "task-agent-product-execution.v2", "run_id": "one",
        "provider_turns": [first], "completed_tool_records": [], "loop_result_ref": loop_ref}
    original = _save(root / "0-native/execution.json", native)
    conflict = {**first, "response_ref": _save(root / "conflicting-response.json", {
        "usage": {"input_tokens": 99, "output_tokens": 5, "cached_input_tokens": 0}})}
    resumed = _save(root / "1-resume/execution.json", {**native, "provider_turns": [conflict],
        "resumed_from_checkpoint_ref": checkpoint_ref})
    terminal = _save(root / "run_result.json", {"run_id": "one", "status": "unknown",
        "execution_ref": resumed, "original_execution_ref": original})
    _save(root / "run_manifest.json", {"run_id": "one", "request_id": "req-one", "terminal_record": terminal})
    report = _query(config, capsys)
    assert report["executions"][-1]["execution_kind"] == "retained_session_checkpoint"
    runtime = report["outcome"]["costs"]["task_runtime"]
    assert (report["cost"]["input_tokens"], runtime["input_tokens"]) == (
        {"known_sum": 10, "unknown_requests": 1}, {"known_sum": 10, "unknown_calls": 1})
    assert runtime["total_tokens"] == 12
    assert "conflicting_response_for_request" in runtime["unknown"]
    assert any(row.get("status") == "ambiguous" for row in report["issues"])


def test_suspended_cost_markdown_distinguishes_unexpanded_actions(tmp_path, capsys):
    config, _, _, _, _ = _suspended_evidence(tmp_path)
    assert bridge.main(["--execution-config", str(config), "--inspect-run", "one", "--view", "evidence",
        "--format", "markdown"]) == 0
    rendered = capsys.readouterr().out
    assert "暂停检查点请求/用量投影" in rendered
    assert "动作/反馈未展开" in rendered
    assert "已执行动作（" not in rendered
    assert '"known_sum": 20' in rendered
