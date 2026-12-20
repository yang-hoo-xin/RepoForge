import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import dsh_repository_review, dsh_run_request
from src.mod_agent.domain.csharp_repository_backend import CSharpRepositoryProfile, _snapshot
from src.mod_agent.model_qualification import canonical_hash, read_bound_json
from src.mod_agent.repository_repair_review import create_repair_review
from src.mod_agent.task_agent_v2_handoff import TaskAgentPatchOutcomeV2
from src.mod_agent.task_agent_v2_state import TaskAgentV2State
from tests.integration.test_intent_tool_surface import (
    _REPRODUCTION,
    _controlled_reproduction_process,
)
from tests.unit.test_navigation_task_run_entry import controlled_entry
from tests.unit.test_navigation_task_run_entry import repository_workspace as repository_workspace


def test_routed_repair_returns_diff_and_both_source_bound_public_reports(repository_workspace, monkeypatch):
    from src.service_layer import execute
    _controlled_reproduction_process(monkeypatch)
    original_process = execute.execute_process
    path = "Library/Arithmetic.cs"
    replacement = "public static class Arithmetic { public static int Double(int value) => value * 2; }"

    def process(argv, *, cwd, output, **kwargs):
        result = original_process(argv, cwd=cwd, output=output, **kwargs)
        if output.name == "operation" and replacement in (cwd / path).read_text():
            target = Path(argv[-1]) / _REPRODUCTION["reports"][0]["path"]
            target.write_text("```\nControlled exporter\n```\n| Method | Mean |\n|---|---|\n| MeasureDouble | 10 us |\n", encoding="utf-8")
        return result

    monkeypatch.setattr(execute, "execute_process", process)
    def decide(turn, _state, _last):
        edit = {"path": path, "start_line": 1, "end_line": 1, "text": replacement}
        return [
            ("Run", {"target": "repro"}), ("Read", {"path": path}),
            ("Edit", {**edit, "changes": [edit]}),
            ("Run", {"target": "repro"}), ("Check", {}), ("RequestReview", {}),
        ][turn - 1]

    routed = ("Fix double and verify.", {"action": "modify_project", "delivery_goal": "repair",
        "target_id": "configured_project", "project_name": "", "clarification": ""})
    result, _requests = controlled_entry(repository_workspace, monkeypatch, next_action=decide, tool_surface="intent-v2",
                                         public_reproduction=_REPRODUCTION, routed_request=routed)
    assert result["status"] == "awaiting_delivery", result["product_result"].get("blockers")
    product = result["product_result"]
    review = product["repair_review"]
    assert review["candidate_ref"] == product["task_agent_outcome"]["candidate_ref"]
    assert review["public_check_status"] == "passed"
    assert "+public static class Arithmetic" in review["unified_diff"]
    assert read_bound_json(review["diff_ref"])["unified_diff"] == review["unified_diff"]
    before, after = review["reports"]["before"], review["reports"]["after"]
    assert before["source_revision_ref"] == review["baseline_ref"]
    assert [r["name"] for r in before["reports"]] == ["double-atlassian.md"]
    assert after["source_revision_ref"] == review["candidate_ref"]
    assert {r["name"] for r in after["reports"]} == {"double-github.md", "double-atlassian.md"}
    args = dict(execution_config=result["execution_config_path"], workspace=repository_workspace / "source",
                run_id=product["run_id"])
    from scripts.measure_maintainer_attempt import measure
    registration_path = repository_workspace / "cost-registration.json"
    registration_path.write_text(json.dumps({"scope":"controlled_diagnostic", "version":"M1",
        "case_id":"arithmetic", "attempt_id":"controlled", "run_id":product["run_id"],
        "execution_config_ref":dsh_run_request._file_ref(Path(args["execution_config"]))}), encoding="utf-8")
    metered = measure(dsh_run_request._file_ref(registration_path))
    assert metered["costs"]["solver_responses_observed"] == 6 and metered["costs"]["tool_calls_observed"] == 6
    assert metered["human_takeover_count"] is None and not metered["formal_denominator_eligible"]
    assert dsh_repository_review.review(**args)["independent"] == {"status": "not_registered"}
    descriptor = _registered_acceptance(repository_workspace, product, args)
    registration = dsh_run_request._file_ref(descriptor)
    accepted = dsh_repository_review.review(**args, registration_path=registration["path"],
                                           registration_sha256=registration["sha256"])
    assert accepted["read_only"] and accepted["independent"]["passed"] == accepted["independent"]["total"] == 1
    assert accepted["independent"]["status"] == "passed"
    from scripts.package_repository_review import package_review
    package_args = {**args,"registration_path":registration["path"],"registration_sha256":registration["sha256"]}
    bundle = repository_workspace / "review.zip"
    first = package_review(bundle, **package_args)
    assert not first["replayed"] and package_review(bundle, **package_args)["replayed"]
    assert first["independent"]["trx_ref_sha256"] == accepted["independent"]["trx_ref"]["sha256"]
    with ZipFile(bundle) as archive:
        assert archive.testzip() is None and "README.md" in archive.namelist()
        assert archive.read("candidate.diff").decode() == review["unified_diff"]
        manifest = json.loads(archive.read("review.json"))
        assert manifest["maintainer"]["changed_paths"] == [path]
        assert manifest["maintainer"]["intent"] == "Fix double and verify."
        assert set(group["label"] for group in manifest["maintainer"]["groups"]) >= {"返回值、集合与控制行为"}
        assert any("调用路径" in note for note in manifest["maintainer"]["unverified"])
        assert "影响范围与未验证项" in archive.read("README.md").decode()
        assert "build_artifacts" not in manifest and not any(name.startswith("build/") for name in archive.namelist())
        for slot, n in (("before",1),("after",2)):
            files = manifest["observations"][slot]["files"]
            assert len(files)==n
            for item in files:
                assert hashlib.sha256(archive.read(item["member"])).hexdigest() == item["sha256"]
    native = read_bound_json(review["native_execution_ref"])
    state = TaskAgentV2State(Path(product["run_root"]) / "a",native["task_contract_ref"])
    check = state.load(native["check_ref"])["report"]
    verification = read_bound_json(check["verification_ref"])
    selected_binary = Path(verification["built_artifact_refs"][0]["path"])
    binary_bytes = selected_binary.read_bytes()
    extra = selected_binary.with_name("unregistered.dll")
    extra.write_bytes(b"unregistered build output")
    binary_bundle = repository_workspace / "review-with-build.zip"
    exported = package_review(binary_bundle, include_build_artifacts=True, **package_args)
    with ZipFile(binary_bundle) as archive:
        [binary] = exported["build_artifacts"]
        assert binary["path"] == "Library/bin/Release/net8.0/Library.dll"
        assert binary["member"] == "build/"+binary["path"]
        assert binary["sha256"] == hashlib.sha256(binary_bytes).hexdigest()
        assert archive.read(binary["member"]) == binary_bytes
        assert archive.testzip() is None and all("unregistered.dll" not in name for name in archive.namelist())
    assert package_review(binary_bundle,include_build_artifacts=True,**package_args)["replayed"]
    selected_binary.write_bytes(b"changed after the check")
    with pytest.raises(ValueError):
        package_review(repository_workspace/"tampered-build.zip",include_build_artifacts=True,**package_args)
    selected_binary.write_bytes(binary_bytes)
    assert not (repository_workspace/"tampered-build.zip").exists()
    supplemental = _evaluator_public_result(repository_workspace, product, registration, monkeypatch,
                                            original_process=process)
    current = dsh_repository_review.review(**package_args)
    extra_observation = current["independent"]["public_reproduction"]
    assert extra_observation["status"] == "observed" and extra_observation["source_revision_ref"] == review["candidate_ref"]
    assert extra_observation["registered_report_checks_passed"]
    assert extra_observation["run_id"] == product["run_id"] and current["review"]["reports"]["after"] == after
    with_evaluator = package_review(repository_workspace/"also-evaluator.zip", **package_args)
    assert len(with_evaluator["observations"]["acceptance_public_reproduction"]["files"]) == 2
    original_observation = supplemental.read_bytes()
    changed = json.loads(original_observation)
    changed["candidate_ref"] = "wrong-candidate"
    supplemental.write_text(json.dumps(changed), encoding="utf-8")
    rejected = dsh_repository_review.review(**package_args)["independent"]
    assert rejected["status"] == "passed" and rejected["public_reproduction"]["status"] == "unconfirmed"
    supplemental.write_bytes(original_observation)
    Path(extra_observation["reports"][0]["artifact_ref"]["path"]).write_bytes(b"altered")
    assert dsh_repository_review.review(**package_args)["independent"]["public_reproduction"]["status"] == "unconfirmed"
    bundle.write_bytes(b"existing unrelated file")
    with pytest.raises(ValueError,match="Existing ZIP differs"):
        package_review(bundle,**package_args)
    assert bundle.read_bytes()==b"existing unrelated file"
    with pytest.raises(ValueError,match="outside the reviewed repository"):
        package_review(source_target:=args["workspace"] / "review.zip",**package_args)
    assert not source_target.exists()
    Path(accepted["independent"]["trx_ref"]["path"]).write_bytes(b"replaced")
    with pytest.raises(ValueError):
        dsh_repository_review.review(**args, registration_path=registration["path"], registration_sha256=registration["sha256"])
    with pytest.raises(ValueError):
        package_review(repository_workspace / "tampered.zip",**package_args)
    assert not (repository_workspace / "tampered.zip").exists()
    Path(after["reports"][0]["artifact_ref"]["path"]).write_bytes(b"changed")
    root = Path(product["run_root"])
    recheck = create_repair_review(TaskAgentPatchOutcomeV2(**product["task_agent_outcome"]),
                                   store_root=root / "a", run_root=root)
    assert recheck["reports"]["after"]["status"] == "unconfirmed"
    assert recheck["reports"]["before"]["reports"] == before["reports"]


def _evaluator_public_result(root, product, registration, monkeypatch, *, original_process):
    from src.mod_agent.domain.csharp_repository_backend import (
        CSharpRepositoryBackend,
        _copy_repository_source,
    )
    from src.mod_agent.domain.public_reproduction import (
        console_runner_identity,
        run_console_reproduction,
    )
    from src.service_layer import execute

    descriptor = read_bound_json(registration)
    verdict_ref = dsh_run_request._file_ref(Path(descriptor["result_path"]))
    verdict = read_bound_json(verdict_ref)
    dispatch = read_bound_json(verdict["dispatch_ref"])
    native = read_bound_json(product["task_agent_execution_ref"])
    state = TaskAgentV2State(Path(product["run_root"])/"a",native["task_contract_ref"])
    profile = CSharpRepositoryProfile(state.contract["execution_profile_ref"])
    public = Path(descriptor["evaluation_root"])/"public"
    public.mkdir()
    source, run = public/"s",public/"reproduction"
    _copy_repository_source(root/"source",source)
    candidate = state.validate_candidate(native["candidate_ref"])
    for name,body in candidate["files"].items():
        (source/name).write_bytes(body.encode())
    run.mkdir()
    def record(argv,*,cwd,output,**kw):
        result=original_process(argv,cwd=cwd,output=output,**kw)
        output.mkdir(exist_ok=True,parents=True)
        (output/"process.json").write_text(json.dumps({**result,"argv":argv,"cwd":str(cwd)}),encoding="utf-8")
        return result
    monkeypatch.setattr(execute,"execute_process",record)
    backend=CSharpRepositoryBackend(profile_ref=profile.reference,workspace_root=public,source_root=source,output_root=run)
    snapshot=canonical_hash({r["path"]:r["sha256"] for r in _snapshot(source)})
    source_proof=public/"source.json"
    source_proof.write_text(json.dumps({"dispatch_ref":verdict["dispatch_ref"],"candidate_source_id":candidate["candidate_source_id"],
                                         "source_snapshot_sha256":snapshot}),encoding="utf-8")
    observed=run_console_reproduction(backend,registration=profile.data["public_reproduction"],source=source,run=run,deadline_utc=None)
    result=public/"result.json"
    result.write_text(json.dumps({**dispatch,"schema":"repository-public-review-observation.v1","independent_result_ref":verdict_ref,
        "dispatch_ref":verdict["dispatch_ref"],"profile_ref":profile.reference,"registration":profile.data["public_reproduction"],
        "runner_identity":console_runner_identity(backend),"source_ref":dsh_run_request._file_ref(source_proof),
        "source_before_snapshot_sha256":snapshot,"source_after_snapshot_sha256":canonical_hash({r["path"]:r["sha256"] for r in _snapshot(source)}),
        "model_calls":0,"sdk_scope":"external_public_reproduction","observation":observed}),encoding="utf-8")
    return result


def _registered_acceptance(root, product, args):
    """Controlled independent checker fixtures; no live SDK or model."""
    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
        return dsh_run_request._file_ref(path)

    source = args["workspace"]
    stage = root / "judge" / "independent"
    target = stage / "s"
    shutil.copytree(source, target)
    execution = read_bound_json(product["task_agent_execution_ref"])
    state = TaskAgentV2State(Path(product["run_root"]) / "a", execution["task_contract_ref"])
    candidate = state.validate_candidate(execution["candidate_ref"])
    profile = CSharpRepositoryProfile(state.contract["execution_profile_ref"])
    for path, body in candidate["files"].items():
        (target / path).write_bytes(body.encode())
    replacement = target / "tests/Program.cs"
    preimage = dsh_run_request._file_ref(replacement)["sha256"]
    replacement.write_bytes(b"independent fixture")
    trial = save(root / "trial.json", {"registered_source_root":str(source)})
    judge = save(root / "judge.json", {"status":"verified_read_only", "profile_ref": profile.reference,
        "fixture_sha256":dsh_run_request._file_ref(replacement)["sha256"], "public_preimage_sha256":preimage})
    task_ref = dsh_run_request._file_ref(Path(args["execution_config"]))
    identity = {"run_id":product["run_id"], "execution_config_ref":task_ref, "native_execution_ref":product["task_agent_execution_ref"],
        "native_result_ref":dsh_run_request._file_ref(Path(product["run_root"]) / "run_result.json"),
        "candidate_ref":execution["candidate_ref"], "candidate_source_id":candidate["candidate_source_id"],
        "registration_ref":trial, "judge_preflight_ref":judge, "source_manifest_sha256":canonical_hash(profile.bind_initial_source(source))}
    dispatch = save(stage.parent / "dispatch.json", identity)
    snapshot = {row["path"]:row["sha256"] for row in _snapshot(target)}
    proof = save(stage / "source.json", {"dispatch_ref":dispatch, "candidate_source_id":candidate["candidate_source_id"],
                                          "source_snapshot_sha256":canonical_hash(snapshot)})
    trx = stage / "test.trx"
    trx.write_text('<TestRun><TestDefinitions><UnitTest id="t"><TestMethod className="T" name="test" /></UnitTest>'
                   '</TestDefinitions><Results><UnitTestResult testId="t" outcome="Passed" /></Results></TestRun>')
    statuses, receipts = {}, {}
    for name in ("restore", "test"):
        argv = [profile.data["dotnet_ref"]["path"], name, str(target / profile.data["test_project_path"])]
        if name == "test":
            argv += ["--logger","trx;LogFileName="+str(trx),"--filter","FullyQualifiedName=T.test"]
        statuses[name] = {"status":"exited","started":True,"exit_code":0}
        receipts[name] = save(stage / name / "process.json", {**statuses[name],"cwd":str(target),"argv":argv})
    suite = {"status":"passed","source_ref":proof,"trx_ref":dsh_run_request._file_ref(trx), "stage_receipts":receipts,
            "stage_statuses":statuses,"counts":{"total":1,"passed":1,"failed":0,"executed":1}}
    save(stage / "result.json", suite)
    result_path = root / "external.json"
    save(result_path, {**identity,"dispatch_ref":dispatch,"apply":False,"checks":{"independent":suite}})
    registration = root / "registration.json"
    save(registration, {"schema":"repository-external-review.v1","workspace":str(source),"evaluation_root":str(stage.parent),
        "result_path":str(result_path),"trial_registration_ref":trial,"judge_preflight_ref":judge,
        "independent_test_ids_sha256":hashlib.sha256(b"T.test").hexdigest()})
    return registration


@pytest.mark.parametrize(("source_changed", "stopped"), [(False, False), (True, False), (False, True)],
                         ids=["same-source", "different-source", "stopped-with-baseline"])
def test_review_can_link_verified_earlier_observation_in_same_conversation(repository_workspace, monkeypatch, source_changed, stopped):
    from scripts import dsh_request_routing as routing

    _controlled_reproduction_process(monkeypatch)
    selected = routing.run_natural_request
    source = repository_workspace / "source"
    mode = {"ordinary_message":True, "ordinary_workspace":str(source), "conversation_id":"repair-review-test"}
    choice = {"action":"modify_project","target_id":"configured_project","project_name":"","clarification":"","delivery_goal":"explain"}
    with monkeypatch.context() as first:
        first.setattr(routing, "run_natural_request", lambda **options: selected(**options, **mode, turn_id="explain"))
        investigation, _ = controlled_entry(repository_workspace, first, tool_surface="intent-v2",
            public_reproduction=_REPRODUCTION, routed_request=("Inspect the observed output.", choice),
            next_action=lambda turn, _state, _last: ("Read", {"path":"missing/file.cs"}) if stopped and turn > 2 else [
                ("Run", {"target":"repro"}), ("Read",{"path":"Library/Arithmetic.cs"}),
                ("SubmitExplanation",{"answer":"The source returns its input.","files":["Library/Arithmetic.cs"]}),
            ][turn-1])
    assert investigation["status"] == ("blocked" if stopped else "explained")
    old_run = investigation["product_result"]["run_id"]
    if source_changed:
        (source / "new-input.txt").write_text("later checkout revision", encoding="utf-8")
    mode.update(active_run_id=old_run, parent_execution_config=investigation["execution_config_path"])
    choice.update(target_id=old_run, delivery_goal="repair")
    monkeypatch.setattr(routing, "run_natural_request", lambda **options: selected(**options, **mode, turn_id="repair"))
    new_code = "public static class Arithmetic { public static int Double(int value) => value * 2; }"
    repair, _ = controlled_entry(repository_workspace, monkeypatch, tool_surface="intent-v2",
        public_reproduction=_REPRODUCTION, routed_request=("Please fix that.", choice),
        next_action=lambda turn,_state,_last: [
            ("Read",{"path":"Library/Arithmetic.cs"}),
            ("Edit",{"path":"Library/Arithmetic.cs","start_line":1,"end_line":1,"text":new_code}),
            ("Check",{}), ("RequestReview",{}),
        ][turn-1])
    assert repair["status"] == "awaiting_delivery"
    product = repair["product_result"]
    args = {"execution_config":repair["execution_config_path"], "workspace":source,
            "run_id":product["run_id"],"route_id":repair["route_id"],"conversation_id":mode["conversation_id"]}
    checked = dsh_repository_review.review(**args)
    historical = checked["historical_baseline"]
    if source_changed:
        assert historical == {"status":"unconfirmed"}
        return
    assert historical["status"] == "observed" and historical["run_id"] == old_run
    assert historical["repair_baseline_ref"] == product["repair_review"]["baseline_ref"]
    assert checked["review"]["reports"]["before"]["status"] == "not_observed"
    assert dsh_repository_review.review(**{**args,"conversation_id":"different"})["historical_baseline"] == {"status":"unconfirmed"}
    report, = historical["reports"]
    Path(report["artifact_ref"]["path"]).write_bytes(b"changed original")
    assert dsh_repository_review.review(**args)["historical_baseline"] == {"status":"unconfirmed"}
