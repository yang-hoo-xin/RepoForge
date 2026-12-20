"""Read the current candidate and a host-registered external .NET acceptance result."""
import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from scripts import dsh_run_request as bridge
from src.mod_agent.domain.csharp_repository_backend import CSharpRepositoryProfile, _snapshot
from src.mod_agent.maintainer_review import describe_candidate
from src.mod_agent.model_qualification import canonical_hash, read_bound_json
from src.mod_agent.task_agent_execution import _read
from src.mod_agent.task_agent_v2_state import TaskAgentV2State, _no_links


def _require(condition):
    if not condition:
        raise ValueError("REPOSITORY_REVIEW_EVIDENCE_CHANGED")


def _document(reference, expected):
    expected = Path(expected)
    _require(Path(reference["path"]) == expected and expected.is_absolute())
    _no_links(expected)
    return read_bound_json(reference)


def _independent_receipt(descriptor, run_ref, native_ref, state, candidate, workspace, run_id):
    # 为什么要有它：评测器、登记与输出路径由宿主预先选定；会话消息只选择查看，不提供外部文件路径。
    trial_ref = descriptor["trial_registration_ref"]
    trial = _document(trial_ref, trial_ref["path"])
    preflight_ref = descriptor["judge_preflight_ref"]
    preflight = _document(preflight_ref, preflight_ref["path"])
    _require(Path(trial["registered_source_root"]).resolve() == workspace
             and preflight["status"] == "verified_read_only")
    result_path, root = Path(descriptor["result_path"]), Path(descriptor["evaluation_root"])
    _require(result_path.is_absolute() and root.is_absolute()
             and not root.resolve().is_relative_to(workspace) and not result_path.resolve().is_relative_to(workspace))
    _no_links(result_path)
    if not result_path.is_file():
        return {"status": "pending"}
    result_ref = bridge._file_ref(result_path)
    result = _document(result_ref, result_path)
    dispatch = _document(result["dispatch_ref"], root / "dispatch.json")
    expected = {"run_id": run_id, "execution_config_ref": run_ref, "native_execution_ref": native_ref,
        "native_result_ref": bridge._file_ref(state.store_root.parent / "run_result.json"),
        "candidate_ref": state.current_candidate_ref, "candidate_source_id": candidate["candidate_source_id"],
        "registration_ref": trial_ref, "judge_preflight_ref": preflight_ref}
    _require(all(result.get(k) == dispatch.get(k) == v for k, v in expected.items()) and result["apply"] is False)
    profile = CSharpRepositoryProfile(state.contract["execution_profile_ref"])
    _require(profile.reference["sha256"] == preflight["profile_ref"]["sha256"])
    original = profile.bind_initial_source(workspace)
    _require(canonical_hash(original) == dispatch["source_manifest_sha256"])
    files = {item["path"]: item["sha256"] for item in original["files"]}
    _require(all(files.get(k) == row["sha256"] for k, row in state.load(state.contract["baseline_manifest_ref"])["files"].items()))
    for name, body in candidate["files"].items():
        files[name] = hashlib.sha256(body.encode("utf-8")).hexdigest()
    stage = root / "independent"
    suite = result["checks"]["independent"]
    _require(_document(bridge._file_ref(stage / "result.json"), stage / "result.json") == suite)
    proof = _document(suite["source_ref"], stage / "source.json")
    actual = {item["path"]: item["sha256"] for item in _snapshot(stage / "s")}
    _require(proof["dispatch_ref"] == result["dispatch_ref"] and proof["candidate_source_id"] == candidate["candidate_source_id"]
             and canonical_hash(actual) == proof["source_snapshot_sha256"] and set(actual) == set(files))
    changed = [k for k in actual if files[k] != actual[k]]
    _require(len(changed) == 1 and changed[0] not in candidate["files"]
             and files[changed[0]] == preflight["public_preimage_sha256"] and actual[changed[0]] == preflight["fixture_sha256"])
    receipts = suite["stage_receipts"]
    stages = {}
    selector_ids = None
    for name in ("restore", "test"):
        if name not in receipts:
            continue
        process = _document(receipts[name], stage / name / "process.json")
        _require(Path(process["cwd"]).resolve() == (stage / "s").resolve()
                 and process["argv"][:3] == [profile.data["dotnet_ref"]["path"], name, str(stage / "s" / profile.data["test_project_path"])])
        if name == "test":
            argv = process["argv"]
            _require(argv.count("--logger") == 1 and argv[argv.index("--logger")+1] == "trx;LogFileName="+str(stage / "test.trx")
                     and argv.count("--filter") == 1)
            expression = argv[argv.index("--filter")+1].split("|")
            _require(all(term.startswith("FullyQualifiedName=") for term in expression))
            selector_ids = [term.removeprefix("FullyQualifiedName=") for term in expression]
        stages[name] = {k: process.get(k) for k in ("status", "started", "exit_code")}
        _require(all(suite["stage_statuses"][name].get(k) == v for k, v in stages[name].items()))
    public = {"status": "unconfirmed", "source": result_ref, "processes": stages}
    if suite["status"] == "unconfirmed":
        return public
    _require(stages["restore"] == {"status": "exited", "started": True, "exit_code": 0}
             and stages["test"]["started"] is True and stages["test"]["status"] == "exited")
    trx = stage / "test.trx"
    _no_links(trx)
    _require(suite["trx_ref"] == bridge._file_ref(trx))
    document = ET.fromstring(trx.read_bytes())
    methods = {r.get("id"): ".".join((m.get("className"), m.get("name"))) for r in
        document.findall(".//{*}TestDefinitions/{*}UnitTest") if (m := r.find("{*}TestMethod")) is not None}
    rows = document.findall(".//{*}UnitTestResult")
    outcomes = {methods[row.get("testId")]: row.get("outcome") for row in rows}
    ids = "\n".join(sorted(outcomes)).encode()
    expected_ids = descriptor.get("independent_test_ids_sha256") or preflight["independent_test_ids_sha256"]
    _require(rows and len(rows) == len(outcomes) and sorted(outcomes) == sorted(selector_ids or [])
             and hashlib.sha256(ids).hexdigest() == expected_ids
             and set(outcomes.values()) <= {"Passed", "Failed"})
    passed = sum(outcome == "Passed" for outcome in outcomes.values())
    status = "passed" if passed == len(rows) else "failed"
    _require((stages["test"]["exit_code"] == 0) == (status == "passed")
             and suite["status"] == status and suite["counts"] == {
                 "total": len(rows), "passed": passed, "executed": len(rows), "failed": len(rows)-passed})
    if status == "passed" and (root / "public" / "result.json").exists():
        from scripts.review_public_reproduction import evaluator_observation
        try:
            public["public_reproduction"] = evaluator_observation(root=root,dispatch=dispatch,
                dispatch_ref=result["dispatch_ref"],verdict_ref=result_ref,profile=profile,state=state,files=files)
        except (KeyError, TypeError, ValueError, OSError, ET.ParseError):
            public["public_reproduction"] = {"origin":"acceptance_public_reproduction","status":"unconfirmed"}
    return {**public, "status": status, "passed": passed, "total": len(rows), "trx_ref": suite["trx_ref"]}


def _repair_route(workspace, route_id, conversation, run_id, config):
    _require(re.fullmatch(r"route_[0-9a-f]{32}", route_id or ""))
    root = workspace / ".dsh-routing" / route_id
    _no_links(root)
    receipt = bridge.read_json_object(root / "conversation_receipt.json")
    result = _document(receipt["result_ref"], root / "result.json")
    request = _document(receipt["request_ref"], root / "request.json")
    dispatch = bridge.read_json_object(root / "dispatch.json")
    _require(result["route_id"] == route_id and request["conversation_id"] == result["conversation_id"] == conversation
             and result["request_ref"] == receipt["request_ref"] and result["preview_only"] is False
             and result["product_execution_started"] is True and result["product_result"]["run_id"] == run_id
             and result["decision"]["delivery_goal"] == "repair" and result["execution_config_path"] == config["path"]
             and dispatch["execution_config_ref"] == config)
    return request, result, dispatch


def _revision_baseline(state, native, run_root, run_ref, conversation_id, route_id):
    from src.mod_agent.repository_revision import validate_imported_revision
    from src.mod_agent.task_agent_execution import _read
    from src.mod_agent.task_agent_v2_reproduction_evidence import repair_observations

    try:
        lineage, parent = validate_imported_revision(state, state.contract["revision_ref"], native["imported_candidate_ref"])
        conversation = lineage["conversation_id"]
        _require(conversation_id is None or conversation_id == conversation)
        workspace = run_root.parent
        if lineage.get("revision_route_id"):
            _require(route_id is None or route_id == lineage["revision_route_id"])
            route_id = lineage["revision_route_id"]
        if route_id is None:
            matches = []
            for path in (workspace / ".dsh-routing").glob("route_*/dispatch.json"):
                _no_links(path)
                if bridge.read_json_object(path).get("execution_config_ref") == run_ref:
                    matches.append(path.parent.name)
            _require(len(matches) == 1)
            route_id = matches[0]
        current, route, dispatch = _repair_route(workspace, route_id, conversation, run_root.name, run_ref)
        parent_id, parent_route = lineage["parent_run_id"], lineage["parent_route_id"]
        previous, old_route, _ = _repair_route(workspace, parent_route, conversation, parent_id, lineage["parent_execution_config_ref"])
        product_request = _document(dispatch["product_request_ref"], workspace / ".dsh-routing" / route_id / "product_request.json")
        _require(current["revise_run_id"] == parent_id and current["explicit_repository_goal"] == "repair"
                 and product_request["routing_request_ref"] == route["request_ref"]
                 and product_request["revision"] == {k:v for k,v in lineage.items()
                     if k not in {"new_run_id","new_request_id","new_intent_sha256"}}
                 and read_bound_json(route["product_result"]["task_agent_execution_ref"]) == native
                 and current["repository_workspace"] == (previous.get("ordinary_workspace") or previous.get("repository_workspace"))
                 and old_route["product_result"]["task_agent_execution_ref"] == lineage["parent_native_execution_ref"])
        profile = CSharpRepositoryProfile(lineage["profile_ref"])
        for selected in (state,parent):
            manifest = selected.load(selected.contract["baseline_manifest_ref"])
            _require(canonical_hash(profile.bind_initial_source(manifest["source_root"])) == lineage["source_manifest_sha256"])
        previous_native = read_bound_json(lineage["parent_native_execution_ref"])
        projection = repair_observations(parent, previous_native, run_root=parent.store_root.parent,
                                         reader=lambda ref: _read(ref, parent.store_root), baseline_only=True)["before"]
        if projection.get("status") == "not_observed":
            return None
        # 为什么要有它：仅复用父任务的实际故障基线，父候选的产物不能佐证本次修改。
        _require(projection.get("status") == "observed" and projection.get("command_started") is True
                 and projection.get("source_revision_ref") == lineage["parent_baseline_ref"])
        return {k:projection[k] for k in ("status","operation","result","reports","receipt_ref","source_revision_ref","command_started")} | {
            "origin":"parent_repair_before","run_id":parent_id,"route_id":parent_route,
            "repair_baseline_ref":state.contract["baseline_manifest_ref"]}
    except (KeyError, TypeError, ValueError, OSError):
        return {"status":"unconfirmed","origin":"parent_repair_before"}


def _historical_baseline(state, run_root, run_ref, conversation_id, route_id):
    from scripts.dsh_request_routing import _explanation_repair_request, _verified_investigation
    from src.mod_agent.planning.clarification_state import read_reference

    if not conversation_id or not re.fullmatch(r"route_[0-9a-f]{32}", route_id or ""):
        return None
    workspace = run_root.parent
    routing_root = workspace / ".dsh-routing" / route_id
    _no_links(routing_root)
    try:
        receipt = bridge.read_json_object(routing_root / "conversation_receipt.json")
        route = _document(receipt["result_ref"], routing_root / "result.json")
        request = _document(receipt["request_ref"], routing_root / "request.json")
        dispatch = bridge.read_json_object(routing_root / "dispatch.json")
        _require(route["route_id"] == route_id and request["conversation_id"] == route["conversation_id"] == conversation_id
                 and route["request_ref"] == receipt["request_ref"] and route["preview_only"] is False
                 and route["product_execution_started"] is True and route["product_result"]["run_id"] == run_root.name
                 and dispatch["execution_config_ref"] == run_ref and (request.get("ordinary_message") is True
                 or request.get("background_origin_run_id") == route.get("decision", {}).get("target_id")))
        bindings = request["bindings"]
        origin = bindings.get("active_explanation")
        if not origin or route.get("decision", {}).get("target_id") != origin["run_id"]:
            return None
        old_run = origin["run_id"]
        old_request = read_reference(origin["request_ref"], workspace)
        _require(old_request["conversation_id"] == conversation_id and
                 (old_request.get("ordinary_workspace") or old_request.get("repository_workspace")) ==
                 (request.get("ordinary_workspace") or request.get("repository_workspace")))
        _document(bindings["active_configuration_ref"], workspace / ".dsh-inputs" / old_run / "execution.json")
        bridge._verify_ref(bindings["active_result_ref"], root=workspace / old_run)
        old_result = read_reference(bindings["active_result_ref"], workspace)
        _, description = bridge._task_run_intent(run_ref)
        _require(description == dispatch["literal_description"] == _explanation_repair_request(
            request["description"], bindings, workspace))
        completed, explanation, observation = _verified_investigation(bindings["active_configuration_ref"], old_result, origin)
        old_state = TaskAgentV2State(workspace / old_run / "a", old_result["task_agent_outcome"]["task_contract_ref"])
        if (completed.status != "blocked" and explanation.get("verification_status") != "verified"
                or observation.get("status") != "observed"):
            return None
        # 为什么要有它：另一次任务使用不同快照引用，同一仓库名不能证明源码与复现配置仍然相同。
        old_baseline = old_state.contract["baseline_manifest_ref"]
        new_baseline = state.contract["baseline_manifest_ref"]
        _require((completed.status == "blocked" or explanation["source_revision_ref"] == old_baseline)
                 and observation["source_revision_ref"] == old_baseline
                 and old_state.load(old_baseline)["files"] == state.load(new_baseline)["files"]
                 and old_state.contract["execution_profile_ref"]["sha256"] == state.contract["execution_profile_ref"]["sha256"])
        read_bound_json(old_state.contract["execution_profile_ref"])
        read_bound_json(state.contract["execution_profile_ref"])
        prior = {"status": "observed", "run_id": old_run, "source_revision_ref": old_baseline,
            "repair_baseline_ref": new_baseline, "operation": observation["operation"], "result": observation["result"],
            "reports": observation["reports"], "receipt_ref": observation["receipt_ref"]}
        if completed.status == "explained" and explanation.get("answer") and explanation.get("evidence"):
            prior["investigation"] = {"answer": explanation["answer"], "evidence": [
                {"path": row["path"], "line_window": row["line_window"]} for row in explanation["evidence"]]}
        return prior
    except (KeyError, TypeError, ValueError, OSError):
        return {"status": "unconfirmed"}


def review(*, execution_config, workspace, run_id, registration_path=None, registration_sha256=None,
           conversation_id=None, route_id=None, candidate_ref=None):
    from src.mod_agent.task_agent_v2_reproduction_evidence import _reports_intact, repair_observations

    run_ref = bridge._file_ref(Path(execution_config))
    selected, bound_id, _, run_root, store = bridge._task_run_location(run_ref)
    _, options = bridge._configuration_arguments(str(selected))
    workspace = Path(workspace).resolve(strict=True)
    _require(run_id == bound_id and workspace == Path(options["--target-project"]).resolve(strict=True))
    result = bridge.read_json_object(run_root / "run_result.json")
    bridge._completed_task_run(run_ref, result)
    card = result.get("repair_review")
    if not card or card.get("schema") != "repository-repair-review.v1":
        raise ValueError("REPOSITORY_REVIEW_CANDIDATE_UNAVAILABLE")
    outcome = result["task_agent_outcome"]
    native_ref = outcome["execution_ref"]
    bridge._verify_ref(native_ref, root=store)
    native = read_bound_json(native_ref)
    state = TaskAgentV2State(store, native["task_contract_ref"])
    _require(native["run_id"] == card["run_id"] == run_id and state.current_candidate_ref ==
             native["candidate_ref"] == outcome["candidate_ref"] == card["candidate_ref"] and card["native_execution_ref"] == native_ref)
    candidate = state.validate_candidate(state.current_candidate_ref)
    _require(candidate["candidate_source_id"] == card["candidate_source_id"])
    historical = candidate_ref is not None and candidate_ref != state.current_candidate_ref
    if historical:
        entry = next((v for v in card.get("previous_candidates", []) if v["candidate_ref"] == candidate_ref), None)
        parent = candidate["parent_revision_ref"]
        while entry and parent != candidate_ref and parent != state.contract["baseline_manifest_ref"]:
            parent = state.validate_candidate(parent)["parent_revision_ref"]
        _require(entry and parent == candidate_ref)
        candidate = state.validate_candidate(candidate_ref)
        _require(entry["candidate_source_id"] == candidate["candidate_source_id"])
        checked = None
        for row in reversed(native["completed_tool_records"]):
            if row["name"] != "candidate_check" or (row.get("effective_arguments") or {}).get("candidate_ref") != candidate_ref:
                continue
            value = _read(row["result_ref"], store)
            checked = (value.get("value") or {}).get("check_ref")
            if checked:
                break
        status = "not_observed"
        if checked:
            check = state.load(checked)
            _require(check["candidate_ref"] == candidate_ref and check["candidate_source_id"] == candidate["candidate_source_id"])
            status = check["report"]["status"]
        card = {**card, **entry, "unified_diff": None, "historical_candidate": True,
                "check_ref": checked, "public_check_status": status,
                "reports": repair_observations(state, native, run_root=run_root, reader=lambda r: _read(r,store),
                                                candidate_ref=candidate_ref)}
    diff = card["diff_ref"]
    retained = _document(diff, store / "v2" / "review-diff" / (diff["sha256"] + ".json"))
    _require(retained["candidate_ref"] == card["candidate_ref"] and
             retained["baseline_ref"] == state.contract["baseline_manifest_ref"] and
             (card["unified_diff"] is None or retained["unified_diff"] == card["unified_diff"]))
    if historical and len(retained["unified_diff"].encode("utf-8")) <= 16384:
        card["unified_diff"] = retained["unified_diff"]
    for observation in card["reports"].values():
        _require(_reports_intact(observation, run_root))
    acceptance = {"status": "not_registered"}
    if registration_path is not None and not historical:
        descriptor = _document({"path": registration_path, "sha256": registration_sha256}, registration_path)
        _require(descriptor["schema"] == "repository-external-review.v1" and Path(descriptor["workspace"]).resolve() == workspace)
        acceptance = _independent_receipt(descriptor, run_ref, native_ref, state, candidate, workspace, run_id)
    if state.contract.get("revision_ref"):
        history = (_revision_baseline(state,native,run_root,run_ref,conversation_id,route_id)
                   if card["reports"]["before"].get("status") == "not_observed" else None)
    else:
        history = _historical_baseline(state, run_root, run_ref, conversation_id, route_id) if route_id else None
    # 为什么要有它：旧回执仍能展示新的审阅结构，按当前候选重新计算，历史原件可继续复核。
    details = describe_candidate(state, candidate)
    if native.get("stage_ledger_ref") and not historical:
        ledger = state.load(native["stage_ledger_ref"])
        _require(ledger["schema"] == "repository-stage-ledger.v2" and ledger["task_contract_ref"] == state.contract_ref
                 and ledger["revision_ref"] == card["candidate_ref"])
        details["stages"] = ledger["stages"]
    return {"review": {**card, "maintainer": details}, "independent": acceptance,
            "historical_baseline": history, "read_only": True}


def review_chat(*, template, workspace, conversation_id, run_id=None, **options):
    from src.mod_agent.planning.clarification_state import ClarificationState, digest
    _, config = bridge._configuration_arguments(str(template))
    target = Path(workspace).resolve(strict=True)
    _require(target == Path(config["--target-project"]).resolve(strict=True))
    if run_id is not None:
        _require(re.fullmatch(r"dsh_[a-f0-9]{32}",run_id))
    ledger = Path(config["--workspace-root"]).resolve(strict=True)
    roots=ledger/".dsh-routing"/"conversations"
    key=digest(conversation_id)
    _no_links(roots/key[:32]/"session.identity")
    _no_links(roots/key/"session.identity")
    session = ClarificationState(workspace=ledger, conversation_id=conversation_id, turn_id="read-only",
                                 clarification_for=None, request={},create=False)
    _no_links(session.root)
    claims = []
    for path in session.root.glob("*.json"):
        _no_links(path)
        claims.append(session._read_claim(path))
    claims.sort(key=lambda item:item["created_ns"],reverse=True)
    for claim in claims:
        try:
            route = session.replay(claim)
        except ValueError as error:
            if run_id is not None and str(error) == "CLARIFICATION_TURN_IN_PROGRESS_OR_INTERRUPTED":
                continue
            raise
        product = route.get("product_result") or {}
        bound = product.get("run_id")
        if (not bound or run_id is not None and bound != run_id or route.get("decision",{}).get("delivery_goal") != "repair"
                or route.get("preview_only") is not False or route.get("product_execution_started") is not True):
            continue
        _require(re.fullmatch(r"dsh_[a-f0-9]{32}",bound))
        original = bridge._file_ref(ledger/".dsh-inputs"/bound/"execution.json")
        request, _, _ = _repair_route(ledger,claim["route_id"],conversation_id,bound,original)
        _require((request.get("ordinary_workspace") or request.get("repository_workspace")) == str(target))
        value=review(execution_config=original["path"],workspace=target,run_id=bound,
                     conversation_id=conversation_id,route_id=claim["route_id"],**options)
        return {**value,"conversation_id":conversation_id,"route_id":claim["route_id"]}
    raise ValueError("REPOSITORY_REVIEW_TASK_NOT_IN_CHAT")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--execution-config")
    source.add_argument("--template")
    parser.add_argument("--workspace",required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--registration-path")
    parser.add_argument("--registration-sha256")
    parser.add_argument("--route-id")
    parser.add_argument("--conversation-id")
    parser.add_argument("--candidate-ref")
    try:
        args=vars(parser.parse_args())
        template=args.pop("template")
        if template:
            _require(not args.pop("execution_config") and not args.pop("route_id") and args.get("conversation_id"))
            value=review_chat(template=template, **args)
        else:
            _require(args.get("run_id"))
            value=review(**args)
        print(json.dumps(value, ensure_ascii=False))
    except (KeyError, ValueError, TypeError, OSError, ET.ParseError) as error:
        reason = str(error)
        print(json.dumps({"error":reason if reason.startswith("REPOSITORY_REVIEW_") else "REPOSITORY_REVIEW_EVIDENCE_UNAVAILABLE"}))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
