"""Black-box tool-catalog and custody checks through a registered repository TaskRun.

The model and compiler processes have deterministic substitutes. Repository contracts,
JSON calls at the Ollama HTTP boundary, candidate storage, and handoff are real.
"""
import hashlib
import json
from pathlib import Path

import pytest

from src.mod_agent.model_qualification import read_bound_json
from tests.unit.test_navigation_task_run_entry import controlled_entry
from tests.unit.test_navigation_task_run_entry import repository_workspace as repository_workspace

_REPRODUCTION = {"kind": "dotnet_console", "operation": "Generate Markdown reports", "project_path": "tests/Tests.csproj",
    "assembly_name": "Tests", "arguments": ["{artifacts_dir}"], "measurement": "MeasureDouble",
    "reports": [{"path": "results/double-github.md", "format": "github_markdown"},
                {"path": "results/double-atlassian.md", "format": "atlassian_markdown"}]}


def _controlled_reproduction_process(monkeypatch, *, condition="observed"):
    launches = []

    def process(argv, *, cwd, output, **_kwargs):
        launches.append(output.name)
        if output.name == "restore" and condition == "build_failed":
            return {"status": "exited", "started": True, "exit_code": 1}
        if output.name == "build":
            project = cwd / _REPRODUCTION["project_path"]
            assembly = project.parent / "bin/Release/net7.0/Tests.dll"
            assembly.parent.mkdir(parents=True, exist_ok=True)
            assembly.write_bytes(b"controlled reproduction assembly")
            capture = next(arg.split("=", 1)[1] for arg in argv if arg.startswith("-p:RepositoryTestOutputs="))
            Path(capture).write_text(f"{project}|{assembly}|Release|net7.0|\n", encoding="utf-8")
        if output.name == "operation":
            if condition == "unknown":
                return {"status": "timed_out", "started": True, "exit_code": 1}
            report = Path(argv[-1]) / _REPRODUCTION["reports"][1]["path"]
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text("{noformat}\nControlled exporter\n{noformat}\n||Method||Mean||Error||\n"
                              "| MeasureDouble | 10.3 μs | NA |\n", encoding="utf-8")
        return {"status": "exited", "started": True, "exit_code": 0}

    monkeypatch.setattr("src.service_layer.execute.execute_process", process)
    return launches


def _explain_export_request():
    return ("Why did the configured operation generate only one report?", {
        "action": "modify_project", "target_id": "configured_project", "project_name": "",
        "clarification": "", "delivery_goal": "explain",
    })


@pytest.mark.parametrize(("entry", "description", "source_only"), [
    ("ordinary", "请调查报告为什么少了一份，只看源码，不要执行命令。", True),
    ("command", "Inspect the export code without running any commands.", True),
    ("explicit", "请调查报告为什么少了一份，不跑构建或测试。", True),
    ("ordinary", "请调查报告为什么少了一份，不要修改文件。", False),
], ids=["ordinary-source-only", "repo-without-commands", "explicit-no-sdk", "preserve-source"])
def test_user_can_narrow_an_authorized_reproduction_to_source(repository_workspace, monkeypatch, entry, description, source_only):
    from scripts import dsh_request_routing, dsh_run_request

    launches = _controlled_reproduction_process(monkeypatch)
    source_ref = None
    workspace = str(repository_workspace / "source")
    route_options = {"ordinary_message": True, "ordinary_workspace": workspace} if entry == "ordinary" else {
        "repository_workspace": workspace}
    if entry == "explicit":
        route_options["explicit_repository_goal"] = "explain"
    original_route = dsh_request_routing.run_natural_request
    monkeypatch.setattr(dsh_request_routing, "run_natural_request",
        lambda **options: original_route(**options, **route_options, conversation_id="source-limit", turn_id="investigate"))

    def decide(turn, _current, last):
        nonlocal source_ref
        if turn == 1:
            return "Read", {"path": "Library/Arithmetic.cs"}
        if turn == 2:
            source_ref = last["source_view_ref"]
        if (turn == 2 and not source_only) or last.get("code") == "TASK_AGENT_REPRODUCTION_NOT_ATTEMPTED":
            return "Run", {"target": "repro"}
        return "SubmitExplanation", {"answer": "The method returns its input.", "evidence_refs": [source_ref]}

    result, requests = controlled_entry(repository_workspace, monkeypatch, tool_surface="intent-v2",
        public_reproduction=_REPRODUCTION, next_action=decide, routed_request=(description, _explain_export_request()[1]))
    assert result["status"] == "explained", result
    assert all(("Run" in {tool["function"]["name"] for tool in request["tools"]}) == (not source_only)
               for request in requests)
    assert launches == ([] if source_only else ["restore", "build", "operation"])
    assert result["product_result"]["explanation"]["verification_status"] == ("unverified" if source_only else "verified")
    config_path = Path(result["execution_config_path"])
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert ("--allow-build" in config["arguments"]) == (not source_only)
    assert "--allow-build" in json.loads((repository_workspace / "execution.json").read_text(encoding="utf-8"))["arguments"]
    intent = read_bound_json(config["task_run_intent_ref"])
    assert intent["intent"] == description
    if source_only:
        assert intent["source_only_user_excerpt"] and intent["source_only_user_excerpt"] in description
        config["arguments"].append("--allow-build")
        changed_path = config_path.with_name("broader-execution.json")
        changed_path.write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(ValueError, match="DSH_INVESTIGATION_EXECUTION_SCOPE_CHANGED"):
            dsh_run_request.build_product_argv(execution_config=str(changed_path), description=description)
    else:
        assert "source_only_user_excerpt" not in intent


def test_resumed_investigation_keeps_source_only_permission(repository_workspace, monkeypatch):
    from scripts import dsh_run_request

    launches = _controlled_reproduction_process(monkeypatch)

    def decide(turn, current, last):
        if turn <= 4:
            return "source_search", {"parent_revision_ref": current["current_revision_ref"],
                "root_id": "target", "path_prefix": "Library/Arithmetic.cs", "query": "NoMatchingArithmeticSymbol"}
        if turn == 5:
            return "source_read", {"path": "Library/Arithmetic.cs"}
        return "submit_explanation", {"answer": "The method returns its input.", "evidence_refs": [last["source_view_ref"]]}

    result, requests = controlled_entry(repository_workspace, monkeypatch, tool_surface="legacy",
        public_reproduction=_REPRODUCTION, next_action=decide,
        routed_request=("Investigate the export. Do not run commands.", _explain_export_request()[1]))
    assert result["status"] == "suspended" and len(requests) == 4
    run_id = result["product_result"]["run_id"]
    resumed = dsh_run_request.advance_task(execution_config=str(repository_workspace / "execution.json"), run_id=run_id)
    assert resumed["status"] == "explained" and resumed["run_id"] == run_id, resumed
    assert resumed["explanation"]["verification_status"] == "unverified"
    assert len(requests) == 6 and launches == []
    assert all("Run" not in {tool["function"]["name"] for tool in request["tools"]} for request in requests)


@pytest.mark.parametrize("surface", ["legacy", "intent-v2"])
@pytest.mark.parametrize("skip_repro", [False, True], ids=["autonomous", "reminded"])
def test_natural_explanation_verifies_delivered_registered_reproduction(repository_workspace, monkeypatch, surface, skip_repro):
    launches = _controlled_reproduction_process(monkeypatch)
    modern = surface == "intent-v2"
    submission = "SubmitExplanation" if modern else "submit_explanation"
    source_ref = None
    submitted = "The operation generated a single Atlassian report."

    def decide(turn, current, last):
        nonlocal source_ref
        assert current["delivery_goal"] == "explain"
        if turn == 1:
            return ("Read" if modern else "source_read"), {"path": "Library/Arithmetic.cs"}
        if turn == 2:
            source_ref = last["path"] if modern else last["source_view_ref"]
            return (submission, {"answer": submitted, "evidence_refs": [source_ref]}) if skip_repro else ("Run", {"target": "repro"})
        if skip_repro and turn == 3:
            assert last["code"] == "TASK_AGENT_REPRODUCTION_NOT_ATTEMPTED", last
            assert not launches
            return "Run", {"target": "repro"}
        assert last["version_ref"] == current["current_revision_ref"]
        assert [row["name"] for row in last["reports"]] == ["double-atlassian.md"]
        return submission, {"answer": submitted, "evidence_refs": [source_ref]}

    routed_request = _explain_export_request()
    result, requests = controlled_entry(repository_workspace, monkeypatch, tool_surface=surface, next_action=decide,
                                       public_reproduction=_REPRODUCTION, routed_request=routed_request)
    assert result["status"] == "explained", result.get("product_result", {}).get("reason")
    assert launches == ["restore", "build", "operation"]
    assert len(requests) == 3 + int(skip_repro)
    menu = {tool["function"]["name"]: tool["function"] for tool in requests[0]["tools"]}
    assert menu["Run"]["parameters"]["properties"]["target"]["enum"] == ["repro"]
    assert not menu.keys() & {"Edit", "candidate_submit", "Check", "candidate_check", "PrepareProbe", "experiment_run"}
    assert any(routed_request[0] in row["content"] for row in requests[0]["messages"] if row["role"] == "user")
    product = result["product_result"]
    explanation = product["explanation"]
    assert [row["path"] for row in explanation["evidence"]] == ["Library/Arithmetic.cs"]
    assert explanation["evidence_refs"] == [explanation["evidence"][0]["source_view_ref"]]
    assert explanation["verification_status"] == "verified"
    assert read_bound_json(product["explanation_ref"]) == explanation
    evidence = explanation["reproduction"]
    assert evidence["attempted"] is True and evidence["command_started"] is True
    assert evidence["feedback_delivered"] is True
    assert evidence["initiator"] == ("reminded" if skip_repro else "autonomous")
    report, = evidence["reports"]
    artifact = report["artifact_ref"]
    contents = Path(artifact["path"]).read_bytes()
    assert b"MeasureDouble" in contents and hashlib.sha256(contents).hexdigest() == artifact["sha256"]
    assert evidence["source_revision_ref"] == explanation["source_revision_ref"]
    terminal = read_bound_json(product["outcome_summary_ref"])["outcome"]["result"]["terminal"]
    assert terminal["verification_status"] == "verified"
    assert terminal["reproduction"]["initiator"] == evidence["initiator"]
    assert product["task_agent_outcome"]["candidate_ref"] is None
    assert product["actual_write_performed"] is False


@pytest.mark.parametrize(("condition", "allow_build", "command_started"), [
    ("observed", False, None), ("build_failed", True, False), ("unknown", True, None),
], ids=["unauthorized", "failed-to-build", "outcome-unknown"])
def test_explanation_keeps_missing_reproduction_evidence_unverified(
    repository_workspace, monkeypatch, condition, allow_build, command_started,
):
    launches = _controlled_reproduction_process(monkeypatch, condition=condition)
    source_ref = None

    def decide(turn, _current, last):
        nonlocal source_ref
        if turn == 1:
            return "Read", {"path": "Library/Arithmetic.cs"}
        if turn == 2:
            source_ref = last["source_view_ref"]
            if allow_build:
                return "Run", {"target": "repro"}
        else:
            assert last["status"] == condition
        return "SubmitExplanation", {"answer": "The source returns its input.", "evidence_refs": [source_ref]}

    result, requests = controlled_entry(repository_workspace, monkeypatch, tool_surface="intent-v2", next_action=decide,
        public_reproduction=_REPRODUCTION, routed_request=_explain_export_request(), allow_build=allow_build)
    assert result["status"] == "explained", result.get("product_result", {}).get("reason")
    explanation = result["product_result"]["explanation"]
    assert explanation["verification_status"] == "unverified"
    assert explanation["verification_label"] == "实际行为未验证"
    evidence = explanation["reproduction"]
    assert evidence["attempted"] is allow_build
    assert evidence["command_started"] is command_started
    assert evidence["feedback_delivered"] is allow_build
    menu = {tool["function"]["name"] for tool in requests[0]["tools"]}
    assert ("Run" in menu) is allow_build
    assert len(requests) == 2 + int(allow_build)
    assert launches == ({"build_failed": ["restore"], "unknown": ["restore", "build", "operation"]}.get(condition, []))


def test_stopped_explanation_returns_verified_report_but_no_answer(repository_workspace, monkeypatch):
    from src.mod_agent.task_agent_v2_handoff import TaskAgentPatchOutcomeV2
    from src.mod_agent.task_agent_v2_reproduction_evidence import stopped_explanation_observation

    _controlled_reproduction_process(monkeypatch)
    def decide(turn, _current, _last):
        if turn == 1:
            return "Run", {"target": "repro"}
        return "Read", {"path": "absent/Arithmetic.cs"}

    route, _ = controlled_entry(repository_workspace, monkeypatch, tool_surface="intent-v2", next_action=decide,
        public_reproduction=_REPRODUCTION, routed_request=_explain_export_request())
    product = route["product_result"]
    assert product["status"] == "blocked" and "explanation" not in product, product.get("blockers")
    observation = product["partial_reproduction"]
    assert observation["result"] == "Generated 1 report." and observation["feedback_delivered"] is True
    report, = observation["reports"]
    assert report["name"] == "double-atlassian.md"
    path = Path(report["artifact_ref"]["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == report["artifact_ref"]["sha256"]
    path.write_bytes(b"changed since task finished")
    outcome = TaskAgentPatchOutcomeV2(**product["task_agent_outcome"])
    assert stopped_explanation_observation(outcome, run_root=product["run_root"],
        store_root=Path(outcome.execution_ref["path"]).parents[1]) is None


@pytest.mark.parametrize("scope", ["same_problem", "new_problem", "other_conversation", "changed_report",
                                   "after_clarification", "after_explicit", "after_stopped_observation"])
def test_ordinary_repair_retains_only_authorized_explanation_context(repository_workspace, monkeypatch, scope):
    from scripts import dsh_request_routing as routing, dsh_run_request as bridge
    from tests.unit.test_dsh_request_routing import Model, OrdinaryModel, invoke

    _controlled_reproduction_process(monkeypatch)
    source_ref = None
    old_answer = "This historical explanation is not the new repair instruction."
    original, explain = _explain_export_request()
    conversation = {"ordinary_message": True, "ordinary_workspace": str(repository_workspace / "source"),
                    "conversation_id": "bound-repo"}
    run_natural_request = routing.run_natural_request

    def decide(turn, _state, last):
        nonlocal source_ref
        if turn == 1:
            return "Read", {"path": "Library/Arithmetic.cs"}
        if turn == 2:
            source_ref = last["source_view_ref"]
            return "Run", {"target": "repro"}
        if scope == "after_stopped_observation":
            return "Read", {"path": "missing/file.cs"}
        return "SubmitExplanation", {"answer": old_answer, "evidence_refs": [source_ref]}

    first_note = "The result folder is missing one output."
    old_question = "Would you like an investigation of the missing output?"
    def route_first(**options):
        if scope == "after_explicit":
            return run_natural_request(**options, repository_workspace=conversation["ordinary_workspace"],
                conversation_id=conversation["conversation_id"], turn_id="explicit")
        if scope == "after_clarification":
            note = {**options, "description": first_note,
                    "llm": OrdinaryModel({"scope": "uncertain", "intent": "clarify", "text": old_question})}
            pending = run_natural_request(**note, **conversation, turn_id="note")
            assert pending["status"] == "needs_clarification"
            return run_natural_request(**options, **conversation, turn_id="explain", clarification_for=pending["route_id"])
        return run_natural_request(**options, **conversation, turn_id="explain")

    with monkeypatch.context() as first_entry:
        first_entry.setattr(routing, "run_natural_request", route_first)
        first, _ = controlled_entry(repository_workspace, monkeypatch, tool_surface="intent-v2", next_action=decide,
            public_reproduction=_REPRODUCTION, routed_request=(original, explain))
    assert first["status"] == ("blocked" if scope == "after_stopped_observation" else "explained"), first
    prior_run = first["product_result"]["run_id"]
    template = repository_workspace / "execution.json"
    source = repository_workspace / "source" / "Library/Arithmetic.cs"
    source.write_bytes(b"// current checkout\n" + source.read_bytes())
    calls = []

    def product(argv):
        calls.append(argv)
        print(json.dumps({"status": "blocked", "run_id": argv[argv.index("--run-id") + 1]}))
        return 2

    if scope == "changed_report":
        artifact = first["product_result"]["explanation"]["reproduction"]["reports"][0]["artifact_ref"]
        Path(artifact["path"]).write_text("different output", encoding="utf-8")
    elif scope == "other_conversation":
        conversation["conversation_id"] = "different-conversation"
    description = "请修复构建脚本的打包目录问题" if scope == "new_problem" else "那就帮我修"
    repair = {**explain, "target_id": "configured_project" if scope == "new_problem" else prior_run,
              "delivery_goal": "repair"}
    client = Model(repair)
    if scope == "other_conversation":
        client = OrdinaryModel({"intent": "repair", "text": description, "target_id": prior_run})
    followup = invoke(template, client, description=description, **conversation, turn_id="repair",
                      active_run_id=prior_run, parent_execution_config=first["execution_config_path"],
                      product_executor=product)
    route_context = json.loads(client.calls[0][0][1].content)["context"]
    if scope in {"other_conversation", "changed_report"}:
        reason = "TASK_INTENT_ORDINARY_DELEGATION_INVALID" if scope == "other_conversation" else "DSH_NEW_PROJECT_REFERENCE_CHANGED"
        assert followup["reason"] == reason, followup
        assert not followup["product_owner_invoked"] and not calls
        if scope == "other_conversation":
            assert "active_explanation" not in route_context and not route_context["tasks"]
        return
    assert route_context["active_explanation"]["run_id"] == prior_run
    proof = followup["intent_provenance"]["ordinary_delegation"]
    assert proof["followup"] == ("repair_other" if scope == "new_problem" else "repair_previous")
    assert followup["product_execution_started"], followup
    assert len(calls) == 1
    argv, = calls
    assert argv[argv.index("--run-id") + 1] != prior_run
    assert argv[argv.index("--target-project") + 1] == str(source.parents[1])
    assert argv[argv.index("--delivery-goal") + 1] == "repair"
    if scope == "new_problem":
        assert argv[-1] == description
    else:
        assert description in argv[-1] and original in argv[-1] and "double-atlassian.md" in argv[-1]
        prompt = json.loads(argv[-1].split("\n", 1)[1])["historical_explanation"]
        if scope == "after_stopped_observation":
            assert prompt["investigation_status"] == "stopped_with_observation"
            assert "previously_read_source" not in prompt
        else:
            cited = first["product_result"]["explanation"]["evidence"][0]
            assert prompt["previously_read_source"] == [{"path": cited["path"], "lines": cited["line_window"],
                                                         "file_sha256": cited["file_sha256"]}]
        if scope == "after_clarification":
            assert first_note in argv[-1] and old_question not in argv[-1]
    assert old_answer not in argv[-1] and "--allow-source-disclosure" not in argv
    assert source.read_bytes().startswith(b"// current checkout\n")
    _, selected = bridge._configuration_arguments(followup["execution_config_path"])
    assert selected["--delivery-goal"] == "repair"


def test_explanation_finishes_with_no_budget_for_reproduction(repository_workspace, monkeypatch):
    launches = _controlled_reproduction_process(monkeypatch)

    def decide(turn, _current, last):
        if turn == 1:
            return "source_read", {"path": "Library/Arithmetic.cs"}
        assert turn == 2
        return "submit_explanation", {"answer": "The source returns its input.",
                                      "evidence_refs": [last["source_view_ref"]]}

    result, requests = controlled_entry(repository_workspace, monkeypatch, next_action=decide,
        public_reproduction=_REPRODUCTION, routed_request=_explain_export_request(),
        meter_decisions=False, model_calls=2)
    assert result["status"] == "explained", result.get("product_result", {}).get("reason")
    assert len(requests) == 2 and not launches
    explanation = result["product_result"]["explanation"]
    assert explanation["verification_label"] == "实际行为未验证"
    assert explanation["reproduction"]["attempted"] is False


def test_resuming_an_explanation_keeps_its_single_reproduction_reminder(repository_workspace, monkeypatch):
    from scripts import dsh_run_request as bridge
    from src.mod_agent.domain.full_project_compilation import _ref

    launches = _controlled_reproduction_process(monkeypatch)
    source_ref = None

    def decide(turn, _current, last):
        nonlocal source_ref
        if turn == 1:
            return "source_read", {"path": "Library/Arithmetic.cs"}
        if turn == 2:
            source_ref = last["source_view_ref"]
        if 3 <= turn <= 6:
            if turn == 3:
                assert last["code"] == "TASK_AGENT_REPRODUCTION_NOT_ATTEMPTED"
            return "source_search", {"query": "UnmatchedType", "path_prefix": "Library/Arithmetic.cs"}
        assert turn in {2, 7}
        return "submit_explanation", {"answer": "The source returns its input.", "evidence_refs": [source_ref]}

    routed, requests = controlled_entry(repository_workspace, monkeypatch, next_action=decide,
        public_reproduction=_REPRODUCTION, routed_request=_explain_export_request())
    assert routed["status"] == "suspended" and len(requests) == 6
    paused = routed["product_result"]
    completed = bridge.execute_task_run(bridge.ResumeTaskRun(
        run_ref=_ref(Path(routed["execution_config_path"])), resume_ref=paused["resume_ref"],
    ))
    assert isinstance(completed, bridge.TaskRunExplained) and completed.run_id == paused["run_id"]
    assert len(requests) == 7 and not launches
    assert completed.explanation["verification_label"] == "实际行为未验证"
    assert completed.explanation["reproduction"]["attempted"] is False
    assert completed.explanation["reproduction"]["initiator"] == "none"
    manifest = read_bound_json(completed.evidence_bundle_ref)
    terminal = read_bound_json(manifest["terminal_record"])
    execution = read_bound_json(terminal["task_agent_outcome"]["execution_ref"])
    loop = read_bound_json(terminal["task_agent_outcome"]["loop_result_ref"])
    assert len([row for row in execution["completed_tool_records"] if row["name"] == "submit_explanation"]) == 1
    assert sum(row.get("result", {}).get("output", {}).get("code") == "TASK_AGENT_REPRODUCTION_NOT_ATTEMPTED"
               for row in loop["call_records"].values()) == 1


@pytest.mark.parametrize("surface", ["legacy", "intent-v2"])
@pytest.mark.parametrize("native_id", [None, "reused-reproduction-id"])
def test_reproduction_observes_both_source_revisions(repository_workspace, monkeypatch, surface, native_id):
    from src.mod_agent.task_agent_v2_experiments import TaskAgentExperiments

    runs = []
    path = "Library/Arithmetic.cs"
    code = "public static class Arithmetic { public static int Double(int value) => value * 2; }"

    def run(experiments, *, source_revision_ref, operation_id, model_origin, dispatch_binding):
        assert experiments.state.current_revision_ref == source_revision_ref
        assert read_bound_json(dispatch_binding["request_ref"])["messages"][-1]["content"]["current_task_state"][
            "current_revision_ref"] == source_revision_ref
        assert dispatch_binding["authority_ref"] and dispatch_binding["resource_policy_ref"]
        assert dispatch_binding["model_call_budget"]["policy"] == "meter_only"
        runs.append((source_revision_ref, operation_id, model_origin["arguments_ref"]))
        return {"version_ref": source_revision_ref, "command_started": True, "status": "completed",
                "report_count": len(runs)}

    monkeypatch.setattr(TaskAgentExperiments, "public_reproduction_run", run, raising=False)

    def decide(turn, current, last):
        revision = current["current_revision_ref"]
        if turn in {1, 4}:
            notes = {"why": "Compare the current output", "expect": "Reports from this revision"} if surface == "intent-v2" else {}
            return "Run", {"target": "repro", **notes}
        if turn == 2:
            assert last["report_count"] == 1 and last["version_ref"] == revision
            return ("Read", {"path": path}) if surface == "intent-v2" else ("source_read", {"path": path})
        if turn == 3:
            if surface == "intent-v2":
                return "Edit", {"path": path, "start_line": 1, "end_line": 1, "text": code}
            return "candidate_submit", {"edits": [{"source_view_ref": last["source_view_ref"],
                "line_range": {"start_line": 1, "line_count": 1}, "after_text": code}]}
        if turn == 5:
            assert last["report_count"] == 2 and last["version_ref"] == revision
            return ("Check", {}) if surface == "intent-v2" else ("candidate_check", {})
        assert turn == 6 and last["status"] == "passed"
        return ("RequestReview", {}) if surface == "intent-v2" else ("finish", {})

    result, requests = controlled_entry(repository_workspace, monkeypatch, next_action=decide,
        tool_surface=surface, public_reproduction=_REPRODUCTION, reproduction_native_id=native_id)
    manifest = read_bound_json(result.evidence_bundle_ref)
    terminal = read_bound_json(manifest["terminal_record"])
    outcome = terminal["task_agent_outcome"]
    loop = read_bound_json(outcome["loop_result_ref"]) if outcome.get("loop_result_ref") else {}
    assert result.status == "awaiting_delivery" and len(requests) == 6, (
        len(requests), loop.get("termination"), outcome.get("termination"))
    assert len(runs) == 2
    assert runs[0][0] != runs[1][0] and runs[0][1] != runs[1][1]
    assert all(read_bound_json(ref) == {"target": "repro"} for _, _, ref in runs)
    menu = {tool["function"]["name"]: tool["function"] for tool in requests[0]["tools"]}
    assert "repro" in menu["Run"]["parameters"]["properties"]["target"]["enum"]
    assert "Generate Markdown reports" in menu["Run"]["description"]


@pytest.mark.parametrize(("save_receipt", "missing_project"), [(True, False), (False, False), (True, True)])
def test_public_reproduction_recovers_only_a_confirmed_receipt(repository_workspace, monkeypatch, save_receipt, missing_project):
    from scripts.dsh_run_request import TaskRunSuspended
    from src.mod_agent.domain import public_reproduction
    from src.mod_agent.task_agent_v2_execution import TaskAgentExecutionV2
    from src.mod_agent.task_agent_v2_recovery import load_task_agent_checkpoint

    launches = []
    checkpoint = {}
    record_receipt = TaskAgentExecutionV2.record_v2_tool_receipt

    def execute(_backend, *, registration, source, run, deadline_utc):
        launches.append(source)
        return {"status": "observed", "reason": None, "command_started": True, "reports": [],
                "application_exit_code": 0, "process_refs": {}, "assembly_ref": None}

    def interrupt(owner, origin, output, session):
        assert origin["name"] == "Run"
        if save_receipt:
            record_receipt(owner, origin, output, session)
        checkpoint.update(artifact_store_root=owner.store.root, checkpoint_ref=owner.v2_checkpoint_ref)
        raise KeyboardInterrupt()

    monkeypatch.setattr(public_reproduction, "run_console_reproduction", execute)
    monkeypatch.setattr(TaskAgentExecutionV2, "record_v2_tool_receipt", interrupt)
    registration = {**_REPRODUCTION, "project_path": "missing.csproj"} if missing_project else _REPRODUCTION
    controlled = {"tool_surface": "intent-v2", "public_reproduction": registration,
                  "next_action": lambda *_args: ("Run", {"target": "repro"})}
    if not save_receipt:
        with pytest.raises(KeyboardInterrupt):
            controlled_entry(repository_workspace, monkeypatch, **controlled)
        with pytest.raises(ValueError, match="TOOL_OUTCOME_UNCONFIRMED"):
            load_task_agent_checkpoint(**checkpoint, reconcile=True)

    else:
        paused, requests = controlled_entry(repository_workspace, monkeypatch, **controlled)
        assert isinstance(paused, TaskRunSuspended) and len(requests) == 1
        reconciled = load_task_agent_checkpoint(**checkpoint, reconcile=True)
        record, = reconciled["checkpoint"]["loop"]["call_records"].values()
        assert record["status"] == "completed"
        feedback = record["result"]["output"]["value"]
        assert feedback["command_started"] is not missing_project
        if missing_project:
            assert feedback["reason"] == "PUBLIC_REPRODUCTION_PROJECT_NOT_REGISTERED_AS_FIXED_INPUT"
    assert len(launches) == int(not missing_project)


@pytest.mark.parametrize("routed", [False, True], ids=["task-run", "natural-language"])
def test_registered_intent_surface_edits_checks_and_hands_off(repository_workspace, monkeypatch, routed):
    path = "Library/Arithmetic.cs"
    replacement = "public static class Arithmetic { public static int Double(int value) => value * 2; }"
    original = None
    candidate = None

    def decide(turn, current, last):
        nonlocal original, candidate
        if turn == 1:
            return "Search", {"query": "Arithmetic"}
        if turn == 2:
            assert any(hit["path"] == path for hit in last["matches"])
            return "Read", {"path": path}
        if turn == 3:
            original = last["text"]
            assert "value * 2" not in original
            return "Edit", {"path": path, "start_line": 1, "end_line": 1, "text": replacement}
        if turn == 4:
            assert last["status"] == "candidate_created"
            candidate = last["version"]
            assert candidate == current["current_revision_ref"]
            return "Read", {"path": path, "version": current["baseline_revision_ref"]}
        if turn == 5:
            assert last["text"] == original
            assert last["version"] == current["baseline_revision_ref"]
            return "Read", {"path": path}
        if turn == 6:
            assert last["version"] == candidate
            assert replacement in last["text"]
            return "Check", {}
        assert turn == 7
        assert last["status"] == "passed"
        assert last["candidate_ref"] == candidate
        return "RequestReview", {}

    routed_request = ("Fix Double so it returns twice its argument.", {
        "action": "modify_project", "target_id": "configured_project", "project_name": "",
        "clarification": "", "delivery_goal": "repair",
    }) if routed else None
    result, requests = controlled_entry(repository_workspace, monkeypatch, next_action=decide,
        tool_surface="intent-v2", routed_request=routed_request)
    if routed:
        assert result["status"] == "awaiting_delivery", result.get("reason")
        assert result["decision"]["action"] == "modify_project"
        assert result["decision"]["delivery_goal"] == "repair"
        terminal = result["product_result"]
    else:
        assert result.status == "awaiting_delivery"
        manifest = read_bound_json(result.evidence_bundle_ref)
        terminal = read_bound_json(manifest["terminal_record"])
    assert len(requests) == 7
    names = {tool["function"]["name"] for tool in requests[0]["tools"]}
    assert {"Search", "Read", "Edit", "Check", "RequestReview"} <= names
    assert names.isdisjoint({"source_search", "source_read", "candidate_read", "candidate_submit",
                             "candidate_check", "finish", "experiment_run", "test_catalog", "SubmitExplanation"})

    for name, declaration in ((t["function"]["name"], t["function"]["parameters"])
                              for t in requests[0]["tools"]):
        assert "working_state" not in declaration.get("properties", {}), name
    execution = read_bound_json(terminal["task_agent_outcome"]["execution_ref"])
    calls = execution["completed_tool_records"]
    assert [call["name"] for call in calls] == [
        "source_search", "source_read", "candidate_submit", "source_read", "source_read",
        "candidate_check", "finish"]
    origin = calls[2]
    assert origin["effective_arguments"]["edits"][0]["path"] == path
    assert origin["effective_arguments"]["edits"][0]["before_text"]
    assert origin["effective_arguments"]["edits"][0]["after_text"].rstrip() == replacement
    assert execution["candidate_ref"] == candidate
    assert execution["check_ref"]
    assert terminal["actual_write_performed"] is False

    turns = execution["provider_turns"]
    assert len(turns) == 7
    expected_public = ["Search", "Read", "Edit", "Read", "Read", "Check", "RequestReview"]
    for row, public in zip(turns, expected_public, strict=True):
        observed = read_bound_json(row["intent_response_ref"])
        assert observed["tool_calls"][0]["name"] == public
        wire = read_bound_json(row["provider_request_ref"])
        assert "messages" in wire
        assert all("candidate_submit" != m.get("tool_name") for m in wire["messages"])
    tool_messages = [m for m in requests[3]["messages"] if m["role"] == "tool"]
    assert json.loads(tool_messages[-1]["content"])["value"]["version"] == candidate


def test_atomic_edit_requires_authority_for_every_observed_file(repository_workspace, monkeypatch):
    source_path = "Library/Arithmetic.cs"
    project_path = "Library/Library.csproj"

    def decide(turn, _current, _last):
        if turn == 1:
            return "Read", {"path": source_path}
        if turn == 2:
            return "Read", {"path": project_path}
        assert turn == 3
        return "Edit", {"changes": [
            {"path": source_path, "start_line": 1, "end_line": 1, "text": "irrelevant replacement"},
            {"path": project_path, "start_line": 1, "end_line": 1, "text": "not authorized"},
        ]}

    result, _ = controlled_entry(repository_workspace, monkeypatch, next_action=decide, tool_surface="intent-v2")
    assert result.status == "blocked"
    manifest = read_bound_json(result.evidence_bundle_ref)
    terminal = read_bound_json(manifest["terminal_record"])
    outcome = terminal["task_agent_outcome"]
    assert outcome["candidate_ref"] is None and outcome["check_ref"] is None
    assert terminal["actual_write_performed"] is False
    execution = read_bound_json(outcome["execution_ref"])
    observed = [read_bound_json(row["intent_response_ref"])["tool_calls"][0]["name"]
                for row in execution["provider_turns"]]
    assert observed[:3] == ["Read", "Read", "Edit"]
    assert not any(row["name"] == "candidate_submit" for row in execution["completed_tool_records"])


def test_intent_cannot_edit_from_old_views_or_review_without_current_check(repository_workspace, monkeypatch):
    path = "Library/Arithmetic.cs"
    replacement = "public static class Arithmetic { public static int Double(int value) => value * 2; }"
    def decide(turn, current, last):
        if turn == 1:
            return "Run", {"target": "repro"}
        if turn == 2:
            assert last["status"] == "rejected_not_executed"
            return "Read", {"path": path}
        if turn == 3:
            return "Edit", {"path": path, "start_line": 1, "end_line": 1, "text": replacement}
        if turn == 4:
            assert last["status"] == "candidate_created"
            return "Read", {"path": path, "version": current["baseline_revision_ref"]}
        if turn == 5:
            assert replacement not in last["text"]
            return "Edit", {"path": path, "start_line": 1, "end_line": 1, "text": "unseen candidate edit"}
        if turn == 6:
            assert last["status"] == "rejected_not_executed"
            return "RequestReview", {}
        if turn == 7:
            assert last["status"] == "not_ready"
            assert "current_check_required" in last["argument_errors"]
            return "Check", {}
        assert turn == 8 and last["status"] == "passed"
        return "RequestReview", {}

    result, requests = controlled_entry(repository_workspace, monkeypatch, next_action=decide, tool_surface="intent-v2")
    assert result.status == "awaiting_delivery" and len(requests) == 8
    manifest = read_bound_json(result.evidence_bundle_ref)
    terminal = read_bound_json(manifest["terminal_record"])
    execution = read_bound_json(terminal["task_agent_outcome"]["execution_ref"])
    assert [row["name"] for row in execution["completed_tool_records"]] == [
        "source_read", "candidate_submit", "source_read", "candidate_check", "finish"]
    assert terminal["actual_write_performed"] is False
