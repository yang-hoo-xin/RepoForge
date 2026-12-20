import hashlib
import json
from pathlib import Path

import pytest

from src.mod_agent.domain.csharp_repository_backend import CSharpRepositoryProfile
from src.mod_agent.domain.full_project_compilation import _ref
from src.mod_agent.domain.public_reproduction import (
    console_reproduction_feedback,
    diagnostic_source_matches,
    reproduction_compiler_error,
    public_reproduction_result,
    run_console_reproduction,
    validate_public_reproduction,
)
from src.mod_agent.task_agent_v2_experiments import (
    CSharpRegisteredTestRunner,
    ExperimentOutcomeUnknownError,
    ExperimentRejectedError,
    TaskAgentExperiments,
)
from src.mod_agent.task_agent_v2_state import (
    TaskAgentV2State,
    TaskAgentV2StateError,
    save_v2_artifact,
)
from tests.unit.test_csharp_repository_backend import _backend, _profile, _write
from tests.unit.test_task_agent_v2_state import edit

REGISTRATION = {"test": "Public.Examples.Operation", "operation": "sample input",
                "passing_assertions": {"callback_count": 1, "app_exit_code": 0}}


def project(tmp_path, *, outcome="Passed", detail="", test="Public.Examples.Operation", build=0, source_ref="v1",
            registration=REGISTRATION):
    trx = {"path": str(tmp_path / "test.trx"), "sha256": "a" * 64}
    report = {"build_execution": {"restore_exit_code": 0, "build_exit_code": build},
              "test_execution": {"status": "not_run" if build else "executed", "report_ref": trx},
              "checks": [] if build else [{"name": test, "actual": outcome, "passed": outcome == "Passed",
                                           "report_ref": trx, "details": detail}], "observations": []}
    path = tmp_path / "report.json"
    data = json.dumps(report).encode()
    path.write_bytes(data)
    receipt = {"executed": True, "observations": {"verification_ref": {"path": str(path),
                "sha256": hashlib.sha256(data).hexdigest()}, "source_revision_ref": "v1"}}
    return public_reproduction_result(registration, source_ref, {"discovery_receipt": receipt})


def test_report_bound_results(tmp_path):
    failed = project(tmp_path, outcome="Failed", detail="sample input: callback_count=0, app_exit_code=-1\nTrace")
    assert failed["command_started"] is True and failed["status"] == "failed"
    assert failed["result"]["detail"] == "sample input: callback_count=0, app_exit_code=-1"
    passed = project(tmp_path)
    assert passed["result"]["basis"] == "registered test assertions"
    assert passed["command_started"] is True
    unrelated = {**REGISTRATION, "passing_assertions": {"setup_ok": True, "app_exit_code": False}}
    assert project(tmp_path, registration=unrelated)["command_started"] is None
    assert passed["result"]["assertions"] == REGISTRATION["passing_assertions"]
    no_build = project(tmp_path, build=1)
    assert (no_build["status"], no_build["command_started"]) == ("build_failed", False)
    assert project(tmp_path, outcome="Failed", detail="fixture constructor failed")["command_started"] is None
    assert project(tmp_path, outcome="Failed", detail="sample input: setup failed")["command_started"] is None
    assert project(tmp_path, outcome="Failed", detail="sample input: command_started=false")["command_started"] is False
    assert project(tmp_path, source_ref="old")["command_started"] is None
    assert project(tmp_path, test="Other.Test")["command_started"] is None


@pytest.mark.parametrize("args,allowed", [
    (["--filter", "FullyQualifiedName=Public.Examples.Operation"], True),
    ([], False),
    (["--filter", "FullyQualifiedName=Public.Examples.Other"], False),
    (["--filter", "FullyQualifiedName=Public.Examples.Operation", "--filter=Name~Other"], False),
    (["--filter", "FullyQualifiedName=Public.Examples.Operation", "--", "some.setting=true"], False),
])
def test_registration_scopes_native_command_to_exact_test(args, allowed):
    assert validate_public_reproduction({"public_reproduction": REGISTRATION, "test_report": {"format": "trx"},
                                         "test_command": ["test", "{test_project}", *args]}) is allowed


CONSOLE = {
    "kind": "dotnet_console",
    "operation": "Export two Markdown reports",
    "project_path": ".repro/ExportProbe.csproj",
    "assembly_name": "ExportProbe",
    "arguments": ["{artifacts_dir}"],
    "measurement": "RecordOneMeasurement",
    "reports": [
        {"path": "results/ExportProbe-report-github.md", "format": "github_markdown"},
        {"path": "results/ExportProbe-report-atlassian.md", "format": "atlassian_markdown"},
    ],
}


def test_console_navigation_uses_observed_diagnostic_and_only_returns_source_literals(tmp_path):
    run = tmp_path / "run"
    operation = run / "operation"
    operation.mkdir(parents=True)
    stdout = operation / "stdout.bin"
    stdout.write_bytes(b"warning: Item private-value is already registered in the current group.\n")
    doc = operation / "process.json"
    doc.write_text(json.dumps({"exit_code": 0, "status": "exited", "stdout_ref": _ref(stdout)}))
    files = {"src/Options.cs": 'class Options {\n LogWarning($"Item {item} is already registered in the current group.");\n}',
             "src/Other.cs": 'LogWarning($"Route {item} is already registered in the current group.");'}
    matches = diagnostic_source_matches(run, _ref(doc), files)
    assert matches == [{"path": "src/Options.cs", "line": 2,
                        "matched_source_text": "is already registered in the current group."}]
    observed = {"operation": "Run example", "source_revision_ref": "baseline", "reports": [],
                "command_started": True, "status": "observed", "reason": None}
    old = console_reproduction_feedback({"observations": observed})
    new = console_reproduction_feedback({"observations": {**observed, "diagnostic_source_matches": matches}})
    assert "diagnostic_source_matches" not in old and new["diagnostic_source_matches"] == matches
    assert "private-value" not in json.dumps(new) and not new["grants_acceptance"]
    stdout.write_bytes(b"tampered")
    assert not diagnostic_source_matches(run, _ref(doc), files)


def test_reproduction_compiler_feedback_binds_an_error_in_the_current_source(tmp_path):
    stage = tmp_path / "build"
    stage.mkdir()
    source = tmp_path / "s" / "Library" / "Options.cs"
    stdout = stage / "stdout.bin"
    stdout.write_text(f"{source}(4,2): error CS1002: ; expected [sample.csproj]\n", encoding="utf-8")
    record = stage / "process.json"
    record.write_text(json.dumps({"status": "exited", "exit_code": 1, "stdout_ref": _ref(stdout)}))
    error = reproduction_compiler_error(tmp_path, _ref(record), {"Library/Options.cs": ""})
    assert error == {"file": "Library/Options.cs", "line": 4, "column": 2, "code": "CS1002", "message": "; expected"}
    assert reproduction_compiler_error(tmp_path, _ref(record), {"other.cs": ""}) is None
    observation = {"operation": "Test", "status": "build_failed", "reason": "build_failed", "command_started": False,
                   "source_revision_ref": "candidate", "reports": None, "compiler_error": error}
    feedback = console_reproduction_feedback({"observations": observation})
    assert feedback["compiler_error"] == error and feedback["command_started"] is False


def test_large_build_log_keeps_first_error_only_after_full_hash_verification(tmp_path):
    build = tmp_path / "build"
    build.mkdir()
    stdout = build / "stdout.bin"
    good = b"Library/Options.cs(4,2): error CS1002: ; expected\r\n"
    raw = good + b"details\r\n" * 30000
    stdout.write_bytes(raw)
    record = build / "process.json"
    record.write_text(json.dumps({"status": "exited", "exit_code": 1, "stdout_ref": _ref(stdout)}))
    files = {"Library/Options.cs": ""}
    error = reproduction_compiler_error(tmp_path, _ref(record), files)
    assert error and (error["code"], error["line"]) == ("CS1002", 4)
    stdout.write_bytes(raw[:-1] + b"x")
    assert reproduction_compiler_error(tmp_path, _ref(record), files) is None


def test_large_operation_log_uses_complete_tail_lines_without_joining_fragments(tmp_path):
    stage = tmp_path / "operation"
    stage.mkdir()
    stdout = stage / "stdout.bin"
    real = b"another source warning near the end"
    cut = b"truncated source warning"
    # Tail begins inside an oversized line whose suffix alone looks like a diagnostic.
    tail = cut + b"\r\n" + real + b"\n"
    tail += b"\n" * (131072 - len(tail))
    raw = b"x" * 195000 + tail
    stdout.write_bytes(raw)
    record = stage / "process.json"
    record.write_text(json.dumps({"status": "exited", "exit_code": 0, "stdout_ref": _ref(stdout)}))
    files = {"Source.cs": 'Warn("truncated source warning");\nWarn("another source warning near the end");'}
    matches = diagnostic_source_matches(tmp_path, _ref(record), files)
    assert [hit["line"] for hit in matches] == [2]
    stdout.write_bytes(b"y" + raw[1:])
    assert diagnostic_source_matches(tmp_path, _ref(record), files) == []


@pytest.mark.parametrize("continuation,visible", [(b" plus more", False), (b"\r\n", True)])
def test_build_window_preserves_only_whole_diagnostics(tmp_path, continuation, visible):
    stage = tmp_path / "build"
    stage.mkdir()
    stdout = stage / "stdout.bin"
    line = b"Library/A.cs(1,2): error CS1002: ; expected"
    stdout.write_bytes(b"\n" * (131072 - len(line)) + line + continuation + b"x" * 10000)
    record = stage / "process.json"
    record.write_text(json.dumps({"status": "exited", "exit_code": 1, "stdout_ref": _ref(stdout)}))
    assert bool(reproduction_compiler_error(tmp_path, _ref(record), {"Library/A.cs": ""})) == visible


@pytest.mark.parametrize("changes,allowed", [
    ({}, True),
    ({"project_path": "../outside.csproj"}, False),
    ({"arguments": ["no output directory"]}, False),
    ({"arguments": ["{artifacts_dir}", "{source_root}"]}, False),
    ({"reports": [{"path": "../outside.md", "format": "github_markdown"}]}, False),
])
def test_console_registration_is_separate_from_formal_test_selection(changes, allowed):
    profile = {"public_reproduction": {**CONSOLE, **changes},
               "test_report": {"format": "trx"}, "test_command": ["test", "{test_project}"]}
    assert validate_public_reproduction(profile) is allowed


@pytest.mark.parametrize("observed_stage,wanted_status,started", [
    ("restore_failed", "build_failed", False),
    ("operation_timed_out", "unknown", None),
    ("complete", "observed", True),
])
def test_console_reports_follow_current_process_evidence(tmp_path, monkeypatch, observed_stage, wanted_status, started):
    profile, source = _profile(tmp_path)
    _write(source / CONSOLE["project_path"], "<Project />")
    backend = _backend(tmp_path, profile, source)
    run = tmp_path / "run"
    run.mkdir()

    def process(argv, *, cwd, output, **_kwargs):
        assert cwd == source
        if output.name == "restore" and observed_stage == "restore_failed":
            return {"status": "exited", "started": True, "exit_code": 1}
        if output.name == "build":
            project = source / CONSOLE["project_path"]
            assembly = project.parent / "bin" / "Release" / "net7.0" / "ExportProbe.dll"
            _write(assembly, "stand-in assembly")
            capture = next(arg.split("=", 1)[1] for arg in argv if arg.startswith("-p:RepositoryTestOutputs="))
            _write(Path(capture), f"{project}|{assembly}|Release|net7.0|\n")
        if output.name == "operation":
            artifacts = Path(argv[-1])
            assert list(artifacts.iterdir()) == []
            _write(artifacts / CONSOLE["reports"][1]["path"],
                   "{noformat}\nBenchmarkDotNet\n{noformat}\n||Method||Mean||Error||\n"
                   "| RecordOneMeasurement | 10.3 μs | NA |\n")
            if observed_stage == "operation_timed_out":
                return {"status": "timed_out", "started": True, "exit_code": 1}
        return {"status": "exited", "started": True, "exit_code": 0}

    monkeypatch.setattr("src.service_layer.execute.execute_process", process)
    output = run_console_reproduction(backend, registration=CONSOLE, source=source, run=run, deadline_utc=None)
    assert (output["status"], output["command_started"]) == (wanted_status, started)
    if wanted_status == "build_failed":
        assert set(output["process_refs"]) == {"restore"}
    else:
        assert set(output["process_refs"]) == {"restore", "build", "operation"}
    if wanted_status == "observed":
        assert output["application_exit_code"] == 0
        assert output["missing_registered_reports"] == [{"name": "ExportProbe-report-github.md", "format": "github_markdown"}]
        assert len(output["reports"]) == 1
        report, = output["reports"]
        assert (report["name"], report["format_matches"], report["measurement_present"]) == (
            "ExportProbe-report-atlassian.md", True, True)
        assert hashlib.sha256(Path(report["artifact_ref"]["path"]).read_bytes()).hexdigest() == report["artifact_ref"]["sha256"]
    else:
        assert output["reports"] is None
        assert "missing_registered_reports" not in output


@pytest.fixture
def console_experiment(tmp_path):
    profile, source = _profile(tmp_path)
    driver = ".repro/Program.cs"
    _write(source / CONSOLE["project_path"], "<Project />")
    _write(source / driver, "class Repro {}")
    data = {**profile.data, "public_reproduction": CONSOLE}
    data["allowed_edit_paths"].append(driver)
    profile_path = tmp_path / "console-profile.json"
    _write(profile_path, json.dumps(data))
    profile = CSharpRepositoryProfile.load(profile_path)
    store = tmp_path / "store"
    authority = save_v2_artifact(store, "authority", {
        "schema": "task-agent-authority.v2", "scope": "file", "operation": "modify_existing",
        "allowed_edit_paths": data["allowed_edit_paths"], "read_roots": {"target": str(source)},
    })
    state = TaskAgentV2State.create(store, "console-task", source, {}, data["allowed_edit_paths"],
                                    authority, contract_fields={"execution_profile_ref": profile.reference})
    return TaskAgentExperiments(state=state, test_runner=CSharpRegisteredTestRunner(_backend(tmp_path, profile, source)))


def test_public_reproduction_replays_completed_request_but_rejects_new_stale_dispatch(console_experiment, monkeypatch):
    actions = []

    def process(**kwargs):
        actions.append(kwargs["source"])
        return {"status": "observed", "reason": None, "command_started": True, "reports": [],
                "application_exit_code": 0, "process_refs": {}}

    monkeypatch.setattr("src.mod_agent.domain.public_reproduction.run_console_reproduction",
                        lambda _backend, **kwargs: process(**kwargs))
    owner = console_experiment
    baseline = owner.state.current_revision_ref
    original = owner.public_reproduction_run(source_revision_ref=baseline, operation_id="first")
    candidate = edit(owner.state, "Library/Arithmetic.cs", "=> value", "=> 2 * value")["candidate_ref"]

    assert owner.public_reproduction_run(source_revision_ref=baseline, operation_id="first") == original
    with pytest.raises(TaskAgentV2StateError, match="public_reproduction_revision_changed"):
        owner.public_reproduction_run(source_revision_ref=baseline, operation_id="stale")
    assert len(actions) == 1
    fresh = owner.public_reproduction_run(source_revision_ref=candidate, operation_id="second")
    assert len(actions) == 2 and actions[0] != actions[1]
    assert fresh["version_ref"] == candidate and fresh["result_ref"] != original["result_ref"]


def test_public_reproduction_candidate_cannot_change_driver(console_experiment, monkeypatch):
    owner = console_experiment
    candidate = edit(owner.state, ".repro/Program.cs", "class Repro", "class Changed")["candidate_ref"]
    monkeypatch.setattr("src.mod_agent.domain.public_reproduction.run_console_reproduction",
                        lambda *_args, **_kwargs: pytest.fail("A changed public input may not launch the SDK."))
    with pytest.raises(ExperimentRejectedError, match="PUBLIC_REPRODUCTION_PROJECT_INPUT_CHANGED"):
        owner.public_reproduction_run(source_revision_ref=candidate, operation_id="driver-change")
    assert not owner.state.head.get("pending_operation")


def test_public_reproduction_unknown_integrity_links_source_and_process(console_experiment, monkeypatch):
    def process(_backend, *, source, run, **_kwargs):
        receipt = run / "operation.json"
        _write(receipt, '{"status":"exited","exit_code":0}')
        _write(source / "Library/Arithmetic.cs", "changed during SDK execution")
        return {"status": "observed", "process_refs": {"operation": _ref(receipt)}}

    monkeypatch.setattr("src.mod_agent.domain.public_reproduction.run_console_reproduction", process)
    owner = console_experiment
    with pytest.raises(ExperimentOutcomeUnknownError) as caught:
        owner.public_reproduction_run(source_revision_ref=owner.state.current_revision_ref, operation_id="changed")
    unknown = owner.state.load(str(caught.value))
    logs = owner.state.load(unknown["evidence_ref"])
    dispatch = owner.state.load(logs["dispatch_ref"])
    assert unknown["reason"] == "PUBLIC_REPRODUCTION_INPUT_CHANGED_DURING_EXECUTION"
    assert logs["process_refs"]["operation"] == _ref(Path(dispatch["run_root"]) / "operation.json")
