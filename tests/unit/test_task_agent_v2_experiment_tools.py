"""Discovery feedback remains executed evidence even when catalog admission fails.

为什么要有它：测试发现是模型可选执行动作，失败不能丢失观察或继续沿用同版本旧验收。
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.mod_agent.task_agent_v2_experiment_tools import _discover_catalog
from src.mod_agent.task_agent_v2_experiments import ExperimentRejectedError, TaskAgentExperiments
from tests.unit.test_task_agent_v2_admission import session as session
from tests.unit.test_task_agent_v2_state import edit
from tests.unit.test_task_agent_v2_state import state as state


def test_missing_catalog_is_correctable_before_any_experiment_dispatch(session):
    from dataclasses import asdict, replace

    from src.libs.llm.agent_turn import AgentTurnResponse
    from tests.unit.test_task_agent_v2_admission import response
    from tests.unit.test_task_agent_v2_experiments import ControlledTests

    runner = ControlledTests()
    session._experiments = TaskAgentExperiments(state=session.state, test_runner=runner)
    requests = []
    baseline = session.state.materialize(session.state.current_revision_ref)

    def complete(request):
        actual = session.owner.prepare_decision_request(request, session)
        session.bind_actual_request(session.owner._save('request-' + str(len(requests)) + '.json', asdict(actual)))
        requests.append(request)
        if len(requests) == 1:
            # Scope: response022's observed argument shape, with the request's source revision bound by the host.
            # 为什么要有它：缺catalog的普通输入必须证明零执行，并通过正常loop获得反馈而非终止任务。
            arguments = {'kind': 'registered_test',
                'test_ids': ['Serilog.Tests.Capturing.PropertyValueConverterTests'],
                'hypothesis': 'Running existing tests to ensure baseline functionality',
                'expected_observation': 'The existing tests should pass before and after the fix'}
            return replace(response('experiment_run', arguments, 'missing-catalog'), provider_state={
                'content': '', 'tool_calls': [{'id': 'missing-catalog',
                    'function': {'name': 'experiment_run', 'arguments': arguments}}]})
        return AgentTurnResponse('ollama_chat_local', 'local', '', (), stop_reason='refusal', provider_state={})

    result = session.run(SimpleNamespace(complete_turn=complete), session.observe_dispatch_event)
    assert runner.calls == []
    assert not any(row['event'] == 'tool_dispatch_started' for row in result.events)
    assert result.unknown_effects is False
    assert session.state.materialize(session.state.current_revision_ref) == baseline
    assert len(requests) == 2, result.termination
    feedback = requests[1].tool_results[-1].output
    assert feedback['status'] == 'rejected_not_executed' and feedback['executed'] is False
    assert feedback['code'] == 'TASK_EXPERIMENT_SELECTION_REQUIRED'
    assert any('catalog_ref' in message for message in feedback['argument_errors'])
    assert session.owner.budget_snapshot()['consumed'] == 2
    assert session.owner._observation_bytes > 0
    assert result.termination['code'] == 'TASK_AGENT_RESPONSE_NOT_ADMITTED'


@pytest.mark.parametrize('crash_after_dispatch', [False, True])
def test_missing_catalog_then_explicit_discovery_and_selection(session, tmp_path, crash_after_dispatch):
    from dataclasses import asdict, replace

    from src.libs.llm.agent_turn import AgentTurnResponse
    from src.mod_agent.task_agent_loop import is_safe_task_correction_result
    from tests.unit.test_task_agent_v2_admission import response
    from tests.unit.test_task_agent_v2_experiments import ControlledTests

    runner, discoveries, requests = ControlledTests(), [], []
    runner.crash = crash_after_dispatch
    baseline = session.state.load(session.state.contract['baseline_manifest_ref'])

    def execute(scratch, *_args):
        discoveries.append(scratch)
        return {'report_ref': {'path': 'controlled-public-report'}, 'build_execution': {'exit_code': 0},
            'test_execution': {'exit_code': 0}, 'verification_summary': {'checks': 3},
            'status': 'passed', 'observations': ['controlled SDK boundary']}

    runner.backend = SimpleNamespace(source_root=Path(baseline['source_root']), workspace_root=tmp_path,
        profile=SimpleNamespace(task_work_root=lambda _root: tmp_path / 'scratch'), run_build_test=execute)
    session._experiments = TaskAgentExperiments(state=session.state, test_runner=runner)

    def complete(request):
        actual = session.owner.prepare_decision_request(request, session)
        session.bind_actual_request(session.owner._save('selection-request-' + str(len(requests)) + '.json', asdict(actual)))
        requests.append(request)
        if len(requests) == 1:
            name, arguments = 'experiment_run', {'kind': 'registered_test', 'test_ids': ['not-a-catalog-id'],
                'hypothesis': 'Check baseline', 'expected_observation': 'Retain actual results'}
        elif len(requests) == 2:
            feedback = request.tool_results[-1].output
            assert is_safe_task_correction_result(feedback) and feedback['executed'] is False
            assert not discoveries and not runner.calls
            name, arguments = 'test_catalog', {'execute_discovery': True}
        elif len(requests) == 3:
            catalog = request.tool_results[-1].output['value']
            assert catalog['discovery_receipt']['executed'] is True
            assert len(discoveries) == 1 and not runner.calls
            name, arguments = 'experiment_run', {'kind': 'registered_test', 'catalog_ref': catalog['catalog_ref'],
                'test_ids': [catalog['entries'][0]['test_id']], 'hypothesis': 'Run one observed group',
                'expected_observation': 'Actual selected result'}
        else:
            result = request.tool_results[-1].output['value']
            assert result['executed'] is True and result['status'] == 'completed'
            assert result['grants_acceptance'] is False
            return AgentTurnResponse('ollama_chat_local', 'local', '', (), stop_reason='refusal', provider_state={})
        return replace(response(name, arguments, 'selection-' + str(len(requests))), provider_state={
            'content': '', 'tool_calls': [{'function': {'name': name, 'arguments': arguments}}]})

    result = session.run(SimpleNamespace(complete_turn=complete), session.observe_dispatch_event)
    assert len(discoveries) == len(runner.calls) == 1
    assert result.unknown_effects is crash_after_dispatch
    assert bool(session.state.head.get('pending_operation')) is crash_after_dispatch
    assert len(requests) == (3 if crash_after_dispatch else 4)
    assert session.owner.budget_snapshot()['consumed'] == len(requests)
    assert session.state.materialize(session.state.current_revision_ref) == {
        path: row['text'] for path, row in baseline['files'].items()}


@pytest.mark.parametrize('kind,arguments,missing', [
    ('registered_test', {'test_ids': ['explicit-id']}, 'catalog_ref'),
    ('registered_test', {'catalog_ref': 'explicit-catalog'}, 'test_ids'),
    ('temporary_probe', {}, 'probe_artifact_ref')])
def test_model_visible_experiment_schema_requires_kind_selection(session, kind, arguments, missing):
    from jsonschema import Draft202012Validator

    from tests.unit.test_task_agent_v2_admission import action

    schema = action(session, 'experiment_run').definition.parameters
    arguments = {**arguments, 'kind': kind, 'hypothesis': 'Inspect', 'expected_observation': 'Observe'}
    errors = list(Draft202012Validator(schema).iter_errors(arguments))
    assert any(error.validator == 'required' and missing in error.message for error in errors)
    arguments[missing] = ['explicit-id'] if missing == 'test_ids' else 'explicit-reference'
    assert not list(Draft202012Validator(schema).iter_errors(arguments))


def test_identical_missing_experiment_selection_stops_without_progress(session):
    from tests.unit.test_task_agent_v2_admission import response

    session._experiments = TaskAgentExperiments(state=session.state)
    calls = []
    def complete(_request):
        calls.append(1)
        return response('experiment_run', {'source_revision_ref': 'baseline', 'kind': 'temporary_probe',
            'hypothesis': 'Inspect', 'expected_observation': 'Observe'}, 'missing-' + str(len(calls)))
    result = session.run(SimpleNamespace(complete_turn=complete), session.observe_dispatch_event)
    assert result.termination['code'] == 'TASK_AGENT_CORRECTION_NO_PROGRESS'
    assert len(calls) == session.owner.budget_snapshot()['consumed'] == 2
    assert not any(row['event'] == 'tool_dispatch_started' for row in result.events)
    assert result.unknown_effects is False


@pytest.mark.parametrize('mode', ['bad_revision', 'withdrawn', 'pending', 'catalog_without_ids', 'wrong_kind', 'invalid_ids'])
def test_missing_selection_does_not_soften_other_denials(session, mode, monkeypatch):
    import json

    from src.mod_agent.task_agent_loop import TaskExperimentSelectionInputError
    from tests.unit.test_task_agent_v2_admission import action

    args = {'source_revision_ref': 'baseline', 'kind': 'registered_test', 'test_ids': ['explicit-id'],
        'hypothesis': 'Inspect', 'expected_observation': 'Observe'}
    if mode == 'bad_revision':
        args['source_revision_ref'] = 'forged-revision'
    elif mode == 'withdrawn':
        def deny():
            raise ValueError('EXPERIENCE_WITHDRAWN')
        monkeypatch.setattr(session.owner, 'check_experience_boundary', deny)
    elif mode == 'pending':
        head = session.state.head
        head['pending_operation'] = 'unconfirmed-execution'
        session.state.head_path.write_text(json.dumps(head), encoding='utf-8')
    elif mode == 'catalog_without_ids':
        args['catalog_ref'] = 'explicit-but-unverified-catalog'
        del args['test_ids']
    elif mode == 'wrong_kind':
        args['kind'] = 'unregistered_kind'
    else:
        args['test_ids'] = []
    before = {path: path.read_bytes() for path in session.state.root.rglob('*') if path.is_file()}
    with pytest.raises(ValueError) as caught:
        action(session, 'experiment_run').prepare(args)
    assert not isinstance(caught.value, TaskExperimentSelectionInputError)
    assert before == {path: path.read_bytes() for path in session.state.root.rglob('*') if path.is_file()}


@pytest.mark.parametrize("mode", ["compile_failed", "test_failed", "catalog_invalid", "passed"])
def test_discovery_preserves_execution_and_invalidates_only_current_failure(state, tmp_path, mode):
    candidate = edit(state, "A.cs", "1", "2")["candidate_ref"]
    baseline = state.load(state.contract["baseline_manifest_ref"])
    calls = []

    def execute(scratch, *_args):
        calls.append(scratch)
        assert (scratch / "A.cs").read_text() == state.materialize(candidate)["A.cs"]
        return {"report_ref": {"path": "controlled-report"},
            "build_execution": {"exit_code": 1 if mode == "compile_failed" else 0},
            "test_execution": {"status": "not_executed"} if mode == "compile_failed" else {"exit_code": 0 if mode == "passed" else 1},
            "verification_summary": {"checks": 0 if mode == "compile_failed" else 1},
            "status": "passed" if mode in {"passed", "catalog_invalid"} else "failed", "observations": [mode]}

    backend = SimpleNamespace(source_root=Path(baseline["source_root"]), workspace_root=tmp_path,
        profile=SimpleNamespace(task_work_root=lambda _root: tmp_path / "scratch"), run_build_test=execute)
    runner = SimpleNamespace(backend=backend, identity=lambda: {"runner": "controlled"})
    experiments = TaskAgentExperiments(state=state, test_runner=runner)

    def catalog(_ref):
        if mode in {"compile_failed", "catalog_invalid"}:
            raise ExperimentRejectedError("CATALOG_NOT_EXECUTED_OR_INVALID")
        return {"catalog_ref": "controlled-catalog", "entries": ["a"]}

    experiments.test_catalog = catalog
    session = SimpleNamespace(state=state, feature_id="fixture", current_check="old-passed-check")
    result = _discover_catalog(session, experiments, candidate, "discover", {"call_id": "discover"})
    receipt = result.get("discovery_receipt", result)
    assert receipt["executed"] is True and receipt["grants_acceptance"] is False
    assert receipt["observations"]["tests_executed"] == (0 if mode == "compile_failed" else 1)
    if mode in {"compile_failed", "test_failed"}:
        assert session.current_check is None
        assert receipt["status"] == "failed"
    else:
        assert session.current_check == "old-passed-check"
    if mode in {"compile_failed", "catalog_invalid"}:
        assert result["catalog_status"] == "unavailable"
    assert len(calls) == 1
    _discover_catalog(session, experiments, candidate, "discover", {"call_id": "discover"})
    assert len(calls) == 1


def test_old_revision_failure_does_not_invalidate_current_candidate(state):
    from src.mod_agent.task_agent_v2_experiment_tools import _invalidate_check

    edit(state, "A.cs", "1", "2")
    session = SimpleNamespace(state=state, current_check="current-passed-check")
    _invalidate_check(session, "baseline", {"executed": True, "status": "failed", "result_ref": "old-observation"})
    assert session.current_check == "current-passed-check"


def test_normal_experiment_factory_connects_optional_sdk_runner_without_executing_it(state, monkeypatch):
    from src.mod_agent import task_agent_v2_experiment_tools as tools
    from src.mod_agent.domain.repository_probe_runner import RepositoryProbeRunner

    config = {"kind": "docker_sdk_project_v1", "image": "mcr.microsoft.com/dotnet/sdk@sha256:" + "a" * 64,
        "sdk_version": "8.0.100", "target_framework": "net8.0", "project_path": "Library.csproj"}
    backend = SimpleNamespace(profile=SimpleNamespace(data={"probe_runner": config}))
    monkeypatch.setattr(tools, "read_bound_json", lambda _ref: {"behavior_evaluator": {"kwargs": {}}})
    monkeypatch.setattr(tools, "CSharpRepositoryBackend", lambda **_kwargs: backend)
    monkeypatch.setattr(RepositoryProbeRunner, "_environment", lambda *_args: pytest.fail("Constructing tools must not execute qualification"))
    session = SimpleNamespace(state=state, owner=SimpleNamespace(worker_configuration_ref="controlled"))
    experiments = tools._experiments(session)
    assert isinstance(experiments.probe_runner, RepositoryProbeRunner)
    assert experiments.probe_runner.backend is backend
    assert tools._experiments(session) is experiments


@pytest.mark.parametrize("configured", [False, True])
def test_actual_decision_request_reports_probe_configuration_without_claiming_qualification(session, tmp_path, monkeypatch, configured):
    from src.libs.llm.agent_turn import AgentMessage, AgentTurnRequest
    from src.mod_agent.domain.full_project_compilation import _save
    from src.mod_agent.domain.repository_probe_runner import RepositoryProbeRunner
    from src.mod_agent.task_agent_v2_execution import TaskAgentExecutionV2

    data = {"profile_version": "csharp_repository_profile_v1"}
    if configured:
        data["probe_runner"] = {"kind": "docker_sdk_project_v1"}
    profile_ref = _save(tmp_path / "profile.json", data)
    worker_ref = _save(tmp_path / "worker.json", {"behavior_evaluator": {
        "factory_name": "make_csharp_repository_evaluator", "kwargs": {"profile_ref": profile_ref}}})
    monkeypatch.setattr(RepositoryProbeRunner, "_environment", lambda *_args: pytest.fail("Input facts must not execute qualification"))
    owner, state = session.owner, session.state
    owner._worker_configuration_ref = worker_ref
    original = AgentTurnRequest(messages=(AgentMessage("user", "Investigate the public issue"),))
    before = {path: path.read_bytes() for path in state.root.rglob("*") if path.is_file()}
    head_before, budget_before = state.head_path.read_bytes(), owner.budget_snapshot()
    actual = TaskAgentExecutionV2.prepare_decision_request(owner, original, session)
    current = actual.messages[-1].content["current_task_state"]
    facts = current["experiment_capabilities"]
    assert actual.messages[0] == original.messages[0]
    assert facts["repository_profile_ref"] == profile_ref
    assert facts["registered_tests"]["status"] == "configured"
    assert facts["probe_submission"]["status"] == "available"
    assert facts["probe_submission"]["executes_code"] is False
    contract = facts["probe_submission"]["contract"]
    assert contract["path_examples"] == ["Program.cs", "checks/Compare.cs", "probe/Program.cs"]
    assert contract["storage_prefix"] == "probe/" and contract["max_files"] == 8
    assert facts["probe_execution"]["status"] == ("qualification_required" if configured else "unavailable")
    assert facts["probe_execution"]["runtime_qualification_verified"] is False
    # 为什么要有它：决策准备会保存公开工作状态，但不能执行环境资格、修改原件或消耗模型资源。
    assert state.head_path.read_bytes() == head_before and owner.budget_snapshot() == budget_before
    assert all(path.read_bytes() == content for path, content in before.items())
    state_ref = current["working_state_ref"]
    archive_ref = current["working_state"]["model_statement_projection"]["archive_ref"]
    assert Path(state_ref).parts[:2] == ("v2", "working-state")
    assert Path(archive_ref).parts[:2] == ("v2", "context-archive")
    expected = {state.store_root / state_ref, state.store_root / archive_ref}
    after = {path for path in state.root.rglob("*") if path.is_file()}
    assert after - set(before) == expected - set(before)


def test_probe_path_rejection_is_repairable_and_raw_model_call_survives_normalization(session):
    from src.libs.llm.agent_turn import AgentTurnResponse
    from src.mod_agent.model_qualification import canonical_hash
    from tests.unit.test_task_agent_v2_admission import action, response

    state = session.state
    session._experiments = TaskAgentExperiments(state=state)
    baseline = state.materialize(state.current_revision_ref)
    original_identity = {key: state.head[key] for key in ("current_revision_ref", "registry_ref", "plan_ref")}
    raw, observations = [], []
    definition = action(session, "probe_submit").definition
    path_schema = definition.parameters["properties"]["files"]["items"]["properties"]["relative_path"]
    assert "Program.cs" in path_schema["examples"]
    assert "host" in path_schema["description"].lower()

    def complete(request):
        if raw:
            observations.append(request.tool_results[-1].output["value"])
        if len(raw) == 2:
            return AgentTurnResponse("ollama_chat_local", "local", "", (), stop_reason="refusal", provider_state={})
        args = {"source_revision_ref": state.current_revision_ref,
            "files": [{"relative_path": "../Program.cs" if not raw else "Program.cs", "content": "class Program {}"}],
            "entrypoint_id": "csharp_console", "rationale": "Compare a value", "expected_observation": "A different value",
            "working_state": {"not_authority": "the original metadata survives"}}
        raw.append(deepcopy(args))
        return response("probe_submit", args, "path-fix-" + str(len(raw)))

    result = session.run(SimpleNamespace(complete_turn=complete), session.observe_dispatch_event)
    rejected, submitted = observations
    assert rejected["status"] == "rejected" and rejected["executed"] is False
    assert rejected["grants_acceptance"] is False and rejected["feedback"]["repairable"] is True
    assert rejected["feedback"]["code"] == "PROBE_PATH_DENIED"
    assert rejected["feedback"]["field"] == "files[].relative_path"
    assert "Program.cs" in rejected["feedback"]["contract"]["path_examples"]
    artifact = state.load(submitted["probe_artifact_ref"])
    assert artifact["files"][0]["relative_path"] == "probe/Program.cs"
    for index, call in enumerate(session.actual_calls):
        assert call["arguments"] == raw[index]
        assert result.call_records[call["call_id"]]["arguments_sha256"] == canonical_hash(raw[index])
    assert artifact["model_origin"] == {key: session.actual_calls[1][key]
        for key in ("call_id", "response_ref", "arguments_ref")}
    assert state.materialize(state.current_revision_ref) == baseline
    assert {key: state.head[key] for key in original_identity} == original_identity
    assert result.unknown_effects is False
