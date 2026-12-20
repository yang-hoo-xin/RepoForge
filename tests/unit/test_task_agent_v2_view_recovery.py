"""Normal CLI recovery keeps a request-derived view bound to the original model edit.

为什么要有它：恢复要消费真实保存请求与模型响应，不能用新的工具schema追改旧调用来源。
"""
import json
from copy import deepcopy
from pathlib import Path

import httpx
import pytest

from src.mod_agent import cli, local_entry
from src.mod_agent.domain import csharp_repository_backend as backend
from src.mod_agent.task_agent_v2_execution import TaskAgentExecutionV2
from src.mod_agent.task_agent_v2_recovery import (
    _validate_completed,
    load_task_agent_checkpoint,
    resume_v2_task_agent,
)
from tests.unit.test_csharp_repository_backend import _fake_execution, _profile


@pytest.mark.parametrize("line_endings", [False, True])
def test_normal_cli_restores_missing_view_edit_from_saved_provider_response(tmp_path, monkeypatch, capsys, line_endings):
    profile, source = _profile(tmp_path, real=False)
    source_file = source / 'Library/Arithmetic.cs'
    if line_endings:
        text = source_file.read_bytes().decode('utf-8').replace('\r\n','\n').rstrip('\n') + '\n'
        source_file.write_bytes(text.replace('\n','\r\n').encode('utf-8'))
    before = backend._snapshot(source)
    _fake_execution(monkeypatch)
    fake_build = backend.nuget._run_nuget_isolated_build
    def build(selected):
        result = fake_build(selected)
        artifact = selected.working_directory / 'Library/bin/Release/net8.0/Library.dll'
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(b'CONTROLLED NOT A REAL DLL')
        return result
    monkeypatch.setattr(local_entry, '_run_nuget_isolated_build', build)
    monkeypatch.setattr(backend.nuget, '_run_nuget_isolated_build', build)
    requests, retained = [], []
    raw_edit = {'path': 'Library/Arithmetic.cs', 'before_text': '=> value;', 'after_text': '=> value * 2;'}
    if line_endings:
        raw = source_file.read_bytes().decode('utf-8').replace('\r\n','\n')
        raw_edit.update(before_text=raw, after_text=raw.replace('=> value;', '=> value * 2;'))

    def transport(_transport, request):
        if request.method == 'GET':
            value = {'version': 'controlled'} if request.url.path == '/api/version' else {'models': [{
                'name': 'local', 'model': 'local', 'digest': '1' * 64, 'details': {'context_length': 65536},
                'capabilities': ['completion', 'tools']}]}
            return httpx.Response(200, request=request, json=value)
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            name, arguments = 'source_read', {'path': 'Library/Arithmetic.cs'}
        elif len(requests) == 2:
            name, arguments = 'candidate_submit', {'edits': [deepcopy(raw_edit)]}
        else:
            assert len(requests) == 3
            name, arguments = 'binding_add', {'expected_registry_ref': 'controlled-stale-registry',
                'source_view_ref': 'controlled-missing-view', 'target_selector': 'Library/Arithmetic.cs',
                'rationale': 'Stop the controlled task without another edit', 'expected_validation': 'Hard rejection'}
        return httpx.Response(200, request=request, json={'model': 'local', 'done': True, 'done_reason': 'stop',
            'message': {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'retained-view-' + str(len(requests)),
                'function': {'name': name, 'arguments': arguments}}]}, 'prompt_eval_count': 1, 'eval_count': 1})

    monkeypatch.setattr(httpx.HTTPTransport, 'handle_request', transport)
    original_save = TaskAgentExecutionV2._save
    def interrupt(owner, name, payload):
        reference = original_save(owner, name, payload)
        if name.startswith('provider-outcome-') and payload.get('status') == 'responded' and payload['turn'] == 2:
            retained.append((owner.store.root, owner.v2_checkpoint_ref))
            raise KeyboardInterrupt()
        return reference
    monkeypatch.setattr(TaskAgentExecutionV2, '_save', interrupt)
    with pytest.raises(KeyboardInterrupt):
        cli.main(['run-request', '--target-project', str(source), '--repository-profile', profile.reference['path'],
            '--workspace-root', str(tmp_path / 'runs'), '--settings', str(Path('config/settings.yaml').resolve()),
            '--local-ollama', '--ollama-model', 'local', '--ollama-context-window', '65536',
            '--model-call-budget-policy', 'meter_only', '--constraint-policy', 'source_priority_v1',
            '--technical-executor', 'task_agent', '--task-agent-protocol', 'v2', '--defer-approval',
            '--confirm-isolated-write', '--allow-build', '--', 'Double the input while preserving public signatures.'])
    capsys.readouterr()
    monkeypatch.setattr(TaskAgentExecutionV2, '_save', original_save)
    store, checkpoint = retained[0]
    result = resume_v2_task_agent(artifact_store_root=store, checkpoint_ref=checkpoint)
    assert len(requests) == result['cumulative_resources']['model_calls'] == 3
    loaded = load_task_agent_checkpoint(artifact_store_root=store, checkpoint_ref=result['v2_checkpoint_ref'])
    state, actual = loaded['state'], loaded['checkpoint']
    assert '=> value * 2;' in state.materialize(state.current_revision_ref)['Library/Arithmetic.cs']
    origin = next(row for row in actual['session']['actual_calls'] if row['name'] == 'candidate_submit')
    assert origin['arguments'] == {'edits': [raw_edit]}
    assert 'source_view_ref' in origin['effective_arguments']['edits'][0]
    _validate_completed(actual, store)
    if line_endings:
        converted = state.materialize(state.current_revision_ref)['Library/Arithmetic.cs']
        assert '\r\n' in converted and '\n' not in converted.replace('\r\n','')
        assert set(origin['argument_resolution']['normalized_fields']) == {'/edits/0/before_text', '/edits/0/after_text'}
    forged = deepcopy(actual)
    changed = next(row for row in forged['session']['actual_calls'] if row['name'] == 'candidate_submit')
    changed['argument_resolution']['defaulted_fields']['/edits/0/source_view_ref']['locator'][1] = 999
    with pytest.raises(ValueError, match='RESOLUTION_CHANGED'):
        _validate_completed(forged, store)
    assert len(requests) == 3 and backend._snapshot(source) == before
