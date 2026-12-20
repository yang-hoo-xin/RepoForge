"""Saved-request defaults remain separate from real model arguments and authority."""
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.mod_agent.model_qualification import canonical_hash
from src.mod_agent.task_agent_loop import TaskCandidateRevisionInputError
from src.mod_agent.task_agent_v2_recovery import (
    _validate_completed,
    restore_session,
    session_snapshot,
)
from src.mod_agent.task_agent_v2_state import TaskAgentV2StateError
from src.mod_agent.task_agent_v2_tools import resolved_origin_arguments, validate_origin_request
from tests.unit.test_task_agent_v2_admission import action, response
from tests.unit.test_task_agent_v2_admission import session as session  # noqa: F401
from tests.unit.test_task_agent_v2_state import edit
from tests.unit.test_task_agent_v2_state import state as state  # noqa: F401


def bind(session):
    request = session.owner.prepare_decision_request(session.initial_request(), session)
    reference = session.owner._save('actual-request-' + str(len(session.actual_calls)) + '.json', asdict(request))
    session.bind_actual_request(reference)
    return reference


def test_normal_loop_derives_canonical_edit_from_minimal_observed_range(session):
    from dataclasses import replace

    from src.libs.llm.agent_turn import AgentTurnResponse

    requests, raw_calls = [], []
    original_revision = session.state.current_revision_ref
    def complete(request):
        actual = session.owner.prepare_decision_request(request, session)
        request_ref = session.owner._save('view-request-' + str(len(requests)) + '.json', asdict(actual))
        session.bind_actual_request(request_ref)
        requests.append(actual)
        if len(requests) == 1:
            name, arguments = 'source_read', {'path': 'A.cs'}
        elif len(requests) == 2:
            source = asdict(actual)['tool_results'][0]['output']['value']
            name, arguments = 'candidate_submit', {'edits': [{
                'source_view_ref': source['source_view_ref'],
                'line_range': {'start_line': 1, 'line_count': 1},
                'after_text': 'a = 2;\n'}]}
        else:
            return AgentTurnResponse('ollama_chat_local', 'local', '', (), stop_reason='refusal', provider_state={})
        raw_calls.append(deepcopy(arguments))
        return replace(response(name, arguments, 'view-call-' + str(len(requests))), provider_state={
            'content': '', 'tool_calls': [{'function': {'name': name, 'arguments': arguments}}]})

    result = session.run(SimpleNamespace(complete_turn=complete), session.observe_dispatch_event)
    assert session.state.current_revision_ref != original_revision, result.termination
    assert session.state.materialize(session.state.current_revision_ref)['A.cs'] == 'a = 2;\n'
    origin = next(row for row in session.actual_calls if row['name'] == 'candidate_submit')
    assert origin['arguments'] == raw_calls[1]
    assert json.loads(Path(origin['arguments_ref']['path']).read_bytes()) == raw_calls[1]
    source = asdict(requests[1])['tool_results'][0]['output']['value']
    assert origin['effective_arguments']['edits'][0] == {'path': 'A.cs',
        'source_view_ref': source['source_view_ref'], 'before_text': 'a = 1;\n',
        'after_text': 'a = 2;\n'}
    assert origin['argument_resolution']['derived_fields']['/edits/0/path']['value'] == 'A.cs'
    assert origin['argument_resolution']['derived_fields']['/edits/0/before_text']['value'] == 'a = 1;\n'
    assert resolved_origin_arguments(origin) == origin['effective_arguments']
    assert result.unknown_effects is False


def test_omitted_revision_executes_and_retains_raw_request_resolution(session):
    reference = bind(session)
    raw = {'path': 'A.cs'}
    session.response_admission(response('source_read', raw, 'read-default'))
    selected = action(session, 'source_read')
    prepared = selected.prepare(raw)
    session.observe_dispatch_event({'event': 'tool_dispatch_started', 'call_id': 'read-default'})
    result = selected.execute(prepared.value)
    origin = session.actual_calls[0]
    assert result['text'] == 'a = 1;\n'
    assert raw == origin['arguments'] == {'path': 'A.cs'}
    assert json.loads(Path(origin['arguments_ref']['path']).read_text()) == raw
    assert origin['request_ref'] == reference
    assert origin['effective_arguments'] == prepared.value
    assert origin['argument_resolution']['defaulted_fields']['parent_revision_ref']['value'] == session.state.current_revision_ref
    assert resolved_origin_arguments(origin) == prepared.value


def test_request_time_parent_survives_state_advance_for_read_but_cannot_edit(session):
    bind(session)
    baseline = session.state.current_revision_ref
    old_view = session.state.read_source(baseline, 'A.cs')['source_view_ref']
    edit(session.state, 'A.cs', '1', '2')
    read = action(session, 'source_read').prepare({'path': 'A.cs'})
    assert read.value['parent_revision_ref'] == baseline
    assert read.version_identity == canonical_hash({'contract': session.state.contract_ref, 'revision': baseline})
    with pytest.raises(TaskAgentV2StateError, match='stale_parent_revision'):
        action(session, 'candidate_submit').prepare({'edits': [{'path': 'A.cs', 'source_view_ref': old_view,
            'before_text': '1', 'after_text': '3'}]})


def test_explicit_history_and_invalid_explicit_values_are_not_overridden(session):
    edit(session.state, 'A.cs', '1', '2')
    bind(session)
    selected = action(session, 'source_read')
    assert selected.prepare({'path': 'A.cs', 'parent_revision_ref': 'baseline'}).value['parent_revision_ref'] == 'baseline'
    with pytest.raises(Exception):
        selected.prepare({'path': 'A.cs', 'parent_revision_ref': 'not-a-revision'})


def test_registry_default_does_not_refresh_after_actual_request(session):
    bind(session)
    view = session.state.read_source('baseline', 'A.cs')['source_view_ref']
    session.state.add_binding(session.state.registry_ref, view, 'A.cs')
    with pytest.raises(TaskAgentV2StateError):
        action(session, 'binding_add').prepare({'source_view_ref': view, 'target_selector': 'A.cs',
            'rationale': 'arithmetic', 'expected_validation': 'value'})


@pytest.mark.parametrize('missing', ['source_view_ref', 'before_text', 'after_text'])
def test_edit_evidence_is_still_explicit(session, missing):
    bind(session)
    item = {'path': 'A.cs', 'source_view_ref': session.state.read_source('baseline', 'A.cs')['source_view_ref'],
            'before_text': '1', 'after_text': '2'}
    item.pop(missing)
    with pytest.raises(TaskCandidateRevisionInputError):
        action(session, 'candidate_submit').prepare({'edits': [item]})


def test_candidate_feedback_locates_nested_non_object_and_optional_parent(session):
    bind(session)
    view = session.state.read_source(session.state.current_revision_ref, 'A.cs')
    invalid = {'edits': [{'path': 'A.cs', 'source_view_ref': view['source_view_ref'],
        'before_text': '1', 'after_text': '2'}, 'parent_revision_ref'], 'line_ending_policy': 'exact'}

    with pytest.raises(TaskCandidateRevisionInputError) as caught:
        action(session, 'candidate_submit').prepare(invalid)

    assert all(message.startswith('/edits/1: ') for message in caught.value.argument_errors[:-1])
    assert caught.value.argument_errors[-1] == (
        'candidate_submit.edits accepts edit objects only; parent_revision_ref is an optional top-level field and may be omitted.')
    definition = action(session, 'candidate_submit').definition
    assert set(definition.parameters['properties']) == {'edits', 'working_state'}
    assert 'source_view_ref, line_range and after_text' in definition.description


def test_origin_tampering_and_unsent_request_are_rejected(session):
    bind(session)
    session.response_admission(response('source_read', {'path': 'A.cs'}, 'read'))
    origin = session.actual_calls[0]
    validate_origin_request(origin, [{'request_ref': origin['request_ref'], 'response_ref': origin['response_ref']}])
    with pytest.raises(ValueError, match='REQUEST_NOT_SENT'):
        validate_origin_request(origin, [])
    changed = deepcopy(origin)
    changed['effective_arguments']['parent_revision_ref'] = 'baseline'
    with pytest.raises(ValueError, match='RESOLUTION_CHANGED'):
        resolved_origin_arguments(changed)
    stripped = {key: value for key, value in origin.items()
        if key not in {'request_ref', 'effective_arguments', 'argument_resolution'}}
    with pytest.raises(ValueError, match='REQUEST_REQUIRED'):
        resolved_origin_arguments(stripped)
    legacy = {'name': 'source_read', 'arguments': {'parent_revision_ref': 'baseline', 'path': 'A.cs'}}
    assert resolved_origin_arguments(legacy) == legacy['arguments']
    assert resolved_origin_arguments({'name': 'test_catalog', 'arguments': {}}) == {}
    changed = deepcopy(origin)
    changed['argument_resolution']['defaulted_fields']['parent_revision_ref']['locator'][-1] = 'baseline_revision_ref'
    with pytest.raises(ValueError, match='RESOLUTION_CHANGED'):
        resolved_origin_arguments(changed)


def test_checkpoint_restores_saved_request_without_live_head_default(session):
    reference = bind(session)
    before = session.state.current_revision_ref
    snapshot = session_snapshot(session)
    edit(session.state, 'A.cs', '1', '2')
    session._actual_request_ref = None
    restore_session(session, snapshot)
    assert session._actual_request_ref == reference
    assert action(session, 'source_read').prepare({'path': 'A.cs'}).value['parent_revision_ref'] == before


def test_completed_read_cannot_delete_all_host_resolution_fields(session):
    session.owner.output_root = session.state.store_root / 'resolution-recovery'
    session.owner.output_root.mkdir()
    bind(session)
    raw = {'path': 'A.cs'}
    session.response_admission(response('source_read', raw, 'read'))
    origin = session.actual_calls[0]
    output = session.state.read_source(session.state.current_revision_ref, 'A.cs')
    returned = {'execution': 'executed', 'value': output}
    event = {'event': 'tool_dispatch_completed', 'call_id': 'read', 'role': 'source_read',
        'output_sha256': canonical_hash(returned)}
    receipt = {'origin': deepcopy(origin), 'output': output,
        'task_head': {'contract_ref': session.state.contract_ref},
        'session': {'current_check': None, 'public_checks': []}}
    origin['execution_receipt_ref'] = session.owner._save('read-receipt.json', receipt)
    checkpoint = {'task_contract_ref': session.state.contract_ref,
        'session': {'actual_calls': [origin], 'current_check': None, 'public_checks': []},
        'details': {'model_profile': session.owner.profile.to_dict(), 'provider_turns': [
            {'request_ref': origin['request_ref'], 'response_ref': origin['response_ref']}]},
        'loop': {'phase': 'dispatch_ready', 'events': [event], 'call_records': {'read': {
            'status': 'completed', 'arguments_sha256': canonical_hash(raw), 'result': {'output': returned}}}}}
    _validate_completed(checkpoint, session.state.store_root)
    changed = deepcopy(checkpoint)
    forged_origin = changed['session']['actual_calls'][0]
    for field in ('request_ref', 'effective_arguments', 'argument_resolution'):
        forged_origin.pop(field)
        receipt['origin'].pop(field)
    forged_origin['execution_receipt_ref'] = session.owner._save('forged-read-receipt.json', receipt)
    with pytest.raises(ValueError, match='REQUEST_REQUIRED'):
        _validate_completed(changed, session.state.store_root)


def test_current_candidate_check_and_probe_defaults_keep_model_selection_explicit(session):
    candidate = edit(session.state, 'A.cs', '1', '2')['candidate_ref']
    bind(session)
    assert action(session, 'candidate_check').prepare({}).value == {'candidate_ref': candidate}
    probe = {'files': [{'relative_path': 'Program.cs', 'content': 'class Arithmetic {}'}],
        'entrypoint_id': 'csharp_console', 'rationale': 'addition', 'expected_observation': 'sum'}
    assert action(session, 'probe_submit').prepare(probe).value['source_revision_ref'] == candidate
    with pytest.raises(ValueError, match='SELECTION_REQUIRED'):
        action(session, 'experiment_run').prepare({'kind': 'temporary_probe', 'hypothesis': 'addition', 'expected_observation': 'sum'})
    candidate_edit = action(session, 'candidate_submit').definition.parameters['properties']['edits']['items']
    assert candidate_edit['required'] == ['source_view_ref', 'line_range', 'after_text']
    assert set(candidate_edit['properties']) == {'source_view_ref', 'line_range', 'after_text'}
    for selected in session.actions():
        assert 'working_state' not in selected.definition.parameters.get('required', [])


@pytest.mark.parametrize('name', ['candidate_check', 'finish'])
def test_missing_candidate_is_not_defaulted_to_baseline_or_dispatched(session, name):
    reference = bind(session)
    current = json.loads(Path(reference['path']).read_bytes())['messages'][-1]['content']['current_task_state']
    assert current.get('current_candidate_ref') is None
    session.response_admission(response(name, {}, 'not-ready'))
    assert session.actual_calls[-1]['effective_arguments'] == {}
    with pytest.raises(ValueError, match='TASK_AGENT_CANDIDATE_NOT_READY'):
        action(session, name).prepare({})
    assert session.current_check is None and session.public_checks == []
    assert session.state.current_revision_ref == session.state.contract['baseline_manifest_ref']


def test_plan_update_reports_source_revision_without_inventing_a_candidate(session):
    bind(session)
    raw = {'plan': {'hypotheses': ['inspect source']}}
    session.response_admission(response('plan_update', raw, 'plan'))
    selected = action(session, 'plan_update')
    result = selected.execute(selected.prepare(raw).value)
    assert result['candidate_ref'] is None
    assert result['current_revision_ref'] == session.state.current_revision_ref


def test_candidate_binding_is_request_bound_and_rejects_forged_readiness(session):
    baseline_request = bind(session)
    session.response_admission(response('candidate_check', {}, 'before-candidate'))
    candidate = edit(session.state, 'A.cs', '1', '2')['candidate_ref']
    with pytest.raises(ValueError, match='TASK_AGENT_CANDIDATE_NOT_READY'):
        action(session, 'candidate_check').prepare({})
    current_request = bind(session)
    assert action(session, 'candidate_check').prepare({}).value == {'candidate_ref': candidate}
    document = json.loads(Path(current_request['path']).read_bytes())
    document['messages'][-1]['content']['current_task_state']['current_candidate_ref'] = None
    forged = session.owner._save('forged-candidate-boundary.json', document)
    with pytest.raises(ValueError, match='ACTUAL_REQUEST_BOUNDARY_CHANGED'):
        session.bind_actual_request(forged)
    assert baseline_request != current_request


def test_missing_check_for_real_candidate_is_correctable_but_explicit_invalid_values_are_not(session):
    candidate = edit(session.state, 'A.cs', '1', '2')['candidate_ref']
    bind(session)
    with pytest.raises(ValueError, match='TASK_AGENT_CANDIDATE_NOT_READY'):
        action(session, 'finish').prepare({})
    for raw in ({'candidate_ref': 7}, {'candidate_ref': 'baseline'}, {'candidate_ref': 'forged'}):
        with pytest.raises(ValueError) as error:
            action(session, 'candidate_check').prepare(raw)
        assert 'TASK_AGENT_CANDIDATE_NOT_READY' not in str(error.value)
    assert action(session, 'candidate_check').prepare({'candidate_ref': candidate}).value['candidate_ref'] == candidate


def test_legacy_saved_request_defaults_are_not_reinterpreted_as_new_readiness(session):
    from src.mod_agent.task_agent_v2_tools import resolve_tool_arguments

    reference = bind(session)
    document = json.loads(Path(reference['path']).read_bytes())
    document['messages'][-1]['content']['current_task_state'].pop('current_candidate_ref', None)
    legacy = session.owner._save('legacy-request.json', document)
    session.bind_actual_request(legacy)
    effective, resolution = resolve_tool_arguments('candidate_check', {}, legacy)
    assert effective == {'candidate_ref': session.state.current_revision_ref}
    assert resolution['defaulted_fields']['candidate_ref']['locator'][-1] == 'current_revision_ref'


def test_failed_public_episode_rejects_self_consistent_unsent_request(session):
    from src.mod_agent.model_qualification import read_bound_json
    from src.mod_agent.task_agent_v2_experience import seal_current_public_episode
    from src.mod_agent.task_agent_v2_tools import resolve_tool_arguments

    session.owner.output_root = session.state.store_root / 'failed-episode'
    session.owner.output_root.mkdir()
    actual_request_ref = bind(session)
    raw = {'path': 'A.cs'}
    session.response_admission(response('source_read', raw, 'read'))
    origin = session.actual_calls[0]
    output = session.state.read_source(session.state.current_revision_ref, 'A.cs')
    receipt = {'origin': deepcopy(origin), 'output': output, 'task_head': deepcopy(session.state.head)}
    origin['execution_receipt_ref'] = session.owner._save('actual-read-receipt.json', receipt)
    execution = {'schema_version': 'task-agent-product-execution.v2', 'status': 'blocked',
        'candidate_ref': None, 'check_ref': None, 'unknown_effects': False,
        'run_id': 'arithmetic-failure', 'request_id': 'no-candidate',
        'completed_tool_records': [deepcopy(origin)], 'provider_turns': [
            {'request_ref': actual_request_ref, 'response_ref': origin['response_ref']}]}
    execution_ref = session.owner._save('actual-execution.json', execution)
    session.owner.execution_receipt = lambda: SimpleNamespace(execution_ref=execution_ref)
    episode_ref = seal_current_public_episode(session.owner, session)
    episode = read_bound_json(episode_ref)
    assert episode['information_gain'] == ['public_process_observation']
    requested = [item for item in episode['selections'] if item['role'] == 'action_request']
    assert [item['locator'][-1] for item in requested] == ['name', 'arguments']
    assert read_bound_json(origin['arguments_ref']) == raw
    # All forged local records agree, but this copied request was never the provider turn's input.
    copied = session.owner._save('unsent-request.json', read_bound_json(actual_request_ref))
    origin['request_ref'] = copied
    origin['effective_arguments'], origin['argument_resolution'] = resolve_tool_arguments('source_read', raw, copied)
    receipt['origin'] = {key: value for key, value in origin.items() if key != 'execution_receipt_ref'}
    origin['execution_receipt_ref'] = session.owner._save('forged-read-receipt.json', receipt)
    execution['completed_tool_records'] = [deepcopy(origin)]
    execution_ref = session.owner._save('forged-execution.json', execution)
    with pytest.raises(ValueError, match='REQUEST_NOT_SENT'):
        seal_current_public_episode(session.owner, session)


def _legacy_exact_candidate_schema(request):
    definition = next(tool for tool in request['tools'] if tool['name'] == 'candidate_submit')
    outer = definition['parameters']['properties']
    text = {'type': 'string', 'minLength': 1}
    outer['parent_revision_ref'] = {**text, 'description': 'Historical explicit parent selector.'}
    outer['line_ending_policy'] = {'type': 'string', 'enum': ['exact', 'preserve_source_v1'],
        'default': 'preserve_source_v1'}
    outer['edits']['items'] = {'type': 'object', 'additionalProperties': False,
        'properties': {'path': text, 'binding_id': text, 'source_view_ref': text,
            'before_text': text, 'after_text': {'type': 'string'}, 'rationale': text},
        'required': ['before_text', 'after_text'],
        'oneOf': [{'required': ['path']}, {'required': ['binding_id']}]}
    return request


def saved_view_request(session, *, path='A.cs', legacy_exact=False):
    request = json.loads(Path(bind(session)['path']).read_bytes())
    request['tools'] = [asdict(selected.definition) for selected in session.actions()]
    if legacy_exact:
        _legacy_exact_candidate_schema(request)
    value = session.state.read_source(session.state.current_revision_ref, path)
    request['tool_results'] = [{'name': 'source_read', 'call_id': 'retained-read',
        'output': {'execution': 'executed', 'value': value}}]
    return request, value


@pytest.mark.parametrize('mode', ['current', 'historical', 'duplicate', 'paginated'])
def test_retained_view_default_has_exact_request_locator_without_store_discovery(session, mode):
    from src.mod_agent.task_agent_v2_tools import resolve_tool_arguments

    request, view = saved_view_request(session, legacy_exact=True)
    if mode == 'paginated':
        view = session.state.read_source(session.state.current_revision_ref, 'A.cs', offset_chars=4, limit_chars=3)
        assert view['truncated'] is True
        request['tool_results'][0]['output']['value'] = view
    if mode in {'historical', 'duplicate'}:
        request['historical_tool_exchanges'] = [{'tool_results': deepcopy(request['tool_results'])}]
        if mode == 'historical':
            request['tool_results'] = []
    reference = session.owner._save(mode + '-view-request.json', request)
    raw = {'edits': [{'path': 'A.cs', 'before_text': '1;', 'after_text': '2;'}]}
    reads = []
    def reader(selected):
        reads.append(selected)
        assert selected == reference
        return deepcopy(request)
    effective, resolution = resolve_tool_arguments('candidate_submit', raw, reference, reader=reader)
    assert reads == [reference] and 'source_view_ref' not in raw['edits'][0]
    assert effective['edits'][0]['source_view_ref'] == view['source_view_ref']
    expected = (['historical_tool_exchanges', 0, 'tool_results'] if mode == 'historical' else ['tool_results'])
    assert resolution['defaulted_fields']['/edits/0/source_view_ref']['locator'] == [*expected, 0, 'output', 'value', 'source_view_ref']


@pytest.mark.parametrize('mode', ['ambiguous', 'partial_text', 'split_pages', 'summary', 'search', 'history_read',
    'unexecuted', 'wrong_root', 'stale', 'foreign_contract', 'unsafe_path', 'old_schema', 'unknown_schema', 'duplicate_tool'])
def test_missing_or_ambiguous_retained_evidence_keeps_view_explicit(session, mode):
    from src.mod_agent.task_agent_v2_tools import resolve_tool_arguments

    request, value = saved_view_request(session, legacy_exact=True)
    raw = {'edits': [{'path': 'A.cs', 'before_text': '= 1;', 'after_text': '= 2;'}]}
    item = request['tool_results'][0]
    definition = next(tool for tool in request['tools'] if tool['name'] == 'candidate_submit')
    if mode == 'ambiguous':
        other = session.state.read_source(session.state.current_revision_ref, 'A.cs', offset_chars=2, limit_chars=5)
        request['historical_tool_exchanges'] = [{'tool_results': [{'name': 'candidate_read', 'call_id': 'other-read',
            'output': {'execution': 'executed', 'value': other}}]}]
    elif mode == 'split_pages':
        request['tool_results'] = [{'name': 'source_read', 'call_id': str(offset), 'output': {'execution': 'executed',
            'value': session.state.read_source(session.state.current_revision_ref, 'A.cs', offset_chars=offset, limit_chars=4)}}
            for offset in (0, 4)]
    elif mode == 'partial_text':
        value['text'] = value['text'][:-1]
    elif mode == 'summary':
        item['output']['value'] = {'source_view_ref': value['source_view_ref'], 'text': value['text']}
    elif mode in {'search', 'history_read'}:
        item['name'] = 'source_search' if mode == 'search' else mode
    elif mode == 'unexecuted':
        item['output']['execution'] = 'reused'
    elif mode == 'wrong_root':
        value['root_id'] = 'dep'
    elif mode == 'stale':
        value['parent_revision_ref'] = 'stale-revision'
    elif mode == 'foreign_contract':
        value['contract_ref'] = 'other-contract'
    elif mode == 'unsafe_path':
        raw['edits'][0]['path'] = value['path'] = '../A.cs'
    elif mode == 'old_schema':
        definition['parameters']['properties']['edits']['items']['required'].insert(0, 'source_view_ref')
    elif mode == 'unknown_schema':
        definition['parameters']['allOf'] = [{'required': ['extra-contract-field']}]
    else:
        request['tools'].append(deepcopy(definition))
    reference = session.owner._save(mode + '-rejected-request.json', request)
    session.bind_actual_request(reference)
    effective, resolution = resolve_tool_arguments('candidate_submit', raw, reference)
    assert 'source_view_ref' not in effective['edits'][0]
    assert '/edits/0/source_view_ref' not in resolution['defaulted_fields']
    before = session.state.head_path.read_bytes()
    with pytest.raises(TaskCandidateRevisionInputError) as caught:
        action(session, 'candidate_submit').prepare(raw)
    assert session.state.head_path.read_bytes() == before
    if mode == 'ambiguous':
        assert 'exactly one' in str(caught.value.argument_errors)


def test_view_defaults_do_not_override_explicit_refs_or_source_authority(session):
    from src.mod_agent.task_agent_v2_tools import resolve_tool_arguments

    request, value = saved_view_request(session, path='private.cs', legacy_exact=True)
    reference = session.owner._save('unauthorized-read-request.json', request)
    session.bind_actual_request(reference)
    raw = {'edits': [{'path': 'private.cs', 'before_text': 'private', 'after_text': 'changed'}]}
    with pytest.raises(TaskAgentV2StateError, match='edit_path_denied'):
        action(session, 'candidate_submit').prepare(raw)
    for explicit in (value['source_view_ref'], 'forged-explicit', None):
        selected = deepcopy(raw)
        selected['edits'][0]['source_view_ref'] = explicit
        effective, resolution = resolve_tool_arguments('candidate_submit', selected, reference)
        assert effective['edits'][0]['source_view_ref'] == explicit
        assert '/edits/0/source_view_ref' not in resolution['defaulted_fields']


def test_view_resolution_replay_keeps_old_schema_and_detects_provenance_tampering(session):
    from src.mod_agent.task_agent_v2_tools import resolve_tool_arguments

    request, _ = saved_view_request(session, legacy_exact=True)
    raw = {'parent_revision_ref': session.state.current_revision_ref,
        'edits': [{'path': 'A.cs', 'before_text': '1', 'after_text': '2'}]}
    legacy = deepcopy(request)
    next(tool for tool in legacy['tools'] if tool['name'] == 'candidate_submit')['parameters']['properties']['edits']['items']['required'].insert(0, 'source_view_ref')
    legacy_ref = session.owner._save('legacy-explicit-view-request.json', legacy)
    old_origin = {'name': 'candidate_submit', 'arguments': deepcopy(raw), 'effective_arguments': deepcopy(raw),
        'request_ref': legacy_ref, 'argument_resolution': {'schema': 'task-agent-argument-resolution.v1',
            'request_ref': legacy_ref, 'defaulted_fields': {}}}
    assert resolved_origin_arguments(old_origin) == raw
    reference = session.owner._save('new-optional-view-request.json', request)
    effective, resolution = resolve_tool_arguments('candidate_submit', raw, reference)
    origin = {**old_origin, 'request_ref': reference, 'effective_arguments': effective, 'argument_resolution': resolution}
    changed = deepcopy(origin)
    changed['argument_resolution']['defaulted_fields']['/edits/0/source_view_ref']['locator'][1] = 7
    with pytest.raises(ValueError, match='RESOLUTION_CHANGED'):
        resolved_origin_arguments(changed)
    stripped = {key: value for key, value in origin.items() if key not in {'request_ref', 'effective_arguments', 'argument_resolution'}}
    assert resolved_origin_arguments(stripped) == raw  # Legacy rejected input remains interpretable.
    with pytest.raises(ValueError, match='REQUEST_REQUIRED'):
        resolved_origin_arguments({**stripped, 'execution_receipt_ref': {'path': 'completed-receipt'}})
