"""Reject incompatible public inputs before provider admission or workspace writes.

为什么要有它：私有控制通过不能证明公开求解产物能满足同一个冻结裁判的源码合同。
"""
from copy import deepcopy

import pytest

from scripts import run_repository_product_pilot as pilot
from src.mod_agent.domain.full_project_compilation import _ref, _save
from tests.unit.test_csharp_repository_backend import _profile


class ProviderReachedError(RuntimeError):
    pass


@pytest.mark.parametrize('change,expected_reason', [
    ('fixed_mismatch', 'fixed_input_changed'),
    ('missing_production', 'production_input_missing'),
    ('expanded_private_fixture_authority', 'edit_outside_evaluator_scope'),
    ('allowed_edit_difference', None),
    ('primary_private_test_difference', None),
])
def test_normal_freeze_checks_qualified_public_inputs_before_provider(tmp_path, monkeypatch, change, expected_reason):
    profile, source = _profile(tmp_path)
    rows = pilot._snapshot(source)
    contract = {'production_paths': [row['path'] for row in rows if not row['path'].startswith('tests/')],
        'source_inputs': deepcopy(rows), 'allowed_edit_paths': profile.data['allowed_edit_paths']}
    profile_ref = profile.reference
    if change == 'fixed_mismatch':
        (source / 'nuget.config').write_text('<configuration/>', encoding='utf-8')
    elif change == 'missing_production':
        contract['production_paths'].append('required.props')
        contract['source_inputs'].append({'path': 'required.props', 'sha256': '1' * 64})
    elif change == 'expanded_private_fixture_authority':
        fixture = source / 'other-tests/PrivateFixture.cs'
        fixture.parent.mkdir()
        fixture.write_text('public class PrivateFixture {}', encoding='utf-8')
        contract['production_paths'].append('other-tests/PrivateFixture.cs')
        contract['source_inputs'].append({'path': 'other-tests/PrivateFixture.cs', 'sha256': _ref(fixture)['sha256']})
        profile_ref = _save(tmp_path / 'expanded-profile.json', {**profile.data,
            'allowed_edit_paths': [*profile.data['allowed_edit_paths'], 'other-tests/PrivateFixture.cs']})
    elif change == 'allowed_edit_difference':
        (source / 'Library/Arithmetic.cs').write_text('public static class Arithmetic {}', encoding='utf-8')
    else:
        next(row for row in contract['source_inputs'] if row['path'] == 'tests/Program.cs')['sha256'] = '2' * 64
    public = tmp_path / 'public.txt'
    public.write_text('Synthetic public task.', encoding='utf-8')
    settings = tmp_path / 'settings.yaml'
    settings.write_text('llm: {}\n', encoding='utf-8')
    destination = tmp_path / 'must-not-be-created'
    config = {'mode': 'absolute_real_B', 'root': str(destination), 'public_source_root': str(source),
        'intent_ref': _save(tmp_path / 'intent.json', {'kind': 'controlled-admission'}),
        'public_problem_ref': _ref(public), 'public_contract_ref': _ref(public),
        'public_profile_ref': profile_ref, 'settings_ref': _ref(settings), 'environment': {},
        'qualification_ref': _save(tmp_path / 'qualification.json', {'qualified': True,
            'evaluator_ref': _save(tmp_path / 'evaluator.json', {'controlled': True})})}
    queries = []
    monkeypatch.setattr(pilot, 'validate_frozen_evaluator', lambda _qualification: deepcopy(contract))
    def provider(*_args):
        queries.append('directory')
        raise ProviderReachedError('stop before any provider query or workspace write')
    monkeypatch.setattr(pilot, 'read_ollama_model_identity', provider)
    with pytest.raises(ValueError if expected_reason else ProviderReachedError,
            match=expected_reason or 'stop before any provider'):
        pilot.freeze(_save(tmp_path / 'configuration.json', config))
    assert queries == ([] if expected_reason else ['directory'])
    assert not destination.exists()


def test_normal_freeze_rejects_fixed_source_change_during_model_lookup(tmp_path, monkeypatch):
    profile, source = _profile(tmp_path)
    checked = pilot.source_snapshot(source)
    contract = {'production_paths': [path for path in checked if not path.startswith('tests/')],
        'source_inputs': pilot._snapshot(source), 'allowed_edit_paths': profile.data['allowed_edit_paths']}
    public = tmp_path / 'public.txt'
    public.write_text('Synthetic public task.', encoding='utf-8')
    settings = tmp_path / 'settings.yaml'
    settings.write_text('llm: {}\n', encoding='utf-8')
    destination = tmp_path / 'must-not-be-created'
    config = {'mode': 'absolute_real_B', 'root': str(destination), 'public_source_root': str(source),
        'intent_ref': _save(tmp_path / 'intent.json', {'kind': 'controlled-source-binding'}),
        'public_problem_ref': _ref(public), 'public_contract_ref': _ref(public),
        'public_profile_ref': profile.reference, 'settings_ref': _ref(settings), 'environment': {},
        'qualification_ref': _save(tmp_path / 'qualification.json', {'qualified': True,
            'evaluator_ref': _save(tmp_path / 'evaluator.json', {'controlled': True})})}
    monkeypatch.setattr(pilot, 'validate_frozen_evaluator', lambda _qualification: deepcopy(contract))
    changed = source / profile.data['nuget_config_path']
    def lookup(*_args):
        changed.write_text('<configuration><!-- changed during lookup --></configuration>', encoding='utf-8')
        return {'model': pilot.MODEL, 'digest': pilot.DIGEST}
    monkeypatch.setattr(pilot, 'read_ollama_model_identity', lookup)
    monkeypatch.setattr(pilot, 'prepare_snapshot', lambda **_kwargs:
        pytest.fail('Source drift reached platform preparation'))
    monkeypatch.setattr(pilot, 'execute', lambda *_args, **_kwargs: pytest.fail('Unexpected dispatch'))
    with pytest.raises(ValueError, match='PILOT_PUBLIC_SOURCE_CHANGED_DURING_FREEZE'):
        pilot.freeze(_save(tmp_path / 'configuration.json', config))
    assert _ref(changed)['sha256'] != checked[profile.data['nuget_config_path']]
    assert not destination.exists()
