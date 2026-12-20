"""Exercise explanation termination through the retained request and native task loop."""

from dataclasses import asdict, replace
from types import SimpleNamespace

from src.mod_agent.model_qualification import read_bound_json
from src.mod_agent.task_agent_v2_state import TaskAgentV2State
from tests.unit.test_task_agent_v2_admission import response
from tests.unit.test_task_agent_v2_admission import session as session
from tests.unit.test_task_agent_v2_state import state as state


def test_explanation_finishes_using_only_source_exposed_in_the_model_request(session):
    prior = session.state
    source = prior.load(prior.contract['baseline_manifest_ref'])['source_root']
    dependencies = {key: prior.load(ref)['source_root']
        for key, ref in prior.contract['read_roots'].items() if key != 'target'}
    session.state = TaskAgentV2State.create(prior.store_root, 'explain-fixture', source,
        read_roots=dependencies, allowed_edit_paths=[], authority_ref=prior.contract['authority_ref'],
        contract_fields={'delivery_goal': 'explain'})
    session.owner._v2_state = session.state
    unseen = session.state.read_source('baseline', 'A.cs', limit_chars=1)['source_view_ref']
    requests = []
    evidence = None

    def reply(name, arguments, call_id):
        return replace(response(name, arguments, call_id), provider_state={
            'role': 'assistant', 'content': '',
            'tool_calls': [{'id': call_id, 'function': {'name': name, 'arguments': arguments}}]})

    def complete(request):
        nonlocal evidence
        request = session.owner.prepare_decision_request(request, session)
        session.bind_actual_request(session.owner._save(f'actual-{len(requests)}.json', asdict(request)))
        requests.append(request)
        menu = {tool.name for tool in request.tools}
        assert 'submit_explanation' in menu and 'candidate_submit' not in menu
        assert request.messages[-1].content['current_task_state']['delivery_goal'] == 'explain'
        if len(requests) == 1:
            return reply('source_read', {'path': 'A.cs'}, 'read')
        if len(requests) == 2:
            evidence = request.tool_results[-1].output['value']['source_view_ref']
            assert evidence != unseen
            return reply('submit_explanation', {'answer': 'The source reads 1.',
                'evidence_refs': [unseen]}, 'unseen')
        return reply('submit_explanation', {'answer': 'The source reads 1.', 'evidence_refs': [evidence]}, 'answer')

    result = session.run(SimpleNamespace(complete_turn=complete), session.observe_dispatch_event)
    assert result.status == 'completed', result.termination
    assert result.call_records['unseen']['status'] == 'not_dispatched'
    explanation = read_bound_json(result.completion['explanation_ref'])
    assert explanation['answer'] == 'The source reads 1.'
    assert explanation['verification_label'] == '实际行为未验证'
    assert explanation['evidence'][0]['path'] == 'A.cs'
    assert session.state.current_candidate_ref is None
