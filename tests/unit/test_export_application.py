import json
from pathlib import Path

import pytest

from scripts.export_application import application_fields, plain_text


@pytest.fixture
def profile():
    root = Path(__file__).resolve().parents[2]
    return json.loads((root / 'docs/portfolio/repoforge.json').read_text(encoding='utf-8'))


def test_plain_text_and_form_fields_keep_visible_claims_and_links(profile):
    pending = dict(profile['claims'][0], verification_status='待确认', candidate_wording='待验模型',
                   sources=['file:///private/notes.txt'])
    profile['claims'].append(pending)
    result = application_fields(profile, ['langgraph', '工具调用', 'Python', '待验模型', 'Pyth', 'C', 'C#'])
    text = plain_text(result)
    assert all(body in text for body in result['fields'].values())
    assert '待验模型' not in text and 'file:' not in text
    assert result['keyword_matches'] == {'langgraph': ['tools_models', 'project_experience'],
        '工具调用': ['tools_models'], 'Python': ['project_experience'], '待验模型': [],
        'Pyth': [], 'C': [], 'C#': ['project_experience']}
    assert all(url in text for urls in result['evidence'].values() for url in urls)


def test_rejects_overflow_and_unpublishable_source(profile):
    with pytest.raises(ValueError, match='form characters'):
        application_fields(profile, max_field_length=4)
    profile['claims'][0]['sources'] = ['file:///private/notes.txt']
    with pytest.raises(ValueError, match='HTTPS evidence'):
        application_fields(profile)
