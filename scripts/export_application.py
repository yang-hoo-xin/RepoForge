"""Export verified RepoForge project details to application fields or UTF-8 plain text."""

import argparse
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit


LABELS = {"tools_models": "常用 AI 工具与模型", "project_experience": "与 AI 协作完成的项目或任务"}


def evidence_url(value):
    parts = urlsplit(value)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise ValueError(f"Expected an HTTPS evidence link: {value!r}")
    return value


def application_fields(profile, terms=(), max_field_length=1000):
    if profile.get('schema_version') != 'project-application.v1':
        raise ValueError('Unsupported application profile version')
    fields, evidence = {}, {}
    for field in LABELS:
        paragraphs, sources = [], []
        for claim in profile['claims']:
            uses = claim['allowed_uses']
            if not isinstance(uses, list):
                raise ValueError(f'allowed_uses must list field names: {claim["id"]}')
            if claim['verification_status'] != '已确认' or field not in uses:
                continue
            wording = claim['candidate_wording'].strip()
            if not wording or not claim['sources']:
                raise ValueError(f'Confirmed application claim needs text and evidence: {claim["id"]}')
            paragraphs.append(wording)
            sources.extend(evidence_url(url) for url in claim['sources'])
        body = '\n\n'.join(paragraphs)
        if not body or len(body.encode('utf-16-le')) // 2 > max_field_length:
            raise ValueError(f'{field} must fit within {max_field_length} form characters and contain text')
        fields[field] = body
        evidence[field] = list(dict.fromkeys(sources))
    # 为什么要有它：岗位词只用来检查可见正文，输出的经历仍逐句来自已确认且允许投递的主张。
    matches = {}
    for term in terms:
        term = term.strip()
        if term:
            pattern = re.escape(term)
            if term.isascii():
                pattern = rf'(?<![\w+#]){pattern}(?![\w+#])'
            matches[term] = [key for key, body in fields.items() if re.search(pattern, body, re.IGNORECASE | re.ASCII)]
    return {'schema_version': profile['schema_version'], 'project': profile['project'],
            'project_url': evidence_url(profile['project_url']), 'fields': fields, 'evidence': evidence,
            'keyword_matches': matches}


def plain_text(result):
    sections = [result['project']]
    for field, label in LABELS.items():
        sections.append(f'{label}\n{result["fields"][field]}')
    urls = [result['project_url'], *(url for urls in result['evidence'].values() for url in urls)]
    sections.append('项目与证据链接\n' + '\n'.join(dict.fromkeys(urls)))
    return '\n\n'.join(sections) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('--format', choices=('text', 'json'), default='text')
    parser.add_argument('--term', action='append', default=[], help='Look up a job-description term in the exported fields')
    parser.add_argument('--max-field-length', type=int, default=1000)
    parser.add_argument('--output', type=Path, help='Write UTF-8 directly to a file (default: stdout)')
    args = parser.parse_args()
    try:
        result = application_fields(json.loads(args.profile.read_text(encoding='utf-8-sig')), args.term, args.max_field_length)
        output = plain_text(result) if args.format == 'text' else json.dumps(result, ensure_ascii=False, indent=2) + '\n'
        if args.output:
            args.output.write_text(output, encoding='utf-8')
        else:
            sys.stdout.reconfigure(encoding='utf-8')
            sys.stdout.write(output)
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(1, f'Application export failed: {error}\n')


if __name__ == '__main__':
    main()
