"""Real loopback HTTP and native CLI finalization; no model or SDK execution.

为什么要有它：发送前检查不能证明阻塞中的HTTP会归还控制权并保存原生终态。
"""
import io
import json
import os
import sys
import threading
import time
from contextlib import contextmanager, nullcontext, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from src.libs.llm import agent_turn
from src.mod_agent import cli, local_entry
from src.mod_agent.domain import csharp_repository_backend as backend
from src.mod_agent.task_agent_v2_execution import TaskAgentExecutionV2
from tests.unit.test_csharp_repository_backend import _fake_execution, _profile


@contextmanager
def loopback_server(delay_seconds=0.6):
    requests = []
    received = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            received.set()
            time.sleep(delay_seconds)
            body = json.dumps({'model': 'synthetic-loopback',
                'message': {'role': 'assistant', 'content': 'fixture'},
                'done': True, 'done_reason': 'stop', 'prompt_eval_count': 1, 'eval_count': 1}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}', requests, received
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)


@pytest.fixture
def delayed_server():
    with loopback_server() as server:
        yield server


def deadline_context(deadline):
    # Scope: retain a red-capable test against the original sender before this API exists.
    # 为什么要有它：首红须来自真实迟响应越过截止，而不是仅因新函数尚未定义。
    factory = getattr(agent_turn, 'agent_request_deadline', None)
    return factory(deadline) if factory is not None else nullcontext()


@pytest.mark.parametrize('sender_kind', ['local', 'external'])
def test_inflight_http_uses_owner_deadline(delayed_server, sender_kind):
    url, requests, received = delayed_server
    sender = (agent_turn._LoopbackHttpJsonSender(timeout_seconds=2) if sender_kind == 'local'
        else agent_turn._HttpJsonSender(api_key='synthetic-test-key', timeout_seconds=2, trust_env=False))
    started = time.monotonic()
    with deadline_context(started + 0.2):
        with pytest.raises(agent_turn.AgentTurnProviderError) as caught:
            sender(url + '/api/chat', {'synthetic': True}, {'Content-Type': 'application/json'})
    assert received.wait(0.2) and len(requests) == 1
    assert time.monotonic() - started < 0.55
    diagnostic = caught.value.diagnostic
    assert diagnostic['transport_attempted'] is True
    assert diagnostic['usage_available'] is False and diagnostic['measured_usage'] is None
    assert diagnostic['termination']['code'] == 'TASK_AGENT_WALL_BUDGET_EXHAUSTED'
    assert sender.timeout_seconds == 2


@pytest.mark.parametrize('sender_kind', ['local', 'external'])
def test_expired_owner_deadline_never_sends(delayed_server, sender_kind):
    url, requests, _ = delayed_server
    sender = (agent_turn._LoopbackHttpJsonSender(timeout_seconds=2) if sender_kind == 'local'
        else agent_turn._HttpJsonSender(api_key='synthetic-test-key', timeout_seconds=2, trust_env=False))
    with deadline_context(time.monotonic() - 1):
        with pytest.raises(agent_turn.AgentTurnProviderError) as caught:
            sender(url + '/api/chat', {}, {})
    assert requests == []
    assert caught.value.diagnostic['transport_attempted'] is False


def test_shorter_provider_timeout_is_preserved(delayed_server):
    url, requests, _ = delayed_server
    sender = agent_turn._LoopbackHttpJsonSender(timeout_seconds=0.1)
    with deadline_context(time.monotonic() + 5):
        with pytest.raises(agent_turn.AgentTurnProviderError) as caught:
            sender(url + '/api/chat', {}, {})
    assert len(requests) == 1 and sender.timeout_seconds == 0.1
    assert caught.value.diagnostic['request_timeout_seconds'] == 0.1
    assert 'termination' not in caught.value.diagnostic


def test_nested_deadline_cannot_extend_parent_and_does_not_leak(delayed_server):
    url, requests, _ = delayed_server
    sender = agent_turn._LoopbackHttpJsonSender(timeout_seconds=2)
    with deadline_context(time.monotonic() - 1):
        with deadline_context(time.monotonic() + 10):
            with pytest.raises(agent_turn.AgentTurnProviderError) as caught:
                sender(url + '/api/chat', {}, {})
    assert caught.value.diagnostic['transport_attempted'] is False and requests == []
    response = sender(url + '/api/chat', {}, {})
    assert response['message']['content'] == 'fixture' and len(requests) == 1
    assert sender.timeout_seconds == 2


def _native_cli_fixture(tmp_path, monkeypatch, capsys, delayed_server, *, owner_window=0.3, configured_timeout=2):
    url, requests, _ = delayed_server
    profile, source = _profile(tmp_path, real=False)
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
    original_transport = httpx.HTTPTransport.handle_request
    observed_sends = []

    def transport(transport_owner, request):
        if request.method == 'GET':
            value = {'version': 'controlled-no-model'} if request.url.path == '/api/version' else {
                'models': [{'name': 'synthetic-loopback', 'model': 'synthetic-loopback', 'digest': '1' * 64,
                    'details': {'context_length': 65536}, 'capabilities': ['completion', 'tools']}]}
            return httpx.Response(200, request=request, json=value)
        assert request.url.path == '/api/chat'
        observed_sends.append(request.url.path)
        return original_transport(transport_owner, request)

    monkeypatch.setattr(httpx.HTTPTransport, 'handle_request', transport)
    original_prepare = TaskAgentExecutionV2.prepare_decision_request
    owners = []

    def short_remaining_window(owner, request, session):
        prepared = original_prepare(owner, request, session)
        owners.append(owner)
        # Scope: start the small window after fixture preparation; HTTP still uses the actual sender.
        # 为什么要有它：此测试针对已发请求超时，不让源码准备耗时把它变成发送前拒绝。
        if owner_window is not None:
            owner.deadline = time.monotonic() + owner_window
            owner.deadline_utc = time.time() + owner_window
        return prepared

    monkeypatch.setattr(TaskAgentExecutionV2, 'prepare_decision_request', short_remaining_window)
    code = cli.main(['run-request', '--target-project', str(source), '--repository-profile', profile.reference['path'],
        '--workspace-root', str(tmp_path / 'runs'), '--settings', str(Path('config/settings.yaml').resolve()),
        '--local-ollama', '--ollama-base-url', url, '--ollama-model', 'synthetic-loopback',
        '--ollama-context-window', '65536', '--ollama-timeout-seconds', str(configured_timeout),
        '--model-call-budget-policy', 'meter_only', '--constraint-policy', 'source_priority_v1',
        '--technical-executor', 'task_agent', '--task-agent-protocol', 'v2', '--defer-approval',
        '--confirm-isolated-write', '--allow-build', '--', 'Inspect the library without modifying source.'])
    pending = json.loads(capsys.readouterr().out)
    assert code != 0 and len(observed_sends) == 1 and len(owners) == 1
    if requests is not None:
        assert len(requests) == 1
    outcome = pending['task_agent_outcome']
    assert outcome['status'] == 'blocked' and outcome['budget_after']['consumed'] == 1
    diagnostic = outcome['termination']['detail']['provider_diagnostic']
    assert diagnostic['transport_attempted'] is True
    assert diagnostic['usage_available'] is False and diagnostic['measured_usage'] is None
    assert diagnostic['termination']['code'] == 'TASK_AGENT_WALL_BUDGET_EXHAUSTED'
    owner = owners[0]
    assert owner._v2_session.actual_calls == []
    assert owner._v2_state.head['resources']['model_calls'] == 1
    assert owner._v2_state.head['resources']['unknown_usage_calls'] == 1
    execution_path = Path(outcome['execution_ref']['path'])
    execution = json.loads(execution_path.read_text(encoding='utf-8'))
    assert execution['status'] == 'blocked' and len(execution['provider_turns']) == 1
    turn = execution['provider_turns'][0]
    assert turn['status'] == 'failed' and turn['usage_available'] is False and turn['usage'] is None
    run_root = next(path for path in execution_path.parents if (path / 'run_manifest.json').exists())
    result = json.loads((run_root / 'run_result.json').read_text(encoding='utf-8'))
    assert result['task_agent_outcome']['execution_ref'] == outcome['execution_ref']
    assert backend._snapshot(source) == before
    return {'execution_ref': outcome['execution_ref'], 'run_result_path': str(run_root / 'run_result.json'),
        'owner_deadline_utc': owner.deadline_utc, 'provider_sends': len(observed_sends),
        'reserved_calls': outcome['budget_after']['consumed'], 'unknown_usage_calls': 1,
        'tool_calls': 0, 'native_files_verified_at_utc': time.time(), 'real_model_calls': 0, 'real_sdk_calls': 0}


def test_native_cli_http_timeout_keeps_unknown_usage_and_final_records(tmp_path, monkeypatch, capsys, delayed_server):
    _native_cli_fixture(tmp_path, monkeypatch, capsys, delayed_server)


def run_native_deadline_child(root, url):
    """Run the same CLI fixture with the actual inherited UTC deadline, never alter the owner.

    为什么要有它：独立子进程必须从真实环境截止收尾，不能把测试手改owner的窗口当作父子截止证据。
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    capture = io.StringIO()
    capsys = SimpleNamespace(readouterr=lambda: SimpleNamespace(out=capture.getvalue()))
    started = time.monotonic()
    with pytest.MonkeyPatch.context() as monkeypatch, redirect_stdout(capture):
        observed = _native_cli_fixture(root, monkeypatch, capsys, (url, None, None),
            owner_window=None, configured_timeout=30)
    observed.update(child_pid=os.getpid(), inherited_deadline_utc=float(os.environ['REPOFORGE_TASK_DEADLINE_UTC']),
        elapsed_seconds=time.monotonic() - started)
    (root / 'native-deadline-child-result.json').write_text(json.dumps(observed, indent=2), encoding='utf-8')
    return 0


@pytest.mark.skipif(os.name != 'nt', reason='Uses the existing Windows owned-process controller.')
def test_native_child_finalizes_before_parent_hardstop(tmp_path):
    from scripts.run_benchmark_arm import execute

    work = Path(__file__).resolve().parents[2]
    with loopback_server(delay_seconds=20) as (url, requests, _):
        anchor, anchor_utc = time.monotonic(), time.time()
        hard_deadline = anchor + 15
        child_deadline_utc = anchor_utc + 10
        environment = {**os.environ, 'REPOFORGE_TASK_DEADLINE_UTC': str(anchor_utc + 15)}
        (tmp_path / 'protocol.json').write_text(json.dumps({
            'parent_hardstop_seconds': 15, 'parent_deadline_utc': anchor_utc + 15,
            'child_deadline_seconds': 10, 'child_deadline_utc': child_deadline_utc,
            'synthetic_response_delay_seconds': 20, 'real_model_calls': 0, 'real_sdk_calls': 0,
            'owner_deadline_modified_in_child': False}, indent=2), encoding='utf-8')
        command = [sys.executable, '-I', '-B', '-X', 'utf8', '-c',
            'import sys; sys.path.insert(0,sys.argv[1]); '
            'from tests.unit.test_agent_transport_deadline import run_native_deadline_child; '
            'raise SystemExit(run_native_deadline_child(sys.argv[2],sys.argv[3]))',
            str(work), str(tmp_path / 'child'), url]
        process = execute(command, cwd=work, stdin_path=None, output=tmp_path / 'process',
            deadline=hard_deadline, environment=environment, task_deadline_utc=child_deadline_utc)
        (tmp_path / 'observed-loopback.json').write_text(json.dumps({
            'requests_received': len(requests), 'elapsed_seconds': time.monotonic() - anchor,
            'process_ref': str(tmp_path / 'process/process.json')}, indent=2), encoding='utf-8')
        assert process['timeout'] is False and process['exit_code'] == 0, process
        assert process['deadline_utc'] - child_deadline_utc == pytest.approx(5, abs=0.1)
        assert process['task_deadline_utc'] == child_deadline_utc
        observed = json.loads((tmp_path / 'child/native-deadline-child-result.json').read_text(encoding='utf-8'))
        assert observed['inherited_deadline_utc'] == observed['owner_deadline_utc'] == child_deadline_utc
        assert observed['native_files_verified_at_utc'] < anchor_utc + 15
        assert len(requests) == observed['provider_sends'] == observed['reserved_calls'] == 1
        assert observed['unknown_usage_calls'] == 1 and observed['tool_calls'] == 0
        assert process['owned_process_residuals'] == []
