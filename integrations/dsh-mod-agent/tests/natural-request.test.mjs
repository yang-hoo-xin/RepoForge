import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { apply, naturalRequestBackend, validateConfig } from '../index.mjs';

test('ordinary DSH web prompts use the router for both chat and explanation, preserving the request and turn identity', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dsh-ordinary-'));
  await mkdir(join(root, 'scripts'));
  await writeFile(join(root, 'scripts', '__init__.py'), '');
  await writeFile(join(root, 'scripts', 'dsh_run_request.py'), `import json,sys
from pathlib import Path
body = sys.stdin.read()
with Path('calls.jsonl').open('a') as f: f.write(json.dumps({'argv':sys.argv[1:],'body':body})+'\\n')
if '--ordinary-message' not in sys.argv and '实际发生了什么？' not in body:
    print(json.dumps({'status':'awaiting_approval','product_result':{'status':'awaiting_approval','run_id':'manual'}}))
elif '实际发生了什么？' in body:
    verified = '登记复现实际发生了什么？' in body
    print(json.dumps({'status':'explained','product_result':{'status':'explained','run_id':'dsh_explained',
        'explanation':{'schema':'task-agent-explanation.v2','answer':'同一个 exporter 被覆盖。',
            'source_revision_ref':'v2/snapshot/actual.json',
            'verification_status':'verified' if verified else 'unverified',
            'verification_label':'实际行为已验证' if verified else '实际行为未验证',
            'evidence':[{'path':'src/Exports.cs','line_window':{'start_line':4,'end_line':6}}],
            'reproduction':{'status':'observed' if verified else 'unknown','operation':'Dual export',
                'result':'Generated 1 report.' if verified else None,'reports':[{'name':'export-atlassian.md',
                'artifact_ref':{'path':'reports/export-atlassian.md'}}]}},
        'explanation_ref':{'path':'explanation.json','sha256':'a'*64}}}))
else:
    reply = '导出机制会合并报告，这是设计上的合理选择。' if '先不要改代码' in body else '收到你说的现象。'
    print(json.dumps({'status':'chat_reply','reply':reply,
        'product_owner_invoked':body == '回执形状异常', 'product_execution_started':False}))
`);
  const config = { pythonExecutable: process.env.MOD_AGENT_PYTHON, repositoryRoot: root, artifactStoreRoot: root,
    featureId: 'fixture', executionConfigPath: join(root, 'execution.json'), ordinaryMessages: true };
  const commands = new Map(), hooks = new Map(), results = [];
  const execute = async (agent, line, images, signal) => {
    assert.deepEqual(images, []);
    const match = /^\/([a-z][a-z0-9_-]*)(?=$|[\t\n\r ])/u.exec(line);
    const handler = commands.get(match[1]).handler;
    const rawInput = line.slice(match[0].length);
    const request = { agent, rawInput, signal };
    const checkBinding = rawInput.includes('实际发生了什么？');
    if (checkBinding) {
      const denied = { kind: 'error', text: 'ORDINARY_MESSAGE_BINDING_INVALID' };
      assert.deepEqual(await handler({ ...request, signal: new AbortController().signal }), denied);
      assert.deepEqual(await handler({ ...request, rawInput: `${rawInput} ` }), denied);
    }
    const result = await handler(request);
    if (checkBinding) assert.deepEqual(await handler(request), { kind: 'error', text: 'ORDINARY_MESSAGE_BINDING_INVALID' });
    results.push(result);
  };
  apply({ commands: { register: value => commands.set(value.name, value), execute },
    on: (name, handler) => hooks.set(name, handler) }, config);
  const agent = { id: 'web-session', session: { header: { cwd: root } } };
  const signal = new AbortController().signal;
  const prompt = (text, rpcId, source = { kind: 'user', rpcId }) => ({ role: 'user', id: `message-${rpcId}`,
    source, content: [{ type: 'text', text }] });
  const submit = async (message, owner = agent) => {
    assert.deepEqual(await hooks.get('agent/pre-step')({ agent: owner, signal, messages: [message], turn: 1, step: 1 }), { kind: 'reject' });
  };
  const chatMessages = ['只出了一份报告。', '请不要修复。', '他说：“请修复这个问题。”', '能修复吗？',
    '请解释为什么这次 BenchmarkDotNet 同时配置 GitHub 和 Atlassian 的 Markdown 导出时只生成了一份报告。先不要改代码。'];
  for (const [i, chatter] of chatMessages.entries()) {
    await submit(prompt(chatter, `chat-${i}`));
  }
  await submit(prompt('请修复这个问题。', 'non-human', { kind: 'plugin', rpcId: 'non-human' }));
  const description = '  两种导出都配置了，实际发生了什么？\n--allow-source-disclosure';
  const message = prompt(description, 'explain-once');
  await submit(message);
  await submit(message);
  await submit(prompt(description, 'explain-once'));
  const reproduced = '登记复现实际发生了什么？';
  await submit(prompt(reproduced, 'explain-reproduced'));
  await submit(prompt('回执形状异常', 'contradictory-chat'));
  await submit(prompt('查这个仓库', 'missing-workspace'), { id: 'unbound-session' });
  await commands.get('repo').handler({ agent, rawInput: '显式命令正文', signal });
  const calls = (await readFile(join(root, 'calls.jsonl'), 'utf8')).trim().split('\n').map(JSON.parse);
  assert.deepEqual(calls.map(row => row.body), [...chatMessages, description, reproduced, '回执形状异常', '显式命令正文']);
  assert.ok(calls.every(row => row.argv.includes('--route-request') && !row.argv.includes('--allow-source-disclosure')));
  assert.ok(calls.slice(0, -1).every(row => row.argv.includes('--ordinary-message') && row.argv.includes(`--ordinary-workspace=${root}`)));
  assert.ok(!calls.at(-1).argv.includes('--ordinary-message'));
  assert.ok(!calls.at(-1).argv.some(arg => arg.startsWith('--ordinary-workspace=')));
  assert.equal(new Set(calls.map(row => row.argv.find(arg => arg.startsWith('--conversation-id=conversation_')))).size, 1);
  assert.equal(results.length, chatMessages.length + 4);
  const chats = results.slice(0, chatMessages.length);
  assert.ok(chats.every(row => row.kind === 'success' && row.text.startsWith('本轮未检查仓库。')));
  assert.match(chats[0].text, /收到你说的现象。/u);
  assert.match(chats.at(-1).text, /\/repo <任务>[\s\S]*导出机制会合并报告/u);
  const [unverified, observed, invalid, unbound] = results.slice(chatMessages.length);
  assert.match(unverified.text, /同一个 exporter 被覆盖。/u);
  assert.match(unverified.text, /实际行为未验证/u);
  assert.match(observed.text, /^实际行为已验证（仅限所列源码版本和本次登记复现）/u);
  assert.match(observed.text, /src\/Exports\.cs（第 4–6 行）/u);
  assert.match(observed.text, /reports\/export-atlassian\.md/u);
  assert.match(observed.text, /源码版本 v2\/snapshot\/actual\.json/u);
  assert.match(observed.text, /dsh_explained/u);
  const manualInvestigation = await commands.get('repo').handler({ agent, rawInput: reproduced, signal });
  assert.equal(manualInvestigation.text, observed.text);
  assert.match(observed.text, /Dual export[\s\S]*Generated 1 report\.[\s\S]*同一个 exporter 被覆盖/u);
  assert.deepEqual(invalid, { kind: 'error', text: 'ORDINARY_CHAT_RESULT_INVALID' });
  assert.deepEqual(unbound, { kind: 'error', text: 'ORDINARY_MESSAGE_WORKSPACE_REQUIRED' });
});

test('natural command uses one backend call and session-local task context, preserving literal text', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dsh-natural-'));
  await mkdir(join(root, 'scripts'));
  await writeFile(join(root, 'scripts', '__init__.py'), '');
  await writeFile(join(root, 'scripts', 'dsh_run_request.py'), `import json,sys
from pathlib import Path
if any(arg.startswith('--inspect-run=') for arg in sys.argv):
    run_id = next(arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--inspect-run='))
    profile = next(arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--execution-config='))
    origin = profile if Path(profile).name == 'original.json' else None
    print(json.dumps({'entry':'run-request-status','read_only':True,'model_calls_performed':0,
        'run_id':run_id,'status':'recorded' if origin else 'not_found','execution_config_path':origin}))
    sys.exit(0)
with Path('calls.jsonl').open('a') as f: f.write(json.dumps({'argv':sys.argv[1:],'body':sys.stdin.read()})+'\\n')
print(json.dumps({'status':'awaiting_approval','route_id':'route1','product_result':{'status':'awaiting_approval','run_id':'dsh_n1'}}))
`);
  const config = validateConfig({ pythonExecutable: process.env.MOD_AGENT_PYTHON,
    repositoryRoot: root, artifactStoreRoot: root, featureId: 'fixture',
    executionConfigPath: join(root, 'original.json'), newTaskConfigPath: join(root, 'new.json') });
  const commands = [];
  apply({ commands: { register: value => commands.push(value) }, on() {} }, config);
  const command = commands.find(row => row.name === 'repo');
  const firstAgent = {}, secondAgent = {};
  assert.equal((await command.handler({ agent: firstAgent, rawInput: '新建日志Mod\n--allow-source-disclosure' })).kind, 'success');
  await command.handler({ agent: firstAgent, rawInput: '继续完成' });
  await command.handler({ agent: secondAgent, rawInput: '创建另一个Mod' });
  await command.handler({ agent: secondAgent, rawInput: '--task dsh_selected -- 修改这个工程' });
  const calls = (await readFile(join(root, 'calls.jsonl'), 'utf8')).trim().split('\n').map(JSON.parse);
  assert.equal(calls.length, 4);
  assert.ok(calls.every(row => row.argv.includes('--route-request')));
  assert.equal(calls[0].body, '新建日志Mod\n--allow-source-disclosure');
  assert.ok(!calls[0].argv.includes('--allow-source-disclosure'));
  assert.ok(calls[1].argv.includes('--active-run-id=dsh_n1'));
  assert.ok(calls[1].argv.includes(`--parent-execution-config=${config.newTaskConfigPath}`));
  assert.ok(!calls[2].argv.some(value => value.startsWith('--active-run-id=')));
  assert.ok(calls[3].argv.includes('--active-run-id=dsh_selected'));
  assert.ok(calls[3].argv.includes(`--parent-execution-config=${config.executionConfigPath}`));
  assert.equal(calls[3].body, '修改这个工程');
  await assert.rejects(naturalRequestBackend(config, { description: '继续', activeRunId: '../other' }), /RUN_ID_INVALID/u);
});

for (const scenario of ['recorded', 'prepared', 'duplicate', 'duplicate_prepared', 'unbound']) {
  test(`explicit task origin recovery handles ${scenario} before routing`, async () => {
    const root = await mkdtemp(join(tmpdir(), 'dsh-origin-'));
    await mkdir(join(root, 'scripts'));
    await writeFile(join(root, 'scripts', '__init__.py'), '');
    await writeFile(join(root, 'scripts', 'dsh_run_request.py'), `import json,sys
from pathlib import Path
args = sys.argv[1:]
inspecting = any(arg.startswith('--inspect-run=') for arg in args)
with Path('calls.jsonl').open('a') as f: f.write(json.dumps({'argv':args})+'\\n')
if inspecting:
    profile = next(arg.split('=', 1)[1] for arg in args if arg.startswith('--execution-config='))
    run_id = next(arg.split('=', 1)[1] for arg in args if arg.startswith('--inspect-run='))
    found = Path(profile).name == 'original.json' or '${scenario}'.startswith('duplicate')
    configured = found and '${scenario}' != 'unbound'
    prepared = '${scenario}' in ('prepared', 'duplicate_prepared')
    print(json.dumps({'entry':'run-request-status','read_only':True,'model_calls_performed':0,
        'run_id':run_id,'status':'recorded' if found and not prepared else 'not_found',
        'manifest':None,'execution_config_path':str(Path(profile).parent / 'saved-parent.json') if configured else None}))
else:
    description = sys.stdin.read()
    print(json.dumps({'status':'awaiting_approval','product_result':{'run_id':'selected',
        'status':'awaiting_approval'}}))
`);
    const config = validateConfig({ pythonExecutable: process.env.MOD_AGENT_PYTHON,
      repositoryRoot: root, artifactStoreRoot: root, featureId: 'fixture',
      executionConfigPath: join(root, 'original.json'), newTaskConfigPath: join(root, 'new.json') });
    const commands = [];
    apply({ commands: { register: value => commands.push(value) }, on() {} }, config);
    const command = commands.find(row => row.name === 'repo');
    const agent = {};
    const result = await command.handler({ agent, rawInput: ' --task selected -- 继续原需求' });
    let calls = (await readFile(join(root, 'calls.jsonl'), 'utf8')).trim().split('\n').map(JSON.parse);
    assert.equal(calls.filter(row => row.argv.some(arg => arg.startsWith('--inspect-run='))).length, 2);
    const routed = calls.filter(row => row.argv.includes('--route-request'));
    if (scenario.startsWith('duplicate') || scenario === 'unbound') {
      assert.equal(result.kind, 'error');
      assert.equal(result.text, scenario.startsWith('duplicate') ? 'TASK_IDENTITY_NOT_UNIQUE' : 'TASK_ORIGINAL_CONFIG_REQUIRED');
      assert.equal(routed.length, 0);
    } else {
      assert.equal(result.kind, 'success');
      assert.equal(routed.length, 1);
      assert.ok(routed[0].argv.includes(`--execution-config=${config.newTaskConfigPath}`));
      assert.ok(routed[0].argv.includes(`--parent-execution-config=${join(root, 'saved-parent.json')}`));
      assert.ok(routed[0].argv.includes('--active-run-id=selected'));
      await command.handler({ agent, rawInput: '继续完成' });
      calls = (await readFile(join(root, 'calls.jsonl'), 'utf8')).trim().split('\n').map(JSON.parse);
      assert.equal(calls.length, 4);
      assert.ok(calls[3].argv.includes(`--parent-execution-config=${join(root, 'saved-parent.json')}`));
    }
  });
}
