import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readFile, realpath, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { apply, validateConfig } from '../index.mjs';
import { apply as applyProvider } from '../repository-backend-provider/index.mjs';

const path = process.platform === 'win32' ? 'C:/repoforge-launcher-test' : '/tmp/repoforge-launcher-test';
const configuration = { pythonExecutable: `${path}/python`, repositoryRoot: path,
  executionConfigPath: `${path}/execution.json`, repositoryOnly: true, ordinaryMessages: true };

async function createTestPackage(root) {
  // 为什么要有它：显式包可以优先于可编辑安装，保证取消、审阅和续接均运行本用例的脚本。
  await mkdir(join(root, 'scripts'));
  await writeFile(join(root, 'scripts', '__init__.py'), '');
}

test('repository only registers /repo and the ordinary-message hook without legacy task metadata', () => {
  const commands = [], hooks = [];
  apply({ commands: { register: value => commands.push(value), execute() {} },
    on: (name, handler) => hooks.push([name, handler]) }, configuration);
  assert.deepEqual(commands.map(command => command.name).sort(), ['repo', 'repo-cancel']);
  assert.deepEqual(hooks.map(([name]) => name), ['agent/pre-step']);
});

test('repository only requires a selected execution config and leaves legacy validation in place', () => {
  assert.throws(() => validateConfig({ ...configuration, repositoryOnly: 'yes' }), /INVALID_REPOSITORY_ONLY/u);
  assert.throws(() => validateConfig({ ...configuration, executionConfigPath: undefined }), /REPOSITORY_EXECUTION_NOT_CONFIGURED/u);
  assert.throws(() => validateConfig({ ...configuration, repositoryOnly: false }), /INVALID_artifactStoreRoot/u);
});

test('cancel stops only the active backend that belongs to the same chat', {skip:!process.env.MOD_AGENT_PYTHON}, async () => {
  const root = await mkdtemp(join(tmpdir(), 'repoforge-cancel-'));
  await createTestPackage(root);
  await writeFile(join(root, 'scripts', 'dsh_run_request.py'), "import time\nfrom pathlib import Path\nPath('started').touch()\ntime.sleep(15)\n");
  const commands = new Map();
  apply({commands:{register:c=>commands.set(c.name,c),execute(){}},on(){}}, {...configuration,repositoryRoot:root,
    executionConfigPath:join(root,'exec.json'),pythonExecutable:process.env.MOD_AGENT_PYTHON});
  const actor = {id:'same',session:{header:{cwd:root}}};
  const current = commands.get('repo').handler({rawInput:' --explain check this source', commandId:'one',
    agent:actor,signal:new AbortController().signal});
  for (let i=0;i<100;i++) {
    try { await readFile(join(root,'started')); break; } catch { await new Promise(r=>setTimeout(r,25)); }
  }
  await readFile(join(root,'started'));
  const cancel = agent => commands.get('repo-cancel').handler({agent,rawInput:''});
  assert.match((await cancel({id:'other'})).text,/没有/u);
  const stopped = await cancel(actor);
  assert.match(stopped.text,/停止/u);
  assert.equal((await current).kind,'error');
  assert.match((await cancel(actor)).text,/没有/u);
});

test('review reads only the current conversation and the host-pinned external result', {skip: !process.env.MOD_AGENT_PYTHON}, async () => {
  const root = await mkdtemp(join(tmpdir(), 'repoforge-review-'));
  const selected = join(await realpath(root), 'selected.json');
  await createTestPackage(root);
  await writeFile(join(root, 'scripts/dsh_run_request.py'), `import json,sys
from pathlib import Path
assert "--route-request" in sys.argv
print(json.dumps({"status":"awaiting_delivery","execution_config_path":str(Path("selected.json").resolve()),
    "product_result":{"run_id":"r1","status":"awaiting_delivery"}}))`);
  await writeFile(join(root, 'scripts/dsh_repository_review.py'), `import json,sys,time
from pathlib import Path
time.sleep(0.15)
Path("review-args.json").write_text(json.dumps(sys.argv[1:]))
if any(a.startswith('--template=') for a in sys.argv):
    run=next((a.split('=',1)[1] for a in sys.argv if a.startswith('--run-id=')),None)
    if run:
        chat=next(a.split('=',1)[1] for a in sys.argv if a.startswith('--conversation-id='))
        print(json.dumps({"read_only":True,"conversation_id":chat,"route_id":"route_"+"2"*32,
            "review":{"run_id":run,"candidate_ref":"v2/candidate/"+"a"*64+".json","diff_ref":{"path":"all.diff","sha256":"b"*64},"reports":{
            "before":{"status":"not_observed"},"after":{"status":"not_observed"}},"public_check_status":"passed"},
            "independent":{"status":"not_registered"}}))
        sys.exit(0)
print(json.dumps({"read_only":True,"review":{"run_id":"r1","candidate_ref":"version/r1","diff_ref":{"path":"all.diff"},
    "unified_diff":"-a\\n+b","public_check_status":"passed","reports":{"before":{"status":"not_observed"},"after":{"status":"not_observed"}}},
    "independent":{"status":"passed","passed":2,"total":2,"source":{"path":"report.json"}}}))`);
  const reg = {path:join(root,'registered.json'), sha256:'a'.repeat(64)};
  const commands = new Map();
  apply({commands:{register:c=>commands.set(c.name,c), execute(){}},on(){}}, {...configuration, repositoryRoot:root,
    pythonExecutable:process.env.MOD_AGENT_PYTHON, timeoutMs:50, runTimeoutMs:5000, independentReviewRegistration:reg});
  const agent = {id:'a', session:{header:{cwd:root}}}, signal = new AbortController().signal;
  const submit = (actor, rawInput) => commands.get('repo').handler({rawInput,commandId:'cmd1',agent:actor,signal});
  await submit(agent, ' --repair fix the bug');
  assert.equal((await submit(agent, ' --review other-run')).kind, 'error');
  const result = await submit(agent, ' --review');
  assert.equal(result.kind, 'success');
  assert.match(result.text, /独立测试通过 2\/2/u);
  const args = JSON.parse(await readFile(join(root, 'review-args.json')));
  for (const bound of [`--workspace=${root}`, `--registration-path=${reg.path}`, `--registration-sha256=${reg.sha256}`,
    '--run-id=r1', `--execution-config=${selected}`]) assert.ok(args.includes(bound), JSON.stringify({bound, args}));
  assert.equal((await submit({...agent,id:'another'}, ' --review')).kind, 'error');
  const old='dsh_'+'3'.repeat(32);
  const reopened=await submit({...agent},` --review ${old}`);
  assert.equal(reopened.kind,'success');
  assert.match(reopened.text,/记录审阅意见/u);
  const reviewer = {...agent};
  const decision = ` --decision ${old} ${'a'.repeat(64)} revise -- 请核对原有告警；已补查公开日志`;
  assert.equal((await submit(reviewer, decision)).kind, 'error');
  assert.equal((await submit(reviewer, ` --review ${old}`)).kind, 'success');
  const record = await submit(reviewer, decision);
  assert.equal(record.kind, 'success');
  const fields = JSON.parse(record.text.split('\n')[1]);
  assert.equal(fields.decision, 'revise');
  assert.equal(fields.diff_sha256, 'b'.repeat(64));
  assert.equal(fields.active_review_seconds, null);
  assert.equal((await submit(reviewer, decision.replace('a'.repeat(64), 'c'.repeat(64)))).kind, 'error');
  const resumedArgs=JSON.parse(await readFile(join(root,'review-args.json')));
  assert.ok(resumedArgs.some(a=>a.startsWith('--template=')) && resumedArgs.includes(`--run-id=${old}`));
  agent.id = 'another';
  assert.equal((await submit(agent, ' --review')).kind,'error');
});

test('ordinary restart preserves the caller turn and manual /repo is still distinct',
  { skip: !process.env.MOD_AGENT_PYTHON }, async () => {
    const root = await mkdtemp(join(tmpdir(), 'repoforge-only-'));
    await createTestPackage(root);
    await writeFile(join(root, 'scripts/dsh_run_request.py'), `import json,sys
from pathlib import Path
with Path('calls.jsonl').open('a', encoding='utf-8') as f:
    f.write(json.dumps({'args':sys.argv[1:], 'body':sys.stdin.read()})+'\\n')
print(json.dumps({'status':'needs_clarification','question':'Choose the next action.'}))
`);
    const config = { ...configuration, repositoryRoot: root, pythonExecutable: process.env.MOD_AGENT_PYTHON,
      executionConfigPath: join(root, 'execution.json'), revisionExecutionConfig: {path:join(root,'revision.json'),sha256:'a'.repeat(64)} };
    function open() {
      const commands = new Map(), hooks = new Map();
      apply({ commands: { register: value => commands.set(value.name, value),
        execute: (agent, line, _images, signal) => commands.get('repo').handler({ agent, rawInput: line.slice('/repo'.length), signal }) },
      on: (name, handler) => hooks.set(name, handler) }, config);
      return { command: commands.get('repo'), beforeStep: hooks.get('agent/pre-step') };
    }
    const message = {role: 'user', source: {kind: 'user', rpcId: 'same-message'}, content: [{type: 'text', text: 'Check this repository.'}]};
    for (const session of [open(), open()]) {
      const agent = {id: 'persistent-dsh-session', session: {header: {cwd: root}}};
      const signal = new AbortController().signal;
      assert.deepEqual(await session.beforeStep({agent, signal, messages: [message]}), {kind: 'reject'});
    }
    const manual = open();
    const signal = new AbortController().signal;
    assert.deepEqual(await manual.command.handler({rawInput: 'Inspect runtime settings.',
      agent: {id: 'missing-workspace'}, signal}), {kind: 'error', text: 'REPOSITORY_WORKSPACE_REQUIRED'});
    await manual.command.handler({rawInput: 'Inspect runtime settings.',
      agent: {id: 'persistent-dsh-session', session: {header: {cwd: root}}}, signal});
    const explicit = open();
    const input = {rawInput: ' --explain  Preserve this text.\nKeep its newline.', commandId: 'native-command-1',
      agent: {id: 'new-explicit-session', session: {header: {cwd: root}}}, signal};
    await explicit.command.handler(input);
    await open().command.handler(input);
    const ordinaryFlag = {role: 'user', source: {kind: 'user', rpcId: 'flag-in-ordinary-body'},
      content: [{type: 'text', text: '--explain Treat this as a message.'}]};
    await open().beforeStep({agent: input.agent, signal, messages: [ordinaryFlag]});
    const parent = 'dsh_' + '1'.repeat(32);
    const revise = {...input, commandId:'native-revision', rawInput:` --revise ${parent} -- Revise the public failure.`};
    await open().command.handler(revise);
    await open().command.handler(revise);
    const [first, replay, command, goal, repeatedGoal, plainGoal, revision, repeatedRevision] = (await readFile(join(root, 'calls.jsonl'), 'utf8')).trim().split('\n').map(JSON.parse);
    assert.equal(first.body, message.content[0].text);
    assert.deepEqual(replay, first);
    assert.ok(first.args.includes('--ordinary-message') && first.args.includes(`--ordinary-workspace=${root}`));
    assert.ok(first.args.some(value => value.startsWith('--routing-turn-id=prompt_')));
    assert.equal(command.body, 'Inspect runtime settings.');
    assert.ok(!command.args.includes('--ordinary-message'));
    assert.ok(command.args.includes(`--repository-workspace=${root}`));
    assert.equal(goal.body, ' Preserve this text.\nKeep its newline.');
    assert.ok(goal.args.includes('--explicit-repository-goal=explain'));
    assert.ok(goal.args.includes(`--repository-workspace=${root}`));
    assert.deepEqual(repeatedGoal, goal);
    assert.equal(plainGoal.body, ordinaryFlag.content[0].text);
    assert.ok(plainGoal.args.includes('--ordinary-message'));
    assert.ok(!plainGoal.args.some(value => value.startsWith('--explicit-repository-goal=')));
    assert.deepEqual(revision, repeatedRevision);
    assert.equal(revision.body, 'Revise the public failure.');
    assert.ok(revision.args.includes(`--execution-config=${config.revisionExecutionConfig.path}`));
    assert.ok(revision.args.includes(`--revise-run-id=${parent}`) && revision.args.includes('--explicit-repository-goal=repair'));
    assert.ok(revision.args.includes(`--revision-template-sha256=${config.revisionExecutionConfig.sha256}`));
  });

test('official adapter advertises the selected backend model while rejecting stock generation',
  { skip: !process.env.REPOFORGE_DSH_PACKAGE }, async () => {
    const registrations = [];
    await applyProvider({llm: {registerAdapter: (names, adapter) => registrations.push([names, adapter])}},
      {dshPackage: process.env.REPOFORGE_DSH_PACKAGE, model: 'actual-local-model:demo'});
    const [[names, adapter]] = registrations;
    assert.deepEqual(names, ['repoforge-backend']);
    assert.deepEqual(await adapter.listModels(names[0]), [{provider: names[0], id: 'actual-local-model:demo',
      name: 'actual-local-model:demo', inputModalities: ['text']}]);
    await assert.rejects(adapter.stream().next(), /configured repository backend/u);
  });
