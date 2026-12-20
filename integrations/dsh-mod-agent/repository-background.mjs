import {createHash} from 'node:crypto';
import {readFile, realpath} from 'node:fs/promises';
import {isAbsolute} from 'node:path';

const submitted = 'repoforge/job-submission';
const finished = 'repoforge/job-result';
const digest = text => createHash('sha256').update(text).digest('hex');
const terminal = new Set(['completed', 'failed', 'cancelled', 'timed_out', 'indeterminate']);

export function validateBackground(service) {
  if (!service) return;
  const url = new URL(service.url);
  if (Object.keys(service).sort().join() !== 'profileId,url' || url.protocol !== 'http:' ||
      url.hostname !== '127.0.0.1' || url.href !== url.origin + '/' ||
      !/^[A-Za-z0-9_-]{1,64}$/u.test(service.profileId)) throw new Error('INVALID_BACKGROUND_SERVICE');
}

export function repositoryBackground(ctx, config, conversationKey) {
  const service = config.backgroundService;
  const watches = new Map();
  const scope = service && digest(JSON.stringify([new URL(service.url).origin, service.profileId]));
  const records = session => session.ownEvents().filter(e => e.type === submitted || e.type === finished);
  const requests = session => records(session).filter(e => e.type === submitted && e.data.scope === scope &&
    e.data.conversation === conversationKey(session.id) && /^rf_[0-9a-f]{64}$/u.test(e.data.key));
  const resultFor = (session, key) => records(session).find(e => e.type === finished && e.data.key === key);

  async function http(path, options = {}) {
    const token = process.env.SERVICE_API_TOKEN;
    if (!token) throw new Error('BACKGROUND_SERVICE_TOKEN_REQUIRED');
    return fetch(new URL(path, service.url), {...options, headers: {authorization: 'Bearer ' + token,
      'content-type': 'application/json', ...options.headers}, redirect: 'error', signal: AbortSignal.timeout(10000)});
  }

  function stop(session) {
    const active = watches.get(session);
    if (active) clearTimeout(active.timer);
    watches.delete(session);
  }

  async function complete(session, request, text, kind) {
    if (resultFor(session, request.key)) return;
    session.append(finished, {key:request.key, conversation:request.conversation, text, kind});
    await ctx.sessions.flush(session);
  }

  async function poll(session, request, owner) {
    const response = await http('/v1/repository-job-requests/' + request.key);
    if (owner && watches.get(session) !== owner) return 'session_closed';
    if (response.status === 404) {
      if (Date.now() - request.created > config.runTimeoutMs + 30000) {
        await complete(session, request, '后台提交或保留结果未能核对。请先查服务作业记录再决定是否重试。', 'error');
      }
      return 'unconfirmed';
    }
    if (!response.ok) throw new Error('BACKGROUND_SERVICE_STATUS_' + response.status);
    const job = await response.json();
    if (job.kind !== 'agent' || job.conversation_id !== request.conversation || job.turn_id !== request.turn ||
        job.profile_sha256 !== request.profile || !/^[a-f0-9]{32}$/u.test(job.id)) throw new Error('BACKGROUND_RECEIPT_MISMATCH');
    if (!terminal.has(job.state)) return job.state;
    const value = job.result;
    const run = value?.product_result?.run_id;
    const lines = ['后台仓库任务 · ' + job.state, '作业 ' + job.id];
    if (job.state === 'completed') {
      if (value?.conversation_id !== request.conversation) throw new Error('BACKGROUND_RESULT_MISMATCH');
      lines.push('仓库任务结果 · ' + value.status);
      if (value.question) lines.push(value.question);
      if (typeof run === 'string' && /^dsh_[a-f0-9]{32}$/u.test(run)) lines.push('同会话审阅：/repo --review ' + run);
    } else {
      lines.push('服务记录 · ' + (job.error?.code ?? job.state));
      if (job.state === 'indeterminate') lines.push('执行效果未确认，保留原任务并核对记录。');
    }
    if (owner && watches.get(session) !== owner) return 'session_closed';
    await complete(session, request, lines.join('\n'),
      job.state === 'completed' && ['awaiting_delivery', 'awaiting_approval','explained','needs_clarification'].includes(value?.status) ? 'success' : 'error');
    return job.state;
  }

  function watch(session) {
    if (!service || watches.has(session) || !requests(session).some(e => !resultFor(session, e.data.key))) return;
    const owner = {};
    watches.set(session, owner);
    const check = async () => {
      if (watches.get(session) !== owner) return;
      try {
        for (const {data} of requests(session)) if (!resultFor(session, data.key)) await poll(session, data, owner);
      } catch { /* A lost service connection is retried as a read; submission is never replayed. */ }
      if (watches.get(session) !== owner) return;
      if (requests(session).every(e => resultFor(session, e.data.key))) return stop(session);
      owner.timer = setTimeout(check, 2000);
      owner.timer.unref?.();
    };
    owner.timer = setTimeout(check, 1000);
    owner.timer.unref?.();
  }
  if (service) {
    ctx.on('session/created', session => watch(session));
    ctx.on('session/disposed', session => stop(session));
    ctx.on('dispose', () => { for (const session of watches.keys()) stop(session); });
  }

  return async function handle(selector, agent, commandId) {
    if (!service) throw new Error('BACKGROUND_SERVICE_NOT_CONFIGURED');
    const session = agent?.session;
    if (!session?.id || session.id !== agent.id || typeof session.ownEvents !== 'function' || !isAbsolute(session.header?.cwd ?? '')) {
      throw new Error('BACKGROUND_SESSION_REQUIRED');
    }
    if (selector === '--jobs') {
      const lines = [];
      for (const {data} of requests(session)) {
        const status = resultFor(session, data.key) ? null : await poll(session, data);
        lines.push(resultFor(session, data.key)?.data.text ?? ('后台仓库任务 · ' + status));
      }
      watch(session);
      return {kind:'success', text: lines.join('\n\n') || '本会话没有登记的后台任务。'};
    }
    let description = /^--background[ \t]([\s\S]+)$/u.exec(selector)?.[1];
    const from = /^--from (dsh_[a-f0-9]{32}) -- ([\s\S]+)$/u.exec(description ?? '');
    if (description?.startsWith('--from') && !from) throw new Error('BACKGROUND_SOURCE_RUN_INVALID');
    if (from) description = from[2];
    if (!description?.trim() || description.includes('\0') || Buffer.byteLength(description, 'utf8') > 32768 ||
        !commandId || typeof commandId !== 'string') throw new Error('BACKGROUND_REPAIR_DESCRIPTION_REQUIRED');
    const template = await readFile(config.newTaskConfigPath ?? config.executionConfigPath);
    const argv = JSON.parse(template.toString('utf8').replace(/^\uFEFF/u,'')).arguments;
    const at = argv.indexOf('--target-project');
    if (at < 0 || await realpath(argv[at + 1]) !== await realpath(session.header.cwd)) throw new Error('BACKGROUND_REPOSITORY_MISMATCH');
    const conversation = conversationKey(session.id);
    const turn = 'command_' + digest(commandId);
    const key = 'rf_' + digest(JSON.stringify([conversation, turn]));
    const profile = digest(template);
    const request = {conversation, turn, key, profile, scope, created:Date.now(), textHash:digest(selector)};
    const existing = requests(session).find(e => e.data.key === key);
    if (existing) {
      if (existing.data.profile !== profile || existing.data.textHash !== request.textHash) throw new Error('BACKGROUND_SUBMISSION_CONFLICT');
      watch(session);
      return {kind:'success',text:'原后台请求已登记，可用 /repo --jobs 查看。'};
    }
    if (!process.env.SERVICE_API_TOKEN) throw new Error('BACKGROUND_SERVICE_TOKEN_REQUIRED');
    // 为什么要有它：先将任务身份刷入所属原生会话，服务回执丢失或宿主重启后仅按该身份查询，不能重复执行写操作。
    session.append(submitted, request);
    if (!(await ctx.sessions.flush(session))) throw new Error('BACKGROUND_SESSION_NOT_DURABLE');
    const body = {kind:'agent', payload:{profile_id:service.profileId,description,conversation_id:conversation,
      turn_id:turn,repository_repair_profile_sha256:profile,
      ...(from ? {repository_investigation_run_id:from[1]} : {})}, timeout_seconds:config.runTimeoutMs / 1000, max_attempts:1};
    try {
      const response = await http('/v1/jobs', {method:'POST', headers:{'Idempotency-Key':key}, body:JSON.stringify(body)});
      if ([400,401,403,409,422,429].includes(response.status)) {
        await complete(session, request, '服务拒绝本次提交 · HTTP ' + response.status, 'error');
        return {kind:'error', text:'服务拒绝本次提交 · HTTP ' + response.status};
      }
      if (!response.ok) throw new Error('BACKGROUND_SUBMISSION_UNCONFIRMED');
      const accepted = await response.json();
      if (!/^[a-f0-9]{32}$/u.test(accepted.job?.id)) throw new Error('BACKGROUND_SUBMISSION_UNCONFIRMED');
      return {kind:'success',text:'后台修复已提交 · ' + accepted.job.id + '\n结果将回到本会话；亦可用 /repo --jobs 查看。'};
    } finally { watch(session); }
  };
}
