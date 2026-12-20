/** Adapt two RepoForge informational receipts to the official JSONL backend's external-event envelope. */
import {createHash} from 'node:crypto';
import {realpathSync} from 'node:fs';
import {createRequire} from 'node:module';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';

export const name = 'repoforge-session-persistence';
export const inject = ['sessions'];
const hash = input => createHash('sha256').update(input).digest('hex');
const digest = /^[a-f0-9]{64}$/u;

export function receiptEnvelope(event, sessionId) {
  if (!['repoforge/job-submission','repoforge/job-result'].includes(event.type)) return event;
  const data = event.data;
  let valid = data?.conversation === 'conversation_' + hash(sessionId) && /^rf_[0-9a-f]{64}$/u.test(data?.key);
  if (event.type === 'repoforge/job-submission') {
    valid &&= Object.keys(data).sort().join() === 'conversation,created,key,profile,scope,textHash,turn' &&
      /^command_[a-f0-9]{64}$/u.test(data.turn) && data.key === 'rf_' + hash(JSON.stringify([data.conversation,data.turn])) &&
      [data.profile,data.scope,data.textHash].every(value => digest.test(value)) && Number.isSafeInteger(data.created);
  } else {
    valid &&= Object.keys(data).sort().join() === 'conversation,key,kind,text' &&
      ['success','error'].includes(data.kind) && typeof data.text === 'string' && data.text.length <= 32768;
  }
  if (!valid) throw new Error('REPOFORGE_BACKGROUND_RECEIPT_INVALID');
  // 为什么要有它：这两种事件只索引/展示已登记服务作业，授权来自实际命令，效果由服务回执核实。未知业务事件仍由原生读取器拒绝。
  return event.ignorable === true ? event : {...event,ignorable:true};
}

export async function apply(ctx,{dshPackage,root}) {
  const require = createRequire(realpathSync(join(dshPackage,'package.json')));
  const location = require.resolve('@deepseek-ai/dsh-session-persistence-jsonl');
  const {JsonlSessionPersistence} = await import(pathToFileURL(location).href);
  class RepoForgeJsonlPersistence extends JsonlSessionPersistence {
    async loadStored(id, signal) {
      const prefix = await super.loadStored(id,signal);
      if (!prefix) return prefix;
      // Preserve archived bytes. Adapt only this session's owned receipt envelopes in the read view.
      prefix.events = prefix.events.map((e,i) => i >= prefix.inheritedEventCount ? receiptEnvelope(e,id) : e);
      return prefix;
    }
    async appendBatch(storage, events, isMaterialized) {
      return super.appendBatch(storage,events.map(e => receiptEnvelope(e,storage.meta.id)),isMaterialized);
    }
  }
  ctx.plugin(RepoForgeJsonlPersistence,{root});
}
