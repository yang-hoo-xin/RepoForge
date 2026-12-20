import { realpathSync } from 'node:fs';
import { createRequire } from 'node:module';
import { isAbsolute, join } from 'node:path';
import { pathToFileURL } from 'node:url';

export const name = 'repoforge-backend-provider';
export const inject = ['llm'];
export const provider = 'repoforge-backend';

export async function apply(ctx, { dshPackage, model }) {
  if (typeof dshPackage !== 'string' || !isAbsolute(dshPackage)) throw new Error('INVALID_DSH_PACKAGE');
  if (typeof model !== 'string' || !model.trim() || /[\r\n\0]/u.test(model)) throw new Error('INVALID_BACKEND_MODEL');
  const resolveDSH = createRequire(realpathSync(join(dshPackage, 'package.json')));
  const modelPlugin = resolveDSH.resolve('@deepseek-ai/dsh-agent-default-model');
  const llm = createRequire(modelPlugin).resolve('@deepseek-ai/dsh-llm');
  const { LlmAdapter } = await import(pathToFileURL(llm).href);

  // 为什么要有它：官方会话需要可选模型才能接收消息；实际调用由 RepoForge 后端持有权限、预算和回执。
  class RepositoryBackendProvider extends LlmAdapter {
    async listModels(selectedProvider) {
      return [{ provider: selectedProvider, id: model, name: model, inputModalities: ['text'] }];
    }

    async *stream() {
      throw new Error('RepoForge model execution belongs to the configured repository backend.');
    }
  }
  ctx.llm.registerAdapter([provider], new RepositoryBackendProvider());
}
