/* DSH 0.1.2-rc.1 client module. Only original command records drive activity. */
window.__ModuleLoader__.load({
  id: '@local/dsh-repoforge-agent',
  factory: () => {
    const target = 'controlled-mod-command-activity';
    const names = new Set(['mod-resume', 'mod-continue', 'mod-observe', 'mod-new', 'mod-tasks', 'mod-deployment', 'mod-deploy', 'mod-runs', 'mod-status', 'mod-submit', 'mod-review', 'mod-approve', 'mod-reject', 'mod-run', 'mod-delivery', 'mod-deliver', 'mod-decline', 'mod-investigate', 'mod-remember', 'mod-memory']);

    // 为什么要有它：新命令与历史 /mod 事件都要在原会话中显示各自保存的结果。
    names.add('repo');
    names.add('repo-cancel');
    names.add('mod');

    function createView() {
      const results = new Map();
      const snapshot = () => [...results.values()].some(Boolean);
      return {
        empty: false,
        replace({ nodes }) {
          results.clear();
          for (const node of nodes) results.set(node.key, node.data.hasResult === true);
          return snapshot();
        },
        apply({ upserts }) {
          for (const node of upserts) results.set(node.key, node.data.hasResult === true);
          return snapshot();
        },
      };
    }

    function apply(ctx) {
      ctx.uiConversation.views.register({ target, create: createView, isActive: value => value === true });
      ctx.uiConversation.events.register({
        kind: target, target,
        match(event) {
          if (event.type === 'repoforge/job-result') return {id:event.data.key,role:'start'};
          if (event.type === 'command/run' && names.has(event.data.name)) {
            return { id: String(event.data.commandId), role: 'start' };
          }
          if (event.type === 'command/done') return { id: String(event.data.commandId), role: 'update' };
          return null;
        },
        start(_context, match) {
          return { name: match.event.data.name, hasResult: match.event.type === 'repoforge/job-result' };
        },
        update(context, match) {
          const result = match.event.data;
          return { ...context.state, hasResult: names.has(context.state.name)
            && (result.kind === 'success' || result.kind === 'error')
            && typeof result.text === 'string' && result.text.trim().length > 0 };
        },
        buildViewNode(context) {
          if (!context.start || !context.state) return null;
          return { key: context.key, kind: target, id: context.id, target,
            data: { hasResult: context.state.hasResult === true } };
        },
      });
      // 为什么要有它：后台通知使用宿主事件呈现于原会话，重开仍可重建，无需伪造用户命令或模型消息。
      ctx.uiConversation.events.register({
        kind: 'repoforge-job-result', target:'chat',
        match(event) { return event.type === 'repoforge/job-result' ? {id:event.data.key,role:'start'} : null; },
        start(_context, match) { return match.event; },
        buildViewNode(context) {
          const event = context.state;
          if (!event) return null;
          return {key:context.key, id:context.id, kind:'command', target:'chat', anchorSeq:event.seq,
            location:context.start?.location ?? {kind:'unresolved'}, visibility:'visible',
            data:{kind:'command', seq:event.seq, time:event.time, commandId:event.data.key, name:'repo',
              args:'后台结果', outcome:{kind:event.data.kind, text:event.data.text}}};
        },
      });
      // The official chat renderer owns both expandable command output and background result cards.
      ctx.uiSession.provide({ hooks: [], resolve(binding) {
        ctx.uiConversation.binding(binding).activate(target);
        return {};
      } });
    }

    return { apply, inject: ['uiConversation', 'uiSession'], createView, target };
  },
});
