const statusText = new Map([
  ['blocked', '任务已停止'], ['domain_blocked', '任务已停止'], ['platform_blocked', '执行环境阻塞'],
  ['partial', '任务部分完成'], ['suspended', '任务已暂停'],
  ['awaiting_approval', '候选改动等待审阅'], ['awaiting_delivery', '等待交付确认'],
]);

const stopText = new Map([
  ['TASK_AGENT_CORRECTION_NO_PROGRESS', '模型多次收到相同的纠正反馈，未能继续推进。'],
  ['TASK_AGENT_REPEATED_ZERO_MATCH_SEARCH', '同一源码检索连续没有匹配，调查已暂停。'],
  ['TASK_AGENT_MODEL_BUDGET_EXHAUSTED', '本次任务的模型调用额度已用完。'],
  ['TASK_AGENT_OBSERVATION_BUDGET_EXHAUSTED', '工具返回的数据已达到本次任务上限。'],
  ['TASK_AGENT_READ_BUDGET_EXHAUSTED', '本次任务的源码读取额度已用完。'],
]);

function reportLine(report) {
  const details = [report.name, report.artifact_ref.path];
  if (typeof report.format_matches === 'boolean') details.push(report.format_matches ? '格式匹配' : '格式不符');
  if (typeof report.measurement_present === 'boolean') details.push(report.measurement_present ? '含测量行' : '未找到测量行');
  return `- ${details.join(' · ')}`;
}

export function repairReviewLines(review, independent, history) {
  const lines = [];
  const summary = review.maintainer;
  if (summary?.schema === 'maintainer-candidate-review.v1') {
    if (summary.reported_problem) lines.push(`原始症状 · ${summary.reported_problem}`);
    lines.push(`变更意图 · ${summary.intent || '待补充'}`);
    lines.push(`根因 · ${history?.investigation?.answer ?? '尚无可关联到本基线的调查结论'}`);
    for (const stage of summary.stages ?? []) {
      if (stage.status === 'unverified_hypothesis') lines.push(`待验证猜测 · ${stage.statement} · ${stage.evidence_ref}`);
    }
    for (const source of history?.investigation?.evidence ?? []) lines.push(`调查依据 · ${source.path}:${source.line_window.start_line}`);
    for (const group of summary.groups) {
      lines.push(`关键差异 · ${group.label}（增删行 ${group.changed_lines}）`);
      for (const row of group.examples.slice(0, 2)) lines.push(`${row.side === 'before' ? '−' : '+'} ${row.path}:${row.line}  ${row.text}`);
    }
    lines.push(`涉及的文件 · ${summary.changed_paths.join('，')}`);
    for (const row of summary.possible_references.slice(0, 3)) lines.push(`可能关联的源码位置 · ${row.path}:${row.line}`);
    for (const note of summary.unverified) lines.push(`未单独验证 · ${note}`);
  }
  if (history?.status === 'observed') {
      const origin = history.origin === 'parent_repair_before' ? '父修复任务' : '之前的调查';
      lines.push(`改前复现（同一会话${origin} ${history.run_id}，已核对基线文件与复现配置）`);
    lines.push(history.operation, history.result);
    for (const report of history.reports ?? []) lines.push(reportLine(report));
  } else if (history?.status === 'unconfirmed') {
      lines.push(history.origin === 'parent_repair_before' ? '父修复任务的源码、复现配置或改前报告未能核对。' : '之前调查的源码、复现配置或报告未能核对。');
  }
  for (const [slot, label] of [['before', '改前复现'], ['after', '最终补丁复现']]) {
    const observed = review.reports[slot];
    lines.push(`${label} · ${observed.result ?? (observed.status === 'not_observed' ? '本次任务无复现记录' : '原件未确认')}`);
    for (const report of observed.reports ?? []) lines.push(reportLine(report));
  }
  lines.push(`当前候选的公开检查 · ${review.public_check_status}`);
  const evaluator = independent?.public_reproduction;
  if (evaluator?.status === 'observed' && evaluator.source_revision_ref === review.candidate_ref &&
      evaluator.run_id === review.run_id) {
    lines.push(`验收方在本次最终候选上复现 · ${evaluator.operation} · ${evaluator.result}`);
    for (const report of evaluator.reports ?? []) lines.push(reportLine(report));
    if (typeof evaluator.registered_report_checks_passed === 'boolean') {
      lines.push(evaluator.registered_report_checks_passed ? '已核对全部登记报告、格式和测量行。' : '登记报告、格式或测量行有缺失。');
    }
  } else if (evaluator) lines.push('验收方补跑的公开复现原件未能核对。');
  if (independent?.source) {
    lines.push(`已登记独立验收报告 · ${{passed: '通过', failed: '失败', unconfirmed: '未取得完整判定'}[independent.status]}`);
    if (Number.isInteger(independent.total)) lines.push(`独立测试通过 ${independent.passed}/${independent.total}`);
    lines.push(`独立验收原件 ${independent.source.path}`);
    if (independent.trx_ref) lines.push(`独立测试报告 ${independent.trx_ref.path}`);
  } else {
    lines.push(independent?.status === 'pending' ? '独立验收 · 等待已登记的报告' : '独立验收 · 此次任务回执尚无独立判定');
  }
  if (review.unified_diff) lines.push('', review.unified_diff);
  if (!review.historical_candidate) {
    for (const item of review.previous_candidates ?? []) {
      const parent = /^v2\/candidate\/([0-9a-f]{64})\.json$/u.exec(item.candidate_ref);
      if (parent) lines.push(`历史候选审阅：/repo --review ${review.run_id} ${parent[1]}`);
    }
  }
  lines.push(`完整差异原件 ${review.diff_ref.path}`);
  return lines;
}

export function repositoryOutcomeStatus(status) {
  // 为什么要有它：Graph 在任务分配前可能返回大写 BLOCKED，原生卡片仍须显示真实停止状态。
  return typeof status === 'string' && status.toLowerCase() === 'blocked' ? 'blocked' : status;
}

export function repositoryWorkLines(route) {
  const lines = [];
  const card = route?.issue_card;
  if (card?.schema === 'repository-issue-card.v1' && card.fields) {
    lines.push('工单卡 · 用户报告');
    for (const [name, label] of Object.entries({symptom:'现象', trigger:'触发条件', actual:'实际结果', expected:'预期结果'})) {
      lines.push(`${label} · ${card.fields[name]?.text ?? '未知'}`);
    }
    if (card.missing_information?.length) lines.push('待澄清 · ' + card.missing_information.join('；'));
    if (route.issue_card_ref?.path) lines.push('工单原文引用 · ' + route.issue_card_ref.path);
  }
  const ledger = route?.stage_ledger;
  if (ledger?.schema === 'repository-stage-ledger.v2' && Array.isArray(ledger.stages)) {
    lines.push('阶段记录 · ' + ledger.revision_ref);
    for (const row of ledger.stages) {
      if (row.status === 'unverified_hypothesis') lines.push('模型计划／待验证 · ' + row.statement);
      else if (row.stage === 'patch') lines.push(row.status === 'pending' ? '候选补丁 · 待生成' : '候选补丁 · 已保存');
      else if (row.stage === 'public_check') lines.push('公开检查 · ' + row.status);
      else if (row.stage === 'source_inspection') lines.push('已读源码 · ' + row.path);
      else if (row.stage === 'reproduction') lines.push(`${row.scope === 'baseline' ? '基线' : '当前候选'}复现 · ${Number.isInteger(row.report_count) ? row.report_count + ' 份报告' : row.status}`);
    }
  } else if (ledger?.status === 'unconfirmed') lines.push('阶段记录 · 原件未确认');
  return lines;
}

export function renderRepositoryOutcome(route) {
  const product = route?.product_result;
  const status = repositoryOutcomeStatus(route?.status);
  const title = statusText.get(status);
  const hasRun = typeof product?.run_id === 'string' && product.run_id.length > 0;
  const earlyStop = status === 'blocked' && typeof product?.reason === 'string' && product.reason.trim();
  if (!title || repositoryOutcomeStatus(product?.status) !== status || (!hasRun && !earlyStop)) return null;
  const outcome = product.task_agent_outcome;
  const goal = route.decision?.delivery_goal;
  const label = goal === 'explain' ? '仓库调查' : goal === 'repair' ? '仓库修复' : '仓库任务';
  const lines = [`${label} · ${title}`, ...repositoryWorkLines(route)];
  const observation = product.partial_reproduction;
  if (goal === 'explain' && observation?.feedback_delivered === true && observation.command_started === true) {
    lines.push(`已执行的复现 ${observation.operation}`, `实际结果 ${observation.result}`);
    for (const report of observation.reports ?? []) lines.push(`- ${report.name} · ${report.artifact_ref.path}`);
    lines.push(`复现源码版本 ${observation.source_revision_ref}`);
  }
  const blockers = Array.isArray(product.blockers) ? product.blockers : [];
  const reasons = new Set([outcome?.termination?.code, ...blockers.map(item => item?.code),
    product.reason, route.reason].filter(item => typeof item === 'string' && item.length));
  for (const reason of reasons) {
    if (stopText.has(reason)) lines.push(stopText.get(reason));
    lines.push(`停止原因 ${reason}`);
  }
  if (typeof outcome?.candidate_ref === 'string') lines.push(`候选改动 ${outcome.candidate_ref}`);
  if (typeof outcome?.check_ref === 'string') lines.push(`检查记录 ${outcome.check_ref}`);
  const review = product.repair_review;
  if (review?.schema === 'repository-repair-review.v1' && review.run_id === product.run_id
      && review.candidate_ref === outcome?.candidate_ref) lines.push(...repairReviewLines(review, undefined, route.historical_baseline));
  else if (typeof product.unified_diff === 'string' && product.unified_diff.trim()) lines.push('', product.unified_diff);
  if (outcome?.unknown_effects === true) lines.push('上次操作是否完成尚待核实。');
  if (product.canonical_source_unchanged === true) lines.push('已核对原仓库源码一致。');
  if (Number.isInteger(product.model_call_count)) lines.push(`任务模型调用计数 ${product.model_call_count}`);
  if (hasRun) lines.push(`任务 ${product.run_id}`);
  const evidence = product.outcome_summary_ref?.path ?? outcome?.execution_ref?.path ?? route.routing_record_path;
  if (typeof evidence === 'string') lines.push(`查看运行记录 ${evidence}`);
  return lines.join('\n');
}
