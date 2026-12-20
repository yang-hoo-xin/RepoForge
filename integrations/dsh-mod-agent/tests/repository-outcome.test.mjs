import assert from 'node:assert/strict';
import test from 'node:test';
import { renderRepositoryOutcome, repairReviewLines } from '../repository-outcome.mjs';

test('a stopped investigation shows the original reason and counts without claiming a check', () => {
  const code = 'TASK_AGENT_CORRECTION_NO_PROGRESS';
  const route = { status: 'blocked', decision: { delivery_goal: 'explain' }, product_result: {
    status: 'blocked', run_id: 'r7', blockers: [{ code }], model_call_count: 5,
    task_agent_outcome: { termination: { code }, candidate_ref: null, check_ref: null,
      execution_ref: { path: 'record/execution.json' } },
  } };
  const text = renderRepositoryOutcome(route);
  assert.match(text, /仓库调查 · 任务已停止/);
  assert.ok(text.includes('相同的纠正反馈') && text.includes('模型调用计数 5'));
  assert.equal(text.split(code).length, 2);
  assert.match(text, /记录 record\/execution.json/);
  assert.doesNotMatch(text, /源码一致|检查记录|候选改动/);
});

test('a candidate waiting for review retains its diff and existing check reference', () => {
  const route = { status: 'awaiting_approval', decision: { delivery_goal: 'repair' }, product_result: {
    status: 'awaiting_approval', run_id: 'r8', unified_diff: '-before\n+after',
    task_agent_outcome: { candidate_ref: 'version/p1', check_ref: 'checks/1' }, canonical_source_unchanged: true,
  } };
  const text = renderRepositoryOutcome(route);
  for (const field of ['等待审阅', 'version/p1', '检查记录 checks/1', '-before\n+after', '源码一致']) assert.ok(text.includes(field));
  assert.doesNotMatch(text, /验收通过|已经交付/);
});

test('same-conversation baseline is labelled separately from an unobserved local baseline', () => {
  const review = {public_check_status:'passed', diff_ref:{path:'change.json'},
    reports:{before:{status:'not_observed'},after:{status:'observed',result:'Generated 2 reports.'}}};
  const text = repairReviewLines(review, null, {status:'observed',run_id:'prior',operation:'Export',result:'Generated 1 report.',
    reports:[{name:'single.md',artifact_ref:{path:'prior/single.md'},format_matches:true,measurement_present:true}]}).join('\n');
  assert.match(text, /之前的调查 prior/u);
  assert.match(text, /格式匹配 · 含测量行/u);
  assert.match(text, /改前复现 · 本次任务无复现记录/u);
  assert.doesNotMatch(text, /独立测试通过/u);
});

test('a blocked investigation displays observed reports without presenting a causal answer', () => {
  const route = { status: 'blocked', decision: { delivery_goal: 'explain' }, product_result: {
    status: 'blocked', run_id: 'r9', partial_reproduction: { operation: 'Export', result: 'Generated 1 report.',
      command_started: true, feedback_delivered: true, source_revision_ref: 'baseline/ref',
      reports: [{ name: 'report.md', artifact_ref: { path: 'results/report.md' } }] },
  } };
  const text = renderRepositoryOutcome(route);
  for (const field of ['任务已停止', '实际结果 Generated 1 report.', 'report.md · results/report.md', 'baseline/ref']) {
    assert.ok(text.includes(field));
  }
  assert.doesNotMatch(text, /已交付|仓库解释|修复完成/);
});

test('revision terminal card identifies parent baseline and only the new candidate after', () => {
  const history = {origin:'parent_repair_before',status:'observed',run_id:'parent',operation:'Export',
    result:'One report from original checkout.',reports:[{name:'old.md',artifact_ref:{path:'parent/before/old.md'}}]};
  const route = {status:'awaiting_approval', decision:{delivery_goal:'repair'}, historical_baseline:history,
    product_result:{status:'awaiting_approval',run_id:'revision',task_agent_outcome:{candidate_ref:'r1'},
      repair_review:{schema:'repository-repair-review.v1',run_id:'revision',candidate_ref:'r1',
        diff_ref:{path:'r1.diff'},public_check_status:'passed',reports:{before:{status:'not_observed'},after:{status:'not_observed'}}}}};
  const text=renderRepositoryOutcome(route);
  assert.match(text,/父修复任务 parent/u);
  assert.match(text,/parent\/before\/old.md/u);
  assert.match(text,/最终补丁复现 · 本次任务无复现记录/u);
  const byEvaluator = {origin:'acceptance_public_reproduction',status:'observed',run_id:'revision',
    source_revision_ref:'r1',operation:'Export',result:'Two reports.',reports:[]};
  const card = route.product_result.repair_review;
  const separate = repairReviewLines(card,{status:'passed',public_reproduction:byEvaluator},history).join('\n');
  assert.match(separate,/验收方在本次最终候选上复现 · Export · Two reports/u);
  assert.match(separate,/最终补丁复现 · 本次任务无复现记录/u);
  const wrong = repairReviewLines(card,{status:'passed',public_reproduction:{...byEvaluator,source_revision_ref:'other'}},history).join('\n');
  assert.doesNotMatch(wrong,/Two reports/u);
});

test('unconfirmed results keep their existing representation', () => {
  assert.equal(renderRepositoryOutcome({ status: 'blocked' }), null);
  assert.equal(renderRepositoryOutcome({ status: 'explained', product_result: { status: 'explained', run_id: 'r7' } }), null);
  assert.equal(renderRepositoryOutcome({ status: 'blocked', product_result: { status: 'awaiting_approval', run_id: 'r7' } }), null);
});

test('a product blocked before allocating a task displays the original reason and no invented run', () => {
  const reason = 'OLLAMA_MODEL_CATALOG_UNAVAILABLE:ConnectError';
  const route = {status: 'BLOCKED', decision: {delivery_goal: 'explain'}, routing_record_path: 'routing/result.json',
    product_result: {status: 'BLOCKED', reason}};
  const original = structuredClone(route);
  const text = renderRepositoryOutcome(route);
  assert.match(text, /^仓库调查 · 任务已停止/u);
  assert.ok(text.includes(reason) && text.includes('查看运行记录 routing/result.json'));
  assert.doesNotMatch(text, /\bundefined\b|\{/u);
  assert.deepEqual(route, original);
});
