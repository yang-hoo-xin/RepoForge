import assert from 'node:assert/strict';
import test from 'node:test';
import { renderRepositoryOutcome } from '../repository-outcome.mjs';

test('a completed repository command distinguishes its user report, speculative plan and public check', () => {
  const text = renderRepositoryOutcome({
    status: 'blocked', decision: {delivery_goal:'repair'}, product_result: {status:'blocked', run_id:'r'},
    issue_card: {schema:'repository-issue-card.v1', fields:{symptom:{text:'只出现一份报告'}}},
    stage_ledger: {schema:'repository-stage-ledger.v2', revision_ref:'candidate-2', stages:[
      {stage:'investigation',status:'unverified_hypothesis',statement:'可能由缓存造成'},
      {stage:'public_check',status:'behavior_failed'}]},
  });
  assert.match(text, /现象 · 只出现一份报告/);
  assert.match(text, /预期结果 · 未知/);
  assert.match(text, /模型计划／待验证 · 可能由缓存造成/);
  assert.match(text, /公开检查 · behavior_failed/);
});
