import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import test from 'node:test';
import {receiptEnvelope} from '../repository-session-persistence/index.mjs';

test('old background receipts gain only the external event envelope in the read view', () => {
  const sha = data => createHash('sha256').update(data).digest('hex');
  const id = 'original', conversation = 'conversation_' + sha(id), turn = 'command_' + sha('cmd-x');
  const key = 'rf_' + sha(JSON.stringify([conversation,turn]));
  const request = {type:'repoforge/job-submission',seq:3,time:10,data:{
    conversation,turn,key,scope:'a'.repeat(64),profile:'b'.repeat(64),textHash:'c'.repeat(64),created:10}};
  const result = {type:'repoforge/job-result',seq:5,time:20,data:{conversation,key,kind:'error',text:'unknown outcome'}};
  for (const record of [request,result]) {
    const bytes=JSON.stringify(record), converted=receiptEnvelope(record,id);
    assert.deepEqual(converted,{...record,ignorable:true});
    assert.equal(JSON.stringify(record),bytes);
    assert.equal(receiptEnvelope(converted,id),converted);
    assert.throws(()=>receiptEnvelope(record,'other'),/INVALID/u);
    assert.throws(()=>receiptEnvelope({...record,data:{...record.data,authority:true}},id),/INVALID/u);
  }
  const future={type:'unknown/effect',data:{},seq:4,time:11};
  assert.equal(receiptEnvelope(future,id),future);
});
