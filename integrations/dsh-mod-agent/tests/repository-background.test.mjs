import test from 'node:test';
import assert from 'node:assert/strict';
import {createServer} from 'node:http';
import {mkdtemp, readFile, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {createHash} from 'node:crypto';
import {apply} from '../index.mjs';

test('a background repair is submitted once, observed after reopening, and never adopted by another chat',async t=>{
  const root=await mkdtemp(join(tmpdir(),'rf-background-'));
  const template=join(root,'execution.json');
  await writeFile(template,JSON.stringify({arguments:['--target-project',root]}));
  const posted=[],lookups=[];
  let state='queued';
  const server=createServer(async(req,res)=>{
    assert.equal(req.headers.authorization,'Bearer fixture-credential');
    const key=req.method==='POST' ? req.headers['idempotency-key'] : req.url.split('/').at(-1);
    const job={id:'a'.repeat(32),kind:'agent',state};
    if(req.method==='POST'){
      const chunks=[]; for await(const chunk of req)chunks.push(chunk);
      const input=JSON.parse(Buffer.concat(chunks)); posted.push({key,input});
      res.writeHead(202);res.end(JSON.stringify({job}));return;
    }
    lookups.push(key);
    assert.equal(key,posted[0].key);
    const args=posted[0].input.payload;
    res.end(JSON.stringify({...job,conversation_id:args.conversation_id,turn_id:args.turn_id,
      profile_sha256:args.repository_repair_profile_sha256, result:state==='completed' ?
        {conversation_id:args.conversation_id,status:'awaiting_delivery',product_result:{run_id:'dsh_'+'b'.repeat(32)}} : null}));
  });
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  t.after(()=>server.close());
  const original=process.env.SERVICE_API_TOKEN;
  process.env.SERVICE_API_TOKEN='fixture-credential';
  t.after(()=>{if(original===undefined)delete process.env.SERVICE_API_TOKEN;else process.env.SERVICE_API_TOKEN=original;});

  const open=async(id,restore=false)=>{
    const listeners=new Map(),commands=new Map(),journal=join(root,id+'.json');
    const events=restore ? JSON.parse(await readFile(journal,'utf8')) : [];
    const session={id, header:{cwd:root}, ownEvents:()=>events, append:(type,data)=>events.push({type,data,seq:events.length})};
    apply({on:(name,fn)=>listeners.set(name,fn),commands:{register:c=>commands.set(c.name,c),execute(){}},
      sessions:{flush:async()=>{await writeFile(journal,JSON.stringify(events));return true;}}},
      {repositoryOnly:true, pythonExecutable:process.execPath,repositoryRoot:root,executionConfigPath:template,
        backgroundService:{url:'http://127.0.0.1:'+server.address().port,profileId:'fixture'}});
    listeners.get('session/created')(session);
    const input=(text,commandId='test-command')=>commands.get('repo').handler({rawInput:' '+text,commandId,
      signal:new AbortController().signal,agent:{id,session}});
    return {events,input,close:()=>listeners.get('session/disposed')(session),session};
  };
  const first=await open('original');
  assert.match((await first.input('--background fix the expected output')).text,/已提交/u);
  assert.match((await first.input('--background fix the expected output')).text,/原后台请求/u);
  assert.equal((await first.input('--background another request')).kind,'error');
  assert.equal((await first.input('--jobs')).kind,'success');
  assert.equal(posted.length,1);
  first.close();
  const other=await open('unrelated');
  assert.match((await other.input('--jobs')).text,/没有/u);
  const n=lookups.length;
  other.session.header.cwd=join(root,'wrong');
  assert.equal((await other.input('--background fix the expected output')).kind,'error');
  assert.equal(lookups.length,n);
  state='completed';
  const reopened=await open('original',true);
  for(let i=0;i<80&&!reopened.events.some(e=>e.type==='repoforge/job-result');i++)
    await new Promise(resolve=>setTimeout(resolve,50));
  const terminal=reopened.events.filter(e=>e.type==='repoforge/job-result');
  assert.equal(terminal.length,1);
  assert.match(terminal[0].data.text,/awaiting_delivery[\s\S]*--review dsh_b/u);
  assert.equal(terminal[0].data.kind,'success');
  assert.equal(posted.length,1);
  assert.equal((await reopened.input('--jobs')).text,terminal[0].data.text);
  assert.equal(other.events.length,0);
  reopened.close();other.close();
});

test('ordinary next-day request binds the actually displayed failed candidate after restart',
  {skip: !process.env.MOD_AGENT_PYTHON},async()=>{
    const root=await mkdtemp(join(tmpdir(),'rf-resumed-'));
    const {mkdir}=await import('node:fs/promises');
    await mkdir(join(root,'scripts'));
    // 为什么要有它：让本次会话使用隔离的测试包，避免导入开发环境中已安装的 RepoForge。
    await writeFile(join(root, 'scripts', '__init__.py'), '');
    const run='dsh_'+'a'.repeat(32),candidate='v2/candidate/'+'b'.repeat(64)+'.json';
    const chat='restored';
    const identity=id=>'conversation_'+createHash('sha256').update(id).digest('hex');
    const src={kind:'user'};
    const events=[{type:'command/run',data:{name:'repo',commandId:'old-reviewed',args:' --review',source:src}},
      {type:'command/done',data:{commandId:'old-reviewed',kind:'error',text:'补丁审阅 · '+run+'\n候选版本 '+candidate+'\n公开检查失败'}}];
    await writeFile(join(root,'scripts','dsh_repository_review.py'),`import json,sys
from pathlib import Path
assert "--conversation-id=${identity(chat)}" in sys.argv and "--run-id=${run}" in sys.argv
print(json.dumps({"read_only":True,"conversation_id":"${identity(chat)}","review":{"run_id":"${run}",
   "candidate_ref":"${candidate}","diff_ref":{"sha256":"${'f'.repeat(64)}"},
   "public_check_status":Path("status").read_text()}}))`);
    await writeFile(join(root,'scripts','dsh_run_request.py'),`import json,sys,os
from pathlib import Path
assert not {"SERVICE_API_TOKEN","SERVICE_REDIS_URL","SERVICE_CHILD_REDIS_URL","REDISCLI_AUTH"}.intersection(k.upper() for k in os.environ)
assert "--revise-run-id=${run}" in sys.argv and "--ordinary-message" not in sys.argv
with Path("actions").open("a",encoding="utf-8") as f:f.write(json.dumps([sys.argv,sys.stdin.read()])+"\\n")
print(json.dumps({"status":"blocked","reason":"controlled result"}))`);
    async function reopen(id, journal, rpc) {
      const listeners=new Map(),commands=new Map();let shown;
      const signal=new AbortController().signal;
      const agent={id,session:{id,header:{cwd:root},ownEvents:()=>journal}};
      apply({on:(e,fn)=>listeners.set(e,fn),commands:{register:c=>commands.set(c.name,c),
          execute:async(a,line)=>{shown=await commands.get('repo').handler({rawInput:line.slice(5),agent:a,signal,commandId:'cmd-'+rpc});}}},
        {repositoryOnly:true,ordinaryMessages:true,repositoryRoot:root,executionConfigPath:join(root,'execution.json'),
          pythonExecutable:process.env.MOD_AGENT_PYTHON});
      await listeners.get('agent/pre-step')({agent,signal,messages:[{role:'user',source:{kind:'user',rpcId:rpc},
        content:[{type:'text',text:'接着改这一版'}]}]});
      return shown;
    }
    const keys=['SERVICE_API_TOKEN','SERVICE_REDIS_URL','SERVICE_CHILD_REDIS_URL','REDISCLI_AUTH'];
    const saved=Object.fromEntries(keys.map(k=>[k,process.env[k]]));
    for (const key of keys) process.env[key]='only-the-host-should-see-this';
    try {
    await writeFile(join(root,'status'),'behavior_failed');
    assert.match((await reopen(chat,[], 'missing')).text,/先在这个会话/u);
    assert.match((await reopen('unrelated',events,'other')).text,/未能核实/u);
    const decided=[...events,{type:'command/done',data:{kind:'success',commandId:'decision',text:
      '维护者审阅决定（仅记录）\n'+JSON.stringify({schema:'repository-maintainer-decision.v1',command_id:'decision',
        run_id:run,candidate_ref:candidate,diff_sha256:'f'.repeat(64),conversation_id:identity(chat),decision:'defer'})}}];
    assert.match((await reopen(chat,decided,'deferred')).text,/defer/u);
    assert.equal((await reopen(chat,events,'continue')).kind,'error'); // stub's actual blocked result
    await writeFile(join(root,'status'),'passed');
    assert.match((await reopen(chat,events,'done')).text,/passed/u);
    const log=(await readFile(join(root,'actions'),'utf8')).trim().split('\n');
    assert.equal(log.length,1);
    const [argv,message]=JSON.parse(log[0]);
    assert.equal(message,'接着改这一版');
    assert.ok(argv.some(a=>a.startsWith('--routing-turn-id=prompt_')));
    } finally {for(const key of keys) {if(saved[key]===undefined)delete process.env[key];else process.env[key]=saved[key];}}
  });
