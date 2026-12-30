"""Experimental autonomous Tasklets loop, with a durable outbox and trusted runner.

The runner is a separately configured executable controlled by the campaign owner;
model-generated shell commands are never executed. See README for its contract.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import subprocess
import time
import uuid
from pathlib import Path

from .contract import TASKS
from .controller import run_campaign
from .store import Store


class AutoError(RuntimeError):
    pass


def _decision(text):
    """Parse the model's decision, tolerating the wrappers a chat model adds.

    The prompt asks for a bare JSON object, but models return it inside a ```json fence or
    with a sentence either side often enough that requiring a bare object makes the loop
    fail for a formatting reason. Try the bare object first, then the fenced form, then the
    outermost braces; the caller turns any remaining failure into an error that quotes the
    text, so a genuinely unusable reply is still visible.
    """
    candidates=[text.strip()]
    stripped=text.strip()
    if stripped.startswith('```'):
        body=stripped[3:]
        if body[:4].lower()=='json': body=body[4:]
        candidates.append(body.rsplit('```',1)[0].strip())
    first,last=text.find('{'),text.rfind('}')
    if first!=-1 and last>first: candidates.append(text[first:last+1])
    for candidate in candidates:
        try: return json.loads(candidate)
        except json.JSONDecodeError: continue
    raise json.JSONDecodeError('no JSON object in the model reply', text, 0)


# A reasoning Pi call can run to ten minutes by itself; 600s killed a real round mid-write.
PI_TIMEOUT = 1800


def command(argv, cwd, stdin=None, timeout=600):
    try:
        proc = subprocess.run(argv, cwd=cwd, input=stdin, text=True, capture_output=True, timeout=timeout, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise AutoError(f'{argv[0]} failed: {exc}') from exc
    if argv[0] == 'pi' and '--mode' in argv:
        try:
            events=[json.loads(line) for line in proc.stdout.split('\n') if line.strip()]
            messages=[e['message'] for e in events if e.get('type')=='message_end' and e.get('message',{}).get('role')=='assistant']
            if not messages: raise ValueError('no completed assistant messages')
            usage={'input':0,'output':0,'cache_read':0,'cache_write':0,'cost_usd':0.0}
            available=True
            for msg in messages:
                u=msg.get('usage')
                if not isinstance(u,dict) or not isinstance(u.get('cost'),dict) or not isinstance(u['cost'].get('total'),(int,float)):
                    available=False; continue
                for src,dst in [('input','input'),('output','output'),('cacheRead','cache_read'),('cacheWrite','cache_write')]:
                    usage[dst]+=u.get(src,0)
                usage['cost_usd']+=u['cost']['total']
            text=''.join(x.get('text','') for x in messages[-1].get('content',[]) if x.get('type')=='text')
            return {'decision':_decision(text),'usage':usage if available else None}
        except (ValueError,TypeError,KeyError,json.JSONDecodeError) as exc:
            # The raw text is the only way to tell a refused request from a model that
            # wrapped the JSON in a fence, so carry it into the error.
            seen=locals().get('text','')
            raise AutoError(f'Pi JSON event stream did not contain a valid decision: {str(exc)}; text={seen[:400]!r}') from exc
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        try: return json.loads(proc.stdout.splitlines()[0])
        except (json.JSONDecodeError, IndexError) as exc: raise AutoError(f'{argv[0]} returned invalid JSON') from exc


def validate_auto(c):
    a = c.get('autonomous') or {}
    for key in ('model', 'root_node_id', 'source_repo', 'workspace', 'runner_argv', 'baseline_commit', 'config_path', 'allowed_paths', 'seeds', 'max_parameters','max_param_delta','positive_control_node_id'):
        if key not in a or a[key] is None or a[key] == '' or a[key] == []: raise AutoError(f'autonomous.{key} is required')
    if a.get('dataset_splits_verified') is not True: raise AutoError('verify independent dataset splits before starting')
    if a.get('positive_control_verified') is not True: raise AutoError('verify positive control before starting')
    if a['baseline_commit'] != c['baseline_commit']: raise AutoError('campaign and autonomous baseline commits must match')
    if not isinstance(a['allowed_paths'],list) or not all(isinstance(x,str) and x and not x.startswith('/') and '..' not in Path(x).parts for x in a['allowed_paths']):
        raise AutoError('allowed_paths must contain relative paths')
    if any(x.split('/')[0] in ('research','tools','tasklets','.git') for x in a['allowed_paths']):
        raise AutoError('allowed_paths cannot include the evaluator, controller, task data or git metadata')
    # The published result has to carry a status. Without one it is evidence with no standing,
    # which is how the first four rounds landed: `tag_history` empty on every result node.
    if a.get('result_tag_id') is not None and (not isinstance(a['result_tag_id'], str) or not a['result_tag_id'].strip()):
        raise AutoError('result_tag_id must be a nonempty tag id when set')
    if not isinstance(a['runner_argv'], list) or not all(isinstance(s, str) for s in a['runner_argv']):
        raise AutoError('runner_argv must be a nonempty string array')
    if not isinstance(a['seeds'], list) or len(set(a['seeds'])) != len(a['seeds']):
        raise AutoError('seeds must be a distinct list')
    if not isinstance(a['max_param_delta'], int) or a['max_param_delta'] < 0: raise AutoError('max_param_delta must be non-negative')
    if not isinstance(a['max_parameters'], int) or a['max_parameters'] < 1:
        raise AutoError('max_parameters must be positive')
    if any(k in a or k in c or k in (c.get('budget') or {}) for k in ('max_llm_cost_usd','max_gpu_hours')):
        raise AutoError('dollar and GPU-hour limits are not implemented; refuse to run')
    if 'research.tasklets_runner' in a['runner_argv']:
        settings=a.get('runner_settings',{})
        if settings.get('sorting_cache_verified') is not True: raise AutoError('verify sorting cache parity before starting')
        if not Path(settings.get('python','')).is_absolute(): raise AutoError('runner_settings.python must be absolute')
        if set(settings.get('datasets',{})) != set(TASKS): raise AutoError('runner_settings.datasets must cover Tier 0')
        if not settings.get('tokenizer') or not isinstance(settings.get('training_args'),list): raise AutoError('runner tokenizer and training_args are required')
    split = c['splits']
    if len(set(split[k] for k in ('train','validation','test'))) != 3:
        raise AutoError('training, validation and test splits must differ')
    if not Path(a['source_repo']).is_absolute() or not Path(a['workspace']).is_absolute():
        raise AutoError('source_repo and workspace must be absolute persistent paths')
    return a


def validate_proposal(p, parent_ids, prior=None):
    if not isinstance(p, dict) or p.get('action') not in ('experiment','stop'):
        raise AutoError('Pi decision must be an experiment or stop')
    if p['action'] == 'stop':
        if not p.get('reason'): raise AutoError('stop requires a reason')
        return
    for k in ('hypothesis','change','success_criterion','rejection_criterion','parent_node_id'):
        if not isinstance(p.get(k), str) or not p[k].strip(): raise AutoError(f'missing {k}')
    if p['parent_node_id'] not in parent_ids:
        raise AutoError('parent hypothesis was not read')
    if prior is not None and p.get('base_round_id'):
        matches=[x for x in prior if x['round_id']==p['base_round_id']]
        if not matches: raise AutoError('base_round_id is not a published prior round')
        if p['parent_node_id'] != matches[0]['result_node_id']:
            raise AutoError('base round must be the Flywheel parent: when base_round_id is set, parent_node_id must be that round result_node_id')


def validate_result(result, contract, a, candidate, control_commit=None):
    if result.get('split') != contract['splits']['validation']:
        raise AutoError('runner must score only the configured validation split')
    if result.get('candidate_commit') != candidate or result.get('control_commit') != (control_commit or a['baseline_commit']):
        raise AutoError('runner returned incorrect code provenance')
    if result.get('num_layers') != 2 or not isinstance(result.get('parameter_count'), int) or not 0 < result['parameter_count'] <= a['max_parameters']:
        raise AutoError('candidate violates layer or parameter constraint')
    if result.get('control_num_layers') != 2 or not isinstance(result.get('control_parameter_count'),int) or abs(result['parameter_count']-result['control_parameter_count']) > a['max_param_delta']:
        raise AutoError('control is not depth- and parameter-matched')
    runs = result.get('scores')
    if not isinstance(runs, dict) or set(runs) != {'candidate','control'}:
        raise AutoError('runner must report candidate and matched control')
    for arm in ('candidate','control'):
        if set(runs[arm]) != set(TASKS): raise AutoError(f'missing task for {arm}')
        for task in TASKS:
            vals = runs[arm][task]
            if not isinstance(vals, dict) or set(vals) != {str(x) for x in a['seeds']}:
                raise AutoError(f'missing paired seed for {arm}/{task}')
            if any(not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) or not 0 <= v <= 1 for v in vals.values()):
                raise AutoError('invalid score')
    means = {arm: sum(runs[arm][t][str(s)] for t in TASKS for s in a['seeds']) / (len(TASKS)*len(a['seeds'])) for arm in ('candidate','control')}
    return {'candidate_mean':means['candidate'], 'control_mean':means['control'], 'delta':means['candidate']-means['control'], 'status':'needs-replication'}


def _get_id(response):
    if isinstance(response,dict):
        for k in ('node_id','id'):
            if isinstance(response.get(k),str): return response[k]
        if isinstance(response.get('node'),dict): return _get_id(response['node'])
    raise AutoError('Flywheel did not return a node ID')


def _write_json(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        json.dump(data,f,sort_keys=True,indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def _validate_files(files, allowed):
    """Check the shape of a model's `files` answer before it touches the checkout."""
    if not isinstance(files, dict) or not files:
        raise AutoError('files must be a nonempty object of path -> contents')
    out = {}; total = 0
    for name, content in files.items():
        if not isinstance(name, str) or not isinstance(content, str) or not content.strip():
            raise AutoError('each entry needs a relative path and nonempty text contents')
        if name.startswith('/') or '..' in Path(name).parts:
            raise AutoError(f'{name} is not a relative path inside the repository')
        if not any(name == x.rstrip('/') or name.startswith(x.rstrip('/') + '/') for x in allowed):
            raise AutoError(f'{name} is outside allowed_paths')
        total += len(content); out[name] = content
    if total > 500000:
        raise AutoError('files too large')
    return out


def _apply_files(code, files):
    """Write the model's full file contents into the checkout.

    We ask for whole files rather than a unified diff on purpose. A hand-written diff failed
    for real on 2026-12-29 in every way it can: hunk headers whose counts did not match their
    bodies, context lines copied from the baseline instead of the base round, and context that
    did not exist in the file at all. `git apply --recount` and feeding the real file text back
    fixed some of those and not others. Writing a file has no context to get wrong.
    """
    root = code.resolve()
    for name, content in files.items():
        target = (code/name).resolve()
        if target != root and root not in target.parents:
            raise AutoError(f'{name} escapes the checkout')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)




def run_auto(db_path, campaign_id, *, call=command):
    store = Store(db_path)
    store.db.execute('''CREATE TABLE IF NOT EXISTS auto_rounds(
        id TEXT PRIMARY KEY, campaign_id TEXT NOT NULL, state TEXT NOT NULL,
        proposal TEXT NOT NULL, node_id TEXT, candidate_commit TEXT, control_commit TEXT, control_repo TEXT, job_id TEXT,
        result TEXT, result_node_id TEXT, created REAL NOT NULL)''')
    lock = open(str(store.path)+'.'+campaign_id+'.auto.lock','a+')
    try:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as e: raise AutoError('autonomous loop already running') from e
        camp=store.db.execute('SELECT * FROM campaigns WHERE id=?',(campaign_id,)).fetchone()
        if not camp: raise AutoError('unknown campaign')
        contract=json.loads(camp['contract']); a=validate_auto(contract)
        src=Path(a['source_repo']).resolve(); workspace=Path(a['workspace']).resolve()
        current=subprocess.run(['git','rev-parse','HEAD'],cwd=src,text=True,capture_output=True,check=True).stdout.strip()
        if current != a['baseline_commit']: raise AutoError('source checkout must be at baseline_commit')
        if subprocess.run(['git','status','--porcelain'],cwd=src,text=True,capture_output=True,check=True).stdout.strip():
            raise AutoError('source checkout must be clean; use an isolated checkout')
        workspace.mkdir(parents=True,exist_ok=True)
        # A manual pause is persistent until an explicit `run` resets it.
        store.db.execute("UPDATE campaigns SET state='running',pause_requested=0 WHERE id=?",(campaign_id,))
        while True:
            camp=store.db.execute('SELECT * FROM campaigns WHERE id=?',(campaign_id,)).fetchone()
            if camp['pause_requested']:
                store.db.execute("UPDATE campaigns SET state='paused' WHERE id=?",(campaign_id,)); return
            row=store.db.execute("SELECT * FROM auto_rounds WHERE campaign_id=? AND state NOT IN ('published','stopped') ORDER BY created LIMIT 1",(campaign_id,)).fetchone()
            if row is None:
                count=store.db.execute('SELECT count(*) FROM auto_rounds WHERE campaign_id=?',(campaign_id,)).fetchone()[0]
                count+=store.db.execute("SELECT count(*) FROM jobs WHERE campaign_id=? AND id NOT IN (SELECT job_id FROM auto_rounds WHERE job_id IS NOT NULL)",(campaign_id,)).fetchone()[0]
                latest=store.db.execute("SELECT result FROM auto_rounds WHERE campaign_id=? AND state='published' ORDER BY created DESC LIMIT 1",(campaign_id,)).fetchone()
                if latest and a.get('target_mean') is not None and json.loads(latest['result'])['summary']['candidate_mean'] >= a['target_mean']:
                    store.db.execute("UPDATE campaigns SET state='target_reached' WHERE id=?",(campaign_id,)); return
                if count >= contract['max_experiments']:
                    store.db.execute("UPDATE campaigns SET state='budget_exhausted' WHERE id=?",(campaign_id,)); return
                graph=call(['flywheel','graph:get','--format','json','--out','-','--projection','card'],cwd=str(src))
                prior=[{'round_id':r['id'],'candidate_commit':r['candidate_commit'],'candidate_dir':str(workspace/campaign_id/r['id']/'candidate'),'result_node_id':r['result_node_id'],'result':json.loads(r['result'])} for r in store.db.execute("SELECT * FROM auto_rounds WHERE campaign_id=? AND state='published' ORDER BY created",(campaign_id,))]
                parents=[a['root_node_id'],a['positive_control_node_id']] + list(a.get('context_node_ids',[])) + [r['result_node_id'] for r in prior]
                parents=list(dict.fromkeys(parents))
                nodes=[{'id':i,'content':call(['flywheel','hosted:node:get',i,'--format','json'],cwd=str(src))} for i in parents]
                instructions=[r['text'] for r in store.db.execute('SELECT text FROM instructions WHERE campaign_id=? ORDER BY id',(campaign_id,))]
                prompt=('Choose one falsifiable general two-layer Tasklets experiment. Return ONLY JSON: '
                  'action experiment or stop; experiment requires hypothesis, change, success_criterion, rejection_criterion, '
                  'parent_node_id from supplied nodes, and optional base_round_id referring to a published prior round; if you set base_round_id then parent_node_id must be that round result_node_id, because the base round is the parent. '
                  'Do not send file contents or a diff: once the base is known you will be handed the files of that base round and asked for their new contents. '
                  'Stop requires reason. Do not select on test data. Follow AGENTS.md. Do not repeat rejected work. '
                  'Use one change with an explicit mechanism. Source code is in the current repository.\n' +
                  json.dumps({'contract':dict(contract,splits={'train':contract['splits']['train'],'validation':contract['splits']['validation']}),'graph':graph,'nodes':nodes,'previous_results':prior,'steering':instructions},ensure_ascii=False))
                # A malformed decision is as ordinary as a malformed patch: one real round came back
                # without `hypothesis` and blocked the campaign. Give the model its own validation error
                # back, bounded, instead of losing the round.
                for _attempt in range(3):
                    model_output=call(['pi','--mode','json','--model',a['model'],'--no-session','--tools','read,grep,find,ls','-p','Return the requested JSON decision.'],cwd=str(src),stdin=prompt,timeout=PI_TIMEOUT)
                    usage=model_output.get('usage') if isinstance(model_output,dict) and 'decision' in model_output else None
                    proposal=model_output['decision'] if isinstance(model_output,dict) and 'decision' in model_output else model_output
                    try:
                        validate_proposal(proposal,parents,prior)
                        break
                    except AutoError as exc:
                        if _attempt == 2:
                            raise
                        prompt=prompt + chr(10)*2 + 'Your previous answer was rejected: ' + str(exc) + '. Return the corrected JSON object with every required field.' + chr(10)*2 + 'Previous answer:' + chr(10) + json.dumps(proposal)[:2000]
                # The base_round_id/parent consistency check lives in validate_proposal, so a
                # mismatch is handed back to the model as a retry instead of blocking the
                # campaign: one real round 3 did exactly that and lost the run.
                rid=str(uuid.uuid4()); now=time.time()
                def save():
                    state='stopped' if proposal['action']=='stop' else 'planned'
                    store.db.execute('INSERT INTO auto_rounds(id,campaign_id,state,proposal,created) VALUES(?,?,?,?,?)',(rid,campaign_id,state,json.dumps(proposal),now))
                    store.event(campaign_id,None,'auto_proposal',{'round_id':rid,'action':proposal['action'],'reason':proposal.get('reason'),'model':a['model'],'usage':usage})
                store.transaction(save)
                if proposal['action']=='stop':
                    store.db.execute("UPDATE campaigns SET state='stopped' WHERE id=?",(campaign_id,)); return
                continue
            rid=row['id']; p=json.loads(row['proposal']); run_dir=workspace/campaign_id/rid
            run_dir.mkdir(parents=True,exist_ok=True)
            if row['state']=='planned':
                code=run_dir/'candidate'
                if code.exists(): raise AutoError('candidate checkout exists with uncertain state; reconcile manually')
                base_id=p.get('base_round_id')
                base_row=store.db.execute("SELECT candidate_commit FROM auto_rounds WHERE id=? AND campaign_id=? AND state='published'",(base_id,campaign_id)).fetchone() if base_id else None
                if base_id and not base_row: raise AutoError('base round no longer available')
                base_source=workspace/campaign_id/base_id/'candidate' if base_id else src
                base_commit=base_row['candidate_commit'] if base_row else a['baseline_commit']
                subprocess.run(['git','clone','--no-hardlinks','--no-checkout',str(base_source),str(code)],check=True,capture_output=True)
                subprocess.run(['git','checkout','--detach',base_commit],cwd=code,check=True,capture_output=True)
                NL = chr(10)
                # Phase two, inside the checkout. Asking for whole file contents rather than a diff
                # is deliberate: a hand-written unified diff failed for real in every way it can
                # (hunk counts that did not match their bodies, context copied from the baseline
                # instead of the base round, context that did not exist at all), and --recount plus
                # a repair round fixed only some of those. Writing a file has no context to get wrong.
                # It also has to happen here, not with the plan: only now is the base round known, so
                # only now can the model be shown the files its change has to land on.
                bodies = []
                for name in a['allowed_paths']:
                    base = code/name
                    candidates = sorted(base.rglob('*')) if base.is_dir() else [base]
                    for f in candidates:
                        if f.is_file() and f.stat().st_size < 400000:
                            bodies.append('### ' + str(f.relative_to(code)) + NL + f.read_text())
                prompt2=('Return ONLY JSON: {"files": {<relative path>: <the COMPLETE new contents of that file>}}. '
                         'Make one change with an explicit mechanism, touching as few files as possible. '
                         'Return each file in full, exactly as it is now except for your change: do not summarise it, '
                         'do not omit unchanged lines, and do not return any file not listed below.' + NL + NL
                         + 'Files you may change:' + NL + (NL + NL).join(bodies))
                files_out=None
                for _attempt in range(3):
                    out=call(['pi','--mode','json','--model',a['model'],'--no-session','--tools','read,grep,find,ls','-p','Return the requested JSON.'],cwd=str(code),stdin=prompt2,timeout=PI_TIMEOUT)
                    decision=out['decision'] if isinstance(out,dict) and 'decision' in out else out
                    try:
                        files_out=_validate_files((decision or {}).get('files') if isinstance(decision,dict) else None, a['allowed_paths'])
                        break
                    except AutoError as exc:
                        if _attempt==2: raise
                        prompt2=prompt2 + NL*2 + 'Your previous answer was rejected: ' + str(exc) + '. Return the corrected JSON object.' + NL*2 + 'Previous answer:' + NL + json.dumps(decision)[:2000]
                _apply_files(code, files_out)
                changed=subprocess.run(['git','diff','--name-only'],cwd=code,text=True,capture_output=True,check=True).stdout.splitlines()
                changed += subprocess.run(['git','ls-files','--others','--exclude-standard'],cwd=code,text=True,capture_output=True,check=True).stdout.splitlines()
                allowed=a['allowed_paths']
                if 'configs/fla_tb.toml' in changed: raise AutoError('candidate may not modify the fixed training recipe')
                if not changed or any(not any(f==x.rstrip('/') or f.startswith(x.rstrip('/')+'/') for x in allowed) for f in changed):
                    raise AutoError('patch changes files outside allowed_paths or is empty')
                cfg=json.loads((code/a['config_path']).read_text())
                if cfg.get('num_hidden_layers') != 2: raise AutoError('configuration is not two-layer')
                subprocess.run(['git','add','--',*changed],cwd=code,check=True,capture_output=True)
                subprocess.run(['git','commit','-m',f'research candidate {rid}'],cwd=code,check=True,capture_output=True)
                sha=subprocess.run(['git','rev-parse','HEAD'],cwd=code,text=True,capture_output=True,check=True).stdout.strip()
                subprocess.run(['git','bundle','create',str(run_dir/'candidate.bundle'),'HEAD'],cwd=code,check=True,capture_output=True)
                store.db.execute("UPDATE auto_rounds SET state='prepared',candidate_commit=?,control_commit=?,control_repo=? WHERE id=?",(sha,base_commit,str(base_source),rid)); continue
            if row['state']=='prepared':
                values={'title':p['hypothesis'], 'content':json.dumps({'round_id':rid,'hypothesis':p['hypothesis'],'change':p['change'],'success_criterion':p['success_criterion'],'rejection_criterion':p['rejection_criterion'],'candidate_commit':row['candidate_commit'],'control_commit':row['control_commit'],'tasks':list(TASKS),'seeds':a['seeds'],'splits':{'train':contract['splits']['train'],'validation':contract['splits']['validation']},'runner_argv':a['runner_argv'],'runner_settings':a.get('runner_settings',{}),'max_parameters':a['max_parameters'],'max_param_delta':a['max_param_delta'],'positive_control_node_id':a['positive_control_node_id'],'dataset_splits_verified':a['dataset_splits_verified'],'candidate_bundle':str(run_dir/'candidate.bundle'),'base_round_id':p.get('base_round_id')},indent=2)}
                vf=run_dir/'protocol.json'; _write_json(vf,values)
                node=call(['flywheel','hosted:node:create','--parent',p['parent_node_id'],'--values-file',str(vf),'--idempotency-key',rid,'--format','json'],cwd=str(src))
                node_id=_get_id(node); call(['flywheel','hosted:node:get',node_id,'--format','json'],cwd=str(src))
                store.db.execute("UPDATE auto_rounds SET state='registered',node_id=? WHERE id=?",(node_id,rid)); continue
            if row['state']=='registered':
                jid=str(uuid.uuid5(uuid.UUID(rid),'job'))
                inp=run_dir/'runner-input.json'; out=run_dir/'runner-output.json'
                _write_json(inp,{'candidate_dir':str(run_dir/'candidate'),'candidate_commit':row['candidate_commit'],'control_repo':row['control_repo'],'control_commit':row['control_commit'],'config_path':a['config_path'],'tasks':list(TASKS),'seeds':a['seeds'],'splits':{'train':contract['splits']['train'],'validation':contract['splits']['validation']},'runner_settings':a.get('runner_settings',{}),'max_parameters':a['max_parameters'],'max_param_delta':a['max_param_delta']})
                spec={'workdir':str(src),'artifact_dir':str(run_dir),'steps':[{'argv':a['runner_argv']+[str(inp),str(out)],'recovery':'restart'}]}
                def queue():
                    store.db.execute('INSERT OR IGNORE INTO jobs(id,campaign_id,spec,state,created) VALUES(?,?,?,?,?)',(jid,campaign_id,json.dumps(spec),'queued',time.time()))
                    store.db.execute("UPDATE auto_rounds SET state='running',job_id=? WHERE id=?",(jid,rid))
                    store.event(campaign_id,jid,'auto_queued',{'round_id':rid,'protocol_node_id':row['node_id']})
                store.transaction(queue); continue
            if row['state']=='running':
                job=store.db.execute('SELECT * FROM jobs WHERE id=?',(row['job_id'],)).fetchone()
                if job['state'] in ('queued','launching','running'):
                    run_campaign(db_path,campaign_id,only_job=row['job_id'],clear_pause=False)
                    if store.db.execute('SELECT pause_requested FROM campaigns WHERE id=?',(campaign_id,)).fetchone()[0]:
                        store.db.execute("UPDATE campaigns SET state='paused' WHERE id=?",(campaign_id,)); return
                    job=store.db.execute('SELECT * FROM jobs WHERE id=?',(row['job_id'],)).fetchone()
                if job['state'] == 'failed':
                    store.db.execute("UPDATE auto_rounds SET state='failed',result=? WHERE id=?",(json.dumps({'status':'failed','error':job['error']}),rid)); continue
                if job['state'] != 'completed': raise AutoError(f"experiment requires attention: {job['state']} {job['error']}")
                result=json.loads((run_dir/'runner-output.json').read_text())
                result['summary']=validate_result(result,contract,a,row['candidate_commit'],row['control_commit'])
                store.db.execute("UPDATE auto_rounds SET state='scored',result=? WHERE id=?",(json.dumps(result),rid)); continue
            if row['state']=='failed':
                values={'title':'Tasklets experiment failed: '+p['hypothesis'], 'content':json.dumps({'round_id':rid,'protocol_node_id':row['node_id'],'failure':json.loads(row['result']),'candidate_commit':row['candidate_commit']},indent=2)}
                vf=run_dir/'failure.json'; _write_json(vf,values)
                key=str(uuid.uuid5(uuid.UUID(rid),'failure'))
                node=call(['flywheel','hosted:node:create','--parent',row['node_id'],'--values-file',str(vf),'--idempotency-key',key,'--format','json'],cwd=str(src))
                node_id=_get_id(node); call(['flywheel','hosted:node:get',node_id,'--format','json'],cwd=str(src))
                def failed():
                    store.db.execute("UPDATE auto_rounds SET state='failure_published',result_node_id=? WHERE id=?",(node_id,rid))
                    store.db.execute("UPDATE campaigns SET state='blocked' WHERE id=?",(campaign_id,))
                    store.event(campaign_id,row['job_id'],'auto_failure',{'round_id':rid,'node_id':node_id})
                store.transaction(failed); return
            if row['state']=='failure_published':
                raise AutoError('previous experiment failed; investigate before continuing')
            if row['state']=='scored':
                result=json.loads(row['result']); values={'title':'Tasklets experiment result: '+p['hypothesis'], 'content':json.dumps({'round_id':rid,'protocol_node_id':row['node_id'],'result':result,'rejection_criterion':p['rejection_criterion']},indent=2)}
                vf=run_dir/'result.json'; _write_json(vf,values)
                key=str(uuid.uuid5(uuid.UUID(rid),'result'))
                tag=['--tag-id',a['result_tag_id']] if a.get('result_tag_id') else []
                node=call(['flywheel','hosted:node:create','--parent',row['node_id'],'--values-file',str(vf),'--idempotency-key',key,*tag,'--format','json'],cwd=str(src))
                node_id=_get_id(node); call(['flywheel','hosted:node:get',node_id,'--format','json'],cwd=str(src))
                def done():
                    store.db.execute("UPDATE auto_rounds SET state='published',result_node_id=? WHERE id=?",(node_id,rid))
                    store.event(campaign_id,row['job_id'],'auto_result',{'round_id':rid,'node_id':node_id,'summary':result['summary']})
                store.transaction(done); continue
            raise AutoError(f"unknown round state {row['state']}")
    except (AutoError, subprocess.SubprocessError, OSError, ValueError, KeyError) as exc:
        try:
            store.db.execute("UPDATE campaigns SET state='blocked' WHERE id=?",(campaign_id,))
            store.event(campaign_id,None,'auto_blocked',{'error':str(exc)})
        except Exception: pass
        if isinstance(exc,AutoError): raise
        raise AutoError(str(exc)) from exc
    finally:
        lock.close(); store.close()
