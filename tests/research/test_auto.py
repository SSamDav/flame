import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from research.auto import run_auto, validate_result, validate_proposal, AutoError
from research.contract import TASKS
from research.store import Store


class AutoTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.repo=self.root/'repo'; self.repo.mkdir()
        subprocess.run(['git','init','-q',str(self.repo)],check=True)
        subprocess.run(['git','config','user.name','Test'],cwd=self.repo,check=True)
        subprocess.run(['git','config','user.email','test@example.invalid'],cwd=self.repo,check=True)
        (self.repo/'configs').mkdir(); (self.repo/'configs'/'model.json').write_text('{"num_hidden_layers":2}\n')
        (self.repo/'model.py').write_text('VALUE = 1\n')
        subprocess.run(['git','add','.'],cwd=self.repo,check=True)
        subprocess.run(['git','commit','-qm','base'],cwd=self.repo,check=True)
        self.base=subprocess.check_output(['git','rev-parse','HEAD'],cwd=self.repo,text=True).strip()
        (self.repo/'model.py').write_text('VALUE = 2\n')
        self.patch=subprocess.check_output(['git','diff'],cwd=self.repo,text=True)
        subprocess.run(['git','checkout','--','model.py'],cwd=self.repo,check=True)
        runner=self.root/'runner.py'
        runner.write_text('''import json,sys\na=json.load(open(sys.argv[1]))\nscores={arm:{task:{str(seed):0.7 if arm=="candidate" else 0.6 for seed in a["seeds"]} for task in a["tasks"]} for arm in ("candidate","control")}\njson.dump({"split":a["splits"]["validation"],"candidate_commit":a["candidate_commit"],"control_commit":a["control_commit"],"num_layers":2,"parameter_count":100,"control_num_layers":2,"control_parameter_count":100,"scores":scores},open(sys.argv[2],"w"))\n''')
        self.contract={'num_layers':2,'tasks':list(TASKS),'splits':{'train':'train','validation':'validation','test':'test'},'baseline_commit':self.base,'evaluation_protocol':'v1','objective':'mean_primary_accuracy','max_experiments':2,'autonomous':{'model':'fake/model','root_node_id':'root','positive_control_node_id':'control-node','positive_control_verified':True,'dataset_splits_verified':True,'source_repo':str(self.repo),'workspace':str(self.root/'work'),'runner_argv':[sys.executable,str(runner)],'baseline_commit':self.base,'config_path':'configs/model.json','allowed_paths':['model.py'],'seeds':[42],'max_parameters':1000,'max_param_delta':100,'result_tag_id':'tag-needs-replication'}}
        self.db=self.root/'state.sqlite'; s=Store(self.db)
        s.db.execute('INSERT INTO campaigns(id,contract,state,created) VALUES(?,?,?,?)',('c',json.dumps(self.contract),'idle',0))
        s.db.execute('INSERT INTO instructions(campaign_id,text,created) VALUES(?,?,?)',('c','Prioritise sorting',0)); s.close()
    def tearDown(self): self.tmp.cleanup()
    def test_end_to_end_and_stops(self):
        seen=[]; agent_calls=0; creates=[]
        def fake(argv, *, cwd, stdin=None, **kwargs):
            nonlocal agent_calls
            seen.append(argv[:2])
            if argv[0]=='pi':
                if 'Files you may change:' in stdin:
                    return {'files': {'model.py': 'VALUE = 2\n'}}
                agent_calls+=1; self.assertIn('Prioritise sorting',stdin)
                if agent_calls==2:
                    self.assertIn('candidate_mean',stdin)
                    return {'action':'stop','reason':'done'}
                return {'action':'experiment','hypothesis':'One change improves score','change':'VALUE','success_criterion':'higher','rejection_criterion':'lower','parent_node_id':'root'}
            if argv[1]=='hosted:node:create':
                creates.append(list(argv))
                return {'node_id':'result-node' if any(str(x).endswith('result.json') for x in argv) else 'protocol-node'}
            return {'node':{'content':'context'}}
        run_auto(self.db,'c',call=fake)
        s=Store(self.db)
        rows=s.db.execute('SELECT * FROM auto_rounds ORDER BY created').fetchall()
        self.assertEqual([x['state'] for x in rows],['published','stopped'])
        self.assertEqual(rows[0]['node_id'],'protocol-node')
        self.assertEqual(rows[0]['result_node_id'],'result-node')
        self.assertAlmostEqual(json.loads(rows[0]['result'])['summary']['delta'],0.1)
        self.assertEqual(s.db.execute('SELECT state FROM campaigns WHERE id="c"').fetchone()[0],'stopped'); s.close()
        # The published result carries a status; the preregistration does not. A round that lands
        # untagged is evidence with no standing in the graph.
        results=[x for x in creates if any(str(y).endswith('result.json') for y in x)]
        prereg=[x for x in creates if any(str(y).endswith('protocol.json') for y in x)]
        self.assertEqual(len(results),1); self.assertEqual(len(prereg),1)
        self.assertIn('--tag-id',results[0])
        self.assertEqual(results[0][results[0].index('--tag-id')+1],'tag-needs-replication')
        self.assertNotIn('--tag-id',prereg[0])
    def test_graph_write_reuses_idempotency_key_after_uncertain_failure(self):
        keys=[]; calls=0
        def fake(argv, *, cwd, stdin=None, **kwargs):
            nonlocal calls
            if argv[0]=='pi':
                if 'Files you may change:' in stdin:
                    return {'files': {'model.py': 'VALUE = 2\n'}}
                calls+=1
                if calls>1: return {'action':'stop','reason':'done'}
                return {'action':'experiment','hypothesis':'One change','change':'VALUE','success_criterion':'higher','rejection_criterion':'lower','parent_node_id':'root'}
            if argv[1]=='hosted:node:create':
                key=argv[argv.index('--idempotency-key')+1]; keys.append(key)
                if len(keys)==1: raise AutoError('uncertain response after commit')
                return {'node_id':'n'}
            return {}
        with self.assertRaises(AutoError): run_auto(self.db,'c',call=fake)
        run_auto(self.db,'c',call=fake)
        self.assertEqual(keys[0],keys[1])

    def test_followup_builds_on_published_candidate(self):
        self.contract['max_experiments']=3
        s=Store(self.db); s.db.execute('UPDATE campaigns SET contract=? WHERE id="c"',(json.dumps(self.contract),)); s.close()
        count=0
        def fake(argv, *, cwd, stdin=None, **kwargs):
            nonlocal count
            if argv[0]=='pi':
                if 'Files you may change:' in stdin:
                    return {'files': {'model.py': 'VALUE = 3\n' if 'VALUE = 2' in stdin else 'VALUE = 2\n'}}
                count+=1
                if count==1:
                    return {'action':'experiment','hypothesis':'first','change':'v1','success_criterion':'higher','rejection_criterion':'lower','parent_node_id':'root'}
                if count==2:
                    context=json.loads(stdin.split('\n',1)[1]); previous=context['previous_results'][0]
                    return {'action':'experiment','hypothesis':'second','change':'v2','success_criterion':'higher','rejection_criterion':'lower','parent_node_id':previous['result_node_id'],'base_round_id':previous['round_id']}
                return {'action':'stop','reason':'done'}
            if argv[1]=='hosted:node:create': return {'node_id':'node-'+str(count)}
            return {}
        run_auto(self.db,'c',call=fake)
        s=Store(self.db); rows=s.db.execute("SELECT * FROM auto_rounds WHERE state='published' ORDER BY created").fetchall()
        self.assertEqual(len(rows),2)
        result=Path(self.contract['autonomous']['workspace'])/'c'/rows[1]['id']/'candidate'/'model.py'
        self.assertEqual(result.read_text(),'VALUE = 3\n'); s.close()

    def test_cli_with_fake_pi_and_flywheel_executables(self):
        fake_bin=self.root/'bin'; fake_bin.mkdir(); counter=self.root/'counter'
        proposal={'action':'experiment','hypothesis':'One change','change':'VALUE','success_criterion':'higher','rejection_criterion':'lower','parent_node_id':'root'}
        pi=fake_bin/'pi'
        content=self.root/'candidate-content.txt'; content.write_text('VALUE = 2\n')
        pi_script = '''import json,pathlib,sys
prompt=sys.stdin.read()
if 'Files you may change:' in prompt:
    decision={'files':{'model.py':pathlib.Path(CONTENT).read_text()}}
else:
    p=pathlib.Path(COUNTER)
    i=int(p.read_text()) if p.exists() else 0
    p.write_text(str(i+1))
    decision=PROPOSAL if i==0 else {'action':'stop','reason':'done'}
print(json.dumps({'type':'message_end','message':{'role':'assistant','content':[{'type':'text','text':json.dumps(decision)}],'usage':{'input':10,'output':5,'cacheRead':0,'cacheWrite':0,'cost':{'total':0.01}}}}))
'''
        pi_script = pi_script.replace('COUNTER',repr(str(counter))).replace('PROPOSAL',repr(proposal)).replace('CONTENT',repr(str(content)))
        pi.write_text('#!'+sys.executable+chr(10)+pi_script)
        pi.chmod(0o755)
        fw=fake_bin/'flywheel'; fw.write_text('#!'+sys.executable+'\nimport json,sys\na=sys.argv[1:]\nif "hosted:node:create" in a and "--message" in a and "--repository-id" not in a:\n    print(json.dumps({"error":{"code":"usage_error","message":"--message applies only to a commit to the repository named by --repository-id"}})); sys.exit(1)\nprint(json.dumps({"node_id":"node-1"} if "hosted:node:create" in a else {"nodes":[]}))\n'); fw.chmod(0o755)
        env=os.environ.copy(); env['PATH']=str(fake_bin)+os.pathsep+env['PATH']
        repo_root=Path(__file__).resolve().parents[2]
        subprocess.run([sys.executable,'-m','research.cli','--db',str(self.db),'auto','c'],cwd=repo_root,env=env,check=True,capture_output=True,text=True)
        s=Store(self.db)
        event=s.db.execute("SELECT detail FROM events WHERE kind='auto_proposal' ORDER BY seq LIMIT 1").fetchone()
        self.assertAlmostEqual(json.loads(event[0])['usage']['cost_usd'],0.01)
        self.assertEqual(s.db.execute("SELECT state FROM campaigns WHERE id='c'").fetchone()[0],'stopped'); s.close()

    def test_wrong_split_is_rejected(self):
        with self.assertRaises(AutoError): validate_result({'split':'test'},self.contract,self.contract['autonomous'],'x')

    def test_decision_accepts_the_wrappers_a_model_adds(self):
        """A chat model rarely returns a bare object; failing on that is a formatting bug."""
        from research.auto import _decision

        n = chr(10)
        bare = '{"action": "stop", "reason": "nothing eligible"}'
        self.assertEqual(_decision(bare)['action'], 'stop')
        self.assertEqual(_decision('```json' + n + bare + n + '```')['action'], 'stop')
        self.assertEqual(_decision('Here it is:' + n + bare + n + 'Hope that helps.')['action'], 'stop')
        with self.assertRaises(Exception):
            _decision('I cannot help with that.')



class BaseRoundTests(unittest.TestCase):
    """A base_round_id and a parent_node_id that disagree must be retried, not fatal.

    Round 3 of a real campaign died on this: the guard required parent_node_id to be the
    base round result node, the prompt never said so, and the check sat outside the retry
    loop, so the whole campaign blocked instead of the model getting its own error back.
    """
    PRIOR = [{'round_id': 'r1', 'result_node_id': 'node-1'}]

    def _p(self, **kw):
        base = {'action': 'experiment', 'hypothesis': 'h', 'change': 'c',
                'success_criterion': 's', 'rejection_criterion': 'r',
                'parent_node_id': 'node-1'}
        base.update(kw)
        return base

    def test_consistent_base_round_is_accepted(self):
        validate_proposal(self._p(base_round_id='r1'), ['node-1'], self.PRIOR)

    def test_base_round_with_a_different_parent_is_rejected(self):
        with self.assertRaises(AutoError):
            validate_proposal(self._p(base_round_id='r1', parent_node_id='node-2'),
                              ['node-1', 'node-2'], self.PRIOR)

    def test_unknown_base_round_is_rejected(self):
        with self.assertRaises(AutoError):
            validate_proposal(self._p(base_round_id='r9'), ['node-1'], self.PRIOR)

    def test_without_a_base_round_is_unaffected(self):
        validate_proposal(self._p(), ['node-1'], self.PRIOR)

if __name__=='__main__': unittest.main()