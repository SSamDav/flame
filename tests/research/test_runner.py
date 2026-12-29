import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from research.contract import TASKS
from research.tasklets_runner import main

class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.repo=self.root/'repo'; self.repo.mkdir()
        subprocess.run(['git','init','-q',str(self.repo)],check=True)
        for k,v in [('user.name','Test'),('user.email','test@example.invalid')]: subprocess.run(['git','config',k,v],cwd=self.repo,check=True)
        (self.repo/'configs').mkdir(); (self.repo/'configs'/'m.json').write_text('{"num_hidden_layers":2}')
        (self.repo/'model.py').write_text('v=1\n'); subprocess.run(['git','add','.'],cwd=self.repo,check=True); subprocess.run(['git','commit','-qm','base'],cwd=self.repo,check=True)
        self.base=subprocess.check_output(['git','rev-parse','HEAD'],cwd=self.repo,text=True).strip()
        (self.repo/'model.py').write_text('v=2\n'); subprocess.run(['git','commit','-qam','candidate'],cwd=self.repo,check=True)
        self.candidate=subprocess.check_output(['git','rev-parse','HEAD'],cwd=self.repo,text=True).strip()
        self.fake=self.root/'fake-python'
        self.fake.write_text(f'''#!{sys.executable}
import csv,json,sys
from pathlib import Path
a=sys.argv[1:]
if a[0]=='-c': print(json.dumps({{"layers":2,"parameters":100}}))
elif 'tasklets.evaluate' in a:
 def get(k): return a[a.index(k)+1]
 p=Path(get('--results-csv'))
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['task','split','primary_accuracy']); w.writeheader(); w.writerow({{'task':get('--task'),'split':get('--split'),'primary_accuracy':'0.5'}})
''')
        self.fake.chmod(0o755)
        self.inp={'candidate_dir':str(self.repo),'candidate_commit':self.candidate,'control_repo':str(self.repo),'control_commit':self.base,'config_path':'configs/m.json','tasks':list(TASKS),'seeds':[42],'splits':{'train':'train','validation':'validation'},'max_parameters':1000,'max_param_delta':100,'runner_settings':{'python':str(self.fake),'datasets':{t:'fake/'+t for t in TASKS},'tokenizer':'fake','sorting_cache_verified':True,'training_args':['--training.steps','10']}}
        self.infile=self.root/'input.json'; self.out=self.root/'output.json'; self.infile.write_text(json.dumps(self.inp))
    def tearDown(self): self.tmp.cleanup()
    def test_runs_all_tasks_and_reuses_completed_cases(self):
        main(str(self.infile),str(self.out))
        result=json.loads(self.out.read_text())
        self.assertEqual(set(result['scores']['candidate']),set(TASKS))
        self.assertEqual(result['scores']['control']['counting']['42'],0.5)
        main(str(self.infile),str(self.out))
        self.assertEqual(len(list((self.root/'runs').rglob('complete.json'))),8)
    def test_rejects_split_override(self):
        self.inp['runner_settings']['training_args']=['--training.validation_dataset_split','test']
        self.infile.write_text(json.dumps(self.inp))
        with self.assertRaises(ValueError): main(str(self.infile),str(self.out))

if __name__=='__main__': unittest.main()
