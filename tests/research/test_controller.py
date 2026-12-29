import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from research.contract import TASKS, validate_contract
from research.controller import recover_job, run_campaign
from research.evaluate import aggregate
from research.store import Store


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.db = self.path / 'state.sqlite'
        self.store = Store(self.db)
        self.contract = {'num_layers': 2, 'tasks': list(TASKS), 'splits': {'train': 'train-a', 'validation': 'val-b', 'test': 'test-c'}, 'baseline_commit': 'abc', 'evaluation_protocol': 'v1', 'objective': 'mean_primary_accuracy', 'max_experiments': 3}
        self.store.db.execute('INSERT INTO campaigns(id,contract,state,created) VALUES(?,?,?,?)', ('c', json.dumps(self.contract), 'idle', 0))
        self.spec = {'artifact_dir': str(self.path / 'out'), 'workdir': str(self.path), 'steps': [{'argv': [sys.executable, '-c', "from pathlib import Path; Path('done').write_text('ok')"], 'recovery': 'restart'}]}
        self.store.db.execute('INSERT INTO jobs(id,campaign_id,spec,state,created) VALUES(?,?,?,?,?)', ('j', 'c', json.dumps(self.spec), 'queued', 0))

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_runs_and_persists(self):
        run_campaign(self.db, 'c')
        self.assertEqual(self.store.db.execute('SELECT state FROM jobs WHERE id="j"').fetchone()[0], 'completed')
        self.assertEqual((self.path / 'done').read_text(), 'ok')
        run_campaign(self.db, 'c')
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM jobs').fetchone()[0], 1)

    def test_uncertain_launch_requires_manual_reconciliation(self):
        self.store.db.execute("UPDATE jobs SET state='launching' WHERE id='j'")
        run_campaign(self.db, 'c')
        self.assertEqual(self.store.db.execute('SELECT state FROM jobs WHERE id="j"').fetchone()[0], 'recovery_required')
        with self.assertRaises(ValueError): recover_job(self.store, 'j', 'restart')
        recover_job(self.store, 'j', 'restart', confirm_no_process=True)
        run_campaign(self.db, 'c')
        self.assertEqual(self.store.db.execute('SELECT state FROM jobs WHERE id="j"').fetchone()[0], 'completed')

    def test_alive_process_cannot_recover(self):
        self.store.db.execute("UPDATE jobs SET state='recovery_required',pid=? WHERE id='j'", (os.getpid(),))
        with self.assertRaises(ValueError): recover_job(self.store, 'j', 'restart', True)

    def test_resume_requires_checkpoint(self):
        self.spec['steps'][0].update(recovery='resume', checkpoint=str(self.path/'checkpoint'), resume_argv=['true'])
        self.store.db.execute("UPDATE jobs SET state='recovery_required',spec=? WHERE id='j'", (json.dumps(self.spec),))
        with self.assertRaises(ValueError): recover_job(self.store, 'j', 'resume', True)

    def test_worker_crash_does_not_duplicate_live_child(self):
        repo = Path(__file__).resolve().parents[2]
        self.spec['steps'][0]['argv'] = [sys.executable, '-c', 'import time; time.sleep(2)']
        self.store.db.execute('UPDATE jobs SET spec=? WHERE id="j"', (json.dumps(self.spec),))
        worker = subprocess.Popen([sys.executable, '-m', 'research.cli', '--db', str(self.db), 'run', 'c'], cwd=repo)
        try:
            deadline = time.time() + 5
            while time.time() < deadline:
                job = self.store.db.execute('SELECT state,pid FROM jobs WHERE id="j"').fetchone()
                if job['state'] == 'running': break
                time.sleep(0.02)
            self.assertEqual(job['state'], 'running')
            child_pid = job['pid']
            worker.kill(); worker.wait(timeout=5)
            run_campaign(self.db, 'c')
            job = self.store.db.execute('SELECT state,pid FROM jobs WHERE id="j"').fetchone()
            self.assertEqual(job['state'], 'recovery_required')
            self.assertEqual(job['pid'], child_pid)
            with self.assertRaises(ValueError): recover_job(self.store, 'j', 'restart')
        finally:
            if worker.poll() is None: worker.kill(); worker.wait()
            if 'child_pid' in locals():
                try: os.kill(child_pid, 15)
                except ProcessLookupError: pass

    def test_contract_rejects_split_leakage(self):
        self.contract['splits']['test'] = self.contract['splits']['validation']
        with self.assertRaises(ValueError): validate_contract(self.contract)

    def test_score_rejects_wrong_split(self):
        paths = {}
        for task in TASKS:
            path = self.path / (task + '.csv')
            path.write_text('task,split,primary_accuracy\n' + task.replace('-', '_') + ',validation,0.5\n')
            paths[task] = str(path)
        self.assertEqual(aggregate(paths, 'validation')['mean_primary_accuracy'], 0.5)
        with self.assertRaises(ValueError): aggregate(paths, 'test')


if __name__ == '__main__': unittest.main()
