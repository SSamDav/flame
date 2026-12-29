import json
import tempfile
import unittest
from pathlib import Path
from research.contract import TASKS
from research.planner import select_next, PlannerError
from research.store import Store


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.db = Path(self.tmp.name)/'db.sqlite'
        self.s = Store(self.db)
        contract = {'num_layers':2, 'tasks': list(TASKS), 'splits': {'train':'a','validation':'b','test':'c'}, 'baseline_commit':'abc', 'evaluation_protocol':'v1', 'objective':'mean_primary_accuracy', 'max_experiments':3}
        self.s.db.execute('INSERT INTO campaigns(id,contract,state,created) VALUES(?,?,?,?)', ('c',json.dumps(contract),'idle',0))
        self.s.db.execute('INSERT INTO instructions(campaign_id,text,created) VALUES(?,?,?)', ('c','Prioritise sorting',0))
    def tearDown(self): self.s.close(); self.tmp.cleanup()
    def test_decision_contains_steering_and_is_durable(self):
        def fake(argv, *, cwd, stdin=None):
            if argv[0] == 'flywheel': return {'nodes': []}
            self.assertIn('Prioritise sorting', stdin)
            return {'action':'stop', 'reason':'No eligible preregistered experiment'}
        result = select_next(self.db,'c',workdir=self.tmp.name,model='test-model',node_ids=['node'],call=fake)
        self.assertEqual(result['action'],'stop')
        self.assertEqual(self.s.db.execute("SELECT count(*) FROM events WHERE kind='planning_decision'").fetchone()[0],1)
    def test_missing_graph_access_fails_closed(self):
        def fake(argv, *, cwd, stdin=None): raise PlannerError('graph unavailable')
        with self.assertRaises(PlannerError): select_next(self.db,'c',workdir='.',model='m',node_ids=['n'],call=fake)
        self.assertEqual(self.s.db.execute('SELECT count(*) FROM events').fetchone()[0],0)
    def test_unread_protocol_node_rejected(self):
        job = {'hypothesis':'h','protocol_node_id':'other','candidate_commit':'a','control_commit':'b','success_criterion':'s','rejection_criterion':'r','seeds':[42],'steps':[{'argv':['true'],'recovery':'manual'}]}
        def fake(argv, *, cwd, stdin=None):
            return {'action':'experiment','reason':'test','job':job} if argv[0]=='pi' else {}
        with self.assertRaises(PlannerError): select_next(self.db,'c',workdir='.',model='m',node_ids=['n'],call=fake)

if __name__ == '__main__': unittest.main()
