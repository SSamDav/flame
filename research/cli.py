"""Local control plane for durable research campaigns."""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from .contract import load_json, validate_contract, validate_job
from .controller import recover_job, run_campaign
from .store import Store


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m research.cli')
    ap.add_argument('--db', default=os.environ.get('RESEARCH_DB', '.research/state.sqlite'))
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('init'); p.add_argument('contract')
    p = sub.add_parser('submit'); p.add_argument('campaign'); p.add_argument('spec')
    p = sub.add_parser('run'); p.add_argument('campaign'); p.add_argument('--background', action='store_true')
    p = sub.add_parser('pause'); p.add_argument('campaign')
    p = sub.add_parser('status'); p.add_argument('campaign')
    p = sub.add_parser('events'); p.add_argument('campaign'); p.add_argument('--after', type=int, default=0)
    p = sub.add_parser('steer'); p.add_argument('campaign'); p.add_argument('message')
    p = sub.add_parser('recover'); p.add_argument('job'); p.add_argument('--action', choices=['restart', 'resume'], required=True); p.add_argument('--confirm-no-process', action='store_true')
    args = ap.parse_args(argv)
    db_path = str(Path(args.db).resolve())
    if args.cmd == 'run':
        if args.background:
            log = Path(db_path).parent / (args.campaign + '.worker.log')
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open('ab') as out:
                proc = subprocess.Popen([sys.executable, '-m', 'research.cli', '--db', db_path, 'run', args.campaign], stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            print(json.dumps({'pid': proc.pid, 'log': str(log)})); return
        run_campaign(db_path, args.campaign); return
    store = Store(db_path)
    try:
        if args.cmd == 'init':
            contract = validate_contract(load_json(args.contract)); cid = str(uuid.uuid4())
            def init():
                store.db.execute('INSERT INTO campaigns(id,contract,state,created) VALUES(?,?,?,?)', (cid, json.dumps(contract), 'idle', time.time()))
                store.event(cid, None, 'created', {'contract': contract})
            store.transaction(init); print(cid)
        elif args.cmd == 'submit':
            camp = store.db.execute('SELECT * FROM campaigns WHERE id=?', (args.campaign,)).fetchone()
            if not camp: raise ValueError('unknown campaign')
            contract = json.loads(camp['contract']); spec = validate_job(load_json(args.spec), contract)
            spec['workdir'] = str(Path(spec['workdir']).resolve()); spec['artifact_dir'] = str(Path(spec['artifact_dir']).resolve())
            jid = str(uuid.uuid4())
            def submit():
                count = store.db.execute('SELECT count(*) FROM jobs WHERE campaign_id=?', (args.campaign,)).fetchone()[0]
                if count >= contract['max_experiments']: raise ValueError('experiment budget exhausted')
                store.db.execute('INSERT INTO jobs(id,campaign_id,spec,state,created) VALUES(?,?,?,?,?)', (jid, args.campaign, json.dumps(spec), 'queued', time.time()))
                store.event(args.campaign, jid, 'submitted', {'hypothesis': spec['hypothesis']})
            store.transaction(submit); print(jid)
        elif args.cmd == 'status':
            camp = store.db.execute('SELECT id,state,pause_requested,created FROM campaigns WHERE id=?', (args.campaign,)).fetchone()
            if not camp: raise ValueError('unknown campaign')
            jobs = [dict(r) for r in store.db.execute('SELECT id,state,step,attempt,pid,error FROM jobs WHERE campaign_id=? ORDER BY created', (args.campaign,))]
            print(json.dumps({'campaign': dict(camp), 'jobs': jobs}, indent=2))
        elif args.cmd == 'events':
            rows = store.db.execute('SELECT * FROM events WHERE campaign_id=? AND seq>? ORDER BY seq', (args.campaign, args.after)).fetchall()
            for row in rows: print(json.dumps(dict(row)))
        elif args.cmd == 'steer':
            def steer():
                if not store.db.execute('SELECT 1 FROM campaigns WHERE id=?', (args.campaign,)).fetchone(): raise ValueError('unknown campaign')
                store.db.execute('INSERT INTO instructions(campaign_id,text,created) VALUES(?,?,?)', (args.campaign, args.message, time.time()))
                store.event(args.campaign, None, 'instruction', {'text': args.message})
            store.transaction(steer)
        elif args.cmd == 'pause':
            def pause():
                cur = store.db.execute('UPDATE campaigns SET pause_requested=1 WHERE id=?', (args.campaign,))
                if not cur.rowcount: raise ValueError('unknown campaign')
                store.event(args.campaign, None, 'pause_requested', {})
            store.transaction(pause)
        elif args.cmd == 'recover': recover_job(store, args.job, args.action, args.confirm_no_process)
    finally:
        store.close()

def entrypoint():
    try:
        main()
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        sys.exit(2)


if __name__ == '__main__':
    entrypoint()
