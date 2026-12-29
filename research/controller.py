"""One local worker per campaign. Commands are argv arrays, never shell strings."""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

from .store import Store


def pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def run_campaign(db_path, campaign_id, *, only_job=None, clear_pause=True):
    store = Store(db_path)
    lock_path = Path(str(store.path) + '.' + campaign_id + '.lock')
    lock = open(lock_path, 'a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('a worker already owns this campaign')
    try:
        camp = store.db.execute('SELECT * FROM campaigns WHERE id=?', (campaign_id,)).fetchone()
        if camp is None:
            raise ValueError('unknown campaign')
        # launch is intentionally a separate state: a crash between Popen and persisting
        # the PID is ambiguous and must never cause an automatic duplicate execution.
        uncertain = store.db.execute("SELECT id,state,pid FROM jobs WHERE campaign_id=? AND state IN ('launching','running')", (campaign_id,)).fetchall()
        if uncertain:
            for row in uncertain:
                store.job_transition(row['id'], (row['state'],), 'recovery_required',
                                     error=f"Previous worker disappeared; prior state={row['state']}, pid={row['pid']}. Reconcile before resuming.", pid=row['pid'])
            store.db.execute("UPDATE campaigns SET state='recovery_required' WHERE id=?", (campaign_id,))
            return
        if clear_pause:
            store.db.execute("UPDATE campaigns SET state='running', pause_requested=0 WHERE id=?", (campaign_id,))
        else:
            store.db.execute("UPDATE campaigns SET state='running' WHERE id=?", (campaign_id,))
        while True:
            camp = store.db.execute('SELECT * FROM campaigns WHERE id=?', (campaign_id,)).fetchone()
            if camp['pause_requested']:
                store.db.execute("UPDATE campaigns SET state='paused' WHERE id=?", (campaign_id,))
                store.event(campaign_id, None, 'paused', {})
                return
            job = store.db.execute("SELECT * FROM jobs WHERE campaign_id=? AND state='queued' AND (? IS NULL OR id=?) ORDER BY created LIMIT 1", (campaign_id, only_job, only_job)).fetchone()
            if not job:
                store.db.execute("UPDATE campaigns SET state='idle' WHERE id=?", (campaign_id,))
                return
            spec = json.loads(job['spec'])
            step = spec['steps'][job['step']]
            attempt = job['attempt']
            argv = step['resume_argv'] if attempt and step['recovery'] == 'resume' else step['argv']
            if attempt and step['recovery'] == 'resume' and not Path(step['checkpoint']).exists():
                store.job_transition(job['id'], ('queued',), 'recovery_required', error='resume checkpoint missing')
                continue
            out_dir = Path(spec['artifact_dir']).resolve()
            out_dir.mkdir(parents=True, exist_ok=True)
            log = out_dir / f"step-{job['step']}-attempt-{attempt}.log"
            store.job_transition(job['id'], ('queued',), 'launching')
            try:
                with log.open('ab', buffering=0) as stream:
                    proc = subprocess.Popen(argv, cwd=spec['workdir'], stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                    store.job_transition(job['id'], ('launching',), 'running', pid=proc.pid)
                    rc = proc.wait()
            except OSError as exc:
                store.job_transition(job['id'], ('launching',), 'failed', error=str(exc))
                continue
            if rc:
                store.job_transition(job['id'], ('running',), 'failed', error=f'exit {rc}; log={log}')
                continue
            next_step = job['step'] + 1
            new_state = 'completed' if next_step == len(spec['steps']) else 'queued'
            store.job_transition(job['id'], ('running',), new_state, step=next_step, reset_attempt=True)
    finally:
        lock.close()
        store.close()


def recover_job(store, job_id, action, confirm_no_process=False):
    job = store.db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
    if not job or job['state'] not in ('recovery_required', 'failed'):
        raise ValueError('job is not waiting for recovery')
    if job['pid'] is None and not confirm_no_process:
        raise ValueError('PID unknown; verify no process is running and pass --confirm-no-process')
    if pid_alive(job['pid']):
        raise ValueError('previous process may still be alive; inspect and stop it first')
    spec = json.loads(job['spec'])
    step = spec['steps'][job['step']]
    if action != step['recovery'] or action == 'manual':
        raise ValueError('recovery action must match the step policy and cannot be manual')
    if action == 'resume' and not Path(step['checkpoint']).exists():
        raise ValueError('resume checkpoint not found')
    def change():
        store.db.execute("UPDATE jobs SET state='queued', attempt=attempt+1, pid=NULL, error=NULL WHERE id=?", (job_id,))
        store.event(job['campaign_id'], job_id, 'recovered', {'action': action})
    store.transaction(change)
