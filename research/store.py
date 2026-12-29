"""Persistent campaign state. Each state transition and event is one transaction."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path


class Store:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), timeout=30, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS campaigns(
          id TEXT PRIMARY KEY, contract TEXT NOT NULL, state TEXT NOT NULL,
          pause_requested INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS jobs(
          id TEXT PRIMARY KEY, campaign_id TEXT NOT NULL, spec TEXT NOT NULL,
          state TEXT NOT NULL, step INTEGER NOT NULL DEFAULT 0, attempt INTEGER NOT NULL DEFAULT 0,
          pid INTEGER, runner_token TEXT, error TEXT, created REAL NOT NULL,
          FOREIGN KEY(campaign_id) REFERENCES campaigns(id));
        CREATE TABLE IF NOT EXISTS events(
          seq INTEGER PRIMARY KEY AUTOINCREMENT, campaign_id TEXT NOT NULL,
          job_id TEXT, kind TEXT NOT NULL, detail TEXT NOT NULL, created REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS instructions(
          id INTEGER PRIMARY KEY AUTOINCREMENT, campaign_id TEXT NOT NULL,
          text TEXT NOT NULL, created REAL NOT NULL);
        ''')

    def close(self):
        self.db.close()

    def event(self, campaign, job, kind, detail):
        self.db.execute('INSERT INTO events(campaign_id,job_id,kind,detail,created) VALUES(?,?,?,?,?)',
                        (campaign, job, kind, json.dumps(detail, sort_keys=True), time.time()))

    def transaction(self, fn):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            value = fn()
            self.db.execute('COMMIT')
            return value
        except BaseException:
            self.db.execute('ROLLBACK')
            raise

    def job_transition(self, job_id, expected, state, *, error=None, pid=None, step=None, token=None, reset_attempt=False):
        def change():
            job = self.db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
            if not job or job['state'] not in expected:
                raise ValueError(f'job {job_id} is not in {expected}')
            new_step = job['step'] if step is None else step
            self.db.execute('UPDATE jobs SET state=?,error=?,pid=?,step=?,runner_token=?,attempt=? WHERE id=?',
                            (state, error, pid, new_step, token, 0 if reset_attempt else job['attempt'], job_id))
            self.event(job['campaign_id'], job_id, 'state', {'from': job['state'], 'to': state, 'error': error})
        self.transaction(change)
