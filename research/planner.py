"""Select a next preregistered experiment with Pi and the Flywheel graph.

This planner is intentionally fail-closed: it never invents or writes a protocol
node, and never executes model-provided commands. The user must review any
proposal before submission. It is not a full autonomous execution loop.
"""
from __future__ import annotations

import json
import time
from typing import Callable

from .auto import AutoError, command
from .contract import validate_job
from .store import Store


class PlannerError(RuntimeError):
    pass


def _command(argv, *, cwd, stdin=None):
    """Same parser as the autonomous loop, so `next` and `auto` read Pi identically.

    Pi in `--mode json` emits an event stream, not one JSON object; parsing it here
    (rather than json.loads on the whole stdout) is what lets a real Pi answer be read.
    """
    try:
        return command(argv, cwd, stdin=stdin)
    except AutoError as exc:
        raise PlannerError(f'command failed: {argv[0]}: {exc}') from exc


def select_next(db_path, campaign_id, *, workdir, model, node_ids,
                call: Callable = _command):
    if not model or not node_ids:
        raise PlannerError('an explicit Pi model and Flywheel context nodes are required')
    store = Store(db_path)
    try:
        campaign = store.db.execute('SELECT * FROM campaigns WHERE id=?', (campaign_id,)).fetchone()
        if campaign is None:
            raise PlannerError('unknown campaign')
        contract = json.loads(campaign['contract'])
        rows = store.db.execute('SELECT id,state,step,error,spec FROM jobs WHERE campaign_id=? ORDER BY created', (campaign_id,)).fetchall()
        jobs = [{'id': row['id'], 'state': row['state'], 'step': row['step'], 'error': row['error'], 'spec': json.loads(row['spec'])} for row in rows]
        if len(jobs) >= contract['max_experiments']:
            raise PlannerError('experiment budget exhausted')
        if any(j['state'] in ('queued', 'launching', 'running', 'recovery_required') for j in jobs):
            raise PlannerError('finish or reconcile existing work before selecting another experiment')
        steering = [dict(row) for row in store.db.execute('SELECT id,text,created FROM instructions WHERE campaign_id=? ORDER BY id', (campaign_id,))]
        events = [dict(row) for row in store.db.execute('SELECT seq,job_id,kind,detail FROM events WHERE campaign_id=? ORDER BY seq DESC LIMIT 50', (campaign_id,))]
# `card` is deliberate: the graph listing only has to IDENTIFY candidate nodes, and the
# full content of the ones that matter arrives from hosted:node:get below. The default
# projection (topology) carries 39 fields per node, ~31k tokens for 63 nodes, on every
# planning call; card carries the 8 the decision uses, ~11k.
        graph = call(['flywheel', 'graph:get', '--format', 'json', '--out', '-',
                      '--projection', 'card'], cwd=workdir)
        nodes = []
        for node in node_ids:
            nodes.append({'requested_id': node, 'data': call(['flywheel', 'hosted:node:get', node, '--format', 'json'], cwd=workdir)})
        context = {'contract': contract, 'graph': graph, 'nodes': nodes, 'jobs': jobs,
                   'recent_events': list(reversed(events)), 'user_instructions': steering}
        prompt = ('Select the next scientifically useful Tasklets experiment from the supplied Flywheel context. '
                  'Return ONLY a JSON object with fields action (experiment or stop), reason, and '
                  'job (only for experiment). The job must follow research/README.md and use an existing '
                  'preregistered protocol node ID included in the supplied context. Do not invent results, '
                  'run commands, edit files, claim a study is replicated, or use test data for selection. '
                  'Prefer a diagnostic when the evidence is insufficient. If no eligible pre-registered '
                  'experiment can be justified, choose stop and explain why.\n\n' + json.dumps(context, ensure_ascii=False))
        output = call(['pi', '--mode', 'json', '--model', model, '--no-session', '--tools', 'read,grep,find,ls', '-p',
                       'Follow the supplied research context and return the requested JSON.'], cwd=workdir, stdin=prompt)
        response = output['decision'] if isinstance(output, dict) and 'decision' in output else output
        if not isinstance(response, dict) or response.get('action') not in ('experiment', 'stop') or not response.get('reason'):
            raise PlannerError('Pi returned an invalid decision')
        if response['action'] == 'experiment':
            job = validate_job(response.get('job') or {}, contract)
            if job['protocol_node_id'] not in node_ids:
                raise PlannerError('proposal refers to a protocol node not read in this planning step')
        def save():
            store.event(campaign_id, None, 'planning_decision', {'model': model, 'context_node_ids': node_ids,
                                                                  'instruction_ids': [x['id'] for x in steering],
                                                                  'decision': response})
        store.transaction(save)
        return response
    finally:
        store.close()
