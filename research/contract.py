"""Validation of frozen campaign and task definitions."""
import json
from pathlib import Path

TASKS = ('counting', 'multi-recall', 'modular-addition', 'sorting')


def load_json(path):
    return json.loads(Path(path).read_text())


def validate_contract(c):
    if c.get('num_layers') != 2:
        raise ValueError('num_layers must be 2')
    if sorted(c.get('tasks', [])) != sorted(TASKS):
        raise ValueError('contract must contain the four tier-0 tasks exactly once')
    splits = c.get('splits', {})
    if not all(isinstance(splits.get(k), str) and splits[k] for k in ('train', 'validation', 'test')):
        raise ValueError('train, validation and test split identifiers are required')
    if len(set(splits.values())) != 3:
        raise ValueError('train, validation and test split identifiers must be distinct')
    if not c.get('baseline_commit') or not c.get('evaluation_protocol'):
        raise ValueError('baseline_commit and evaluation_protocol are required')
    if not isinstance(c.get('max_experiments'), int) or c['max_experiments'] < 1:
        raise ValueError('max_experiments must be positive')
    if c.get('objective') != 'mean_primary_accuracy':
        raise ValueError('only mean_primary_accuracy is supported')
    return c


def validate_job(spec, contract):
    if not spec.get('hypothesis') or not spec.get('protocol_node_id'):
        raise ValueError('hypothesis and pre-registered Flywheel protocol_node_id are required')
    for key in ('candidate_commit', 'control_commit', 'success_criterion', 'rejection_criterion'):
        if not spec.get(key):
            raise ValueError(f'{key} is required')
    seeds = spec.get('seeds')
    if not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('distinct seeds are required')
    steps = spec.get('steps')
    if not isinstance(steps, list) or not steps:
        raise ValueError('at least one command step is required')
    for step in steps:
        if not isinstance(step.get('argv'), list) or not step['argv'] or not all(isinstance(x, str) for x in step['argv']):
            raise ValueError('each step needs a nonempty argv array')
        if step.get('recovery') not in ('manual', 'restart', 'resume'):
            raise ValueError('each step requires manual, restart or resume recovery')
        if step['recovery'] == 'resume' and (not step.get('resume_argv') or not step.get('checkpoint')):
            raise ValueError('resume requires resume_argv and checkpoint')
    return spec
