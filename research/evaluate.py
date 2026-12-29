"""Aggregate Tasklets CSVs; fail closed on missing, duplicate or wrong-split rows."""
import csv
import math
from .contract import TASKS


def aggregate(manifest, split):
    scores = {}
    for task in TASKS:
        path = manifest.get(task)
        if not path:
            raise ValueError(f'missing result for {task}')
        with open(path, newline='') as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 1:
            raise ValueError(f'{path}: expected exactly one result row')
        row = rows[0]
        if row.get('task', '').replace('_', '-') != task or row.get('split') != split:
            raise ValueError(f'{path}: wrong task or split')
        value = float(row['primary_accuracy'])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'{path}: invalid primary_accuracy')
        scores[task] = value
    return {'scores': scores, 'mean_primary_accuracy': sum(scores.values()) / len(scores)}
