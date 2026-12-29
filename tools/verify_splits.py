#!/usr/bin/env python3
"""Check that a task's train/validation/test CSVs are pairwise disjoint.

    python tools/verify_splits.py data/tier0/counting
    python tools/verify_splits.py data/tier0/counting --against-hub zaydzuhri/counting

research/tasklets_runner.py trains on `train`, selects on `validation` and holds `test`
back, so an overlap silently turns selection into test-set selection. File names prove
nothing and neither does a shared seed: this counts the overlap. With --against-hub it
also checks that train and test still reproduce the published rows, which is what keeps
existing results comparable to new ones.

Exit code 1 if anything fails, so it can gate a run.
"""
import argparse
import csv
import sys
from pathlib import Path

SPLITS = ('train', 'validation', 'test')


def rows(path):
    with open(path, newline='') as handle:
        return [tuple(sorted(r.items())) for r in csv.DictReader(handle)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', help='directory holding train/validation/test.csv')
    parser.add_argument('--against-hub', default=None,
                        help='hub dataset id whose train and test must be reproduced')
    args = parser.parse_args()
    directory = Path(args.directory)
    splits = {}
    for split in SPLITS:
        path = directory/f'{split}.csv'
        if not path.exists():
            print(f'  {split}: MISSING {path}')
            return 1
        splits[split] = rows(path)
        duplicates = len(splits[split]) - len(set(splits[split]))
        print(f'  {split}: {len(splits[split])} rows, {duplicates} internal duplicates')
    failed = any(len(splits[s]) != len(set(splits[s])) for s in SPLITS)
    for left, right in (('train', 'validation'), ('test', 'validation'), ('train', 'test')):
        overlap = len(set(splits[left]) & set(splits[right]))
        print(f'  {left} & {right}: {overlap} shared rows')
        failed = failed or overlap > 0
    if args.against_hub:
        from datasets import load_dataset
        hub = load_dataset(args.against_hub)
        for split in ('train', 'test'):
            published = [tuple(sorted(r.items())) for r in hub[split]]
            local = splits[split]
            same = sum(1 for i in range(min(len(local), len(published)))
                       if local[i] == published[i])
            ok = same == len(published) == len(local)
            print(f'  {split} reproduces {args.against_hub}: {ok} ({same}/{len(published)})')
            failed = failed or not ok
    print('  FAIL' if failed else '  OK')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
