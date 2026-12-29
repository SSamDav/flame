#!/usr/bin/env python3
"""Report results CSVs that do not hold exactly one row, and why.

research/evaluate.aggregate wants exactly one row per (task, model) CSV and fails closed
otherwise, and research/tasklets_runner.py refuses a scored file that is not one row. A
file with several rows is therefore unscoreable. Two causes, and they need different
answers:

  distinct models  -- two arms or two seeds were written to one name. Splitting the file
                      by model_name is mechanical and loses nothing.
  one model, n rows -- the same model was evaluated more than once. Which row stands is a
                      scientific decision (and if the rows differ only by learning rate,
                      picking the best one is selection on the test set, which D8 forbids).

    python tools/verify_results_csvs.py            # report
    python tools/verify_results_csvs.py --strict   # exit 1 if any file is not one row
"""
import argparse
import csv
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', nargs='?', default='results')
    parser.add_argument('--strict', action='store_true')
    args = parser.parse_args()
    directory = Path(args.directory)
    distinct, repeated, total = [], [], 0
    for path in sorted(directory.glob('*__*.csv')):
        total += 1
        with open(path, newline='') as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) == 1:
            continue
        names = [r.get('model_name', '') for r in rows]
        (distinct if len(set(names)) == len(names) else repeated).append((path, rows))
    print(f'  {total} CSVs in {directory}/')
    print(f'  exactly one row: {total - len(distinct) - len(repeated)}')
    print(f'  distinct models in one file: {len(distinct)}')
    for path, rows in distinct:
        print(f'    {path.name}: {len(rows)} rows, {len({r["model_name"] for r in rows})} distinct')
    print(f'  same model repeated (needs a decision): {len(repeated)}')
    for path, rows in repeated:
        print(f'    {path.name}: {len(rows)} rows, {len({r["model_name"] for r in rows})} distinct')
    return 1 if (args.strict and (distinct or repeated)) else 0


if __name__ == '__main__':
    sys.exit(main())
