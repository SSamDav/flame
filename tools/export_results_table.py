#!/usr/bin/env python3
"""Consolidate the per-run results CSVs into one long table, for the Flywheel.

Each `results/*.csv` holds the metrics of one evaluation (a few hold a whole seed sweep).
The per-file row is kept as-is and only annotated, so nothing is collapsed: `source_csv`
and `run_dir` are the traceability keys back to the run that produced it.

    python -m tools.export_results_table --glob 'results/hybrid4l_*.csv' --out /tmp/x.csv
    python -m tools.export_results_table --out /tmp/all.csv
"""
from __future__ import annotations

import argparse
import csv
import glob as globmod
import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = ["source_csv", "run_dir", "arch", "lr", "seed", "task", "primary_metric",
          "primary_accuracy", "token_accuracy", "exact_match_accuracy", "num_samples"]


def parse_name(basename: str) -> dict:
    stem = basename[:-4]
    out = {"arch": "", "lr": "", "seed": ""}
    m = re.match(r"(.+?)_(lr[\d.eE+-]+)_seed(\d+)__(.+)$", stem)
    if m:
        out.update(arch=m.group(1), lr=m.group(2), seed=m.group(3))
    else:
        m = re.match(r"(.+?)__(.+)$", stem)
        if m:
            out["arch"] = m.group(1)
    return out


def rows_for(path: str) -> list[dict]:
    meta = parse_name(os.path.basename(path))
    out = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            run = r.get("model_name", "")
            if run.startswith(REPO + os.sep):
                run = run[len(REPO) + 1:]
            out.append({
                "source_csv": os.path.relpath(path, REPO),
                "run_dir": run,
                "arch": meta["arch"],
                "lr": meta["lr"],
                "seed": meta["seed"],
                "task": r.get("task", ""),
                "primary_metric": r.get("primary_metric", ""),
                "primary_accuracy": r.get("primary_accuracy", ""),
                "token_accuracy": r.get("token_accuracy", ""),
                "exact_match_accuracy": r.get("exact_match_accuracy", ""),
                "num_samples": r.get("num_samples", ""),
            })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="results/*.csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    paths = sorted(globmod.glob(os.path.join(REPO, args.glob)))
    rows = [r for p in paths for r in rows_for(p)]
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(paths)} ficheiros -> {len(rows)} linhas -> {args.out}")


if __name__ == "__main__":
    main()
