#!/usr/bin/env python3
"""Run a commands file, select the LR per arm/task/seed by lowest final validation loss, evaluate it.

`exp_run_baselines select` does the selection but writes every result to results/{arch}__{task}.csv,
which would clobber the screening CSVs of the same architecture. This driver writes one CSV per
(arm, task, seed) under a caller-supplied prefix instead, and records the selection it made, so a
seed-level paired table can be rebuilt without re-reading TensorBoard.

Selection is D8's rule (`3caeb863`): lowest final validation loss, ties to the lower LR -- the same
rule every arm uses. It is *not* best-of-test; the sweep evaluates all three LRs and picking the
highest test score would be selection on the test set.

Usage: python3 tools/run_and_eval_sweep.py --commands-file X --prefix Y [--no-run]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tools.exp_run_baselines import combos, tb_values, validation_loss, with_lr  # noqa: E402

PY = str(REPO / ".venv" / "bin" / "python")
LOG_DIR = Path("/tmp/opencode")


def evaluate(prefix: str, c: dict, seed: str, lr: str, best: Path, out_csv: str) -> None:
    pairs = c["pairs"]
    conv = (f"{PY} -m tools.with_sdpa flame.utils.convert_dcp_to_hf --path {best} --step -1 "
            f"--config {pairs['--model.config']} --tokenizer {pairs['--model.tokenizer_path']}")
    ev = (f"{PY} -m tools.with_sdpa tasklets.evaluate --model-name {best} "
          f"--task {pairs['--eval-task']} --dataset-name {pairs['--eval-dataset-name']} "
          f"--split {pairs.get('--eval-split', 'test')} "
          f"--batch-size {pairs.get('--eval-batch-size', '16')} "
          f"--device {pairs.get('--eval-device', 'cuda')} "
          f"--dtype {pairs.get('--eval-dtype', 'bfloat16')} --results-csv {out_csv}")
    for name, cmd in (("convert", conv), ("eval", ev)):
        log = LOG_DIR / f"{prefix}-{c['arch']}-{c['task']}-seed{seed}-{name}.log"
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with log.open("w") as fh:
            rc = subprocess.call(["bash", "-c", cmd], cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)
        print(f"      {name} exit={rc} log={log}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commands-file", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--no-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if not args.no_run:
        rc = subprocess.call([PY, "-m", "tools.exp_run_baselines", "run",
                              "--commands-file", args.commands_file], cwd=REPO)
        print(f"runs exit={rc}", flush=True)

    rows = []
    for c in combos(args.commands_file, args.limit):
        seed = c["pairs"]["--training.seed"]
        scored = []
        for lr in c["lrs"]:
            run_dir = REPO / with_lr(c["dump_folder"], lr)
            if not run_dir.exists():
                print(f"  {c['arch']}/{c['task']}/seed{seed} lr{lr}: no run folder", flush=True)
                continue
            try:
                val, _ = validation_loss(tb_values(run_dir))
            except Exception as exc:
                print(f"  {c['arch']}/{c['task']}/seed{seed} lr{lr}: unreadable ({type(exc).__name__})",
                      flush=True)
                continue
            if val is None:
                print(f"  {c['arch']}/{c['task']}/seed{seed} lr{lr}: no validation loss", flush=True)
                continue
            scored.append((val, lr, run_dir))
        if not scored:
            continue
        val, lr, best = min(scored)
        print(f"  {c['arch']}/{c['task']}/seed{seed}: lr={lr} validation/loss={val:.6f}", flush=True)
        # The arm belongs in the name: without it two arms under one prefix write to the same
        # file, which then holds two models, and research/evaluate.aggregate refuses a file
        # that is not exactly one row (results/pathrep_lr1e-3_seed201__counting.csv was this).
        out_csv = f"results/{args.prefix}_{c['arch']}_lr{lr}_seed{seed}__{c['task']}.csv"
        evaluate(args.prefix, c, seed, lr, best, out_csv)
        rows.append({"arch": c["arch"], "task": c["task"], "seed": seed, "lr": lr,
                     "validation/loss": val, "run": str(best), "results_csv": out_csv})

    out = REPO / "results" / f"{args.prefix}_selection.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"{len(rows)} arm/task/seed combos -> {out}", flush=True)


if __name__ == "__main__":
    main()
