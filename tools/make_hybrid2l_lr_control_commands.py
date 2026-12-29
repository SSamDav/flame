#!/usr/bin/env python3
"""LR control for the depth claim: the 2-layer lstm+attn hybrid across the LR sweep.

H11 (`Evidence: H11 4-layer mixer orders`) reports that depth unlocks sorting: `lala`
(LSTM->attn->LSTM->attn) reaches 0.4790 where the 2-layer `lstm_attn_nope_2l` (LSTM->attn)
sits at 0.0013. Both were measured at lr 1e-2, while the baselines they are read against are
best-of-3-LR -- and LR demonstrably dominates here (transformer 0.3913 -> 0.7748 on counting
from 1e-2 to 1e-3). So the control has to be run at the same LRs, or the claim is unfalsified.

2 tasks (counting, sorting) x 3 LRs x 3 seeds = 18 runs; 16 are new (seed 42 at 1e-2 on both
tasks already exists). The 1e-2 runs for seeds 100/101 are included so the control is a median
of 3 seeds like H11, instead of a single seed compared against a median.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

CONFIG = "configs/lstm_attn_nope_2l_1M.json"
JOB = "lstm-attn-nope-2l"
TASKS = ("counting", "sorting")          # the tasks the claim is about
LRS = ("1e-2", "1e-3", "1e-4")
SEEDS = (42, 100, 101)
TEMPLATE = "commands_baselines.txt"
DEST = "commands_hybrid2l_lr_control.txt"


def template_line() -> str:
    for line in (REPO / TEMPLATE).read_text().splitlines():
        if line.strip() and "--model.config" in line:
            return line
    raise SystemExit(f"no usable template in {TEMPLATE}")


def rewrite(line: str, seed: int, lr: str, slug: str) -> str:
    task = slug.replace("-", "_")
    out = re.sub(r"--lrs [0-9eE.,+-]+", f"--lrs {lr}", line)
    # No lr in the job name: exp_run_baselines.with_lr() rewrites the first match of
    # /lr[0-9eE.+-]+/ in the folder, and "-lr1e-2-1M-" would lose its "-1" to that regex.
    # Leaving the lr out makes it append ".lr<lr>" to the version dir instead, as H11 did.
    out = re.sub(r"--job\.dump_folder exp/[^ ]+",
                 f"--job.dump_folder exp/{JOB}-seed{seed}-1M-{slug}/"
                 "128.seqlen1024.context1024.warmup1250.update1.steps12500.cosine", out)
    out = re.sub(r"--model\.config configs/[^ ]+\.json", f"--model.config {CONFIG}", out)
    out = re.sub(r"--training\.dataset zaydzuhri/[a-z0-9-]+", f"--training.dataset zaydzuhri/{slug}", out)
    out = re.sub(r"--training\.seed [0-9]+", f"--training.seed {seed}", out)
    out = re.sub(r"--eval-task [a-z_-]+", f"--eval-task {task}", out)
    out = re.sub(r"--eval-dataset-name zaydzuhri/[a-z0-9-]+", f"--eval-dataset-name zaydzuhri/{slug}", out)
    out = re.sub(r"--eval-results-csv results/[a-z0-9_.-]+",
                 f"--eval-results-csv results/lstm_attn_nope_2l_lr{lr}_seed{seed}__{slug}.csv", out)
    return out


def main() -> None:
    base = template_line()
    lines = []
    for seed in SEEDS:
        for lr in LRS:
            for slug in TASKS:
                if (seed, lr) == (42, "1e-2"):
                    continue        # already run (old job name carries the lr); CSVs exist
                lines.append(rewrite(base, seed, lr, slug))
    (REPO / DEST).write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} commands -> {DEST}  ({len(TASKS)} tasks x {len(LRS)} LRs x {len(SEEDS)} seeds)")


if __name__ == "__main__":
    main()
