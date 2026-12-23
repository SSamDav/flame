#!/usr/bin/env python3
"""The C experiment: does attention reading the pre-LSTM residual beat reading the post-LSTM one?

Graph node `3f80e2cc` (Parallel LSTM and causal attention). One LSTM and one full causal NoPE
attention mixer; the single change is what the attention reads:

    u = x + LSTM(N1(x))
    serial   output = u + Attention(N2(u))
    parallel output = u + Attention(N2(x))

Zero parameter difference by design, so the pairing is exact. Same template, same LRs, same
selection rule as every other arm we run: `--lrs` swept one LR per command and the run chosen
by lowest validation loss, so the two arms are compared under one procedure.

2 arms x 4 tier-0 tasks x 3 LRs x seed 42 = 24 runs. Both arms are run fresh in the same batch:
the node requires *concurrent* serial controls, and the serial arm shares no results with the
earlier LR-control runs (different job names, different result CSVs) so nothing is clobbered.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tools.tier0 import TIER0_TASKS  # noqa: E402

ARMS = (
    ("serial", "configs/lstm_attn_nope_2l_1M.json"),
    ("parallel", "configs/lstm_attn_nope_2l_parallel_1M.json"),
)
LRS = ("1e-2", "1e-3", "1e-4")
SEEDS = (42,)
TEMPLATE = "commands_baselines.txt"
DEST = "commands_parallel_fusion.txt"


def template_line() -> str:
    for line in (REPO / TEMPLATE).read_text().splitlines():
        if line.strip() and "--model.config" in line:
            return line
    raise SystemExit(f"no usable template in {TEMPLATE}")


def rewrite(line: str, arm: str, config: str, seed: int, lr: str, slug: str) -> str:
    task = slug.replace("-", "_")
    out = re.sub(r"--lrs [0-9eE.,+-]+", f"--lrs {lr}", line)
    # No lr in the job name: exp_run_baselines.with_lr() rewrites the first match of
    # /lr[0-9eE.+-]+/ in the folder, so "-lr1e-2-1M-" would lose its "-1". Left out, the lr is
    # appended to the version dir as ".lr<lr>".
    out = re.sub(r"--job\.dump_folder exp/[^ ]+",
                 f"--job.dump_folder exp/lstm-attn-nope-2l-{arm}-seed{seed}-1M-{slug}/"
                 "128.seqlen1024.context1024.warmup1250.update1.steps12500.cosine", out)
    out = re.sub(r"--model\.config configs/[^ ]+\.json", f"--model.config {config}", out)
    out = re.sub(r"--training\.dataset zaydzuhri/[a-z0-9-]+", f"--training.dataset zaydzuhri/{slug}", out)
    out = re.sub(r"--training\.seed [0-9]+", f"--training.seed {seed}", out)
    out = re.sub(r"--eval-task [a-z_-]+", f"--eval-task {task}", out)
    out = re.sub(r"--eval-dataset-name zaydzuhri/[a-z0-9-]+", f"--eval-dataset-name zaydzuhri/{slug}", out)
    out = re.sub(r"--eval-results-csv results/[a-z0-9_.-]+",
                 f"--eval-results-csv results/lstm_attn_nope_2l_{arm}_lr{lr}_seed{seed}__{slug}.csv", out)
    return out


def main() -> None:
    base = template_line()
    lines = [rewrite(base, arm, config, seed, lr, slug)
             for arm, config in ARMS for seed in SEEDS for lr in LRS for slug in TIER0_TASKS]
    (REPO / DEST).write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} commands -> {DEST}  ({len(ARMS)} arms x {len(TIER0_TASKS)} tasks "
          f"x {len(LRS)} LRs x {len(SEEDS)} seed)")


if __name__ == "__main__":
    main()
