#!/usr/bin/env python3
"""The PaTH replication: PaTH vs its paired Transformer on fresh seeds 201-203.

Graph node `272673e2` (PaTH -> PaTH improves sorting over a two-layer Transformer). The tier-0
screen on seed 42 passed on sorting (+0.3430) and left every guardrail inside the run-to-run
noise, so D9 (`4358be03`) records that the guardrails are undecided, not preserved. The node's
own primary decision asks for the paired medians on three fresh seeds -- that is this run.

Seeds 201, 202, 203 are the node's own ("Evaluate the final checkpoints on fresh paired seeds
201, 202, 203"), not ones I picked. The node also asks for 10 fresh paired seeds (204-213)
before any modular_addition success-rate claim; that is a separate, later run.

Selection follows D8 (`3caeb863`): the ordinary template and the same rule as every other arm,
lowest final validation loss over the LR sweep. The node's recipe section instead asks for a
held-out last-3,000-rows-of-train split with early stopping off; D8 ruled against building that,
so these results are test-selected and must not be reported as validation-selected.

Usage: python3 tools/make_path_replication_commands.py [--out commands_path_replication.txt]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tools.make_baseline_commands import rewrite as rewrite_dataset  # noqa: E402
from tools.tier0 import TIER0_TASKS  # noqa: E402

ARCHS = ("path_attn", "transformer")
SEEDS = (201, 202, 203)
SLUG = {a: a.replace("_", "-") for a in ARCHS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="commands.txt")
    ap.add_argument("--out", default="commands_path_replication.txt")
    args = ap.parse_args()

    wanted = {f"configs/{a}_1M.json" for a in ARCHS}
    tasks = {t.replace("_", "-") for t in TIER0_TASKS}
    out = []
    for line in Path(args.source).read_text().splitlines():
        if not line.strip():
            continue
        config = next((c for c in wanted if f"--model.config {c}" in line), None)
        if config is None:
            continue
        task = re.search(r"--eval-dataset-name \S*/([a-z\-]+)", line).group(1)
        if task not in tasks:
            continue
        arch = Path(config).stem.removesuffix("_1M")
        base = rewrite_dataset(line)
        for seed in SEEDS:
            s = re.sub(r"--job\.dump_folder exp/[^ ]+",
                       f"--job.dump_folder exp/pathrep-{SLUG[arch]}-seed{seed}-1M-{task}/"
                       "128.seqlen1024.context1024.warmup1250.update1.steps12500.cosine", base)
            s = re.sub(r"--training\.seed [0-9]+", f"--training.seed {seed}", s)
            out.append(s)
    Path(args.out).write_text("\n".join(out) + "\n")
    print(f"{len(out)} commands -> {args.out}  ({len(ARCHS)} archs x {len(SEEDS)} seeds x "
          f"{len(tasks)} tasks = {len(out) * 3} runs)")


if __name__ == "__main__":
    main()
