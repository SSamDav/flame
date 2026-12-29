#!/usr/bin/env python3
"""Commands for the 4-layer stacking sweep (Flywheel H11).

The owner's ask, 2026-12-22: scale the 2-layer lstm+attn hybrid to 4 layers, varying the
order of the mixers:

    lala  LSTM -> attn -> LSTM -> attn
    lgga  LSTM -> GDN  -> GDN  -> attn
    ggla  GDN  -> GDN  -> LSTM -> attn
    ggga  GDN  -> GDN  -> GDN  -> attn

Configs are `configs/hybrid4l_<code>_1M.json`; the layer order is in `mixer_types` and must
agree with `attn.layers` (the config validates that on load).

Design, and why:
  * tier-0 tasks (tools/tier0.py): counting, multi-recall, modular-addition, sorting.
  * lr 1e-2 only -- the LR the 2-layer hybrid won at (D1b/D3). A best-of-sweep would
    inflate, and H6 already showed the sweep maximum is a seed lottery at 4 layers.
  * three seeds (42, 100, 101), because H6 is exactly the failure mode of one seed here:
    precond_gdn_attn_nope_4l hit 0.45 on one seed and 0.0 on the others.
  * no param matching: the four orders differ by ~22% in parameters (118k to 145k), so a
    win is "this order at this budget", not "this order at equal params".

48 runs = 4 orders x 4 tasks x 3 seeds.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tools.tier0 import TIER0_TASKS  # noqa: E402

ORDERS = {
    "lala": ["lstm", "attn", "lstm", "attn"],
    "lgga": ["lstm", "gdn", "gdn", "attn"],
    "ggla": ["gdn", "gdn", "lstm", "attn"],
    "ggga": ["gdn", "gdn", "gdn", "attn"],
}
DEFAULT_SEEDS = "42,100,101"
DEFAULT_LRS = "1e-2"
TEMPLATE = "commands_baselines.txt"


def template_line() -> str:
    for line in (REPO / TEMPLATE).read_text().splitlines():
        if line.strip() and "--model.config" in line:
            return line
    raise SystemExit(f"no usable template in {TEMPLATE}")


def rewrite(line: str, code: str, seed: int, task: str, slug: str, lr: str) -> str:
    out = re.sub(r"--lrs [0-9eE.,+-]+", f"--lrs {lr}", line)
    out = re.sub(r"--job\.dump_folder exp/[^ ]+",
                 f"--job.dump_folder exp/hybrid4l-{code}-seed{seed}-1M-{task}/"
                 "128.seqlen1024.context1024.warmup1250.update1.steps12500.cosine", out)
    out = re.sub(r"--model\.config configs/[^ ]+\.json",
                 f"--model.config configs/hybrid4l_{code}_1M.json", out)
    out = re.sub(r"--training\.dataset zaydzuhri/[a-z0-9-]+", f"--training.dataset zaydzuhri/{slug}", out)
    out = re.sub(r"--training\.seed [0-9]+", f"--training.seed {seed}", out)
    out = re.sub(r"--eval-task [a-z_-]+", f"--eval-task {task}", out)
    out = re.sub(r"--eval-dataset-name zaydzuhri/[a-z0-9-]+", f"--eval-dataset-name zaydzuhri/{slug}", out)
    out = re.sub(r"--eval-results-csv results/[a-z0-9_.-]+",
                 f"--eval-results-csv results/hybrid4l_{code}_lr{lr}_seed{seed}__{slug}.csv", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--orders", default=",".join(ORDERS),
                    help=f"comma-separated subset of {','.join(ORDERS)}")
    ap.add_argument("--tasks", default=",".join(TIER0_TASKS),
                    help="tier-0 task slugs; the run dir uses the underscore form")
    ap.add_argument("--seeds", default=DEFAULT_SEEDS)
    ap.add_argument("--lrs", default=DEFAULT_LRS,
                    help="one value per run; the lr goes in the results CSV name but never "
                         "in the job name, because exp_run_baselines.with_lr() rewrites the "
                         "first /lr[0-9eE.+-]+/ it finds and would eat a '-1' from '-lr1e-3-1M-'")
    ap.add_argument("--out", default="commands_hybrid4l.txt")
    args = ap.parse_args()

    codes = [c.strip() for c in args.orders.split(",") if c.strip()]
    unknown = [c for c in codes if c not in ORDERS]
    if unknown:
        raise SystemExit(f"unknown order(s): {unknown}; known: {list(ORDERS)}")
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    lrs = [l.strip() for l in args.lrs.split(",") if l.strip()]

    base = template_line()
    lines = []
    for lr in lrs:
        for code in codes:
            for seed in seeds:
                for slug in tasks:
                    task = slug.replace("-", "_")
                    lines.append(rewrite(base, code, seed, task, slug, lr))
    dest = REPO / args.out
    dest.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} commands -> {dest}  ({len(codes)} orders x {len(tasks)} tasks "
          f"x {len(seeds)} seeds x {len(lrs)} lr)")


if __name__ == "__main__":
    main()
