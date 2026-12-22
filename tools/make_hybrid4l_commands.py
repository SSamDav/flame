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
SEEDS = (42, 100, 101)
LR = "1e-2"
TEMPLATE = "commands_baselines.txt"


def template_line() -> str:
    for line in (REPO / TEMPLATE).read_text().splitlines():
        if line.strip() and "--model.config" in line:
            return line
    raise SystemExit(f"no usable template in {TEMPLATE}")


def rewrite(line: str, code: str, seed: int, task: str, slug: str) -> str:
    out = re.sub(r"--lrs [0-9eE.,+-]+", f"--lrs {LR}", line)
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
                 f"--eval-results-csv results/hybrid4l_{code}_lr{LR}_seed{seed}__{slug}.csv", out)
    return out


def main() -> None:
    base = template_line()
    lines = []
    for code in ORDERS:
        for seed in SEEDS:
            for slug in TIER0_TASKS:
                task = slug.replace("-", "_")
                lines.append(rewrite(base, code, seed, task, slug))
    dest = REPO / "commands_hybrid4l.txt"
    dest.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} commands -> {dest}  (4 orders x {len(TIER0_TASKS)} tasks x {len(SEEDS)} seeds)")


if __name__ == "__main__":
    main()
