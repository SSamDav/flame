"""Filter commands.txt down to the baseline subset and make it runnable here.

The paper's own harness (commands.py) emits 25 architectures x 16 tasks = 400
architecture-task commands, each of which train_lr_sweep_best.sh runs once per learning
rate (1e-4, 1e-3, 1e-2) -> 1,200 runs. That is the paper's full grid.

This script keeps only the architecture families we actually need as baselines for the
current candidates, and rewrites the two absolute paths the paper's commands assume:

  * `--training.dataset /workspace/.cache/zaydzuhri___<task>/default` -> the public hub id
    `zaydzuhri/<task>` (verified to exist for flip-flop and multi-recall on 2026-12-19);
    the tasklets data backend calls `load_dataset(path=dataset, ...)`, so a hub id is valid
    and the local HF cache handles the rest.
  * `--job.dump_folder exp/...` is left relative to the repo root on purpose.

Everything else -- LR grid, 12,500 steps, batch 128, seq 1024, warmup 1,250, lr_min 0.1,
seed 42, eval args -- is copied verbatim from the paper's commands, because reproducing
them is the point.

Usage: python3 tools/make_baseline_commands.py [--archs a,b,c] [--out commands_baselines.txt]
"""
import argparse
import re
import sys
from pathlib import Path

# H4's linear core, H5's linear core, the pure-attention reference, and the only hybrid the
# paper itself evaluates. Anything else is a cost with no comparison value for us right now.
DEFAULT_ARCHS = ["transformer", "gated_deltanet", "gated_deltaproduct", "samba"]

# Tier-0 tasks come from the shared list (graph node `Protocol: two-tier screening`),
# so the baseline and candidate generators cannot drift apart. Changed 2026-12-22: flip-flop
# out (saturated in 14/15 architectures), counting in.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tier0 import TIER0_TASKS  # noqa: E402

PATTERN = re.compile(r"--training\.dataset /workspace/\.cache/zaydzuhri___([a-z\-]+)/default")


def rewrite(line: str) -> str:
    match = PATTERN.search(line)
    if match is None:
        return line
    task = match.group(1)
    return PATTERN.sub(f"--training.dataset zaydzuhri/{task}", line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="commands.txt")
    ap.add_argument("--out", default="commands_baselines.txt")
    ap.add_argument("--archs", default=",".join(DEFAULT_ARCHS))
    # Tier-0 tasks from the screening protocol. Pass "all" to keep the paper's full 16.
    ap.add_argument("--tasks", default=",".join(TIER0_TASKS))
    args = ap.parse_args()

    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    arch_configs = {f"configs/{a}_1M.json" for a in archs}
    wanted_tasks = None if args.tasks.strip() == "all" else {
        t.strip().replace("_", "-") for t in args.tasks.split(",") if t.strip()
    }

    kept, tasks = [], set()
    for line in Path(args.source).read_text().splitlines():
        if not line.strip():
            continue
        if not any(f"--model.config {name}" in line for name in arch_configs):
            continue
        if wanted_tasks is not None:
            tm = re.search(r"--eval-dataset-name \S*/([a-z\-]+)", line)
            if not tm or tm.group(1) not in wanted_tasks:
                continue
        out = rewrite(line)
        kept.append(out)
        m = re.search(r"--eval-dataset-name (\S+)", out)
        if m:
            tasks.add(m.group(1).split("/")[-1])

    Path(args.out).write_text("\n".join(kept) + "\n")
    print(f"{len(kept)} architecture-task commands = {len(archs)} archs x {len(tasks)} tasks")
    print(f"x 3 learning rates = {len(kept) * 3} training runs")
    all_tasks = set(re.findall(r"zaydzuhri___([a-z\-]+)/default", Path(args.source).read_text()))
    if wanted_tasks is None:
        print("tasks not covered:", sorted(all_tasks - tasks) or "none (all 16)")
    else:
        print("requested tasks:", sorted(wanted_tasks), "| missing from source:",
              sorted(wanted_tasks - all_tasks) or "none")


if __name__ == "__main__":
    main()
