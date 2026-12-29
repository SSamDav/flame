#!/usr/bin/env python3
"""Generate the paper-independent baseline commands for the 9 tasks the suite never covered.

Why: the paper reports a best-of-3-LR run with no seeds and no error bars, so its numbers
cannot be a control. To say whether `sorting` (0.0013) and `counting` (0.3838) are hard for
everyone or specific to lstm+attn, each needs our own run at the same budget.

archs: transformer (attention-only), lstm_2l (recurrent-only), gated_deltanet (paper's
linear-attention family). lrs: 1e-2 only, the hybrid winner's LR (D1b/D3), so the comparison
is same-budget; a per-arch LR sweep is exactly what inflates the paper's numbers. seed 42.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

TASKS = [
    ("anbncn_language", "anbncn-language"),
    ("counting", "counting"),
    ("dyck_language", "dyck-language"),
    ("full_copy", "full-copy"),
    ("memorization", "memorization"),
    ("permutation_composition", "permutation-composition"),
    ("reverse_copy", "reverse-copy"),
    ("single_stack_ops", "single-stack-ops"),
    ("sorting", "sorting"),
]

ARCHS = {
    "transformer": ("commands_baselines.txt", "configs/transformer_1M.json", "transformer"),
    "gated_deltanet": ("commands_baselines.txt", "configs/gated_deltanet_1M.json", "gated-deltanet"),
    "lstm_2l": ("commands_d1_lstm_gru.txt", "configs/lstm_2l_1M.json", "lstm-2l-seed42"),
}

LR = "1e-2"
LR_SWEEP = re.compile(r"--lrs [0-9eE.,+-]+")


def template(path: str, marker: str) -> str:
    for line in (REPO / path).read_text().splitlines():
        if line.strip() and marker in line:
            return line
    raise SystemExit(f"no template line with {marker!r} in {path}")


def rewrite(line: str, task: str, slug: str, cfg: str, prefix: str) -> str:
    out = LR_SWEEP.sub(f"--lrs {LR}", line)
    out = re.sub(r"--job\.dump_folder exp/[^ ]+",
                 f"--job.dump_folder exp/{prefix}-1M-{task}/"
                 "128.seqlen1024.context1024.warmup1250.update1.steps12500.cosine", out)
    out = re.sub(r"--model\.config configs/[^ ]+\.json", f"--model.config {cfg}", out)
    out = re.sub(r"--training\.dataset zaydzuhri/[a-z0-9-]+", f"--training.dataset zaydzuhri/{slug}", out)
    out = re.sub(r"--training\.seed [0-9]+", "--training.seed 42", out)
    out = re.sub(r"--eval-task [a-z_-]+", f"--eval-task {task}", out)
    out = re.sub(r"--eval-dataset-name zaydzuhri/[a-z0-9-]+", f"--eval-dataset-name zaydzuhri/{slug}", out)
    out = re.sub(r"--eval-results-csv results/[a-z0-9_-]+\.csv",
                 "--eval-results-csv results/cover9_baselines.csv", out)
    return out


def main() -> None:
    lines: list[str] = []
    for arch, (src, cfg, prefix) in ARCHS.items():
        if arch == "lstm_2l":
            base = template(src, "--model.config configs/lstm_1M.json")
        else:
            base = template(src, "--model.config " + cfg)
        for task, slug in TASKS:
            lines.append(rewrite(base, task, slug, cfg, prefix))
    dest = REPO / "commands_cover9_baselines.txt"
    dest.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} commands -> {dest}")


if __name__ == "__main__":
    main()
