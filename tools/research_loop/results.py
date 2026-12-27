"""The measured side of the graph: the per-run result CSVs under results/.

The Flywheel graph holds what was claimed and concluded; `results/` holds every
evaluation CSV the runs produced (currently ~500 files, far more rows than the
graph has Evidence nodes). The proposer and judge need both: a candidate that
does not know the current best number cannot promise to beat it.

Nothing here writes. One `leaderboard_block` costs a pass over results/*.csv
(~0.1 s) and returns compact markdown.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

# The display names the protocol uses -> the task column the evaluation CSVs write.
TIER0 = ["counting", "multi_recall", "modular_addition", "sorting"]
LABELS = {
    "counting": "counting",
    "multi_recall": "multi-recall",
    "modular_addition": "modular-addition",
    "sorting": "sorting",
    "flip_flop": "flip-flop",
    "fuzzy_recall": "fuzzy-recall",
}
BASELINES = ("transformer", "gated_deltanet", "gated_deltaproduct", "samba", "gru", "lstm")
NAME_RE = re.compile(r"(.+?)_(lr[\d.eE+-]+)_seed(\d+)__(.+)$")


def _parse_name(basename: str) -> dict:
    stem = basename[:-4] if basename.endswith(".csv") else basename
    match = NAME_RE.match(stem)
    if match:
        return {"arch": match.group(1), "lr": match.group(2), "seed": match.group(3)}
    stem2 = stem.split("__", 1)[0]
    return {"arch": stem2, "lr": "", "seed": ""}


def load_rows(repo: Path) -> list[dict]:
    """Every primary_accuracy row in results/*.csv, annotated with arch/lr/seed."""
    rows = []
    for path in sorted((Path(repo) / "results").glob("*.csv")):
        meta = _parse_name(path.name)
        try:
            with path.open(newline="") as handle:
                for raw in csv.DictReader(handle):
                    try:
                        acc = float(raw.get("primary_accuracy"))
                    except (TypeError, ValueError):
                        continue
                    task = (raw.get("task") or "").strip()
                    if not task:
                        continue
                    rows.append({
                        "task": task,
                        "arch": meta["arch"],
                        "lr": meta["lr"],
                        "seed": meta["seed"] or (raw.get("seed") or ""),
                        "primary_accuracy": acc,
                        "token_accuracy": raw.get("token_accuracy") or "",
                        "source": path.name,
                    })
        except (OSError, csv.Error, UnicodeDecodeError):
            continue
    return rows


def best_by_arch(rows: list[dict], task: str) -> list[dict]:
    """Best row per architecture for one task, sorted best first."""
    best: dict[str, dict] = {}
    for row in rows:
        if row["task"] != task:
            continue
        arch = row["arch"]
        if arch not in best or row["primary_accuracy"] > best[arch]["primary_accuracy"]:
            best[arch] = row
    return sorted(best.values(), key=lambda r: r["primary_accuracy"], reverse=True)


def leaderboard_block(repo: Path, top_n: int = 5) -> str:
    """Compact markdown: the best measured arms per tier-0 task.

    One row per architecture (its best seed/LR). These are mostly single-seed
    second-class evidence; the label is explicit so the proposer treats a
    number as a bar to beat, not as a gated result.
    """
    rows = load_rows(repo)
    if not rows:
        return "(no results/*.csv rows found)"
    lines = [
        "Best measured primary accuracy per architecture, from results/*.csv "
        "(one row per arch: its best seed/LR -- mostly single-seed leads; a bar to "
        "beat, not a gated result). Treat a target as the number in the row.",
        "",
    ]
    for task in TIER0:
        ranked = best_by_arch(rows, task)
        if not ranked:
            lines.append(f"### {LABELS.get(task, task)} -- no rows")
            lines.append("")
            continue
        lines.append(f"### {LABELS.get(task, task)} ({len(ranked)} architectures measured)")
        lines.append("| # | arch | primary_acc | lr | seed |")
        lines.append("|---|---|---|---|---|")
        for i, row in enumerate(ranked[:top_n], 1):
            lines.append(
                f"| {i} | {row['arch']} | {row['primary_accuracy']:.4f} "
                f"| {row['lr'] or '-'} | {row['seed'] or '-'} |"
            )
        base = [r for r in ranked if r["arch"] in BASELINES][:3]
        if base:
            lines.append("baselines: " + "; ".join(
                f"{r['arch']} {r['primary_accuracy']:.4f}" for r in base
            ))
        lines.append("")
    return "\n".join(lines).strip()


def best_overall(rows: list[dict], task: str) -> dict | None:
    ranked = best_by_arch(rows, task)
    return ranked[0] if ranked else None
