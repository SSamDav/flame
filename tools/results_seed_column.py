"""Add a `seed` column to results/*.csv, derived from the run directory name.

The eval writer (tasklets/evaluate.py) does not know which seed a run used, so
the column has to be recovered from the run path: exp/<arch>-seed<S>-... -> S,
and the un-seeded sweep runs -> empty string.  Idempotent: rerunning it on an
already-fixed file leaves the bytes unchanged, and duplicate rows (same path,
same accuracy) are collapsed to the last occurrence.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
SEED_RE = re.compile(r"-seed(\d+)-")


def seed_of(run_path: str) -> str:
    match = SEED_RE.search(run_path)
    return match.group(1) if match else ""


def fix(path: Path) -> tuple[int, int]:
    with path.open(newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return 0, 0
    header, body = rows[0], rows[1:]
    if "seed" in header:
        return len(body), 0
    seen: dict[tuple, list[str]] = {}
    for row in body:
        if not row:
            continue
        key = (row[0], row[-1])
        seen[key] = row
    rows = list(seen.values())
    rows.sort(key=lambda r: (seed_of(r[0]) or "0", r[0]))
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header + ["seed"])
        for row in rows:
            writer.writerow(row + [seed_of(row[0])])
    return len(rows), len(body) - len(rows)


def main() -> int:
    total = 0
    for path in sorted(RESULTS.glob("*.csv")):
        if path.name == "best_lr.csv":
            continue
        rows, dropped = fix(path)
        total += rows
        print(f"{path.name:48s} {rows:3d} rows" + (f"  (-{dropped} dup)" if dropped else ""))
    print(f"{total} rows total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
