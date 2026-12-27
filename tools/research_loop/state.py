"""What the loop proposed before, and what happened to it.

`tools/research_loop/out/` keeps every batch; `state.json` keeps the accepted
ones (candidate -> Flywheel node). Both are read before a new batch so the
proposer does not re-propose what was already judged, and the judge knows which
ideas are already in flight.
"""

from __future__ import annotations

import json
from pathlib import Path

STATE_NAME = "state.json"


def state_path(repo: Path) -> Path:
    return Path(repo) / "tools" / "research_loop" / STATE_NAME


def load_state(repo: Path) -> dict:
    path = state_path(repo)
    if not path.exists():
        return {"accepted": []}
    try:
        data = json.loads(path.read_text())
    except Exception:  # noqa: BLE001 - a corrupt ledger is an empty ledger
        return {"accepted": []}
    data.setdefault("accepted", [])
    return data


def save_state(repo: Path, state: dict) -> None:
    path = state_path(repo)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n")


def is_accepted(repo: Path, batch: str, candidate_id: str) -> dict | None:
    for item in load_state(repo).get("accepted") or []:
        if item.get("batch") == batch and item.get("candidate_id") == candidate_id:
            return item
    return None


def mark_accepted(repo: Path, batch: str, candidate_id: str, node_id: str, title: str) -> None:
    state = load_state(repo)
    if is_accepted(repo, batch, candidate_id):
        return
    state.setdefault("accepted", []).append({
        "batch": batch,
        "candidate_id": candidate_id,
        "node_id": node_id,
        "title": title,
    })
    save_state(repo, state)


def prior_batches(repo: Path) -> list[dict]:
    """Every staged batch, newest first, with its candidates and judge verdicts."""
    out_root = Path(repo) / "tools" / "research_loop" / "out"
    if not out_root.is_dir():
        return []
    batches = []
    for directory in sorted((d for d in out_root.iterdir() if d.is_dir()), reverse=True):
        cand_path = directory / "candidates.json"
        if not cand_path.exists():
            continue
        try:
            payload = json.loads(cand_path.read_text())
        except Exception:  # noqa: BLE001
            continue
        candidates = payload.get("candidates") or []
        scores = {}
        ranking_path = directory / "ranking.json"
        if ranking_path.exists():
            try:
                ranking = json.loads(ranking_path.read_text())
                for row in ranking.get("rows") or []:
                    scores[str(row.get("id"))] = row
            except Exception:  # noqa: BLE001
                pass
        batches.append({"batch": directory.name, "candidates": candidates, "scores": scores})
    return batches


def prior_block(repo: Path, limit: int = 40) -> str:
    """Markdown for the proposer and judge: every candidate proposed so far."""
    batches = prior_batches(repo)
    if not batches:
        return "(no earlier proposal batches)"
    lines = []
    for batch in batches:
        stamp = batch["batch"]
        score_map = batch["scores"]
        for candidate in batch["candidates"]:
            cid = str(candidate.get("id") or "?")
            score = score_map.get(cid)
            tag = ""
            if score is not None:
                kept = "kept" if score.get("survives") else "dropped"
                tag = f" [{kept}, total {score.get('total')}]"
            accepted = is_accepted(repo, stamp, cid)
            if accepted:
                tag += f" [ACCEPTED as {accepted.get('node_id', '')[:8]}]"
            claim = " ".join(str(candidate.get("claim") or "").split())
            lines.append(f"- {stamp} {cid}{tag}: {claim[:240]}")
    if not lines:
        return "(no earlier candidates)"
    shown = lines[-limit:]
    if len(lines) > limit:
        shown.insert(0, f"(showing the last {limit} of {len(lines)} prior candidates)")
    return "\n".join(shown)
