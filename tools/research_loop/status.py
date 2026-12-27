"""One screen of where the research loop stands, and what to do next.

Reads the Flywheel graph, the batch directories under tools/research_loop/out/
and the results table. Prints the real queue (hypothesis claims tagged `open`,
standing rules excluded), what is staged but not judged, what is accepted but
has no evidence yet, and the current measured best per tier-0 task.

    python3 tools/research_loop/status.py
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

try:
    from . import graph, results, state
except ImportError:  # run directly
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import graph
    import results
    import state


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".", help="flame repo root (default: cwd)")
    ap.add_argument("--refresh", action="store_true", help="ignore the graph cache")
    ap.add_argument("--json", action="store_true", help="machine-readable summary")
    return ap.parse_args()


def latest_batch(repo: pathlib.Path) -> dict | None:
    out_root = repo / "tools" / "research_loop" / "out"
    dirs = sorted((d for d in out_root.iterdir() if d.is_dir() and (d / "candidates.json").exists()),
                  reverse=True)
    if not dirs:
        return None
    directory = dirs[0]
    payload = json.loads((directory / "candidates.json").read_text())
    info = {
        "batch": directory.name,
        "candidates": len(payload.get("candidates") or []),
        "judged": (directory / "ranking.json").exists(),
        "survivors": [],
    }
    top_path = directory / "top.json"
    if top_path.exists():
        top = json.loads(top_path.read_text())
        info["survivors"] = [
            {"id": (s.get("candidate") or {}).get("id"),
             "claim": (s.get("candidate") or {}).get("claim"),
             "total": (s.get("score") or {}).get("total"),
             "accepted": state.is_accepted(repo, directory.name, (s.get("candidate") or {}).get("id"))}
            for s in top.get("survivors") or []
        ]
    return info


def main() -> int:
    args = parse_args()
    repo = pathlib.Path(args.repo).resolve()
    nodes = graph.snapshot(repo, cache_path=repo / "tools" / "research_loop" / ".cache" / "graph.json",
                           refresh=args.refresh)
    queue = graph.open_hypotheses(nodes)
    standing_open = [
        n for n in nodes
        if "open" in n.tags and n.kind in graph.STANDING_KINDS
    ]
    untagged = [n for n in nodes if not n.tags]
    hypotheses = [n for n in nodes if n.is_hypothesis]
    with_verdict = [n for n in hypotheses if set(n.tags) & {"supported", "rejected", "needs-replication"}]
    accepted = state.load_state(repo).get("accepted") or []
    accepted_pending = [
        a for a in accepted
        if any(n.node_id == a.get("node_id") and "open" in n.tags for n in nodes)
    ]
    latest = latest_batch(repo)
    summary = {
        "nodes": len(nodes),
        "hypotheses": len(hypotheses),
        "open_queue": [{"id": n.node_id, "title": n.title, "updated": n.updated_at[:10]} for n in queue],
        "standing_rules_open": len(standing_open),
        "untagged_nodes": len(untagged),
        "accepted_awaiting_evidence": accepted_pending,
        "latest_batch": latest,
    }
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    print("RESEARCH LOOP STATUS")
    print(f"graph: {len(nodes)} nodes, {len(hypotheses)} hypotheses "
          f"({len(with_verdict)} with a verdict tag), {len(untagged)} untagged nodes")
    print()
    print(f"OPEN QUEUE ({len(queue)} hypothesis claims; standing rules excluded)")
    if not queue:
        print("  (empty -- propose a new batch)")
    for node in queue[:15]:
        print(f"  {node.node_id[:8]}  {node.updated_at[:10] or '?'}  {node.title[:92]}")
    if len(queue) > 15:
        print(f"  ... and {len(queue) - 15} more")
    print()
    print(f"STANDING RULES tagged open (constrain novelty, not the queue): {len(standing_open)}")
    for node in standing_open:
        print(f"  {node.node_id[:8]}  ({node.kind}) {node.title[:84]}")
    print()
    print("ACCEPTED CANDIDATES awaiting evidence")
    if accepted_pending:
        for item in accepted_pending:
            print(f"  {item.get('node_id', '')[:8]}  {item.get('title', '')[:88]}")
    else:
        print("  (none)")
    print()
    print("LATEST PROPOSAL BATCH")
    if latest is None:
        print("  (no batch under tools/research_loop/out)")
    else:
        print(f"  {latest['batch']}: {latest['candidates']} candidate(s), "
              f"{'judged' if latest['judged'] else 'NOT judged yet'}")
        for s in latest["survivors"]:
            state_txt = f"accepted as {s['accepted']['node_id'][:8]}" if s.get("accepted") else "awaiting accept"
            print(f"    {s['id']} total {s['total']}: {str(s['claim'])[:78]} [{state_txt}]")
    print()
    print("LEADERBOARD (best measured per tier-0 task)")
    rows = results.load_rows(repo)
    for task in results.TIER0:
        best = results.best_overall(rows, task)
        if best:
            print(f"  {results.LABELS.get(task, task):<16} {best['primary_accuracy']:.4f}  "
                  f"{best['arch']} ({best['lr'] or '?'}, seed {best['seed'] or '?'})")
        else:
            print(f"  {results.LABELS.get(task, task):<16} (no rows)")
    print()
    print("NEXT ACTION")
    if latest and latest["judged"] and latest["survivors"] and not any(s.get("accepted") for s in latest["survivors"]):
        ids = ", ".join(str(s["id"]) for s in latest["survivors"])
        print(f"  review top.json ({latest['batch']}), then: accept.py --from "
              f"tools/research_loop/out/{latest['batch']} --id <{ids}> --apply")
    elif accepted_pending:
        print(f"  run and record evidence for {accepted_pending[0].get('node_id', '')[:8]} "
              f"({accepted_pending[0].get('title', '')[:70]})")
    elif latest and not latest["judged"]:
        print(f"  judge the staged batch: judge.py --in tools/research_loop/out/{latest['batch']}")
    elif queue:
        print(f"  work the open queue: pick {queue[0].node_id[:8]} ({queue[0].title[:70]}), "
              "reconcile its tag, or run its cheapest test")
    else:
        print("  propose a batch: python3 tools/research_loop/propose.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
