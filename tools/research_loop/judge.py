"""Rank staged candidates and cut them down to the ones worth GPU time.

Reads the candidates propose.py staged, hands them to a second harness
(`judge.agent_cmd`, ideally a different backend), and writes the ranking plus
the survivors. It still does not decide anything: `top.json` is a shortlist for
a human, not a queue.

    python3 tools/research_loop/judge.py --in tools/research_loop/out/<stamp>
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

try:
    from . import graph, harness, results, state
except ImportError:  # run directly
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import graph
    import harness
    import results
    import state

COMPONENTS = ("novelty", "falsifiability", "feasibility", "information_gain", "duplicate_risk")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=".", help="flame repo root (default: cwd)")
    parser.add_argument("--config", default=None, help="default: <repo>/configs/research_loop.toml")
    parser.add_argument("--in", dest="in_dir", required=True, help="directory holding candidates.json")
    parser.add_argument("--keep", type=int, default=None, help="survivors (config: judge.keep_top)")
    parser.add_argument("--dry-run", action="store_true", help="write the prompt and stop; no harness call")
    return parser.parse_args()


def score_payload(payload, candidates: list[dict], cutoff: int, keep: int) -> dict:
    """Validate the judge's answer and recompute `total` rather than trusting it."""
    if not isinstance(payload, dict) or not isinstance(payload.get("scores"), list):
        raise harness.HarnessError("expected an object with a `scores` array")
    by_id = {str(c.get("id")): c for c in candidates}
    rows = []
    for row in payload["scores"]:
        if not isinstance(row, dict):
            raise harness.HarnessError("`scores` contains a non-object")
        cid = str(row.get("id") or "")
        if cid not in by_id:
            raise harness.HarnessError(f"score for unknown candidate id {cid!r}")
        values = {}
        for key in COMPONENTS:
            raw = row.get(key)
            if not isinstance(raw, (int, float)):
                raise harness.HarnessError(f"{cid}: `{key}` is missing or not a number")
            values[key] = int(raw)
        total = (values["novelty"] + values["falsifiability"] + values["feasibility"]
                 + values["information_gain"] - values["duplicate_risk"])
        rows.append({
            "id": cid,
            "claim": by_id[cid].get("claim", ""),
            **values,
            "total": total,
            "total_as_judged": row.get("total"),
            "duplicate_of": row.get("duplicate_of") or None,
            "reason": row.get("reason") or "",
            "survives": values["duplicate_risk"] < cutoff,
        })
    missing = set(by_id) - {r["id"] for r in rows}
    if missing:
        raise harness.HarnessError(f"the judge skipped candidate(s): {', '.join(sorted(missing))}")
    survivors = [r for r in sorted(rows, key=lambda r: (-r["total"], r["id"])) if r["survives"]][:keep]
    return {"rows": rows, "survivors": survivors,
            "judge_ranking": payload.get("ranking") or [], "notes": payload.get("notes") or ""}


def main() -> int:
    args = parse_args()
    repo = pathlib.Path(args.repo).resolve()
    in_dir = pathlib.Path(args.in_dir).resolve()
    candidates_path = in_dir / "candidates.json"
    if not candidates_path.exists():
        print(f"no candidates.json in {in_dir}", file=sys.stderr)
        return 2

    config_path = pathlib.Path(args.config) if args.config else repo / "configs" / "research_loop.toml"
    cfg = harness.load_config(config_path)
    judge_cfg = cfg.get("judge") or {}
    keep = args.keep or int(judge_cfg.get("keep_top", 2))
    cutoff = int(judge_cfg.get("duplicate_risk_cutoff", 4))
    timeout_s = int(judge_cfg.get("timeout_s", 600))

    candidates = (json.loads(candidates_path.read_text()) or {}).get("candidates") or []
    if not candidates:
        print("candidates.json holds no candidates", file=sys.stderr)
        return 2

    nodes = graph.snapshot(repo, cache_path=repo / "tools" / "research_loop" / ".cache" / "graph.json")
    prompt = harness.render(
        pathlib.Path(__file__).parent / "prompts" / "judge.md",
        {
            "FACTS": (pathlib.Path(__file__).parent / "prompts" / "facts.md").read_text(),
            "BUDGET": harness.budget_block(cfg),
            "INVENTORY": graph.inventory_block(nodes),
            "LEADERBOARD": results.leaderboard_block(repo),
            "PRIOR": state.prior_block(repo),
            "CANDIDATES": json.dumps(candidates, indent=2, ensure_ascii=False),
            "N": len(candidates),
            "KEEP": keep,
        },
    )
    prompt_path = in_dir / "judge.prompt.md"
    prompt_path.write_text(prompt)
    print(f"judging {len(candidates)} candidate(s), keeping {keep} "
          f"(duplicate_risk cutoff {cutoff})")
    print(f"prompt  : {prompt_path} ({len(prompt.encode())} bytes)")

    if args.dry_run:
        print("dry run: no harness call.")
        return 0

    cmd = list(judge_cfg.get("agent_cmd") or [])
    print(f"harness : {' '.join(cmd)} (timeout {timeout_s}s)")
    try:
        raw = harness.call_agent(cmd, prompt, timeout_s, cwd=repo)
    except harness.HarnessError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    (in_dir / "judge.raw.txt").write_text(raw[: harness.RAW_KEEP_CHARS])

    try:
        result = score_payload(harness.extract_json(raw), candidates, cutoff, keep)
    except harness.HarnessError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        print(f"raw output kept at {in_dir / 'judge.raw.txt'}", file=sys.stderr)
        return 1

    (in_dir / "ranking.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    survivors = {r["id"] for r in result["survivors"]}
    top = {"generated_from": str(in_dir), "survivors": [
        {"candidate": next(c for c in candidates if str(c.get("id")) == r["id"]), "score": r}
        for r in result["survivors"]]}
    (in_dir / "top.json").write_text(json.dumps(top, indent=2, ensure_ascii=False))

    print(f"\n{'id':>4} {'nov':>4} {'fals':>5} {'feas':>5} {'info':>5} {'dup':>4} {'total':>6}  verdict")
    for row in sorted(result["rows"], key=lambda r: -r["total"]):
        verdict = "KEEP" if row["id"] in survivors else ("duplicate" if not row["survives"] else "drop")
        print(f"{row['id']:>4} {row['novelty']:>4} {row['falsifiability']:>5} {row['feasibility']:>5} "
              f"{row['information_gain']:>5} {row['duplicate_risk']:>4} {row['total']:>6}  {verdict}")
    for row in result["rows"]:
        mismatch = (row["total_as_judged"] not in (None, row["total"]))
        flag = f" [judge said {row['total_as_judged']}]" if mismatch else ""
        print(f"\n{row['id']}: {row['reason']}{flag}")
        if row["duplicate_of"]:
            print(f"    duplicate of {row['duplicate_of']}")
    if result["notes"]:
        print(f"\nnotes: {result['notes']}")

    print(f"\nwrote {in_dir / 'ranking.json'} and top.json")
    print("gate: read top.json; on approval, python3 tools/research_loop/accept.py "
          f"--from {in_dir} --id <id> [--apply]. Nothing here touched the graph.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
