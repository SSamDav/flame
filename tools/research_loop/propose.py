"""Ask a harness for candidate hypotheses built from the graph's own evidence.

Reads the Flywheel graph and the measured results table, hands the closed lines,
their numbers and the current leaderboard to `propose.agent_cmd`, validates what
comes back against the schema (including arithmetic and node ids), and writes a
staged directory for a human to read. Nothing trains. Nothing writes to the
graph.

    python3 tools/research_loop/propose.py --dry-run      # just the prompt
    python3 tools/research_loop/propose.py                # call the harness
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import re
import sys

try:
    from . import graph, harness, results, state
except ImportError:  # run directly, as the examples above do
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import graph
    import harness
    import results
    import state

REQUIRED = (
    "id", "kind", "claim", "prediction", "falsifier", "base_config", "code_change",
    "control", "cheapest_test", "operators", "parents", "why_novel", "current_best",
)
TASK_ALIASES = {
    "multi-recall": "multi_recall",
    "multi_recall": "multi_recall",
    "modular-addition": "modular_addition",
    "modular_addition": "modular_addition",
    "flip-flop": "flip_flop",
    "flip_flop": "flip_flop",
    "fuzzy-recall": "fuzzy_recall",
    "fuzzy_recall": "fuzzy_recall",
    "counting": "counting",
    "sorting": "sorting",
}
TIER0_SET = {"counting", "multi_recall", "modular_addition", "sorting"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=".", help="flame repo root (default: cwd)")
    parser.add_argument("--config", default=None, help="default: <repo>/configs/research_loop.toml")
    parser.add_argument("--out", default=None, help="default: <repo>/tools/research_loop/out/<timestamp>")
    parser.add_argument("--n", type=int, default=None, help="candidates to ask for")
    parser.add_argument("--dry-run", action="store_true", help="write the prompt and stop; no harness call")
    parser.add_argument("--refresh", action="store_true", help="ignore the graph cache")
    return parser.parse_args()


def _normalise_claim(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def validate(payload, repo: pathlib.Path | None = None, nodes: list[graph.Node] | None = None,
             minutes_per_run: float = 3.0) -> list[dict]:
    """Check the contract without pulling in jsonschema."""
    if not isinstance(payload, dict) or not isinstance(payload.get("candidates"), list):
        raise harness.HarnessError("expected an object with a `candidates` array")
    candidates = payload["candidates"]
    if not candidates:
        raise harness.HarnessError("`candidates` is empty")
    if repo is None:
        repo = pathlib.Path(".").resolve()
    configs_dir = repo / "configs"
    problems = []
    for index, item in enumerate(candidates):
        where = f"candidates[{index}]"
        if not isinstance(item, dict):
            problems.append(f"{where}: not an object")
            continue
        for key in REQUIRED:
            if key not in item or item[key] in (None, "", [], {}):
                problems.append(f"{where}: missing `{key}`")
        kind = str(item.get("kind") or "").lower()
        if kind not in ("exploit", "explore"):
            problems.append(f"{where}: `kind` must be exploit or explore, got {item.get('kind')!r}")
        falsifier = str(item.get("falsifier") or "")
        if falsifier and not any(ch.isdigit() for ch in falsifier):
            problems.append(f"{where}: `falsifier` has no number -- it cannot be a bar")
        if not any(ch.isdigit() for ch in str(item.get("current_best") or "")):
            problems.append(f"{where}: `current_best` has no number from the leaderboard")
        base_config = str(item.get("base_config") or "").strip()
        if base_config:
            name = base_config.split("configs/")[-1]
            if not (configs_dir / name).exists():
                problems.append(f"{where}: `base_config` {base_config!r} is not a file in configs/")
        test = item.get("cheapest_test")
        if isinstance(test, dict):
            for key in ("tier", "tasks", "seeds", "arms", "lrs", "runs", "est_min"):
                if key not in test:
                    problems.append(f"{where}.cheapest_test: missing `{key}`")
            if all(k in test for k in ("tasks", "seeds", "arms", "lrs", "runs")):
                tasks = test.get("tasks") if isinstance(test.get("tasks"), list) else []
                try:
                    expected = int(test["arms"]) * len(tasks) * int(test["seeds"]) * int(test["lrs"])
                    if int(test["runs"]) != expected:
                        problems.append(
                            f"{where}.cheapest_test: runs={test['runs']} but "
                            f"arms*tasks*seeds*lrs={expected}"
                        )
                except (TypeError, ValueError):
                    problems.append(f"{where}.cheapest_test: seeds/arms/lrs/runs must be integers")
                try:
                    est = float(test.get("est_min"))
                    target = int(test["runs"]) * minutes_per_run
                    if est <= 0:
                        problems.append(f"{where}.cheapest_test: est_min must be positive")
                    elif target and not (0.5 * target <= est <= 2.0 * target):
                        problems.append(
                            f"{where}.cheapest_test: est_min {est} is not near "
                            f"runs*{minutes_per_run:.1f}={target:.0f} min"
                        )
                except (TypeError, ValueError):
                    problems.append(f"{where}.cheapest_test: est_min must be a number")
            if isinstance(test.get("tasks"), list) and int(test.get("tier", -1)) in (0, 2):
                bad = [t for t in test["tasks"] if TASK_ALIASES.get(str(t)) not in TIER0_SET]
                if bad:
                    problems.append(
                        f"{where}.cheapest_test: tier {test['tier']} may only name tier-0 tasks, "
                        f"got {bad}"
                    )
        elif test is not None:
            problems.append(f"{where}.cheapest_test: not an object")
        parents = item.get("parents")
        if isinstance(parents, list) and nodes is not None:
            for token in parents:
                if graph.resolve_node(nodes, str(token)) is None:
                    problems.append(f"{where}: parent {token!r} does not match a node id")
        if not isinstance(item.get("parents"), list):
            problems.append(f"{where}: `parents` must be an array")

    # Diversity: a batch that is all exploration never ships an improvement; a
    # batch that is all exploitation never finds one. Require both when N >= 2.
    if len(candidates) >= 2:
        kinds = {str(c.get("kind") or "").lower() for c in candidates if isinstance(c, dict)}
        if "exploit" not in kinds:
            problems.append("batch has no `exploit` candidate (a mutation of the current best arm)")
        if "explore" not in kinds:
            problems.append("batch has no `explore` candidate (a genuinely new mechanism)")

    # Exact duplicates: against existing node titles and earlier proposals.
    existing = set()
    if nodes:
        for node in nodes:
            title = re.sub(r"^H\d+\s*[:.\-–]\s*", "", node.title.strip())
            existing.add(_normalise_claim(title))
    for batch in state.prior_batches(repo):
        for cand in batch["candidates"]:
            existing.add(_normalise_claim(str(cand.get("claim") or "")))
    for index, item in enumerate(candidates):
        if not isinstance(item, dict):
            continue
        claim = _normalise_claim(str(item.get("claim") or ""))
        if claim and claim in existing:
            problems.append(f"candidates[{index}]: claim duplicates an existing node or prior proposal")

    if problems:
        raise harness.HarnessError("the harness output does not satisfy the schema:\n  - "
                                   + "\n  - ".join(problems))
    return candidates


def as_markdown(candidates: list[dict], header: str) -> str:
    lines = ["# Candidate hypotheses\n", header, ""]
    for item in candidates:
        test = item.get("cheapest_test") or {}
        lines.append(f"## {item.get('id')} -- {item.get('claim')}")
        lines.append(f"- **kind**: {item.get('kind')}")
        lines.append(f"- **prediction**: {item.get('prediction')}")
        lines.append(f"- **falsifier**: {item.get('falsifier')}")
        lines.append(f"- **current best to beat**: {item.get('current_best')}")
        lines.append(f"- **base config**: `{item.get('base_config')}`")
        lines.append(f"- **single change**: {item.get('code_change')}")
        lines.append(f"- **control**: {item.get('control')}")
        lines.append(f"- **cheapest test**: tier {test.get('tier')}, "
                     f"{', '.join(test.get('tasks') or [])}, {test.get('seeds')} seed(s), "
                     f"{test.get('arms')} arm(s), {test.get('lrs')} LR(s), "
                     f"{test.get('runs')} runs"
                     + (f", ~{test['est_min']} min" if test.get("est_min") else ""))
        lines.append(f"- **operators**: {', '.join(item.get('operators') or [])}")
        lines.append(f"- **parents**: {', '.join(item.get('parents') or []) or 'none'}")
        lines.append(f"- **why novel**: {item.get('why_novel')}")
        if item.get("why_now"):
            lines.append(f"- **why now**: {item['why_now']}")
        if item.get("risks"):
            lines.append(f"- **risks**: {item['risks']}")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    repo = pathlib.Path(args.repo).resolve()
    if not (repo / "tools").is_dir():
        print(f"not a flame checkout: {repo}", file=sys.stderr)
        return 2

    config_path = pathlib.Path(args.config) if args.config else repo / "configs" / "research_loop.toml"
    cfg = harness.load_config(config_path)
    propose_cfg = cfg.get("propose") or {}
    n = args.n or int(propose_cfg.get("n_candidates", 6))
    timeout_s = int(propose_cfg.get("timeout_s", 600))
    minutes_per_run = float((cfg.get("budget") or {}).get("minutes_per_run_tier0", 3.0))

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = pathlib.Path(args.out) if args.out else repo / "tools" / "research_loop" / "out" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = repo / "tools" / "research_loop" / ".cache" / "graph.json"

    print(f"repo    : {repo}")
    print(f"config  : {config_path}")
    print(f"out     : {out_dir}")

    nodes = graph.snapshot(repo, cache_path=cache, refresh=args.refresh)
    tagged = [n for n in nodes if n.tags]
    seed_nodes = graph.seeds(
        nodes,
        cfg.get("seed_tags") or [],
        cfg.get("seed_kinds") or [],
        cfg.get("exclude_kinds") or [],
        int(cfg.get("max_seed_nodes", 8)),
    )
    queue = graph.open_hypotheses(nodes)
    print(f"graph   : {len(nodes)} nodes, {len(tagged)} tagged, {len(queue)} open hypothesis(es), "
          f"{len(seed_nodes)} seeds")
    for node in seed_nodes:
        print(f"  seed  : [{','.join(node.tags) or '-'}] {node.updated_at[:10]} "
              f"{node.title[:74]}")

    configs = sorted(p.name for p in (repo / "configs").glob("*.json"))
    facts = (pathlib.Path(__file__).parent / "prompts" / "facts.md").read_text()
    schema = (pathlib.Path(__file__).parent / "candidate.schema.json").read_text()
    prompt = harness.render(
        pathlib.Path(__file__).parent / "prompts" / "propose.md",
        {
            "FACTS": facts,
            "SEEDS": graph.seeds_block(seed_nodes),
            "INVENTORY": graph.inventory_block(
                nodes, exclude={n.node_id for n in seed_nodes} | {cfg.get("graph_root", "")}
            ),
            "LEADERBOARD": results.leaderboard_block(repo),
            "PRIOR": state.prior_block(repo),
            "CONFIGS": ", ".join(configs),
            "N": n,
            "BUDGET": harness.budget_block(cfg),
            "SCHEMA": schema,
        },
    )
    prompt_path = out_dir / "prompt.md"
    prompt_path.write_text(prompt)
    print(f"prompt  : {prompt_path} ({len(prompt.encode())} bytes)")

    if args.dry_run:
        print("dry run: no harness call. Read the prompt above before spending anything.")
        return 0

    cmd = list(propose_cfg.get("agent_cmd") or [])
    print(f"harness : {' '.join(cmd)} (timeout {timeout_s}s)")
    try:
        raw = harness.call_agent(cmd, prompt, timeout_s, cwd=repo)
    except harness.HarnessError as exc:
        (out_dir / "agent.stderr.txt").write_text(str(exc))
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    (out_dir / "agent.raw.txt").write_text(raw[: harness.RAW_KEEP_CHARS])

    try:
        payload = harness.extract_json(raw)
        candidates = validate(payload, repo=repo, nodes=nodes, minutes_per_run=minutes_per_run)
    except harness.HarnessError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        print(f"raw output kept at {out_dir / 'agent.raw.txt'}", file=sys.stderr)
        return 1

    (out_dir / "candidates.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    header = (f"Proposed by `{' '.join(cmd)}` on {stamp} from {len(seed_nodes)} seed node(s). "
              "Not evaluated: run judge.py before anything here becomes a node.")
    (out_dir / "candidates.md").write_text(as_markdown(candidates, header))

    print(f"\n{len(candidates)} candidate(s):")
    for item in candidates:
        print(f"  {item['id']:>3}  {item.get('kind', '-'):<7} "
              f"{', '.join(item.get('operators') or []) or '-':<16} "
              f"{str(item['claim'])[:62]}")
    print(f"\nwrote {out_dir / 'candidates.json'} and candidates.md")
    print("next: python3 tools/research_loop/judge.py --in " + str(out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
