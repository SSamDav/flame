"""Turn an approved proposal into a Flywheel hypothesis node.

The last stage that was missing: propose.py and judge.py stop at top.json and
nothing ever entered the graph, so the queue never moved and the next batch
started from the same evidence. This command is the human gate made concrete:
you name a candidate, it creates the `H<n>:` node, contains it in the graph,
links it to its parent nodes, tags it `open`, and commits.

    # dry run: prints the node and the exact Flywheel commands, touches nothing
    python3 tools/research_loop/accept.py --from tools/research_loop/out/<stamp> --id C2

    # create the node, stage, commit (after reading the dry run)
    python3 tools/research_loop/accept.py --from tools/research_loop/out/<stamp> --id C2 --apply

Nothing trains. Nothing is created without --apply.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import shlex
import subprocess
import sys

try:
    from . import graph, harness, state
except ImportError:  # run directly
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import graph
    import harness
    import state


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".", help="flame repo root (default: cwd)")
    ap.add_argument("--config", default=None, help="default: <repo>/configs/research_loop.toml")
    ap.add_argument("--from", dest="in_dir", required=True, help="batch directory (has candidates.json)")
    ap.add_argument("--id", dest="candidate_id", required=True, help="candidate id, e.g. C2")
    ap.add_argument("--apply", action="store_true", help="stage and commit the node; default is dry run")
    ap.add_argument("--force", action="store_true", help="allow accepting a candidate the judge dropped")
    ap.add_argument("--refresh", action="store_true", help="ignore the graph cache")
    return ap.parse_args()


def _flywheel(args: list[str], repo: pathlib.Path) -> dict:
    cmd = ["flywheel", *args, "--repo", str(repo), "--format=json"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:500]
        raise graph.FlywheelError(f"`{' '.join(args)}` exited {proc.returncode}: {detail}")
    try:
        return json.loads(proc.stdout)
    except Exception as exc:  # noqa: BLE001
        raise graph.FlywheelError(f"`{' '.join(args)}` did not return JSON: {proc.stdout[:200]!r}") from exc


def _show(cmd: list[str]) -> str:
    return "flywheel " + shlex.join(cmd)


def build_content(candidate: dict, score: dict | None, batch: str, proposer: str,
                  n_h: int) -> str:
    test = candidate.get("cheapest_test") or {}
    lines = [
        f"# H{n_h}: {candidate['claim']}",
        "",
        f"Accepted from research-loop batch `{batch}`, candidate `{candidate['id']}`"
        + (f" (judge total {score['total']})" if score else "") + ".",
        "",
        "## Pre-registered test (registered before any run)",
        f"- **Prediction**: {candidate['prediction']}",
        f"- **Falsifier**: {candidate['falsifier']}",
        f"- **Kind**: {candidate['kind']}",
        f"- **Current best to beat**: {candidate['current_best']}",
        f"- **Base config**: `{candidate['base_config']}`",
        f"- **Single change**: {candidate['code_change']}",
        f"- **Control**: {candidate['control']}",
        "- **Cheapest test**: tier {}, tasks {}, {} seed(s), {} arm(s), {} LR(s), "
        "{} runs, est {} min".format(
            test.get("tier"), ", ".join(test.get("tasks") or []), test.get("seeds"),
            test.get("arms"), test.get("lrs"), test.get("runs"), test.get("est_min"),
        ),
        "",
        "## Why this is not already in the graph",
        str(candidate.get("why_novel") or ""),
        "",
    ]
    if candidate.get("why_now"):
        lines += ["## Why now", str(candidate["why_now"]), ""]
    if candidate.get("risks"):
        lines += ["## Risks", str(candidate["risks"]), ""]
    lines += [
        "## Provenance",
        f"- candidate file: `{batch}/candidates.json` ({candidate['id']})",
        f"- operators: {', '.join(candidate.get('operators') or []) or '-'}",
        f"- proposer: `{proposer}`",
        "- lifecycle: tag `open` until an Evidence node is attached and the gate is read.",
        "",
        "## Falsification",
        "The falsifier above is the bar. A result that meets it pushes the tag toward "
        "`supported`/`rejected`; the gate (3 seeds, >=2 tasks, improvement > 2 sigma, "
        "baseline reproduced) is what makes `supported` legal.",
    ]
    return "\n".join(lines)


def run_brief(candidate: dict, node_title: str) -> str:
    test = candidate.get("cheapest_test") or {}
    return "\n".join([
        f"# Run brief -- {node_title}",
        "",
        "1. Copy the base config and make the single change.",
        f"   `cp configs/{candidate['base_config']} configs/<new-name>.json`",
        f"   Change: {candidate['code_change']}",
        "2. Write the equivalence/param-count check before training (the repo keeps one "
        "`tools/test_*.py` per architecture change; run it under `python -m tools.with_sdpa`).",
        "3. Generate the uniform command file (same recipe as the other commands_*.txt), "
        f"arms: candidate + control ({candidate['control']}), tasks: "
        f"{', '.join(test.get('tasks') or [])}, seeds: {test.get('seeds')}, "
        f"LRs: {test.get('lrs')}, runs: {test.get('runs')}.",
        "4. Run with `tools/run_and_eval_sweep.py --commands-file <file> --prefix <prefix>` "
        "so every evaluation lands as `results/<prefix>_...csv`.",
        "5. Record the evidence in the graph:",
        "   `python3 tools/research_loop/record.py --node <hypothesis-id> "
        "--title 'Evidence: ...' --evidence-file /tmp/evidence.md "
        "--artifact results/<csv> --verdict needs-replication|rejected|supported`",
        "   (`supported` needs --gate-ok: 3 seeds, >=2 tasks, >2 sigma, baseline reproduced.)",
        "",
    ])


def main() -> int:
    args = parse_args()
    repo = pathlib.Path(args.repo).resolve()
    in_dir = pathlib.Path(args.in_dir).resolve()
    batch = in_dir.name
    config_path = pathlib.Path(args.config) if args.config else repo / "configs" / "research_loop.toml"
    cfg = harness.load_config(config_path)
    graph_id = cfg.get("graph_root")
    if not graph_id:
        print("config has no graph_root", file=sys.stderr)
        return 2

    candidates_path = in_dir / "candidates.json"
    if not candidates_path.exists():
        print(f"no candidates.json in {in_dir}", file=sys.stderr)
        return 2
    payload = json.loads(candidates_path.read_text())
    candidates = payload.get("candidates") or []
    candidate = next((c for c in candidates if str(c.get("id")) == args.candidate_id), None)
    if candidate is None:
        print(f"candidate {args.candidate_id!r} not in {candidates_path}", file=sys.stderr)
        return 2

    if state.is_accepted(repo, batch, args.candidate_id):
        existing = state.is_accepted(repo, batch, args.candidate_id)
        print(f"already accepted as {existing.get('node_id')} ({existing.get('title')})")
        return 0

    score = None
    top_path = in_dir / "top.json"
    if top_path.exists():
        top = json.loads(top_path.read_text())
        for survivor in top.get("survivors") or []:
            if str((survivor.get("candidate") or {}).get("id")) == args.candidate_id:
                score = survivor.get("score")
                break
        if score is None and not args.force:
            print(f"{args.candidate_id} is not in top.json survivors; pass --force to accept anyway",
                  file=sys.stderr)
            return 1
    elif not args.force:
        print("no top.json: run judge.py first, or pass --force", file=sys.stderr)
        return 1

    nodes = graph.snapshot(repo, cache_path=repo / "tools" / "research_loop" / ".cache" / "graph.json",
                           refresh=args.refresh)
    parents = []
    unresolved = []
    for token in candidate.get("parents") or []:
        node = graph.resolve_node(nodes, str(token))
        if node is None:
            unresolved.append(str(token))
        else:
            parents.append(node)
    if unresolved:
        print(f"unresolved parent id(s): {', '.join(unresolved)}; fix candidates.json first",
              file=sys.stderr)
        return 1
    if not parents:
        print("candidate has no resolvable parents; every hypothesis must descend from evidence",
              file=sys.stderr)
        return 1

    n_h = graph.next_h_number(nodes)
    title = f"H{n_h}: {candidate['claim']}"
    normalised = lambda s: " ".join(str(s).lower().split())  # noqa: E731
    if any(normalised(node.title) == normalised(title) for node in nodes):
        print(f"a node with title {title!r} already exists", file=sys.stderr)
        return 1

    proposer = ""
    prompt_path = in_dir / "prompt.md"
    if prompt_path.exists():
        first = prompt_path.read_text().splitlines()[:1]
        proposer = first[0] if first else ""
    content = build_content(candidate, score, batch, proposer, n_h)
    summary = " ".join(str(candidate["claim"]).split())[:240]

    out_dir = in_dir / f"accept_{args.candidate_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    values_path = out_dir / "node.json"
    values_path.write_text(json.dumps(
        {"title": title, "slug_name": None, "summary": summary,
         "content": content, "origin_host": None, "external_transcript_ref": None},
        indent=2, ensure_ascii=False,
    ))
    content_path = out_dir / "content.md"
    content_path.write_text(content)
    brief_path = out_dir / "RUN_BRIEF.md"
    brief_path.write_text(run_brief(candidate, title))

    edge_content = (
        f"refines: candidate {candidate['id']} from research-loop batch {batch} "
        f"({', '.join(candidate.get('operators') or []) or 'no operator'}); "
        "the new hypothesis extends this node's evidence.\n"
    )
    edge_path = out_dir / "edge_refines.md"
    edge_path.write_text(edge_content)

    tag_list = graph.tag_ids(repo, graph_id)
    open_tag = tag_list.get("open")
    if not open_tag:
        print("tag `open` is not defined under the graph node", file=sys.stderr)
        return 2

    # Staging is single-writer: refuse if someone else's batch is pending.
    status = _flywheel(["repo:status"], repo)
    pending = int((status.get("staging") or {}).get("operation_count") or 0)
    if args.apply and pending:
        print(f"refusing to stage: {pending} pending operation(s) you did not stage. Resolve first.",
              file=sys.stderr)
        return 1

    # Commands in order. The node id is only known after create, so build with placeholders.
    commit_msg = (f"H{n_h}: accept research-loop {batch} {candidate['id']} "
                  f"-- {candidate['claim'][:70]}")

    if not args.apply:
        print(f"candidate {candidate['id']} -> {title}")
        print(f"parents   : {', '.join(p.node_id[:8] + ' ' + p.title[:50] for p in parents)}")
        print(f"score     : {score['total'] if score else 'unjudged'}")
        print(f"wrote     : {values_path} and {brief_path}")
        print("\nDry run. Commands that --apply will run (after staging status check):")
        print(f"  {_show(['repo:node:create', '--values-file', str(values_path)])}")
        print(f"  {_show(['repo:containment:assign', graph_id, '<new-node-id>', '--ordinal', '0'])}")
        for parent in parents:
            print(f"  {_show(['repo:edge:add', graph_id, '<new-node-id>', parent.node_id,
                                '--content-file', str(edge_path)])}")
        print(f"  {_show(['repo:node-tag:assign', graph_id, '<new-node-id>', open_tag])}")
        print(f"  {_show(['repo:diff', '--staged'])}")
        print(f"  {_show(['repo:commit', '-m', commit_msg])}")
        return 0

    created = _flywheel([
        "repo:node:create", "--values-file", str(values_path),
    ], repo)
    node_id = created.get("node_id")
    if not node_id:
        print(f"node:create did not return a node_id: {created}", file=sys.stderr)
        return 1
    ops = [
        ["repo:containment:assign", graph_id, node_id, "--ordinal", "0"],
    ]
    for parent in parents:
        ops.append(["repo:edge:add", graph_id, node_id, parent.node_id,
                    "--content-file", str(edge_path)])
    ops.append(["repo:node-tag:assign", graph_id, node_id, open_tag])
    for op in ops:
        _flywheel(op, repo)

    diff = _flywheel(["repo:diff", "--staged"], repo)
    print(json.dumps(diff, indent=2)[:2000])
    _flywheel(["repo:commit", "-m", commit_msg], repo)

    state.mark_accepted(repo, batch, args.candidate_id, node_id, title)
    (in_dir / "accepted.jsonl").open("a").write(json.dumps({
        "accepted_at": dt.datetime.now().isoformat(timespec="seconds"),
        "candidate_id": args.candidate_id, "node_id": node_id, "title": title,
    }) + "\n")
    print(f"\naccepted {candidate['id']} -> {node_id} ({title})")
    print(f"run brief: {brief_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
