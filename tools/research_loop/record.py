"""Close the loop: record an experiment's evidence in the Flywheel graph.

Creates the Evidence node from an evidence file you wrote, contains it in the
graph, attaches the result CSVs as artifacts, links it to the hypothesis with a
`tests` edge, and (optionally) moves the hypothesis's lifecycle tag per the
gate. Without `--apply` it only prints the plan and the files it would create.

    python3 tools/research_loop/record.py --node 6011f159 \
        --evidence-file /tmp/evidence.md --artifact results/x.csv \
        --title "Evidence: ..." --verdict needs-replication

Rules from AGENTS.md that are enforced here:
  * artifacts belong on the Evidence node, never on the hypothesis;
  * a `supported` tag needs the gate (3 seeds, >=2 tasks, improvement > 2 sigma,
    baseline reproduced) -- pass --gate-ok only when all four hold;
  * a verdict needs at least one artifact CSV; numbers without an artifact stay
    `open`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import mimetypes
import pathlib
import re
import shlex
import subprocess
import sys

try:
    from . import graph, harness
except ImportError:  # run directly
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import graph
    import harness

VERDICTS = ("open", "supported", "rejected", "needs-replication")
STATUS_TAGS = ("open", "supported", "rejected", "needs-replication")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".", help="flame repo root (default: cwd)")
    ap.add_argument("--config", default=None, help="default: <repo>/configs/research_loop.toml")
    ap.add_argument("--node", required=True, help="hypothesis node id or unambiguous prefix")
    ap.add_argument("--evidence-file", required=True, help="markdown content of the Evidence node")
    ap.add_argument("--title", default=None,
                    help="Evidence title (one falsifiable claim with the number); default: first heading")
    ap.add_argument("--summary", default=None, help="one-line summary; default: evidence first paragraph")
    ap.add_argument("--artifact", action="append", default=[], help="result CSV/file, repeatable")
    ap.add_argument("--verdict", choices=VERDICTS, default=None,
                    help="status tag to set on the hypothesis (default: leave tags untouched)")
    ap.add_argument("--gate-ok", action="store_true",
                    help="assert the four gate conditions hold (required for `supported`)")
    ap.add_argument("--apply", action="store_true", help="stage and commit; default is dry run")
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


def _derive_title(text: str) -> str | None:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
            if heading:
                return heading
        elif line:
            return None
    return None


def _derive_summary(text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line[:240]
    return ""


def main() -> int:
    args = parse_args()
    repo = pathlib.Path(args.repo).resolve()
    config_path = pathlib.Path(args.config) if args.config else repo / "configs" / "research_loop.toml"
    cfg = harness.load_config(config_path)
    graph_id = cfg.get("graph_root")
    if not graph_id:
        print("config has no graph_root", file=sys.stderr)
        return 2

    nodes = graph.snapshot(repo, cache_path=repo / "tools" / "research_loop" / ".cache" / "graph.json",
                           refresh=args.refresh)
    hypothesis = graph.resolve_node(nodes, args.node)
    if hypothesis is None:
        print(f"node {args.node!r} does not match exactly one node", file=sys.stderr)
        return 2

    evidence_path = pathlib.Path(args.evidence_file).resolve()
    if not evidence_path.exists():
        print(f"evidence file not found: {evidence_path}", file=sys.stderr)
        return 2
    evidence_text = evidence_path.read_text()
    if not re.search(r"\d", evidence_text):
        print("evidence file has no number in it; a claim without a number is not evidence",
              file=sys.stderr)
        return 1

    title = args.title or _derive_title(evidence_text)
    if not title:
        print("pass --title (or start the evidence file with a markdown heading)", file=sys.stderr)
        return 2
    summary = args.summary or _derive_summary(evidence_text)

    artifacts = [pathlib.Path(a).resolve() for a in args.artifact]
    missing = [str(p) for p in artifacts if not p.exists()]
    if missing:
        print(f"artifact file(s) not found: {', '.join(missing)}", file=sys.stderr)
        return 2
    if args.verdict in ("supported", "rejected", "needs-replication") and not artifacts:
        print(f"a `{args.verdict}` verdict needs at least one --artifact CSV; numbers without an "
              "artifact stay open", file=sys.stderr)
        return 1
    if args.verdict == "supported" and not args.gate_ok:
        print("refusing `supported` without --gate-ok: the AGENTS.md gate requires 3 seeds, "
              ">=2 tasks, improvement > 2 sigma, and the baseline reproduced from the paper. "
              "Use `needs-replication` until all four hold.", file=sys.stderr)
        return 1

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = repo / "tools" / "research_loop" / "out" / f"record-{stamp}-{hypothesis.node_id[:8]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    note = (f"{hypothesis.title[:120]} | verdict {args.verdict or 'unchanged'} | "
            f"{stamp}")

    values_path = out_dir / "evidence_node.json"
    values_path.write_text(json.dumps({
        "title": title, "slug_name": None, "summary": summary, "content": evidence_text,
        "origin_host": None, "external_transcript_ref": None,
    }, indent=2, ensure_ascii=False))
    edge_path = out_dir / "edge_tests.md"
    edge_path.write_text(f"tests: evidence for {hypothesis.node_id[:8]} -- {title[:200]}\n")

    tag_list = graph.tag_ids(repo, graph_id)
    needed = {args.verdict} if args.verdict and args.verdict != "open" else set()
    missing_tags = [t for t in needed if t not in tag_list]
    if missing_tags:
        print(f"tag(s) not defined under the graph node: {', '.join(missing_tags)}",
              file=sys.stderr)
        return 2

    status = _flywheel(["repo:status"], repo)
    pending = int((status.get("staging") or {}).get("operation_count") or 0)
    if args.apply and pending:
        print(f"refusing to stage: {pending} pending operation(s) you did not stage. Resolve first.",
              file=sys.stderr)
        return 1

    remove_tags = []
    if args.verdict:
        for tag in STATUS_TAGS:
            if tag != args.verdict and tag in hypothesis.tags and tag in tag_list:
                remove_tags.append(tag)

    commit_msg = (f"Evidence: {title[:70]} -- verdict {args.verdict or 'unchanged'} "
                  f"for {hypothesis.node_id[:8]}")
    if commit_msg.startswith("Evidence: Evidence:"):
        commit_msg = commit_msg.replace("Evidence: Evidence:", "Evidence:", 1)

    if not args.apply:
        print(f"hypothesis: {hypothesis.node_id[:8]} {hypothesis.title[:70]} (tags: "
              f"{', '.join(hypothesis.tags) or 'none'})")
        print(f"evidence  : {title}")
        print(f"artifacts : {', '.join(str(a) for a in artifacts) or '(none)'}")
        print(f"verdict   : {args.verdict or 'leave tags untouched'}")
        if remove_tags:
            print(f"remove    : {', '.join(remove_tags)}")
        print(f"wrote     : {values_path}")
        print("\nDry run. Commands that --apply will run (after staging status check):")
        print(f"  {_show(['repo:node:create', '--values-file', str(values_path)])}")
        print(f"  {_show(['repo:containment:assign', graph_id, '<evidence-id>', '--ordinal', '0'])}")
        for artifact in artifacts:
            mime = mimetypes.guess_type(artifact.name)[0] or "application/octet-stream"
            print(f"  {_show(['repo:artifact:attach', 'node', '<evidence-id>', '--file', str(artifact),
                                '--name', artifact.name, '--media-type', mime, '--notes', note,
                                '--tags', 'evidence'])}")
        print(f"  {_show(['repo:edge:add', graph_id, '<evidence-id>', hypothesis.node_id,
                            '--content-file', str(edge_path)])}")
        for tag in remove_tags:
            print(f"  {_show(['repo:node-tag:remove', graph_id, hypothesis.node_id, tag_list[tag]])}")
        if args.verdict and args.verdict != "open":
            print(f"  {_show(['repo:node-tag:assign', graph_id, hypothesis.node_id, tag_list[args.verdict]])}")
        print(f"  {_show(['repo:diff', '--staged'])}")
        print(f"  {_show(['repo:commit', '-m', commit_msg])}")
        return 0

    created = _flywheel(["repo:node:create", "--values-file", str(values_path)], repo)
    evidence_id = created.get("node_id")
    if not evidence_id:
        print(f"node:create did not return a node_id: {created}", file=sys.stderr)
        return 1
    _flywheel(["repo:containment:assign", graph_id, evidence_id, "--ordinal", "0"], repo)
    for artifact in artifacts:
        mime = mimetypes.guess_type(artifact.name)[0] or "application/octet-stream"
        _flywheel([
            "repo:artifact:attach", "node", evidence_id, "--file", str(artifact),
            "--name", artifact.name, "--media-type", mime, "--notes", note, "--tags", "evidence",
        ], repo)
    _flywheel(["repo:edge:add", graph_id, evidence_id, hypothesis.node_id,
               "--content-file", str(edge_path)], repo)
    for tag in remove_tags:
        _flywheel(["repo:node-tag:remove", graph_id, hypothesis.node_id, tag_list[tag]], repo)
    if args.verdict and args.verdict != "open":
        _flywheel(["repo:node-tag:assign", graph_id, hypothesis.node_id, tag_list[args.verdict]], repo)

    diff = _flywheel(["repo:diff", "--staged"], repo)
    print(json.dumps(diff, indent=2)[:2000])
    _flywheel(["repo:commit", "-m", commit_msg], repo)
    print(f"\nrecorded evidence node {evidence_id} ({title})")
    print(f"hypothesis {hypothesis.node_id[:8]} -> {args.verdict or 'tags unchanged'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
