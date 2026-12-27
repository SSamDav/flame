"""Read-only snapshot of the Flywheel graph -- the state the loop reads.

Verified against flywheel 0.2.113 on 2026-12-27:
  * `--format=json` is a global flag. stdout carries clean JSON; the update
    notice goes to stderr, so stdout stays parseable.
  * `repo:node:list` returns node_id, title and counts, but NO tags and NO
    timestamps.
  * `repo:node:get <id>` is the only route to a node's tags, as
    {"tags":[{"name":...}]}. It also carries `updated_by_commit_id`.
  * `source_updated_at` is null on every node in this repository, so sorting
    seeds by it does nothing but reverse-alphabetise the titles. Recency comes
    from `repo:log`: commit_id -> authored_at. That mapping is cached with the
    snapshot, keyed by `at_head`.
  * `repo:node:get` on a node with no tags returns "tags": [] -- that is a
    real answer, not a failure. Evidence: and Screen: nodes are untagged.

So one snapshot costs one list, one log, and one get per node (~63 nodes,
~10s), and the cache is keyed by `at_head` so it is reused until the graph
moves.

Nothing in this module writes. Candidates are staged as files on purpose:
the graph is only touched after a human has read them.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

CLI_TIMEOUT_S = 120
MAX_NODES = 500
CONTENT_CHARS = 1800

# Standing-rule kinds: they constrain the search, they are not hypotheses.
STANDING_KINDS = frozenset({
    "Protocol", "Metric", "Constraint", "Objective", "Gap", "Review",
    "Exploration", "Control", "Bug", "Code check", "Test (pre-registered)",
})
HYPOTHESIS_RE = re.compile(r"^H(\d+)\s*[:.\-–]")
DECISION_RE = re.compile(r"^D\d+$")
CACHE_VERSION = 2


class FlywheelError(RuntimeError):
    """The CLI could not answer. Never swallowed: a stale graph is worse than a crash."""


def _cli(args: list[str], repo: Path) -> dict:
    cmd = ["flywheel", *args, "--repo", str(repo), "--format=json"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=CLI_TIMEOUT_S)
    except FileNotFoundError as exc:
        raise FlywheelError("`flywheel` is not on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise FlywheelError(f"timed out after {CLI_TIMEOUT_S}s: {' '.join(cmd)}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:300]
        raise FlywheelError(f"{' '.join(cmd)} exited {proc.returncode}: {detail}")
    try:
        return json.loads(proc.stdout)
    except Exception as exc:  # noqa: BLE001 - any parse failure is a CLI contract failure
        raise FlywheelError(f"{' '.join(cmd)} did not return JSON: {proc.stdout[:200]!r}") from exc


@dataclass
class Node:
    node_id: str
    title: str
    tags: tuple[str, ...] = field(default_factory=tuple)
    summary: str = ""
    content: str = ""
    updated_at: str = ""
    updated_commit_id: str = ""

    @property
    def kind(self) -> str:
        """The node's own type prefix: Evidence, Screen, Protocol, H11, ..."""
        head = self.title.split(":", 1)[0].strip()
        return head if 0 < len(head) <= 24 else "Node"

    @property
    def is_hypothesis(self) -> bool:
        return bool(HYPOTHESIS_RE.match(self.title.strip()))

    @property
    def h_number(self) -> int | None:
        match = HYPOTHESIS_RE.match(self.title.strip())
        return int(match.group(1)) if match else None

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "title": self.title,
            "tags": list(self.tags),
            "summary": self.summary,
            "content": self.content,
            "updated_at": self.updated_at,
            "updated_commit_id": self.updated_commit_id,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "Node":
        return cls(
            node_id=raw["node_id"],
            title=raw.get("title") or "",
            tags=tuple(raw.get("tags") or ()),
            summary=raw.get("summary") or "",
            content=raw.get("content") or "",
            updated_at=raw.get("updated_at") or "",
            updated_commit_id=raw.get("updated_commit_id") or "",
        )


def list_nodes(repo: Path) -> tuple[str, list[dict]]:
    """The committed node list plus its head digest. No tags in here."""
    payload = _cli(["repo:node:list"], repo)
    nodes = payload.get("nodes") or []
    return payload.get("at_head") or "", nodes


def repo_log(repo: Path) -> list[dict]:
    """Commits reachable from the local head, newest first."""
    payload = _cli(["repo:log"], repo)
    return payload.get("commits") or []


def get_node(repo: Path, node_id: str) -> Node:
    payload = _cli(["repo:node:get", node_id], repo)
    raw = payload.get("node") or {}
    tags = tuple(
        t["name"] for t in (payload.get("tags") or [])
        if isinstance(t, dict) and t.get("name")
    )
    return Node(
        node_id=raw.get("node_id") or node_id,
        title=raw.get("title") or "",
        tags=tags,
        summary=raw.get("summary") or "",
        content=raw.get("content") or "",
        updated_at=raw.get("source_updated_at") or "",
        updated_commit_id=raw.get("updated_by_commit_id") or "",
    )


def edges(repo: Path, graph_id: str) -> list[dict]:
    """The semantic edges of one graph."""
    payload = _cli(["repo:edge:list", graph_id], repo)
    return payload.get("edges") or []


def tag_ids(repo: Path, graph_id: str) -> dict[str, str]:
    """Tag name -> tag_id for the tags defined under `graph_id`."""
    payload = _cli(["repo:tag:list", graph_id], repo)
    out = {}
    for tag in payload.get("tags") or []:
        if isinstance(tag, dict) and tag.get("name") and tag.get("tag_id"):
            out[tag["name"]] = tag["tag_id"]
    return out


def snapshot(repo: Path, cache_path: Path | None = None, refresh: bool = False) -> list[Node]:
    """Every node in the repository, tags and recency included, cached by head digest."""
    at_head, listed = list_nodes(repo)
    if len(listed) > MAX_NODES:
        raise FlywheelError(
            f"{len(listed)} nodes is above the {MAX_NODES} guard; one get per node "
            "is too slow to do blindly. Raise MAX_NODES or page the list."
        )
    if cache_path and not refresh and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text())
        except Exception:  # noqa: BLE001 - a corrupt cache is a cache miss
            cached = {}
        if at_head and cached.get("at_head") == at_head and cached.get("version") == CACHE_VERSION:
            return [Node.from_dict(d) for d in cached.get("nodes") or []]

    # commit_id -> authored_at. `repo:log` is newest first, so a node's latest
    # touching commit gives an ISO timestamp that sorts correctly.
    commit_time = {}
    try:
        for commit in repo_log(repo):
            cid = commit.get("commit_id")
            if cid:
                commit_time[cid] = commit.get("authored_at") or ""
    except FlywheelError:
        commit_time = {}

    nodes = [get_node(repo, item["node_id"]) for item in listed]
    for node in nodes:
        if node.updated_commit_id and commit_time.get(node.updated_commit_id):
            node.updated_at = commit_time[node.updated_commit_id]
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"version": CACHE_VERSION, "at_head": at_head,
                        "nodes": [n.to_dict() for n in nodes]}, indent=1)
        )
    return nodes


def with_any_tag(nodes: list[Node], tags: list[str]) -> list[Node]:
    wanted = set(tags)
    return [n for n in nodes if wanted.intersection(n.tags)]


def seeds(nodes, tags, kinds, exclude_kinds, limit):
    """Seed nodes for the proposer: the evidence, most recently updated first.

    Two selectors, because tags alone are not enough. Verified 2026-12-27: the
    `Evidence:` and `Screen:` nodes -- the ones that carry the numbers -- come
    back with `tags: []`. So seeds are the nodes carrying a seed tag OR whose
    title starts with one of `kinds`. `exclude_kinds` keeps the standing rules
    (Protocol, Metric, Constraint, ...) out of the seeds while leaving them in
    the inventory, where they belong: they constrain novelty, they are not
    hypotheses.

    Recency is the commit time resolved by `snapshot`; nodes the log does not
    cover sort last.
    """
    wanted, want_kinds, skip = set(tags), set(kinds), set(exclude_kinds)
    picked = [
        n for n in nodes
        if n.kind not in skip and (wanted.intersection(n.tags) or n.kind in want_kinds)
    ]
    picked.sort(key=lambda n: (n.updated_at or "", n.title), reverse=True)
    return picked[:limit]


def open_hypotheses(nodes: list[Node]) -> list[Node]:
    """The real queue: hypothesis claims tagged `open`, standing rules excluded.

    A node counts if it is explicitly numbered H<n> or is tagged `open` and is not
    a standing rule (Protocol, Metric, Constraint, ...). Untagged evidence and
    tagged hypotheses with another status are not in the queue.
    """
    out = []
    for node in nodes:
        if node.kind in STANDING_KINDS or DECISION_RE.match(node.kind):
            continue
        if "open" not in node.tags:
            continue
        out.append(node)
    out.sort(key=lambda n: (n.updated_at or "", n.title), reverse=True)
    return out


def resolve_node(nodes: list[Node], token: str) -> Node | None:
    """Resolve a full node id or an unambiguous id prefix (e.g. 8 hex chars)."""
    token = (token or "").strip()
    if not token:
        return None
    exact = [n for n in nodes if n.node_id == token]
    if exact:
        return exact[0]
    hits = [n for n in nodes if n.node_id.startswith(token)]
    if len(hits) == 1:
        return hits[0]
    return None


def next_h_number(nodes: list[Node]) -> int:
    numbers = [n.h_number for n in nodes if n.h_number is not None]
    return (max(numbers) if numbers else 0) + 1


def _clip(text: str, limit: int = CONTENT_CHARS) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"\n[... clipped at {limit} chars]"


def seeds_block(seed_nodes: list[Node]) -> str:
    """The evidence the proposer reasons over: titles, tags and the numbers."""
    if not seed_nodes:
        return "(no tagged seed nodes in the graph)"
    out = []
    for node in seed_nodes:
        out.append(f"### {node.title}")
        out.append(f"node_id: {node.node_id} | tags: {', '.join(node.tags) or 'none'}"
                   f" | kind: {node.kind} | updated: {node.updated_at[:10]}")
        if node.summary:
            out.append(f"summary: {node.summary.strip()}")
        if node.content:
            out.append(_clip(node.content))
        out.append("")
    return "\n".join(out).strip()


def inventory_block(nodes: list[Node], exclude: set[str] | None = None) -> str:
    """One line per node -- every node, tagged or not, so novelty can be judged.

    The untagged nodes matter: most of the Evidence: and Screen: results carry
    no tag, and an inventory that skips them tells the proposer a result does
    not exist when it does.
    """
    exclude = exclude or set()
    lines = []
    for node in sorted(nodes, key=lambda n: n.title):
        if node.node_id in exclude:
            continue
        tags = ",".join(node.tags) or "-"
        updated = node.updated_at[:10] or "?"
        lines.append(f"- [{tags}] ({node.kind}) {node.title}  ({node.node_id[:8]}, {updated})")
    return "\n".join(lines) if lines else "(no nodes)"
