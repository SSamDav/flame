# AGENTS.md — architecture search on Tasklets, recorded in Flywheel (local CLI)

This repo is a fork of `zaydzuhri/flame` pinned at branch `tasklets` (commit `22e6739`, 2026-12-18).
It exists to run **one** kind of work: propose an architecture change, train it on Tasklets, and keep a
verifiable record of what was claimed, run, and concluded. The record lives in Flywheel, driven **only**
through the local CLI. Do not use the hosted MCP surface (`https://flywheel.paradigma.inc/mcp-server`);
it needs an account and is out of scope here.

Environment, pins and the smoke-test procedure: `ENV-NOTES.md` + `requirements.lock.txt`. Read them
before touching the venv; the dependency diamond is not negotiable.

## 1. The knowledge graph: what goes in it

Flywheel stores a directed graph in `<repo>/.flywheel/` (SQLite). It is ignored by git and it is the
authoritative record of the research loop. One graph per line of inquiry.

The graph already seeded here is `tasklets-architecture-search` (`e45f138a-b8de-4613-a2e0-feb814326a5f`).
It holds `H1`, `H2`, `H3`, a `Gap` node, and a `Constraint` node. Assume it is the only graph unless you
create another deliberately.

**Node anatomy** (six fields only — `title`, `slug_name`, `summary`, `content`, `origin_host`,
`external_transcript_ref`; anything else is dropped):

- `title` — one falsifiable claim or one fact. Written so it can be tagged `supported` or `rejected`
  without rewording. "H1: a hybrid of full attention and linear attention beats both pure families at
  equal params and state" is a title. "experiment 3" is not.
- `content` — the evidence body: run commands, numbers, seed, task, commit hash, and what would
  falsify it. Plain text/markdown.
- `summary` — one line, used by `repo:node:search`.
- Existing graph convention: prefix a hypothesis `H<n>: `, an experiment `E<n>: `, a decision `D<n>: `,
  a fact `F: `.

**Containment** — every node lives under a container (`repo:containment:assign <container> <child>`).
Without it a node is root-level, and `repo:edge:add` will refuse it.

**Edges** — semantic relations between two descendants of the same graph. Edge content is a free
text file (`--content-file`). Use one relation word in the content and keep it stable, e.g.
`tests`, `contradicts`, `refines`, `depends-on`, `replicates`. Duplicated (source, target, relation)
is an error that names the existing edge — reuse it, do not fight it.

**Tags** are **not** free-form. A tag must be defined under a scope node before it can be assigned, or
you get `tag assignment requires an active tag`. Definitions already committed under the graph:

| tag | id |
|---|---|
| `open` | `3a860713-174a-40ef-86d7-9899d24df79b` |
| `supported` | `473e378e-347a-4b7e-a2fe-c14a709faf4a` |
| `rejected` | `f47f97be-a110-4ae1-8459-3e684d374889` |
| `needs-replication` | `984f03d1-2958-4882-80b5-5a3bc864ccfb` |

Lifecycle to follow: a new hypothesis is `open`; when evidence lands, either `supported` or `rejected`;
if it is supported on one run but the gate has not been met, `needs-replication`.

**Artifacts** are the bytes that prove a node: the results CSV, the log, the diff, the config JSON.
`repo:artifact:attach <node|edge> <owner_id> --file=<path> [--name --media-type --notes --tags]`
copies them into the repository. Attach results to the experiment node, never to the hypothesis node.

## 2. Command recipes (verified on this repo, 2026-12-19, v0.2.111)

`export PATH="$HOME/.local/bin:$PATH"` first. Always pass `--repo <path>` and `--format=json` when
you need to parse.

```bash
# read before you write
flywheel repo:status --repo . --format=json          # staging digest, head, last_backup
flywheel repo:node:list --repo . --format=json       # all nodes; --root-only for graph roots
flywheel repo:node:get <node_id> --format=json       # {node, tags, tag_relation_digests, at_head}
# search: --under does NOT walk containment (see gotchas), so search wide and filter by graph
flywheel repo:node:search "router" --repo . --limit 50 --format=json \
  | jq '.nodes[] | select(.container_node_id=="<graph_id>")'
flywheel repo:node:list --repo . --format=json | jq '[.nodes[] | select(.container_node_id=="<graph_id>")]'

flywheel repo:tag:list <scope_node_id> --repo . --format=json

# stage
flywheel repo:node:create --repo . --title "E1: ..." --format=json
flywheel repo:containment:assign <container> <child> --repo . --ordinal 0
flywheel repo:node:set <node_id> --field=content --value-file=/tmp/evidence.md --repo .
flywheel repo:tag:define <scope_node_id> --definition-file=/tmp/tag.json --repo .
flywheel repo:node-tag:assign <scope_node_id> <node_id> <tag_id> --repo .
flywheel repo:edge:add <graph_id> <source_id> <target_id> --content-file=/tmp/rel.md --repo .
flywheel repo:artifact:attach node <node_id> --file=results/e1.csv --name=e1.csv \
    --media-type=text/csv --notes="3 seeds, multi_recall" --tags=results --repo .

# inspect, then commit
flywheel repo:diff --repo . --staged --format=json    # complete pending result, offline
flywheel repo:commit --repo . -m "E1: hybrid ... (multi_recall, 3 seeds)" --format=json
flywheel repo:log --repo . --format=json
```

`repo:commit` needs `--repo` and `-m`; the retired bare `flywheel commit` fails. `repo:node:get`
nests everything under `node`/`tags` — read `d["node"]["title"]`, not `d["title"]`.

To change a field there is only `repo:node:set` (`DESTRUCTIVE`, overwrites): write the new value to a
file and stage it. A `--value-file` containing the word `null` **clears** the field.

### Verified gotchas (v0.2.111, 2026-12-19)

- **`--under` does not traverse containment.** `repo:node:search --under <container>` matches the named
  node and nothing beneath it, and `repo:subtree:list <container>` returns `[container]`. Graph
  membership is only readable through `repo:node:list` → `container_node_id`. Search wide, then filter.
  A miss also prints "A miss does not prove the idea is new" — read it as a warning, not a result.
- **`repo:node:list --root-only` lists nodes without a *lineage* parent, not graph roots.** Nodes made
  with `node:create` + `containment:assign` do not appear there. The graph itself is the node whose id
  equals the `container_node_id` of its members.
- **Tags must be defined before assignment** (`tag assignment requires an active tag`), and the tag
  belongs to the scope node you define it under (we use the graph container node); `repo:tag:list <scope_node_id>` shows them.
- **Edges need both endpoints already contained in the graph.** A duplicate (source, target, relation)
  is an error naming the existing edge.
- **`repo:node:get` nests the payload**: `d["node"]["title"]`, `d["tags"]` (names are under each item's
  `name`); the artifact list is a separate command (`repo:node-artifact:list <node_id>`).
- **`repo:commit` needs `--repo` and `-m`**; `flywheel commit` is a retired command name.
- **`--value-file` with the text `null` clears the field.** There is no partial field edit; you stage
  the whole new value.


## 3. Rules of engagement

1. **One writer per repository.** Run `repo:status` before staging. If `staging.digest` shows work you
   did not stage, stop and ask — never commit or discard someone else's pending batch. For parallel
   agents use `repo:apply` (JSON job with a `job_key`, `--dry-run` first, `--session` for a stream);
   it commits atomically without touching shared staging.
2. **Never edit `.flywheel/` by hand**, never let a second OS or a second tool open it, and keep it out
   of git (`.flywheel/` is in `.gitignore`). Backups are the user's job; `repo:doctor` reports `last_backup`.
3. **Evidence or it did not happen.** A node claiming a result carries the run command, seed, task,
   git commit of this repo, and the results CSV as an artifact. Numbers without an artifact are
   tagged `open`, not `supported`.
4. **The gate before any tag promotion**: 3 seeds, ≥2 tasks, improvement > 2σ of seed variance, and
   the baseline reproduced from the paper. Anything short of that is `needs-replication`.
5. **Record failures too.** A rejected hypothesis is the most valuable node in the graph; it is what
   stops the loop from retrying it. Title it `H<n>: ... (rejected: <reason>)` *and* tag it `rejected`.
6. **Do not duplicate the SamWiki.** Literature, concepts and idea connections belong in the user's
   Logseq graph, not here; this graph holds tasklets-specific evidence and decisions, and a node may
   carry a SamWiki page reference in its content.

## 4. The loop

```
read repo:status + node:list + node:search        # what is already known/refuted
   -> pick an `open` hypothesis, or create one
   -> copy an existing config (configs/<arch>_1M.json) into custom_models/<name>/
   -> train with the recipe in ENV-NOTES.md, eval with evaluate.py, keep the CSV
   -> stage: experiment node + containment + artifact + edge to the hypothesis
   -> repo:diff --staged -> repo:commit
   -> gate: met? promote tag (supported / rejected / needs-replication) in ONE more commit
```

Architecture lives in `custom_models/<name>/` (copy the GRU or SBA template: a config class, a
`*_layer.py`, and a `modeling_*.py` exposing `ForCausalLM`); the training and eval path stays
untouched so numbers remain comparable with the paper. Full attention configs need `flash-attn`,
which is **not** installed yet — a transformer baseline run will fail on import until it is.

## 5. Unknowns, stated

- The `repo:apply` job schema is not documented here because it could not be verified without risking
  a real edit; use `--help` and `--dry-run` before the first real job.
- Artifact de-duplication, `repo:gc` and `repo:revert` are unexercised on this repository.
- `--staging-digest` on `repo:commit` would make commits race-safe; not yet used by us.
- Whether `repo:node:branch` (lineage) is the intended way to make competing explanations visible in
  `--under` / `subtree:list` traversal is unverified. If competing explanations matter, test that first.


## Durable research controller prototype

`research/` contains an experimental local controller; read `research/README.md` before using it.
The controller is not an autonomous research loop. It does not publish to Flywheel, verify
preregistration, enforce model constraints or GPU/LLM budgets, or automatically execute the
Tasklets protocol. Keep following the scientific and graph rules above. Treat a submitted
`protocol_node_id` as unverified, manually confirm the graph and protocol before running,
and do not use a controller result as proof of replication.

Use `uv run --no-project python -m research.cli --help` for the standard-library control plane,
or `uv run research --help` after the project and its dependencies are installed. Persist the
SQLite database and experiment artefacts outside disposable directories. On interrupted
commands, reconcile process state and validate checkpoint integrity before explicit recovery;
never automatically retry an ambiguous operation. Commands in experiment specs are unsandboxed.
