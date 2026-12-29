# AGENTS.md

Rules for working with the Flywheel research graph and for doing research in this repository.

## Flywheel graph

Research state lives in a Flywheel graph, read and written with the `flywheel` CLI. `FLYWHEEL_API_KEY` and `FLYWHEEL_BASE_URL` are already set in the environment.

- Repository id: `b141d199-377e-44ae-acf0-55b51843f3e0`
- Root / tag scope node: `e45f138a-b8de-4613-a2e0-feb814326a5f` (`tasklets-architecture-search`)

### Reading

- `flywheel graph:get --format json --out -` returns the whole graph. It has no `content`, so use it for structure, titles and tags.
- `flywheel hosted:node:get <node_id> --format json` returns one node with its `content` (the first output line is the JSON).
- `flywheel hosted:lineage:list <node_id> --direction=parents|children` lists the direct neighbours.
- The root node's `graph_tags` are the tag definitions of the scope. A node's assigned tags are the ones in its `tag_ids`.
- Read the relevant nodes before proposing or running anything. Do not repeat a rejected or parked idea without saying why it differs.

### Tags

Keep tags consistent with each node's content:

- `open`: not yet decided or tested.
- `supported`: evidence supports it and it replicated.
- `needs-replication`: a result exists but does not yet meet the replication rule below.
- `rejected`: tested and falsified.
- `accepted`: a decision that has been taken.
- `parked`: superseded by a decision but kept in the graph.

Rules:

- Give a node only the tags that describe its current state. A resolved decision is `accepted`, not `open` and `accepted`.
- Update the title when the content changes the answer. A node saying "owner has not ruled" must not already hold a ruling.
- Never assign `supported` from a single seed or from a maximum over a sweep.

```
flywheel hosted:node-tag:assign <scope_node_id> <node_id> <tag_id> --repository-id <repo>
flywheel hosted:node-tag:remove <scope_node_id> <node_id> <tag_id> --repository-id <repo>
flywheel hosted:node:set <node_id> --repository-id <repo> --field title --value-file <file>
```

`<scope_node_id>` is always the root node above.

### Edges

Edges are lineage relations (parent → child) and are what make the graph a graph. A node that only mentions another in its text is not connected.

Meaning of parent → child:

- **Root → everything:** the node belongs to this research scope. Every node must be a descendant of the root, so the scope tags apply.
- **Hypothesis → experiment or result:** the child tests the hypothesis or is evidence for or against it. An experiment that tests several hypotheses has several parents.
- **Decision → node it affects:** the child is changed, constrained or superseded by the decision.
- **Protocol or review → hypotheses it motivates:** the child follows from it.

Add an edge:

```
flywheel hosted:lineage:add <parent_node_id> <child_node_id> --repository-id <repo> --message "<why>"
```

- Add `--accept-existing` to make a retry a no-op.
- A cycle or a duplicate relation is refused.
- Remove one with `hosted:lineage:remove`.
- To create a new node already connected, use `hosted:node:create --parent <parent_node_id>`.
- Never leave a new node as a loose root.

There is also `hosted:edge:add <graph_node_id> <source> <target>`, a semantic edge between two descendants of a graph node. It is separate from lineage. Use it only for a labelled relation (`--content-file`) that is not "belongs under".

### Writes

- Each write is its own hosted commit and is already published. There is no separate push. Run writes one after another, not in parallel.
- Always pass `--message`.
- Check the result afterwards with `graph:get` or `hosted:node:get`.
- Do not edit or delete existing nodes to rewrite history. Add a new node, retag, or add an edge, and say what changed.
- Each node must be self-contained: claim as the title, and in the content the plan or result, the numbers, the provenance (commit, config, command) and the falsification criterion.

## How to do research

### Before running anything

- Write the hypothesis as one falsifiable claim, with the single change being tested.
- Fix before the run, and record in the node: the success definition, the metric, the number of seeds, the comparison arm, and what result rejects the hypothesis. Do not choose any of these after seeing results.
- Diagnose before designing. Establish why current approaches fail (read the code and configs, evaluate existing checkpoints, look at per-position or per-class metrics) before proposing a new architecture.
- Derive candidates from a mechanism (a capability the failing models lack), not from free-form variation.
- Run a positive control. If a method known to solve the task cannot be reproduced in our harness, debug the harness first.
- Verify claims from papers and from other agents. Mark each reference as verified or unverified, with its arXiv id. Do not cite numbers from memory.

### Running

- Compare against a matched control that differs in one thing only, with the same seeds, in the same batch.
- Screen with a continuous metric (loss, token accuracy, steps to a threshold, per-position error) and several seeds. Exact match alone, or one seed, is not a screen.
- Do not select hyperparameters on the test split. Use a held-out validation split, and evaluate the selected configuration on fresh seeds.
- A maximum over an LR sweep or over seeds is inflated. Report the distribution (one point per seed), not the best run.
- Outcomes that are solved-or-not are bimodal. Report the success rate (k of n, with a confidence interval), not only the mean.
- Keep the recipe, data and evaluation identical across arms. Record commit, dirty working tree diff, config, command and parameter counts.

### Replication rule

- A result is `supported` only if it replicates on fresh seeds (at least 3, and more for bimodal outcomes), beats a depth- and parameter-matched control by more than the seed spread, and was pre-registered as above.
- Anything weaker is `needs-replication`. A claim that does not replicate is `rejected`, with the replication numbers in the node.
- Count the candidates tried, and treat the best of many as a lead, not a result.
- Check that a gain on one task does not cost other tasks.

### Recording

- Record negative results as nodes too, with the numbers, so they are not repeated.
- Put open questions the owner must answer in a decision node tagged `open`, linked to the hypotheses it blocks.
- Do not commit unrelated changes with research changes. Commit code and configs separately from graph edits, with a message that names the node ids involved.

## Tasklets research controller

`research/` contains an experimental sequential research loop. Read `research/README.md` and the
campaign contract before use. The loop is tested with simulated Pi, Flywheel and training
processes only. It is not yet validated on a real GPU, against live Flywheel, or on real interrupted
training. Verify positive control, independent data splits and sorting cache parity before use;
all graph and scientific rules above still apply. The experiment runner is trusted code, not a
sandbox. Never let a screen result promote a claim to `supported`. Dollar and GPU-hour budget
limits are not enforced. Persist the database, checkpoints and candidate bundles; reconcile any
ambiguous process or checkout before resuming.
