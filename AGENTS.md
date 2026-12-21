# AGENTS.md

## Flywheel graph (tasklets-architecture-search)

Research state lives in a Flywheel graph, read and written with the `flywheel` CLI. `FLYWHEEL_API_KEY` and `FLYWHEEL_BASE_URL` are already set in the environment.

- Repository id: `b141d199-377e-44ae-acf0-55b51843f3e0`
- Root / tag scope node: `e45f138a-b8de-4613-a2e0-feb814326a5f` (`tasklets-architecture-search`)

### Reading

- `flywheel graph:get --format json --out -` returns the whole graph. It has no `content`, so use it for structure, titles and tags.
- `flywheel hosted:node:get <node_id> --format json` returns one node with its `content` (the first output line is the JSON).
- `flywheel hosted:lineage:list <node_id> --direction=parents|children` lists the direct neighbours.
- The root node's `graph_tags` are the tag definitions of the scope. A node's assigned tags are the ones in its `tag_ids`.

### Tags

The tags are `open`, `supported`, `needs-replication`, `parked`, `rejected` and `accepted`. Keep them consistent with each node's content:

- Give a node only the tags that describe its current state. A resolved decision is `accepted`, not `open` and `accepted`.
- Use `parked` for a node that a decision has superseded but that stays in the graph.
- Update the title when the content changes the answer. A node saying "owner has not ruled" must not already hold a ruling.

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
- **Hypothesis (H*) → experiment (E*) or result:** the child tests the hypothesis or is evidence for or against it. An experiment that tests several hypotheses has several parents. E2 sits under H4 and H5.
- **Decision (D*) → node it affects:** the child is changed or superseded by the decision. D1 sits above the objective and the single-model constraint, which it parked.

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

### Rules for writes

- Each write is its own hosted commit. Run them one after another, not in parallel.
- Always pass `--message`.
- Check the result afterwards with `graph:get` or `hosted:node:get`.
