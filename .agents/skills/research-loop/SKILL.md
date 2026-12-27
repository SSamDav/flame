---
name: research-loop
description: Run the tasklets architecture search loop end to end -- status, propose hypotheses from the Flywheel graph and the measured leaderboard, judge them, accept a candidate into the graph, and record evidence back. Use when Samuel asks what to run next, when the graph has gone quiet, when a line was rejected, or after an experiment finishes.
---

# Research loop

## What this is for

The graph is a record, not a generator. Between 2026-12-21 and 2026-12-27 the
loop was broken at both ends: no new hypothesis was created (0 nodes added),
and proposals that were generated never reached the graph or a run. Both ends
now have a command. The loop is:

```
status  ->  propose  ->  judge  ->  [HUMAN GATE] accept  ->  implement+run
   ^                                                              |
   +--------------- record (evidence, CSV artifacts, verdict) ----+
```

The scripts read the graph and the results table; only `accept.py --apply`
and `record.py --apply` touch Flywheel, and only after you have seen a dry run
or a human has approved the candidate.

## Procedure

1. **`status.py` first.**
   `python3 tools/research_loop/status.py`
   Read the real open queue (standing rules like Protocol/Metric/Constraint are
   excluded), accepted-but-unrecorded hypotheses, the latest batch and the
   leaderboard. The loop does NOT stop because the queue is long: a long queue
   is work to do, not a reason to stop generating. If a queue item already has
   evidence, record its verdict/reconcile its tag before proposing a new batch.

2. **Propose** (dry run only if you changed prompts/facts or want to see seeds):
   `python3 tools/research_loop/propose.py --dry-run` then
   `python3 tools/research_loop/propose.py`
   Output lands in `tools/research_loop/out/<timestamp>/` as `candidates.json`
   and `candidates.md`. Every batch must contain at least one `exploit`
   (one-variable mutation of the current best arm, anchored to a leaderboard
   number and an existing config) and one `explore` candidate.

3. **Judge** (different backend than the proposer):
   `python3 tools/research_loop/judge.py --in tools/research_loop/out/<timestamp>`
   Writes `ranking.json` and `top.json`. Candidates that duplicate existing
   nodes or previously proposed (and cancelled) candidates are dropped.

4. **Human gate.** Show Samuel the survivors from `top.json` with scores,
   falsifier, base config, single change and estimated minutes. Do not create
   nodes or queue runs without his word.

5. **Accept** (only on his word):
   `python3 tools/research_loop/accept.py --from tools/research_loop/out/<timestamp> --id C2`
   is a dry run that shows the node content and the Flywheel commands; add
   `--apply` to create the `H<n>:` node, contain it, link it to its parent
   nodes, tag it `open`, commit, and write `RUN_BRIEF.md`.

6. **Implement and run** following `RUN_BRIEF.md`: copy the base config, make
   the one change, write the equivalence/param-count test, generate the uniform
   commands file, run via `tools/run_and_eval_sweep.py`, evaluate.

7. **Record evidence** (this is what makes the next proposal smarter):
   write the evidence markdown (numbers, commands, seed, commit hash, what
   would falsify), then
   `python3 tools/research_loop/record.py --node <H-id> --title "Evidence: ..." \
       --evidence-file /tmp/evidence.md --artifact results/<csv> --verdict needs-replication`
   (`--apply` stages and commits; dry run prints the commands). `--verdict
   supported` is refused without `--gate-ok` -- the gate is 3 seeds, >=2 tasks,
   improvement > 2 sigma, baseline reproduced from the paper. Anything less is
   `needs-replication`.

8. **Back to 1.** `record.py` moves the hypothesis off the `open` queue, so the
   next batch sees new evidence instead of the same dead ends.

## Switching harness

One line in `configs/research_loop.toml`:

```toml
[propose]
agent_cmd = ["claude", "-p"]     # or ["pi", "--print"], ["opencode", "run"], ...
```

The contract is the same for all of them: the prompt is the last argv element,
stdin is closed, and the answer is JSON on stdout. Nothing else in the loop
changes when you switch.

## Hard rules

- **Never train from here.** The verifier is `tools/tier0.py` and
  `tools/exp_run_baselines.py`, and it is the only thing that decides a claim.
- **Never create a node without Samuel's approval.** `accept.py` and
  `record.py` refuse to run unless `--apply` is passed, and refuse to stage if
  Flywheel already has pending work you did not stage.
- **Artifacts belong on the Evidence node**, never on the hypothesis.
- **Never invent numbers in `prompts/facts.md`.** Take them from the nodes and
  cite the node id. The leaderboard is generated from `results/*.csv`, not
  written by hand.
- A candidate whose falsifier has no number -- or whose `cheapest_test` does
  not add up (`runs = arms * tasks * seeds * lrs`) -- is rejected by the
  validator, not sent to the judge.
- One seed is noise. If a test cannot be settled without the paired 10-seed
  protocol, the candidate has to say so in `risks`.

## Layout

```
configs/research_loop.toml        config: seeds, harness commands, budget
tools/research_loop/graph.py      read-only Flywheel snapshot, tags + recency from repo:log
tools/research_loop/results.py    leaderboard from results/*.csv
tools/research_loop/state.py      prior batches + accepted ledger (state.json)
tools/research_loop/harness.py    the harness contract + JSON extraction
tools/research_loop/propose.py    propose candidates (validated, exploit+explore)
tools/research_loop/judge.py      rank them, write top.json
tools/research_loop/accept.py     create the H<n>: node + edges + open tag (human gate)
tools/research_loop/record.py     Evidence node + CSV artifacts + verdict tag
tools/research_loop/status.py     queue, accepted, latest batch, leaderboard, next step
tools/research_loop/prompts/      facts.md, propose.md, judge.md -- editable
tools/research_loop/out/          run output, gitignored
tools/research_loop/state.json    accepted candidates -> node ids
```
