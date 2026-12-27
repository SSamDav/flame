# Propose candidate hypotheses for the tasklets architecture search

You are proposing the next experiments for a small, compute-limited research
project. Read the evidence below, then propose {{N}} candidate hypotheses.

Half of the job is exploitation: take the best arm we have measured and change
ONE thing about it. The other half is exploration: a mechanism the graph has
not touched. A batch with no exploit candidate never improves the best number;
a batch with no explore candidate never finds a new line.

## What the project already knows
{{FACTS}}

## The measured leaderboard (results/*.csv)
{{LEADERBOARD}}

## What was already proposed in earlier batches (do not repeat these)
{{PRIOR}}

## Seeds -- the most recently updated closed lines and open questions
{{SEEDS}}

## What is already in the graph -- every node, tagged or not (do not re-propose these)
{{INVENTORY}}

## Existing config files (base_config must name one of these)
{{CONFIGS}}

## Operators
Build each candidate by applying ONE named operator to the evidence, and name
the operator you used. Quality alone produces near-duplicates of what exists;
diversity alone produces trivia. Both are failures.
- `invert-failure` -- the line closed one way; what would make it close the other?
- `combine` -- two closed lines whose mechanisms interact.
- `swap-order` -- an order or position question a closed line leaves open.
- `scale` -- the effect was measured at one size; where does it break?
- `change-verifier` -- the metric may be why it failed; what would a better-posed test show?
- `relax-constraint` -- which of the project's hard constraints is actually load-bearing?
- `port-from-paper` -- an architecture or trick from the literature not yet tried here.
- `fix-and-retry` -- a closed line with a suspected implementation artifact; retry it once the artifact is fixed.

## Candidate kinds
- `exploit` -- at least one candidate (at least two when N >= 4) must start from
  the top of the measured leaderboard (or from a config the graph calls the
  current best) and change exactly ONE thing: one mechanism, one hyperparameter,
  one position. Name the arm and number it must beat in `current_best`, and put
  the existing config that is its starting point in `base_config`. A candidate
  that merely renames an existing config, or that changes several things at
  once, is not an exploit.
- `explore` -- at least one candidate must be a genuinely new mechanism or line,
  not a variant of the current best.

## Budget
{{BUDGET}}

## Rules
- One architecture and one weight set across all tasks. Never propose per-task
  heads, task-id conditioning, or per-task fine-tuning.
- The falsifier MUST contain a number and a comparison sign. It is the bar,
  registered before the run. A candidate whose falsifier cannot be written as a
  number is not a candidate.
- `current_best` MUST quote a number from the leaderboard (or explain which
  number is missing and why).
- `base_config` MUST be an existing filename from `configs/` listed above
  (e.g. `hybrid2l_al_mlp0_nope_1M.json`). `code_change` is one sentence and must
  describe the SINGLE change to that config/implementation. `control` names the
  concurrent control arm (usually the unchanged base config) that shares the
  run recipe and seed.
- `cheapest_test` must state `tier`, `tasks`, `seeds`, `arms` (candidate +
  control = 2 usually), `lrs`, `runs` and `est_min`. `runs` MUST equal
  `arms * tasks * seeds * lrs`. At tier 0 and tier 2, `tasks` may only name
  tier-0 tasks: counting, multi-recall, modular-addition, sorting. One seed is
  noise for modular_addition and sorting; say so in `risks`.
- Name the node ids you derived from in `parents` (full ids or the 8-char ids
  printed in the inventory; they are checked against the graph).
- `why_novel` must name the existing node(s) this is NOT. "This has not been
  tried" is not an answer if the inventory already contains it.
- Do not repeat any candidate from the earlier batches listed above; a repeat
  with no new evidence is a wasted call. If new evidence changes the case,
  name that evidence node in `why_now`.
- Estimate cost honestly, in the same units as the budget above. An idea that
  needs more GPU than is available is still useful, but it must say so.
- Do not propose a training-code change you cannot describe in one sentence.

## Output
Reply with JSON only. No prose before or after; a markdown fence is tolerated.
It must validate against this schema:

{{SCHEMA}}
