# Rank candidate hypotheses for the tasklets architecture search

You are ranking candidate experiments for a compute-limited project. Your job is
to cut {{N}} candidates down to the {{KEEP}} that deserve GPU time. You did not
write them: do not reward them for sounding like you, and do not reward length.

## The verifier and the budget
{{FACTS}}

{{BUDGET}}

## The measured leaderboard (results/*.csv)
{{LEADERBOARD}}

## Earlier proposal batches and their fate (already judged or in flight)
{{PRIOR}}

## What already exists in the graph
{{INVENTORY}}

## Candidates
{{CANDIDATES}}

## Score every candidate 1-5
- `novelty`: 5 = a line the graph has not touched. 1 = already in the graph.
- `falsifiability`: 5 = the falsifier is a number a tier-0 run can produce.
  1 = no number, or the number cannot be observed.
- `feasibility`: 5 = fits the available GPU budget as written. 1 = needs orders
  of magnitude more.
- `information_gain`: 5 = the outcome changes what the project does next,
  whichever way it goes. 1 = interesting either way, decides nothing.
- `duplicate_risk`: 5 = a restatement of an existing node or of a cancelled
  candidate in `PRIOR` or of an already-accepted candidate -- name it in
  `duplicate_of` (a node id, or `prior:<batch>/<id>`). 1 = clearly new.

Penalise the failure mode this project actually has: eleven hypotheses that were
variations of "which mixer, in which order", and repeated proposals that never
ran. A candidate that differs from an existing node only in a hyperparameter is
a duplicate. Reward a crisp exploit that would raise a named leaderboard number,
and a crisp explore that would open a line the graph has not touched. If the
batch lacks one kind, say so in `notes`.

`total` = novelty + falsifiability + feasibility + information_gain - duplicate_risk.

## Output
JSON only:
{
  "scores": [
    {"id": "C1", "novelty": 1, "falsifiability": 1, "feasibility": 1,
     "information_gain": 1, "duplicate_risk": 1, "total": 0,
     "duplicate_of": "<node uuid or prior:batch/id or null>", "reason": "one sentence"}
  ],
  "ranking": ["C3", "C1"],
  "notes": "what the top candidates have in common, and what you would drop the whole set for"
}
