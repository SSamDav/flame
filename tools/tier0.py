"""Tier-0 task set for the Tasklets screening protocol, in one place.

The protocol lives in the Flywheel graph (`Protocol: two-tier screening`, container
e45f138a). Tier 0 is the cheap first screen: 3 tasks, 1 seed, ~7 min per run, and it
compares only against baselines run at the same budget. It never promotes a tag above
`needs-replication`.

Changed 2026-12-22 (decision D6): `flip-flop` out, `counting` in.

  * flip-flop saturated: 14 of the 15 architectures we have results for reach >= 0.99
    (minimum 0.954), so it cannot discriminate between candidates.
  * counting does discriminate: the paper's own table spans 0 to 0.77 across its 24
    architectures, and no architecture solves it (>= 0.9). sorting is harder still
    (best 0.45) but stays in tier 1 -- it is the harder of the two and tier 0 should
    stay cheap.
  * sorting and counting are the two cells the paper leaves open, so a candidate that
    moves either one is a real result rather than a reproduction.
  * Caveat recorded with the decision: counting has only 4 labelled positions and
    exact-match 0.0237, so it is a coarse metric; ties are uninformative.

Baselines and candidates both read the list from here, so the sets cannot drift apart.
"""

TIER0_TASKS = ["counting", "multi-recall", "modular-addition"]

# The paper's full distinct task list, for tier 1 (`reversal` is an alias of reverse_copy).
ALL_TASKS = [
    "anbncn-language", "counting", "dyck-language", "flip-flop", "full-copy",
    "fuzzy-recall", "memorization", "modular-addition", "multi-recall",
    "multi-stack-ops", "noisy-recall", "permutation-composition", "reverse-copy",
    "selective-copy", "single-stack-ops", "sorting",
]
