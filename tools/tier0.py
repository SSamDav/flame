"""Tier-0 task set for the Tasklets screening protocol, in one place.

The protocol lives in the Flywheel graph (`Protocol: two-tier screening`, container
e45f138a). Tier 0 is the cheap first screen: 1 seed, ~7 min per run, and it compares only
against baselines run at the same budget. It never promotes a tag above `needs-replication`.

Set as of 2026-12-22: counting, multi-recall, modular-addition, sorting (4 tasks).

  * D6 (2026-12-22) swapped `flip-flop` out for `counting`. flip-flop saturated: 14 of the
    15 architectures we have results for reach >= 0.99 (minimum 0.954), so it cannot
    discriminate between candidates. counting does discriminate -- the paper's table spans
    0 to 0.77 across its 24 architectures and no architecture solves it (>= 0.9).
  * D7 (2026-12-22) added `sorting` as a 4th task. It is not redundant with counting:
    across the paper's 24 architectures the two correlate only weakly (Pearson +0.30,
    Spearman +0.47, ~22% shared variance), sorting has 6 architectures at exactly 0.00
    while counting has none, and their leaders differ (counting .77/.77/.77; sorting
    .45/.42/.36). Cost: tier 0 grows from 3 to 4 tasks, +33% GPU per candidate.
  * Caveats recorded with the decisions: counting has only 4 labelled positions and
    exact-match 0.0237, so it is a coarse metric and ties are uninformative. sorting is
    the harder of the two (best 0.45 in the paper, 0.0013 for our lstm+attn hybrid), so a
    candidate can fail it while still being interesting -- read it as a ranking axis, not
    as a pass/fail gate. `tools/eval_by_position` cannot diagnose either of the
    generated-sequence tasks (full_copy, reverse_copy, sorting): teacher-forced only.

Baselines and candidates both read the list from here, so the sets cannot drift apart.
"""

TIER0_TASKS = ["counting", "multi-recall", "modular-addition", "sorting"]

# The paper's full distinct task list, for tier 1 (`reversal` is an alias of reverse_copy).
ALL_TASKS = [
    "anbncn-language", "counting", "dyck-language", "flip-flop", "full-copy",
    "fuzzy-recall", "memorization", "modular-addition", "multi-recall",
    "multi-stack-ops", "noisy-recall", "permutation-composition", "reverse-copy",
    "selective-copy", "single-stack-ops", "sorting",
]
