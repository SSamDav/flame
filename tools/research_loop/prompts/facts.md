# Tasklets -- what the graph has already established

Distilled from the Flywheel graph `tasklets-architecture-search`. Numbers are
verbatim from the nodes; the node id is in brackets. Keep this file short and
current: it is the difference between a proposer that knows the project and one
that re-derives it. Update it from the graph, never from memory.

## The verifier -- do not propose against anything else
- Metric: mean task accuracy over the full suite, guarded by the worst-task
  delta against the best baseline per task [ee898368].
- tier 0 = 4 tasks (counting, multi-recall, modular-addition, sorting), 1 seed,
  ~3 min per training run on the 5060 Ti. tier 1 = all 17 tasks, 3 seeds.
  tier 2 = budget-matched ablation [f76e87e5].
- Current best measured numbers come from `results/*.csv`, rendered as the
  leaderboard below; this file is for rules and closed mechanisms only.
- A real claim needs the paired 10-seed protocol, with a positive control, a
  held-out val split and positional metrics, before any new candidate [f0bb4395].
  One seed is noise, and the learning rate amplifies it: the same command at
  seed 42 differs by 0.05-0.13 at lr 1e-2.
- Baselines must be best-of-3-LR at the same budget. A single LR underestimates
  (transformer 0.39 -> 0.77, gdn 0.33 -> 0.51).
- Hard constraint: one architecture and one weight set across all tasks -- no
  per-task heads, no task-id conditioning, no per-task fine-tuning.
- The harness must reproduce the paper's accuracies for transformer, GLA,
  gated-deltanet, Mamba2 and GRU before it is trusted [086f0504].

## Closed lines -- these are seeds, not conclusions
- KDA is rejected on counting: 0.553 against the Transformer's 0.775 (seed 42) [1ed19241].
- sLSTM scale control: the state-dependent ratio c/n is required; a bounded
  scale alone gives 0.0463 exact [0ccaa452].
- Smeared keys recover multi-recall (0.0000 -> 0.9987) and cost counting
  (-0.2425): node 6011f159's joint prediction fails [26ce1a5d].
- The parallel LSTM+attention fusion is rejected on tier-0 (seed 42) [0254c9c6].
- Every linear/attention architecture tried so far fails modular_addition; the
  open question is why [337148d8].

## Live leads
- Depth unlocks sorting (0.0013 -> 0.44-0.64 across four mixer orders), and the
  layer before the readout decides modular_addition [02553854, H11 fdce267b].
- Attention presence, not the positional scheme, lifts multi_recall (0.98-0.99
  vs 0.94); the NoPE-vs-RoPE difference is not established [ecfe5090].
- The modular_addition failure is length-bounded: current linear architectures
  solve it at short T and break above a T* that a negative-eigenvalue GDP pushes
  out [20b52d37].
- Suspected artifact, not a result: every GDN/GDP run so far used beta in (0,1)
  with a decaying gate, so no layer could rotate its state, and the weight-decay
  parameter groups are still unconfirmed [e8242190].
