# rwkv7 arm (rung 0b) — the init bug, the fix, and the post-fix numbers

Status: **closed 2026-12-22**. The init fix (`ac070db`, `02dc920`) and the stale-dump fix (`7295c48`)
are in `train.py` / `tools/run_rung0b_tier0_candidates.sh`; the arm was rerun after them.
Verdict: **RWKV-7 does not solve modular addition** (exact 0.0033 at its best LR), and every rwkv7
number recorded before the fix is invalid.

Measured 2026-12-22 on `themachine` (RTX 5060 Ti 16 GB), `fla` 0.6.2, torch 2.16.0+cu132,
seed 42, 12,500 steps, batch 128, max sequence length 1024, LR sweep {1e-4, 1e-3, 1e-2}.

## The bug: 68.6% of the params were never initialised

`flame/train.py` builds the model on the meta device, so `to_empty` materialises parameters
*without* running the modules' `_initialize_weights`. Measured with a NaN sentinel:
**101,184 of 147,520 params (68.6%) of `rwkv7_1M` were never initialised** — the mixer was dead and
`o_proj == 0`. (Same probe: `hgrn2` 0.1%, `comba` 8 params, everything else 0.)

Two more faults surfaced only once it was run for real, on GPU:

- `RWKV7FeedForward._initialize_weights` builds `ddd = torch.ones(...)` with no device, so `x_k`
  stayed on CPU and the first forward died with `Tensor device mismatch` (`addcmul cuda:0 vs cpu`).
  The hook now walks params *and* buffers back to the model device; `tests/test_rwkv7_init_parity.py`
  checks it on CUDA.
- The rung 0b script reused the `exp/` dumps, so a "finished" run was 9 s of resuming yesterday's
  (dead) checkpoint. Fixed with `rm -rf $OUT` per run.

All pre-fix CSVs were moved to `results/invalidated_rwkv7_init_bug/`, whose README says
"do not cite". **Anything measured on rwkv7 before 2026-12-22 12:47 is a measurement of a dead mixer.**

## Post-fix numbers — modular_addition, seed 42

| LR | exact | token | (pre-fix, same LR: exact 0.0000 / token 0.1073) |
|---|---|---|---|
| 1e-4 | 0.0000 | 0.3653 | dead mixer |
| 1e-3 | 0.0000 | 0.2641 | dead mixer |
| 1e-2 | **0.0033** | **0.5640** | dead mixer |

The fix moves token accuracy 0.107 → 0.564 at 1e-2 and 0.107 → 0.365 at 1e-4, i.e. the mixer is
alive and learning — but exact-match accuracy stays at 0.0033. This is not "the model trains now,
so it solves the task".

**Not read here:** the two stage-2 runs (flip-flop and multi-recall, at the LR stage 1 selected) and
`/tmp/rung0b_valloss.txt`. Those two CSVs were written after `results/` left git (2026-12-22 13:03),
so they exist only on the run machine, and the LR that stage 1 selected is therefore unknown from
this side. They are the only gap in this page.

## Rung 0b, same CSVs and same protocol (seed 42)

Best of the three LRs per arm; the other arms were unaffected by the init bug.

| arm | modular_addition exact / token | flip-flop (1e-3) | multi-recall (1e-3) |
|---|---|---|---|
| `rwkv7` | **0.0033 / 0.5640** (1e-2) | not read | not read |
| `hgrn2` | 0.0000 / 0.2587 (1e-3) | 1.0000 | 0.0000 (token 0.0102) |
| `mesa_net` | 0.0000 / 0.3778 (1e-3) | 1.0000 | 0.7747 |
| `comba` | 0.0493 / 0.8201 (1e-3) | 1.0000 | 0.8117 |

Four linear mixers, four nulls on modular addition; the best of them (`comba`) reaches 0.0493 exact.
`hgrn2`'s multi-recall 0.0000 (token 0.0102) is suspicious on its own and is not this page's subject.

## Against the paper

The Tasklets paper (arXiv 2611.27607v1) **does not test RWKV-7** — its linear-family arm is RWKV-6
(Peng et al., 2024), a different recurrence (it keeps the `vk^T` term that v7 removes). So there is no
paper number for this arm to be compared against; the rung 0b arm was deliberately chosen *newer* than
the paper's.

What the paper does say, and what our numbers reproduce: in its main table exactly two architectures
reach exact 1.0 on modular addition — the two nonlinear RNNs, LSTM and GRU — while every
diagonal-linear and delta-rule mixer sits in 0-0.05. Its protocol (Table 1) is 3 runs per
architecture-task over the same LR grid, the **lowest-validation-loss** run evaluated on test, seed 42,
12,500 steps. Our four rung-0b mixers land in that same band, so the rwkv7 null is not an artefact of
this harness.

## Caveats

- **One seed (42)** for every rwkv7 number here. On the hybrid `lstm_attn_nope_2l` the modular-addition
  spread across four seeds was 0.28-1.00, so a single seed is not a strong claim in either direction —
  but at 0.0033 exact the null does not need one.
- `fla` 0.6.2 ships `RWKV7Attention` with a "potentially buggy" warning and recommends cross-checking
  against BlinkDL/RWKV-LM. **No cross-check was done.** The numbers above are what this implementation
  does, not a claim about RWKV-7 the architecture.
- The fix rewrites the init path for every `fla` mixer that has `_initialize_weights`; it was verified
  with a sentinel probe and a CUDA unit test, not by retraining the other arms (which needed no retrain).
- Params are not matched across the rung: `rwkv7_1M` 147,520 with SwiGLU vs `lstm_2l` 112,320 without.

## Files and commits

- `flame/train.py` — `_reinit_fla_mixers` (`ac070db`, device handling `02dc920`).
- `tools/run_rung0b_tier0_candidates.sh` — `rm -rf $OUT` per run (`7295c48`).
- `tests/test_rwkv7_init_parity.py` — sentinel + CUDA device check.
- `results/invalidated_rwkv7_init_bug/` — the pre-fix CSVs, kept as the record of the bug.
