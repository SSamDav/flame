# sLSTM arm (rung 0c) — implementation notes, measured

Status: implemented, equivalence-tested, smoke-trained. NOT committed. Not yet run on the 12,500-step grid.
Measured 2026-12-22 on `themachine` (RTX 5060 Ti 16 GB), `fla` 0.6.2, torch 2.16.0+cu132.

## Sources
- Paper: xLSTM — Beck et al., arXiv 2405.04517v2 (2024-10-08), §2 stabilised sLSTM (`exp` input gate, sigmoid forget, state normaliser `n`, offset `m`).
- Compute kernel: `fla.ops.slstm.fused_recurrent_slstm` (Triton, CUDA-only, per-timestep loop, `cu_seqlens` only, no mask).
- Reference: `fla.ops.slstm.naive_recurrent_slstm` — used as the correctness oracle and as the padded-batch path.
- Upstream `NX-AI/xlstm`: no reusable layer on `main` (404) — nothing to vendor.

## What exists now
- `custom_models/slstm/slstm_layer.py` — the layer the paper does not ship and `fla` does not provide:
  `in_proj` (dense or block-diagonal per head), forget-gate init `linspace(3, 6)`, normaliser, GroupNorm (`mixer_norm: layer`),
  `out_proj`. `forget_bias` is an `nn.Parameter` because `_init_weights()` zeroes every `nn.Linear` bias in this repo.
- `custom_models/slstm/config_slstm.py` — `SLSTMConfig`, `model_type="slstm"`, hybrid `attn` dict via
  `fla.models.configuration_utils.parse_attention_config` (same shape as `LSTMConfig`).
- `custom_models/slstm/modeling_slstm.py` — pre-norm RMSNorm block, hybrid layers, fused CE, cache `(h, c, n, m)`.
- `custom_models/__init__.py` — registers `slstm` (coordinator step).
- `configs/slstm_2l_1M.json` — d64, 2 layers, 1 head, dense in_proj, vocab 292. **112,064 params** (LSTM 2l reference: 112,320).
- `tests/test_slstm_equiv.py` — 17 passed.

## Numerics (measured, not estimated)
| check | result |
|---|---|
| fused vs naive forward, fp32 | max abs err 1.49e-07 (state 4.77e-07) |
| bf16 / fp16 | 0.0 / 1.19e-07 |
| backward (gates / recurrent weight) | 3.58e-07 / 8.35e-07 |
| padding, left and right, per sample | 0.0; padding positions exactly 0 |
| full model, padded batch vs per-sample (bf16, cuda) | 0.0 |
| local fallback vs `fla` naive; state carried across chunks | 0.0 |
| forget bias after `post_init()` (head 0) | [3.0, 3.2, 3.4, … 5.8, 6.0] |

## Throughput — the risk that did NOT materialise
Per-step fwd+bwd, bf16, B=16, T=1024, median of 9 steps:

| config | ms/step | tok/s |
|---|---|---|
| `lstm_2l_1M` (cuDNN) | 28.4 | 576k |
| `gru_2l_1M` (cuDNN) | 25.8 | 635k |
| `slstm_2l_1M` (Triton fused) | **8.6** | **1,916k** |

In the real trainer (batch 128, torch.compile, 400 steps): 2.6-2.7M tok/s, 0.36 GiB.
The recurrence is serial in T and has no chunkwise form, but at d=64 the kernel is ~3.3x faster than cuDNN LSTM:
state is small and there is one Triton launch per layer, not per timestep in Python.

## Smoke run (exp/smoke-slstm, 400 steps, lr 1e-3, modular-addition)
train loss 5.70 → 2.88 in 50 steps; validation loss 2.3109 → 2.2864 → 2.2700 → 2.2642 at steps 100/200/300/400.
**Not a uniform-output collapse** (ln 10 = 2.302585 is the start, not a ceiling) — this is the check `rwkv7` failed (that collapse was its 68.6%-uninitialised-mixer bug, fixed 2026-12-22 — see `docs/layers/rwkv7.md`).
400 steps is far too few to read modadd accuracy; the finding is "it trains", not "it solves".

## Caveats
- `train.sh` prints `KeyError: 'slstm'` from its `AutoConfig` probe (`import fla` only). **Pre-existing and benign** — the
  same happens for `lstm` and `gru`; only the wandb run name and the code snapshot lose the model name.
- Params-matched only against LSTM (112,064 vs 112,320). No MLP here; the `fla` layers carry a 49k/layer SwiGLU, so
  sLSTM vs `fla` mixers is **not** params-matched.
- 1M at d=64 is unreachable even at 1 head (max 112,064); a true 1M needs hidden_size 256 (~940k at 4 heads).

## Mechanism ablation (2026-12-22)

Question: **which** part of the sLSTM solves modular_addition? Three candidates were named
when only the sLSTM passed (exp gate / state normaliser / per-head LN). `SLSTMMixer` now
takes `slstm_ablation`, run through `slstm_torch_recurrence` (plain torch: the fla kernel
has the real activations welded in). `ablation="none"` is bit-exact with
`fla.ops.slstm.naive_recurrent_slstm` (max abs 0.0 at three shapes,
`tests/test_slstm_ablation.py`).

Protocol: same 12,500 steps, lr 1e-2 (the lr stage 1 selected for the real arm), seed 42,
same task -- one variable changed.

| arm | change | modular_addition exact | val loss |
|---|---|---|---|
| `slstm_2l` | the real sLSTM | 1.0000 | 2.0e-06 |
| `slstm_convexgate_2l` | `i = sigmoid(ri)`, `f = sigmoid(rf)`; `n` kept | **1.0000** | 2.3e-05 |
| `slstm_nonorm_2l` | exp gate kept; `h = o * c` (no `/ n`) | **0.0000** (token 0.1004) | 2.85 |

**The exponential input gate is not the active ingredient**: a strictly convex sigmoid gate
still reaches exact 1.0000. Removing the normaliser kills it.

Caveat, and it is the one that matters: dropping `/n` also changes the **scale** of the
hidden state fed back into the gates, so this arm confounds *expressivity* with
*conditioning*. Its loss plateaued at 2.85 (not ln 292 = 5.68) rather than diverging, which
is consistent with either explanation, and lr was not re-tuned for the ablation arms. A
"scale-only" control (divide by a constant instead of the running `n`) would separate them
and has **not** been run.

### Scale control: is it the ratio or the magnitude? (2026-12-22)

`no_normaliser` drops `h = o * c / n` for `h = o * c`, which changes two things at once:
the state-dependent **ratio** (expressivity) and the **magnitude** of `h`, which is what
feeds back into the gates through `recurrent_weight` (conditioning). `const_normaliser`
divides by the running mean of `n` (detached) instead of `n_t`: same order of magnitude,
no ratio, no gradient through the divisor.

modular-addition, 12,500 steps, lr 1e-2, seed 42, one variable at a time:

| arm | h | exact | val loss |
|---|---|---|---|
| `none` (real sLSTM) | `o * c / n` | **1.0000** | 2.0e-06 |
| `convex_gate` | `i`,`f` = sigmoid, `o * c / n` | **1.0000** | 2.3e-05 |
| `const_normaliser` | `o * c / mean(n)` | 0.0463 | 0.529 |
| `no_normaliser` | `o * c` | 0.0000 | 2.85 |

State measured on the trained checkpoints (`tools/probe_slstm_state.py`, mean over a fixed
random batch, both layers):

| arm | mean abs(h) | **max abs(h)** | mean abs(c)/n |
|---|---|---|---|
| `none` | 0.25 / 0.26 | **0.99** | 0.61 |
| `convex_gate` | 0.27 / 0.27 | **1.00** | 0.60 |
| `const_normaliser` | 0.62 / 0.36 | **5.49** | 0.14 |
| `no_normaliser` | 3.40 / 3.72 | **75.3** | 0.86 |

Two readings, and the second is the one that matters:

1. The unnormalised arm really is badly conditioned -- `h` reaches 75 where the real arm
   is bounded by 1 by construction, so "the state blows up" is not a guess.
2. **Boundedness alone does not buy the result.** `const_normaliser` keeps `h` within
   ~5 and still lands at 0.046 (token 0.757): better than unnormalised, nowhere near
   solving. The active ingredient is the **state-dependent ratio `c/n`**, not the scale.

Confirms and extends the first ablation: the exponential gate is dispensable, the
normalised state is not.

#### LR sweep on the control (2026-12-22)

The caveat above was tested rather than left standing: the control was rerun at the other
two LRs of the paper grid, same seed, same 12,500 steps.

| lr | real sLSTM | `const_normaliser` |
|---|---|---|
| 1e-4 | 0.0000 | 0.0000 |
| 1e-3 | 0.1786 | 0.0270 |
| 1e-2 | **1.0000** | 0.0463 |

Both arms climb with LR, but the control plateaus two orders of magnitude short exactly
where the real arm saturates. 0.0463 is not an untuned ceiling: the state-dependent ratio
`c/n` is what enables modular-addition, and bounded scale does not substitute for it.

#### Correction (2026-12-22, later): it is boundedness, not the ratio

The paragraph above was wrong, and two more runs say so. `const_normaliser` was still
climbing at the top of the paper's grid, so the control was pushed outside it: at lr 3e-2 it
reaches **0.6330**, and at lr 1e-2 with **25,000 steps** it reaches **0.9996** (val 3.1e-4).
The control was never on a plateau -- it was slow. So the state-dependent ratio `c/n` is
**not required**; it is worth roughly 2x the steps or 3x the LR.

What survives is the other half, and it is what actually matters:

| arm | 12.5k @1e-2 | 25k @1e-2 | 12.5k @3e-2 |
|---|---|---|---|
| `none` (real sLSTM) | 1.0000 | -- | -- |
| `convex_gate` | 1.0000 | -- | -- |
| `const_normaliser` | 0.0463 | **0.9996** | **0.6330** |
| `no_normaliser` | 0.0000 (val 2.85) | **0.0000** (val 2.31) | **0.0000** (val 3.59) |

`no_normaliser` does not recover with twice the steps or three times the LR -- it is not
slow, it is broken, and the reason is the one the probe measures: `h` reaches 75 where the
real arm is bounded by 1. **Bounded state is necessary; the exact normaliser is only an
efficiency factor.** The sLSTM's advantage at the paper's 12,500-step budget is therefore
**sample efficiency**, a weaker and more honest claim than "the state-dependent ratio is the
active ingredient".

Still open: one seed per ablation arm, modular-addition only, and the real sLSTM was never
run at 3e-2 or 25k (it already saturates, so the comparison at longer budgets is untested).
