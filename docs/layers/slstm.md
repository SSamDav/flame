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
**Not a uniform-output collapse** (ln 10 = 2.302585 is the start, not a ceiling) — this is the check `rwkv7` failed.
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
