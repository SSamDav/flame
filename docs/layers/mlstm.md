# mLSTM arm (rung 0c)

Cell: xLSTM's mLSTM (Beck et al., arXiv:2405.04517, §2), **not** the xLSTM block — no sLSTM in
the stack. Files: `custom_models/mlstm/{config,mlstm_layer,modeling}_mlstm.py`,
`configs/mlstm_2l_1M.json`, `tests/test_mlstm_equiv.py`.

## Why it is written here
`fla` 0.6.2 has no mLSTM: `rg -il "mlstm|xlstm"` over site-packages returns nothing, and
`NX-AI/xlstm` has no `main` branch (404). The recurrence is torch, sequential over T.

## Correctness (all measured on the RTX 5060 Ti, 2026-12-22)
| test | result |
|---|---|
| `mlstm_recurrence` fp32 vs an independent fp64 loop | max abs err **7.1e-07** |
| padded batch vs per-sample (lens 5/3/1) | **1.2e-07** max abs |
| causality (perturb last token) | **0.0** on earlier positions |
| forward+backward, grads non-zero | pass |

Padding is handled by freezing the state (i=0, f=1 on mask 0), so it is exact, not approximate.

## Sizing
`mixer_hidden_size: 128` (4 heads x 32), hidden 64, 2 layers, vocab 292 -> **109,008 params**,
mixer 35,720/layer. Compare: `lstm_2l_1M` 112,320, `slstm_2l_1M` 112,064, `mingru_2l_1M` 62,400.
Default `mixer_hidden_size = hidden_size` gives ~73k, which would be a 36% param deficit.

## Speed — resolved: the fused path is 125x faster
B=16, T=1024, fwd+bwd+opt, mixer at hidden 64 / 4 heads x 32:

| path | ms/step | tok/s |
|---|---|---|
| sequential torch (`backend="sequential"`) | 525.1 | 31k |
| `chunk_gla` (`backend="auto"` on cuda) | **4.2** | **3,902k** |

For reference the sLSTM arm is 8.6 ms (1,916k), `nn.LSTM` 28.4 ms (576k). The fused path is
therefore the *fastest* arm in the rung, not the slowest.

### How it works (two GLA calls, scalar normaliser)
`fla.ops.gla.chunk_gla` computes `C_t = sum_{s<=t} exp(g_t-g_s) k_s v_s^T`, i.e. the mLSTM
memory with the decay factored out:
1. numerator: one call with the input gate folded into the value (`v * i`);
2. normaliser `n_t = sum_s exp(g_t-g_s) i_s`: a second call with `q = k den = v = e0` and
   `k = i * e0`. The width-8 padding is mandatory: Triton's `tl.dot` asserts `K >= 8`, and a
   width-1 call compiles in the forward and then dies in `chunk_gla_bwd_dA`.

Two gotchas, both measured:
- **`g` is the per-position log decay, not its cumsum.** With `cumsum(logsigmoid(fgate))` the
  numerator is off by 17.1 (T=12) against 2.0e-02 with the raw decay: this fla version
  accumulates inside the kernel.
- Accuracy: **3.8e-03 max abs** vs the sequential path at `|out|max 2.35` (~1.6e-3 relative),
  vs 7.1e-07 for sequential-vs-fp64. That is tf32 in `tl.dot` (`ops/common/chunk_h.py:154`);
  treat the fused path as a training path only. The clamp `exp(-stab)` also applies in the
  kernel's stabilised coordinates rather than the unstabilised ones, which is only visible
  when the clamp actually bites.

First call compiles/autotunes the Triton kernels (~1-4 min, cached on disk afterwards);
`tests/test_mlstm_equiv.py` runs in 235 s cold, ~4 s warm.
