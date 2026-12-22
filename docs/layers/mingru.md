# minGRU (`custom_models/mingru`) — implementation notes

Source: Feng, Tung, Ahmed, Bengio, Hajimirsadeghi, *Were RNNs All We Needed?*,
[arXiv:2410.01201v3](https://arxiv.org/abs/2410.01201v3) (v1 2024-10-02, v3 2024-11-28),
Sec. 3.1.3 + Appendix B. Parallel scan credited there to Heinsen,
[arXiv:2311.06281](https://arxiv.org/abs/2311.06281) (v1 2023-10-27 as "Parallelization of
an ubiquitous sequential computation"; retitled in v4 — the near-name trap).

## Files
- `custom_models/mingru/{config_mingru.py, mingru_layer.py, modeling_mingru.py, __init__.py}`
- `configs/mingru_2l_1M.json` (variant `log`), `configs/mingru_vanilla_2l_1M.json` (variant `vanilla`)
- `tests/test_mingru_equiv.py`

Package is copied from the `lstm` template (same block/hybrid `attn` contract, so it can be
mixed in a hybrid config exactly like `lstm_attn_nope_2l_1M.json`).

## Two variants, identical parameter set
`mingru_variant` in the config selects the recurrence:
- `log` (paper form): z = sigmoid(k), h~ = Linear(x); h_t = (1-z) h_{t-1} + z g(h~),
  g(x) = x+0.5 if x>=0 else sigmoid(x). Scanned in log space with `torch.logcumsumexp`
  (paper Listing 5): log(1-z) = -softplus(k), log z = -softplus(-k).
- `vanilla` (signed control): a = 1-z, b = z h~, h_t = a_t h_{t-1} + b_t, Hillis-Steele
  doubling scan. Required because the log-space state is a convex combination of
  non-negative values: **every hidden component is >= 0 for all t**, with a diagonal
  positive transition and no channel mixing — the profile the theory literature calls weak
  for signed state tracking (Merrill et al., arXiv:2404.08819, ICML 2024). modular-addition
  and flip-flop are counting/signed-state tasks, so without this arm a bad minGRU score
  there would be a design artefact, not evidence against non-linearity.

`torch.associative_scan` is **not public** in the installed torch 2.16.0+cu132 (only
`torch._higher_order_ops.associative_scan`), so both scans are plain torch ops.

## Measured (2026-12-22, this machine)
`python tests/test_mingru_equiv.py` — 9/9 pass:
- scan vs independent per-token sequential reference, T=64, d=16:
  log fp32 4.8e-06 / fp64 1.3e-14; vanilla fp32 2.4e-07 / fp64 4.4e-16 (max abs err).
- non-zero h0 carried: log 1.7e-06, vanilla 1.2e-07. Negative h0 in the log variant is
  clamped (not representable); verified it equals h0=0.
- non-negativity: log min(h) = +6.7e-05, 0% negative; vanilla min(h) = -4.80, 50.6% negative.
- mask path: all-ones reproduces the scan (2.4e-07 / 0.0); state frozen exactly at mask=0.
- params: `mingru_*_2l_1M` = **62,400** (vs `lstm_2l_1M` 112,320). Small — must be widened
  to the 1M budget before being compared with the `fla` mixers (147k-204k with SwiGLU).
- GPU fwd+bwd, B=8 T=1024 d=64: log **1.30 ms (6,289k tok/s)**, vanilla 1.76 ms (4,653k tok/s);
  `nn.GRU` on the same shapes 1.30 ms. The scan is not the bottleneck.
- end-to-end smoke (40 AdamW steps, lr 1e-2, vocab 292): loss 5.80 -> 2.24 (log) and
  5.72 -> 2.21 (vanilla), all 11 parameter tensors non-zero after training, masked batch finite.
  Note the fused RMSNorm (`fuse_norm: true`) is a Triton kernel: it needs CUDA, the model
  cannot be forward-ed on CPU without setting `fuse_norm: false`.

## Status
Implemented and numerically verified. **Not trained on any tasklet** and not committed.
