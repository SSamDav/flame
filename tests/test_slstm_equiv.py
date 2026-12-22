# -*- coding: utf-8 -*-
"""Numerical tests for the sLSTM arm (custom_models/slstm).

Run:  .venv/bin/python -m pytest tests/test_slstm_equiv.py -q -s

Two things are checked, and nothing else is claimed:

1. **fused vs naive.** ``fla.ops.slstm.fused_recurrent_slstm`` (Triton) must reproduce
   ``fla.ops.slstm.naive_recurrent_slstm`` (the reference) forward *and* backward. The
   kernel is CUDA-only, so those tests use tiny tensors (B=2, T=64, 4 gates, 2 heads,
   D=16 -> ~65 KB of fp32 gates) and are skipped without CUDA. The fp32 max-abs error is
   printed and asserted ``<= 1e-5``; the measured value is also asserted for fp16/bf16
   only as a loose sanity bound, because the kernel accumulates in fp32 regardless.
2. **padding.** Nothing in fla accepts an ``attention_mask`` (only ``cu_seqlens``), so a
   padded batch must go through the naive path with the sequences packed. A padded batch
   must then equal the per-sample unpadded runs at the valid positions, bit-for-bit in
   fp32 up to the recurrence's own float error, and be exactly zero at padding.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import custom_models  # noqa: F401  (registers the Auto* classes)
from custom_models.slstm import (  # noqa: E402
    SLSTMConfig,
    SLSTMForCausalLM,
    SLSTMMixer,
    fused_recurrent_slstm,
    masked_recurrent_slstm,
    naive_recurrent_slstm,
    slstm_recurrence,
)
from custom_models.slstm import slstm_layer  # noqa: E402

CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="fused_recurrent_slstm is a Triton/CUDA kernel")

FP32_TOL = 1e-5
# tiny shapes: B=2, T=64, 4 gates, H=2, D=16
SHAPE = (2, 64, 4, 2, 16)


def _gates(shape=SHAPE, dtype=torch.float32, device="cuda", seed=0, scale=1.0):
    B, T, G, H, D = shape
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(shape, generator=g, dtype=torch.float32) * scale
    rw = torch.randn((H, G, D, D), generator=g, dtype=torch.float32) * 0.1
    return x.to(device=device, dtype=dtype), rw.to(device=device, dtype=dtype)


# --------------------------------------------------------------- fused vs naive
@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_fused_matches_naive_forward(dtype):
    x, rw = _gates(dtype=dtype)
    y_fused, f_fused = fused_recurrent_slstm(x, rw, output_final_state=True)
    y_naive, f_naive = naive_recurrent_slstm(x, rw, output_final_state=True)
    err = (y_fused.float() - y_naive.float()).abs().max().item()
    state_err = max((a.float() - b.float()).abs().max().item() for a, b in zip(f_fused, f_naive))
    print(f"[fused-vs-naive fwd] dtype={dtype} max_abs_err={err:.3e} state_err={state_err:.3e}")
    if dtype is torch.float32:
        assert err <= FP32_TOL, f"fp32 max abs error {err:.3e} > {FP32_TOL:.0e}"
    else:
        # the kernel upcasts the recurrence to fp32; only the stored output is low precision
        assert err <= 1e-2, f"{dtype} max abs error {err:.3e}"


@needs_cuda
def test_fused_matches_naive_backward():
    x1, rw1 = _gates(seed=1)
    x2, rw2 = x1.clone().requires_grad_(True), rw1.clone().requires_grad_(True)
    x3, rw3 = x1.clone().requires_grad_(True), rw1.clone().requires_grad_(True)
    torch.manual_seed(0)
    w = torch.randn(SHAPE[0], SHAPE[1], SHAPE[3], SHAPE[4], device="cuda")

    y1, _ = fused_recurrent_slstm(x2, rw2)
    (y1 * w).sum().backward()
    y2, _ = naive_recurrent_slstm(x3, rw3)
    (y2 * w).sum().backward()

    dx = (x2.grad - x3.grad).abs().max().item()
    dw = (rw2.grad - rw3.grad).abs().max().item()
    print(f"[fused-vs-naive bwd] max|d_gates|={dx:.3e} max|d_recurrent_weight|={dw:.3e}")
    assert dx <= 1e-4, f"gate grad error {dx:.3e}"
    assert dw <= 1e-4, f"recurrent weight grad error {dw:.3e}"


@needs_cuda
def test_auto_backend_picks_fused_on_cuda():
    x, rw = _gates()
    y_auto, _ = slstm_recurrence(x, rw, backend="auto")
    y_fused, _ = fused_recurrent_slstm(x, rw)
    assert torch.equal(y_auto, y_fused)
    y_naive, _ = slstm_recurrence(x, rw, backend="naive")
    print(f"[auto backend] fused==naive? err={(y_naive - y_fused).abs().max().item():.3e}")


def test_fused_refuses_cpu():
    x, rw = _gates(device="cpu")
    with pytest.raises(RuntimeError, match="CUDA"):
        fused_recurrent_slstm(x, rw)


def test_local_fallback_matches_fla_naive():
    """The local copy exists only for a broken fla; it must agree with the reference."""
    x, rw = _gates(device="cpu", seed=3)
    y_ref, f_ref = naive_recurrent_slstm(x, rw, output_final_state=True)
    y_loc, f_loc = slstm_layer._local_naive_recurrent_slstm(x, rw, output_final_state=True)
    err = (y_ref - y_loc).abs().max().item()
    state_err = max((a - b).abs().max().item() for a, b in zip(f_ref, f_loc))
    print(f"[local fallback vs fla naive] max_abs_err={err:.3e} state_err={state_err:.3e}")
    assert err <= 1e-6 and state_err <= 1e-6


# -------------------------------------------------------------------- padding
@pytest.mark.parametrize("pad_side", ["right", "left"])
def test_padding_matches_per_sample_runs(pad_side):
    """A padded batch == the per-sample unpadded runs at the valid positions."""
    torch.manual_seed(0)
    H, D, G = 2, 16, 4
    lengths = [13, 7, 5]
    T = max(lengths)
    x_pad = torch.zeros(len(lengths), T, G, H, D)
    mask = torch.zeros(len(lengths), T, dtype=torch.long)
    rw = torch.randn(H, G, D, D) * 0.1
    samples = []
    for b, n in enumerate(lengths):
        s = torch.randn(n, G, H, D)
        samples.append(s)
        if pad_side == "right":
            x_pad[b, :n], mask[b, :n] = s, 1
        else:
            x_pad[b, T - n:], mask[b, T - n:] = s, 1

    y_pad, _ = masked_recurrent_slstm(x_pad, rw, mask)
    for b, (s, n) in enumerate(zip(samples, lengths)):
        y_ref, _ = naive_recurrent_slstm(s.unsqueeze(0), rw)
        got = y_pad[b, :n] if pad_side == "right" else y_pad[b, T - n:]
        err = (got - y_ref[0]).abs().max().item()
        pad = y_pad[b, n:] if pad_side == "right" else y_pad[b, :T - n]
        pad_max = pad.abs().max().item() if pad.numel() else 0.0
        print(f"[padding {pad_side}] sample {b} (len {n}) max_abs_err={err:.3e} pad_max={pad_max:.3e}")
        assert err <= 1e-6
        assert pad_max == 0.0


def test_mask_is_ignored_when_all_ones():
    """An all-ones mask must not switch paths: it takes the dense recurrence."""
    torch.manual_seed(0)
    mixer = SLSTMMixer(hidden_size=32, layer_idx=0, num_heads=2, backend="naive")
    h = torch.randn(2, 9, 32)
    y_none, _, _ = mixer(h)
    y_ones, _, _ = mixer(h, attention_mask=torch.ones(2, 9, dtype=torch.long))
    print(f"[all-ones mask] max_abs_err={(y_none - y_ones).abs().max().item():.3e}")
    assert torch.allclose(y_none, y_ones, atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if CUDA else []))
def test_mixer_padded_batch_matches_unpadded_model(device):
    """Full model: padded batch logits at valid positions == per-sample unpadded logits.

    ``fuse_norm=True`` (the repo default) selects fla's Triton RMSNorm, so it is only
    usable on CUDA; the CPU variant runs the pure-torch nn.RMSNorm.
    """
    torch.manual_seed(0)
    cfg = SLSTMConfig(hidden_size=32, num_hidden_layers=2, num_heads=2, vocab_size=64,
                      initializer_range=0.02, pad_token_id=0, fuse_cross_entropy=False,
                      fuse_norm=(device == "cuda"))
    model = SLSTMForCausalLM(cfg).eval().to(device)
    lengths = [9, 6]
    T = max(lengths)
    ids = torch.randint(3, 64, (len(lengths), T)).to(device)
    mask = torch.zeros(len(lengths), T, dtype=torch.long, device=device)
    for b, n in enumerate(lengths):
        ids[b, n:] = 0
        mask[b, :n] = 1
    with torch.no_grad():
        out_pad = model(input_ids=ids, attention_mask=mask).logits
        worst = 0.0
        for b, n in enumerate(lengths):
            out_single = model(input_ids=ids[b:b + 1, :n]).logits
            err = (out_pad[b, :n] - out_single[0]).abs().max().item()
            worst = max(worst, err)
    print(f"[model padding {device}] worst max_abs_err over samples={worst:.3e}")
    assert worst <= 1e-4


# ------------------------------------------------------- cache / state carry-over
def test_state_carry_over_matches_single_shot():
    """Splitting T into chunks with the final state must match one full pass."""
    torch.manual_seed(0)
    mixer = SLSTMMixer(hidden_size=32, layer_idx=0, num_heads=2, backend="naive")
    h = torch.randn(2, 12, 32)
    with torch.no_grad():
        full, _, _ = mixer(h)
        first, _, state = mixer(h[:, :5], use_cache=True)
        second, _, _ = mixer(h[:, 5:], past_key_values=[state], use_cache=True)
    err = (torch.cat([first, second], 1) - full).abs().max().item()
    print(f"[state carry-over] max_abs_err={err:.3e}")
    assert err <= 1e-5


# --------------------------------------------------------------- init and wiring
def test_forget_bias_is_a_parameter_and_survives_init():
    cfg = SLSTMConfig(hidden_size=32, num_hidden_layers=2, num_heads=2, vocab_size=64,
                      initializer_range=0.02, fuse_cross_entropy=False)
    model = SLSTMForCausalLM(cfg)
    mixer = model.model.layers[0].attn
    assert isinstance(mixer.gate_bias, torch.nn.Parameter)
    assert mixer.gate_bias[1].min().item() >= 3.0 and mixer.gate_bias[1].max().item() <= 6.0
    assert torch.allclose(mixer.gate_bias[1, 0], torch.linspace(3.0, 6.0, 16))
    assert mixer.gate_bias[0].abs().max().item() == 0.0  # input gate bias stays zero
    print(f"[init] forget bias head0 = {mixer.gate_bias[1, 0, :4].tolist()} ... "
          f"{mixer.gate_bias[1, 0, -2:].tolist()}")


def test_config_roundtrip_and_auto_registration():
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = SLSTMConfig(hidden_size=32, num_hidden_layers=2, num_heads=2, vocab_size=64,
                      fuse_cross_entropy=False)
    assert cfg.model_type == "slstm"
    again = SLSTMConfig.from_dict(cfg.to_dict())
    assert again.num_heads == 2 and again.in_proj == "dense"
    model = AutoModelForCausalLM.from_config(again)
    assert isinstance(model, SLSTMForCausalLM)
    n = sum(p.numel() for p in model.parameters())
    print(f"[auto] SLSTMForCausalLM(hidden=32, layers=2, heads=2, vocab=64) = {n} params")
    assert AutoConfig.for_model("slstm").model_type == "slstm"


def test_hybrid_attn_config_parses():
    """The ``attn`` dict must be accepted exactly like LSTMConfig does."""
    cfg = SLSTMConfig(
        hidden_size=32, num_hidden_layers=4, num_heads=2, vocab_size=64, fuse_cross_entropy=False,
        # fla 0.6.2 rejects rope_theta=None; the repo convention is the 1e9 NoPE sentinel
        attn={"layers": [3], "num_heads": 4, "rope_theta": 1e9},
    )
    assert cfg.attn is not None
    spec = cfg.attn[0] if isinstance(cfg.attn, list) else cfg.attn
    assert spec["layers"] == [3] and spec["num_heads"] == 4
    print(f"[hybrid] parsed attn spec = {spec}")


def test_in_proj_kinds_have_expected_param_counts():
    d, H = 64, 4
    dense = SLSTMMixer(hidden_size=d, layer_idx=0, num_heads=H, in_proj="dense")
    headwise = SLSTMMixer(hidden_size=d, layer_idx=0, num_heads=H, in_proj="headwise")
    n_dense = sum(p.numel() for p in dense.parameters())
    n_head = sum(p.numel() for p in headwise.parameters())
    print(f"[in_proj] dense={n_dense} headwise={n_head} (D=64, H=4)")
    Dh = d // H
    expected_dense = 4 * d * d + 4 * d + H * 4 * Dh * Dh + 2 * d + d * d
    expected_headwise = 4 * H * Dh * Dh + 4 * d + H * 4 * Dh * Dh + 2 * d + d * d
    assert n_dense == expected_dense, (n_dense, expected_dense)
    assert n_head == expected_headwise, (n_head, expected_headwise)
