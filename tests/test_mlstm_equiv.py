# -*- coding: utf-8 -*-
"""Correctness checks for the mLSTM arm (no fla kernel exists for it)."""
import math

import pytest
import torch

from custom_models.mlstm import MLSTMConfig, MLSTMMixer, MLSTMModel, mlstm_recurrence


def reference_fp64(q, k, v, ig, fg, stab=10.0):
    """Independent float64 loop over the paper's equations, written out separately."""
    B, T, H, Dh = q.shape
    C = torch.zeros(B, H, Dh, Dh, dtype=torch.float64)
    n = torch.zeros(B, H, dtype=torch.float64)
    out = []
    for t in range(T):
        i = torch.exp(ig[:, t].double())
        f = torch.sigmoid(fg[:, t].double())
        C = f[..., None, None] * C + i[..., None, None] * torch.einsum(
            "bhd,bhe->bhde", v[:, t].double(), k[:, t].double()
        )
        n = f * n + i
        den = n.abs().clamp(min=math.exp(-stab))[..., None]
        out.append(torch.einsum("bhde,bhe->bhd", C, q[:, t].double()) / den)
    return torch.stack(out, 1)


def test_recurrence_matches_fp64():
    torch.manual_seed(0)
    B, T, H, Dh = 2, 16, 2, 8
    q, k, v = (torch.randn(B, T, H, Dh) for _ in range(3))
    ig = torch.randn(B, T, H)
    fg = torch.randn(B, T, H)
    y, (C, n) = mlstm_recurrence(q, k, v, ig, fg)
    ref = reference_fp64(q, k, v, ig, fg)
    err = (y.double() - ref).abs().max().item()
    print(f"mlstm recurrence fp32 vs fp64: max abs err {err:.2e}")
    assert err < 1e-5, err
    assert C.shape == (B, H, Dh, Dh) and n.shape == (B, H)


def test_padded_batch_matches_per_sample():
    torch.manual_seed(1)
    H, Dh = 2, 4
    mixer = MLSTMMixer(hidden_size=8, num_heads=H, mixer_hidden_size=H * Dh, conv_kernel=3)
    mixer.eval()
    lens = [5, 3, 1]
    B, T = len(lens), max(lens)
    x = torch.randn(B, T, 8)
    mask = torch.zeros(B, T, dtype=torch.long)
    for b, L in enumerate(lens):
        mask[b, :L] = 1
    with torch.no_grad():
        whole, _, _ = mixer(hidden_states=x, attention_mask=mask)
    for b, L in enumerate(lens):
        with torch.no_grad():
            solo, _, _ = mixer(hidden_states=x[b : b + 1, :L])
        err = (whole[b, :L] - solo[0]).abs().max().item()
        print(f"sample {b} (len {L}) padded vs per-sample: {err:.2e}")
        assert err < 1e-5, err


def test_config_and_model_forward_backward():
    cfg = MLSTMConfig(
        hidden_size=64, num_hidden_layers=2, num_heads=4, mixer_hidden_size=128,
        vocab_size=292, tie_word_embeddings=False,
    )
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        pytest.skip("fla RMSNorm is Triton-only; needs cuda")
    model = MLSTMModel(cfg).to(dev)
    ids = torch.randint(0, 292, (2, 12), device=dev)
    out = model(input_ids=ids)
    assert out.last_hidden_state.shape == (2, 12, 64)
    out.last_hidden_state.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_causal():
    torch.manual_seed(2)
    cfg = MLSTMConfig(hidden_size=16, num_hidden_layers=1, num_heads=2, mixer_hidden_size=16, vocab_size=32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        pytest.skip("fla RMSNorm is Triton-only; needs cuda")
    model = MLSTMModel(cfg).to(dev).eval()
    ids = torch.randint(0, 32, (1, 10), device=dev)
    with torch.no_grad():
        a = model(input_ids=ids).last_hidden_state
        ids2 = ids.clone()
        ids2[0, -1] = (ids[0, -1] + 1) % 32
        b = model(input_ids=ids2).last_hidden_state
    err = (a[:, :-1] - b[:, :-1]).abs().max().item()
    print(f"causality (perturb last token, earlier positions): {err:.2e}")
    assert err == 0.0


def test_chunk_gla_matches_sequential():
    """The fused path is a tf32 approximation of the same recurrence (~1e-3), not a reparameterisation."""
    from custom_models.mlstm import FLA_GLA_AVAILABLE

    if not torch.cuda.is_available() or not FLA_GLA_AVAILABLE:
        pytest.skip("needs cuda + fla.ops.gla.chunk_gla")
    torch.manual_seed(3)
    mixer = MLSTMMixer(hidden_size=64, num_heads=4, mixer_hidden_size=128).cuda()
    x = torch.randn(4, 256, 64, device="cuda")
    outs = {}
    for backend in ("sequential", "chunk_gla"):
        mixer.backend = backend
        with torch.no_grad():
            outs[backend] = mixer(hidden_states=x)[0]
    err = (outs["sequential"] - outs["chunk_gla"]).abs().max().item()
    print(f"chunk_gla vs sequential fp32: max abs {err:.2e} (|out|max {outs['sequential'].abs().max().item():.2f})")
    assert err < 1e-2, err


def test_chunk_gla_backward_runs():
    from custom_models.mlstm import FLA_GLA_AVAILABLE

    if not torch.cuda.is_available() or not FLA_GLA_AVAILABLE:
        pytest.skip("needs cuda + fla.ops.gla.chunk_gla")
    mixer = MLSTMMixer(hidden_size=32, num_heads=2, mixer_hidden_size=32, backend="chunk_gla").cuda()
    x = torch.randn(2, 64, 32, device="cuda", requires_grad=True)
    y = mixer(hidden_states=x)[0]
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in mixer.parameters() if p.grad is not None)
