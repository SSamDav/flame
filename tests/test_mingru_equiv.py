# -*- coding: utf-8 -*-
"""Numerical tests for the minGRU mixer (run: python tests/test_mingru_equiv.py).

Reference recurrence written independently of the layer, straight from
arXiv:2410.01201v3 Sec. 3.1.3 / Appendix B, as a plain per-token loop.
"""
import sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from custom_models.mingru.mingru_layer import MinGRUMixer  # noqa: E402


def ref_logspace(k, h_tilde, h0):
    """h_t = (1-z) h_{t-1} + z g(h~), z = sigmoid(k); one step at a time, no scan."""
    b, t, d = k.shape
    h = torch.zeros(b, d, dtype=k.dtype) if h0 is None else h0
    out = []
    for i in range(t):
        z = torch.sigmoid(k[:, i])
        g = torch.where(h_tilde[:, i] >= 0, h_tilde[:, i] + 0.5, torch.sigmoid(h_tilde[:, i]))
        h = (1 - z) * h + z * g
        out.append(h)
    return torch.stack(out, 1)


def ref_signed(k, h_tilde, h0):
    b, t, d = k.shape
    h = torch.zeros(b, d, dtype=k.dtype) if h0 is None else h0
    out = []
    for i in range(t):
        a = 1 - torch.sigmoid(k[:, i])
        h = a * h + torch.sigmoid(k[:, i]) * h_tilde[:, i]
        out.append(h)
    return torch.stack(out, 1)


def main():
    torch.manual_seed(0)
    fails = 0
    print(f"torch {torch.__version__}")
    print(f"has torch.associative_scan (public): {hasattr(torch, 'associative_scan')}")

    for variant in ("log", "vanilla"):
        for dtype in (torch.float32, torch.float64):
            torch.manual_seed(1)
            b, t, d = 3, 64, 16
            layer = MinGRUMixer(hidden_size=d, layer_idx=0, variant=variant).to(dtype)
            x = torch.randn(b, t, d, dtype=dtype)
            with torch.no_grad():
                k, h_tilde = layer.in_proj(x).chunk(2, -1)
                got = layer._scan(k, h_tilde, None)
                ref = (ref_logspace if variant == "log" else ref_signed)(k, h_tilde, None)
                err = (got - ref).abs().max().item()
                rel = err / ref.abs().max().item()
            ok = err < (1e-5 if dtype == torch.float32 else 1e-12)
            fails += not ok
            print(f"[{'PASS' if ok else 'FAIL'}] scan vs sequential | {variant:7s} {str(dtype):15s} "
                  f"T={t} d={d} max_abs_err={err:.3e} rel={rel:.3e}")

    # non-zero initial state must be carried exactly (both variants)
    for variant in ("log", "vanilla"):
        torch.manual_seed(2)
        b, t, d = 2, 32, 16
        layer = MinGRUMixer(hidden_size=d, layer_idx=0, variant=variant)
        x = torch.randn(b, t, d)
        # the log-space state is non-negative by construction, so a negative h0 is not
        # representable there (clamped to tiny); give it a non-negative h0 and check the
        # clamping explicitly below instead of demanding signed-h0 fidelity
        h0 = torch.randn(1, b, d) * 0.5
        if variant == "log":
            h0 = h0.abs()
        with torch.no_grad():
            k, h_tilde = layer.in_proj(x).chunk(2, -1)
            got = layer._scan(k, h_tilde, h0)
            ref = (ref_logspace if variant == "log" else ref_signed)(k, h_tilde, h0[0])
        err = (got - ref).abs().max().item()
        ok = err < 1e-5
        fails += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] h0 != 0         | {variant:7s} max_abs_err={err:.3e}")

    # log variant: h0 < 0 is clamped, and the state still comes out >= 0
    torch.manual_seed(21)
    b, t, d = 2, 16, 16
    layer = MinGRUMixer(hidden_size=d, layer_idx=0, variant="log")
    x = torch.randn(b, t, d)
    h0_neg = -torch.rand(b, d) - 0.5
    with torch.no_grad():
        k, h_tilde = layer.in_proj(x).chunk(2, -1)
        out_neg = layer._scan(k, h_tilde, h0_neg)
        out_zero = layer._scan(k, h_tilde, torch.zeros(b, d))
    dclamp = (out_neg - out_zero).abs().max().item()
    ok = out_neg.min().item() >= 0 and dclamp < 1e-6
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] log h0<0 clamp   | equals_h0_zero={dclamp:.3e} min(out)={out_neg.min().item():+.3e}")

    # documented consequence of the log-space form: the state can never go negative
    torch.manual_seed(3)
    d = 32
    for variant in ("log", "vanilla"):
        layer = MinGRUMixer(hidden_size=d, layer_idx=0, variant=variant)
        x = torch.randn(4, 128, d) * 3
        with torch.no_grad():
            k, h_tilde = layer.in_proj(x).chunk(2, -1)
            h = layer._scan(k, h_tilde, None)
        print(f"[INFO] {variant:7s} min(h)={h.min().item():+.4e}  frac_negative={(h < 0).float().mean().item():.4f}")
        if variant == "log" and h.min().item() < 0:
            fails += 1
            print("[FAIL] log-space state went negative")

    # mask path: all-ones must reproduce the scan; a zero must freeze the state
    torch.manual_seed(4)
    b, t, d = 2, 48, 16
    x = torch.randn(b, t, d)
    mask = torch.ones(b, t)
    mask[0, 20] = 0.0
    for variant in ("log", "vanilla"):
        layer = MinGRUMixer(hidden_size=d, layer_idx=0, variant=variant)
        with torch.no_grad():
            k, h_tilde = layer.in_proj(x).chunk(2, -1)
            a = layer._scan_masked(k, h_tilde, None, torch.ones(b, t))
            ref = (ref_logspace if variant == "log" else ref_signed)(k, h_tilde, None)
            m = layer._scan_masked(k, h_tilde, None, mask)
        err = (a - ref).abs().max().item()
        frozen = (m[0, 20] - m[0, 19]).abs().max().item()
        ok = err < 1e-5 and frozen == 0.0
        fails += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] mask path        | {variant:7s} ones_vs_scan={err:.3e} frozen_at_mask0={frozen:.3e}")

    # parameter counts of the two configs
    from transformers import AutoConfig
    import custom_models  # noqa: F401  (registers model types)
    for cfg in ("configs/lstm_2l_1M.json", "configs/mingru_2l_1M.json", "configs/mingru_vanilla_2l_1M.json"):
        from transformers import AutoModelForCausalLM
        c = AutoConfig.from_pretrained(cfg)
        m = AutoModelForCausalLM.from_config(c)
        n = sum(p.numel() for p in m.parameters())
        print(f"[INFO] {cfg:38s} model_type={c.model_type:7s} variant={getattr(c, 'mingru_variant', '-'):7s} params={n:,}")

    # forward throughput, T=1024, B=8, d=64 (CPU here; GPU is what matters for training)
    layer = MinGRUMixer(hidden_size=64, layer_idx=0, variant="log")
    x = torch.randn(8, 1024, 64)
    with torch.no_grad():
        layer(x)  # warmup
        t0 = time.perf_counter()
        for _ in range(10):
            layer(x)
        dt = (time.perf_counter() - t0) / 10
    print(f"[INFO] fwd B=8 T=1024 d=64 CPU: {dt*1e3:.2f} ms/call ({8*1024/dt/1e3:.0f}k tok/s)")

    print("FAILURES:", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
