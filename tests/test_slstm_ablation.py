# -*- coding: utf-8 -*-
"""The mechanism-ablation loop must be the kernel's recurrence, not a cousin of it.

Run: python tests/test_slstm_ablation.py
"""
import sys

import torch

sys.path.insert(0, ".")
from custom_models.slstm.slstm_layer import (  # noqa: E402
    naive_recurrent_slstm,
    slstm_torch_recurrence,
)

fails = 0


def check(name, ok, detail):
    global fails
    fails += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def main():
    torch.manual_seed(0)
    for b, t, h, d in ((2, 32, 1, 16), (3, 17, 2, 8), (1, 64, 4, 4)):
        x = torch.randn(b, t, 4, h, d)
        w = torch.randn(h, 4, d, d) * 0.3
        y_ref, _ = naive_recurrent_slstm(x, w)
        y_abl, _ = slstm_torch_recurrence(x, w, ablation="none")
        err = (y_ref - y_abl).abs().max().item()
        check(f"ablation=none == fla naive B{b}T{t}H{h}D{d}", err == 0.0, f"max abs {err:.3e}")

    x = torch.randn(2, 32, 4, 1, 16)
    w = torch.randn(1, 4, 16, 16) * 0.3
    y0, _ = slstm_torch_recurrence(x, w)
    y1, _ = slstm_torch_recurrence(x, w, ablation="convex_gate")
    y2, _ = slstm_torch_recurrence(x, w, ablation="no_normaliser")
    check("convex_gate changes the output", (y0 - y1).abs().max().item() > 1e-2,
          f"delta {(y0 - y1).abs().max().item():.3e}")
    check("no_normaliser changes the output", (y0 - y2).abs().max().item() > 1e-2,
          f"delta {(y0 - y2).abs().max().item():.3e}")

    yb, _ = slstm_torch_recurrence(x.to(torch.bfloat16), w.to(torch.bfloat16))
    check("output dtype follows the input (bf16 eval path)", yb.dtype == torch.bfloat16, str(yb.dtype))

    try:
        slstm_torch_recurrence(x, w, ablation="nope")
        check("unknown ablation rejected", False, "no raise")
    except ValueError as exc:
        check("unknown ablation rejected", True, str(exc)[:60])

    print("FAILURES:", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
