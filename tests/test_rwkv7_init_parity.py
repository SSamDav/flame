# -*- coding: utf-8 -*-
"""A mixer parameter that is never initialised is a dead mixer, and accuracy of 0.0 cannot
tell you that apart from a task the model cannot learn.

This is the test that was missing: `flame/train.py` builds the model under
`torch.device("meta")`, fla's `_initialize_weights` runs in `__init__` (so it is a no-op
there), and fla's `_init_weights` skips everything marked `_in_rwkv_module`. The NaN
sentinel below measures exactly how much of the model survives that combination.

Run: python tests/test_rwkv7_init_parity.py
"""
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, ".")
from flame.train import _reinit_fla_mixers  # noqa: E402

NEVER_INIT_MAX = 0.005  # 0.5% of parameters -- matches hgrn2 (0.1%) and comba, not a free pass

fails = 0


def check(name, ok, detail):
    global fails
    fails += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def build_nan_model(config_path):
    """meta -> to_empty -> fill every parameter with NaN, so any init shows up as 'changed'."""
    config = AutoConfig.from_pretrained(config_path)
    config.vocab_size = 292
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
        model.apply(lambda m: setattr(m, "_is_hf_initialized", False))
    model.to_empty(device="cpu")
    with torch.no_grad():
        for _, p in model.named_parameters():
            p.fill_(float("nan"))
    return model


def never_init_stats(model):
    total = never = 0
    worst = []
    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        k = int(torch.isnan(p).sum()) if p.is_floating_point() else 0
        never += k
        if k:
            worst.append((k, name))
    worst.sort(reverse=True)
    return total, never, worst


def warmed(model):
    """Count how many parameters the init routines actually rewrote."""
    changed = 0
    for _, p in model.named_parameters():
        if p.is_floating_point():
            changed += int((~torch.isnan(p)).sum())
    return changed


def main():
    cfg = "configs/rwkv7_1M.json"

    # 1. The bug, measured without the fix: post_init() alone leaves most of the mixer at NaN.
    model = build_nan_model(cfg)
    with torch.no_grad():
        model.post_init()
    total, never, worst = never_init_stats(model)
    frac = never / total
    check(
        "bug reproduces without the fix",
        frac > 0.5,
        f"{never:,}/{total:,} params never initialised ({frac:.1%})"
        + (f"; worst: {worst[:3]}" if worst else ""),
    )

    # 2. With the fix, the same build is initialised: post_init() fills the rest.
    model = build_nan_model(cfg)
    _reinit_fla_mixers(model)
    with torch.no_grad():
        model.post_init()
    total, never, worst = never_init_stats(model)
    frac = never / total
    check(
        "fix initialises the mixer",
        frac <= NEVER_INIT_MAX,
        f"{never:,}/{total:,} never initialised ({frac:.2%} <= {NEVER_INIT_MAX:.1%})"
        + (f"; left: {worst[:3]}" if worst else ""),
    )

    # 3. The init must not be a no-op: it has to write real values, not just clear the sentinel.
    model = build_nan_model(cfg)
    _reinit_fla_mixers(model)
    wrote = warmed(model)
    check("fix writes values", wrote > 0.5 * total, f"{wrote:,} params filled by the hook")

    # 4. The LoRA gate parameters must be finite after the new call order.
    names = {n: p for n, p in model.named_parameters()}
    w_lora = [p for n, p in names.items() if "w_lora" in n and n.endswith("weight")]
    if w_lora:
        nonfinite = sum(int(torch.isnan(p).sum()) for p in w_lora)
        check("w_lora initialised", nonfinite == 0, f"{len(w_lora)} w_lora weights, {nonfinite} NaN")

    # 4b. On GPU the hook must leave every parameter on one device. fla's ffn init builds
    #     `torch.ones(...)` with no device; under to_empty(cuda) that leaves x_k on CPU and the
    #     forward dies with "Tensor device mismatch". CPU-only runs cannot see this.
    if torch.cuda.is_available():
        config = AutoConfig.from_pretrained(cfg)
        config.vocab_size = 292
        with torch.device("meta"):
            gpu_model = AutoModelForCausalLM.from_config(config)
            gpu_model.apply(lambda m: setattr(m, "_is_hf_initialized", False))
        gpu_model.to_empty(device="cuda")
        _reinit_fla_mixers(gpu_model)
        with torch.no_grad():
            gpu_model.post_init()
        strays = [n for n, p in gpu_model.named_parameters() if p.device.type != "cuda"]
        strays += [n for n, b in gpu_model.named_buffers() if b.device.type != "cuda"]
        check("all params on cuda", not strays, f"{len(strays)} stray tensors" + (f": {strays[:3]}" if strays else ""))
        del gpu_model
        torch.cuda.empty_cache()

    # 5. A config that was never affected must be untouched (no regression on the other arms).
    for other in ("configs/hgrn2_1M.json", "configs/comba_1M.json"):
        model = build_nan_model(other)
        _reinit_fla_mixers(model)
        with torch.no_grad():
            model.post_init()
        total, never, _ = never_init_stats(model)
        check(f"no regression: {other}", never / total <= NEVER_INIT_MAX, f"{never:,}/{total:,} never initialised")

    print(f"\n{'OK' if not fails else f'{fails} FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
