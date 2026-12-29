# -*- coding: utf-8 -*-

"""Checks for the [lstm, swiglu] stack (``configs/hybrid2l_lstm_swiglu_nope_1M.json``).

The architecture is two lines, and they are the two lines this test asserts against:

    u = x + LSTM_mixer(RMSNorm(x))
    y = u + SwiGLU(RMSNorm(u))

The reference in ``reference_forward`` is written from those two lines and the module
inventory -- not by calling the model's own block loop -- so a mistake in the block wiring
cannot hide inside the reference too. Same discipline as ``tools/test_parallel_fusion.py``.

Run:  .venv/bin/python -m tools.test_lstm_swiglu_stack
"""

from __future__ import annotations

import sys

import torch

from tools.sdpa_attn_compat import install

install()

from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

import custom_models  # noqa: E402

CONFIG = "configs/hybrid2l_lstm_swiglu_nope_1M.json"
TOL = 1e-6
FAILED: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'ok ' if ok else 'FAIL'}] {name}{('  -- ' + detail) if detail else ''}")
    if not ok:
        FAILED.append(name)


# fla's fused SwiGLU is a Triton kernel and needs a CUDA pointer, so the whole test runs on
# the GPU when there is one. The runs we compare against train on CUDA, so this is the
# path that matters; CPU would only exercise the unfused branch.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build(seed: int = 0):
    torch.manual_seed(seed)
    cfg = AutoConfig.from_pretrained(CONFIG)
    model = AutoModelForCausalLM.from_config(cfg).to(DEVICE)
    model.eval()
    return cfg, model


def reference_forward(model, ids: torch.Tensor) -> torch.Tensor:
    """u = x + LSTM_mixer(RMSNorm(x));  y = u + SwiGLU(RMSNorm(u));  then final norm + head."""
    m = model.model
    x = m.embeddings(ids)

    lstm_layer, mlp_layer = m.layers[0], m.layers[1]

    # layer 0 -- the LSTM mixer, called exactly as the block calls it: norm, mixer, residual
    h = lstm_layer.attn_norm(x)
    seq, _ = lstm_layer.attn.lstm(h)          # no attention_mask, so the fast path
    u = x + lstm_layer.attn.o_proj(seq)

    # layer 1 -- the SwiGLU mixer, same shape: norm, mlp, residual
    h = mlp_layer.attn_norm(u)
    y = u + mlp_layer.attn.mlp(h)

    return model.lm_head(m.norm(y))


def main() -> int:
    cfg, model = build()
    print(f"config {CONFIG}  (device {DEVICE})")
    spec = cfg.attn[0] if isinstance(cfg.attn, list) else cfg.attn
    print(f"  mixer_types={cfg.mixer_types} num_hidden_layers={cfg.num_hidden_layers} "
          f"attn.layers={spec.get('layers')}")

    # 1 -- the stack is what the config says it is
    types = [layer.layer_type for layer in model.model.layers]
    check("stack is [lstm, swiglu]", types == ["lstm", "swiglu"], str(types))
    check("no attention layer exists", not any(t == "attn" for t in types))
    check("is_attention is False on both blocks",
          [layer.is_attention for layer in model.model.layers] == [False, False])

    # 2 -- the SwiGLU layer is a SwiGLU MLP, with the width fla's default gives at hidden 64
    mlp = model.model.layers[1].attn.mlp
    check("SwiGLU intermediate_size is fla's default (256 at hidden 64)",
          mlp.intermediate_size == 256, f"got {mlp.intermediate_size}")
    check("SwiGLU has gate/up/down projections",
          all(hasattr(mlp, a) for a in ("gate_proj", "up_proj", "down_proj")))

    # 3 -- no positional encoding anywhere: attn.layers is empty, so there is no attention
    #      module and no rotary module to carry one
    rotary = [n for n, mod in model.named_modules()
              if type(mod).__name__ in ("RotaryEmbedding", "_NoRotary")]
    check("no rotary module in the model", not rotary, str(rotary))

    # 4 -- the forward matches the two lines, read off the module inventory
    ids = torch.randint(0, cfg.vocab_size, (2, 16), device=DEVICE)
    with torch.no_grad():
        got = model(ids).logits
        want = reference_forward(model, ids)
    diff = (got - want).abs().max().item()
    check("forward == hand-written reference", diff < TOL, f"max|diff| {diff:.2e}")

    # 5 -- generation with and without cache agree (the swiglu layer carries no state)
    with torch.no_grad():
        a = model.generate(ids[:, :4], max_new_tokens=8, do_sample=False, use_cache=True)
        b = model.generate(ids[:, :4], max_new_tokens=8, do_sample=False, use_cache=False)
    check("generate(use_cache=True) == generate(use_cache=False)",
          torch.equal(a, b), f"{a.tolist()} vs {b.tolist()}")

    # 6 -- the parent loop passes attn_input and use_cache to every block; call the swiglu
    #      block directly with them, which is what a training step would do
    with torch.no_grad():
        out = model.model.layers[1](
            torch.randn(2, 5, cfg.hidden_size, device=DEVICE),
            attention_mask=None, past_key_values=None,
            output_attentions=False, use_cache=True, attn_input=None,
        )
    # the block returns (hidden, present) with use_cache and output_attentions=False -- the
    # same shape the LSTM block returns, with present None because there is no state to carry
    check("swiglu block accepts the parent loop's kwargs and returns no cache",
          len(out) == 2 and out[1] is None, f"len={len(out)} present={out[1] if len(out) > 1 else '-'}")

    # 7 -- parameter count, for the record (the attention layer it replaces is 16,384)
    total = sum(p.numel() for p in model.parameters())
    layer1 = sum(p.numel() for p in model.model.layers[1].parameters())
    print(f"  params: total {total:,} | swiglu layer {layer1:,} "
          f"(the 2-head attention layer it replaces is 16,384)")

    print()
    if FAILED:
        print(f"{len(FAILED)} FAILED: {FAILED}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
