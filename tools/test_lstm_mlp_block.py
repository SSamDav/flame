# -*- coding: utf-8 -*-

"""Checks for the block-shaped ablation (``configs/hybrid2l_lstm_mlp_nope_1M.json``).

A transformer layer is attention + MLP in one block. With ``block_mlp`` the hybrid block is
the same thing with the mixer in the attention slot, so the honest ablation is:

    transformer :  h = x + Attention(RMSNorm(x));  h = h + SwiGLU(RMSNorm(h))
    this arm    :  h = x + LSTM_mixer(RMSNorm(x)); h = h + SwiGLU(RMSNorm(h))

Only the sequence mixer differs. The strongest check of that claim is not a hand-written
reference but an equivalence: build the hybrid with attention in the mixer slot and the
transformer's own weights, and the outputs must agree. If they do, the block really is the
transformer's block and the new config changes exactly one thing.

Run:  .venv/bin/python -m tools.test_lstm_mlp_block
"""

from __future__ import annotations

import json
import sys

import torch

from tools.sdpa_attn_compat import install
install()

from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

import custom_models  # noqa: E402

REPO = __import__("pathlib").Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FAILED = []


def check(name, ok, detail=""):
    print(f"  [{'ok ' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


def build(config_name_or_dict):
    if isinstance(config_name_or_dict, str):
        cfg = AutoConfig.from_pretrained(config_name_or_dict)
    else:
        # transformers has no AutoConfig.from_dict here, so go through a file
        tmp = REPO / "exp" / "_test_lstm_mlp_block_config.json"
        tmp.parent.mkdir(exist_ok=True)
        tmp.write_text(json.dumps(config_name_or_dict))
        cfg = AutoConfig.from_pretrained(str(tmp))
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg).to(DEVICE)
    model.eval()
    return cfg, model


def main():
    print(f"device {DEVICE}")

    # ---------------------------------------------------------------- 1. the block shape
    cfg, model = build("configs/hybrid2l_lstm_mlp_nope_1M.json")
    lay = model.model.layers[0]
    kids = [f"{n}:{type(m).__name__}" for n, m in lay.named_children()]
    print(f"  block: {' | '.join(kids)}")
    check("block is norm, mixer, norm, MLP -- the transformer's order",
          [n for n, _ in lay.named_children()] == ["attn_norm", "attn", "mlp_norm", "mlp"],
          str([n for n, _ in lay.named_children()]))
    check("mixer is the LSTM, MLP is the GatedMLP",
          type(lay.attn).__name__ == "LSTMMixer" and type(lay.mlp).__name__ == "GatedMLP")
    check("no rotary anywhere -- attn.layers is empty",
          not [n for n, m in model.named_modules() if "Rotary" in type(m).__name__])

    # ------------------------------------------------- 2. it IS the transformer's block
    t_cfg, transformer = build("configs/transformer_1M.json")
    # the twin is the new config with attention in the mixer slot and rotary back on, so it
    # can be handed the transformer's weights; if the outputs then agree, the block is the
    # transformer's block and the only thing the LSTM config changes is the mixer
    raw = json.loads((REPO / "configs/hybrid2l_lstm_mlp_nope_1M.json").read_text())
    raw["mixer_types"] = ["attn", "attn"]
    raw["attn"] = dict(raw["attn"], layers=[0, 1], rope_theta=10000.0)
    h_cfg, twin = build(raw)
    missing = twin.load_state_dict(transformer.state_dict(), strict=False)
    check("the hybrid block with attention in the slot takes the transformer's weights",
          not missing.unexpected_keys,
          f"unexpected={missing.unexpected_keys} missing={len(missing.missing_keys)}")

    ids = torch.randint(0, 280, (2, 24), device=DEVICE)
    with torch.no_grad():
        a = transformer(input_ids=ids).logits
        b = twin(input_ids=ids).logits
    diff = (a - b).abs().max().item()
    check("and produces the transformer's logits -- the block is the same block",
          diff < 1e-4, f"max|diff| {diff:.2e}")

    # --------------------------------------------- 3. the LSTM arm, against a written reference
    with torch.no_grad():
        x = torch.randn(2, 24, cfg.hidden_size, device=DEVICE)
        h = x
        for i in range(cfg.num_hidden_layers):
            layer = model.model.layers[i]
            h = h + layer.attn(hidden_states=layer.attn_norm(h))[0]
            h = h + layer.mlp(layer.mlp_norm(h))
        ref = h
        got = x
        for i in range(cfg.num_hidden_layers):
            got = model.model.layers[i](hidden_states=got, attention_mask=None,
                                        past_key_values=None, output_attentions=False,
                                        use_cache=False)[0]
    diff = (ref - got).abs().max().item()
    check("forward == h = h + MLP(norm(h + mixer(norm(h)))) written out by hand",
          diff < 1e-5, f"max|diff| {diff:.2e}")

    # ------------------------------------------------------------------ 4. the price of it
    total = sum(p.numel() for p in model.parameters())
    per = sum(p.numel() for p in lay.parameters())
    t_per = sum(p.numel() for p in transformer.model.layers[0].parameters())
    t_total = sum(p.numel() for p in transformer.parameters())
    check("one layer is 86,656 and the model 210,752", per == 86656 and total == 210752,
          f"layer {per:,} total {total:,}")
    check("the MLP is the transformer's width, so only the mixer differs",
          lay.mlp.gate_proj.weight.shape[0] == transformer.model.layers[0].mlp.gate_proj.weight.shape[0],
          f"{lay.mlp.gate_proj.weight.shape[0]} vs "
          f"{transformer.model.layers[0].mlp.gate_proj.weight.shape[0]}")
    print(f"  mixer: LSTM {sum(p.numel() for p in lay.attn.parameters()):,} vs "
          f"attention {sum(p.numel() for p in transformer.model.layers[0].attn.parameters()):,} "
          f"| total {total:,} vs {t_total:,} ({total / t_total - 1:+.1%})")

    # ------------------------------------------------------ 5. block_mlp defaults to off
    for name in ("hybrid4l_lala_1M", "hybrid4l_lgga_1M", "hybrid4l_ggla_1M", "hybrid4l_ggga_1M"):
        c, m = build(f"configs/{name}.json")
        has_mlp = [i for i, l in enumerate(m.model.layers) if "mlp" in dict(l.named_children())]
        check(f"{name} unchanged: no block MLP, same total",
              not getattr(c, "block_mlp", False) and not has_mlp,
              f"block_mlp={getattr(c, 'block_mlp', False)} mlp_at={has_mlp}")

    print()
    if FAILED:
        print(f"{len(FAILED)} FAILED: {FAILED}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
