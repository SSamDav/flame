# -*- coding: utf-8 -*-

"""Checks any two-layer hybrid that is the transformer's block with the mixers swapped.

A hybrid layer with ``block_mlp`` is ``RMSNorm -> mixer -> add -> RMSNorm -> GatedMLP -> add``,
which is the Transformer's block with the mixer in the attention slot. So for a stack
``mixer_types = [m0, m1]`` the two lines to pin down are, per layer,

    u = x + mixer(RMSNorm(x));   y = u + SwiGLU(RMSNorm(u))

and the strongest statement available is not a hand-written reference but an equivalence: put
attention in every mixer slot, turn the rotary back on, load ``transformer_1M``'s own weights,
and the logits must agree. That proves the block *is* the Transformer's block, so the only thing
the config under test changes is which mixer sits in each slot. The hand-written forward then
pins the lines themselves, and causality pins that no layer looks forward.

Run:  .venv/bin/python -m tools.test_hybrid_block_stack [configs/....json ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from tools.sdpa_attn_compat import install
install()

from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

import custom_models  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MIXER_COST = {"lstm": 37376, "attn": 16384}   # at hidden 64 with 2 heads
MLP_COST = 49152                              # GatedMLP, intermediate 256
NORM_COST = 64
# a layer's block MLP costs its own pre-norm as well, and a layer without one has only the
# mixer's norm -- which is why "one MLP fewer" is -49,216 and not -49,152
MLP_BLOCK = MLP_COST + NORM_COST
FAILED = []


def check(name, ok, detail=""):
    print(f"  [{'ok ' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


def build(cfg_or_path):
    if isinstance(cfg_or_path, str):
        cfg = AutoConfig.from_pretrained(cfg_or_path)
    else:
        tmp = REPO / "exp" / "_test_hybrid_block_stack_config.json"
        tmp.parent.mkdir(exist_ok=True)
        tmp.write_text(json.dumps(cfg_or_path))
        cfg = AutoConfig.from_pretrained(str(tmp))
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg).to(DEVICE)
    model.eval()
    return cfg, model


def run(config_path):
    print(f"=== {config_path}  (device {DEVICE})")
    cfg, model = build(config_path)
    mixers = list(cfg.mixer_types)
    # the block MLP can be switched on for every layer (block_mlp) or named layer by layer
    # (block_mlp_layers), and the two are not equivalent -- a flag that applies to all layers
    # cannot express "MLP in layer 0, bare mixer in layer 1"
    named = getattr(cfg, "block_mlp_layers", None)
    mlp_layers = (list(range(cfg.num_hidden_layers)) if bool(getattr(cfg, "block_mlp", False))
                  else []) if named is None else list(named)
    print(f"  mixer_types={mixers} mlp_layers={mlp_layers} attn.layers={cfg.attn['layers']}")
    for i, layer in enumerate(model.model.layers):
        print(f"  layer{i}: " + " | ".join(
            f"{n}:{type(m).__name__}" for n, m in layer.named_children()))

    # ------------------------------------------------- 1. the block, in the declared order
    for i, layer in enumerate(model.model.layers):
        kids = [n for n, _ in layer.named_children()]
        got = type(layer.attn).__name__
        want = {"lstm": "LSTMMixer", "attn": "Attention"}[mixers[i]]
        want_children = ["attn_norm", "attn"] + (["mlp_norm", "mlp"] if i in mlp_layers else [])
        check(f"layer {i} is norm, {want}" + (", norm, SwiGLU" if i in mlp_layers else ", and nothing else"),
              kids == want_children and got == want, f"children={kids} mixer={got}")

    # ------------------------------------------------------------------- 2. it is NoPE
    rot = {n: type(m).__name__ for n, m in model.named_modules() if "Rotary" in type(m).__name__}
    attn_at = [i for i, t in enumerate(mixers) if t == "attn"]
    check("no rotary: every rotary module is the NoPE sentinel, one per attention layer",
          set(rot.values()) <= {"_NoRotary"} and len(rot) == len(attn_at), str(rot))
    check("rope_theta is null wherever there is attention",
          all(getattr(model.model.layers[i].attn, "rope_theta", "missing") is None for i in attn_at))

    # -------------------------------------- 3. it IS the transformer, minus the mixer choice
    transformer = build("configs/transformer_1M.json")[1]
    raw = json.loads((REPO / config_path).read_text())
    raw["mixer_types"] = ["attn"] * cfg.num_hidden_layers
    # the twin is the *transformer*, so it needs an MLP in every layer too -- leaving
    # block_mlp_layers at [0] would compare against a different block, not against the transformer
    raw["block_mlp"] = True
    raw.pop("block_mlp_layers", None)
    raw["attn"] = dict(raw["attn"], layers=list(range(cfg.num_hidden_layers)), rope_theta=10000.0)
    twin = build(raw)[1]
    missing = twin.load_state_dict(transformer.state_dict(), strict=False)
    check("with attention in every slot the block takes transformer_1M's weights",
          not missing.unexpected_keys and not missing.missing_keys,
          f"unexpected={missing.unexpected_keys} missing={missing.missing_keys}")

    ids = torch.randint(0, 280, (2, 24), device=DEVICE)
    with torch.no_grad():
        a = transformer(input_ids=ids).logits
        b = twin(input_ids=ids).logits
    diff = (a - b).abs().max().item()
    check("and produces the transformer's logits exactly -- same block, same order",
          diff < 1e-4, f"max|diff| {diff:.2e}")

    # ------------------------------------------- 4. the arm itself, against written-out lines
    with torch.no_grad():
        out = model.model(input_ids=ids, output_hidden_states=True)
        h = model.model.embeddings(ids)
        steps = [h]
        for i in range(cfg.num_hidden_layers):
            layer = model.model.layers[i]
            h = h + layer.attn(hidden_states=layer.attn_norm(h), attention_mask=None,
                               past_key_values=None, use_cache=False,
                               output_attentions=False)[0]
            if i in mlp_layers:
                h = h + layer.mlp(layer.mlp_norm(h))
            steps.append(h)
        # the last hidden state carries the model's final norm, so the reference gets it too --
        # the trap here is comparing a raw stack output against hidden_states[-1]
        step_diffs = [(steps[i] - out.hidden_states[i]).abs().max().item()
                      for i in range(cfg.num_hidden_layers)]
        rdiff = (out.last_hidden_state - model.model.norm(steps[-1])).abs().max().item()
    check("embeddings and every layer of the written-out stack match the model's own states",
          max(step_diffs) < 1e-5,
          "max|diff| " + ", ".join(f"step{i} {d:.1e}" for i, d in enumerate(step_diffs)))
    check("forward == u = x + mixer(norm x); y = u + SwiGLU(norm u), per layer",
          rdiff < 1e-5, f"max|diff| {rdiff:.2e} after the final norm")

    # --------------------------------------------------------------------- 5. still causal
    with torch.no_grad():
        ids2 = ids.clone()
        ids2[:, -1] = (ids2[:, -1] + 7) % 280
        p = model(input_ids=ids).logits
        q = model(input_ids=ids2).logits
    cdiff = (p[:, :-1] - q[:, :-1]).abs().max().item()
    check("causal: changing the last token leaves every earlier position alone",
          cdiff < 1e-5, f"max|diff| {cdiff:.2e}")

    # ------------------------------------------------------- 6. the price, from the config
    per = [sum(x.numel() for x in l.parameters()) for l in model.model.layers]
    want_per = [NORM_COST + MIXER_COST[m] + (MLP_BLOCK if i in mlp_layers else 0)
                for i, m in enumerate(mixers)]
    total = sum(x.numel() for x in model.parameters())
    t_total = sum(x.numel() for x in transformer.parameters())
    check(f"layers are {want_per} and the model is {sum(want_per) + 37440:,}",
          per == want_per and total == sum(want_per) + 37440, f"layers {per} total {total:,}")
    want_delta = (sum(MIXER_COST[m] - MIXER_COST["attn"] for m in mixers)
                  + (len(mlp_layers) - cfg.num_hidden_layers) * MLP_BLOCK)
    check("the whole difference from transformer_1M is the mixers and the block MLPs",
          total - t_total == want_delta,
          f"{total:,} vs {t_total:,} ({total / t_total - 1:+.1%}); "
          f"mixers {sum(MIXER_COST[m] - MIXER_COST['attn'] for m in mixers):+,}, "
          f"MLPs {(len(mlp_layers) - cfg.num_hidden_layers) * MLP_BLOCK:+,}")

    # ------------------------------------------- 7. block_mlp is off everywhere it was off
    for name in ("hybrid4l_lala_1M", "hybrid4l_lgga_1M", "hybrid4l_ggla_1M", "hybrid4l_ggga_1M"):
        c, m = build(f"configs/{name}.json")
        has_mlp = [i for i, l in enumerate(m.model.layers) if "mlp" in dict(l.named_children())]
        check(f"{name} unchanged: no block MLP",
              not getattr(c, "block_mlp", False) and not has_mlp,
              f"block_mlp={getattr(c, 'block_mlp', False)} mlp_at={has_mlp}")
    print()


def main():
    configs = sys.argv[1:] or ["configs/hybrid2l_la_mlp_nope_1M.json"]
    for c in configs:
        run(c)
    if FAILED:
        print(f"{len(FAILED)} FAILED: {FAILED}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
