# -*- coding: utf-8 -*-

"""Checks for the stack the owner asked for on 2026-12-23 (``configs/hybrid2l_la_mlp_nope_1M.json``).

    layer 0 :  u = x + LSTM_mixer(RMSNorm(x));   y = u + SwiGLU(RMSNorm(u))
    layer 1 :  v = y + Attention(RMSNorm(y));    z = v + SwiGLU(RMSNorm(v))

That is the transformer's block at both depths -- mixer, then MLP -- with the LSTM in layer 0's
attention slot, the attention left where it was in layer 1, and no rotary anywhere.

The claim worth proving is not "it runs" but "this is the transformer with one thing changed",
so the strong check is an equivalence: put attention back in layer 0's slot, turn the rotary
back on, load ``transformer_1M``'s own weights, and the logits must agree. The hand-written
reference then pins the two lines themselves, and the causality check pins that layer 1 still
only looks backwards.

Run:  .venv/bin/python -m tools.test_lstm_attn_mlp_stack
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
CONFIG = "configs/hybrid2l_la_mlp_nope_1M.json"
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
        tmp = REPO / "exp" / "_test_lstm_attn_mlp_stack_config.json"
        tmp.parent.mkdir(exist_ok=True)
        tmp.write_text(json.dumps(config_name_or_dict))
        cfg = AutoConfig.from_pretrained(str(tmp))
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg).to(DEVICE)
    model.eval()
    return cfg, model


def main():
    print(f"config {CONFIG}  (device {DEVICE})")

    cfg, model = build(CONFIG)
    print(f"  mixer_types={cfg.mixer_types} block_mlp={cfg.block_mlp} attn.layers={cfg.attn['layers']}")

    # ------------------------------------------------------- 1. the two layers, as asked for
    kids = [[f"{n}:{type(m).__name__}" for n, m in l.named_children()] for l in model.model.layers]
    for i, row in enumerate(kids):
        print(f"  layer{i}: {' | '.join(row)}")
    check("layer 0 is norm, LSTM, norm, SwiGLU",
          [n for n, _ in model.model.layers[0].named_children()] == ["attn_norm", "attn", "mlp_norm", "mlp"]
          and type(model.model.layers[0].attn).__name__ == "LSTMMixer"
          and type(model.model.layers[0].mlp).__name__ == "GatedMLP")
    check("layer 1 is norm, attention, norm, SwiGLU",
          [n for n, _ in model.model.layers[1].named_children()] == ["attn_norm", "attn", "mlp_norm", "mlp"]
          and type(model.model.layers[1].attn).__name__ == "Attention"
          and type(model.model.layers[1].mlp).__name__ == "GatedMLP")
    check("both MLPs are the transformer's width (intermediate 256)",
          all(l.mlp.gate_proj.weight.shape[0] == 256 for l in model.model.layers),
          str([l.mlp.gate_proj.weight.shape[0] for l in model.model.layers]))

    # ------------------------------------------------------------------- 2. it is NoPE
    rot = {n: type(m).__name__ for n, m in model.named_modules() if "Rotary" in type(m).__name__}
    check("no rotary: the only rotary module is the NoPE sentinel",
          set(rot.values()) <= {"_NoRotary"} and len(rot) == 1, str(rot))
    check("rope_theta is null on the attention layer",
          getattr(model.model.layers[1].attn, "rope_theta", "missing") is None,
          str(getattr(model.model.layers[1].attn, "rope_theta", "missing")))

    # -------------------------------------- 3. it IS the transformer, minus layer 0's mixer
    transformer = build("configs/transformer_1M.json")[1]
    raw = json.loads((REPO / CONFIG).read_text())
    raw["mixer_types"] = ["attn", "attn"]
    raw["attn"] = dict(raw["attn"], layers=[0, 1], rope_theta=10000.0)
    twin = build(raw)[1]
    missing = twin.load_state_dict(transformer.state_dict(), strict=False)
    check("with attention in layer 0's slot the block takes transformer_1M's weights",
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
    check("forward == u = x + LSTM(norm x); y = u + SwiGLU(norm u); then attention, then SwiGLU",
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

    # ------------------------------------------------------------------- 6. the price
    per = [sum(x.numel() for x in l.parameters()) for l in model.model.layers]
    total = sum(x.numel() for x in model.parameters())
    t_total = sum(x.numel() for x in transformer.parameters())
    check("layers are 86,656 and 65,664, model 189,760",
          per == [86656, 65664] and total == 189760, f"layers {per} total {total:,}")
    lstm = sum(x.numel() for x in model.model.layers[0].attn.parameters())
    attn = sum(x.numel() for x in model.model.layers[1].attn.parameters())
    check("the whole difference from transformer_1M is layer 0's mixer",
          total - t_total == lstm - attn,
          f"{total:,} vs {t_total:,} ({total / t_total - 1:+.1%}); "
          f"LSTM {lstm:,} vs attention {attn:,} = {lstm - attn:+,}")

    # ------------------------------------------- 7. block_mlp is off everywhere it was off
    for name in ("hybrid4l_lala_1M", "hybrid4l_lgga_1M", "hybrid4l_ggla_1M", "hybrid4l_ggga_1M"):
        c, m = build(f"configs/{name}.json")
        has_mlp = [i for i, l in enumerate(m.model.layers) if "mlp" in dict(l.named_children())]
        check(f"{name} unchanged: no block MLP",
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
