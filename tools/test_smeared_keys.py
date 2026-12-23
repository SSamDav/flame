#!/usr/bin/env python3
"""Checks for the smeared-key attention of Flywheel node 6011f159.

The hypothesis is one change to one layer, so the checks are: the change costs exactly one
parameter per KV head, the smear does what the node says on every boundary case, and with the
gate driven open the candidate *is* the control -- which is what makes the pair an ablation
rather than two different models.

    python3 tools/test_smeared_keys.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

from tools.sdpa_attn_compat import install  # noqa: E402
install()
import custom_models  # noqa: E402
from custom_models.hybrid.smeared_keys import smear_keys  # noqa: E402

CTRL = "configs/hybrid2l_al_mlp0_nope_1M.json"
CAND = "configs/hybrid2l_al_mlp0_smearedk_nope_1M.json"
FAILED: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}{'  ' + detail if detail else ''}")
    if not ok:
        FAILED.append(name)


def build(path: str, device="cuda"):
    cfg = AutoConfig.from_pretrained(path)
    model = AutoModelForCausalLM.from_config(cfg).to(device).eval()
    layer = model.model.layers[cfg.attn["layers"][0]].attn
    return cfg, model, layer


print("parameter count")
_, ctrl, _ = build(CTRL)
cfg, cand, attn = build(CAND)
pc = sum(p.numel() for p in ctrl.parameters())
pk = sum(p.numel() for p in cand.parameters())
kv_heads = cfg.attn["num_kv_heads"]
check("candidate adds exactly one parameter per KV head", pk - pc == kv_heads,
      f"control {pc:,} + {kv_heads} = {pk:,}")
check("the extra parameter is the per-head smear gate",
      tuple(attn.key_smear_logit.shape) == (kv_heads,))
check("the gate starts at zero, so g starts at 0.5",
      torch.equal(attn.key_smear_logit.detach().cpu(), torch.zeros(kv_heads))
      and torch.allclose(torch.sigmoid(attn.key_smear_logit.detach().cpu()), torch.full((kv_heads,), 0.5)))

print("\nsmear arithmetic")
torch.manual_seed(0)
k = torch.randn(1, 4, 2, 3)
half = smear_keys(k, torch.zeros(2))
check("g = 0.5 averages the current and previous key",
      torch.allclose(half[0, 1], 0.5 * k[0, 1] + 0.5 * k[0, 0], atol=1e-6))
check("the first token of a sequence is never smeared", torch.allclose(half[0, 0], k[0, 0]))
check("g -> 1 is the identity", torch.allclose(smear_keys(k, torch.full((2,), 30.0)), k, atol=1e-5))
shift = smear_keys(k, torch.full((2,), -30.0))
check("g -> 0 is a pure one-token shift", torch.allclose(shift[0, 1:], k[0, :-1], atol=1e-5))
check("the gate is per head, not shared",
      not torch.allclose(smear_keys(k, torch.tensor([30.0, -30.0]))[0, 1, 0],
                         smear_keys(k, torch.tensor([30.0, -30.0]))[0, 1, 1], atol=1e-3))

print("\nsequence boundaries")
mask = torch.tensor([[1, 1, 0, 1]])
check("a padded position does not carry a key into the token after it",
      torch.allclose(smear_keys(k, torch.zeros(2), attention_mask=mask)[0, 3], k[0, 3]))
segs = smear_keys(k, torch.zeros(2), cu_seqlens=torch.tensor([0, 2, 4]))
check("a packed segment opens unsmeared", torch.allclose(segs[0, 2], k[0, 2]))
check("and smears inside itself", torch.allclose(segs[0, 3], 0.5 * k[0, 3] + 0.5 * k[0, 2]))
k2 = torch.randn(2, 3, 2, 3)
g2 = smear_keys(k2, torch.zeros(2), cu_seqlens=torch.tensor([0, 3, 6]))
check("a two-row batch does not smear across the row boundary",
      torch.allclose(g2[1, 0], k2[1, 0]) and torch.allclose(g2[1, 1], 0.5 * k2[1, 1] + 0.5 * k2[1, 0]))

print("\ncached against full-prefix logits")
torch.manual_seed(0)
ids = torch.randint(0, 292, (2, 64), device="cuda")
padded = torch.ones_like(ids)
padded[1, 40:] = 0
for label, model in (("control", ctrl), ("candidate", cand)):
    with torch.no_grad():
        a = model(ids, attention_mask=padded, use_cache=False).logits
        b = model(ids, attention_mask=padded, use_cache=True).logits
    check(f"{label}: use_cache changes nothing", (a - b).abs().max().item() == 0.0,
          f"max |diff| = {(a - b).abs().max().item():.3e}")

print("\nthe smear is the only change")
missing = cand.load_state_dict(ctrl.state_dict(), strict=False)
check("every control tensor lands in the candidate", not missing.unexpected_keys,
      f"missing {list(missing.missing_keys)}")
with torch.no_grad():
    cand.model.layers[cfg.attn["layers"][0]].attn.key_smear_logit.fill_(30.0)  # g -> 1
    same = ctrl(ids).logits
    other = cand(ids).logits
d = (same - other).abs().max().item()
check("with the gate open and the control's weights the logits agree", d == 0.0,
      f"max |diff| = {d:.3e}")

print()
if FAILED:
    print(f"{len(FAILED)} check(s) FAILED: {FAILED}")
    sys.exit(1)
print("all checks passed")
