# -*- coding: utf-8 -*-
"""Measure how well behaved the sLSTM state is in each ablation arm, from trained weights.

Why: `no_normaliser` fails modular-addition, and that failure confounds two things --
losing the ratio c/n (expressivity) and losing the bounded magnitude of h, which is what
feeds back into the gates (conditioning). This prints the numbers that separate them.
Same loop the ablation runs, trained weights, fixed random input batch.

Usage: python tools/probe_slstm_state.py <dump_folder> [<dump_folder> ...]
"""
import sys

import torch

sys.path.insert(0, ".")
import custom_models  # noqa: F401  (registers the model types)
from custom_models.slstm.slstm_layer import SLSTMMixer, slstm_torch_recurrence  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

PREFIXES = (128, 256, 512, 1024)


def probe(folder: str) -> None:
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).eval().to("cuda")
    abl = getattr(model.config, "slstm_ablation", "none")
    mixers = [m for m in model.modules() if isinstance(m, SLSTMMixer)]
    torch.manual_seed(0)
    ids = torch.randint(0, 256, (2, max(PREFIXES)), device="cuda")
    cap = []
    def grab(mod, args, kwargs, c=cap):
        c.append((args[0] if args else kwargs["hidden_states"]).detach())

    hooks = [m.register_forward_pre_hook(grab, with_kwargs=True) for m in mixers]
    with torch.no_grad():
        model(input_ids=ids)
    for hk in hooks:
        hk.remove()

    print(f"\n{folder.split('/')[-3]}  (ablation={abl})")
    print(f"  {'layer':5s} {'mean|h| t=1k':>12s} {'max|h| t=1k':>11s} {'growth h':>9s} "
          f"{'mean n':>9s} {'max n':>9s} {'mean |c|/n':>10s}")
    for li, (mixer, x0) in enumerate(zip(mixers, cap)):
        row = []
        for T in PREFIXES:
            with torch.no_grad():
                gates = mixer._project(x0[:, :T])
                y, final = slstm_torch_recurrence(
                    gates, mixer.recurrent_weight, None, output_final_state=True, ablation=abl)
            _, c, n, _ = final
            h = y.reshape(y.shape[0], y.shape[1], -1)
            row.append((h.abs().mean().item(), h.abs().max().item(),
                        n.mean().item(), n.max().item(), (c.abs() / n.clamp(min=1e-6)).mean().item()))
        mh, Mh, mn, Mn, ratio = row[-1]
        growth = mh / max(row[0][0], 1e-12)
        print(f"  {li:<5d} {mh:12.4f} {Mh:11.4f} {growth:9.2f} {mn:9.3f} {Mn:9.3f} {ratio:10.4f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for f in sys.argv[1:]:
        probe(f)
