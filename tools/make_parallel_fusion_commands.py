#!/usr/bin/env python3
"""The C experiment: does attention reading the pre-LSTM residual beat reading the post-LSTM one?

Graph node `3f80e2cc` (Parallel LSTM and causal attention). One LSTM and one full causal
attention mixer; the single change is what the attention reads:

    u = x + LSTM(N1(x))
    serial   output = u + Attention(N2(u))
    parallel output = u + Attention(N2(x))

Zero parameter difference by design, so the pairing is exact. Same template, same LRs, same
selection rule as every other arm we run: `--lrs` swept one LR per command and the run chosen
by lowest validation loss, so the two arms are compared under one procedure.

2 arms x 4 tier-0 tasks x 3 LRs x seed 42 = 24 runs. Both arms are run fresh in the same batch:
the node requires *concurrent* serial controls, and the serial arm shares no results with the
earlier LR-control runs (different job names, different result CSVs) so nothing is clobbered.

Two position-encoding variants of the same pairing (rope added 2026-12-23, owner's request):

  nope  `rope_theta: null` (the shim's NOPE_SENTINEL) -- the C run of 2026-12-22/23, rejected.
  rope  `rope_theta: 10000.0`, the fla default the Transformer baseline actually trained with.

The RoPE pair answers whether the parallel arm's collapse was an artefact of training with no
positional encoding at all: C lost counting by 0.20 and never learned multi-recall under NoPE.
RoPE adds no parameters, so the pairing stays exact (91,328 parameters in all four configs).

Usage: python3 tools/make_parallel_fusion_commands.py [--variant nope|rope]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tools.tier0 import TIER0_TASKS  # noqa: E402

VARIANTS = {
    "nope": {
        "arms": (
            ("serial", "configs/lstm_attn_nope_2l_1M.json"),
            ("parallel", "configs/lstm_attn_nope_2l_parallel_1M.json"),
        ),
        "slug": "lstm-attn-nope-2l",
        "csv": "lstm_attn_nope_2l",
        "dest": "commands_parallel_fusion.txt",
    },
    # [lstm, swiglu] -- owner's ask of 2026-12-23, given as two lines:
    #     u = x + LSTM_mixer(RMSNorm(x));  y = u + SwiGLU(RMSNorm(u))
    # One arm, so the slug carries no arm name. NoPE in the strong sense: attn.layers is
    # empty, so there is no attention module at all, not an attention module without rotary.
    # The SwiGLU width is fla's default (intermediate 256 at hidden 64), which makes this
    # layer 49,152 parameters against the 16,384 of the attention layer it replaces.
    "swiglu": {
        "arms": (
            ("nope", "configs/hybrid2l_lstm_swiglu_nope_1M.json"),
        ),
        "slug": "lstm-swiglu-2l",
        "csv": "lstm_swiglu_nope_2l",
        "dest": "commands_lstm_swiglu_nope.txt",
    },
    # The block-shaped ablation (owner's pick of 2026-12-23, out of the three I offered):
    # the transformer's block with the attention slot occupied by the LSTM. Every layer is
    # norm -> LSTM -> add -> norm -> SwiGLU -> add, the same order and the same MLP width
    # (intermediate 256) the transformer uses, so the only change is the sequence mixer.
    # Checked by equivalence in tools/test_lstm_mlp_block.py: with attention in the slot and
    # the transformer's weights, logits agree to 0.00e+00 -- it IS the transformer's block.
    "mlp": {
        "arms": (
            ("nope", "configs/hybrid2l_lstm_mlp_nope_1M.json"),
        ),
        "slug": "lstm-mlp-2l-nope",
        "csv": "lstm_mlp_nope_2l",
        "dest": "commands_lstm_mlp_nope.txt",
    },
    # What the owner actually asked for, after two rounds of me guessing wrong (2026-12-23):
    #     layer 0:  u = x + LSTM_mixer(RMSNorm(x));  y = u + SwiGLU(RMSNorm(u))
    #     layer 1:  v = y + Attention(RMSNorm(y));   z = v + SwiGLU(RMSNorm(v))
    # The transformer's block at both depths, with the LSTM in layer 0's attention slot and
    # the attention left in layer 1, and no rotary. This is the cleanest ablation against
    # transformer_1M there is: same blocks, same order, same MLP width, and the whole
    # difference is layer 0's mixer (189,760 vs 168,768 = +20,992 = LSTM 37,376 - attention
    # 16,384). tools/test_lstm_attn_mlp_stack.py proves it by equivalence -- attention back in
    # layer 0's slot plus transformer_1M's weights gives logits 0.00e+00.
    "la_mlp": {
        "arms": (
            ("nope", "configs/hybrid2l_la_mlp_nope_1M.json"),
        ),
        "slug": "lstm-attn-mlp-2l",
        "csv": "lstm_attn_mlp_nope_2l",
        "dest": "commands_lstm_attn_mlp_nope.txt",
    },
    # The mirror of la_mlp (owner, 2026-12-23): attention+SwiGLU first, LSTM+SwiGLU second.
    # Exactly the same parameter count -- 65,664 + 86,656 = 189,760, the layers swap places --
    # so this is a clean ORDER ablation with everything else held fixed, including the params
    # and the MLP width. tools/test_hybrid_block_stack.py checks both orders and proves for each
    # that with attention in every slot the block takes transformer_1M's weights and returns its
    # logits at 0.00e+00.
    "al_mlp": {
        "arms": (
            ("nope", "configs/hybrid2l_al_mlp_nope_1M.json"),
        ),
        "slug": "attn-lstm-mlp-2l",
        "csv": "attn_lstm_mlp_nope_2l",
        "dest": "commands_attn_lstm_mlp_nope.txt",
    },
    # The mirror the owner settled on (2026-12-23, after choosing "layer 1 so LSTM, sem
    # SwiGLU"): attention+SwiGLU first, then a bare LSTM with no MLP at all.
    #     layer 0:  v = x + Attention(RMSNorm(x));   w = v + SwiGLU(RMSNorm(v))
    #     layer 1:  u = w + LSTM_mixer(RMSNorm(w))
    # 65,664 + 37,440 = 140,544, and it needs block_mlp_layers because block_mlp is a single flag
    # for every layer and cannot say "MLP here but not there". Its clean partner is al_mlp
    # (189,760): same mixers in the same order, one block MLP fewer, so the pair isolates the
    # MLP in layer 1 -- -49,216, the MLP plus its pre-norm.
    "al_mlp0": {
        "arms": (
            ("nope", "configs/hybrid2l_al_mlp0_nope_1M.json"),
        ),
        "slug": "attn-lstm-mlp0-2l",
        "csv": "attn_lstm_mlp0_nope_2l",
        "dest": "commands_attn_lstm_mlp0_nope.txt",
    },
    # The mirror of the serial no-MLP arm (owner, 2026-12-23): attention first, bare LSTM second.
    # `lstm_attn_nope_2l_1M.json` carries `attn.layers: [1]` -- LSTM -> attn, no block MLP
    # anywhere, 91,328 parameters. This one moves the attention to layer 0, so it is the exact
    # order mirror of that arm: the same two mixers, still no block MLP, and the same 91,328
    # parameters, because swapping the two mixers is parameter-neutral (attention 16,448 and
    # LSTM 37,440 cost the same in either slot). The pairing against `lstm_attn_nope_2l` is
    # therefore clean on both order and size, which is exactly what the 4-layer H11 sweep could
    # not do at 2 layers.
    "al_nope": {
        "arms": (
            ("nope", "configs/attn_lstm_nope_2l_1M.json"),
        ),
        "slug": "attn-lstm-nope-2l",
        "csv": "attn_lstm_nope_2l",
        "dest": "commands_attn_lstm_nope.txt",
    },
    # Flywheel node 6011f159 (owner's request, 2026-12-23 14:23). Smeared keys in the
    # attention block of [attention + SwiGLU] -> bare LSTM:
    #
    #     K'_t = g_h * K_t + (1 - g_h) * K_{t-1},      g_h = sigmoid(a_h)
    #
    # one learned scalar per KV head, so the candidate is 140,546 against the control's
    # 140,544. The node asks for a *concurrent* reproduction of the unchanged architecture as
    # the comparator, so the control is its own sweep here, not the 13:00 run of the same
    # config. Two separate commands files on purpose: tools/run_and_eval_sweep.py writes
    # results/{prefix}_lr{lr}_seed{seed}__{task}.csv without the arm in the name, so a single
    # file holding both arms would have them overwrite each other's CSVs.
    "smearedk_ctrl": {
        "arms": (
            ("ctrl", "configs/hybrid2l_al_mlp0_nope_1M.json"),
        ),
        "slug": "smearedk",
        "csv": "smearedk",
        "dest": "commands_smearedk_ctrl.txt",
    },
    "smearedk_cand": {
        "arms": (
            ("cand", "configs/hybrid2l_al_mlp0_smearedk_nope_1M.json"),
        ),
        "slug": "smearedk",
        "csv": "smearedk",
        "dest": "commands_smearedk_cand.txt",
    },
    "rope": {
        "arms": (
            ("serial", "configs/lstm_attn_rope_2l_1M.json"),
            ("parallel", "configs/lstm_attn_rope_2l_parallel_1M.json"),
        ),
        "slug": "lstm-attn-rope-2l",
        "csv": "lstm_attn_rope_2l",
        "dest": "commands_lstm_rope_fusion.txt",
    },
}
LRS = ("1e-2", "1e-3", "1e-4")
SEEDS = (42,)
TEMPLATE = "commands_baselines.txt"


def template_line() -> str:
    for line in (REPO / TEMPLATE).read_text().splitlines():
        if line.strip() and "--model.config" in line:
            return line
    raise SystemExit(f"no usable template in {TEMPLATE}")


def rewrite(line: str, arm: str, config: str, seed: int, lr: str, slug: str, prefix: str,
            csv: str) -> str:
    task = slug.replace("-", "_")
    out = re.sub(r"--lrs [0-9eE.,+-]+", f"--lrs {lr}", line)
    # No lr in the job name: exp_run_baselines.with_lr() rewrites the first match of
    # /lr[0-9eE.+-]+/ in the folder, so "-lr1e-2-1M-" would lose its "-1". Left out, the lr is
    # appended to the version dir as ".lr<lr>".
    out = re.sub(r"--job\.dump_folder exp/[^ ]+",
                 f"--job.dump_folder exp/{prefix}-{arm}-seed{seed}-1M-{slug}/"
                 "128.seqlen1024.context1024.warmup1250.update1.steps12500.cosine", out)
    out = re.sub(r"--model\.config configs/[^ ]+\.json", f"--model.config {config}", out)
    out = re.sub(r"--training\.dataset zaydzuhri/[a-z0-9-]+", f"--training.dataset zaydzuhri/{slug}", out)
    out = re.sub(r"--training\.seed [0-9]+", f"--training.seed {seed}", out)
    out = re.sub(r"--eval-task [a-z_-]+", f"--eval-task {task}", out)
    out = re.sub(r"--eval-dataset-name zaydzuhri/[a-z0-9-]+", f"--eval-dataset-name zaydzuhri/{slug}", out)
    out = re.sub(r"--eval-results-csv results/[a-z0-9_.-]+",
                 f"--eval-results-csv results/{csv}_{arm}_lr{lr}_seed{seed}__{slug}.csv", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="nope")
    args = ap.parse_args()
    v = VARIANTS[args.variant]
    base = template_line()
    lines = [rewrite(base, arm, config, seed, lr, slug, v["slug"], v["csv"])
             for arm, config in v["arms"] for seed in SEEDS for lr in LRS for slug in TIER0_TASKS]
    (REPO / v["dest"]).write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} commands -> {v['dest']}  ({len(v['arms'])} arms x {len(TIER0_TASKS)} tasks "
          f"x {len(LRS)} LRs x {len(SEEDS)} seed, variant {args.variant})")


if __name__ == "__main__":
    main()
