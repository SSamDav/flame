#!/usr/bin/env python3
"""Build the run list for the project's own candidate architectures.

The published `commands_baselines.txt` encodes the paper's baselines. Candidates reuse the
exact same recipe -- optimizer, schedule, batch, steps, seed, tokenizer -- and change only
`--model.config` (the candidate's architecture) and the run folder. That is the point of
Tasklets: a single fixed recipe, one variable.

    python tools/make_candidate_commands.py            # -> commands_candidates.txt
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tier0 import TIER0_TASKS  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

# H3/H4/H5 candidates that already exist as configs. H1 and H2 have no implementation yet.
CANDIDATES = [
    # H4: interleaving GDN with NoPE full attention, with pure-GDN controls at equal depth
    "precond_gdn_2l_1M",
    "precond_gdn_4l_1M",
    "precond_gdn_attn_nope_2l_1M",
    "precond_gdn_attn_nope_4l_1M",
    "precond_gdn_attn_rope_4l_1M",
    # H3: looped depth / GDP with an attention layer
    "gdp_h3_1M",
    "gdp_h3_attn_nope_1M",
    # H5: GDP (3 Householder) + NoPE attention, the Mistral-5-style block
    "gdp_h1_attn_nope_1M",
]

# one published line per baseline architecture, used purely as the recipe template
TEMPLATES = {
    "gated_deltanet": "gated_deltanet",
    "samba": "samba",
}


def template_lines() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (REPO / "commands_baselines.txt").read_text().splitlines():
        m = re.search(r"configs/([a-z0-9_]+)\.json", line)
        if m:
            out.setdefault(m.group(1), line)
    return out


def main() -> None:
    lines = [l for l in (REPO / "commands_baselines.txt").read_text().splitlines() if l.strip()]
    # the recipe template is the gated-deltanet baseline (linear RNN, same recipe as any candidate)
    tpl = next(l for l in lines if "configs/gated_deltanet_1M.json" in l)
    tpl_task = "multi-recall"
    tpl = next(l for l in lines if "configs/gated_deltanet_1M.json" in l and tpl_task in l)

    out = []
    for cfg in CANDIDATES:
        path = REPO / "configs" / f"{cfg}.json"
        if not path.exists():
            print(f"skip {cfg}: no config")
            continue
        for task in TIER0_TASKS:
            line = tpl.replace("configs/gated_deltanet_1M.json", f"configs/{cfg}.json")
            line = line.replace("zaydzuhri/multi-recall", f"zaydzuhri/{task}")
            line = line.replace("--eval-task multi_recall", f"--eval-task {task.replace('-', '_')}")
            line = re.sub(r"--job\.dump_folder exp/[^ ]*",
                          f"--job.dump_folder exp/{cfg.replace('_', '-')}-1M-{task}/128.seqlen1024.context1024."
                          f"warmup1250.update1.steps12500.cosine", line)
            line = line.replace("results/gated_deltanet.csv", f"results/{cfg}__{task}.csv")
            out.append(line)

    (REPO / "commands_candidates.txt").write_text("\n".join(out) + "\n")
    print(f"{len(out)} candidate commands = {len(CANDIDATES)} configs x {len(TIER0_TASKS)} tasks")


if __name__ == "__main__":
    main()
