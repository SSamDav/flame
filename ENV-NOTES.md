# Environment notes (Tasklets branch, pinned 2026-12-19)

Built with `uv`, Python 3.12.12. Reproduce:

    uv venv --python 3.12 .venv && source .venv/bin/activate
    uv pip install --torch-backend=auto torch triton
    uv pip install -e . --no-deps
    uv pip install "transformers==5.6.2" "datasets==3.6.0" "kernels==0.12.0" "flash-linear-attention==0.6.0" \
        torchdata einops ninja tiktoken tensorboard pytest wandb tyro
    uv pip install "git+https://github.com/pytorch/torchtitan.git@0b44d4c"

Verified on RTX 5060 Ti 16 GB, driver 580.196.07, sm_120:
torch 2.14.1+cu130, triton 3.8.0, fla 0.6.0, transformers 5.6.2, datasets 3.6.0, kernels 0.12.0.

## Why these pins (a real dependency diamond)

- `flame/data.py` and `tasklets/data.py` import `datasets.iterable_dataset.ShufflingConfig`
  and subclass `BufferShuffledExamplesIterable` internals. `ShufflingConfig` is gone from
  datasets 4.x and 5.x -> **datasets must stay 3.x**.
- `flash-linear-attention` 0.6.x requires `transformers>=5.6.2` -> **transformers must be 5.x**.
- transformers 5.6.2 breaks with `kernels>=0.13` (`LayerRepository` now requires revision/version)
  -> **kernels==0.12.0**.
- torchtitan 0b44d4c does not declare `tyro`; install it explicitly.

## 3rdparty/ (git submodules, pinned)

Two git submodules. They are the *reference* checkouts, not what the venv imports
(the venv gets `flash-linear-attention==0.6.0` from PyPI, per the pins above).

| path | url | pin | what it is |
|---|---|---|---|
| `3rdparty/flash-linear-attention` | `zaydzuhri/flash-linear-attention` | `ff76ca0` | fla **0.2.0** (`fla/__init__.py`), the version the paper pinned -- inspection only, the venv runs 0.6.0 |
| `3rdparty/torchtitan` | `Erland366/torchtitan` | `5e2033c` | torchtitan fork used as the training framework |

Get them with the repo:

    git submodule update --init --recursive      # ~19 MB, 2 submodules

Both pins are ordinary commits on the forks' `main` (verified 2026-12-20: the commit
exists and `git merge-base --is-ancestor <pin> main` is true in a full clone of each),
so a plain clone can check them out -- no `--depth` trick needed. The gitlink records a
fixed commit, so `branch` is deliberately absent from `.gitmodules` (no `--remote`
tracking: the pin is the point).

Open discrepancy, not resolved: the install recipe above takes torchtitan from
**`pytorch/torchtitan@0b44d4c`**, while `3rdparty/torchtitan` is the Erland366 fork at
`5e2033c`. Two different checkouts. If the runs used the submodule, the
`uv pip install git+...torchtitan...` line is stale; if they used the pip line, the
submodule is only a reference. Settle it before quoting either as "the" torchtitan.

`3rdparty/lm-evaluation-harness` was declared in `.gitmodules` with no gitlink and no
checkout; that entry was removed 2026-12-20. Add it back as a real submodule if the
harness is ever needed.

## Gotchas

- Use `--training.data_backend {flame,tasklets}` (NOT `--training.n`; argparse prefix-matches it to num_workers).
- Run through `torchrun --nproc_per_node=1 --rdzv_backend c10d --rdzv_endpoint localhost:PORT -m flame.train`
  (train.py needs LOCAL_RANK), or `NGPU=1 bash train.sh ...`.
- TileLang-free: fine.
- `Attention` in fla 0.6.0 raises ImportError unless `flash-attn` is installed, so transformer/nsa/mla
  configs do not run yet. GLA/GDN/Mamba-style layers do.
- Triton prints "Triton 3.9.0 or newer is recommended for Blackwell" with 3.8.0; GLA fwd/bwd ran fine.
- `python flame/train.py` fails (`No module named 'tasklets'`); use `-m flame.train` from the repo root.

## Smoke test that passes (2026-12-19)

5 steps, configs/gla_1M.json, dataset zaydzuhri/multi-recall, batch 8, seq_len 1024, no torch.compile:
step 1 loss 5.8291, 0.33 GiB, training completed. Log: /tmp/smoke-train.log

## flash-attn workaround (`tools/sdpa_attn_compat.py`)

`fla/layers/attn.py` line 72 raises `ImportError: Please install Flash Attention` at model
construction when `flash_attn_func is None` (fla 0.6.0). Consequence without a workaround:
`transformer`, `samba`, `nsa`, `mla` and any `precond_gated_deltanet` with an `attn` block
cannot even be instantiated. Confirmed on 2026-12-19 with `AutoModelForCausalLM.from_config`
on `configs/transformer_500k.json` and `configs/samba_1M.json`.

`tools/sdpa_attn_compat.py` patches `fla.layers.attn` to use
`torch.nn.functional.scaled_dot_product_attention`. It also makes `"rope_theta": null` mean
NoPE (fla always builds a `RotaryEmbedding`, so NoPE is not reachable otherwise).

Run through the shim (never by editing `flame/train.py`):

    python -m tools.train_sdpa <args identical to flame.train>
    torchrun ... -m tools.train_sdpa <args>     # replaces -m flame.train

Not emulated: sliding windows, softcap, alibi, returned attention probabilities. The
Tasklets protocol (seq_len = context_len = 1024, no window) never uses them.

**Trust rule** (revised 2026-12-19 on the owner's decision, recorded as D2): the SDPA path
is the accepted route; flash-attn is NOT to be installed for now. Bit-identical output is
explicitly not the bar -- it is unreachable anyway, because float reduction order differs
between kernels even within torch. The bar is **accuracy equality within seed noise**: one
baseline (transformer) must be reproduced from the paper inside 2 sigma over 3 seeds before
any architecture comparison is believed. Until that lands, a run here is tier-0 evidence at
best.

Why the bar is cheap: on this GPU `torch.nn.functional.scaled_dot_product_attention`
dispatches to torch's FLASH_ATTENTION backend (verified 2026-12-19: FLASH_ATTENTION,
EFFICIENT_ATTENTION, CUDNN_ATTENTION and MATH all available), so the shim already runs flash
kernels -- only the vendor changes.

Scope limit of the shim: it patches `fla.layers.attn` only. Twelve modules in fla 0.6.0
import `flash_attn`: `layers/attn.py`, `layers/bitattn.py`, `layers/mla.py`, `layers/moba.py`,
`layers/mom.py`, `layers/multiscale_retention.py`, `layers/parallax.py`, `layers/rodimus.py`,
`ops/deltaformer/parallel.py`, `ops/moba/parallel.py`, `ops/nsa/naive.py`,
`ops/nsa/parallel.py`. Running `nsa`, `mla`, `moba`, `rodimus`, `mome` or `parallax` needs
the same treatment file by file.

## Hybrid configs for the GDN + full-attention candidate

All `precond_gated_deltanet` (fla's GDN variant with a preconditioner), 2 heads x 32 head_dim,
hidden 64, vocab 292:

| config | layers | attention layer | positional |
|---|---|---|---|
| `precond_gdn_2l_1M.json` | 2 | none (control) | — |
| `precond_gdn_attn_nope_2l_1M.json` | 2 | 1 (one GDN swapped) | none |
| `precond_gdn_4l_1M.json` | 4 | none (control) | — |
| `precond_gdn_attn_nope_4l_1M.json` | 4 | 3 (Samba-style 3:1) | none |
| `precond_gdn_attn_rope_4l_1M.json` | 4 | 3 (Samba-style 3:1) | RoPE |

The 2-layer pair isolates "a full-attention layer instead of one GDN layer" at equal depth;
the 4-layer pair is the standard 3:1 interleave. The control runs are not optional: without
them a win cannot be separated from depth, from the preconditioner, or from the positional
encoding.

## Per-layer mixer stacks: the `hybrid` model type (2026-12-22, owner's ask)

The hybrid support in `custom_models/lstm` covers two types only (base mixer + `attn.layers`).
The 4-layer stacking sweep (Flywheel H11) needs three in one stack, in a given order, so there
is a new model type:

    custom_models/hybrid/{config_hybrid.py,modeling_hybrid.py}   model_type "hybrid"
    mixer_types: ["lstm" | "gdn" | "attn", ...]   one entry per layer, order = depth order

`mixer_types` must agree with `attn.layers` (the config raises on load if they disagree), and
`HybridModel` subclasses `LSTMModel`, so the forward path, cache handling and generation code
are the ones the 2-layer lstm+attn hybrid already runs -- only the block list is rebuilt.

Two things to know before comparing these runs to anything else:

  * **Blocks are mixer-only.** `HybridBlock` is a copy of `LSTMBlock` (norm + mixer + residual),
    so a `gdn` layer here is a bare `GatedDeltaNet` mixer, *not* fla's `GatedDeltaNetBlock`,
    which adds a `GatedMLP`. That matches our 2-layer hybrid, and it is deliberate: mixing the
    two block shapes would confound mixer type with the presence of an MLP. It does mean these
    `gdn` layers are not the paper's `gated_deltanet` layers.
  * **Not param-matched.** The four orders differ by ~22% in parameters (118,700 to 145,216 at
    hidden 64, vocab 292), so a win says "this order at this budget", not "this order at equal
    parameters".

Name trap, worth a line: transformers' `PretrainedConfig` already has a `layer_types` field with
a strict validator (`full_attention`, `linear_attention`, `hybrid`, ...). Our first version used
that name and training ran fine, but `convert_dcp_to_hf` died with
`StrictDataclassClassValidationError` when writing `config.json`. Hence `mixer_types`.

Configs, all 4 layers, attn last (except `lala`), NoPE, `commands_hybrid4l.txt`
(4 orders x 4 tier-0 tasks x 3 seeds, lr 1e-2):

| config | order | params |
|---|---|---|
| `hybrid4l_lala_1M.json` | LSTM -> attn -> LSTM -> attn | 145,216 |
| `hybrid4l_lgga_1M.json` | LSTM -> GDN -> GDN -> attn | 134,536 |
| `hybrid4l_ggla_1M.json` | GDN -> GDN -> LSTM -> attn | 134,536 |
| `hybrid4l_ggga_1M.json` | GDN -> GDN -> GDN -> attn | 118,700 |

lr 1e-2 only, and three seeds rather than a sweep: H6 showed the 4-layer sweep maximum is a seed
lottery (one seed 0.45, the rest 0.0), so the design buys seeds instead of LRs. Generator:
`tools/make_hybrid4l_commands.py`; smoke-tested at 5 steps for `lala`, `lgga` and `ggga`,
including convert + evaluate.

## Ministral-3-style control (`configs/transformer_gqa_ministral_style_1M.json`)

Verified against the real thing on 2026-12-19 (HF config blob for
`mistralai/Ministral-3-8B-Instruct-2512`, model_type `mistral3`, arXiv 2601.08584 of 2026-01-13):
the LM half is a vanilla dense decoder -- 34 layers, hidden 4096, 32 q heads / 8 kv heads
(GQA 4:1), head_dim 128, RMSNorm eps 1e-5, SwiGLU 14336, **`sliding_window: null`**, i.e. no
sliding-window attention at all, and RoPE with YaRN (rope_theta 1e6, factor 16,
original_max_position_embeddings 16384, max_position_embeddings 262144). There is no
MoE, no hybrid, no linear-attention layer in it.

What that means for this repo: there is nothing exotic to port. The only structural choices
that differ from `transformer_500k` are GQA and the norm eps. This config is therefore a
*control*, not a new architecture: it exists so that a win by the hybrid cannot be explained
away as "you forgot grouped KV heads" or "you used a different norm".

Not reproducible in fla, and deliberately not attempted:
- YaRN / rope scaling. fla's `RotaryEmbedding` takes only `rope_theta`; the attention layer
  has no YaRN path. Our sequences are 1024 tokens, so YaRN (whose whole purpose is extension
  beyond the trained length) has no effect here anyway. If a length-generalization hypothesis
  ever needs it, that is a separate node and a custom RoPE, not a config change.
- The vision tower (Pixtral) and the FP8 quantization. Irrelevant to Tasklets.

Deltas vs `transformer_500k`: 4 q heads x head_dim 16 with num_kv_heads=1 (4:1 GQA) instead of
2:2 MHA; norm_eps 1e-5 instead of 1e-6; hidden_act swish (silu equivalent). 275,520 params,
build verified on CPU through the SDPA shim.

## GDP + NoPE (what Mistral 5 Nano actually uses)

Checked 2026-12-19 against `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano Preview,
HF README changelog 2026-12-17; `params.json`). Its linear layer is **not** vanilla GDN:

    gdp: n_qk_heads 24 (head_dim 128), n_v_heads 24 (head_dim 64), conv_kernel_size 4,
         output_gate mamba2, decay.activation softplus, num_householder 3

Attention layers are sparse MQA (`dsa`: topk 2048, fp8 indexer) with **`"nope": "nope"`**.
`hybrid_layer_pattern` is `M-M-M` then nearly alternating: 32 GDP : 28 attention over 60
layers (~1:1), not Samba's 1:7. Plus MoE 512 experts (10 routed + 1 shared), wide residual
with retention, MTP depth 3, 1M context. `fla` 0.6.0 already ships `gated_deltaproduct`
(`GatedDeltaProductConfig.num_householder`), so no layer code is needed -- config only.

Consequence for this repo: the candidate is `configs/gdp_h3_attn_nope_1M.json`
(2 layers, `num_householder: 3`, layer 1 = full attention, NoPE), with
`configs/gdp_h3_1M.json` as the GDP-only control and `configs/gdp_h1_attn_nope_1M.json`
as the householder-count ablation.

### NoPE plumbing detail

fla's config validator rejects `"rope_theta": null` ("must be positive and finite",
`fla/models/configuration_utils.py`). `tools/sdpa_attn_compat.py` therefore translates
`null` -> `NOPE_SENTINEL = 1e9` at parse time, and `Attention.__init__` swaps the rotary
module for a passthrough when it sees the sentinel. That is a true NoPE, not "RoPE with an
enormous base". Verified by construction inspection: the attention layer's `rotary` is
`_NoRotary` for both NoPE configs and never built for pure-GDP layers.

## Baseline subset (`tools/make_baseline_commands.py`, 2026-12-19)

Owner's decision the same day: reproduce the paper's setup (per-task specialists, its own
recipe), not a multi-task model -- but **start from the tier-0 tasks only**. `commands.py`
(the paper's generator, 25 archs x 16 tasks = 400 commands) is left untouched; the new
script filters it to:

    archs: transformer (pure-attention reference), gated_deltanet (linear core of H4),
           gated_deltaproduct (linear core of H5; paper uses n_h = 2, config matches at
           196,744), samba (the only hybrid the paper itself evaluates)
    tasks: counting, multi-recall, modular-addition, sorting   (tier 0, per the protocol
           node; the set lives in tools/tier0.py and both generators import it, so the
           baseline and candidate lists cannot drift apart)
           changed 2026-12-22 (D6): flip-flop out, counting in -- flip-flop reached
           >= 0.99 in 14 of the 15 architectures we have results for (min 0.954), so it
           cannot rank candidates; counting spans 0 to 0.77 across the paper's 24 archs
           and nobody solves it.
           changed 2026-12-22 (D7): sorting in as a 4th task -- weakly correlated with
           counting (Pearson +0.30, Spearman +0.47 over the paper's 24 archs), 6 archs
           at 0.00 against none for counting, so it carries its own signal. Cost: +33%
           GPU per candidate (3 -> 4 tasks).

=> 16 architecture-task commands, each run once per learning rate = **48 training runs**.
`--tasks all` keeps the paper's full 16 (192 runs); `--archs` swaps the families.

Kept verbatim from the paper: 12,500 steps, batch 128, seq len 1,024 = context 1,024,
warmup 1,250, lr_min 0.1, eps 1e-15, weight decay 0.1, grad clip 1.0, seed 42, early stop
at val <= 5e-4, and the {1e-4, 1e-3, 1e-2} sweep with best-of-sweep selection.

Only paths change: `--training.dataset` goes from the paper's absolute
`/workspace/.cache/zaydzuhri___<task>/default` to the public hub id `zaydzuhri/<task>`
(existence checked via the API -- `flip-flop` last modified 2026-09-02, `multi-recall`
2026-06-19); flame's tasklets backend does `load_dataset(path=...)`, so a hub id is fine.

Run with `bash train_lr_sweep_best.sh --commands commands_baselines.txt --lrs 1e-4,1e-3,1e-2`.

### Still missing before these 48 runs are faithful

- **samba / sliding window**: `configs/samba_1M.json` uses `window_size: 128`; this shim
  deliberately raises instead of silently computing full attention, so samba is the one
  family out of four that is not yet the paper's model.
- **wandb**: `train_lr_sweep_best.sh` picks the best learning rate from the **wandb** run
  summary. Without a wandb project the selection step does not exist, and the paper always
  reports the best of the three.
- **data**: datasets download at start of run; only `zaydzuhri/multi-recall` is cached
  locally today (the other three tier-0 tasks will download).

## `parallel_fusion`: wiring, not parameters (2026-12-22)

`LSTMConfig.parallel_fusion` (default `False`) makes an attention block read the residual that
entered the **previous** block instead of the one it receives. For LSTM -> attention:

    u = x + LSTM(N1(x))
    serial    out = u + Attention(N2(u))
    parallel  out = u + Attention(N2(x))

Same two residual additions, same modules, same shapes: the parameter difference between the
arms is zero by construction. `configs/lstm_attn_nope_2l_parallel_1M.json` differs from the
serial config in exactly one key.

Two things that would silently break it:

* `LSTMBlock.forward` takes `attn_input` as a **keyword-only** argument. The
  gradient-checkpointing path calls the block positionally; a new positional parameter would
  shift every argument after it.
* `LSTMBlock.is_attention` is derived at construction (`not isinstance(self.attn, LSTMMixer)`)
  rather than re-read from `config.attn`, so the wiring decision lives in one place.

Before any run, `python -m tools.with_sdpa tools.test_parallel_fusion` checks 11 things: equal
parameter counts (91328), identical `state_dict` shapes, a strict load of the serial weights
into the parallel arm, the serial forward against a reference written from the formula
(0.00e+00), the parallel forward against its reference (0.00e+00), that the switch moves the
output, and that cached generation equals uncached for both arms. The serial reference exists
so a future edit cannot quietly change the arm that all of H11 rests on.

## LR optima here are order-dependent (2026-12-22)

The hybrid family does not have a single best learning rate. At 4 layers on counting, `lgga`
gains 0.11 going from 1e-2 to 1e-3 (0.3917 -> 0.5012) while `ggla` is flat (0.5453 -> 0.5205).
So "the hybrid peaks at 1e-2", read off the 2-layer arm and `ggla`, does not generalise.

The same sweep reopened a claim that had been withdrawn: the counting depth effect is
LR-dependent, not absent. The 2-layer sits at 0.3479 at 1e-3 against 0.5012/0.5205 for the
4-layer orders, a +0.15/+0.17 gap where the 2-layer's own seed spread is 0.04 wide -- but at
1e-2 the ranges overlap. Record the LR next to any depth comparison in this suite.

## The branch has more than one writer (2026-12-22)

`origin/tasklets` is not only written from this machine. A `git push` failed with
*"remote contains work that you do not have locally"* on a branch that had been pushed minutes
earlier: the remote carried `b67ea88 rwkv7: the init bug, the fix, and the post-fix numbers`,
committed elsewhere.

`git fetch origin` first, then look at both sides before integrating:

    git log --oneline HEAD..origin/tasklets       # what it has and I do not
    git log --oneline origin/tasklets..HEAD       # what I have and it does not
    git diff --name-only origin/tasklets...HEAD   # do the file sets even overlap?

Rebase, keeping a backup ref first, and only when the file sets are disjoint -- a rebase that
would touch the same file as the other writer needs a human decision, not a default:

    git branch backup-pre-rebase-<date>
    git rebase origin/tasklets
    git push origin tasklets

That rebase was clean (the remote commit touched only `docs/layers/`), and it is the shape to
expect: another session documents layers while this one runs experiments, so the two rarely
collide -- but a push that is never preceded by a fetch will keep failing.

## Evaluating a run needs a convert first (2026-12-22)

`tasklets.evaluate` loads the tokenizer from `--model-name`, i.e. from the run directory itself
(`AutoTokenizer.from_pretrained(args.model_name)`). Two entry paths behave differently:

- the paper's `train.sh` copies the code next to the run and a previous conversion leaves
  `config.json` + `tokenizer.json` in the run dir, so a bare evaluate works;
- the **shim entry** (`torchrun -m tools.train_sdpa`, used for `transformer` and `samba`) copies
  nothing, so a bare evaluate dies with *"You need to have sentencepiece or tiktoken installed to
  convert a slow tokenizer to a fast one"*.

Cost of getting this wrong: 9 of 27 coverage evals were lost silently -- the `||` branch just
logged `FAIL` and the loop moved on. Always convert before evaluating, for any family that needs
the shim:

    .venv/bin/python -m tools.with_sdpa flame.utils.convert_dcp_to_hf --path "$run" --step -1 \
      --config configs/<arch>_1M.json --tokenizer zaydzuhri/tasklets_tokenizer_256
    .venv/bin/python -m tools.with_sdpa tasklets.evaluate --model-name "$run" --task <task> \
      --dataset-name zaydzuhri/<slug> --split test --device cuda --dtype bfloat16 \
      --results-csv results/<arch>_lr<lr>_seed<seed>__<slug>.csv

## Launching runs: `exp-run`, and no wandb (2026-12-19, owner's instruction)

Two owner instructions drive this section: every training run goes through `exp-run` (the
wrapper documented in `~/Documents/code/arc-challenge-latent-search/AGENTS.md`, § "Running
heavy experiments"), and **no wandb** -- a free, open-source, local tracker instead.
`exp-run` puts each job in `app-training.slice` (MemoryHigh/MemoryMax, CPUQuota,
systemd-oomd), so a runaway run dies alone instead of taking the agent session with it.
Verified here: `exp-run --name smoke -- true` returns 0, the slice is active, and the
journal shows oomd already killed work in that slice on 2026-12-18.

Tracker: **TensorBoard**, `--metrics.enable_tensorboard 1 --metrics.enable_wandb 0`.
`enable_wandb = true` is a hard-coded default in `flame/models/fla.toml`, which is why no
wandb flag appears in the published commands; it has to be switched off explicitly.
TensorBoard is local, free, already installed (2.22.0), needs no account, and stays inside
the paper's stack -- torchtitan's metrics component supports exactly these two loggers, so
nothing in `flame/` or `torchtitan` is edited.

Wrapper: `tools/exp_run_baselines.py`, three modes.

    python tools/exp_run_baselines.py run --dry-run     # 48 scopes for tier 0, run nothing
    python tools/exp_run_baselines.py run --limit 1     # one architecture-task (3 runs)
    python tools/exp_run_baselines.py run               # all of tier 0, sequentially
    python tools/exp_run_baselines.py select            # best LR per combo, then convert+eval

`run` calls the paper's `train.sh` per (architecture, task, learning-rate) with the
published hyper-parameters verbatim, only the two metrics flags added. `select` replaces
the part of `train_lr_sweep_best.sh` that read a wandb summary: it reads the last
`validation/loss` out of each run's TensorBoard event file (falling back to any tag holding
"validation" and "loss", as the shell script did), takes the lowest across the three
learning rates, then converts DCP->HF and evaluates the winner -- the same three commands
the paper's script ran, each in its own scope. `--eval-results-csv` goes to
`results/<arch>__<task>.csv` because the published commands share one CSV per architecture
across all 16 tasks.

Verified by dry-run only: 36 scopes, 12 combos, paths and flags as described. No training
has been run yet.

## fla version: staying on 0.6.0 (owner, 2026-12-19)

The venv's `fla` is 0.6.0; the paper pinned 0.2.0 (now checked out at `3rdparty/flash-linear-attention`, commit `ff76ca0`). Owner's call: **keep 0.6.0**. Consequence to know: 0.6.0 raises on a missing flash-attn in `Attention.__init__` (so `transformer` and `samba` configs fail to build without the shim; `gated_deltanet` and `gated_deltaproduct` build fine), while 0.2.0 raises in `forward`. The SDPA shim is needed either way. Kernel-level behaviour of 0.6.0 versus 0.2.0 is not assumed identical -- the transformer baseline is what tests that (D2's reproduction gate).


## Sliding windows in the SDPA shim (2026-12-19)

`samba` was the one baseline family the shim could not serve: its attention layers carry
`window_size: 128` and the shim used to raise `NotImplementedError` rather than silently
drop the window. It is now emulated.

Mechanics: fla calls `flash_attn_func(..., window_size=(w - 1, 0), causal=True)`
(`fla/layers/attn.py:163`), so query i attends keys `[i - (w - 1), i]`, w keys in total.
The fallback builds that band itself as a boolean mask (`band_mask`, cached per
shape/window/device) and hands it to `scaled_dot_product_attention`, which carries the
causality too -- `is_causal` and an explicit mask are mutually exclusive.

Verified, not assumed:
- exactness against a literal Python loop reference (softmax over the allowed keys only):
  max abs error <= 6e-7 in float32 across `(127,0)`, `(3,0)`, `(2,2)`, `(3,1)` and the
  no-window case;
- a window larger than the sequence reproduces plain causal attention exactly;
- `samba_1M` now builds (180,416 params) and runs a 1,024-token forward on the 5060 Ti, and
  disabling `window_size` at runtime changes the logits (max diff 0.077) -- i.e. the mask is
  really applied, not ignored.

Cost, stated plainly: a masked SDPA cannot take the fused flash path, so samba's attention
layers run on the efficient/math kernels. Same arithmetic, slower. The linear and Mamba
layers are unaffected.

Remaining before the 36 runs mean anything: 15 of 16 task datasets are not in the local HF
cache, and nothing has been run yet.

## Pilot run, 2026-12-19 23:47-00:12 (first real numbers)

One combo through the whole path: `gated_deltanet` x `multi-recall`, all three learning
rates, `--limit 1`. Three `exp-run` scopes, 12,500 steps each (no early stop triggered),
~10 min per run on the 5060 Ti, TensorBoard events written, `select` picked from them,
DCP->HF conversion and `tasklets/evaluate.py` both ran.

    lr 1e-4   validation/loss 0.023698   <- selected
    lr 1e-3   validation/loss 0.026398
    lr 1e-2   validation/loss 0.046050

Selected run, evaluated on the 3,000-example test split: **primary accuracy 0.8167**
(`query_exact_match`), token accuracy 0.9935.

Against the paper: Figure 2 of arXiv 2611.27607 (the per-task heatmap, the only place the
per-task numbers live -- they are an image, not text) puts Gated DeltaNet on Multi recall at
**0.80**. We get 0.8167. Same number to the figure's two decimals, and consistent with the
task not being "solved" (< 0.90) by this architecture in the paper either.

What that does and does not prove. It proves the harness runs end to end and that a linear
family reproduces the paper, despite fla 0.6.0 instead of 0.2.0 and the TensorBoard switch.
It does NOT test the SDPA shim: GatedDeltaNet has no attention layer, so `transformer` and
`samba` -- 24 of the 48 tier-0 runs -- remain unvalidated by an actual run.

Two fixes the pilot forced, both already in the launcher:
- `train.sh` calls bare `python`; without the venv on PATH it dies with
  `ModuleNotFoundError: No module named 'fla'` and still echoes RUNNING DONE with exit 0.
  The launcher now puts the venv first and, more importantly, refuses to trust the exit
  code: a run counts only if a TensorBoard event file exists.
- `--metrics.enable_wandb 0` is not a valid flag (store_true) and the toml is merged after
  the argparse defaults, so `enable_wandb = true` always won. Hence `configs/fla_tb.toml`,
  a copy of `flame/models/fla.toml` with the metrics section switched to TensorBoard.
