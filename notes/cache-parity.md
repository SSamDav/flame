# KV-cache parity for the generated-sequence tasks (2026-12-29)

`sorting` is evaluated by generation: `tasklets/evaluate.py` routes any task in
`GENERATED_SEQUENCE_TASKS` through `evaluate_generated_batch`, which calls
`model.generate(...)`. That uses the KV cache by default, so a cache that does not agree with
full-prefix decoding silently changes the score. `research/tasklets_runner.py` refuses to
start until `sorting_cache_verified` is set, for exactly this reason.

Check: `python -m tools.with_sdpa tools.cache_parity <model-dir> data/tier0/sorting 16`.
It generates the same 16 validation rows twice, once with `use_cache=True` and once with
`use_cache=False`, and exits 1 if the emitted tokens differ. 16 rows is a smoke test, not a
proof; the failure below is input-dependent, so a clean run does not certify an architecture.

## Result: 28 of 34 sorting checkpoints agree, 6 do not

| family | result |
|---|---|
| `transformer` (1 model) | **FAIL**, 144 of 160 tokens differ |
| `pathrep-transformer` (3 seeds) | **FAIL**, 131-136 tokens differ |
| `path-attn` (1 model) | **FAIL**, 3 tokens differ |
| `pathrep-path-attn` seed 201/203 | pass |
| `pathrep-path-attn` seed 202 | **FAIL**, 2 tokens differ |
| hybrid (`hybrid4l-*`, `attn-lstm-*`, `lstm-attn-*`) | pass |
| `gated-deltanet`, `gated-deltaproduct`, `smearedk` | pass |
| `lstm-2l` | pass |

## What this means

- The `transformer` and `path-attn` families decode differently with and without the cache,
  so their sorting numbers are not trustworthy. `results/transformer_lr1e-2_seed42__sorting.csv`
  records 0.0000; that may be the cache rather than the model.
- `pathrep-path-attn` passes on two seeds and fails on the third with the same architecture,
  so the defect is input-dependent and a green run on one seed does not clear it.
- The hybrid family the loop is confined to (`model_type: hybrid`, `config_path`
  `configs/hybrid2l_al_mlp0_nope_1M.json`) agrees. `allowed_paths` limits candidates to
  `custom_models/hybrid` and `configs`, and the config pins `model_type`, so a candidate
  cannot switch to the `transformer` or `path_attn` model types.
- A candidate that adds or changes a mixer's caching must re-run this check before its
  sorting score counts.
