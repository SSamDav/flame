#!/usr/bin/env bash
# D3 (owner's idea, 2026-12-21): 2-layer architectures where layer 1 is recurrent (GRU/LSTM) and
# layer 2 is NoPE attention, against the depth-matched pure recurrent control. Every arm is 2 layers
# of d=64, so the only thing that changes between an arm and its control is what layer 2 is.
# lr follows the paper's rule (select by validation loss); the recurrent arms win at 1e-2 (D1b).
# Usage: run_d3_hybrid.sh <phase: probe|full> ; validation losses logged to /tmp/d3_valloss.txt
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH" VIRTUAL_ENV="$PWD/.venv"
export PYTHONPATH="$PWD/tools/shimpath${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_PROJECT=tasklets NGPU=1
PHASE="${1:-probe}"
FAIL=0
run_one() {
  local ARCH="$1" SLUG="$2" LR="$3" SEED="$4"
  local TAG="d3-${SLUG}-lr${LR}-seed${SEED}"
  local OUT="exp/${SLUG}-seed${SEED}-lr${LR}-1M-modular-addition/128.seqlen1024.context1024.warmup1250.update1.steps12500.cosine.lr${LR}"
  echo "=== tasklets-${TAG}"
  exp-run --name "tasklets-${TAG}" --gpu-pct=off --gpu-mem=off -- bash train.sh \
    --job.config_file configs/fla_tb.toml --job.dump_folder "$OUT" \
    --model.config "configs/${ARCH}_1M.json" \
    --model.tokenizer_path zaydzuhri/tasklets_tokenizer_256 \
    --optimizer.name AdamW --optimizer.eps 1e-15 --optimizer.lr "$LR" \
    --lr_scheduler.warmup_steps 1250 --lr_scheduler.lr_min 0.1 --lr_scheduler.decay_type cosine \
    --training.batch_size 128 --training.seq_len 1024 --training.context_len 1024 \
    --training.gradient_accumulation_steps 1 --training.steps 12500 \
    --training.max_norm 1.0 --training.skip_nan_inf \
    --training.data_backend tasklets --training.dataset zaydzuhri/modular-addition \
    --training.dataset_split train --training.validation_interval 100 \
    --training.validation_dataset_split test --training.enable_early_stopping \
    --training.early_stopping_patience 2 --training.early_stopping_threshold 5e-4 \
    --training.num_workers 4 --training.prefetch_factor 2 --training.seed "$SEED" \
    --training.compile --checkpoint.interval 2000 --checkpoint.load_step -1 \
    --checkpoint.keep_latest_k 2 --metrics.log_freq 5 > "/tmp/tasklets-${TAG}.log" 2>&1
  if ! ls "$OUT"/tb/*/events.out.* >/dev/null 2>&1; then echo "FAIL ${TAG}"; FAIL=1; return; fi
  echo "trained ${TAG}"
  grep -oE "validation: loss=[0-9.]+" "/tmp/tasklets-${TAG}.log" | tail -1 \
    | sed "s/^/${ARCH} lr=${LR} seed=${SEED} /" >> /tmp/d3_valloss.txt
  .venv/bin/python -m tools.eval_by_position --ckpt "$OUT" --task modular_addition \
    --dataset-name zaydzuhri/modular-addition --split test --device cuda --dtype bfloat16 \
    --out "results/by_position/${ARCH}_lr${LR}_seed${SEED}__modular-addition.csv" \
    > "/tmp/tasklets-${TAG}_pos.log" 2>&1 && echo "pos ${TAG}" || { echo "FAIL pos ${TAG}"; FAIL=1; }
  .venv/bin/python -m tools.with_sdpa tasklets.evaluate --model-name "$OUT" --task modular_addition \
    --dataset-name zaydzuhri/modular-addition --split test --device cuda --dtype bfloat16 \
    --results-csv "results/${ARCH}_lr${LR}_seed${SEED}__modular-addition.csv" \
    > "/tmp/tasklets-${TAG}_eval.log" 2>&1 && echo "eval ${TAG}" || { echo "FAIL eval ${TAG}"; FAIL=1; }
}
touch /tmp/d3_valloss.txt
if [ "$PHASE" = probe ]; then
  run_one lstm_2l lstm-2l 1e-2 42
  run_one lstm_attn_nope_2l lstm-attn-nope-2l 1e-2 42
  run_one gru_2l gru-2l 1e-2 42
  run_one gru_attn_nope_2l gru-attn-nope-2l 1e-2 42
else
  for SEED in 100 101 102; do
    run_one lstm_2l lstm-2l 1e-2 "$SEED"
    run_one lstm_attn_nope_2l lstm-attn-nope-2l 1e-2 "$SEED"
    run_one gru_2l gru-2l 1e-2 "$SEED"
    run_one gru_attn_nope_2l gru-attn-nope-2l 1e-2 "$SEED"
  done
fi
echo "D3 ${PHASE} done (FAIL=$FAIL)"
