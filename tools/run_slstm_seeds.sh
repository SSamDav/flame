#!/usr/bin/env bash
# Extra seeds for the sLSTM arm -- the one result in rung 0c that needs a 2-sigma bar.
# sLSTM solved modular-addition at 1.0000 exact with seed 42 (val loss 2e-06); a single
# seed is not a result (D2 decision, 2026-12-19: the bar is accuracy inside the noise
# between seeds, 2 sigma, 3 seeds). This reruns the SAME arm at the SAME lr the stage-1
# selection picked (1e-2) on the same three tier-0 tasks, for seeds 100 and 101.
#
# Why only 1e-2 and not the full sweep: lr selection is a property of the *task*, and
# lr 1e-2 was selected by lowest validation loss on modular-addition for this arm. The
# question now is seed variance, not another lr hunt.
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH" VIRTUAL_ENV="$PWD/.venv"
export PYTHONPATH="$PWD/tools/shimpath${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_PROJECT=tasklets NGPU=1

ARCH=slstm_2l
LR=1e-2
SEEDS="${SEEDS:-100 101}"
TASKS="${TASKS:-modular-addition flip-flop multi-recall}"
FAIL=0

run_one() {  # seed task
  local SEED="$1" TASK="$2"
  local TAG="slstm-seed${SEED}-${TASK}-lr${LR}"
  local OUT="exp/${ARCH}-seed${SEED}-lr${LR}-1M-${TASK}/128.seqlen1024.context1024.warmup1250.update1.steps12500.cosine.lr${LR}"
  local CSV="results/${ARCH}_lr${LR}_seed${SEED}__${TASK}.csv"
  if [ -s "$CSV" ]; then echo "skip ${TAG} (already evaluated)"; return 0; fi
  # a stale checkpoint makes train.sh resume and do ZERO steps (gotcha, 2026-12-22)
  rm -rf "$OUT"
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
    --training.data_backend tasklets --training.dataset "zaydzuhri/${TASK}" \
    --training.dataset_split train --training.validation_interval 100 \
    --training.validation_dataset_split test --training.enable_early_stopping \
    --training.early_stopping_patience 2 --training.early_stopping_threshold 5e-4 \
    --training.num_workers 4 --training.prefetch_factor 2 --training.seed "$SEED" \
    --training.compile --checkpoint.interval 2000 --checkpoint.load_step -1 \
    --checkpoint.keep_latest_k 2 --metrics.log_freq 5 > "/tmp/tasklets-${TAG}.log" 2>&1
  if ! ls "$OUT"/tb/*/events.out.* >/dev/null 2>&1; then echo "FAIL train ${TAG}"; FAIL=1; return 1; fi
  local EVAL_TASK="${TASK//-/_}"
  .venv/bin/python -m tools.with_sdpa tasklets.evaluate --model-name "$OUT" --task "$EVAL_TASK" \
    --dataset-name "zaydzuhri/${TASK}" --split test --device cuda --dtype bfloat16 \
    --results-csv "$CSV" > "/tmp/tasklets-${TAG}_eval.log" 2>&1 \
    && echo "eval ${TAG}" || { echo "FAIL eval ${TAG}"; FAIL=1; }
}

for S in $SEEDS; do for T in $TASKS; do run_one "$S" "$T"; done; done
echo "slstm seeds done (FAIL=$FAIL)"
