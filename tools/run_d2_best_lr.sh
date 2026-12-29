#!/usr/bin/env bash
# D2 (protocol step 3, amended by the owner on 2026-12-21): ONE learning rate per arm, three seeds.
# Learnt from D1b/D1c: the paper selects lr by lowest validation loss over {1e-4,1e-3,1e-2}, and the
# effect is categorical (1.0 vs 0.0 on modular_addition), so a single fixed lr measures lr luck.
#   lstm, gru            -> 1e-2  (D1b: exact 1.000 at seed 42; 1e-3 gave 0.078-0.372)
#   gated_deltaproduct   -> 1e-3  (D1c: val loss 0.540 vs 1.266 at 1e-4 and 1.838 at 1e-2)
#   precond_gdn_4l       -> probe {1e-3,1e-2} at seed 42 only: it costs ~35 min/run here, so the full
#                           3-lr grid is disproportionate; 1e-4 is skipped as the least likely winner.
# All arms use configs/fla_tb.toml (== flame/models/fla.toml except tensorboard instead of wandb).
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH" VIRTUAL_ENV="$PWD/.venv"
export PYTHONPATH="$PWD/tools/shimpath${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_PROJECT=tasklets NGPU=1
FAIL=0
run_one() {
  local ARCH="$1" SLUG="$2" LR="$3" SEED="$4"
  local TAG="d2-${SLUG}-lr${LR}-seed${SEED}"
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
    | sed "s/^/${ARCH} lr=${LR} seed=${SEED} /" >> /tmp/d2_valloss.txt
  .venv/bin/python -m tools.eval_by_position --ckpt "$OUT" --task modular_addition \
    --dataset-name zaydzuhri/modular-addition --split test --device cuda --dtype bfloat16 \
    --out "results/by_position/${ARCH}_lr${LR}_seed${SEED}__modular-addition.csv" \
    > "/tmp/tasklets-${TAG}_pos.log" 2>&1 && echo "pos ${TAG}" || { echo "FAIL pos ${TAG}"; FAIL=1; }
  .venv/bin/python -m tools.with_sdpa tasklets.evaluate --model-name "$OUT" --task modular_addition \
    --dataset-name zaydzuhri/modular-addition --split test --device cuda --dtype bfloat16 \
    --results-csv "results/${ARCH}_lr${LR}_seed${SEED}__modular-addition.csv" \
    > "/tmp/tasklets-${TAG}_eval.log" 2>&1 && echo "eval ${TAG}" || { echo "FAIL eval ${TAG}"; FAIL=1; }
}
: > /tmp/d2_valloss.txt
for SEED in 100 101 102; do
  run_one lstm lstm 1e-2 "$SEED"
  run_one gru gru 1e-2 "$SEED"
  run_one gated_deltaproduct gated-deltaproduct 1e-3 "$SEED"
done
run_one precond_gdn_4l precond-gdn-4l 1e-3 42
run_one precond_gdn_4l precond-gdn-4l 1e-2 42
echo "D2 done (FAIL=$FAIL)"
