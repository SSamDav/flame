#!/usr/bin/env bash
# FIX: transformer_1M on flip_flop never trained the paper's 12,500 steps.
# Paper (arXiv 2611.27607v1, §4 Evaluation): flip-flop is scored as accuracy averaged over
# non-masked TOKENS, not exact match. Our stored row (token 0.9423 / exact 0.3107) came from a run
# early-stopped at step 1,900 of 12,500 because early_stopping_threshold 5e-4 can never be met once
# the (masked-diluted) validation loss is already ~1e-4. This reruns the 3 LRs to full length with
# early stopping OFF and evaluates with the paper's metric.
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH" VIRTUAL_ENV="$PWD/.venv"
export PYTHONPATH="$PWD/tools/shimpath${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_PROJECT=tasklets NGPU=1
SEED=42; FAIL=0
for LR in 1e-3 1e-2 1e-4; do
  TAG="fix-transformer-flipflop-lr${LR}-seed${SEED}"
  OUT="exp/fix-transformer-lr${LR}-seed${SEED}-1M-flip-flop/128.seqlen1024.context1024.warmup1250.update1.steps12500.cosine.lr${LR}"
  echo "=== $TAG"
  exp-run --name "tasklets-${TAG}" --gpu-pct=off --gpu-mem=off -- bash train.sh \
    --job.config_file configs/fla_tb.toml --job.dump_folder "$OUT" \
    --model.config configs/transformer_1M.json \
    --model.tokenizer_path zaydzuhri/tasklets_tokenizer_256 \
    --optimizer.name AdamW --optimizer.eps 1e-15 --optimizer.lr "$LR" \
    --lr_scheduler.warmup_steps 1250 --lr_scheduler.lr_min 0.1 --lr_scheduler.decay_type cosine \
    --training.batch_size 128 --training.seq_len 1024 --training.context_len 1024 \
    --training.gradient_accumulation_steps 1 --training.steps 12500 \
    --training.max_norm 1.0 --training.skip_nan_inf \
    --training.data_backend tasklets --training.dataset zaydzuhri/flip-flop \
    --training.dataset_split train --training.validation_interval 100 \
    --training.validation_dataset_split test \
    --training.num_workers 4 --training.prefetch_factor 2 --training.seed "$SEED" \
    --training.compile --checkpoint.interval 2000 --checkpoint.load_step -1 \
    --checkpoint.keep_latest_k 2 --metrics.log_freq 5 > "/tmp/${TAG}.log" 2>&1
  if ls "$OUT"/tb/*/events.out.* >/dev/null 2>&1; then echo "trained ${TAG}"; else echo "FAIL ${TAG}"; FAIL=1; continue; fi
  .venv/bin/python -m tools.with_sdpa tasklets.evaluate --model-name "$OUT" --task flip_flop \
    --dataset-name zaydzuhri/flip-flop --split test --device cuda --dtype bfloat16 --eval-batch-size 8 \
    --results-csv "results/fix_transformer_lr${LR}_seed${SEED}__flip-flop.csv" \
    > "/tmp/${TAG}_eval.log" 2>&1 && echo "eval ${TAG}" || { echo "FAIL eval ${TAG}"; FAIL=1; }
  grep -oE "validation: loss=[0-9.]+" "/tmp/${TAG}.log" | tail -1 | sed "s/^/transformer lr=${LR} /" >> /tmp/fix_transformer_valloss.txt
done
echo "FIX done (FAIL=$FAIL)"
