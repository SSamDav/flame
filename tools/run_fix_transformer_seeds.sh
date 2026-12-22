#!/usr/bin/env bash
# Seed check for the residual flip-flop gap: transformer_1M (168,768 params, identical to Table 2)
# reaches token 0.951 at seed 42 vs the paper's ~1.0. Full 12,500 steps, lr 1e-2 (best of the
# three), no early stopping, scored with the paper's metric (token accuracy, §4 Evaluation).
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH" VIRTUAL_ENV="$PWD/.venv"
export PYTHONPATH="$PWD/tools/shimpath${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_PROJECT=tasklets NGPU=1
LR=1e-2; FAIL=0
for SEED in 100 101 102; do
  TAG="fix-transformer-flipflop-lr${LR}-seed${SEED}"
  OUT="exp/fix-transformer-lr${LR}-seed${SEED}-1M-flip-flop/128.seqlen1024.context1024.warmup1250.update1.steps12500.cosine.lr${LR}"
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
  ls "$OUT"/tb/*/events.out.* >/dev/null 2>&1 || { echo "FAIL ${TAG}"; FAIL=1; continue; }
  .venv/bin/python -m tools.with_sdpa tasklets.evaluate --model-name "$OUT" --task flip_flop \
    --dataset-name zaydzuhri/flip-flop --split test --device cuda --dtype bfloat16 --batch-size 16 \
    --results-csv "results/fix_transformer_lr${LR}_seed${SEED}__flip-flop.csv" \
    > "/tmp/${TAG}_eval.log" 2>&1 && echo "eval seed${SEED}" || { echo "FAIL eval seed${SEED}"; FAIL=1; }
done
echo "SEEDS done (FAIL=$FAIL)"
