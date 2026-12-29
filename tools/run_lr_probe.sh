#!/usr/bin/env bash
# D1c: pick the paper's best learning rate (lowest validation loss) per arm on modular_addition,
# one seed, three lrs {1e-4,1e-3,1e-2} -- the paper's selection rule (arXiv 2611.27607v1, Table 1),
# so the later 10/3-seed runs use ONE lr instead of re-measuring lr luck.
# Usage: ARCHS="gated_deltaproduct precond_gdn_4l" LRS="1e-4 1e-3 1e-2" SEED=42 bash tools/run_lr_probe.sh
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH" VIRTUAL_ENV="$PWD/.venv"
export PYTHONPATH="$PWD/tools/shimpath${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_PROJECT=tasklets NGPU=1
ARCHS="${ARCHS:-gated_deltaproduct precond_gdn_4l}"
LRS="${LRS:-1e-4 1e-3 1e-2}"
SEED="${SEED:-42}"
OUTFILE="${OUTFILE:-/tmp/d1c_valloss.txt}"
: > "$OUTFILE"
FAIL=0
for ARCH in $ARCHS; do
  SLUG="${ARCH//_/-}"
  for LR in $LRS; do
    TAG="d1c-${SLUG}-modadd-lr${LR}-seed${SEED}"
    OUT="exp/${SLUG}-seed${SEED}-lr${LR}-1M-modular-addition/128.seqlen1024.context1024.warmup1250.update1.steps12500.cosine.lr${LR}"
    echo "=== tasklets-${TAG}"
    exp-run --name "tasklets-${TAG}" --gpu-pct=off --gpu-mem=off -- bash train.sh \
      --job.config_file flame/models/fla.toml --job.dump_folder "$OUT" \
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
    if ls "$OUT"/tb/*/events.out.* >/dev/null 2>&1; then echo "trained ${TAG}"; else echo "FAIL ${TAG}"; FAIL=1; continue; fi
    VL=$(grep -oE "validation: loss=[0-9.]+" "/tmp/tasklets-${TAG}.log" | tail -1 | cut -d= -f2)
    echo "${ARCH} lr=${LR} seed=${SEED} valloss=${VL:-nan}" >> "$OUTFILE"
    .venv/bin/python -m tools.eval_by_position --ckpt "$OUT" --task modular_addition \
      --dataset-name zaydzuhri/modular-addition --split test --device cuda --dtype bfloat16 \
      --out "results/by_position/${ARCH}_lr${LR}_seed${SEED}__modular-addition.csv" \
      > "/tmp/tasklets-${TAG}_pos.log" 2>&1 && echo "pos ${TAG}" || { echo "FAIL pos ${TAG}"; FAIL=1; }
    .venv/bin/python -m tools.with_sdpa tasklets.evaluate --model-name "$OUT" --task modular_addition \
      --dataset-name zaydzuhri/modular-addition --split test --device cuda --dtype bfloat16 \
      --results-csv "results/${ARCH}_lr${LR}_seed${SEED}__modular-addition.csv" \
      > "/tmp/tasklets-${TAG}_eval.log" 2>&1 && echo "eval ${TAG}" || { echo "FAIL eval ${TAG}"; FAIL=1; }
  done
done
echo "D1c done (FAIL=$FAIL)"
