#!/usr/bin/env bash
# D1b: finish the paper's selection protocol for the LSTM/GRU positive control on modular_addition.
# Paper (arXiv 2611.27607v1, §4.1 + Table 1) sweeps lr over {1e-4, 1e-3, 1e-2} and reports the run
# with the LOWEST VALIDATION LOSS. D1 only ran 1e-3; this runs the two missing lrs at seed 42.
# train.sh exits 0 even when a run crashes, so every step verifies the TensorBoard artefacts.
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH" VIRTUAL_ENV="$PWD/.venv"
export PYTHONPATH="$PWD/tools/shimpath${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_PROJECT=tasklets NGPU=1
SEED=42
FAIL=0
for MODEL in lstm gru; do
  for LR in 1e-2 1e-4; do
    TAG="d1b-${MODEL}-modadd-lr${LR}-seed${SEED}"
    OUT="exp/${MODEL}-seed${SEED}-lr${LR}-1M-modular-addition/128.seqlen1024.context1024.warmup1250.update1.steps12500.cosine.lr${LR}"
    echo "=== tasklets-${TAG}"
    exp-run --name "tasklets-${TAG}" --gpu-pct=off --gpu-mem=off -- bash train.sh \
      --job.config_file configs/fla_tb.toml --job.dump_folder "$OUT" \
      --model.config "configs/${MODEL}_1M.json" \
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
    .venv/bin/python -m tools.eval_by_position --ckpt "$OUT" --task modular_addition \
      --dataset-name zaydzuhri/modular-addition --split test --device cuda --dtype bfloat16 \
      --out "results/by_position/${MODEL}_lr${LR}_seed${SEED}__modular-addition.csv" \
      > "/tmp/tasklets-${TAG}_pos.log" 2>&1 && echo "pos ${TAG}" || { echo "FAIL pos ${TAG}"; FAIL=1; }
    .venv/bin/python -m tools.with_sdpa tasklets.evaluate --model-name "$OUT" --task modular_addition \
      --dataset-name zaydzuhri/modular-addition --split test --device cuda --dtype bfloat16 \
      --results-csv "results/${MODEL}_lr${LR}_seed${SEED}__modular-addition.csv" \
      > "/tmp/tasklets-${TAG}_eval.log" 2>&1 && echo "eval ${TAG}" || { echo "FAIL eval ${TAG}"; FAIL=1; }
    grep -oE "validation: loss=[0-9.]+" "/tmp/tasklets-${TAG}.log" | tail -1 \
      | sed "s/^/${MODEL} lr=${LR} seed=${SEED} /" >> /tmp/d1b_valloss.txt
  done
done
echo "D1b done (FAIL=$FAIL)"
