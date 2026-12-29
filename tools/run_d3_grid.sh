#!/usr/bin/env bash
# D3 grid: the owner's 2-layer hybrid (layer 1 recurrent, layer 2 NoPE attention) versus the
# depth-matched pure recurrent control, on the three tier-0 screening tasks
# (modular-addition, multi-recall, flip-flop) -- the tasks we test before scaling.
#
#   phase probe : every arm x lr {1e-2,1e-3} x seed 42, all three tasks. Existing results are skipped.
#                 Follows the paper's selection rule: lr is chosen by lowest validation loss per arm
#                 and task, never fixed, because the effect of lr on these tasks is categorical.
#   phase full  : the best lr per (arm, task) from the probe, seeds 100/101/102.
#
# Arms: lstm_2l, lstm_attn_nope_2l, gru_2l, gru_attn_nope_2l (all d=64, 2 layers).
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH" VIRTUAL_ENV="$PWD/.venv"
export PYTHONPATH="$PWD/tools/shimpath${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_PROJECT=tasklets NGPU=1
PHASE="${1:-probe}"
ARMS="lstm_2l:lstm-2l lstm_attn_nope_2l:lstm-attn-nope-2l gru_2l:gru-2l gru_attn_nope_2l:gru-attn-nope-2l"
FAIL=0
run_one() {
  local ARCH="$1" SLUG="$2" LR="$3" SEED="$4" TASK="$5"
  local TAG="d3-${SLUG}-${TASK}-lr${LR}-seed${SEED}"
  local OUT="exp/${SLUG}-seed${SEED}-lr${LR}-1M-${TASK}/128.seqlen1024.context1024.warmup1250.update1.steps12500.cosine.lr${LR}"
  local CSV="results/${ARCH}_lr${LR}_seed${SEED}__${TASK}.csv"
  if [ -s "$CSV" ] && [ -s "results/by_position/${ARCH}_lr${LR}_seed${SEED}__${TASK}.csv" ]; then
    echo "skip ${TAG} (already evaluated)"; return
  fi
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
  if ! ls "$OUT"/tb/*/events.out.* >/dev/null 2>&1; then echo "FAIL ${TAG}"; FAIL=1; return; fi
  echo "trained ${TAG}"
  grep -oE "validation: loss=[0-9.]+" "/tmp/tasklets-${TAG}.log" | tail -1 \
    | sed "s/^/${ARCH} ${TASK} lr=${LR} seed=${SEED} /" >> /tmp/d3_valloss.txt
  local EVAL_TASK="${TASK//-/_}"
  .venv/bin/python -m tools.eval_by_position --ckpt "$OUT" --task "$EVAL_TASK" \
    --dataset-name "zaydzuhri/${TASK}" --split test --device cuda --dtype bfloat16 \
    --out "results/by_position/${ARCH}_lr${LR}_seed${SEED}__${TASK}.csv" \
    > "/tmp/tasklets-${TAG}_pos.log" 2>&1 && echo "pos ${TAG}" || { echo "FAIL pos ${TAG}"; FAIL=1; }
  .venv/bin/python -m tools.with_sdpa tasklets.evaluate --model-name "$OUT" --task "$EVAL_TASK" \
    --dataset-name "zaydzuhri/${TASK}" --split test --device cuda --dtype bfloat16 \
    --results-csv "$CSV" > "/tmp/tasklets-${TAG}_eval.log" 2>&1 \
    && echo "eval ${TAG}" || { echo "FAIL eval ${TAG}"; FAIL=1; }
}
# best_lr <arm> <task> -> the lr whose seed-42 probe run reached the LOWEST validation loss
# (the paper's selection rule, arXiv 2611.27607v1 §4.1). Reads /tmp/d3_valloss.txt lines shaped
# "<arm> <task> lr=<lr> seed=<seed> validation: loss=<v>" (older lines may omit <task>).
# Fixed 2026-12-21: the previous awk split the wrong field and always returned empty, which made
# every full-phase run silently fall back to 1e-2.
best_lr() {
  python3 - "$1" "$2" <<'PY'
import re, sys
arm, task = sys.argv[1], sys.argv[2]
best = None
try:
    lines = open("/tmp/d3_valloss.txt").read().splitlines()
except FileNotFoundError:
    sys.exit(0)
for line in lines:
    m = re.match(r"(\S+) (\S+) lr=(\S+) seed=(\S+) validation: loss=([0-9.eE+-]+)$", line)
    if not m:
        continue
    a, t, lr, seed, loss = m.groups()
    if a != arm or seed != "42" or t != task:
        continue
    v = float(loss)
    if best is None or v < best[0]:
        best = (v, lr)
if best:
    print(best[1])
PY
}
touch /tmp/d3_valloss.txt
if [ "$PHASE" = probe ]; then
  for TASK in modular-addition multi-recall flip-flop; do
    for PAIR in $ARMS; do
      for LR in 1e-2 1e-3; do
        run_one "${PAIR%%:*}" "${PAIR##*:}" "$LR" 42 "$TASK"
      done
    done
  done
else
  for TASK in modular-addition multi-recall flip-flop; do
    for PAIR in $ARMS; do
      LR=$(best_lr "${PAIR%%:*}" "$TASK"); LR="${LR:-1e-2}"
      echo "--- best lr for ${PAIR%%:*} on ${TASK}: ${LR}"
      for SEED in 100 101 102; do
        run_one "${PAIR%%:*}" "${PAIR##*:}" "$LR" "$SEED" "$TASK"
      done
    done
  done
fi
echo "D3 ${PHASE} done (FAIL=$FAIL)"
