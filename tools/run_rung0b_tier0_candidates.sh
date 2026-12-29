#!/usr/bin/env bash
# Rung 0b -- the four mixer families that had a config in configs/ but never entered a command file
# (rwkv7, hgrn2, mesa_net, comba), on the three tier-0 tasks.
#
# Why these and what they can/cannot show:
#   rwkv7 (delta rule, linear-time), hgrn2 (linear), mesa_net (learned preconditioner), comba (linear).
#   None of them is a non-linear recurrence: a win says a linear mixer can do the task; a loss says
#   nothing about non-linearity. sLSTM / mLSTM / minGRU need code first -> rung 0c.
#
# Cost control, following the paper's selection rule (arXiv 2611.27607v1 SS4.1 = lowest validation
# loss per arm, never a fixed lr) instead of the full 3-lr sweep on every task:
#   stage 1: modular-addition x 3 lrs per arm (12 runs) -- the task where the lr decides 0.000 vs 0.746
#   stage 2: flip-flop and multi-recall at the lr stage 1 picked (8 runs)
#   20 runs, ~13 min/run on one GPU.
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH" VIRTUAL_ENV="$PWD/.venv"
export PYTHONPATH="$PWD/tools/shimpath${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_PROJECT=tasklets NGPU=1

SEED=42
LRS="1e-4 1e-3 1e-2"
STAGE1_TASK=modular-addition
STAGE2_TASKS="flip-flop multi-recall"
ARMS="${ARMS:-rwkv7 hgrn2 mesa_net comba}"
VALLOSS=/tmp/rung0b_valloss.txt
FAIL=0
: > "$VALLOSS"

run_one() {  # arch task lr
  local ARCH="$1" TASK="$2" LR="$3"
  local SLUG="${ARCH//_/-}"
  local TAG="rung0b-${SLUG}-${TASK}-lr${LR}-seed${SEED}"
  local OUT="exp/${SLUG}-seed${SEED}-lr${LR}-1M-${TASK}/128.seqlen1024.context1024.warmup1250.update1.steps12500.cosine.lr${LR}"
  local CSV="results/${ARCH}_lr${LR}_seed${SEED}__${TASK}.csv"
  if [ -s "$CSV" ]; then echo "skip ${TAG} (already evaluated)"; return 0; fi
  # A stale dump folder makes the trainer resume the OLD checkpoint and finish in seconds,
  # silently re-evaluating the previous model. Wipe it: these runs are not meant to resume.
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
  grep -oE "validation: loss=[0-9.]+" "/tmp/tasklets-${TAG}.log" | tail -1 \
    | sed "s/^/${ARCH} ${TASK} lr=${LR} seed=${SEED} /" >> "$VALLOSS"
  local EVAL_TASK="${TASK//-/_}"
  .venv/bin/python -m tools.with_sdpa tasklets.evaluate --model-name "$OUT" --task "$EVAL_TASK" \
    --dataset-name "zaydzuhri/${TASK}" --split test --device cuda --dtype bfloat16 \
    --results-csv "$CSV" > "/tmp/tasklets-${TAG}_eval.log" 2>&1 \
    && echo "eval ${TAG}" || { echo "FAIL eval ${TAG}"; FAIL=1; return 1; }
}

for ARCH in $ARMS; do
  for LR in $LRS; do run_one "$ARCH" "$STAGE1_TASK" "$LR"; done
done

python3 - "$VALLOSS" "$ARMS" <<'PY' > /tmp/rung0b_picks.txt
import collections, re, sys
vals = collections.defaultdict(list)
for line in open(sys.argv[1]):
    m = re.match(r"(\S+) (\S+) lr=(\S+) seed=(\S+) validation: loss=([0-9.eE+-]+)$", line.strip())
    if m:
        vals[m.group(1)].append((float(m.group(5)), m.group(3)))
for arch in sys.argv[2].split():
    picks = sorted(vals.get(arch, []))
    print(arch, picks[0][1] if picks else "1e-3")
PY
cat /tmp/rung0b_picks.txt
for ARCH in $ARMS; do
  LR=$(awk -v a="$ARCH" '$1==a {print $2}' /tmp/rung0b_picks.txt)
  [ -z "$LR" ] && { echo "no pick for $ARCH"; FAIL=1; continue; }
  for TASK in $STAGE2_TASKS; do run_one "$ARCH" "$TASK" "$LR"; done
done

echo "rung0b done (FAIL=$FAIL)"
