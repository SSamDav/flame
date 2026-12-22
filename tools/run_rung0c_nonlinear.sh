#!/usr/bin/env bash
# Rung 0c -- the genuinely NON-LINEAR recurrences (sLSTM, mLSTM, minGRU) on the three tier-0 tasks.
# These need code that neither `fla` nor upstream ships: see docs/layers/<arm>.md.
#
# Why: D3-B (hybrid NoPE) and rung 0/0b only cover the linear-mixer families. A win from sLSTM/minGRU
# would say a non-linear recurrence can do state tracking at d=64; the mLSTM arm is the capacity
# control (matrix memory, exponential gates, *linear* update) so "non-linearity" and "more state"
# do not move together. minGRU must be run in BOTH forms: log-space (paper) and vanilla signed,
# because log-space keeps h >= 0 with a positive diagonal transition (Merrill et al. 2404.08819).
#
# Cost control = the paper's selection rule (lowest validation loss per arm, never a fixed lr):
#   stage 1: modular-addition x 3 lrs per arm -- the task where a wrong lr reads as exact 0.000
#   stage 2: flip-flop + multi-recall at the lr stage 1 picked
# Flags mirror run_rung0b_tier0_candidates.sh on purpose so arms stay comparable inside the screen.
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH" VIRTUAL_ENV="$PWD/.venv"
export PYTHONPATH="$PWD/tools/shimpath${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_PROJECT=tasklets NGPU=1

SEED="${SEED:-42}"
LRS="${LRS:-1e-4 1e-3 1e-2}"
STAGE1_TASK=modular-addition
STAGE2_TASKS="${STAGE2_TASKS-flip-flop multi-recall}"
# arm = config basename; a missing config means that layer is not implemented yet -> skipped loudly
# ARMS/SEED/VALLOSS are overridable so the same runner serves the params-matched reruns
ARMS="${ARMS:-slstm_2l mlstm_2l mingru_2l mingru_vanilla_2l}"
VALLOSS="${VALLOSS:-/tmp/rung0c_valloss.txt}"
# STEPS/CSVTAG exist so a longer run (or any variant of the same arm+lr+seed) does not
# collide with the standard 12,500-step cell: the CSV name carries CSVTAG.
STEPS="${STEPS:-12500}"
CSVTAG="${CSVTAG:-}"
FAIL=0
: > "$VALLOSS"

run_one() {  # arch task lr
  local ARCH="$1" TASK="$2" LR="$3"
  local SLUG="${ARCH//_/-}"
  local TAG="rung0c-${SLUG}-${TASK}-lr${LR}-seed${SEED}"
  local OUT="exp/${SLUG}-seed${SEED}-lr${LR}-1M-${TASK}/128.seqlen1024.context1024.warmup1250.update1.steps${STEPS}.cosine.lr${LR}"
  local CSV="results/${ARCH}_lr${LR}_seed${SEED}__${TASK}${CSVTAG}.csv"
  if [ ! -s "configs/${ARCH}_1M.json" ]; then echo "SKIP ${TAG}: configs/${ARCH}_1M.json missing (layer not implemented)"; return 0; fi
  if [ -s "$CSV" ]; then echo "skip ${TAG} (already evaluated)"; return 0; fi
  echo "=== tasklets-${TAG}"
  exp-run --name "tasklets-${TAG}" --gpu-pct=off --gpu-mem=off -- bash train.sh \
    --job.config_file configs/fla_tb.toml --job.dump_folder "$OUT" \
    --model.config "configs/${ARCH}_1M.json" \
    --model.tokenizer_path zaydzuhri/tasklets_tokenizer_256 \
    --optimizer.name AdamW --optimizer.eps 1e-15 --optimizer.lr "$LR" \
    --lr_scheduler.warmup_steps 1250 --lr_scheduler.lr_min 0.1 --lr_scheduler.decay_type cosine \
    --training.batch_size 128 --training.seq_len 1024 --training.context_len 1024 \
    --training.gradient_accumulation_steps 1 --training.steps "$STEPS" \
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
    && echo "eval ${TAG}" || { echo "FAIL eval ${TAG}"; FAIL=1; }
}

# stage 1
for A in $ARMS; do for L in $LRS; do run_one "$A" "$STAGE1_TASK" "$L"; done; done

# stage 2 -- the lr with the lowest validation loss on stage 1, per arm
for A in $ARMS; do
  BEST=$(grep "^${A} ${STAGE1_TASK} " "$VALLOSS" 2>/dev/null | sed 's/.*lr=\([^ ]*\) .*loss=\(.*\)/\2 \1/' | sort -g | head -1 | awk '{print $2}')
  if [ -z "${BEST:-}" ]; then echo "no val loss for ${A}; skipping stage 2"; continue; fi
  echo "--- ${A}: best lr from stage 1 = ${BEST}"
  for T in $STAGE2_TASKS; do run_one "$A" "$T" "$BEST"; done
done

echo "--- rung0c summary (arm / lr / exact / token)"
for f in results/*_lr*_seed${SEED}__*.csv; do
  case "$(basename "$f")" in slstm_*|mlstm_*|mingru_*) ;; *) continue ;; esac
  .venv/bin/python - "$f" <<'PY'
import csv,sys
r=list(csv.DictReader(open(sys.argv[1])))[-1]
print(f"{sys.argv[1].split('/')[-1][:-4]:45s} exact {float(r['exact_match_accuracy']):.4f}  token {float(r['token_accuracy']):.4f}")
PY
done
echo "rung0c done (FAIL=$FAIL)"
