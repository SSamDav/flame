#!/usr/bin/env bash
# D0: eval-only per-position pass over the modular_addition checkpoints.
# fla's forward is triton/CUDA-only, so "no GPU" is not available for these archs;
# each run is seconds, no training.
set -u
cd "$(dirname "$0")/.."
OUT=results/by_position
mkdir -p "$OUT"
SUM=$OUT/_summary.csv
echo "run,checkpoint,exact_match,token_accuracy,solved,first_error_median,acc@8,acc@16,acc@32,acc@64,acc@96" > "$SUM"
for ck in $(find exp -name model.safetensors | grep modular-addition | sort); do
  dir=$(dirname "$ck"); run=$(basename $(dirname "$dir"))/$(basename "$dir")
  name=$(basename $(dirname "$dir"))__$(basename "$dir")
  log=/tmp/pos_$name.log
  .venv/bin/python -m tools.eval_by_position --ckpt "$dir" --task modular_addition \
      --dataset-name zaydzuhri/modular-addition --split test --device cuda --dtype bfloat16 \
      --out "$OUT/$name.csv" > "$log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "FAIL $name (rc=$rc)"; tail -3 "$log"; continue; fi
  ex=$(grep -oP '^exact_match_accuracy: \K.*' "$log"); tk=$(grep -oP '^token_accuracy: \K.*' "$log")
  so=$(grep -oP '^solved_samples: \K.*' "$log"); fe=$(grep -oP '^first_error median: \K[0-9.]+' "$log")
  a8=$(grep -oP 'acc@  8 = \K[0-9.]+' "$log"); a16=$(grep -oP 'acc@ 16 = \K[0-9.]+' "$log")
  a32=$(grep -oP 'acc@ 32 = \K[0-9.]+' "$log"); a64=$(grep -oP 'acc@ 64 = \K[0-9.]+' "$log")
  a96=$(grep -oP 'acc@ 96 = \K[0-9.]+' "$log")
  echo "$run,$dir,$ex,$tk,$so,${fe:-},${a8:-},${a16:-},${a32:-},${a64:-},${a96:-}" >> "$SUM"
  echo "ok $name exact=$ex token=$tk first_err=${fe:-none}"
done
echo "DONE -> $SUM"
