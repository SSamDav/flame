#!/usr/bin/env bash
# Rung 0 -- screen single-mixer candidates on the ONE task where the plain recurrent wins.
# modular-addition: GRU/LSTM 4L = 1.000 while linear attention sits at 0.000-0.05 (D1b, paper Fig. 2).
# Selection rule = the paper's (arXiv 2611.27607v1 SS4.1): lowest validation loss per arm, never a fixed lr,
# because on this task a wrong lr reads as exact 0.000 (gru_2l: 0.000 @1e-2 vs 0.746 @1e-3).
# Only survivors go on to multi-recall / noisy-recall / selective-copy.
# seed 42, depth 2, d64 to match the 2-layer hybrids of D3. Arms already measured at the other lr are skipped.
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH" VIRTUAL_ENV="$PWD/.venv"
export PYTHONPATH="$PWD/tools/shimpath${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_PROJECT=tasklets NGPU=1
TASK=modular-addition
SEED=42
# arch:slug:lr  -- only the lr combinations not yet measured on modular-addition
JOBS="precond_gdn_2l:precond-gdn-2l:1e-2 precond_gdn_2l:precond-gdn-2l:1e-3 \
gdp_h3:gdp-h3:1e-2 kda:kda:1e-2 kda:kda:1e-3 \
gated_deltanet:gated-deltanet:1e-2 transformer:transformer:1e-3"
FAIL=0

for J in $JOBS; do
  ARCH="${J%%:*}"; REST="${J#*:}"; SLUG="${REST%%:*}"; LR="${REST##*:}"
  TAG="rung0-${SLUG}-${TASK}-lr${LR}-seed${SEED}"
  OUT="exp/${SLUG}-seed${SEED}-lr${LR}-1M-${TASK}/128.seqlen1024.context1024.warmup1250.update1.steps12500.cosine.lr${LR}"
  CSV="results/${ARCH}_lr${LR}_seed${SEED}__${TASK}.csv"
  if [ -s "$CSV" ]; then echo "skip ${TAG} (already evaluated)"; continue; fi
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
  if ! ls "$OUT"/tb/*/events.out.* >/dev/null 2>&1; then echo "FAIL train ${TAG}"; FAIL=1; continue; fi
  grep -oE "validation: loss=[0-9.]+" "/tmp/tasklets-${TAG}.log" | tail -1 \
    | sed "s/^/${ARCH} ${TASK} lr=${LR} seed=${SEED} /" >> /tmp/rung0_valloss.txt
  EVAL_TASK="${TASK//-/_}"
  .venv/bin/python -m tools.with_sdpa tasklets.evaluate --model-name "$OUT" --task "$EVAL_TASK" \
    --dataset-name "zaydzuhri/${TASK}" --split test --device cuda --dtype bfloat16 \
    --results-csv "$CSV" > "/tmp/tasklets-${TAG}_eval.log" 2>&1 \
    && echo "eval ${TAG}" || { echo "FAIL eval ${TAG}"; FAIL=1; }
done

# summary: lowest val loss per arm = the lr the paper's rule would pick
python3 - <<'PY'
import csv, glob, re, collections
vals = collections.defaultdict(list)
try:
    for line in open("/tmp/rung0_valloss.txt"):
        m = re.match(r"(\S+) (\S+) lr=(\S+) seed=(\S+) validation: loss=([0-9.eE+-]+)$", line.strip())
        if m: vals[m.group(1)].append((float(m.group(5)), m.group(3)))
except FileNotFoundError:
    pass
print(f"{'arm':22s} {'best lr':8s} {'val loss':>10s}  exact@test")
for arch in sorted(set(list(vals) + [f.split('/')[-1].split('_lr')[0] for f in glob.glob('results/*_lr*_seed42__modular-addition.csv')])):
    picks = sorted(vals.get(arch, []))
    acc = {}
    for f in glob.glob(f"results/{arch}_lr*_seed42__modular-addition.csv"):
        lr = f.split("_lr")[1].split("_seed")[0]
        r = list(csv.DictReader(open(f)))[-1]
        acc[lr] = r["exact_match_accuracy"][:6]
    if not picks and not acc: continue
    blr, bv = (picks[0][1], picks[0][0]) if picks else ("-", float("nan"))
    print(f"{arch:22s} {blr:8s} {bv:10.5f}  " + " ".join(f"{k}:{v}" for k, v in sorted(acc.items())))
PY
echo "rung0 done (FAIL=$FAIL)"
