"""Eval-only diagnostic: per-position accuracy and first-error position.

Reuses tasklets.evaluate's tokenisation and label mask so the numbers are
directly comparable with results/*.csv, and adds the two things the exact-match
metric throws away:

  * accuracy at each labelled position (does the state track up to position k
    and then break, or are the errors scattered?)
  * per-sample first-error position (median over the split, and a histogram)

Runs on CPU or GPU; the CPU path is for the "no GPU" checkpoint review.

    python -m tools.eval_by_position --ckpt exp/<run>/.../lr1e-3 \
        --task modular_addition --dataset-name zaydzuhri/modular-addition \
        --split test --device cpu --dtype float32 \
        --out results/by_position/<name>.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import tools.sdpa_attn_compat as compat

compat.install()

from tasklets import evaluate as tl  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True, help="Local HF checkpoint dir.")
    p.add_argument("--task", required=True, choices=tl.TASK_CHOICES)
    p.add_argument("--dataset-name", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="float32", choices=list(tl.DTYPE_MAP.keys()))
    p.add_argument("--out", required=True, help="Per-position CSV to write.")
    return p.parse_args()


def load(ckpt: str, device: torch.device, dtype):
    tok = AutoTokenizer.from_pretrained(ckpt)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token if tok.eos_token is not None else "<pad>"
        if tok.pad_token is None:
            tok.add_special_tokens({"pad_token": "<pad>"})
    model = AutoModelForCausalLM.from_pretrained(ckpt, torch_dtype=dtype)
    if os.path.isdir(ckpt):
        tl._reload_exact_weights(model, ckpt)
    model.to(device).eval()
    return model, tok


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dtype = tl.infer_dtype(args.dtype, device)
    task = tl.normalize_task_name(args.task)
    if task in tl.GENERATED_SEQUENCE_TASKS:
        raise SystemExit(f"{task} is a generated-sequence task; this diagnostic is teacher-forced only.")

    model, tokenizer = load(args.ckpt, device, dtype)
    dataset = tl.resolve_split_dataset(args.dataset_name, split=args.split)
    if not isinstance(dataset, Dataset):
        raise SystemExit("expected a map-style Dataset; pass a concrete --split")

    pos_n: list[int] = []
    pos_correct: list[int] = []
    first_error: list[int] = []
    num_labeled = num_correct = num_exact = num_samples = 0

    with torch.no_grad():
        for rows in tl.batch_iter(dataset, batch_size=args.batch_size, max_samples=args.max_samples):
            batch = tl.tokenize_aligned_batch(rows, tokenizer=tokenizer, device=device)
            logits = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits
            preds = logits[:, :-1, :].argmax(dim=-1)
            correct = (preds == batch.target_ids) & batch.label_mask

            width = correct.size(1)
            if len(pos_n) < width:
                pos_n.extend([0] * (width - len(pos_n)))
                pos_correct.extend([0] * (width - len(pos_correct)))
            pos_n_t = batch.label_mask.sum(dim=0).tolist()
            pos_c_t = (correct & batch.label_mask).sum(dim=0).tolist()
            for p, (n, c) in enumerate(zip(pos_n_t, pos_c_t)):
                pos_n[p] += int(n)
                pos_correct[p] += int(c)

            per_sample_correct = correct.sum(dim=1)
            per_sample_total = batch.num_labeled_tokens
            num_exact += int((per_sample_correct == per_sample_total).sum().item())
            num_labeled += int(per_sample_total.sum().item())
            num_correct += int(per_sample_correct.sum().item())
            num_samples += len(rows)

            for i in range(correct.size(0)):
                wrong = (~correct[i]) & batch.label_mask[i]
                idx = torch.nonzero(wrong, as_tuple=False)
                first_error.append(int(idx[0].item()) if idx.numel() else -1)

    rows_out = []
    for p in range(len(pos_n)):
        if pos_n[p] == 0:
            continue
        rows_out.append({"position": p, "n": pos_n[p], "correct": pos_correct[p],
                         "accuracy": round(pos_correct[p] / pos_n[p], 6)})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["position", "n", "correct", "accuracy"])
        w.writeheader()
        w.writerows(rows_out)

    solved = [f for f in first_error if f < 0]
    failed = [f for f in first_error if f >= 0]
    print(f"ckpt: {args.ckpt}")
    print(f"task: {task}  split: {args.split}  samples: {num_samples}  labeled_tokens: {num_labeled}")
    print(f"exact_match_accuracy: {num_exact / num_samples:.6f}")
    print(f"token_accuracy: {num_correct / num_labeled:.6f}")
    print(f"solved_samples: {len(solved)}/{num_samples}")
    if failed:
        print(f"first_error median: {statistics.median(failed):.1f}  mean: {statistics.mean(failed):.2f}")
    for q in (8, 16, 32, 64, 96, 124, 126):
        row = next((r for r in rows_out if r["position"] == q), None)
        if row:
            print(f"  acc@{q:3d} = {row['accuracy']:.4f} (n={row['n']})")
    print(f"per_position_csv: {out}")


if __name__ == "__main__":
    main()
