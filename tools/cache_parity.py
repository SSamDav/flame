"""Does generating with the KV cache agree with generating without it?

`sorting` is evaluated through `evaluate_generated_batch` -> `model.generate`, so a KV cache
that changes the emitted tokens changes the score. Run it through the shim, which is the same
attention path the real evaluation uses:

    python -m tools.with_sdpa tools.cache_parity <model-dir> <dataset-dir> [n] [split]

Exits 1 when the two disagree, so it can gate a run.
"""
from __future__ import annotations

import sys

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import fla
import custom_models
from tasklets.evaluate import tokenize_generation_batch


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    model_dir, dataset_dir = argv[0], argv[1]
    n = int(argv[2]) if len(argv) > 2 else 16
    split = argv[3] if len(argv) > 3 else 'validation'
    device = torch.device('cuda')

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
    model = model.to(device).eval()

    dataset = load_dataset(dataset_dir, split=split)
    if len(dataset) < n:
        raise SystemExit(f'{dataset_dir}:{split} has {len(dataset)} rows, need {n}')
    rows = [dataset[i] for i in range(n)]
    batch, target_lengths = tokenize_generation_batch(rows, tokenizer=tokenizer, device=device)
    max_new_tokens = max(target_lengths)

    print(f'  model: {model_dir}')
    print(f'  samples: {n}  prompt_len: {batch.input_ids.size(1)}  max_new_tokens: {max_new_tokens}')

    def generate(use_cache):
        with torch.inference_mode():
            return model.generate(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=use_cache,
            )

    cached = generate(True)
    full = generate(False)
    same_shape = cached.shape == full.shape
    same = same_shape and torch.equal(cached, full)
    print(f'  shapes: cached={tuple(cached.shape)} uncached={tuple(full.shape)}')
    if same:
        print('  PARITY OK -- cached decoding is identical to full-prefix decoding')
        return 0
    if same_shape:
        print(f'  PARITY FAILED -- {(cached != full).sum().item()} tokens differ')
    else:
        print('  PARITY FAILED -- shapes differ')
    return 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
