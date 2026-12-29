"""Parity and wiring tests for `parallel_fusion` in the lstm hybrid.

    python -m tools.with_sdpa tools.test_parallel_fusion

The parallel arm is a wiring change only: the attention block reads the residual that entered
the *previous* block instead of the one it receives. For LSTM -> attention that is

    u = x + LSTM(N1(x))
    serial    out = u + Attention(N2(u))
    parallel  out = u + Attention(N2(x))

Same two residual additions, same modules, same shapes. What has to be true before any run:

  1. zero parameter difference between the arms, from the same seed;
  2. the serial path is byte-for-byte what it was, checked against an independent reference
     written from the formula rather than from the block code;
  3. the parallel path matches the formula too, and actually differs from the serial one;
  4. cached, one-token-at-a-time decoding agrees with a full forward pass.

A failure here means the comparison would measure the implementation, not the architecture.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from custom_models.lstm.config_lstm import LSTMConfig  # noqa: E402
from custom_models.lstm.modeling_lstm import LSTMForCausalLM  # noqa: E402

BASE = json.loads((REPO / "configs/lstm_attn_nope_2l_1M.json").read_text())
FAILURES: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{'  ' + detail if detail else ''}")
    if not ok:
        FAILURES.append(label)


# fla's RMSNorm is a Triton kernel, so the whole test has to run on the GPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build(parallel: bool, seed: int = 42) -> LSTMForCausalLM:
    cfg = copy.deepcopy(BASE)
    cfg["parallel_fusion"] = parallel
    torch.manual_seed(seed)
    return LSTMForCausalLM(LSTMConfig(**cfg)).eval().to(DEVICE)


def mixer(module, hidden, mask):
    """Call a mixer the way the block does, discarding the attention/cache returns."""
    out = module(hidden_states=hidden, attention_mask=mask, past_key_values=None,
                 output_attentions=False, use_cache=False)
    return out[0]


def reference(model, ids, parallel: bool) -> torch.Tensor:
    """The two stacks written straight from the spec, not from the block code."""
    mask = torch.ones_like(ids)
    x = model.model.embeddings(ids)
    b0, b1 = model.model.layers[0], model.model.layers[1]
    u = x + mixer(b0.attn, b0.attn_norm(x), mask)
    read = x if parallel else u
    out = u + mixer(b1.attn, b1.attn_norm(read), mask)
    return model.lm_head(model.model.norm(out))


def main() -> None:
    ids = torch.randint(1, BASE["vocab_size"], (2, 32), device=DEVICE)
    serial, parallel = build(False), build(True)

    print("1. the arms are the same model")
    ns = sum(p.numel() for p in serial.parameters())
    np_ = sum(p.numel() for p in parallel.parameters())
    check("parameter counts equal", ns == np_, f"{ns} vs {np_}")
    ks = {k: tuple(v.shape) for k, v in serial.state_dict().items()}
    kp = {k: tuple(v.shape) for k, v in parallel.state_dict().items()}
    check("state_dict keys and shapes equal", ks == kp,
          f"{len(ks)} tensors" if ks == kp else f"{set(ks) ^ set(kp)}")
    parallel.load_state_dict(serial.state_dict(), strict=True)
    check("serial weights load into the parallel arm, strict", True)

    print("2. the two config files differ only by the flag")
    import copy as _copy
    counts = {}
    for name in ("lstm_attn_nope_2l_1M", "lstm_attn_nope_2l_parallel_1M"):
        cfg = json.loads((REPO / f"configs/{name}.json").read_text())
        torch.manual_seed(42)
        counts[name] = sum(p.numel() for p in LSTMForCausalLM(LSTMConfig(**cfg)).parameters())
    a, b = counts["lstm_attn_nope_2l_1M"], counts["lstm_attn_nope_2l_parallel_1M"]
    check("serial and parallel configs have equal parameter counts", a == b, f"{a} vs {b}")
    serial_json = json.loads((REPO / "configs/lstm_attn_nope_2l_1M.json").read_text())
    parallel_json = json.loads((REPO / "configs/lstm_attn_nope_2l_parallel_1M.json").read_text())
    diff = sorted(k for k in set(serial_json) | set(parallel_json)
                  if serial_json.get(k) != parallel_json.get(k))
    check("the two configs differ in exactly one key", diff == ["parallel_fusion"], f"{diff}")

    print("3. serial parity, against the formula")
    with torch.no_grad():
        got = serial(input_ids=ids).logits
        want = reference(serial, ids, parallel=False)
    d = (got - want).abs().max().item()
    check("serial forward matches the serial reference", d < 1e-6, f"max|diff| {d:.2e}")

    print("4. the parallel arm is wired as specified")
    with torch.no_grad():
        got_p = parallel(input_ids=ids).logits
        want_p = reference(parallel, ids, parallel=True)
    d = (got_p - want_p).abs().max().item()
    check("parallel forward matches the parallel reference", d < 1e-6, f"max|diff| {d:.2e}")
    d = (got_p - got).abs().max().item()
    check("the switch changes the output", d > 1e-3, f"max|diff| {d:.2e}")

    print("5. generation: cached and uncached must agree")
    # Generated tasks (sorting) go through model.generate, so this is the path that matters.
    # Compare against use_cache=False rather than feeding back the tuple the model returns:
    # a raw tuple is not what generate passes, and the fla attention layer expects a cache
    # object, so a tuple-based check would fail for reasons that never occur in the pipeline.
    for name, model in (("serial", serial), ("parallel", parallel)):
        with torch.no_grad():
            cached = model.generate(input_ids=ids, max_new_tokens=8, do_sample=False,
                                    use_cache=True, pad_token_id=0)
            plain = model.generate(input_ids=ids, max_new_tokens=8, do_sample=False,
                                   use_cache=False, pad_token_id=0)
        same = torch.equal(cached, plain)
        check(f"{name}: cached generation equals uncached", same,
              "" if same else f"{int((cached != plain).sum())} tokens differ")

    print("6. teacher-forced scoring does not depend on the cache")
    for name, model in (("serial", serial), ("parallel", parallel)):
        with torch.no_grad():
            a = model(input_ids=ids, use_cache=True).logits
            b = model(input_ids=ids, use_cache=False).logits
        d = (a - b).abs().max().item()
        check(f"{name}: logits identical with and without use_cache", d < 1e-6, f"max|diff| {d:.2e}")

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        raise SystemExit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
