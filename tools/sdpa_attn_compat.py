"""flash-attn fallbacks for fla's Attention layer (no GPU work happens on import).

Why this exists
---------------
`fla/layers/attn.py` raises ImportError at *construction* time when the `flash-attn`
package is missing (verified in fla 0.6.0, line 72). flash-attn does not build on this
machine yet (CUDA 13 + torch 2.14, no nvcc in the venv path), so every architecture with
a full-attention layer -- `transformer`, `samba`, and `precond_gated_deltanet` with an
`attn` block -- fails before a single step runs.

`install()` patches the two module-level symbols fla imports:

  * `flash_attn_func` / `flash_attn_varlen_func` -> torch SDPA (numerically the same
    operation; not bit-identical to flash-attn).
  * optionally, NoPE support: fla builds a `RotaryEmbedding` unconditionally and its config
    validator rejects `rope_theta: null` (fla/models/configuration_utils.py, "must be
    positive and finite"). With `nope=True`, `null` is translated to `NOPE_SENTINEL`
    (1e9) at config-parse time and the rotary module is then replaced by a passthrough,
    which is a true NoPE -- not a very large RoPE base.

Local sliding windows ARE emulated (`window_size=(left, right)`), because `samba` -- one of
the paper's own architectures and one of our baselines -- uses them: fla passes
`(window_size - 1, 0)` with `causal=True` (fla/layers/attn.py:163), so query i sees keys
`[i - (w - 1), i]`. The fallback builds the band mask itself and hands it to SDPA. Cost:
a masked SDPA cannot use the fused flash backend at 1024 keys, so those layers fall to
efficient/math attention -- correct, and slower than flash-attn would be.

Still not emulated, on purpose: softcap, alibi, returned attention probabilities. None of
them appear in the Tasklets recipe, and failing loudly beats silently changing the maths.

Usage
-----
    import tools.sdpa_attn_compat as compat
    compat.install()                 # SDPA + NoPE support
    ...AutoModelForCausalLM.from_config(cfg)...

For training runs use `python -m tools.train_sdpa <same args as flame.train>`; it
installs this shim before the model is built.

Trust rule: any number produced through this path must be validated by reproducing a
paper accuracy before it is used to promote a hypothesis.
"""
from __future__ import annotations

import inspect

import torch
import torch.nn.functional as F

_DROPOUT_KEYS = ("dropout_p", "softmax_scale", "causal")

_BAND_CACHE: dict[tuple, torch.Tensor] = {}


def band_mask(lq: int, lk: int, left: int, right: int, causal: bool, device) -> torch.Tensor:
    """True where a query may attend. flash-attn convention: query i sees [i-left, i+right]."""
    key = (lq, lk, left, right, causal, str(device))
    cached = _BAND_CACHE.get(key)
    if cached is not None:
        return cached
    if lq != lk:
        raise NotImplementedError(
            f"windowed attention with different query/key lengths ({lq} vs {lk}) is not emulated"
        )
    i = torch.arange(lq, device=device).unsqueeze(1)
    j = torch.arange(lk, device=device).unsqueeze(0)
    allow = torch.ones((lq, lk), dtype=torch.bool, device=device)
    if left >= 0:
        allow &= j >= i - left
    if right >= 0:
        allow &= j <= i + right
    if causal:
        allow &= j <= i
    if not bool(allow.any()):
        raise ValueError(f"band mask (left={left}, right={right}, causal={causal}) is empty")
    _BAND_CACHE[key] = allow
    return allow


def _to_sdpa_layout(x: torch.Tensor) -> torch.Tensor:
    # fla passes (batch, seqlen, heads, head_dim)
    return x.transpose(1, 2)


def sdpa_attn_func(q, k, v, dropout_p: float = 0.0, softmax_scale=None, causal: bool = True,
                   window_size=(-1, -1), softcap=None, alibi=None, deterministic: bool = False,
                   return_attn_probs: bool = False, **kwargs):
    if softcap is not None or alibi is not None:
        raise NotImplementedError("softcap/alibi are not emulated by the SDPA fallback")
    if return_attn_probs:
        raise NotImplementedError("attention probabilities are not returned by the SDPA fallback")
    q_, k_, v_ = (_to_sdpa_layout(t) for t in (q, k, v))
    windowed = window_size not in (None, (-1, -1))
    if windowed:
        left, right = (int(w) for w in window_size)
        # an explicit mask and is_causal are mutually exclusive; the mask carries causality
        mask = band_mask(q_.size(-2), k_.size(-2), left, right, bool(causal), q_.device)
        out = F.scaled_dot_product_attention(
            q_, k_, v_,
            attn_mask=mask,
            dropout_p=float(dropout_p) if dropout_p else 0.0,
            is_causal=False,
            scale=softmax_scale,
            enable_gqa=q_.size(1) != k_.size(1),
        )
    else:
        out = F.scaled_dot_product_attention(
            q_, k_, v_,
            dropout_p=float(dropout_p) if dropout_p else 0.0,
            is_causal=bool(causal),
            scale=softmax_scale,
            enable_gqa=q_.size(1) != k_.size(1),
        )
    return out.transpose(1, 2)


def flash_attn_varlen_func(q, k, v, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=None,
                           max_seqlen_k=None, **kwargs):
    """Packed-sequence attention: one independent attention per segment, concatenated.

    fla takes this branch whenever an `attention_mask` is present (padded batches), and it
    packs the batch to (total_tokens, heads, head_dim). Ignoring `cu_seqlens` here would run
    attention across sample boundaries -- which is silently wrong, not a crash.
    """
    kept = {key: val for key, val in kwargs.items() if key in _DROPOUT_KEYS + ("window_size",)}
    if cu_seqlens_q is None:
        return sdpa_attn_func(q, k, v, **kept)
    if q.dim() != 3:
        raise NotImplementedError(f"varlen expects a packed 3-D tensor, got {tuple(q.shape)}")
    q_offsets = cu_seqlens_q.tolist()
    k_offsets = (cu_seqlens_k if cu_seqlens_k is not None else cu_seqlens_q).tolist()
    if len(q_offsets) != len(k_offsets):
        raise NotImplementedError("cu_seqlens_q and cu_seqlens_k describe different segment counts")
    chunks = []
    for i in range(len(q_offsets) - 1):
        qi = q[q_offsets[i]:q_offsets[i + 1]].unsqueeze(0)
        ki = k[k_offsets[i]:k_offsets[i + 1]].unsqueeze(0)
        vi = v[k_offsets[i]:k_offsets[i + 1]].unsqueeze(0)
        chunks.append(sdpa_attn_func(qi, ki, vi, **kept).squeeze(0))
    return torch.cat(chunks, dim=0)


NOPE_SENTINEL = 1e9


class _NoRotary(torch.nn.Module):
    """Passthrough standing in for fla's RotaryEmbedding. Signature-compatible."""

    def forward(self, q, k, *args, **kwargs):
        return q, k


def _install_nope() -> None:
    """Make `rope_theta: null` in a config mean "no positional encoding"."""
    from fla.layers import attn as fla_attn

    attention = fla_attn.Attention
    if getattr(attention, "_sdpa_nope_patched", False):
        return

    original_init = attention.__init__
    signature = inspect.signature(original_init)
    param_names = list(signature.parameters)

    def patched_init(self, *args, **kwargs):
        bound = signature.bind_partial(self, *args, **kwargs)
        rope_theta = bound.arguments.get("rope_theta", signature.parameters["rope_theta"].default)
        wants_nope = rope_theta is None or (
            isinstance(rope_theta, (int, float)) and not isinstance(rope_theta, bool)
            and rope_theta >= NOPE_SENTINEL
        )
        if wants_nope:
            bound.arguments["rope_theta"] = 10000.0  # let fla build itself, then swap
            # Rebuild by KEYWORD, never positionally: Attention's signature ends with
            # `layer_idx`, so a compacted positional list silently shifts arguments into the
            # wrong slots (layer_idx stays None, and the model then dies inside validation
            # when the cache is indexed by it).
            extra = {k: v for k, v in bound.arguments.items() if k != "self"}
            assert not any(p.kind is inspect.Parameter.VAR_POSITIONAL
                           for p in signature.parameters.values()), "unexpected *args in Attention"
            original_init(self, **extra)
        else:
            original_init(self, *args, **kwargs)
        if wants_nope:
            self.rotary = _NoRotary()
            self.rope_theta = None

    attention.__init__ = patched_init
    attention._sdpa_nope_patched = True


def _translate_nope_spec(spec):
    """`rope_theta: null` -> NOPE_SENTINEL, recursively, without mutating the input."""
    if isinstance(spec, dict):
        out = dict(spec)
        if "rope_theta" in out and out["rope_theta"] is None:
            out["rope_theta"] = NOPE_SENTINEL
        return out
    if isinstance(spec, (list, tuple)):
        return [_translate_nope_spec(item) for item in spec]
    return spec


def _install_nope_config() -> None:
    """Let `rope_theta: null` through fla's config validator (it rejects it outright)."""
    from fla.models import configuration_utils as cu

    if getattr(cu, "_sdpa_nope_config_patched", False):
        return

    original = cu.parse_attention_config

    def patched_parse_attention_config(attn, **kwargs):
        return original(_translate_nope_spec(attn), **kwargs)

    cu.parse_attention_config = patched_parse_attention_config
    cu._sdpa_nope_config_patched = True


def install(nope: bool = True) -> bool:
    """Patch fla to use SDPA (and optionally NoPE). Safe to call more than once."""
    from fla.layers import attn as fla_attn

    if not getattr(fla_attn, "_sdpa_fallback_installed", False):
        fla_attn.flash_attn_func = sdpa_attn_func
        fla_attn.flash_attn_varlen_func = flash_attn_varlen_func
        fla_attn._sdpa_fallback_installed = True
    if nope:
        _install_nope_config()
        _install_nope()
    return True
