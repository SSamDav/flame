# -*- coding: utf-8 -*-

"""Smeared keys for the hybrid stack's attention layer (Flywheel node 6011f159).

Hypothesis. In the two-block NoPE architecture ``[attention + SwiGLU] -> bare LSTM``,
letting each attention head see the preceding token's key recovers multi-recall, which the
reversed order loses categorically (nodes 70b6723c and 8dec2cd0), while preserving counting.

The single change is an induction-head style smear on K, applied per head:

    K'_t = g_h * K_t + (1 - g_h) * K_{t-1},      g_h = sigmoid(a_h)

with one learned scalar ``a_h`` per KV head, initialised to zero so ``g_h`` starts at 0.5,
and ``K'_t = K_t`` at the first valid token of every independent sequence. Q and V stay
current-token projections.

Why the smear runs where it does. fla's cache stores whatever ``k`` it is handed, so the
smear is applied *after* the cache has been reconstructed rather than before it: the cache
keeps the raw projected keys and the smear stays a pure function of the raw sequence. That
makes a full-prefix forward and an incremental decode agree by construction. Smearing before
the cache would store smeared keys, and a decode step would then mix against the previous
*smeared* key, turning the recurrence into an EMA -- a different mechanism than the one the
node specifies.

The forward below is ``fla.layers.attn.Attention.forward`` with the smear inserted; nothing
else about the layer changes. Residual paths, the SwiGLU, the LSTM and the vocabulary readout
are untouched.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange

# The attention entry points are read off the module at call time, never imported by name:
# `flash_attn_varlen_func` does not exist on fla.layers.attn until the SDPA shim injects it,
# and this module is imported before the shim runs.
from fla.layers import attn as _fla_attn
from fla.layers.utils import get_layer_cache, pad_input, unpad_input
from fla.ops.utils.index import prepare_lens_from_mask


def smear_keys(k: torch.Tensor, gate: torch.Tensor,
               attention_mask: torch.Tensor | None = None,
               cu_seqlens: torch.Tensor | None = None) -> torch.Tensor:
    """``K'_t = g * K_t + (1 - g) * K_{t-1}``, per head, reset at sequence boundaries.

    ``k`` is the raw projected key as ``[batch, seq, kv_heads, head_dim]``; ``gate`` is the
    per-head logit. Positions that open an independent sequence (the first valid token of a
    row, or of a packed segment) keep their own key unsmeared.
    """
    if k.shape[1] < 2:
        return k

    batch, seq = k.shape[0], k.shape[1]
    prev = torch.cat([k[:, :1], k[:, :-1]], dim=1)

    # True where the position may mix in its predecessor.
    keep = torch.ones((batch, seq), dtype=torch.bool, device=k.device)
    keep[:, 0] = False
    if attention_mask is not None:
        valid = attention_mask.bool()
        keep &= valid & torch.cat(
            [torch.zeros_like(valid[:, :1]), valid[:, :-1]], dim=1)
    if cu_seqlens is not None:
        # fla passes cumulative offsets ending at batch * seq, so the closing value is not a
        # segment start and must not be used as an index.
        total = batch * seq
        starts = cu_seqlens[1:].long()
        starts = starts[starts < total]
        flat = torch.ones(total, dtype=torch.bool, device=k.device)
        flat[starts] = False
        keep &= flat.view(batch, seq)

    g = torch.sigmoid(gate).view(1, 1, -1, 1).to(k.dtype)
    mixed = g * k + (1.0 - g) * prev
    return torch.where(keep[:, :, None, None], mixed, k)


def _smeared_forward(self, hidden_states, attention_mask=None, past_key_values=None,
                     output_attentions=False, use_cache=False, **kwargs):
    if attention_mask is not None:
        assert len(attention_mask.shape) == 2, (
            "Expected attention_mask as a 0-1 matrix with shape [batch_size, seq_len] "
            "for padding purposes (0 indicating padding). "
            "Arbitrary attention masks of shape [batch_size, seq_len, seq_len] are not allowed."
        )

    batch_size, q_len, _ = hidden_states.size()

    q = rearrange(self.q_proj(hidden_states), '... (h d) -> ... h d', d=self.head_dim)
    k = rearrange(self.k_proj(hidden_states), '... (h d) -> ... h d', d=self.head_dim)
    v = rearrange(self.v_proj(hidden_states), '... (h d) -> ... h d', d=self.head_dim)

    if self.qk_norm:
        q, k = self.q_norm(q), self.k_norm(k)

    cu_seqlens = kwargs.get('cu_seqlens')

    seqlen_offset, max_seqlen = 0, q_len
    if past_key_values is not None:
        seqlen_offset = past_key_values.get_seq_length(self.layer_idx)
        max_seqlen = q.shape[1] + seqlen_offset
        if cu_seqlens is None and attention_mask is not None:
            seqlen_offset = seqlen_offset + prepare_lens_from_mask(attention_mask) - attention_mask.shape[-1]

    if self.max_position_embeddings is not None:
        max_seqlen = max(max_seqlen, self.max_position_embeddings)
    q, k = self.rotary(q, k, seqlen_offset=seqlen_offset, max_seqlen=max_seqlen, cu_seqlens=cu_seqlens)

    if past_key_values is not None:
        cache_has_content = past_key_values.get_seq_length(self.layer_idx) > 0
        assert cu_seqlens is None or not cache_has_content, \
            "cu_seqlens should not be provided when past_key_values has content"
        attn_state = (k.flatten(-2, -1), v.flatten(-2, -1))
        last_state = get_layer_cache(self, past_key_values) if cache_has_content else None
        cached_attn_state = last_state.get('attn_state') if last_state is not None else None
        if cu_seqlens is None and attention_mask is not None and q_len > 1 and cached_attn_state is not None:
            raise NotImplementedError("We only support either q_len == k_len (prefilling) or q_len == 1 (decoding)")
        k_cached, v_cached = past_key_values.update(
            attn_state=attn_state,
            layer_idx=self.layer_idx,
            offset=q_len,
            cache_kwargs=dict(window_size=self.window_size),
        )['attn_state']
        if self.window_size is not None and q_len > 1 and attention_mask is None and cached_attn_state is not None:
            k_cached, v_cached = cached_attn_state
            k = torch.cat([rearrange(k_cached, '... (h d) -> ... h d', d=self.head_dim), k], dim=1)
            v = torch.cat([rearrange(v_cached, '... (h d) -> ... h d', d=self.head_dim), v], dim=1)
            k = k[:, -(self.window_size + q_len - 1):]
            v = v[:, -(self.window_size + q_len - 1):]
        elif cached_attn_state is not None:
            k = rearrange(k_cached, '... (h d) -> ... h d', d=self.head_dim)
            v = rearrange(v_cached, '... (h d) -> ... h d', d=self.head_dim)

    # ---- the only difference from fla's forward: smear the raw keys, in place of nothing
    if cu_seqlens is None and attention_mask is not None:
        k = smear_keys(k, self.key_smear_logit, attention_mask=attention_mask[:, -k.shape[1]:])
    else:
        k = smear_keys(k, self.key_smear_logit, cu_seqlens=cu_seqlens)
    # ------------------------------------------------------------------------------------

    if cu_seqlens is None and attention_mask is not None:
        attention_mask = attention_mask[:, -k.shape[1]:]
        q, (k, v), indices_q, cu_seqlens, max_seq_lens = unpad_input(q, (k, v), attention_mask, q_len)
        cu_seqlens_q, cu_seqlens_k = cu_seqlens
        max_seqlen_q, max_seqlen_k = max_seq_lens
        o = _fla_attn.flash_attn_varlen_func(
            q, k, v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            causal=True,
            window_size=(-1, -1) if self.window_size is None else (self.window_size-1, 0),
        )
        o = pad_input(o, indices_q, batch_size, q_len)
    elif cu_seqlens is not None:
        o = _fla_attn.flash_attn_varlen_func(
            rearrange(q, 'b l ... -> (b l) ...').contiguous(),
            rearrange(k, 'b l ... -> (b l) ...').contiguous(),
            rearrange(v, 'b l ... -> (b l) ...').contiguous(),
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            causal=True,
            window_size=(-1, -1) if self.window_size is None else (self.window_size-1, 0),
        )
        o = rearrange(o, '(b l) h d -> b l h d', b=batch_size, l=q_len)
    else:
        o = _fla_attn.flash_attn_func(
            q, k, v,
            causal=True,
            window_size=(-1, -1) if self.window_size is None else (self.window_size-1, 0),
        )
    o = o.reshape(batch_size, q_len, -1)
    o = self.o_proj(o)

    return o, None, past_key_values


def install_smeared_keys(attn: nn.Module) -> nn.Module:
    """Give an already-built fla ``Attention`` the per-head smear and its own forward.

    Adds ``num_kv_heads`` trainable scalars (one per head), so the parameter count moves by
    the head count -- 2 for the two-head attention of the 2-layer hybrid.
    """
    if getattr(attn, "_smeared_keys_installed", False):
        return attn
    attn.key_smear_logit = nn.Parameter(torch.zeros(attn.num_kv_heads))
    attn.forward = _smeared_forward.__get__(attn, type(attn))
    attn._smeared_keys_installed = True
    return attn
