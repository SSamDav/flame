# -*- coding: utf-8 -*-
"""mLSTM mixer — xLSTM's matrix-memory cell (Beck et al., arXiv:2405.04517, §2).

Equations (per head h, scalar gates):

    i_t = exp(igate_t)                       input gate (per-head scalar)
    f_t = logsigmoid(fgate_t)                forget gate (per-head scalar)
    C_t = f_t * C_{t-1} + i_t * k_t v_t^T    matrix memory, (d_v x d_k)
    n_t = f_t * n_{t-1} + i_t                scalar normaliser
    o_t = C_t^T q_t / max(|n_t|, exp(-stab)) per-head layer norm -> out_proj

This is the *mLSTM cell alone*, not the xLSTM block: no sLSTM in the stack, no
residual inside the cell (the harness block already wraps the mixer).

There is no mLSTM layer in fla 0.6.2 (``rg -il mlstm`` over site-packages: nothing) and
``NX-AI/xlstm`` has no ``main`` branch, so this recurrence is written here in torch.  The
fast path (fla ``chunk_gla`` with an augmented value ``v_aug = cat([i*v, i], -1)``) is
documented in docs/layers/mlstm.md but NOT wired in: the kernel's fp32 accuracy is
~1.2e-3 relative (tf32 in ``tl.dot``), which is a different model, not a faster one.
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # fla's chunked GLA kernel, reused for the mLSTM through the augmented-value trick
    from fla.ops.gla import chunk_gla as _chunk_gla
    FLA_GLA_AVAILABLE = True
except Exception:  # pragma: no cover - fla is a hard dependency of the repo anyway
    _chunk_gla = None
    FLA_GLA_AVAILABLE = False


def mlstm_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    igate: torch.Tensor,
    fgate: torch.Tensor,
    init: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    mask: Optional[torch.Tensor] = None,
    stab: float = 10.0,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Sequential mLSTM recurrence.

    q, k, v: [B, T, H, Dh]; igate, fgate: [B, T, H] raw gate pre-activations;
    mask: optional [B, T] with 0 at padding (state frozen: i=0, f=1 there).
    Returns (y [B, T, H, Dh], (C [B, H, Dh, Dh], n [B, H])).
    """
    B, T, H, Dh = q.shape
    acc_dtype = torch.float32
    C = torch.zeros(B, H, Dh, Dh, device=q.device, dtype=acc_dtype)
    n = torch.zeros(B, H, device=q.device, dtype=acc_dtype)
    if init is not None:
        C = C + init[0].to(acc_dtype)
        n = n + init[1].to(acc_dtype)

    q, k, v = q.to(acc_dtype), k.to(acc_dtype), v.to(acc_dtype)
    outs = []
    for t in range(T):
        i_t = igate[:, t].to(acc_dtype).exp()
        f_t = torch.sigmoid(fgate[:, t].to(acc_dtype))
        if mask is not None:
            m = mask[:, t].to(acc_dtype).view(B, 1)
            i_t = i_t * m
            f_t = torch.where(m > 0, f_t, torch.ones_like(f_t))
        C = C * f_t.unsqueeze(-1).unsqueeze(-1) + i_t.unsqueeze(-1).unsqueeze(-1) * (
            v[:, t].unsqueeze(-1) * k[:, t].unsqueeze(-2)
        )
        n = n * f_t + i_t
        den = n.abs().clamp(min=math.exp(-stab)).unsqueeze(-1)
        o = torch.matmul(C, q[:, t].unsqueeze(-1)).squeeze(-1) / den
        outs.append(o)
    y = torch.stack(outs, dim=1) if T > 0 else q.new_zeros(B, 0, H, Dh)
    return y.to(q.dtype), (C, n)


def mlstm_chunk_gla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    igate: torch.Tensor,
    fgate: torch.Tensor,
    init: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    stab: float = 10.0,
):
    """mLSTM through ``fla.ops.gla.chunk_gla`` (two calls, scalar normaliser).

    GLA's recurrence is ``C_t = sum_{s<=t} exp(g_t - g_s) k_s v_s^T``, which is the mLSTM
    memory with the decay factored out, so the numerator is one call with the input gate
    folded into the value (``v * i``). The normaliser ``n_t = sum_s exp(g_t-g_s) i_s`` is a
    second, tiny call with ``q=k=v=1`` and ``k = i``: ``K=V=1``, so it costs nothing.

    ``g`` is the **per-position** log decay (``logsigmoid(fgate)``), not its cumsum: this fla
    version accumulates inside the kernel, and passing the cumsum gives a wrong answer
    (measured 17.1 abs error vs 2.0e-02 with the raw decay at T=12).

    Accuracy is ~1e-3 relative in fp32 (tf32 inside ``tl.dot``), not the 1e-6 of the
    sequential path: see docs/layers/mlstm.md. Training path, not a reference path.
    """
    if not FLA_GLA_AVAILABLE:
        raise RuntimeError("fla.ops.gla.chunk_gla unavailable")
    B, T, H, Dh = q.shape
    out_dtype = q.dtype
    qf, kf, vf = q.float(), k.float(), v.float()
    i_gate = igate.float().exp()
    log_decay = F.logsigmoid(fgate.float())
    g_k = log_decay.unsqueeze(-1).expand(B, T, H, Dh).contiguous()
    h0 = init[0].float().contiguous() if init is not None else None
    num, c_out = _chunk_gla(
        qf, kf, vf * i_gate.unsqueeze(-1), g_k,
        scale=1.0, initial_state=h0, output_final_state=True,
    )
    # normaliser: sum_{s<=t} exp(g_t-g_s) i_s, as a GLA with q=e0, k=i*e0, v=e0. The width-8
    # padding is required by Triton (`tl.dot` needs K >= 8); the trailing dims stay zero.
    pad = max(8, 1)
    e0 = torch.zeros(B, T, H, pad, device=q.device, dtype=torch.float32)
    e0[..., 0] = 1.0
    k_den = torch.zeros_like(e0)
    k_den[..., 0] = i_gate
    g_den = log_decay.unsqueeze(-1).expand(B, T, H, pad).contiguous()
    n0 = None
    if init is not None:
        n0 = torch.zeros(B, H, pad, pad, device=q.device, dtype=torch.float32)
        n0[..., 0, 0] = init[1].float()
    den_mat, n_out = _chunk_gla(
        e0, k_den, e0, g_den, scale=1.0, initial_state=n0, output_final_state=True,
    )
    den = den_mat[..., 0].abs().clamp(min=math.exp(-stab)).unsqueeze(-1)
    y = (num / den).to(out_dtype)
    final = None
    if c_out is not None and n_out is not None:
        final = (c_out.clone(), n_out[..., 0, 0].clone())
    return y, final


class MLSTMMixer(nn.Module):
    """Pre-norm mLSTM mixer with the same call contract as the other custom mixers."""

    def __init__(
        self,
        hidden_size: int = 2048,
        layer_idx: int = 0,
        num_heads: int = 4,
        mixer_hidden_size: Optional[int] = None,
        in_proj: str = "dense",
        recurrent_weight_init: str = "standard",
        forget_bias_init: str = "linspace",
        conv_kernel: int = 4,
        stab: float = 10.0,
        backend: str = "auto",
        norm: str = "layer",
        norm_eps: float = 1e-6,
        bias: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.layer_idx = layer_idx
        self.num_heads = num_heads
        self.dim = dim = mixer_hidden_size or hidden_size
        if dim % num_heads != 0:
            raise ValueError(f"mixer_hidden_size {dim} must be divisible by num_heads {num_heads}")
        self.head_dim = head_dim = dim // num_heads
        self.forget_bias_init = forget_bias_init
        self.conv_kernel = conv_kernel
        self.stab = stab
        self.backend = backend

        self.qkv_proj = nn.Linear(hidden_size, 3 * dim, bias=bias)
        self.o_proj = nn.Linear(dim, hidden_size, bias=bias)
        if conv_kernel and conv_kernel > 1:
            self.qkv_conv = nn.Conv1d(3 * dim, 3 * dim, conv_kernel, groups=3 * dim, bias=bias)
        else:
            self.qkv_conv = None
        # gate pre-activations: per-head scalars, so 2*num_heads outputs
        self.gate_proj = nn.Linear(hidden_size, 2 * num_heads, bias=False)
        # bare Parameter: the repo's _init_weights() zeroes every nn.Linear bias, and the
        # forget gate needs bias_linspace(3 -> 6) to start near "remember".
        self.gate_bias = nn.Parameter(torch.zeros(2, num_heads))
        self.out_norm = nn.LayerNorm(head_dim, eps=norm_eps)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """xLSTM-style init; also called by the repo's ``_init_weights``."""
        with torch.no_grad():
            nn.init.normal_(self.gate_bias, mean=0.0, std=0.1)
            if self.forget_bias_init == "linspace":
                self.gate_bias[1] = torch.linspace(3.0, 6.0, self.num_heads)
            elif self.forget_bias_init == "zeros":
                self.gate_bias[1].zero_()
            else:
                raise ValueError(f"unknown forget_bias_init {self.forget_bias_init!r}")

    def _get_layer_past(self, past_key_values):
        if past_key_values is None or len(past_key_values) == 0:
            return None
        try:
            return past_key_values[self.layer_idx]
        except (KeyError, IndexError, TypeError):
            return None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        B, T, _ = hidden_states.shape
        x = hidden_states
        qkv = self.qkv_proj(x)
        if self.qkv_conv is not None:
            y = qkv.transpose(1, 2)
            y = F.pad(y, (self.conv_kernel - 1, 0))  # causal
            y = self.qkv_conv(y)
            y = y[..., :T]
            qkv = y.transpose(1, 2)
        q, k, v = qkv.split(self.dim, dim=-1)
        q = q.view(B, T, self.num_heads, self.head_dim)
        k = k.view(B, T, self.num_heads, self.head_dim)
        v = v.view(B, T, self.num_heads, self.head_dim)

        gates = self.gate_proj(x).view(B, T, 2, self.num_heads) + self.gate_bias
        igate, fgate = gates[..., 0, :], gates[..., 1, :]

        layer_past = self._get_layer_past(past_key_values)
        init = None
        if layer_past is not None:
            init = tuple(s.to(device=x.device, dtype=torch.float32) for s in layer_past)

        mask = attention_mask if (attention_mask is not None and attention_mask.dim() == 2) else None
        use_kernel = (
            self.backend in ("auto", "chunk_gla")
            and FLA_GLA_AVAILABLE
            and x.is_cuda
            and mask is None
            and T > 0
        )
        if use_kernel:
            y, final = mlstm_chunk_gla(q, k, v, igate, fgate, init=init, stab=self.stab)
        else:
            y, final = mlstm_recurrence(q, k, v, igate, fgate, init=init, mask=mask, stab=self.stab)

        # chunk_gla returns fp32 regardless of the input dtype, but the eval/convert path
        # casts the module to bf16; align before the per-head norm (no-op during training)
        if y.dtype != self.out_norm.weight.dtype:
            y = y.to(self.out_norm.weight.dtype)
        y = self.out_norm(y).reshape(B, T, self.dim)
        y = self.o_proj(y)
        attentions = None if not output_attentions else ()
        present = (final[0], final[1]) if use_cache else None
        return y, attentions, present
