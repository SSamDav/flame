# -*- coding: utf-8 -*-
"""sLSTM mixer: the sLSTM of xLSTM (Beck et al., arXiv:2405.04517) on top of
``fla.ops.slstm`` (fla 0.6.2, Triton kernel ``fused_recurrent_slstm``).

The recurrence the kernel owns (read from ``fla/ops/slstm/fused_recurrent.py``)::

    ri = xi + Wi h,  rf = xf + Wf h,  rz = xz + Wz h,  ro = xo + Wo h
    logf  = logsigmoid(rf)
    m_new = max(ri, logf + m)
    i     = exp(ri - m_new)            # exponential input gate
    f     = exp(logf + m - m_new)      # sigmoid forget gate, stabilised by m
    c     = f * c + i * tanh(rz)
    n     = f * n + i
    h     = sigmoid(ro) * c / n

so it consumes **gate pre-activations** ``[B, T, 4, H, D]`` ordered (i, f, z, o),
with a per-head recurrent weight ``[H, 4, D, D]`` (block-diagonal memory mixing,
dense inside a head). The kernel applies every activation itself; biases, input
projection, normalisation and output projection live here.

Reference vs. compute
---------------------
``naive_recurrent_slstm`` is imported from ``fla.ops.slstm`` and is *the* correctness
reference used by the tests. A local copy (``_local_naive_recurrent_slstm``) exists
only as a fallback for when the fla import fails, so that the package still imports.

Padding
-------
Neither the Triton kernel nor anything else in fla takes an ``attention_mask``: the
only varlen contract is ``cu_seqlens`` (packed, ``B == 1``). A padded ``[B, T]`` batch
therefore **cannot** go through the fused kernel. ``SLSTMMixer.forward`` detects zeros
in ``attention_mask`` and switches to the naive path: the valid tokens are packed,
run through ``fla.ops.slstm.naive_recurrent_slstm`` with ``cu_seqlens`` (state resets
at every sequence boundary) and scattered back, with zeros on padding. That is exact
per sample and slow by construction; it is a fallback, not a fast path.
"""
from __future__ import annotations

import math
import warnings
from typing import Optional, Tuple

import torch
import torch.nn as nn

NUM_GATES = 4
GATE_NAMES = ("i", "f", "z", "o")
StateTuple = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

# --------------------------------------------------------------------------- fla
# The fla implementations are the reference and the compute. Import them at module
# level so that `custom_models.slstm` never silently re-implements the recurrence.
try:  # pragma: no cover - import-time capability probe
    from fla.ops.slstm import fused_recurrent_slstm as _fla_fused_slstm
    from fla.ops.slstm import naive_recurrent_slstm as _fla_naive_slstm
    FLA_SLSTM_AVAILABLE = True
    FLA_SLSTM_IMPORT_ERROR: Optional[BaseException] = None
except Exception as _exc:  # pragma: no cover - only on a broken/missing fla
    _fla_fused_slstm = None
    _fla_naive_slstm = None
    FLA_SLSTM_AVAILABLE = False
    FLA_SLSTM_IMPORT_ERROR = _exc

SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


# ------------------------------------------------------------------ fallback ref
def _local_naive_recurrent_slstm(
    x: torch.Tensor,
    recurrent_weight: torch.Tensor,
    initial_state: Optional[StateTuple] = None,
    output_final_state: bool = False,
) -> Tuple[torch.Tensor, Optional[StateTuple]]:
    """Dense token-by-token sLSTM in fp32 -- a *fallback copy* of fla's reference.

    Only used when ``fla.ops.slstm`` cannot be imported. Same layout and contract as
    the kernel; see the module docstring for the math.
    """
    B, T, _, H, D = x.shape
    if initial_state is None:
        h, c, n, m = (x.new_zeros(B, H, D, dtype=torch.float) for _ in range(4))
    else:
        h, c, n, m = (s.float() for s in initial_state)
    rw = recurrent_weight.float()
    ys = []
    for t in range(T):
        ri, rf, rz, ro = (x[:, t].float() + torch.einsum('bhk,hgkj->bghj', h, rw)).unbind(1)
        logf = torch.nn.functional.logsigmoid(rf)
        m_new = torch.maximum(ri, logf + m)
        i, f = torch.exp(ri - m_new), torch.exp(logf + m - m_new)
        c = f * c + i * torch.tanh(rz)
        n = f * n + i
        m = m_new
        h = torch.sigmoid(ro) * c / n
        ys.append(h)
    y = torch.stack(ys, 1).to(x.dtype) if ys else x.new_empty(B, 0, H, D)
    return y, ((h, c, n, m) if output_final_state else None)


def naive_recurrent_slstm(
    x: torch.Tensor,
    recurrent_weight: torch.Tensor,
    initial_state: Optional[StateTuple] = None,
    output_final_state: bool = False,
    cu_seqlens: Optional[torch.LongTensor] = None,
) -> Tuple[torch.Tensor, Optional[StateTuple]]:
    """``fla.ops.slstm.naive_recurrent_slstm``, with the local copy as a last resort."""
    if _fla_naive_slstm is not None:
        return _fla_naive_slstm(
            x,
            recurrent_weight,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
        )
    if cu_seqlens is not None:
        raise RuntimeError(
            "packed (cu_seqlens) recurrence needs fla.ops.slstm.naive_recurrent_slstm; "
            f"the fla import failed: {FLA_SLSTM_IMPORT_ERROR!r}"
        )
    return _local_naive_recurrent_slstm(
        x, recurrent_weight, initial_state=initial_state, output_final_state=output_final_state
    )


# ------------------------------------------------------------------- ablation loop
_ABLATIONS = ("none", "convex_gate", "no_normaliser", "const_normaliser")


def slstm_torch_recurrence(
    x: torch.Tensor,
    recurrent_weight: torch.Tensor,
    initial_state: Optional[StateTuple] = None,
    output_final_state: bool = False,
    ablation: str = "none",
) -> Tuple[torch.Tensor, Optional[StateTuple]]:
    """Same recurrence as the fla kernel, in plain torch, with two switches.

    Written for the mechanism ablation (docs/layers/slstm.md): which part of the sLSTM
    is what makes it solve modular-addition, the exponential input gate or the
    normalised state. ``ablation="none"`` must reproduce ``naive_recurrent_slstm``
    exactly -- ``tests/test_slstm_ablation.py`` is the check.

    ================ =====================================================
    ablation         change, everything else held fixed
    ================ =====================================================
    none             i = exp(ri - m'), f = exp(logf + m - m'), h = o * c / n
    convex_gate      i = sigmoid(ri), f = sigmoid(rf): the minGRU/GRU gate
                     family, state still normalised by n (m becomes unused)
    no_normaliser    exp gate kept, h = o * c, i.e. the state is unnormalised
    const_normaliser exp gate kept, h = o * c / mean(n so far), the mean detached.
                     Scale control for no_normaliser: the magnitude of h stays
                     bounded like the real arm, but the divisor no longer carries
                     the state, so expressivity and conditioning stop being
                     confounded. Partially normalising SSMs also keep the gates
                     bounded-seeming; see docs/layers/slstm.md.
    ================ =====================================================
    """
    if ablation not in _ABLATIONS:
        raise ValueError(f"ablation must be one of {_ABLATIONS}, got {ablation!r}")
    b, t, _, h, d = x.shape
    odtype = x.dtype  # keep the caller's dtype: the eval path casts modules to bf16
    x = x.float()
    w = recurrent_weight.float()
    if initial_state is None:
        hh, c, n, m = (torch.zeros(b, h, d, dtype=torch.float32, device=x.device) for _ in range(4))
    else:
        hh, c, n, m = (s.float() for s in initial_state)
    ys = []
    n_run, n_cnt = None, 0
    for k in range(t):
        ri, rf, rz, ro = (x[:, k] + torch.einsum("bhk,hgkj->bghj", hh, w)).unbind(1)
        logf = nn.functional.logsigmoid(rf)
        m_new = torch.maximum(ri, logf + m)
        if ablation == "convex_gate":
            i, f = torch.sigmoid(ri), torch.sigmoid(rf)
        else:
            i, f = torch.exp(ri - m_new), torch.exp(logf + m - m_new)
        c = f * c + i * torch.tanh(rz)
        n = f * n + i
        m = m_new
        if ablation == "no_normaliser":
            hh = torch.sigmoid(ro) * c
        elif ablation == "const_normaliser":
            # scale control: divide by the running mean of n, detached. Same magnitude
            # as the real arm asymptotically, no state-dependent ratio, no gradient
            # through the divisor.
            n_cnt += 1
            n_det = n.detach()
            n_run = n_det if n_run is None else n_run + (n_det - n_run) / n_cnt
            hh = torch.sigmoid(ro) * c / n_run.clamp(min=1e-6)
        else:
            hh = torch.sigmoid(ro) * c / n
        ys.append(hh)
    y = torch.stack(ys, 1).to(odtype) if ys else x.new_empty(b, 0, h, d, dtype=odtype)
    final = (hh, c, n, m) if output_final_state else None
    return y, final


# ------------------------------------------------------------------- dispatchers
def _as_supported_dtype(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype in SUPPORTED_DTYPES else t.float()


def fused_recurrent_slstm(
    x: torch.Tensor,
    recurrent_weight: torch.Tensor,
    initial_state: Optional[StateTuple] = None,
    output_final_state: bool = False,
) -> Tuple[torch.Tensor, Optional[StateTuple]]:
    """Triton kernel wrapper. CUDA only, no mask/varlen support."""
    if _fla_fused_slstm is None:
        raise RuntimeError(
            "fla.ops.slstm.fused_recurrent_slstm is unavailable "
            f"({FLA_SLSTM_IMPORT_ERROR!r}); use backend='naive'."
        )
    if not x.is_cuda:
        raise RuntimeError("the fused sLSTM kernel is Triton/CUDA only; use backend='naive' on CPU")
    init = None
    if initial_state is not None:
        init = tuple(s.contiguous().to(dtype=x.dtype, device=x.device) for s in initial_state)
    return _fla_fused_slstm(
        _as_supported_dtype(x).contiguous(),
        _as_supported_dtype(recurrent_weight).contiguous(),
        initial_state=init,
        output_final_state=output_final_state,
    )


def slstm_recurrence(
    x: torch.Tensor,
    recurrent_weight: torch.Tensor,
    initial_state: Optional[StateTuple] = None,
    output_final_state: bool = False,
    backend: str = "auto",
) -> Tuple[torch.Tensor, Optional[StateTuple]]:
    """Dispatch the dense (unpadded) recurrence to the Triton kernel or the reference."""
    if backend == "auto":
        backend = "fused" if (x.is_cuda and _fla_fused_slstm is not None) else "naive"
    if backend == "fused":
        return fused_recurrent_slstm(x, recurrent_weight, initial_state, output_final_state)
    if backend == "naive":
        return naive_recurrent_slstm(x, recurrent_weight, initial_state, output_final_state)
    raise ValueError(f"unknown backend {backend!r}; expected 'auto', 'fused' or 'naive'")


def _varlen_naive_slstm(
    x: torch.Tensor,
    recurrent_weight: torch.Tensor,
    attention_mask: torch.Tensor,
    initial_state: Optional[StateTuple] = None,
) -> Tuple[torch.Tensor, Optional[StateTuple]]:
    """Padded ``[B, T, 4, H, D]`` -> packed naive recurrence -> scattered back.

    The only varlen contract fla offers is ``cu_seqlens``, so a padded batch is packed
    (state resets at each sample start, left *or* right padding), run through the naive
    reference, and scattered into a zero-filled output. Padding positions are zero.
    """
    B, T = x.shape[0], x.shape[1]
    valid = attention_mask.to(device=x.device).bool()
    lengths = valid.sum(dim=1).to(torch.long)
    cu_seqlens = torch.zeros(B + 1, dtype=torch.long, device=x.device)
    cu_seqlens[1:] = torch.cumsum(lengths, dim=0)

    packed = x[valid].unsqueeze(0)  # [1, N, 4, H, D]
    # fla indexes the initial state per *sequence*, in order, so it needs no packing.
    y_packed, final = naive_recurrent_slstm(
        packed,
        recurrent_weight,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )
    out = x.new_zeros((B, T) + y_packed.shape[2:])  # [B, T, H, D], zeros on padding
    if packed.shape[1] > 0:
        out[valid] = y_packed[0].to(x.dtype)
    return out, final


def _masked_naive_slstm_local(
    x: torch.Tensor,
    recurrent_weight: torch.Tensor,
    attention_mask: torch.Tensor,
    initial_state: Optional[StateTuple] = None,
) -> Tuple[torch.Tensor, StateTuple]:
    """Local masked recurrence, used only if fla (and therefore ``cu_seqlens``) is gone.

    Identical results at valid positions to ``_varlen_naive_slstm``: the state is frozen
    (not reset to zero) on padding, which is what a packed run does by construction.
    """
    B, T, _, H, D = x.shape
    if initial_state is None:
        h, c, n, m = (x.new_zeros(B, H, D, dtype=torch.float) for _ in range(4))
    else:
        h, c, n, m = (s.float() for s in initial_state)
    rw = recurrent_weight.float()
    ys = []
    for t in range(T):
        ri, rf, rz, ro = (x[:, t].float() + torch.einsum('bhk,hgkj->bghj', h, rw)).unbind(1)
        logf = torch.nn.functional.logsigmoid(rf)
        m_new = torch.maximum(ri, logf + m)
        i, f = torch.exp(ri - m_new), torch.exp(logf + m - m_new)
        c_new = f * c + i * torch.tanh(rz)
        n_new = f * n + i
        h_new = torch.sigmoid(ro) * c_new / n_new
        keep = attention_mask[:, t].to(torch.float).view(B, 1, 1)
        c, n, m, h = (
            keep * new + (1 - keep) * old
            for new, old in ((c_new, c), (n_new, n), (m_new, m), (h_new, h))
        )
        ys.append(h)
    y = torch.stack(ys, 1).to(x.dtype) if ys else x.new_empty(B, 0, H, D)
    return y, (h, c, n, m)


def masked_recurrent_slstm(
    x: torch.Tensor,
    recurrent_weight: torch.Tensor,
    attention_mask: torch.Tensor,
    initial_state: Optional[StateTuple] = None,
) -> Tuple[torch.Tensor, Optional[StateTuple]]:
    """Naive recurrence for a padded batch (the fused kernel has no mask support)."""
    if _fla_naive_slstm is not None:
        return _varlen_naive_slstm(x, recurrent_weight, attention_mask, initial_state)
    return _masked_naive_slstm_local(x, recurrent_weight, attention_mask, initial_state)


# ------------------------------------------------------------------------ mixer
class SLSTMMixer(nn.Module):
    """Drop-in replacement for ``LSTMMixer`` in the repo's attention slot.

    Call contract (same as ``custom_models/lstm/lstm_layer.py``)::

        y, attentions, present = mixer(hidden_states=..., attention_mask=...,
                                       past_key_values=..., output_attentions=...,
                                       use_cache=..., **kwargs)

    ``y`` is ``[B, T, d]``, ``attentions`` is ``None`` (or ``()`` if requested), and
    ``present`` is the ``(h, c, n, m)`` final state, each ``[B, H, D]`` fp32, when
    ``use_cache``.

    Parameters
    ----------
    in_proj:
        ``"dense"`` (default): ``Linear(d, 4d)``, so a gate sees the whole hidden state.
        ``"headwise"``: the paper's block-diagonal projection, one ``[D, D]`` block per
        gate and head (``4 * H * D * D`` params). Both are knobs for the param budget.
    norm:
        ``"layer"`` (default): ``LayerNorm(d)`` per token, as in the xLSTM reference
        ``sLSTMLayer.out_norm``. ``"group"``: ``GroupNorm(H, d)``, i.e. per head slice.
        ``"none"``: no output norm.
    """

    def __init__(
        self,
        hidden_size: int,
        layer_idx: int,
        num_heads: int = 4,
        in_proj: str = "dense",
        recurrent_weight_init: str = "standard",
        forget_bias_init: str = "linspace",
        norm: str = "layer",
        norm_eps: float = 1e-6,
        backend: str = "auto",
        bias: bool = True,
        ablation: str = "none",
    ):
        super().__init__()
        if num_heads < 1 or hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size={hidden_size} must be divisible by num_heads={num_heads}")
        if in_proj not in ("dense", "headwise"):
            raise ValueError(f"in_proj must be 'dense' or 'headwise', got {in_proj!r}")
        if norm not in ("layer", "group", "none"):
            raise ValueError(f"norm must be 'layer', 'group' or 'none', got {norm!r}")
        if backend not in ("auto", "fused", "naive"):
            raise ValueError(f"backend must be 'auto', 'fused' or 'naive', got {backend!r}")

        self.hidden_size = hidden_size
        self.layer_idx = layer_idx
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.in_proj_kind = in_proj
        self.recurrent_weight_init = recurrent_weight_init
        self.forget_bias_init = forget_bias_init
        self.norm_kind = norm
        self.norm_eps = norm_eps
        self.backend = backend
        self.has_bias = bias
        self.ablation = ablation

        if in_proj == "dense":
            self.in_proj = nn.Linear(hidden_size, NUM_GATES * hidden_size, bias=False)
            self.in_proj_headwise = None
        else:
            self.in_proj = None
            self.in_proj_headwise = nn.Parameter(
                torch.empty(NUM_GATES, num_heads, self.head_dim, self.head_dim)
            )

        # The forget-gate bias must be an explicit Parameter, never an nn.Linear bias:
        # the repo's PreTrainedModel._init_weights() zeroes every nn.Linear bias after
        # construction, which would silently kill the 3 -> 6 forget-gate init.
        self.gate_bias = nn.Parameter(torch.zeros(NUM_GATES, num_heads, self.head_dim))
        self.recurrent_weight = nn.Parameter(
            torch.empty(num_heads, NUM_GATES, self.head_dim, self.head_dim)
        )

        if norm == "layer":
            self.out_norm = nn.LayerNorm(hidden_size, eps=norm_eps)
        elif norm == "group":
            self.out_norm = nn.GroupNorm(num_heads, hidden_size, eps=norm_eps)
        else:
            self.out_norm = None
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.reset_parameters()

    # ------------------------------------------------------------------- init
    @torch.no_grad()
    def reset_parameters(self) -> None:
        """xLSTM-style init. Called by the repo's ``_init_weights`` (it has this hook)."""
        bound = 1.0 / math.sqrt(self.hidden_size)
        if self.in_proj is not None:
            nn.init.uniform_(self.in_proj.weight, -bound, bound)
        else:
            nn.init.uniform_(self.in_proj_headwise, -bound, bound)
        if self.recurrent_weight_init == "zeros":
            self.recurrent_weight.zero_()
        elif self.recurrent_weight_init == "standard":
            # NX-AI/xlstm sLSTMCell.reset_parameters
            nn.init.uniform_(self.recurrent_weight, -bound, bound)
        else:
            raise ValueError(f"unknown recurrent_weight_init {self.recurrent_weight_init!r}")

        self.gate_bias.zero_()
        if self.forget_bias_init == "linspace":
            # xlstm bias_linspace_init_(start=3.0, end=6.0): a per-head_dim ramp on the
            # forget gate, identical in every layer (the reference has no layer ramp).
            ramp = torch.linspace(3.0, 6.0, self.head_dim, device=self.gate_bias.device,
                                  dtype=self.gate_bias.dtype)
            self.gate_bias[1] = ramp.view(1, -1).expand(self.num_heads, self.head_dim)
        elif self.forget_bias_init == "zeros":
            pass
        else:
            raise ValueError(f"unknown forget_bias_init {self.forget_bias_init!r}")
        if not self.has_bias:
            self.gate_bias.zero_()

        if isinstance(self.out_norm, (nn.LayerNorm, nn.GroupNorm)):
            nn.init.ones_(self.out_norm.weight)
            nn.init.zeros_(self.out_norm.bias)
        nn.init.zeros_(self.o_proj.weight)

    # ---------------------------------------------------------------- helpers
    def _project(self, x: torch.Tensor) -> torch.Tensor:
        """``[B, T, d]`` -> gate pre-activations ``[B, T, 4, H, D]`` (the kernel's layout)."""
        B, T, _ = x.shape
        if self.in_proj is not None:
            g = self.in_proj(x)
        else:
            xh = x.view(B, T, self.num_heads, self.head_dim)
            g = torch.einsum('bthd,ghde->btghe', xh, self.in_proj_headwise)
        g = g.view(B, T, NUM_GATES, self.num_heads, self.head_dim)
        if self.has_bias:
            g = g + self.gate_bias.to(g.dtype).view(1, 1, NUM_GATES, self.num_heads, self.head_dim)
        return g

    def _get_layer_past(self, past_key_values) -> Optional[StateTuple]:
        if past_key_values is None or not isinstance(past_key_values, (list, tuple)):
            return None
        if self.layer_idx >= len(past_key_values):
            return None
        layer_past = past_key_values[self.layer_idx]
        if isinstance(layer_past, (list, tuple)) and len(layer_past) == 4 and torch.is_tensor(layer_past[0]):
            return tuple(layer_past)
        return None

    def _post(self, y: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        y = y.reshape(batch_size, seq_len, self.hidden_size)
        if isinstance(self.out_norm, nn.LayerNorm):
            y = self.out_norm(y)  # normalises the last dim = hidden_size, per token
        elif isinstance(self.out_norm, nn.GroupNorm):
            y = self.out_norm(y.transpose(1, 2)).transpose(1, 2)
        return self.o_proj(y)

    # ---------------------------------------------------------------- forward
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
        gates = self._project(hidden_states)

        layer_past = self._get_layer_past(past_key_values)
        init = None
        if layer_past is not None:
            init = tuple(s.to(device=gates.device, dtype=gates.dtype) for s in layer_past)

        # Only a 2-D [B, T] mask is meaningful here; a 4-D attention mask carries no
        # extra information for a recurrence and is ignored.
        mask = attention_mask if (attention_mask is not None and attention_mask.dim() == 2) else None
        padded = mask is not None and bool((mask == 0).any())

        if self.ablation != "none":
            # Ablation arm: the fla kernel has the real activations welded in, so the
            # switched term has to run in plain torch (sequential, slow -- it is the
            # ablation, not a candidate layer). Padding needs the packed path and is
            # therefore not supported here.
            if padded:
                raise RuntimeError("slstm_ablation != 'none' does not support a padded batch")
            y, final = slstm_torch_recurrence(
                gates, self.recurrent_weight, init, output_final_state=True, ablation=self.ablation
            )
        elif padded:
            # No mask support anywhere in fla: pack and run the naive reference.
            y, final = masked_recurrent_slstm(gates, self.recurrent_weight, mask, init)
        else:
            y, final = slstm_recurrence(
                gates, self.recurrent_weight, init, output_final_state=True, backend=self.backend
            )

        outputs = self._post(y, B, T)
        attentions = None if not output_attentions else ()
        present = final if use_cache else None
        return outputs, attentions, present
