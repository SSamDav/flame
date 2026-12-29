# -*- coding: utf-8 -*-
"""minGRU mixer.

Reference: Feng, Tung, Ahmed, Bengio, Hajimirsadeghi, "Were RNNs All We Needed?",
arXiv:2410.01201v3 (v1 2024-10-02, v3 2024-11-28), Sec. 3.1.3 + Appendix B.
Parallelisation follows Heinsen, arXiv:2311.06281 (v1 2023-10-27, "Parallelization of
an ubiquitous sequential computation"; retitled v4) via torch.logcumsumexp, i.e. the
paper's Listing 5.

Two variants, same parameter set:
  "log"     -- the paper's log-space form. z = sigmoid(k), h = (1-z) h_prev + z g(h~)
               with g(x) = x + 0.5 (x >= 0) else sigmoid(x). Scanned in log space with
               logcumsumexp. Note the consequence: h >= 0 for every component, for all t
               (convex combination of non-negative values) -- documented, not a bug.
  "vanilla" -- signed control: h = a h_prev + b with a = 1-z, b = z h~, associative
               scan by Hillis-Steele doubling (logcumsumexp cannot carry signed values).
               Needed because log-space's non-negative state is the wrong profile for
               signed state tracking (modular-addition / flip-flop); without this arm a
               bad minGRU score there would be a design artefact, not evidence.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_TINY = 1e-30


def ieee_scan_log(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """h_t = sum_{s<=t} (prod_{s<r<=t} a_r) b_s, given log a and log b. Inclusive scan."""
    log_a = a
    a_star = torch.cumsum(log_a, dim=1)
    return torch.exp(a_star + torch.logcumsumexp(b - a_star, dim=1))


def ieee_scan_signed(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """h_t = a_t h_{t-1} + b_t, inclusive scan, Hillis-Steele doubling."""
    t = a.shape[1]
    d = 1
    while d < t:
        a2, b2 = a[:, d:], b[:, d:]
        a1, b1 = a[:, :-d], b[:, :-d]
        a = torch.cat([a[:, :d], a2 * a1], dim=1)
        b = torch.cat([b[:, :d], a2 * b1 + b2], dim=1)
        d *= 2
    return b


def _log_g(x: torch.Tensor) -> torch.Tensor:
    """log g(x) for the paper's positivity activation g(x)=x+0.5 if x>=0 else sigmoid(x).

    ``torch.where`` evaluates both branches, so the log must be clamped: with x < -0.5,
    ``log(x + 0.5)`` is NaN and ``where``'s backward turns that into NaN * 0 = NaN, which
    poisons every gradient (measured 2026-12-22, bf16 and fp32 alike once x goes below -0.5).
    """
    pos = torch.log(x.clamp(min=0.0) + 0.5)
    return torch.where(x >= 0, pos, -F.softplus(-x))


class MinGRUMixer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        layer_idx: int,
        bias: bool = True,
        variant: str = "log",
        mixer_hidden_size: Optional[int] = None,
    ):
        super().__init__()
        if variant not in ("log", "vanilla"):
            raise ValueError(f"variant must be 'log' or 'vanilla', got {variant!r}")
        self.hidden_size = hidden_size
        self.layer_idx = layer_idx
        self.variant = variant
        # Widened mixer (2026-12-22): the paper's mixer at hidden_size has 62,400 params
        # against the 112,320 of lstm_2l/slstm_2l, so it is not params-matched for the
        # rung 0c comparison. mixer_hidden_size expands the scanned state's width; the
        # residual stream stays at hidden_size. None keeps the paper's shape exactly.
        self.mixer_hidden_size = int(mixer_hidden_size or hidden_size)
        d = self.mixer_hidden_size

        self.in_proj = nn.Linear(hidden_size, 2 * d, bias=bias)
        self.o_proj = nn.Linear(d, hidden_size, bias=False)

    # ---- helpers -------------------------------------------------------
    def _ab_log(self, k: torch.Tensor, h_tilde: torch.Tensor):
        log_a = -F.softplus(k)                       # log(1 - sigmoid(k))
        log_b = -F.softplus(-k) + _log_g(h_tilde)    # log(sigmoid(k)) + log g(h~)
        return log_a, log_b

    def _ab_signed(self, k: torch.Tensor, h_tilde: torch.Tensor):
        z = torch.sigmoid(k)
        return 1.0 - z, z * h_tilde

    def _scan(self, k: torch.Tensor, h_tilde: torch.Tensor, h0: Optional[torch.Tensor]) -> torch.Tensor:
        b, t, d = k.shape
        if h0 is not None and h0.dim() == 3:  # accept (1, b, d) like LSTMMixer's past
            h0 = h0.reshape(b, -1) if h0.shape[0] == 1 else h0.squeeze(0)
        if self.variant == "log":
            # The log-domain scan must run in fp32: in bf16 the cumsum of log a_t reaches
            # ~-300 over the context and logcumsumexp(log_b - a_star) then overflows to inf,
            # which turns the whole gradient into NaN (measured 2026-12-22: bf16 grad = nan,
            # fp32 grad = 2.6e-02, same inputs). Autocast-safe: params stay in the model dtype.
            out_dtype = k.dtype
            scan_dtype = torch.float64 if k.dtype == torch.float64 else torch.float32
            log_a, log_b = self._ab_log(k.to(scan_dtype), h_tilde.to(scan_dtype))
            if h0 is None:
                log_h0 = torch.full((b, 1, d), float(torch.log(torch.tensor(_TINY))),
                                    dtype=scan_dtype, device=k.device)
            else:
                log_h0 = torch.log(h0.to(scan_dtype).clamp_min(_TINY)).unsqueeze(1)
            # prepend h0 with a_star = 0, then take the inclusive prefix through it
            log_b_pad = torch.cat([log_h0, log_b], dim=1)
            a_star = torch.cat([torch.zeros_like(log_h0), torch.cumsum(log_a, dim=1)], dim=1)
            h = torch.exp(a_star[:, 1:] + torch.logcumsumexp(log_b_pad - a_star, dim=1)[:, 1:])
            return h.to(out_dtype)
        coeff, val = self._ab_signed(k, h_tilde)
        first = torch.zeros((b, 1, d), dtype=k.dtype, device=k.device) if h0 is None else h0.unsqueeze(1)
        a_pad = torch.cat([torch.ones_like(first), coeff], dim=1)
        b_pad = torch.cat([first, val], dim=1)
        return ieee_scan_signed(a_pad, b_pad)[:, 1:]

    def _scan_masked(self, k, h_tilde, h0, attention_mask) -> torch.Tensor:
        """Per-token loop that freezes the state where mask == 0 (mirrors LSTMMixer)."""
        b, t, d = k.shape
        mask = attention_mask.to(dtype=k.dtype, device=k.device)
        if self.variant == "log":
            out_dtype = k.dtype
            sd = torch.float64 if k.dtype == torch.float64 else torch.float32
            log_h = None if h0 is None else torch.log(h0.to(sd).clamp_min(_TINY))
            if log_h is None:
                log_h = torch.full((b, d), float(torch.log(torch.tensor(_TINY))),
                                   dtype=sd, device=k.device)
            outs = []
            for i in range(t):
                log_a, log_b = self._ab_log(k[:, i].to(sd), h_tilde[:, i].to(sd))
                nxt = torch.logaddexp(log_a + log_h, log_b)
                m = mask[:, i].unsqueeze(-1)
                log_h = m * nxt + (1 - m) * log_h
                outs.append(log_h)
            return torch.exp(torch.stack(outs, dim=1)).to(out_dtype)
        h = torch.zeros((b, d), dtype=k.dtype, device=k.device) if h0 is None else h0
        outs = []
        for i in range(t):
            a, bb = self._ab_signed(k[:, i], h_tilde[:, i])
            nxt = a * h + bb
            m = mask[:, i].unsqueeze(-1)
            h = m * nxt + (1 - m) * h
            outs.append(h)
        return torch.stack(outs, dim=1)

    # ---- interface (same contract as LSTMMixer) ------------------------
    def _get_layer_past(self, past_key_values) -> Optional[torch.Tensor]:
        if past_key_values is None:
            return None
        if isinstance(past_key_values, tuple) and len(past_key_values) == 1 and torch.is_tensor(past_key_values[0]):
            return past_key_values[0]
        if not isinstance(past_key_values, (list, tuple)):
            return None
        if self.layer_idx >= len(past_key_values):
            return None
        layer_past = past_key_values[self.layer_idx]
        if not (isinstance(layer_past, (list, tuple)) and len(layer_past) == 1):
            return None
        return layer_past[0]

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        layer_past = self._get_layer_past(past_key_values)
        h0 = None if layer_past is None else layer_past.to(hidden_states.dtype).unsqueeze(0)

        k, h_tilde = self.in_proj(hidden_states).chunk(2, dim=-1)
        if attention_mask is None:
            h = self._scan(k, h_tilde, h0)
        else:
            h = self._scan_masked(k, h_tilde, h0, attention_mask)

        outputs = self.o_proj(h)
        attentions = () if output_attentions else None
        present = (h[:, -1],) if use_cache else None
        return outputs, attentions, present
