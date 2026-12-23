# -*- coding: utf-8 -*-

"""A stack with a per-layer mixer type: LSTM, Gated DeltaNet, full attention, or SwiGLU.

Reuses ``LSTMModel``'s forward path and only swaps the layer construction, so the
residual/norm shape, cache handling and generation code stay identical to the model the
2-layer lstm+attn hybrid already runs. See ``config_hybrid.py`` for why the blocks are
mixer-only and why ``mixer_types`` must agree with ``attn.layers``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from fla.layers.gated_deltanet import GatedDeltaNet
from fla.models.modeling_utils import get_attention
from fla.modules import GatedMLP, RMSNorm

from custom_models.lstm.modeling_lstm import LSTMForCausalLM, LSTMModel, LSTMPreTrainedModel
from custom_models.lstm.lstm_layer import LSTMMixer

from .config_hybrid import HybridConfig
from .smeared_keys import install_smeared_keys


class SwiGLUMixer(nn.Module):
    """SwiGLU MLP used as a mixer: channel mixing only, no sequence mixing.

    Kept in the mixer slot so a stack can be written as [lstm, swiglu] and read as

        u = x + LSTM_mixer(RMSNorm(x))
        y = u + SwiGLU(RMSNorm(u))

    which is what the block loop already does for every mixer type. It carries no cache
    (``present`` is None): there is no recurrent or attention state to carry.
    """

    def __init__(self, hidden_size: int, intermediate_size=None, hidden_act: str = "swish",
                 fuse_swiglu: bool = True):
        super().__init__()
        self.mlp = GatedMLP(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            hidden_act=hidden_act,
            fuse_swiglu=fuse_swiglu,
        )

    def forward(self, hidden_states, attention_mask=None, past_key_values=None,
                output_attentions=False, use_cache=False, **kwargs):
        return self.mlp(hidden_states), None, None


class HybridBlock(nn.Module):
    """One pre-norm residual block whose mixer is picked by ``config.mixer_types``."""

    def __init__(self, config: HybridConfig, layer_idx: int):
        super().__init__()

        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.mixer_types[layer_idx]
        # only a real attention layer may read the previous block's input in the
        # parallel_fusion path; a SwiGLU or GDN layer has no attention to feed
        self.is_attention = self.layer_type == "attn"

        self.attn_norm = (RMSNorm if config.fuse_norm else nn.RMSNorm)(config.hidden_size, eps=config.norm_eps)

        if self.layer_type == "attn":
            self.attn = get_attention(config=config, layer_idx=layer_idx)
            if self.attn is None:
                raise ValueError(
                    f"layer {layer_idx} is declared 'attn' but attn.layers does not list it; "
                    "mixer_types and attn.layers must agree"
                )
            if getattr(config, "smeared_keys", False):
                install_smeared_keys(self.attn)
        elif self.layer_type == "lstm":
            self.attn = LSTMMixer(
                hidden_size=config.hidden_size,
                layer_idx=layer_idx,
                bias=config.lstm_bias,
            )
        elif self.layer_type == "gdn":
            self.attn = GatedDeltaNet(
                hidden_size=config.hidden_size,
                expand_v=config.expand_v,
                head_dim=config.head_dim,
                num_heads=config.num_heads,
                num_v_heads=config.num_v_heads,
                mode=config.attn_mode,
                use_gate=config.use_gate,
                use_short_conv=config.use_short_conv,
                allow_neg_eigval=config.allow_neg_eigval,
                conv_size=config.conv_size,
                conv_bias=config.conv_bias,
                layer_idx=layer_idx,
                norm_eps=config.norm_eps,
                output_gate_activation=config.output_gate_activation,
            )
        elif self.layer_type == "swiglu":
            self.attn = SwiGLUMixer(
                hidden_size=config.hidden_size,
                intermediate_size=getattr(config, "mlp_intermediate_size", None),
                hidden_act=config.hidden_act,
                fuse_swiglu=config.fuse_swiglu,
            )
        else:
            raise ValueError(f"unknown layer type {self.layer_type!r} at layer {layer_idx}")

        # a transformer layer is attention + MLP in the same block; with block_mlp the same is
        # true here with the mixer in the attention slot, which is the ablation this exists for
        self.mlp = None
        _layers = getattr(config, "block_mlp_layers", None)
        _want_mlp = config.block_mlp if _layers is None else layer_idx in _layers
        if _want_mlp:
            self.mlp_norm = (RMSNorm if config.fuse_norm else nn.RMSNorm)(config.hidden_size, eps=config.norm_eps)
            self.mlp = GatedMLP(
                hidden_size=config.hidden_size,
                intermediate_size=getattr(config, "mlp_intermediate_size", None),
                hidden_act=config.hidden_act,
                fuse_swiglu=config.fuse_swiglu,
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        residual = hidden_states
        hidden_states = self.attn_norm(hidden_states)
        hidden_states, attentions, present = self.attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        if self.mlp is not None:
            hidden_states = hidden_states + self.mlp(self.mlp_norm(hidden_states))

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (attentions,)
        if use_cache:
            outputs += (present,)
        return outputs


class HybridModel(LSTMModel):
    """``LSTMModel`` with the block list rebuilt from ``config.mixer_types``."""

    # transformers refuses to register a model whose config_class does not match the config
    # it is registered against, so this must be HybridConfig, not the inherited LSTMConfig.
    config_class = HybridConfig

    def __init__(self, config: HybridConfig):
        super().__init__(config)
        self.layers = nn.ModuleList(
            [HybridBlock(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        # the blocks were replaced after the parent's post_init, so initialise again --
        # otherwise the new mixers keep torch's default init instead of the config's
        self.post_init()


class HybridForCausalLM(LSTMForCausalLM):
    config_class = HybridConfig

    def __init__(self, config: HybridConfig):
        super().__init__(config)
        self.model = HybridModel(config)
