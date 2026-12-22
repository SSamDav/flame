# -*- coding: utf-8 -*-

from typing import Optional

from transformers.configuration_utils import PretrainedConfig


class LSTMConfig(PretrainedConfig):
    model_type = "lstm"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        hidden_size: int = 2048,
        num_hidden_layers: int = 24,
        hidden_ratio: Optional[int] = 4,
        intermediate_size: Optional[int] = None,
        hidden_act: str = "swish",
        initializer_range: float = 0.006,
        elementwise_affine: bool = True,
        norm_eps: float = 1e-6,
        use_cache: bool = True,
        pad_token_id: int = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        fuse_norm: bool = True,
        fuse_swiglu: bool = True,
        fuse_cross_entropy: bool = True,
        vocab_size: int = 32000,
        lstm_bias: bool = True,
        parallel_fusion: bool = False,
        attn: Optional[dict] = None,
        **kwargs,
    ):
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers

        self.hidden_ratio = hidden_ratio
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act

        self.initializer_range = initializer_range
        self.elementwise_affine = elementwise_affine
        self.norm_eps = norm_eps
        self.use_cache = use_cache

        self.fuse_norm = fuse_norm
        self.fuse_swiglu = fuse_swiglu
        self.fuse_cross_entropy = fuse_cross_entropy
        self.vocab_size = vocab_size

        self.lstm_bias = lstm_bias

        # Parallel (Hymba-style) fusion: an attention block reads the residual that entered
        # the *previous* block instead of the one it receives. For LSTM -> attention that is
        # u = x + LSTM(N1(x)); serial out = u + Attention(N2(u)); parallel out = u + Attention(N2(x)).
        # Same two residual additions and the same parameters either way -- only the wiring
        # changes, so the parameter count difference between the arms is zero by construction.
        # Default False: every existing serial config keeps its exact previous behaviour.
        self.parallel_fusion = parallel_fusion

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

        # hybrid support: a dict of fla attention specs assigns those layers to standard
        # attention (rope_theta: null -> NoPE through tools/sdpa_attn_compat.py).
        if attn is not None:
            from fla.models.configuration_utils import parse_attention_config
            self.attn = parse_attention_config(attn, num_hidden_layers=num_hidden_layers)
        else:
            self.attn = None
