# -*- coding: utf-8 -*-

from typing import Optional

from transformers.configuration_utils import PretrainedConfig


class MinGRUConfig(PretrainedConfig):
    model_type = "mingru"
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
        mingru_bias: bool = True,
        mingru_variant: str = "log",
        mixer_hidden_size: Optional[int] = None,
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

        self.mingru_bias = mingru_bias
        self.mixer_hidden_size = mixer_hidden_size
        # "log" = paper's log-space / non-negative variant (arXiv 2410.01201 App. B),
        # "vanilla" = signed a_t h_{t-1} + b_t scan (control: log-space state is >= 0 forever)
        if mingru_variant not in ("log", "vanilla"):
            raise ValueError(f"mingru_variant must be 'log' or 'vanilla', got {mingru_variant!r}")
        self.mingru_variant = mingru_variant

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
