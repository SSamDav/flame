# -*- coding: utf-8 -*-

from typing import Optional

from transformers.configuration_utils import PretrainedConfig


class MLSTMConfig(PretrainedConfig):
    """Config for the mLSTM arm (xLSTM's mLSTM, Beck et al. arXiv:2405.04517).

    Mirrors ``custom_models/lstm/config_lstm.py``, including the hybrid ``attn`` dict:
    layers listed there are built as standard fla ``Attention`` blocks instead of an
    mLSTM mixer, so an attention layer can be stacked on top of the recurrence later.
    """

    model_type = "mlstm"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        hidden_size: int = 2048,
        num_hidden_layers: int = 24,
        num_heads: int = 8,
        in_proj: str = "dense",
        recurrent_weight_init: str = "standard",
        forget_bias_init: str = "linspace",
        mixer_norm: str = "layer",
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
        mlstm_bias: bool = True,
        mixer_hidden_size: Optional[int] = None,
        conv_kernel: int = 4,
        stab: float = 10.0,
        backend: str = "auto",
        attn: Optional[dict] = None,
        **kwargs,
    ):
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers

        # mLSTM-specific knobs. num_heads sets the block-diagonal memory mixing
        # (hidden_size must be divisible by it); in_proj picks the input projection.
        self.num_heads = num_heads
        self.in_proj = in_proj
        self.recurrent_weight_init = recurrent_weight_init
        self.forget_bias_init = forget_bias_init
        self.mixer_norm = mixer_norm
        self.mlstm_bias = mlstm_bias
        # mLSTM-specific knobs: internal (mixer) width and the causal conv on q/k/v.
        # mixer_hidden_size=None keeps the mixer at hidden_size (smallest arm); widening it
        # is the knob used to param-match the nn.LSTM / nn.GRU arms.
        self.mixer_hidden_size = mixer_hidden_size
        self.conv_kernel = conv_kernel
        self.stab = stab
        self.backend = backend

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
