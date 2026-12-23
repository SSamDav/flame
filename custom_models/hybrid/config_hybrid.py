# -*- coding: utf-8 -*-

"""Config for a stack whose layer type is chosen per layer.

Why this exists: the tasklets hybrid support in ``custom_models/lstm`` lets a layer be
either the base mixer or standard attention (``attn.layers``). That covers two types. The
4-layer stacking sweep (Flywheel H11) needs three in one stack -- LSTM, Gated DeltaNet and
full attention -- in an order given by the owner, e.g. LSTM -> GDN -> GDN -> attn.

``mixer_types`` is the ordered list; ``attn.layers`` must agree with the ``attn`` entries.
Blocks are mixer-only, exactly like ``LSTMBlock``: our 2-layer lstm+attn hybrid has no MLP
in its blocks, so the GDN layers here are bare GDN mixers, not fla's GatedDeltaNetBlock
(which adds a GatedMLP). Mixing the two block shapes would confound mixer type with the
presence of an MLP, and the point of the sweep is the order of the mixers.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from custom_models.lstm.config_lstm import LSTMConfig

MIXER_TYPES = ("lstm", "gdn", "attn", "swiglu")


class HybridConfig(LSTMConfig):
    model_type = "hybrid"

    def __init__(
        self,
        mixer_types: Optional[Sequence[str]] = None,
        # Gated DeltaNet mixer fields, defaults matching the paper's gated_deltanet_1M.json
        attn_mode: str = "chunk",
        expand_v: float = 1.0,
        head_dim: int = 32,
        num_heads: int = 2,
        num_v_heads: Optional[int] = None,
        use_gate: bool = True,
        use_short_conv: bool = True,
        allow_neg_eigval: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        output_gate_activation: str = "swish",
        # width of the SwiGLU mixer when a layer is declared "swiglu". None keeps fla's
        # GatedMLP default (hidden_ratio 4, rounded to a multiple of 256); set it to
        # param-match the layer it replaces -- e.g. 85 makes a 64-wide SwiGLU cost
        # 16,320, the 16,384 of the 2-head attention layer in the 2-layer hybrid.
        mlp_intermediate_size: Optional[int] = None,
        # give every hybrid layer its own SwiGLU MLP next to the mixer, the way a transformer
        # layer carries an MLP next to its attention. This is what makes the stack a *block*
        # ablation -- "the transformer's block, with attention swapped for an LSTM" -- instead
        # of an alternating list of mixer layers.
        block_mlp: bool = False,
        # ... or give it to named layers only, e.g. [0] for "the block with the MLP in layer 0
        # and a bare mixer in layer 1". When set it decides on its own and block_mlp is ignored,
        # so an empty list means no layer gets one. The distinction matters because a flag that
        # applies to every layer cannot express the mirror stack the owner asked for.
        block_mlp_layers: Optional[List[int]] = None,
        # induction-head style smear on K in every attention layer: K'_t = g_h K_t +
        # (1 - g_h) K_{t-1}, one learned scalar per head (Flywheel node 6011f159).
        # Costs one parameter per KV head and leaves every other block untouched.
        smeared_keys: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.attn_mode = attn_mode
        self.expand_v = expand_v
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_v_heads = num_v_heads
        self.use_gate = use_gate
        self.use_short_conv = use_short_conv
        self.allow_neg_eigval = allow_neg_eigval
        self.conv_size = conv_size
        self.conv_bias = conv_bias
        self.output_gate_activation = output_gate_activation
        self.mlp_intermediate_size = mlp_intermediate_size
        self.block_mlp = block_mlp
        self.block_mlp_layers = block_mlp_layers
        self.smeared_keys = smeared_keys

        self.mixer_types = self._resolve_mixer_types(mixer_types)

    def _resolve_mixer_types(self, mixer_types) -> list:
        n = self.num_hidden_layers
        if mixer_types is None:
            # keep the old two-type behaviour: attn where attn.layers says so, LSTM elsewhere
            attn_layers = set()
            if self.attn is not None:
                spec = self.attn[0] if isinstance(self.attn, list) else self.attn
                attn_layers = set(spec.get("layers") or ())
            return ["attn" if i in attn_layers else "lstm" for i in range(n)]

        mixer_types = list(mixer_types)
        if len(mixer_types) != n:
            raise ValueError(
                f"mixer_types has {len(mixer_types)} entries but num_hidden_layers is {n}"
            )
        bad = [t for t in mixer_types if t not in MIXER_TYPES]
        if bad:
            raise ValueError(f"mixer_types entries must be in {MIXER_TYPES}; got {bad}")

        attn_layers = set()
        if self.attn is not None:
            spec = self.attn[0] if isinstance(self.attn, list) else self.attn
            attn_layers = set(spec.get("layers") or ())
        declared = {i for i, t in enumerate(mixer_types) if t == "attn"}
        if declared != attn_layers:
            raise ValueError(
                "mixer_types and attn.layers disagree: mixer_types says attn at "
                f"{sorted(declared)}, attn.layers says {sorted(attn_layers)}"
            )
        return mixer_types
