# -*- coding: utf-8 -*-
"""sLSTM arm (xLSTM's sLSTM on fla's fused_recurrent_slstm).

Importing this package registers ``SLSTMConfig``/``SLSTMModel``/``SLSTMForCausalLM``
with the transformers Auto* factories. It must never raise: ``custom_models/__init__.py``
imports every subpackage and ``flame/train.py`` imports ``custom_models`` unconditionally.
"""

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from .config_slstm import SLSTMConfig
from .modeling_slstm import SLSTMForCausalLM, SLSTMModel
from .slstm_layer import (
    FLA_SLSTM_AVAILABLE,
    SLSTMMixer,
    fused_recurrent_slstm,
    masked_recurrent_slstm,
    naive_recurrent_slstm,
    slstm_recurrence,
)

__all__ = [
    "SLSTMConfig",
    "SLSTMModel",
    "SLSTMForCausalLM",
    "SLSTMMixer",
    "FLA_SLSTM_AVAILABLE",
    "fused_recurrent_slstm",
    "naive_recurrent_slstm",
    "masked_recurrent_slstm",
    "slstm_recurrence",
]

AutoConfig.register(SLSTMConfig.model_type, SLSTMConfig)
AutoModel.register(SLSTMConfig, SLSTMModel)
AutoModelForCausalLM.register(SLSTMConfig, SLSTMForCausalLM)
