# -*- coding: utf-8 -*-
"""mLSTM arm (xLSTM's mLSTM cell; no fla kernel, torch recurrence).

Importing this package registers ``MLSTMConfig``/``MLSTMModel``/``MLSTMForCausalLM``
with the transformers Auto* factories. It must never raise: ``custom_models/__init__.py``
imports every subpackage and ``flame/train.py`` imports ``custom_models`` unconditionally.
"""

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from .config_mlstm import MLSTMConfig
from .mlstm_layer import FLA_GLA_AVAILABLE, MLSTMMixer, mlstm_chunk_gla, mlstm_recurrence
from .modeling_mlstm import MLSTMForCausalLM, MLSTMModel

__all__ = [
    "MLSTMConfig",
    "MLSTMModel",
    "MLSTMForCausalLM",
    "MLSTMMixer",
    "mlstm_recurrence",
    "mlstm_chunk_gla",
    "FLA_GLA_AVAILABLE",
]

AutoConfig.register(MLSTMConfig.model_type, MLSTMConfig)
AutoModel.register(MLSTMConfig, MLSTMModel)
AutoModelForCausalLM.register(MLSTMConfig, MLSTMForCausalLM)
