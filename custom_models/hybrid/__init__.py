from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from .config_hybrid import HybridConfig
from .modeling_hybrid import HybridForCausalLM, HybridModel

__all__ = ["HybridConfig", "HybridForCausalLM", "HybridModel"]

AutoConfig.register("hybrid", HybridConfig)
AutoModel.register(HybridConfig, HybridModel)
AutoModelForCausalLM.register(HybridConfig, HybridForCausalLM)
