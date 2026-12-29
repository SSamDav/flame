from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from .config_mingru import MinGRUConfig
from .modeling_mingru import MinGRUForCausalLM, MinGRUModel

__all__ = ["MinGRUConfig", "MinGRUForCausalLM", "MinGRUModel"]

AutoConfig.register("mingru", MinGRUConfig)
AutoModel.register(MinGRUConfig, MinGRUModel)
AutoModelForCausalLM.register(MinGRUConfig, MinGRUForCausalLM)
