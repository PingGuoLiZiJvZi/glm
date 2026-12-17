"""Out-of-tree vLLM plugin for the single validated GLM text replica."""


def platform():
    return "glm_vllm.platform.MegaPlatform"


def register():
    from transformers import AutoConfig
    from vllm import ModelRegistry
    from .config import GlmTextConfig, Glm5NextForCausalLM
    AutoConfig.register("glm5_next", GlmTextConfig, exist_ok=True)
    ModelRegistry.register_model("Glm5NextForCausalLM", Glm5NextForCausalLM)
