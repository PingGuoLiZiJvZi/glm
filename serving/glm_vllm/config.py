from transformers import PretrainedConfig
from torch import nn


class GlmTextConfig(PretrainedConfig):
    """Expose the text section of the unmodified composite checkpoint."""
    model_type = "glm5_next"

    def __init__(self, text_config=None, **kwargs):
        if text_config is None:
            super().__init__(**kwargs)
            return
        cfg = dict(text_config)
        cfg.pop("model_type", None)
        # DSA uses checkpoint-specific layer names. The native plan reads these
        # from the original file, while vLLM only accounts their shared page pool.
        cfg["glm_layer_types"] = cfg.pop("layer_types", [])
        cfg.update(architectures=["Glm5NextForCausalLM"], head_dim=cfg["qk_head_dim"],
                   tie_word_embeddings=False)
        super().__init__(**cfg)


class Glm5NextForCausalLM(nn.Module):
    """Registry contract. Embedding through logits runs as a single ACL plan."""
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        self.config = vllm_config.model_config.hf_config

    def forward(self, input_ids, positions, *, replica, plan, work=None):
        return replica.execute(input_ids, positions, plan, work=work)

    def embed_input_ids(self, input_ids):
        raise NotImplementedError("Embedding is fused into resident PP0")

    def compute_logits(self, hidden_states):
        raise NotImplementedError("Logits and global greedy selection are fused into PP1")
