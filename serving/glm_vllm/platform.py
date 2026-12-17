from vllm.exceptions import VLLMValidationError
from vllm.platforms.cpu import CpuPlatform


class MegaPlatform(CpuPlatform):
    """vLLM's scheduler and output tensors are on the host.

    All eight physical devices belong to one Executor. No PyTorch backend
    initializes them before the verified library claims its ACL contexts.
    """
    @classmethod
    def check_and_update_config(cls, vllm_config):
        if vllm_config.parallel_config.world_size != 1:
            raise ValueError("One vLLM executor owns a complete eight-card replica")

    @classmethod
    def import_kernels(cls):
        # Ascend kernels are loaded by the executor, never by the HTTP worker.
        pass

    @classmethod
    def get_device_name(cls, device_id=0):
        return "Ascend 910B4-1 PP2 TP4"

    @classmethod
    def validate_request(cls, processed_inputs, params):
        # vLLM calls this in InputProcessor, before queuing work in EngineCore.
        # The final projection and the greedy sampler are one device operation.
        ids = processed_inputs.get("prompt_token_ids")
        if (processed_inputs["type"] != "token" or not ids or len(ids) >= 1048576
                or min(ids) < 0 or max(ids) >= 154880):
            raise VLLMValidationError("Expected 1 to 1048575 GLM text token IDs in [0, 154880)")
        if (params.temperature != 0 or params.n != 1 or params.ignore_eos
                or params.min_tokens or params.presence_penalty or params.frequency_penalty
                or params.repetition_penalty != 1 or params.logprobs is not None
                or params.prompt_logprobs is not None or params.logprob_token_ids is not None
                or params.structured_outputs is not None or params.logit_bias
                or params.allowed_token_ids is not None or params.bad_words
                or params.thinking_token_budget is not None):
            raise VLLMValidationError("GLM Mega requires greedy decoding (temperature=0, n=1), "
                             "normal EOS handling and no logits processors or logprobs")
