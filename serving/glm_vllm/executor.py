"""Custom vLLM V1 executor. One device thread owns the ACL lifecycle."""
from concurrent.futures import Future
import logging
from queue import Empty, Queue
from threading import Thread

import torch
from vllm.v1.executor.abstract import Executor
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.outputs import ModelRunnerOutput

from .config import Glm5NextForCausalLM
from .replica import inputs, resident, PAGE, POOL_PAGES, SLOTS

log = logging.getLogger("vllm.glm_mega")


class MegaExecutor(Executor):
    backend = staticmethod(resident)

    @classmethod
    def supports_async_scheduling(cls):
        # PP1 sampling and PP0 feedback are part of execute_model.
        return False

    def _init_executor(self):
        if (self.cache_config.enable_prefix_caching or self.scheduler_config.async_scheduling
                or self.scheduler_config.max_num_seqs>SLOTS
                or self.scheduler_config.max_num_batched_tokens>8192
                or self.cache_config.block_size!=PAGE or self.speculative_config is not None):
            raise ValueError("Incompatible vLLM scheduler configuration for the resident model")
        self.queue = Queue()
        self.thread = None
        self.ready = Future()
        self.fault = None
        self.callback = None

    def register_failure_callback(self,callback):
        self.callback = callback

    def get_kv_cache_specs(self):
        # Each logical page maps to the same physical page number across
        # layers. The 11 DSA layers own 128 BF16 KV rows + 32 BF16 pool rows
        # per rank. KDA state has fixed per-owner slots, not per-token pages.
        spec = FullAttentionSpec(block_size=PAGE,num_kv_heads=1,head_size=512,
                                 head_size_v=32,dtype=torch.bfloat16)
        return [{f"layers.{i}.dsa":spec for i in range(3,45,4)}]

    def determine_available_memory(self):
        # vLLM reserves block zero as its null block. No space for it is
        # allocated on the device, where all physical pages are usable.
        return [(POOL_PAGES+1)*sum(s.page_size_bytes for s in self.get_kv_cache_specs()[0].values())]

    def initialize_from_config(self,kv_cache_configs):
        cfg, = kv_cache_configs
        if cfg.num_blocks!=POOL_PAGES+1:
            raise RuntimeError(f"Expected {POOL_PAGES} usable pages, got {cfg.num_blocks-1}")
        self.thread = Thread(target=self._run,daemon=True,name="glm-pp2-tp4")
        self.thread.start()
        self.ready.result()

    def _run(self):
        current = None
        try:
            model = Glm5NextForCausalLM(vllm_config=self.vllm_config)
            with self.backend() as replica:
                self.ready.set_result(True)
                while True:
                    try:
                        work = self.queue.get(timeout=10)
                    except Empty:
                        replica.idle()
                        continue
                    if work is None:
                        break
                    plan,current = work
                    ids,positions = inputs(plan)
                    result = model(ids,positions,replica=replica,plan=plan)
                    keys = list(result)
                    current.set_result(ModelRunnerOutput(
                        req_ids=keys, req_id_to_index={k:i for i,k in enumerate(keys)},
                        sampled_token_ids=[result[k] for k in keys]))
                    current = None
        except BaseException as exc:
            self.fault = exc
            log.exception("Mega executor failed")
            if not self.ready.done():
                self.ready.set_exception(exc)
            elif current is not None and not current.done():
                current.set_exception(exc)
            elif self.callback is not None:
                self.callback()

    def execute_model(self,scheduler_output,non_block=False):
        self.check_health()
        future = Future()
        self.queue.put((scheduler_output,future))
        return future if non_block else future.result()

    def check_health(self):
        if self.fault is not None:
            raise RuntimeError("Mega executor unavailable") from self.fault
        if not self.thread or not self.thread.is_alive():
            raise RuntimeError("Mega executor not running")

    def shutdown(self):
        if self.thread and self.thread.is_alive():
            self.queue.put(None)
            self.thread.join()

    def collective_rpc(self,method,timeout=None,args=(),kwargs=None,non_block=False):
        if method=="get_supported_tasks":
            return [("generate",)]
        if method=="check_health":
            self.check_health()
            return [None]
        if method in ("reset_mm_cache","reset_encoder_cache"):
            return [None]
        raise NotImplementedError(f"Unsupported Mega executor operation {method}")
