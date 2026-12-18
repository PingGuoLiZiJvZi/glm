"""Custom vLLM V1 executor. One device thread owns the ACL lifecycle."""
from concurrent.futures import Future
from dataclasses import dataclass, field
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


@dataclass
class Work:
    plan: object
    result: Future = field(default_factory=Future)
    following: object = None


class MegaExecutor(Executor):
    backend = staticmethod(resident)

    @classmethod
    def supports_async_scheduling(cls):
        return True

    def _init_executor(self):
        if (self.cache_config.enable_prefix_caching
                or self.scheduler_config.max_num_seqs>SLOTS
                or self.scheduler_config.max_num_batched_tokens>8192
                or self.cache_config.block_size!=PAGE or self.speculative_config is not None):
            raise ValueError("Incompatible vLLM scheduler configuration for the resident model")
        self.queue = Queue()
        self.submitted = None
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
                    plan,current = work.plan,work.result
                    ids,positions = inputs(plan)
                    result = model(ids,positions,replica=replica,plan=plan,work=work)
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
            while not self.queue.empty():
                pending = self.queue.get_nowait()
                if pending is not None:
                    pending.result.set_exception(exc)

    def execute_model(self,scheduler_output,non_block=False):
        self.check_health()
        work = Work(scheduler_output)
        # V1 schedules up to two plans, in order. Only the device thread
        # consumes the queue. It can see the next plan before returning this one.
        if self.submitted is not None:
            self.submitted.following = scheduler_output
        self.submitted = work
        self.queue.put(work)
        return work.result if non_block else work.result.result()

    def sample_tokens(self,grammar_output,non_block=False):
        # V1's batch queue calls sample_tokens after execute_model. PP1
        # already samples and publishes the IDs directly to PP0.
        if grammar_output is not None or self.submitted is None:
            raise RuntimeError("Expected a scheduled unstructured batch")
        future = self.submitted.result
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
