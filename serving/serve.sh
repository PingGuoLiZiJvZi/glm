#!/usr/bin/env bash
set -euo pipefail
source serving/environment.sh
export VLLM_API_KEY="$(cat /run/secrets/api-key)"
test -n "$VLLM_API_KEY"
exec vllm serve GLM-5.3-Flash-w8a8 \
    --distributed-executor-backend glm_vllm.executor.MegaExecutor \
    --host 0.0.0.0 --port 8000 --served-model-name glm-5.3-flash \
    --max-model-len 1048576 --max-num-seqs 128 --max-num-batched-tokens 8192 \
    --block-size 128 --no-enable-prefix-caching --enable-chunked-prefill --no-async-scheduling \
    --dtype bfloat16 --enforce-eager --enable-auto-tool-choice --tool-call-parser glm47 \
    --reasoning-parser glm45 --chat-template /work/serving/chat_template.jinja \
    --default-chat-template-kwargs '{"enable_thinking":false}' --middleware glm_vllm.access.ApiAccess \
    --override-generation-config '{"temperature":0.0,"top_p":1.0}' \
    --no-enable-log-requests --disable-uvicorn-access-log
