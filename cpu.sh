#!/usr/bin/env bash
# The installed CANN image also contains a complete CPU Python environment.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
runs=${GLM_RUNS:-/data1/apo/glm/runs}
mounts=()
if [[ -d GLM-5.3-Flash-w8a8 ]]; then
    model=$(realpath GLM-5.3-Flash-w8a8)
    if [[ -L GLM-5.3-Flash-w8a8 ]]; then
        mounts+=(-v "$model:$model:ro")
    else
        mounts+=(-v "$model:/work/GLM-5.3-Flash-w8a8:ro")
    fi
fi
mkdir -p "$runs"
exec sudo -n docker run --rm -i --init --network none --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" \
    -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
    -v "$PWD:/work" "${mounts[@]}" -v "$runs:/runs" -w /work \
    qwen38-ascend:verified "$@"
