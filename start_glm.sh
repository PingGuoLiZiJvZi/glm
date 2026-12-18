#!/usr/bin/env bash
# Start the native vLLM server with the verified PP2 replica once.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
umask 077
engine=glm53-vllm
version=02e01cb481654d7f33fb3022e875695ff264b864538c555b96b4bb9c2b819330
image=qwen38-ascend:verified
library="$PWD/build/joint/libglm_mega.so"
state="$HOME/.local/state/glm-mega"
conf="$HOME/.config/glm-mega"
mkdir -p "$state" "$conf"
chmod 700 "$state" "$conf"
exec 9>"$state/start.lock"
flock -n 9 || { echo "Another start is in progress" >&2; exit 1; }
docker_cmd() { sudo -n docker "$@"; }
docker_cmd info --format '{{.ServerVersion}}' >/dev/null
if [[ ! -s "$conf/api-key" ]]; then
    python3 -c 'import secrets; print("sk-glm-"+secrets.token_hex(32))' >"$conf/api-key"
fi
chmod 600 "$conf/api-key"
running() {
    local found
    found=$(docker_cmd inspect --format '{{index .Config.Labels "glm.build"}} {{.State.Status}}' "$1" 2>/dev/null) || return 1
    if [[ "$found" != "$version running" ]]; then
        echo "Name already in use by $1 ($found). Check its state and logs first." >&2
        exit 1
    fi
}
if ! running "$engine"; then
    if ss -H -lnt 'sport = :8000' | grep -q .; then
        echo "Port 8000 already in use" >&2
        exit 1
    fi
    model=$(realpath -e GLM-5.3-Flash-w8a8)
    [[ -r "$model/config.json" ]] || { echo "Missing model configuration" >&2; exit 1; }
    if [[ ! -f "$library" ]] || [[ -n $(find device -type f \
            \( -name '*.cpp' -o -name '*.h' -o -name CMakeLists.txt \) -newer "$library" -print -quit) ]]; then
        ./build.sh --joint
    fi
    test "$(sha256sum "$library" | cut -d' ' -f1)" = "$version" ||
        { echo "Unexpected kernel hash. Check the source and build image." >&2; exit 1; }
    cards=(1 3 5 7 8 9 10 11)
    smi=$(sudo -n npu-smi info)
    flags=()
    for card in "${cards[@]}"; do
        status=$(awk -v n="$card" '$1=="|" && $2==n && $3=="910B4-1" && $5=="OK" {getline;print $(NF-3),$(NF-1)}' <<<"$smi")
        read -r used total <<<"$status"
        if ! grep -Eq "No running processes found in NPU $card[[:space:]]" <<<"$smi" ||
            [[ $total != 65536 || ! $used =~ ^[0-9]+$ || $used -ge 4096 ]] ||
            sudo -n fuser -s "/dev/davinci$card"; then
            echo "Physical NPU $card unavailable ($status)" >&2
            exit 1
        fi
        flags+=(--device "/dev/davinci$card")
    done
    docker_cmd run --detach --init --rm --name "$engine" --label "glm.build=$version" \
        --network host --ipc private --shm-size 2g --stop-timeout 150 \
        --log-opt max-size=20m --log-opt max-file=3 -w /work \
        -e GLM_PHYSICAL="${cards[*]}" -e HOME=/tmp -e OMP_NUM_THREADS=4 -e VLLM_HOST_IP=127.0.0.1 \
        "${flags[@]}" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
        -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
        -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
        -v "$conf/api-key:/run/secrets/api-key:ro" -v "$PWD/serving:/work/serving:ro" \
        -v "$PWD/glm_mega:/work/build/joint/verified/glm_mega:ro" \
        -v "$library:/work/build/joint/verified/libglm_mega.so:ro" \
        -v "$model:/work/GLM-5.3-Flash-w8a8:ro" "$image" bash serving/serve.sh
    timeout 680 sudo -n docker logs -f "$engine" >"$state/vllm.log" 2>&1 9>&- </dev/null &
fi
echo "Waiting for vLLM. Startup log at $state/vllm.log or sudo docker logs $engine"
for ((i=0;i<330;i++)); do
    if curl --noproxy '*' --max-time 2 -fs http://127.0.0.1:8000/health >/dev/null; then
        echo "Ready on 0.0.0.0:8000  Model: glm-5.3-flash  Key file: $conf/api-key"
        exit 0
    fi
    if (( i%5 == 0 )); then
        running "$engine" || { echo "$engine exited" >&2; exit 1; }
    fi
    sleep 2
done
echo "Readiness timed out. Server left intact for inspection." >&2
exit 1
