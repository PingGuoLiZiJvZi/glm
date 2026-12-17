#!/usr/bin/env bash
# Independent stages use the development group. Only --joint exposes both.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
cards=(8)
case ${1:-} in
    --four) cards+=(9 10 11); shift ;;
    --joint)
        cards=(1 3 5 7 8 9 10 11); shift ;;
    --probe9) cards=(9); shift ;;
esac
smi=$(sudo -n npu-smi info)
flags=()
for card in "${cards[@]}"; do
    status=$(awk -v n="$card" '$1=="|" && $2==n && $3=="910B4-1" && $5=="OK" {getline;print $(NF-3),$(NF-1)}' <<<"$smi")
    read -r used total <<<"$status"
    if ! grep -Eq "No running processes found in NPU $card[[:space:]]" <<<"$smi" ||
        [[ $total != 65536 || ! $used =~ ^[0-9]+$ || $used -ge 4096 ]] ||
        sudo -n fuser -s "/dev/davinci$card"; then
        echo "physical NPU $card unavailable ($status)" >&2
        exit 1
    fi
    echo "NPU $card OK idle $used / $total MiB" >&2
    flags+=(--device "/dev/davinci$card")
done
model=$(realpath GLM-5.3-Flash-w8a8)
runs=${GLM_RUNS:-/data1/apo/glm/runs}
mkdir -p "$runs"
name=glm-dev-$(cat /proc/sys/kernel/random/uuid)
exec sudo -n docker run --rm --init -i --name "$name" --network none --ipc private \
    "${flags[@]}" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -e GLM_UID="$(id -u)" -e GLM_GID="$(id -g)" -e GLM_PHYSICAL="${cards[*]}" -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" \
    -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
    -v "$PWD:/work:ro" -v "$model:$model:ro" -v "$runs:/runs" -w /work \
    qwen38-ascend:verified "$@"
