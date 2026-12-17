#!/usr/bin/env bash
# Run a guarded, two-process, shared-host relay. No peer access.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mkdir -p out
image=qwen38-ascend:verified
mode=${1:?build, pilot, run}
shift
if [[ $mode == build ]]; then
    exec sudo -n docker run --rm --init --network none -w /work -v "$PWD:/work:ro" -v "$PWD/out:/out" "$image" bash -ec '
        if [[ ! -f /out/librelay_aiv.so || /work/aiv/copy.cpp -nt /out/librelay_aiv.so || /work/aiv/queue.h -nt /out/librelay_aiv.so || /work/aiv/host.cpp -nt /out/librelay_aiv.so ]]; then
        build=$(mktemp -d /out/cann-XXXXXX)
        cmake -S /work/aiv -B "$build" -DCMAKE_BUILD_TYPE=Release >/out/cmake.log
        cmake --build "$build" -j4 >>/out/cmake.log
        cp "$build"/librelay_aiv.so /out/librelay_aiv.so
        fi
        g++ -std=c++17 -O3 -march=armv8-a -Wall -Wextra -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -pthread /work/relay.cpp -o /out/relay -Wl,--allow-shlib-undefined -lascendcl -ldl'
fi
[[ $mode == pilot || $mode == run ]] || exit 2
[[ $(sudo -n docker inspect -f '{{.HostConfig.NetworkMode}}' jev-dbsa) == host ]]
processes=$(sudo -n docker top jev-dbsa -eo pid,comm)
if [[ $(echo "$processes" | tail -n+2 | awk '{print $2}') != sleep ]]; then
    echo "jev-dbsa active" >&2; exit 1
fi
cards=(3 10)
flags=(--device /dev/davinci10)
if [[ $mode == run ]];then cards+=(5 11); flags+=(--device /dev/davinci11);fi
smi=$(sudo -n npu-smi info)
for i in "${cards[@]}"; do
    grep -Eq "No running processes found in NPU $i[[:space:]]" <<<"$smi" &&
    grep -Eq "[|] $i[[:space:]]+910B4-1[[:space:]]+[|] OK" <<<"$smi" ||
        { echo "NPU $i unavailable" >&2; exit 1; }
done
name=pp2-$(cat /proc/sys/kernel/random/uuid)
# Abstract AF_UNIX sends one anonymous memory fd. No TCP or network traffic.
sudo -n docker run --rm --init --name "$name" --network host --ipc private \
    "${flags[@]}" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro -v "$PWD/out:/work:ro" -w /work \
    "$image" ./relay 1 "$name" "$mode" "$@" &
peer=$!
rc=0
tar -cf - -C out relay librelay_aiv.so | sudo -n docker exec -i -w /tmp jev-dbsa bash -ec '
    umask 077
    ulimit -c 0
    dir=$(mktemp -d /tmp/apo-pp2-XXXXXXXX)
    trap '\''rm -r -- "$dir"'\'' EXIT
    cd "$dir"
    export ASCEND_WORK_PATH="$dir" ASCEND_CACHE_PATH="$dir/cache" HOME="$dir"
    tar -xf -
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    ./relay 0 "$@"
    ' -- "$name" "$mode" "$@" || rc=$?
wait "$peer" || rc=$?
exit "$rc"
