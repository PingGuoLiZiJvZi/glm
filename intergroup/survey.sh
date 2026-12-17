#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
for engine in aiv dma; do
   log=out/survey-$engine.log
   ./test.sh run "$engine" dst \
    single:1:0:268435456:4194304:3 \
    pair:2:0:268435456:4194304:3 \
    reverse:2:1:268435456:4194304:3 \
    duplex:2:2:268435456:4194304:3 \
    large:2:0:268435456:8388608:3 \
    duplex8:2:2:268435456:8388608:3 >"$log" 2>&1 || { tail -10 "$log"; exit 1; }
   tail -4 "$log"
done
