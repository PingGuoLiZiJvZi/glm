#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
g++ -O3 -std=c++17 -fPIC -shared -fopenmp -march=armv8.2-a \
    -fno-fast-math -ffp-contract=off -Wall -Wextra \
    cpu/ordered_pool.cpp -o build/libglm_ordered_pool.so
