#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
g++ -O3 -std=c++17 -fPIC -shared -fopenmp -march=armv8.2-a+dotprod \
    -Wall -Wextra cpu/int_mm.cpp -o build/libglm_int_mm.so
