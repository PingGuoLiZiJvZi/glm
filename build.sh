#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
case "${1:-}" in
    "") dest=build ;;
    --back) dest=build/back ;;
    --joint) dest=build/joint ;;
    *) echo "usage: ./build.sh [--back|--joint]" >&2; exit 2 ;;
esac
./cpu.sh bash -ec '
    cmake -S device -B "$1" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$1" --parallel 4' _ "$dest"
