#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
./test.sh run queue dst small-one:1:0:41040:32768:9 pp4096:2:0:84049920:32768:5 single:1:0:536870912:32768:5 two:2:0:536870912:32768:5 rev:2:1:536870912:32768:5 both:2:2:536870912:32768:5
