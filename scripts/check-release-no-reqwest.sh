#!/usr/bin/env bash
# Pure-Rust release dependency guard (zero Python).
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec cargo run --locked -p xtask -- check-no-reqwest
