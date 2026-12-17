#!/usr/bin/env bash
# install-sandwich.sh — Pure-Rust runtime installer wrapper for `vestige init --guard`.
set -euo pipefail

INSTALL_DIR="${VESTIGE_INSTALL_DIR:-$HOME/.local/bin}"
VESTIGE_BIN="${VESTIGE_BIN_PATH:-}"
if [ -z "$VESTIGE_BIN" ]; then
  if [ -x "$INSTALL_DIR/vestige" ]; then
    VESTIGE_BIN="$INSTALL_DIR/vestige"
  elif command -v vestige >/dev/null 2>&1; then
    VESTIGE_BIN="$(command -v vestige)"
  fi
fi

if [ -z "$VESTIGE_BIN" ] || [ ! -x "$VESTIGE_BIN" ]; then
  echo "[vestige] error: 'vestige' binary not found. Install via scripts/install.sh first." >&2
  exit 1
fi

exec "$VESTIGE_BIN" init --guard "$@"
