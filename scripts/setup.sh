#!/usr/bin/env sh
# Configure the locally installed pure-Rust Vestige runtime across detected MCP/IDE clients.
# Usage: curl -fsSL https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/setup.sh | sh
# Flags: curl -fsSL https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/setup.sh | sh -s -- --dry-run
set -eu

REPO="samvallad33/vestige"
INSTALL_DIR="${VESTIGE_INSTALL_DIR:-$HOME/.local/bin}"

fail() { printf '%s\n' "vestige setup: $*" >&2; exit 1; }

vestige_bin="${VESTIGE_BIN_PATH:-$INSTALL_DIR/vestige}"
if [ ! -x "$vestige_bin" ] && command -v vestige >/dev/null 2>&1; then
  vestige_bin="$(command -v vestige)"
fi
[ -x "$vestige_bin" ] || fail "vestige CLI is not installed at $vestige_bin; install it first with https://github.com/${REPO}#install"

exec "$vestige_bin" init --guard "$@"
