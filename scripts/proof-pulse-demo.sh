#!/usr/bin/env sh
# Run an isolated rehearsal of the pure-Rust Vestige runtime setup (`vestige init`).
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
DEMO_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/vestige-proof-pulse.XXXXXX")"
cleanup() { rm -rf "$DEMO_ROOT"; }
trap cleanup EXIT HUP INT TERM

VESTIGE_SRC=""
for cand in "$ROOT/target/release/vestige" "$ROOT/target/debug/vestige" "$(command -v vestige 2>/dev/null || true)"; do
  if [ -n "$cand" ] && [ -x "$cand" ]; then
    VESTIGE_SRC="$cand"
    break
  fi
done
if [ -z "$VESTIGE_SRC" ]; then
  printf '%s\n' "Build vestige first: cargo build -p vestige-mcp --bin vestige --bin vestige-mcp && cargo build -p vestige-hook" >&2
  exit 1
fi

BIN_DIR="$(dirname "$VESTIGE_SRC")"
mkdir -p "$DEMO_ROOT/.vestige/bin" "$DEMO_ROOT/.config/opencode" "$DEMO_ROOT/.claude"
for b in vestige vestige-mcp vestige-hook; do
  if [ -x "$BIN_DIR/$b" ]; then
    cp "$BIN_DIR/$b" "$DEMO_ROOT/.vestige/bin/$b"
    chmod 755 "$DEMO_ROOT/.vestige/bin/$b"
  fi
done

cat > "$DEMO_ROOT/.config/opencode/opencode.json" <<'EOF'
{
  "mcp": {
    "another-local-tool": {
      "type": "local",
      "command": ["/usr/local/bin/another-local-tool"],
      "enabled": true
    }
  }
}
EOF

HOME="$DEMO_ROOT" \
PATH="$DEMO_ROOT/.vestige/bin:/usr/bin:/bin" \
"$DEMO_ROOT/.vestige/bin/vestige" --data-dir "$DEMO_ROOT/.vestige/store" init --home "$DEMO_ROOT" --guard

printf '\n  Demo fixture complete: temporary HOME at %s will now be removed.\n' "$DEMO_ROOT"
