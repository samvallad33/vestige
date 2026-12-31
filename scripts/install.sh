#!/usr/bin/env sh
# Install Vestige release binaries on macOS or Linux without npm.
# Usage: curl -fsSL https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/install.sh | sh
set -eu

REPO="samvallad33/vestige"
INSTALL_DIR="${VESTIGE_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${VESTIGE_VERSION:-}"

fail() { printf '%s\n' "vestige install: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || fail "requires $1"; }

need curl
need tar
OS_NAME="$(uname -s)"
case "$OS_NAME" in
  Darwin)
    case "$(uname -m)" in
      arm64|aarch64) target="aarch64-apple-darwin" ;;
      x86_64) target="x86_64-apple-darwin" ;;
      *) fail "unsupported macOS architecture: $(uname -m)" ;;
    esac
    ;;
  Linux)
    case "$(uname -m)" in
      x86_64|amd64) target="x86_64-unknown-linux-gnu" ;;
      aarch64|arm64) target="aarch64-unknown-linux-gnu" ;;
      *) fail "unsupported Linux architecture: $(uname -m)" ;;
    esac
    ;;
  *) fail "supported systems are macOS and Linux" ;;
esac

archive="vestige-mcp-${target}.tar.gz"
if [ -n "$VERSION" ]; then
  case "$VERSION" in
    v*) tag="$VERSION" ;;
    *) tag="v$VERSION" ;;
  esac
  base="https://github.com/${REPO}/releases/download/${tag}/${archive}"
else
  base="https://github.com/${REPO}/releases/latest/download/${archive}"
fi

workdir="$(mktemp -d "${TMPDIR:-/tmp}/vestige-install.XXXXXX")"
cleanup() { rm -rf "$workdir"; }
trap cleanup EXIT HUP INT TERM

printf '%s\n' "Downloading Vestige for ${target}..."
curl --fail --location --silent --show-error "$base" --output "$workdir/$archive"
curl --fail --location --silent --show-error "${base}.sha256" --output "$workdir/${archive}.sha256"

(
  cd "$workdir"
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -c "${archive}.sha256"
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c "${archive}.sha256"
  else
    fail "requires shasum or sha256sum to verify the release"
  fi
)

stage="$workdir/stage"
mkdir -p "$stage" "$INSTALL_DIR"
tar -xzf "$workdir/$archive" -C "$stage"

pkill -x vestige-mcp >/dev/null 2>&1 || true
find "${HOME}/.vestige" "${XDG_DATA_HOME:-$HOME/.local/share}/vestige" -type d -name pending_post 2>/dev/null | while IFS= read -r spool_dir; do
  rm -f "$spool_dir"/*.jsonl "$spool_dir/.replay.lock" 2>/dev/null || true
done

for binary in vestige-mcp vestige vestige-hook vestige-restore vestige-upgrade; do
  [ -f "$stage/$binary" ] || fail "release archive is missing $binary"
  tmp_dest="$INSTALL_DIR/.${binary}.tmp.$$"
  install -m 755 "$stage/$binary" "$tmp_dest"
  mv -f "$tmp_dest" "$INSTALL_DIR/$binary"
  if [ "$OS_NAME" = "Darwin" ] && command -v xattr >/dev/null 2>&1; then
    xattr -dr com.apple.quarantine "$INSTALL_DIR/$binary" >/dev/null 2>&1 || true
  fi
done

cat > "$INSTALL_DIR/env" <<ENVEOF
#!/bin/sh
case ":\${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *) export PATH="${INSTALL_DIR}:\${PATH}" ;;
esac
ENVEOF
chmod 644 "$INSTALL_DIR/env"

cat > "$INSTALL_DIR/env.fish" <<FISHEOF
if not contains "${INSTALL_DIR}" \$PATH
    set -gx PATH "${INSTALL_DIR}" \$PATH
end
FISHEOF
chmod 644 "$INSTALL_DIR/env.fish"

add_profile_line() {
  rc_file="$1"
  line="$2"
  if [ -f "$rc_file" ]; then
    if ! grep -Fqs "$line" "$rc_file"; then
      printf '\n%s\n' "$line" >> "$rc_file"
    fi
  fi
}

if [ "${VESTIGE_NO_MODIFY_PATH:-0}" != "1" ]; then
  env_line=". \"${INSTALL_DIR}/env\""
  add_profile_line "$HOME/.zshrc" "$env_line"
  add_profile_line "$HOME/.bashrc" "$env_line"
  add_profile_line "$HOME/.profile" "$env_line"
  if [ -d "$HOME/.config/fish" ]; then
    mkdir -p "$HOME/.config/fish/conf.d"
    printf 'source "%s/env.fish"\n' "$INSTALL_DIR" > "$HOME/.config/fish/conf.d/vestige.fish"
  fi
fi

case ":$PATH:" in
  *":$INSTALL_DIR:"*) ;;
  *)
    export PATH="$INSTALL_DIR:$PATH"
    printf '%s\n' "Added $INSTALL_DIR to your shell profile. Run: . \"$INSTALL_DIR/env\" (or open a new terminal)"
    ;;
esac

resolved_hook="$(command -v vestige-hook 2>/dev/null || true)"
if [ -n "$resolved_hook" ] && [ "$resolved_hook" != "$INSTALL_DIR/vestige-hook" ]; then
  printf '%s\n' "Warning: another vestige-hook at $resolved_hook shadows $INSTALL_DIR/vestige-hook. Remove the older install (e.g. brew/cargo) so hooks use the new version." >&2
fi

"$INSTALL_DIR/vestige-mcp" --version
printf '%s\n' "Installed Vestige in $INSTALL_DIR"

if [ "${VESTIGE_SKIP_INIT:-0}" = "1" ]; then
  printf '%s\n' "Skipped client setup (VESTIGE_SKIP_INIT=1). Run: vestige init --guard"
else
  printf '%s\n' "Wiring MCP clients, hooks, and Native Rust Gate..."
  "$INSTALL_DIR/vestige" init --guard
  "$INSTALL_DIR/vestige" health >/dev/null 2>&1 && printf '%s\n' "Self-check passed: Strata store healthy." || true
  printf '%s\n' "Done. Restart any open editor once so MCP picks up the new Vestige binaries."
fi
