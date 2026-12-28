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
case "$(uname -s)" in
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
for binary in vestige-mcp vestige vestige-hook vestige-restore vestige-upgrade; do
  [ -f "$stage/$binary" ] || fail "release archive is missing $binary"
  tmp_dest="$INSTALL_DIR/.${binary}.tmp.$$"
  install -m 755 "$stage/$binary" "$tmp_dest"
  mv -f "$tmp_dest" "$INSTALL_DIR/$binary"
done

case ":$PATH:" in
  *":$INSTALL_DIR:"*) ;;
  *)
    export PATH="$INSTALL_DIR:$PATH"
    printf '%s\n' "Note: add $INSTALL_DIR to your shell PATH (e.g. export PATH=\"$INSTALL_DIR:\$PATH\")"
    ;;
esac

"$INSTALL_DIR/vestige-mcp" --version
printf '%s\n' "Installed Vestige in $INSTALL_DIR"

if [ "${VESTIGE_SKIP_INIT:-0}" = "1" ]; then
  printf '%s\n' "Skipped client setup (VESTIGE_SKIP_INIT=1). Run: vestige init --guard"
else
  printf '%s\n' "Wiring MCP clients, hooks, and Native Rust Gate..."
  "$INSTALL_DIR/vestige" init --guard
fi
