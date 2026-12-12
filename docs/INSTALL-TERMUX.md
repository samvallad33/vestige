# Android (Termux) Installation

> Updated for Vestige `v7.2.1`. Prebuilt `aarch64-linux-android` release archives are published on every GitHub Release with SHA-256 verification. You can also build from source inside Termux.

Vestige runs on Android inside [Termux](https://termux.dev) without an embedding model, ONNX Runtime, or external cloud API.

## Quick install from prebuilt `v7.2.1` release archive

```bash
pkg install curl tar coreutils
VERSION="v7.2.1"
ARCHIVE="vestige-mcp-aarch64-linux-android.tar.gz"
BASE="https://github.com/samvallad33/vestige/releases/download/${VERSION}/${ARCHIVE}"

curl -fsSL "$BASE" -o "$ARCHIVE"
curl -fsSL "${BASE}.sha256" -o "${ARCHIVE}.sha256"
sha256sum -c "${ARCHIVE}.sha256"

tar -xzf "$ARCHIVE" -C "$PREFIX/bin"
chmod 755 "$PREFIX/bin/vestige-mcp" "$PREFIX/bin/vestige-hook" "$PREFIX/bin/vestige-upgrade"
vestige-mcp --version
```

The verified `v7.2.1` archive ships `vestige-mcp`, `vestige-hook`, and `vestige-upgrade` compiled for `aarch64-linux-android` linking only `libc`, `libm`, `libdl`, and `liblog`.

## What you get in this build

The same Strata engine as desktop builds, compiled without `codebase-git`: the hash-chained Strata log, pre-execution safety gate and receipts, `recall` by exact handle, `causal_walk`, GhostLink, intentions, backups, and the local dashboard.

## What this build leaves out

- **Git history for the `codebase` tool.** libgit2 requires OpenSSL and libssh2, so the Android target omits the `codebase-git` feature and reports git history as unavailable instead of failing.

## Build from source in Termux

Termux packages a native Rust toolchain for `aarch64-linux-android`, so a cross-compiler is unnecessary.

```bash
pkg install rust clang cmake make pkg-config git
git clone https://github.com/samvallad33/vestige.git
cd vestige
cargo build --release -p vestige-mcp --no-default-features
cargo build --release -p vestige-hook -p vestige-upgrade
install -m 755 target/release/vestige-mcp target/release/vestige target/release/vestige-hook target/release/vestige-restore target/release/vestige-upgrade "$PREFIX/bin/"
```

## Verify and connect an MCP client

```bash
vestige-mcp --version
```

Expected output starts with `vestige-mcp 7.2.1`. Connect an MCP client with:

```json
{
  "mcpServers": {
    "vestige": { "command": "vestige-mcp" }
  }
}
```

To verify the Strata log offline while no server holds the store, run `vestige strata-verify <data-dir>`.

## Data location

Vestige stores its data in a per-user data directory. Override it with `VESTIGE_DATA_DIR` or `--data-dir`. See [STORAGE.md](STORAGE.md) for layout details.
