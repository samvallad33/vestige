#!/usr/bin/env bash
# Fail if a Linux ELF requires glibc newer than Ubuntu 22.04 (2.35) or
# libstdc++ newer than GCC 12 / Ubuntu 22.04 (GLIBCXX_3.4.30).
#
# Debian 12 is glibc 2.36 / GLIBCXX_3.4.30, so the 22.04 ceiling is the
# floor that covers both. Supports native and cross-compiled x86_64/aarch64 ELFs.
set -euo pipefail

usage() {
  echo "Usage: $0 <path-to-elf>" >&2
  exit 2
}

[[ $# -eq 1 ]] || usage
BIN=$1
[[ -f "$BIN" ]] || { echo "error: not a file: $BIN" >&2; exit 2; }

OBJDUMP_BIN=""
if command -v readelf >/dev/null 2>&1 && readelf -h "$BIN" 2>/dev/null | grep -qE 'Machine:\s+AArch64'; then
  if command -v aarch64-linux-gnu-objdump >/dev/null 2>&1; then
    OBJDUMP_BIN="aarch64-linux-gnu-objdump"
  elif command -v llvm-objdump >/dev/null 2>&1; then
    OBJDUMP_BIN="llvm-objdump"
  fi
fi
if [[ -z "$OBJDUMP_BIN" ]]; then
  if command -v objdump >/dev/null 2>&1; then
    OBJDUMP_BIN="objdump"
  elif command -v llvm-objdump >/dev/null 2>&1; then
    OBJDUMP_BIN="llvm-objdump"
  else
    echo "error: objdump or llvm-objdump is required (binutils)" >&2
    exit 2
  fi
fi

MAX_GLIBC=2.35
MAX_GLIBCXX=3.4.30

version_gt() {
  local a=$1 b=$2
  [[ "$a" != "$b" && "$(printf '%s\n%s\n' "$a" "$b" | sort -V | tail -1)" == "$a" ]]
}

if ! dynsyms=$("$OBJDUMP_BIN" -T "$BIN"); then
  echo "error: $OBJDUMP_BIN -T failed to inspect $BIN" >&2
  exit 1
fi

glibc_versions=$(printf '%s\n' "$dynsyms" \
  | grep -oE 'GLIBC_[0-9]+\.[0-9]+(\.[0-9]+)?' \
  | sed 's/^GLIBC_//' \
  | sort -uV || true)
glibcxx_versions=$(printf '%s\n' "$dynsyms" \
  | grep -oE 'GLIBCXX_[0-9]+\.[0-9]+(\.[0-9]+)?' \
  | sed 's/^GLIBCXX_//' \
  | sort -uV || true)

failed=0

echo "glibc versions referenced by $(basename "$BIN") (via $OBJDUMP_BIN):"
if [[ -z "$glibc_versions" ]]; then
  echo "  (none)"
else
  while IFS= read -r ver; do
    echo "  GLIBC_$ver"
    if version_gt "$ver" "$MAX_GLIBC"; then
      echo "error: $BIN requires GLIBC_$ver (Ubuntu 22.04 / Debian 12 ceiling is $MAX_GLIBC)" >&2
      failed=1
    fi
  done <<< "$glibc_versions"
fi

echo "GLIBCXX versions referenced by $(basename "$BIN"):"
if [[ -z "$glibcxx_versions" ]]; then
  echo "  (none)"
else
  while IFS= read -r ver; do
    echo "  GLIBCXX_$ver"
    if version_gt "$ver" "$MAX_GLIBCXX"; then
      echo "error: $BIN requires GLIBCXX_$ver (Ubuntu 22.04 / Debian 12 ceiling is $MAX_GLIBCXX)" >&2
      failed=1
    fi
  done <<< "$glibcxx_versions"
fi

if [[ "$failed" -ne 0 ]]; then
  echo "dynamic NEEDED libraries:" >&2
  "$OBJDUMP_BIN" -p "$BIN" | awk '/NEEDED/ {print "  "$2}' >&2 || true
  exit 1
fi

echo "ok: $(basename "$BIN") stays within glibc $MAX_GLIBC / GLIBCXX $MAX_GLIBCXX"
