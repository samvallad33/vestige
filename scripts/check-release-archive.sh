#!/bin/sh
# Fail the release when an archive does not ship vestige-upgrade.
set -eu
archive=${1:?archive path}
case "$archive" in
  *.zip)
    if command -v unzip >/dev/null 2>&1; then
      members=$(unzip -Z1 "$archive")
    elif command -v tar >/dev/null 2>&1; then
      members=$(tar -tf "$archive")
    else
      echo "neither unzip nor tar found to inspect $archive" >&2
      exit 1
    fi
    if ! printf '%s\n' "$members" | tr -d '\r' | grep -qx 'vestige-upgrade.exe'; then
      echo "missing vestige-upgrade.exe in $archive" >&2
      exit 1
    fi
    ;;
  *.tar.gz)
    if ! tar -tzf "$archive" | grep -qx 'vestige-upgrade'; then
      echo "missing vestige-upgrade in $archive" >&2
      exit 1
    fi
    ;;
  *)
    echo "unknown archive type: $archive" >&2
    exit 1
    ;;
esac
