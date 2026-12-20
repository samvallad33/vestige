#!/bin/sh
# Fail the release when an archive does not ship vestige-upgrade.
set -eu
archive=${1:?archive path}
case "$archive" in
  *.zip)
    if command -v unzip >/dev/null 2>&1; then
      members=$(unzip -Z1 "$archive")
    elif command -v python3 >/dev/null 2>&1; then
      members=$(python3 -c 'import sys, zipfile; print("\n".join(zipfile.ZipFile(sys.argv[1]).namelist()))' "$archive")
    else
      members=$(python -c 'import sys, zipfile; print("\n".join(zipfile.ZipFile(sys.argv[1]).namelist()))' "$archive")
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
