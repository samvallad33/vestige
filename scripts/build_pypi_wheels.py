#!/usr/bin/env python3
"""Build PEP 425 platform-specific binary wheels for vestige-mcp from GitHub Release assets.

Uses Python standard library only. Downloads each verified vX.Y.Z GitHub Release
archive and its .sha256 sidecar, verifies exact SHA-256 equality, and packages all
five native binaries into a wheel embedding `mcp-name: io.github.samvallad33/vestige`
for Official MCP Registry PyPI ownership verification.
"""

import argparse
import base64
import hashlib
import io
from pathlib import Path
import re
import tarfile
import urllib.request
import zipfile


PACKAGE_NAME = "vestige-mcp"
DIST_NAME = "vestige_mcp"
MCP_SERVER_NAME = "io.github.samvallad33/vestige"
BINARIES = ("vestige-mcp", "vestige", "vestige-hook", "vestige-restore", "vestige-upgrade")

PLATFORMS = [
    ("x86_64-pc-windows-msvc", "win_amd64", "zip", True),
    ("aarch64-apple-darwin", "macosx_11_0_arm64", "tar.gz", False),
    ("x86_64-apple-darwin", "macosx_10_12_x86_64", "tar.gz", False),
    ("x86_64-unknown-linux-gnu", "manylinux_2_35_x86_64", "tar.gz", False),
    ("aarch64-unknown-linux-gnu", "manylinux_2_35_aarch64", "tar.gz", False),
]

LAUNCHER_SOURCE = """import os
from pathlib import Path
import subprocess
import sys


def _run(binary_name: str) -> None:
    suffix = ".exe" if os.name == "nt" else ""
    bin_path = Path(__file__).resolve().parent / "bin" / f"{binary_name}{suffix}"
    if not bin_path.is_file():
        raise SystemExit(f"vestige-mcp: bundled binary not found: {bin_path}")
    args = [str(bin_path), *sys.argv[1:]]
    if os.name == "nt":
        raise SystemExit(subprocess.call(args))
    os.execv(str(bin_path), args)


def main_vestige_mcp() -> None:
    _run("vestige-mcp")


def main_vestige() -> None:
    _run("vestige")


def main_vestige_hook() -> None:
    _run("vestige-hook")


def main_vestige_restore() -> None:
    _run("vestige-restore")


def main_vestige_upgrade() -> None:
    _run("vestige-upgrade")
"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def record_hash(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={encoded}"


def download_to(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "vestige-wheel-builder/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        dest.write_bytes(resp.read())


def verify_sha256(archive: Path, checksum_file: Path) -> None:
    parts = checksum_file.read_text(encoding="utf-8").strip().split()
    if len(parts) < 1 or not re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
        raise ValueError(f"Malformed checksum file: {checksum_file}")
    expected = parts[0].lower()
    actual = sha256_bytes(archive.read_bytes())
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {archive.name}: expected {expected}, got {actual}")


def extract_binaries(archive: Path, ext: str, is_windows: bool) -> dict[str, bytes]:
    expected = {f"{name}.exe" if is_windows else name for name in BINARIES}
    found: dict[str, bytes] = {}
    if ext == "zip":
        with zipfile.ZipFile(archive, "r") as zf:
            for info in zf.infolist():
                name = Path(info.filename).name
                if name in expected:
                    found[name] = zf.read(info)
    else:
        with tarfile.open(archive, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if name in expected:
                    stream = tf.extractfile(member)
                    if stream is not None:
                        found[name] = stream.read()
    missing = expected - set(found)
    if missing:
        raise ValueError(f"{archive.name} is missing expected binaries: {sorted(missing)}")
    return found


def add_zip_file(zf: zipfile.ZipFile, arcname: str, data: bytes, mode: int = 0o644) -> tuple[str, str, int]:
    info = zipfile.ZipInfo(arcname, date_time=(2026, 12, 10, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = (mode & 0xFFFF) << 16
    zf.writestr(info, data)
    return (arcname, record_hash(data), len(data))


def build_wheel(version: str, plat_tag: str, binaries: dict[str, bytes], out_dir: Path) -> Path:
    wheel_name = f"{DIST_NAME}-{version}-py3-none-{plat_tag}.whl"
    wheel_path = out_dir / wheel_name
    dist_info = f"{DIST_NAME}-{version}.dist-info"

    metadata = (
        f"Metadata-Version: 2.1\n"
        f"Name: {PACKAGE_NAME}\n"
        f"Version: {version}\n"
        f"Summary: Local Rust safety kernel, signed audit log, and deterministic memory for AI coding agents.\n"
        f"Home-page: https://github.com/samvallad33/vestige\n"
        f"Author: Sam Valladares\n"
        f"License: AGPL-3.0-only\n"
        f"Project-URL: Homepage, https://github.com/samvallad33/vestige\n"
        f"Project-URL: Repository, https://github.com/samvallad33/vestige\n"
        f"Requires-Python: >=3.11\n"
        f"Description-Content-Type: text/markdown\n"
        f"\n"
        f"# Vestige MCP Server\n"
        f"\n"
        f"Local Rust safety kernel, 102 pre-execution command guardrails, signed BLAKE3 audit log, and deterministic cross-session memory for AI coding agents.\n"
        f"\n"
        f"mcp-name: {MCP_SERVER_NAME}\n"
    ).encode("utf-8")

    wheel_meta = (
        f"Wheel-Version: 1.0\n"
        f"Generator: vestige-build-pypi-wheels\n"
        f"Root-Is-Purelib: false\n"
        f"Tag: py3-none-{plat_tag}\n"
    ).encode("utf-8")

    entry_points = (
        "[console_scripts]\n"
        "vestige-mcp = vestige_mcp._launcher:main_vestige_mcp\n"
        "vestige = vestige_mcp._launcher:main_vestige\n"
        "vestige-hook = vestige_mcp._launcher:main_vestige_hook\n"
        "vestige-restore = vestige_mcp._launcher:main_vestige_restore\n"
        "vestige-upgrade = vestige_mcp._launcher:main_vestige_upgrade\n"
    ).encode("utf-8")

    init_py = f'__version__ = "{version}"\n'.encode("utf-8")
    launcher_py = LAUNCHER_SOURCE.encode("utf-8")

    records: list[tuple[str, str, int]] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        records.append(add_zip_file(zf, f"{DIST_NAME}/__init__.py", init_py, 0o644))
        records.append(add_zip_file(zf, f"{DIST_NAME}/_launcher.py", launcher_py, 0o644))
        for bin_name in sorted(binaries):
            records.append(add_zip_file(zf, f"{DIST_NAME}/bin/{bin_name}", binaries[bin_name], 0o755))
        records.append(add_zip_file(zf, f"{dist_info}/METADATA", metadata, 0o644))
        records.append(add_zip_file(zf, f"{dist_info}/WHEEL", wheel_meta, 0o644))
        records.append(add_zip_file(zf, f"{dist_info}/entry_points.txt", entry_points, 0o644))

        buf = io.StringIO()
        for path, digest, size in records:
            buf.write(f"{path},{digest},{size}\n")
        buf.write(f"{dist_info}/RECORD,,\n")
        add_zip_file(zf, f"{dist_info}/RECORD", buf.getvalue().encode("utf-8"), 0o644)

    return wheel_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="Release version without leading v (e.g. 7.2.1)")
    parser.add_argument("--out-dir", type=Path, default=Path("dist/wheels"))
    parser.add_argument("--repo", default="samvallad33/vestige")
    parser.add_argument("--assets-dir", type=Path, default=None)
    args = parser.parse_args()

    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", args.version):
        raise SystemExit("version must have the form X.Y.Z")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.assets_dir or (args.out_dir / "_assets")
    cache_dir.mkdir(parents=True, exist_ok=True)

    for target, plat_tag, ext, is_windows in PLATFORMS:
        archive_name = f"vestige-mcp-{target}.{ext}"
        archive_path = cache_dir / archive_name
        checksum_path = cache_dir / f"{archive_name}.sha256"
        base_url = f"https://github.com/{args.repo}/releases/download/v{args.version}/{archive_name}"
        if not archive_path.is_file():
            print(f"Downloading {archive_name}...")
            download_to(base_url, archive_path)
        if not checksum_path.is_file():
            download_to(f"{base_url}.sha256", checksum_path)
        verify_sha256(archive_path, checksum_path)
        binaries = extract_binaries(archive_path, ext, is_windows)
        whl = build_wheel(args.version, plat_tag, binaries, args.out_dir)
        print(f"Built {whl} ({whl.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
