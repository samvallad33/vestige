# Releasing Vestige

This runbook documents the automated release pipeline in `.github/workflows/release-and-publish.yml`, required secrets and variables, packaging templates under `packaging/`, and the tag-push checklist.

## Release Artifacts

Pushing a `vX.Y.Z` tag triggers `.github/workflows/release-and-publish.yml`:

1. **Preflight:** Validates strict `vX.Y.Z` tag format, manifest version parity via `scripts/prepare-release.py`, zero-reqwest tree, and zero private-cloud references.
2. **Cross-platform builds across 6 targets:**
   - `x86_64-unknown-linux-gnu`
   - `aarch64-unknown-linux-gnu`
   - `x86_64-apple-darwin`
   - `aarch64-apple-darwin`
   - `x86_64-pc-windows-msvc`
   - `aarch64-linux-android` for Termux API 24
3. **Supply-chain security:**
   - Per-archive `.sha256` checksums verified prior to upload.
   - CycloneDX JSON SBOM at `vestige-sbom.cdx.json` generated via SHA-pinned `anchore/sbom-action`.
   - Sigstore and SLSA Build Provenance attestations emitted via SHA-pinned `actions/attest-build-provenance` across all release archives and the SBOM.
4. **Downstream publishing:**
   - Multi-arch OCI container pushed to `ghcr.io/samvallad33/vestige` for `linux/amd64` and `linux/arm64` with OCI and Artifact Hub metadata labels.
   - PEP 425 binary wheels published to PyPI as `vestige-mcp` via trusted publishing with OIDC.
   - Official MCP Registry entry updated as `io.github.samvallad33/vestige`.
   - Zenodo DataCite Concept DOI minted automatically from `CITATION.cff`.

## Collision Rules

- **crates.io:** `vestige-mcp` belongs to `conorluddy/Vestige` and `crates/vestige-mcp/Cargo.toml` sets `publish = false`. Do not publish there. Rust users install via `cargo binstall --git https://github.com/samvallad33/vestige vestige-mcp`.
- **npm:** Unscoped `vestige-mcp` belongs to an unrelated Algorand package. Always publish under `vestige-mcp-server` or a scoped name.
- **Official MCP Registry and directories:** Always identify the project as `samvallad33/vestige` or `io.github.samvallad33/vestige`.

## Optional Downstream Packaging Templates

Templates live under `packaging/`:

- `packaging/homebrew/vestige.rb.tmpl`: Homebrew formula template for `samvallad33/homebrew-tap` and `Homebrew/homebrew-core`.
- `packaging/scoop/vestige.json.tmpl`: Scoop manifest template. `ScoopInstaller/Main` is already merged as `scoop install vestige`.
- `packaging/aur/PKGBUILD.tmpl` and `packaging/aur/.SRCINFO.tmpl`: Arch Linux AUR `vestige-bin`.
- `packaging/winget/README.md`: WinGet update notes for `SamValladares.Vestige`.

### Optional Secrets and Variables for Zero-Touch Downstream Jobs

| Target | Variable | Secret |
| --- | --- | --- |
| Homebrew tap | `HOMEBREW_TAP_REPO` | `HOMEBREW_TAP_TOKEN` |
| Scoop bucket | `SCOOP_BUCKET_REPO` | `SCOOP_BUCKET_TOKEN` |
| WinGet PRs | `WINGET_PACKAGE_ID` | `WINGET_TOKEN` |
| Arch AUR | `AUR_USERNAME`, `AUR_EMAIL` | `AUR_SSH_PRIVATE_KEY` |

## Pre-Release Checklist

1. Bump version across `Cargo.toml`, `package.json`, `server.json`, `CITATION.cff`, `codemeta.json`, `publiccode.yml`, and `.claude-plugin/marketplace.json`.
2. Verify `python3 scripts/prepare-release.py check-version --version X.Y.Z` passes.
3. Confirm all required PR checks on `main` are green, including CodeQL, OSV-Scanner, and Iron Wall gates.
4. Push tag: `git tag vX.Y.Z && git push origin vX.Y.Z`.
5. After `release-and-publish.yml` finishes, verify:
   - `gh attestation verify <archive> --repo samvallad33/vestige`
   - Artifact Hub sync for `c2469de6-2f5d-4b4b-b60e-256de32f6639`
   - Zenodo DOI minted and added to `README.md`
   - OpenSSF Scorecard refresh at `https://securityscorecards.dev/viewer/?uri=github.com/samvallad33/vestige`

## Static musl and Windows ARM64 Notes

Adding `x86_64-unknown-linux-musl`, `aarch64-unknown-linux-musl`, and `aarch64-pc-windows-msvc` requires updating both the `build-desktop` matrix in `.github/workflows/release-and-publish.yml` and `TARGETS` in `scripts/prepare-release.py` along with its Python unit tests. Keep pure-Rust TLS via `rustls` so no dynamic OpenSSL linkage is introduced.
