# WinGet Packaging Notes

Vestige is submitted to `microsoft/winget-pkgs` under package identifier `SamValladares.Vestige`, PR `#502871` for `v7.2.2`.

## Automated Updates on Release

To automate WinGet PRs from GitHub Actions after a release tag is published:

1. Configure repository variable `WINGET_PACKAGE_ID` to `SamValladares.Vestige`.
2. Configure repository secret `WINGET_TOKEN` with a GitHub PAT authorized to fork and open PRs on `microsoft/winget-pkgs`.
3. Run `wingetcreate update SamValladares.Vestige --version <X.Y.Z> --urls https://github.com/samvallad33/vestige/releases/download/v<X.Y.Z>/vestige-mcp-x86_64-pc-windows-msvc.zip --submit` on `windows-latest`.

Once `aarch64-pc-windows-msvc` release archives are added to `build-desktop` and `scripts/prepare-release.py`, include both `x64` and `arm64` URLs in the update command.
