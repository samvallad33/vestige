# Install Vestige release binaries on Windows x64 without npm.
# Usage: irm https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/install.ps1 | iex
$ErrorActionPreference = "Stop"

$Repo = "samvallad33/vestige"
$InstallDir = if ($env:VESTIGE_INSTALL_DIR) { $env:VESTIGE_INSTALL_DIR } else { Join-Path $env:USERPROFILE ".local\bin" }
$Version = if ($env:VESTIGE_VERSION) { $env:VESTIGE_VERSION } else { "" }
$Archive = "vestige-mcp-x86_64-pc-windows-msvc.zip"

if ($Version) {
    $Tag = if ($Version.StartsWith("v")) { $Version } else { "v$Version" }
    $BaseUrl = "https://github.com/$Repo/releases/download/$Tag/$Archive"
} else {
    $BaseUrl = "https://github.com/$Repo/releases/latest/download/$Archive"
}

$WorkDir = Join-Path ([System.IO.Path]::GetTempPath()) ("vestige-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $WorkDir -Force | Out-Null

try {
    $ArchivePath = Join-Path $WorkDir $Archive
    $ChecksumPath = Join-Path $WorkDir "$Archive.sha256"

    Write-Host "Downloading Vestige for Windows x64..."
    Invoke-WebRequest -Uri $BaseUrl -OutFile $ArchivePath -UseBasicParsing
    Invoke-WebRequest -Uri "$BaseUrl.sha256" -OutFile $ChecksumPath -UseBasicParsing

    $ExpectedLine = (Get-Content -Path $ChecksumPath -Raw).Trim()
    $ExpectedHash = ($ExpectedLine -split '\s+')[0].ToLowerInvariant()
    if ($ExpectedHash -notmatch '^[0-9a-f]{64}$') {
        throw "Invalid SHA-256 checksum file format: $ExpectedLine"
    }

    $ActualHash = (Get-FileHash -Path $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($ActualHash -ne $ExpectedHash) {
        throw "SHA-256 mismatch for $Archive. Expected $ExpectedHash, got $ActualHash"
    }

    $StageDir = Join-Path $WorkDir "stage"
    Expand-Archive -Path $ArchivePath -DestinationPath $StageDir -Force
    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null

    $Binaries = @(
        "vestige-mcp.exe",
        "vestige.exe",
        "vestige-hook.exe",
        "vestige-restore.exe",
        "vestige-upgrade.exe"
    )
    foreach ($Bin in $Binaries) {
        $Src = Join-Path $StageDir $Bin
        if (-not (Test-Path $Src)) {
            throw "Release archive is missing $Bin"
        }
        Copy-Item -Path $Src -Destination (Join-Path $InstallDir $Bin) -Force
    }

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $PathParts = if ($UserPath) { $UserPath -split ';' | Where-Object { $_ -ne '' } } else { @() }
    $AlreadyInPath = $false
    foreach ($Part in $PathParts) {
        if ($Part.TrimEnd('\').Equals($InstallDir.TrimEnd('\'), [System.StringComparison]::OrdinalIgnoreCase)) {
            $AlreadyInPath = $true
            break
        }
    }
    if (-not $AlreadyInPath) {
        $NewUserPath = if ($UserPath) { "$UserPath;$InstallDir" } else { $InstallDir }
        [Environment]::SetEnvironmentVariable("Path", $NewUserPath, "User")
        $env:PATH = "$env:PATH;$InstallDir"
        Write-Host "Added $InstallDir to your User PATH."
    }

    & (Join-Path $InstallDir "vestige-mcp.exe") --version
    Write-Host "Installed Vestige in $InstallDir"
} finally {
    if (Test-Path $WorkDir) {
        Remove-Item -Path $WorkDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
