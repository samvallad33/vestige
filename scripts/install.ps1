# Install Vestige release binaries on Windows x64 (and ARM64 via Prism) without npm.
# Usage: powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/install.ps1 | iex"
$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Repo = "samvallad33/vestige"
$InstallDir = if ($env:VESTIGE_INSTALL_DIR) { $env:VESTIGE_INSTALL_DIR } else { Join-Path $env:USERPROFILE ".local\bin" }
$Version = if ($env:VESTIGE_VERSION) { $env:VESTIGE_VERSION } else { "" }
$Archive = "vestige-mcp-x86_64-pc-windows-msvc.zip"

if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") {
    Write-Host "Detected Windows ARM64: installing x64 release binaries (runs via Windows Prism)."
}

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

    Write-Host "Downloading Vestige for Windows..."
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

    Stop-Process -Name vestige-mcp,vestige-hook -Force -ErrorAction SilentlyContinue
    @("$env:USERPROFILE\.vestige", "$env:LOCALAPPDATA\vestige") |
        Where-Object { Test-Path $_ } |
        ForEach-Object {
            Get-ChildItem -Path $_ -Recurse -Filter "pending_post" -Directory -ErrorAction SilentlyContinue |
                ForEach-Object {
                    Remove-Item "$($_.FullName)\*.jsonl" -Force -ErrorAction SilentlyContinue
                    Remove-Item "$($_.FullName)\.replay.lock" -Force -ErrorAction SilentlyContinue
                }
        }

    Get-ChildItem -Path $InstallDir -Filter "*.old.*" -ErrorAction SilentlyContinue | ForEach-Object {
        Remove-Item -Path $_.FullName -Force -ErrorAction SilentlyContinue
    }

    $Binaries = @(
        "vestige-mcp.exe",
        "vestige.exe",
        "vestige-hook.exe",
        "vestige-restore.exe",
        "vestige-upgrade.exe"
    )
    $SwapTag = [System.Guid]::NewGuid().ToString("N").Substring(0, 8)
    foreach ($Bin in $Binaries) {
        $Src = Join-Path $StageDir $Bin
        if (-not (Test-Path $Src)) {
            throw "Release archive is missing $Bin"
        }
        $Dest = Join-Path $InstallDir $Bin
        if (Test-Path $Dest) {
            try {
                Copy-Item -Path $Src -Destination $Dest -Force
            } catch {
                $OldPath = "$Dest.old.$SwapTag"
                Move-Item -Path $Dest -Destination $OldPath -Force
                Copy-Item -Path $Src -Destination $Dest -Force
                Remove-Item -Path $OldPath -Force -ErrorAction SilentlyContinue
            }
        } else {
            Copy-Item -Path $Src -Destination $Dest -Force
        }
    }

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $PathParts = if ($UserPath) { $UserPath -split ';' | Where-Object { $_ -ne '' } } else { @() }
    $AlreadyInUserPath = $false
    foreach ($Part in $PathParts) {
        if ($Part.TrimEnd('\').Equals($InstallDir.TrimEnd('\'), [System.StringComparison]::OrdinalIgnoreCase)) {
            $AlreadyInUserPath = $true
            break
        }
    }
    if (-not $AlreadyInUserPath) {
        $NewUserPath = if ($UserPath) { "$UserPath;$InstallDir" } else { $InstallDir }
        [Environment]::SetEnvironmentVariable("Path", $NewUserPath, "User")
        Write-Host "Added $InstallDir to your User PATH."
    }

    $SessionParts = if ($env:PATH) { $env:PATH -split ';' | Where-Object { $_ -ne '' } } else { @() }
    $InSessionPath = $false
    foreach ($Part in $SessionParts) {
        if ($Part.TrimEnd('\').Equals($InstallDir.TrimEnd('\'), [System.StringComparison]::OrdinalIgnoreCase)) {
            $InSessionPath = $true
            break
        }
    }
    if (-not $InSessionPath) {
        $env:PATH = "$InstallDir;$env:PATH"
    }

    $AllHooks = @(Get-Command vestige-hook -All -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -Unique)
    $ExpectedHook = Join-Path $InstallDir "vestige-hook.exe"
    if ($AllHooks.Count -gt 1 -and -not $AllHooks[0].Equals($ExpectedHook, [System.StringComparison]::OrdinalIgnoreCase)) {
        Write-Warning "Another vestige-hook at $($AllHooks[0]) shadows $ExpectedHook. Remove the older install (e.g. Scoop/Cargo) so hooks use the new version."
    }

    & (Join-Path $InstallDir "vestige-mcp.exe") --version
    if ($LASTEXITCODE -ne 0) { throw "vestige-mcp.exe --version failed with exit code $LASTEXITCODE" }
    Write-Host "Installed Vestige in $InstallDir"

    if ($env:VESTIGE_SKIP_INIT -eq "1") {
        Write-Host "Skipped client setup (VESTIGE_SKIP_INIT=1). Run: vestige init --guard"
    } else {
        Write-Host "Wiring MCP clients, hooks, and Native Rust Gate..."
        & (Join-Path $InstallDir "vestige.exe") init --guard
        if ($LASTEXITCODE -ne 0) { throw "vestige.exe init --guard failed with exit code $LASTEXITCODE" }
        & (Join-Path $InstallDir "vestige.exe") health *> $null
        if ($LASTEXITCODE -eq 0) {
            Write-Host "Self-check passed: Strata store healthy."
        }
        Write-Host "Done. Restart any open editor once so MCP picks up the new Vestige binaries."
    }
} finally {
    if (Test-Path $WorkDir) {
        Remove-Item -Path $WorkDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
