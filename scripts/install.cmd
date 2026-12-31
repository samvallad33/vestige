@echo off
setlocal
REM Install Vestige on Windows from Command Prompt (bypasses Restricted PowerShell ExecutionPolicy).
REM Usage: curl -fsSL https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/install.cmd -o install.cmd && install.cmd && del install.cmd

set "PS_SCRIPT=%TEMP%\vestige-install-%RANDOM%.ps1"
curl -fsSL "https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/install.ps1" -o "%PS_SCRIPT%"
if errorlevel 1 (
  echo vestige install: failed to download install.ps1 1>&2
  exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%PS_SCRIPT%"
set "RC=%ERRORLEVEL%"
del /f /q "%PS_SCRIPT%" >nul 2>&1
exit /b %RC%
