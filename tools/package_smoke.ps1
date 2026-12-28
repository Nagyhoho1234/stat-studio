<#
.SYNOPSIS
  Smoke test of the staged StatStudio install with a stripped PATH.

.DESCRIPTION
  Deletes any prior -StageDir, runs `cmake --install <BuildDir> --prefix <StageDir>`,
  verifies the expected staged files exist, and executes `statcli.exe self-test`
  and `StatStudio.exe --self-test` (with QT_QPA_PLATFORM=offscreen) while PATH is
  stripped to C:\Windows\System32;C:\Windows so any missing Qt/vcpkg/MSVC DLL
  fails immediately.

.PARAMETER BuildDir
  CMake build directory (default: C:\statistics\build\msvc-local).
.PARAMETER StageDir
  Target staging directory to install into (default: C:\statistics\build\stage).
#>
[CmdletBinding()]
param(
    [string]$BuildDir = 'C:\statistics\build\msvc-local',
    [string]$StageDir = 'C:\statistics\build\stage'
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2

# Suppress modal loader/crash dialogs so a missing DLL terminates with 0xC0000135
# instead of blocking the script. Child processes inherit the error mode.
if (-not ('StSmoke.Native' -as [type])) {
    Add-Type -Namespace StSmoke -Name Native -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetErrorMode(uint uMode);
'@
}
[void][StSmoke.Native]::SetErrorMode(0x8003)   # SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX

function Format-ExitCode([int]$code) {
    $u = [int]$code
    $name = switch ($u) {
        0xC0000135 { 'missing DLL' }
        0xC0000139 { 'DLL entry point not found' }
        0xC000007B { 'bad DLL image' }
        0xC0000142 { 'DLL initialisation failed' }
        0xC0000005 { 'access violation' }
        0xC0000409 { 'fail-fast' }
        default { '' }
    }
    if ($name) { return ('0x{0:X8} ({1})' -f $u, $name) }
    return [string]$code
}

# ---- 1. Clean & stage install -----------------------------------------------
if (Test-Path -LiteralPath $StageDir) {
    Write-Host "[smoke] Removing prior stage dir: $StageDir"
    Remove-Item -LiteralPath $StageDir -Recurse -Force
}

Write-Host "[smoke] Installing $BuildDir -> $StageDir"
& cmake --install $BuildDir --prefix $StageDir
if ($LASTEXITCODE -ne 0) {
    throw "cmake --install failed with exit code $(Format-ExitCode $LASTEXITCODE)"
}

# ---- 2. Verify expected staged files ----------------------------------------
$expected = @(
    'bin\statcli.exe',
    'bin\StatStudio.exe',
    'bin\platforms\qoffscreen.dll',
    'docs\SPEC_CATALOG.json'
)
$missing = @()
foreach ($rel in $expected) {
    $full = Join-Path $StageDir $rel
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        $missing += $rel
    }
}
if ($missing.Count -gt 0) {
    throw "Missing expected staged files: $($missing -join ', ')"
}

# ---- 3. Run self-tests under stripped PATH ----------------------------------
$statcli = Join-Path $StageDir 'bin\statcli.exe'
$gui     = Join-Path $StageDir 'bin\StatStudio.exe'

$origPath       = $env:PATH
$origQtPlatform = $env:QT_QPA_PLATFORM
$cliExit = -1
$guiExit = -1

try {
    $env:PATH = 'C:\Windows\System32;C:\Windows'

    Write-Host '[smoke] Running statcli.exe self-test (stripped PATH)...'
    & $statcli self-test
    $cliExit = [int]$LASTEXITCODE
    if ($cliExit -ne 0) {
        throw "statcli.exe self-test failed with exit code $(Format-ExitCode $cliExit)"
    }

    Write-Host '[smoke] Running StatStudio.exe --self-test (stripped PATH, offscreen)...'
    $env:QT_QPA_PLATFORM = 'offscreen'
    & $gui --self-test
    $guiExit = [int]$LASTEXITCODE
    if ($guiExit -ne 0) {
        throw "StatStudio.exe --self-test failed with exit code $(Format-ExitCode $guiExit)"
    }
}
finally {
    $env:PATH = $origPath
    if ($null -eq $origQtPlatform) {
        Remove-Item Env:\QT_QPA_PLATFORM -ErrorAction SilentlyContinue
    } else {
        $env:QT_QPA_PLATFORM = $origQtPlatform
    }
}

# ---- 4. Summary -------------------------------------------------------------
$files = Get-ChildItem -LiteralPath $StageDir -Recurse -File
$totalFiles = $files.Count
$totalBytes = ($files | Measure-Object -Property Length -Sum).Sum
$totalMB = [math]::Round(($totalBytes / 1MB), 2)

Write-Host ''
Write-Host '=== StatStudio Package Smoke Test: PASS ==='
Write-Host "  Stage dir          : $StageDir"
Write-Host "  Total staged files : $totalFiles"
Write-Host "  Total staged size  : $totalMB MB"
Write-Host "  statcli self-test  : exit $(Format-ExitCode $cliExit)"
Write-Host "  StatStudio self-test: exit $(Format-ExitCode $guiExit)"
exit 0
