<#
.SYNOPSIS
  Smoke test of the staged StatStudio install with a stripped PATH.

.DESCRIPTION
  Empties a -StageDir left by an earlier run, runs `cmake --install <BuildDir> --prefix <StageDir>`,
  verifies the expected staged files exist, and executes `statcli.exe self-test`
  and `StatStudio.exe --self-test` (with QT_QPA_PLATFORM=offscreen) while PATH is
  stripped to C:\Windows\System32;C:\Windows so any missing Qt/vcpkg/MSVC DLL
  fails immediately.

.PARAMETER BuildDir
  CMake build directory (default: msvc-local under $env:ST_BUILD_ROOT, which defaults
  to the build folder next to the repository).
.PARAMETER StageDir
  Directory to install into (default: stage next to -BuildDir). An existing directory
  is deleted only if an earlier run marked it as a stage directory, or if it holds
  nothing but the bin and docs folders of a StatStudio install.
#>
[CmdletBinding()]
param(
    [string]$BuildDir = '',
    [string]$StageDir = ''
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2

$repoRoot = Split-Path -Parent $PSScriptRoot
if (-not $BuildDir) {
    $buildRoot = $env:ST_BUILD_ROOT
    if (-not $buildRoot) { $buildRoot = Join-Path (Split-Path -Parent $repoRoot) 'build' }
    $BuildDir = Join-Path $buildRoot 'msvc-local'
}
if (-not $StageDir) { $StageDir = Join-Path (Split-Path -Parent $BuildDir) 'stage' }
# Full paths: relative ones would follow the process directory, not the PowerShell location.
$BuildDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($BuildDir)
$StageDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($StageDir).TrimEnd('\')
$marker = Join-Path $StageDir '.statstudio-stage'

function Assert-StageDirRemovable([string]$dir) {
    $prefix = $dir + '\'
    foreach ($keep in @($repoRoot, $BuildDir, $env:USERPROFILE, $env:SystemRoot, $env:ProgramFiles)) {
        if ($keep -and ($keep.TrimEnd('\') + '\').StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to delete -StageDir '$dir': it contains '$keep'"
        }
    }
    if ($dir -match '^[A-Za-z]:$' -or $dir -match '^\\\\[^\\]+\\[^\\]+$') {
        throw "Refusing to delete -StageDir '$dir': it is a drive or share root"
    }
    if (-not (Test-Path -LiteralPath $dir -PathType Container)) { throw "-StageDir '$dir' is not a directory" }
    $items = @(Get-ChildItem -LiteralPath $dir -Force)
    if ($items.Count -eq 0 -or (Test-Path -LiteralPath (Join-Path $dir '.statstudio-stage'))) { return }
    $other = @($items | Where-Object { @('bin', 'docs') -notcontains $_.Name })
    if ($other.Count -eq 0 -and (Test-Path -LiteralPath (Join-Path $dir 'bin\statcli.exe'))) { return }
    throw "Refusing to delete -StageDir '$dir': it does not look like a StatStudio stage directory"
}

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
    Assert-StageDirRemovable $StageDir
    Write-Host "[smoke] Removing prior stage dir: $StageDir"
    Remove-Item -LiteralPath $StageDir -Recurse -Force
}

[void](New-Item -ItemType Directory -Path $StageDir -Force)
Set-Content -LiteralPath $marker -Value 'Created by tools/package_smoke.ps1; safe to delete.'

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
    # A GUI-subsystem program: '&' would not wait for it. ReadToEnd waits for the report.
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $gui
    $psi.Arguments = '--self-test'
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $proc = [System.Diagnostics.Process]::Start($psi)
    Write-Host $proc.StandardOutput.ReadToEnd()
    $proc.WaitForExit()
    $guiExit = [int]$proc.ExitCode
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
