<#
.SYNOPSIS
  Smoke test of the staged StatStudio install with a stripped PATH.

.DESCRIPTION
  Runs `cmake --install <BuildDir>` into the new folder <StageDir>.new, verifies the
  expected staged files exist, and executes `statcli.exe self-test` and
  `StatStudio.exe --self-test` (with QT_QPA_PLATFORM=offscreen) while PATH is
  stripped to C:\Windows\System32;C:\Windows so any missing Qt/vcpkg/MSVC DLL
  fails immediately. Only then does the new folder replace <StageDir>; after any
  failure an earlier <StageDir> is still there, unchanged.

  Works from any terminal: when cmake or dumpbin is not on PATH, the Visual Studio
  environment is loaded through tools/run_msvc.bat (see there for the variables
  that point it to another installation).

.PARAMETER BuildDir
  CMake build directory (default: msvc-local under $env:ST_BUILD_ROOT, which defaults
  to the build folder next to the repository).
.PARAMETER StageDir
  Directory to install into (default: stage next to -BuildDir). An existing directory
  is replaced only if an earlier run marked it as a stage directory, or if it holds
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
$newDir = "$StageDir.new"   # siblings, so that replacing is a rename
$oldDir = "$StageDir.old"

function Assert-StageDirRemovable([string]$dir) {
    $prefix = $dir + '\'
    foreach ($keep in @($repoRoot, $BuildDir, $env:USERPROFILE, $env:SystemRoot, $env:ProgramFiles)) {
        if ($keep -and ($keep.TrimEnd('\') + '\').StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to replace '$dir': it contains '$keep'"
        }
    }
    if ($dir -match '^[A-Za-z]:$' -or $dir -match '^\\\\[^\\]+\\[^\\]+$') {
        throw "Refusing to replace '$dir': it is a drive or share root"
    }
    if (-not (Test-Path -LiteralPath $dir -PathType Container)) { throw "'$dir' is not a directory" }
    $items = @(Get-ChildItem -LiteralPath $dir -Force)
    if ($items.Count -eq 0 -or (Test-Path -LiteralPath (Join-Path $dir '.statstudio-stage'))) { return }
    $other = @($items | Where-Object { @('bin', 'docs') -notcontains $_.Name })
    if ($other.Count -eq 0 -and (Test-Path -LiteralPath (Join-Path $dir 'bin\statcli.exe'))) { return }
    throw "Refusing to replace '$dir': it does not look like a StatStudio stage directory"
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

# ---- 1. Check everything that can be checked before touching any folder ------
foreach ($dir in @($StageDir, $newDir, $oldDir)) {
    if (Test-Path -LiteralPath $dir) { Assert-StageDirRemovable $dir }
}
foreach ($rel in @('cmake_install.cmake', 'bin\statcli.exe', 'bin\StatStudio.exe')) {
    if (-not (Test-Path -LiteralPath (Join-Path $BuildDir $rel) -PathType Leaf)) {
        throw "'$BuildDir' holds no finished build: $rel is missing. Build first, or give -BuildDir."
    }
}

function Get-MissingTool { @('cmake', 'dumpbin') | Where-Object { -not (Get-Command "$_.exe" -CommandType Application -ErrorAction SilentlyContinue) } }

$callerPath = $env:PATH
$origQtPlatform = $env:QT_QPA_PLATFORM
$staging = $false
try {
    # cmake finds the DLLs to install with dumpbin, which only a Visual Studio prompt has on PATH.
    if (Get-MissingTool) {
        $runMsvc = Join-Path $PSScriptRoot 'run_msvc.bat'
        Write-Host "[smoke] Loading the Visual Studio environment: $runMsvc"
        $vars = @(& $env:ComSpec /d /s /c "`"$runMsvc`" set")
        if ($LASTEXITCODE -ne 0) {
            throw "The Visual Studio environment could not be loaded (see above). Nothing was changed."
        }
        $path = @($vars | Where-Object { $_ -match '^path=' })
        if ($path.Count -gt 0) { $env:PATH = $path[0].Substring(5) }
        $missingTools = @(Get-MissingTool)
        if ($missingTools.Count -gt 0) {
            throw "Not found on PATH, even in the Visual Studio environment: $($missingTools -join ', '). Nothing was changed."
        }
    }

    # ---- Stage install into the new folder ---------------------------------------
    $staging = $true
    if (Test-Path -LiteralPath $newDir) { Remove-Item -LiteralPath $newDir -Recurse -Force }
    [void](New-Item -ItemType Directory -Path $newDir -Force)
    Set-Content -LiteralPath (Join-Path $newDir '.statstudio-stage') -Value 'Created by tools/package_smoke.ps1; safe to delete.'

    Write-Host "[smoke] Installing $BuildDir -> $newDir"
    & cmake --install $BuildDir --prefix $newDir
    if ($LASTEXITCODE -ne 0) {
        throw "cmake --install failed with exit code $(Format-ExitCode $LASTEXITCODE)"
    }

    # ---- 2. Verify expected staged files ----------------------------------------
    $expected = @(
        'bin\statcli.exe',
        'bin\StatStudio.exe',
        'bin\platforms\qoffscreen.dll',
        'bin\msvcp140.dll',       # the self-tests would find the copy in System32
        'bin\vcruntime140.dll',
        'docs\LICENSE',
        'docs\SPEC_CATALOG.json'
    )
    $missing = @()
    foreach ($rel in $expected) {
        $full = Join-Path $newDir $rel
        if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
            $missing += $rel
        }
    }
    if ($missing.Count -gt 0) {
        throw "Missing expected staged files: $($missing -join ', ')"
    }

    # ---- 3. Run self-tests under stripped PATH ----------------------------------
    $statcli = Join-Path $newDir 'bin\statcli.exe'
    $gui     = Join-Path $newDir 'bin\StatStudio.exe'

    $cliExit = -1
    $guiExit = -1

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

    # ---- 4. The new package works: let it take the place of the old one -----------
    # Virus scanners hold on to programs that have just run, so try for a while.
    function Move-StageDir([string]$from, [string]$to) {
        for ($try = 1; ; ++$try) {
            try { [IO.Directory]::Move($from, $to); return }
            catch { if ($try -ge 20) { throw }; Start-Sleep -Milliseconds 500 }
        }
    }
    if (Test-Path -LiteralPath $oldDir) { Remove-Item -LiteralPath $oldDir -Recurse -Force }
    $hadStage = Test-Path -LiteralPath $StageDir
    if ($hadStage) {
        try { Move-StageDir $StageDir $oldDir }
        catch { throw "'$StageDir' is in use and was not replaced: $($_.Exception.Message)" }
    }
    try { Move-StageDir $newDir $StageDir }
    catch {
        if ($hadStage) { Move-StageDir $oldDir $StageDir }
        throw
    }
    if ($hadStage) {
        try { Remove-Item -LiteralPath $oldDir -Recurse -Force }
        catch { Write-Warning "The previous package could not be deleted: $oldDir" }
    }
}
catch {
    if ($staging -and (Test-Path -LiteralPath $newDir)) {
        Write-Host "[smoke] The package that failed is in $newDir; the next run replaces it."
    }
    throw
}
finally {
    $env:PATH = $callerPath
    if ($null -eq $origQtPlatform) {
        Remove-Item Env:\QT_QPA_PLATFORM -ErrorAction SilentlyContinue
    } else {
        $env:QT_QPA_PLATFORM = $origQtPlatform
    }
}

# ---- 5. Summary -------------------------------------------------------------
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
