@echo off
rem Runs a command in the MSVC build environment, e.g. tools\run_msvc.bat cmake --preset msvc-local
rem Each location can be set beforehand; the values below are only defaults.
setlocal
if not defined ST_VCVARS set "ST_VCVARS=C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCPKG_ROOT set "VCPKG_ROOT=C:\vcpkg"
if not defined ST_VCPKG_INSTALLED set "ST_VCPKG_INSTALLED=C:\gw\vcpkg_installed"
if not defined ST_QT_DIR set "ST_QT_DIR=C:\Qt\6.8.3\msvc2022_64"
if not defined ST_BUILD_ROOT for %%I in ("%~dp0..\..\build") do set "ST_BUILD_ROOT=%%~fI"
rem vcvars64 points VCPKG_ROOT at the copy bundled with Visual Studio.
set "ST_KEEP_VCPKG_ROOT=%VCPKG_ROOT%"
if not exist "%ST_VCVARS%" (
    echo run_msvc: "%ST_VCVARS%" not found, set ST_VCVARS 1>&2
    exit /b 1
)
call "%ST_VCVARS%" >nul
if errorlevel 1 exit /b %errorlevel%
set "VCPKG_ROOT=%ST_KEEP_VCPKG_ROOT%"
set "PATH=%ST_QT_DIR%\bin;%ST_VCPKG_INSTALLED%\x64-windows\bin;%APPDATA%\Python\Python311\Scripts;C:\Program Files\CMake\bin;%PATH%"
%*
exit /b %errorlevel%
