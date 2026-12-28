@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
set "VCPKG_ROOT=C:\vcpkg"
set "ST_VCPKG_INSTALLED=C:\gw\vcpkg_installed"
set "ST_QT_DIR=C:\Qt\6.8.3\msvc2022_64"
set "ST_BUILD_ROOT=C:\statistics\build"
set "PATH=%ST_QT_DIR%\bin;%ST_VCPKG_INSTALLED%\x64-windows\bin;C:\Users\admin\AppData\Roaming\Python\Python311\Scripts;C:\Program Files\CMake\bin;%PATH%"
%*
exit /b %errorlevel%
