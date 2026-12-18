@echo off
setlocal EnableExtensions

set "FAST_BUILD=0"
if not defined WRITEIN_BUILD_TYPE set "WRITEIN_BUILD_TYPE=Release"
if not defined WRITEIN_CUDA_ARCH set "WRITEIN_CUDA_ARCH=native"
if not defined WRITEIN_BUILD_DIR set "WRITEIN_BUILD_DIR=build"

if /i "%~1"=="fast" (
    set "FAST_BUILD=1"
) else if not "%~1"=="" (
    set "WRITEIN_CUDA_ARCH=%~1"
)

where cl >nul 2>&1
if not errorlevel 1 goto :have_msvc

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" set "VSWHERE=%ProgramFiles%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo [ERROR] cl.exe not in PATH and vswhere.exe not found. Run from a Visual Studio x64 Native Tools prompt.
    exit /b 1
)

set "VS_INSTALL="
for /f "usebackq delims=" %%I in (`call "%VSWHERE%" -latest -prerelease -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
    set "VS_INSTALL=%%I"
)
if not defined VS_INSTALL (
    echo [ERROR] No Visual Studio installation with C++ x64 build tools was found by vswhere.exe.
    exit /b 1
)

set "VCVARS=%VS_INSTALL%\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" (
    echo [ERROR] vcvars64.bat not found at "%VCVARS%".
    exit /b 1
)

set "VCVARS_ARG="
if defined WRITEIN_VCVARS_VER (
    set "VCVARS_ARG=-vcvars_ver=%WRITEIN_VCVARS_VER%"
    goto :call_vcvars
)

REM Auto-select a CUDA-compatible side-by-side MSVC toolset when an older CUDA toolkit runs with newer VS Build Tools.
set "CUDA_MAJOR="
set "CUDA_MINOR="
for /f "tokens=5 delims=, " %%V in ('nvcc --version 2^>nul ^| findstr /i /c:"release "') do (
    for /f "tokens=1,2 delims=." %%A in ("%%V") do (
        set "CUDA_MAJOR=%%A"
        set "CUDA_MINOR=%%B"
    )
)
if not defined CUDA_MAJOR goto :call_vcvars

set "PICKED_VER="
if %CUDA_MAJOR% LSS 12 goto :pick_143
if %CUDA_MAJOR% EQU 12 if %CUDA_MINOR% LSS 4 goto :pick_143
if %CUDA_MAJOR% EQU 12 goto :check_145_vs_cuda12
goto :call_vcvars

:pick_143
for /f "delims=" %%T in ('dir /b /ad /on "%VS_INSTALL%\VC\Tools\MSVC\14.3*" 2^>nul') do (
    set "PICKED_VER=%%T"
)
if defined PICKED_VER set "VCVARS_ARG=-vcvars_ver=%PICKED_VER%"
goto :call_vcvars

:check_145_vs_cuda12
dir /b /ad "%VS_INSTALL%\VC\Tools\MSVC\14.5*" >nul 2>&1
if errorlevel 1 goto :call_vcvars
for /f "delims=" %%T in ('dir /b /ad /on "%VS_INSTALL%\VC\Tools\MSVC\14.4*" 2^>nul') do (
    set "PICKED_VER=%%T"
)
if not defined PICKED_VER (
    for /f "delims=" %%T in ('dir /b /ad /on "%VS_INSTALL%\VC\Tools\MSVC\14.3*" 2^>nul') do (
        set "PICKED_VER=%%T"
    )
)
if defined PICKED_VER set "VCVARS_ARG=-vcvars_ver=%PICKED_VER%"

:call_vcvars
if defined VCVARS_ARG (
    call "%VCVARS%" %VCVARS_ARG%
) else (
    call "%VCVARS%"
)
if errorlevel 1 exit /b 1

:have_msvc
cd /d "%~dp0.."

set "CMAKE_GEN_ARGS="
where ninja >nul 2>&1
if not errorlevel 1 (
    set "CMAKE_GEN_ARGS=-G Ninja -DCMAKE_BUILD_TYPE=%WRITEIN_BUILD_TYPE% -DCMAKE_CXX_COMPILER=cl"
)

if "%FAST_BUILD%"=="1" goto :do_build

cmake --fresh -S . -B "%WRITEIN_BUILD_DIR%" %CMAKE_GEN_ARGS% -DCMAKE_CUDA_ARCHITECTURES=%WRITEIN_CUDA_ARCH% -DWRITEIN_PTXAS_VERBOSE=ON
if errorlevel 1 exit /b 1

:do_build
cmake --build "%WRITEIN_BUILD_DIR%" --config "%WRITEIN_BUILD_TYPE%" --parallel
if errorlevel 1 exit /b 1

ctest --test-dir "%WRITEIN_BUILD_DIR%" -C "%WRITEIN_BUILD_TYPE%" --output-on-failure -V
