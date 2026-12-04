@echo off
setlocal

rem harmonypy 2.x may be rebuilt whenever Pixi synchronizes the environment.
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
  echo Error: Visual Studio Installer ^(vswhere.exe^) was not found. 1>&2
  echo Install the Visual Studio C++ desktop workload with ClangCL. 1>&2
  exit /b 1
)

rem Query one component per vswhere call: a single query listing several
rem -requires IDs found no instance on a VS 2022 machine that has all of them.
set "VS_VERSION="
for /f "tokens=*" %%I in ('"%VSWHERE%" -all -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationVersion') do set "VS_VERSION=%%I"
set "CLANG_VERSION="
for /f "tokens=*" %%I in ('"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Llvm.Clang -property installationVersion') do set "CLANG_VERSION=%%I"
set "CLANGCL_VERSION="
for /f "tokens=*" %%I in ('"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Llvm.ClangToolset -property installationVersion') do set "CLANGCL_VERSION=%%I"

rem vswhere needs -all to include incomplete installations, which CMake ignores.
set "VS_COMPLETE="
for /f "tokens=*" %%I in ('"%VSWHERE%" -all -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property isComplete') do set "VS_COMPLETE=%%I"
if "%VS_COMPLETE%"=="0" (
  echo Error: the Visual Studio %VS_VERSION% installation is incomplete. 1>&2
  echo Open the Visual Studio Installer and choose Continue, or More and then Repair. 1>&2
  exit /b 1
)

rem ClangCL must belong to the same installation as the C++ tools.
if defined VS_VERSION if not "%CLANG_VERSION%|%CLANGCL_VERSION%"=="%VS_VERSION%|%VS_VERSION%" (
  echo Error: Visual Studio C++ Build Tools %VS_VERSION% were found, but ClangCL is not installed in them. 1>&2
  echo In the Visual Studio Installer, add "C++ Clang Compiler for Windows" and 1>&2
  echo "MSBuild support for LLVM (clang-cl) toolset" to the C++ desktop workload. 1>&2
  exit /b 1
)

for /f "tokens=1 delims=." %%M in ("%VS_VERSION%") do set "VS_MAJOR=%%M"

if "%VS_MAJOR%"=="18" set "CMAKE_GENERATOR=Visual Studio 18 2026"
if "%VS_MAJOR%"=="17" set "CMAKE_GENERATOR=Visual Studio 17 2022"
if not defined CMAKE_GENERATOR (
  echo Error: no supported Visual Studio C++ Build Tools installation was found. 1>&2
  echo Detected version: %VS_VERSION%; supported major versions: 17 and 18. 1>&2
  exit /b 1
)

set "CMAKE_GENERATOR_TOOLSET=ClangCL"

rem Keep harmonypy's persistent build directory separate for each VS major version.
set "SKBUILD_BUILD_DIR=%LOCALAPPDATA%\harmonypy-build\vs%VS_MAJOR%\{wheel_tag}"

echo Using %CMAKE_GENERATOR% with %CMAKE_GENERATOR_TOOLSET%
pixi %*
exit /b %errorlevel%
