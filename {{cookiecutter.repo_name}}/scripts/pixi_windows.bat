@echo off
setlocal

rem harmonypy 2.x may be rebuilt whenever Pixi synchronizes the environment.
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
  echo Error: Visual Studio Installer ^(vswhere.exe^) was not found. 1>&2
  echo Install the Visual Studio C++ desktop workload with ClangCL. 1>&2
  exit /b 1
)

set "VS_VERSION="
for /f "tokens=*" %%I in ('"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 Microsoft.VisualStudio.Component.VC.Llvm.Clang Microsoft.VisualStudio.Component.VC.Llvm.ClangToolset -property installationVersion') do set "VS_VERSION=%%I"

if not defined VS_VERSION (
  set "VS_CPP_ONLY="
  for /f "tokens=*" %%I in ('"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationVersion') do set "VS_CPP_ONLY=%%I"
  if defined VS_CPP_ONLY (
    echo Error: Visual Studio C++ Build Tools were found, but ClangCL is not installed. 1>&2
    echo In the Visual Studio Installer, add "C++ Clang Compiler for Windows" and 1>&2
    echo "MSBuild support for LLVM (clang-cl) toolset" to the C++ desktop workload. 1>&2
    exit /b 1
  )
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

echo Using %CMAKE_GENERATOR% with %CMAKE_GENERATOR_TOOLSET%
pixi %*
exit /b %errorlevel%
