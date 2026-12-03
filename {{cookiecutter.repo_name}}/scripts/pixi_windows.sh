#!/usr/bin/env bash
set -euo pipefail

# harmonypy 2.x is built from source on Windows. Detect the installed Visual
# Studio/Build Tools generation instead of assuming every machine has VS 2026.
vswhere="/c/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe"
if [[ ! -x "$vswhere" ]]; then
  echo "Error: Visual Studio Installer (vswhere.exe) was not found." >&2
  echo "Install the Visual Studio C++ desktop workload with ClangCL." >&2
  exit 1
fi

# Query one component per vswhere call: a single query listing several
# -requires IDs found no instance on a VS 2022 machine that has all of them.
vs_component_version() {
  "$vswhere" -latest -products '*' -requires "Microsoft.VisualStudio.Component.$1" \
    -property installationVersion | tr -d '\r'
}

vs_version="$(vs_component_version VC.Tools.x86.x64)"
clang_version="$(vs_component_version VC.Llvm.Clang)"
clangcl_version="$(vs_component_version VC.Llvm.ClangToolset)"

# ClangCL must belong to the same installation as the C++ tools.
if [[ -n "$vs_version" && ( "$clang_version" != "$vs_version" || "$clangcl_version" != "$vs_version" ) ]]; then
  echo "Error: Visual Studio C++ Build Tools $vs_version were found, but ClangCL is not installed in them." >&2
  echo "In the Visual Studio Installer, add \"C++ Clang Compiler for Windows\" and" >&2
  echo "\"MSBuild support for LLVM (clang-cl) toolset\" to the C++ desktop workload." >&2
  exit 1
fi

vs_major="${vs_version%%.*}"

case "$vs_major" in
  18) export CMAKE_GENERATOR="Visual Studio 18 2026" ;;
  17) export CMAKE_GENERATOR="Visual Studio 17 2022" ;;
  *)
    echo "Error: no supported Visual Studio C++ Build Tools installation was found." >&2
    echo "Detected version: ${vs_version:-none}; supported major versions: 17 and 18." >&2
    exit 1
    ;;
esac

export CMAKE_GENERATOR_TOOLSET="ClangCL"

echo "Using $CMAKE_GENERATOR with $CMAKE_GENERATOR_TOOLSET" >&2
exec pixi "$@"
