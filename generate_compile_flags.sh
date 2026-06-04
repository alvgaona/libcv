#!/bin/bash
# Generates compile_flags.txt for clangd
# Works on Linux, macOS, MSYS2, WSL

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "-I."
echo "-I./tests/bench/zap"
echo "-Wall"
echo "-Wextra"

# libmat: required by the geometry layer (CV_WITH_LINALG). Default sibling checkout.
if [ -d "$SCRIPT_DIR/../libmat" ]; then
  echo "-I$SCRIPT_DIR/../libmat"
fi
