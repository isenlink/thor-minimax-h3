#!/usr/bin/env bash
set -euo pipefail

# Build sfumato-ai/tela v0.5.1 + Thor-U sm_110 tcgen05 patch (CUDA 13.0+ / Ninja / CMake 3.31+)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TELA_SRC="${TELA_SRC:-/work/tela-src}"
TELA_BUILD="${TELA_BUILD:-/work/tela-build}"

if [[ ! -d "${TELA_SRC}/.git" ]]; then
  git clone --depth 1 --branch v0.5.1 --recurse-submodules https://github.com/sfumato-ai/tela.git "${TELA_SRC}"
fi

cd "${TELA_SRC}"
if ! git apply --check --reverse "${REPO_ROOT}/patches/tela-v0.5.1-thor-u-tcgen05.patch" 2>/dev/null; then
  git apply "${REPO_ROOT}/patches/tela-v0.5.1-thor-u-tcgen05.patch"
fi

cmake -S "${TELA_SRC}/native" -B "${TELA_BUILD}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=110 \
  -DCMAKE_CUDA_HOST_COMPILER="$(command -v g++-13 || command -v g++)"

ninja -C "${TELA_BUILD}" tela
echo "Build complete: ${TELA_BUILD}/tela"
