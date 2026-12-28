#!/usr/bin/env bash
# Isolated Q8 experiment. Never patch the production sources or replace their binary.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
rev=ae1efb1629aeaaace905b3eb56e86ce36c975434
if [[ $(git -C source rev-parse HEAD) != "$rev" ]]; then
    echo "Expected the pinned Strata checkout ($rev) in qwen70/source." >&2
    exit 1
fi
case "${1:-}" in
    '') experiment=turbo ;;
    --transfer) experiment=transfer ;;
    *) echo 'Usage: ./build-turbo.sh [--transfer]' >&2; exit 2 ;;
esac
dest=build-$experiment
if [[ -e "$dest" || -L "$dest" ]]; then
    echo "Preserving existing qwen70/$dest. Move it aside before a fresh build." >&2
    exit 1
fi
if [[ -z ${QWEN_SDK:-} && -d ../puli-work/sdk/usr ]]; then
    QWEN_SDK=../puli-work/sdk/usr
fi
export QWEN_SDK
QWEN_SDK=$(realpath "${QWEN_SDK:-/usr}")
if [[ -n ${QWEN_HIP_LIB:-} ]]; then
    QWEN_HIP_LIB=$(realpath "$QWEN_HIP_LIB")
    export QWEN_HIP_LIB
fi
mkdir "$dest"
git init -q "$dest/source"
git -C source archive "$rev" | tar -x -C "$dest/source"
git -C "$dest/source" apply --check "../../$experiment-rdna2.patch"
git -C "$dest/source" apply "../../$experiment-rdna2.patch"
cp build.sh "$dest/"
cd "$dest"
./build.sh
if [[ ${QWEN_CONFIGURE_ONLY:-0} == 1 ]]; then exit 0; fi
if [[ $experiment == transfer ]]; then
    export LIBRARY_PATH="$PWD/cmake-local/lib:$QWEN_SDK/lib/x86_64-linux-gnu${LIBRARY_PATH:+:$LIBRARY_PATH}"
    cmake --build build -j "${JOBS:-7}" --target q8_fetch_check
else
    clang++-21 -std=c++17 -O2 -Isource/engine/include source/engine/src/program/reject_usage_test.cpp -o build/reject_usage_test
    build/reject_usage_test
fi
