#!/usr/bin/env bash
# Use the local HIP headers and Clang with Strata's own runtime, not a system installation.
set -euo pipefail
cd "$(dirname "$0")"
sdk=$(realpath "${QWEN_SDK:-/usr}")
lib=$(realpath "${QWEN_HIP_LIB:-$HOME/.local/share/strata/components/engine/0.1.94-linux-x86_64-hip-rx6000}")
if [[ ! -f source/engine/CMakeLists.txt ]]; then
    echo 'Run qwen70/bootstrap.sh first.' >&2; exit 1
fi
for path in "$sdk/include/hip/hip_runtime.h" "$sdk/include/hipblas/hipblas.h" \
            "$sdk/include/rocblas/rocblas.h" "$sdk/lib/llvm-21/lib/clang/21/amdgcn/bitcode/hip.bc"; do
    if [[ ! -r $path ]]; then echo "Missing $path; set QWEN_SDK to the HIP development prefix." >&2; exit 1; fi
done
export LD_LIBRARY_PATH=$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
root=$PWD/cmake-local
for pair in 'hip-lang hip-lang::device amdhip64.so.7' 'hip hip::host amdhip64.so.7' 'hipblas roc::hipblas hipblas.so.3' 'rocblas roc::rocblas rocblas.so.5'; do
  read -r pkg target soname <<<"$pair"
  if [[ ! -r $lib/lib$soname ]]; then echo "Missing $lib/lib$soname; check QWEN_HIP_LIB." >&2; exit 1; fi
  dir=$root/lib/cmake/$pkg
  mkdir -p "$dir"
  printf '%s\n' "if(NOT TARGET $target)" "add_library($target SHARED IMPORTED GLOBAL)" \
     "set_target_properties($target PROPERTIES IMPORTED_LOCATION \"$lib/lib$soname\" INTERFACE_INCLUDE_DIRECTORIES \"$sdk/include\" INTERFACE_COMPILE_DEFINITIONS __HIP_PLATFORM_AMD__=1)" 'endif()' \
     "set(${pkg}_VERSION 7.1)" >"$dir/$pkg-config.cmake"
  if [[ $pkg == hip-lang ]]; then echo 'set(_CMAKE_HIP_DEVICE_RUNTIME_TARGET hip-lang::device)' >>"$dir/$pkg-config.cmake"; fi
done
# Clang's compiler probe links with -lamdhip64, but Strata ships the versioned library.
ln -sfn "$lib/libamdhip64.so.7" "$root/lib/libamdhip64.so"
export LIBRARY_PATH="$root/lib:$sdk/lib/x86_64-linux-gnu${LIBRARY_PATH:+:$LIBRARY_PATH}"
export HIPFLAGS="--rocm-path=$sdk --rocm-device-lib-path=$sdk/lib/llvm-21/lib/clang/21/amdgcn/bitcode"
cmake -S source/engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_C_COMPILER=/usr/bin/clang-21 -DCMAKE_CXX_COMPILER=/usr/bin/clang++-21 -DCMAKE_HIP_COMPILER=/usr/bin/clang++-21 \
 -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=ON \
 -DCMAKE_HIP_ARCHITECTURES=gfx1030 -DCMAKE_HIP_COMPILER_ROCM_ROOT="$root" -DCMAKE_PREFIX_PATH="$root" \
 -DCMAKE_BUILD_RPATH="$lib" -DCMAKE_HIP_FLAGS="$HIPFLAGS" -DCMAKE_CXX_FLAGS='-mtune=znver3' \
 -DCMAKE_HIP_FLAGS_RELEASE='-O3 -DNDEBUG' \
 -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
if [[ ${QWEN_CONFIGURE_ONLY:-0} == 1 ]]; then exit 0; fi
cmake --build build -j "${JOBS:-7}" --target strata native_expert_parity mmvq_il_parity gr_parity gdn_parity qsa_parity route_window_parity kv_stream_parity kv_window_parity native_dense_types_parity native_i8_parity dense_i8_parity tap_plan_test adapt_rank_test ko_filter_test suffix_drafter_test
