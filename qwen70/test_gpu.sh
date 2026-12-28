#!/usr/bin/env bash
# Run only on an idle GPU after build.sh. No model file is required.
set -euo pipefail
cd "$(dirname "$0")"
lib=${QWEN_HIP_LIB:-$HOME/.local/share/strata/components/engine/0.1.94-linux-x86_64-hip-rx6000}
export LD_LIBRARY_PATH=$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
tests='^(mmvq_il_parity|mmvq_il_parity_rdna2|gr_parity|gdn_parity|qsa_parity|route_window_parity|kv_stream_parity|kv_window_parity|native_dense_types_parity|native_i8_parity|dense_i8_parity|tap_plan_test|adapt_rank_test|ko_filter_test|suffix_drafter_test)$'
report=$(mktemp)
trap 'rm -f -- "$report"' EXIT
ctest --test-dir build --output-on-failure --no-tests=error -R "$tests" | tee "$report"
grep -q '100% tests passed, 0 tests failed out of 15' "$report"
if grep -qi 'skipped' "$report"; then echo 'A required GPU test was skipped.' >&2; exit 1; fi
for pair in q6_K/q6_K q8_0/q8_0; do
    Q4KQ_PARITY_EMBD=2048 Q4KQ_PARITY_FF=512 build/native_expert_parity --synthetic "$pair" 2>&1 | tee "$report"
    grep -q 'native_expert_parity: 0 failures' "$report"
    if [[ $pair == q6_K/q6_K ]]; then
        for mode in 1 2; do
            grep -q "q6k_rdna2=$mode vs mode0 .*hq bitwise equal, down bitwise equal .*ok" "$report"
        done
    fi
done
