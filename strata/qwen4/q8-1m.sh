#!/bin/sh
# Single-agent Q8_0 with INT8 keys and Q4_0 values.
exec "$(dirname "$0")/../lib/qwen4.sh" --quant q8 --context 1m "$@"
