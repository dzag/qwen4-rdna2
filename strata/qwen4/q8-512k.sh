#!/bin/sh
# Single-agent Q8_0 with INT8 keys and values.
exec "$(dirname "$0")/../lib/qwen4.sh" --quant q8 --context 512k "$@"
