#!/bin/sh
# Single-agent Q8_0, INT8 KV, tuned DFlash2 and PCIe split.
exec "$(dirname "$0")/../lib/qwen4.sh" --quant q8 --context 512k --turbo-v3 "$@"
