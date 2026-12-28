#!/bin/sh
exec "$(dirname "$0")/../lib/qwen4.sh" --quant q6 --context 256k "$@"
