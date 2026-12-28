#!/bin/sh
# The Q8_0 build uses the same custom engine, access settings and stop command.
exec "$(dirname "$0")/../lib/qwen4.sh" --quant q8 --context 256k "$@"
