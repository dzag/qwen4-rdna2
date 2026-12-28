#!/bin/sh
# The launcher checks that the PID belongs to this checkout before stopping it.
exec "$(dirname "$0")/lib/qwen4.sh" --stop "$@"
