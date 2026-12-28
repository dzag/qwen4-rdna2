#!/bin/sh
# Four independent 256K contexts; --parallel 2 or 3 selects a smaller pool.
exec "$(dirname "$0")/q8-256k.sh" --parallel 4 "$@"
