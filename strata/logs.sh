#!/bin/sh
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
. "$root/strata/common.sh"
case "$PORT" in ''|*[!0-9]*) echo 'Invalid QWEN_PORT' >&2; exit 1;; esac
exec tail -n 30 -F "$root/qwen70/run/$PORT/engine.log"
