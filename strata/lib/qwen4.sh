#!/bin/sh
# Isolated foreground server. Stop with Ctrl+C or --stop in another terminal.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
. "$root/strata/common.sh"
exec python3 "$root/qwen70/serve.py" --port "$PORT" --access "$ACCESS" "$@"
