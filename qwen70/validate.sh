#!/usr/bin/env bash
# Validate an otherwise idle local server, without using a key in a command line or result.
set -eu
umask 077
cd "$(dirname "$0")"
: "${STRATA_API_KEY:?Set STRATA_API_KEY before validating}"
port=${1:-18081}
label=${2:-test}
mkdir -p validation
for mode in warmup answers; do
    python3 -u bench.py --port "$port" --log "run/$port/engine.log" --mode "$mode" \
        --json "validation/$label-$mode.json" --answer-dir "validation/$label-$mode-visible"
done
