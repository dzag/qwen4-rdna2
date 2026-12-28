#!/bin/sh
# Print the available profiles without starting anything. Pass remaining options through.
set -eu
dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
case "${1:-}" in
    ''|list|--list|-h|--help)
        echo 'Usage: ./strata/start.sh PROFILE [options]'
        echo 'Qwen4   q8-256k  q8-256k-parallel  q8-512k  q8-1m  q6-256k'
        echo '        q8-512k-turbo-v3  (shortcut: turbo-v3)'
        echo 'Example: ./strata/start.sh q8-1m --plan'
        exit 0 ;;
    1m|512k) profile=qwen4/q8-$1 ;;
    turbo-v3|q8-512k-turbo-v3) profile=qwen4/q8-512k-turbo-v3 ;;
    q8-256k|q8-256k-parallel|q8-512k|q8-1m|q6-256k) profile=qwen4/$1 ;;
    *) echo 'Unknown profile. Run ./strata/start.sh --list' >&2; exit 2 ;;
esac
shift
exec "$dir/$profile.sh" "$@"
