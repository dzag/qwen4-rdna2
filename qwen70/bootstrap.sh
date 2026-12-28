#!/usr/bin/env bash
# Fetch only the exact upstream source used for this build. Never reset a checkout.
set -euo pipefail
cd "$(dirname "$0")"
rev=ae1efb1629aeaaace905b3eb56e86ce36c975434
url=${QWEN_SOURCE_URL:-https://github.com/unixyo/Strata.git}
splitter=source/terminal/tools/split_q8.py
expected=a4059bec9d32e7a9e7ac3994ed954f5e128bb640f08a4e4f5086b0619c4ecd5b

if [[ ! -e source ]]; then
    stage=$(mktemp -d .source.XXXXXXXX)
    trap 'rm -rf -- "$stage"' EXIT
    git init -q "$stage"
    git -C "$stage" fetch --quiet --depth=1 --no-tags "$url" "$rev"
    git -C "$stage" checkout --quiet --detach "$rev"
    mv -T "$stage" source
    trap - EXIT
fi
if [[ ! -d source/.git || $(git -C source rev-parse HEAD) != "$rev" ]]; then
    echo "Expected a checkout of $rev in qwen70/source; no files replaced." >&2
    exit 1
fi
if [[ ! -e $splitter ]]; then
    git -C source apply --check ../split_q8.patch
    git -C source apply ../split_q8.patch
fi
printf '%s  %s\n' "$expected" "$splitter" | sha256sum -c -
echo "Strata source ready: $rev"
