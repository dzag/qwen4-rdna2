# shellcheck shell=sh
# shellcheck disable=SC2034
# Source-only distribution: never read credentials from a different installation.
PORT=${QWEN_PORT:-8081}
# shellcheck disable=SC2034
ACCESS=${QWEN_ACCESS:-local}
