#!/usr/bin/env bash
set -Eeo pipefail
export RMGS_MODE=sanity
exec "$(cd "$(dirname "$0")" && pwd)/run_ljk_retail.sh" "$@"
