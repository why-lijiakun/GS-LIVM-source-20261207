#!/usr/bin/env bash
set -Eeo pipefail
BASE=/home/ljk/ljk
export RMGS_PLAY_DURATION=${RMGS_PLAY_DURATION:-20}
export RMGS_EXPERIMENT_ID=${RMGS_EXPERIMENT_ID:-ljk_retail_fastlivo_registered_sanity}
exec /home/ljk/ljk/scripts/run_ljk_retail_fastlivo_registered.sh "$@"
