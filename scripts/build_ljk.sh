#!/usr/bin/env bash
set -Eeo pipefail
source /home/ljk/ljk/scripts/env/activate_ljk.sh
cd /home/ljk/ljk
JOBS="${LJK_BUILD_JOBS:-4}"
cmake --build /home/ljk/ljk/build --target livo_node fastlivo_mapping rmgs_ply_render_eval -- -j"$JOBS"
/home/ljk/ljk/scripts/env/check_ljk_env.sh
echo LJK_INCREMENTAL_BUILD_OK
