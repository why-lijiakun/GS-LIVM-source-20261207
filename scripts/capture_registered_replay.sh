#!/usr/bin/env bash
set -Eeo pipefail
BASE=/home/ljk/ljk
INPUT_BAG=${RMGS_INPUT_BAG:-/home/ljk/ljk/runtime_inputs/Retail_Street.bag}
OUT_DIR=${RMGS_REPLAY_ASSET_DIR:-/mnt/f/ljk_standalone_assets/registered_replay}
RAW_BAG=${RMGS_REGISTERED_RAW_BAG:-$OUT_DIR/retail_registered_raw.bag}
PORT=${RMGS_ROS_MASTER_PORT:-11373}
PLAY_DURATION=${RMGS_PLAY_DURATION:-135.47}
PLAY_RATE=${RMGS_PLAY_RATE:-0.5}
FAST_DENSE_MAP="${RMGS_FASTLIVO_DENSE_MAP:-false}"
FAST_CFG=/home/ljk/ljk/src/FAST-LIVO2/config/avia.yaml
FAST_CAM=/home/ljk/ljk/src/FAST-LIVO2/config/camera_pinhole.yaml
FAST_BIN=/home/ljk/ljk/devel/lib/fast_livo/fastlivo_mapping
[[ ! -e "$RAW_BAG" ]] || { echo "Refusing overwrite: $RAW_BAG" >&2; exit 3; }
mkdir -p "$OUT_DIR/logs"
cat > "$OUT_DIR/capture_manifest.txt" <<META
fastlivo_dense_map=$FAST_DENSE_MAP
fastlivo_filter_size_surf=0.1
input_bag=$INPUT_BAG
play_duration=$PLAY_DURATION
play_rate=$PLAY_RATE
META
source /home/ljk/ljk/scripts/env/activate_ljk.sh
export ROS_MASTER_URI="http://127.0.0.1:$PORT"
cleanup(){ set +e; for p in ${PLAY_PID:-} ${REC_PID:-} ${FAST_PID:-} ${CORE_PID:-}; do [[ -n "$p" ]] && kill -TERM "$p" 2>/dev/null || true; done; }
trap cleanup EXIT INT TERM
roscore -p "$PORT" > "$OUT_DIR/logs/capture_roscore.log" 2>&1 & CORE_PID=$!
for _ in $(seq 1 80); do rosparam list >/dev/null 2>&1 && break; sleep 0.25; done
rosparam load "$FAST_CFG"
rosparam load "$FAST_CAM" /laserMapping
rosparam set /time_offset/img_time_offset 0.1
rosparam set /publish/dense_map_en "$FAST_DENSE_MAP"
rosparam set /evo/pose_output_en false
"$FAST_BIN" __name:=laserMapping > "$OUT_DIR/logs/capture_fastlivo.log" 2>&1 & FAST_PID=$!
sleep 3
rosbag record -O "$RAW_BAG" /left_camera/image /cloud_registered_vio /aft_mapped_to_init_vio > "$OUT_DIR/logs/capture_record.log" 2>&1 & REC_PID=$!
sleep 1
rosbag play -q -r "$PLAY_RATE" --duration="$PLAY_DURATION" "$INPUT_BAG" > "$OUT_DIR/logs/capture_input_play.log" 2>&1 & PLAY_PID=$!
wait "$PLAY_PID" || true
unset PLAY_PID
sleep ${RMGS_REPLAY_FLUSH_SECONDS:-20}
kill -INT "$REC_PID" 2>/dev/null || true
wait "$REC_PID" || true
unset REC_PID
kill -TERM "$FAST_PID" 2>/dev/null || true
unset FAST_PID
kill -TERM "$CORE_PID" 2>/dev/null || true
unset CORE_PID
/home/ljk/ljk/scripts/env/run_ros_system_python.sh /home/ljk/ljk/scripts/normalize_registered_replay.py --input "$RAW_BAG" --output "$OUT_DIR/retail_registered_normalized.bag" --image-offset 0.1 --max-gap 0.03
