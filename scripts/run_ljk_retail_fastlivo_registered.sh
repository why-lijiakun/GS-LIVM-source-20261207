#!/usr/bin/env bash
set -Eeo pipefail
BASE=/home/ljk/ljk
BAG=/home/ljk/ljk/runtime_inputs/Retail_Street.bag
CONFIG=$BASE/config/retail_street_uncompressed.yaml
# Registered FAST-LIVO2 has its own keyframe/segment stream; do not reuse V91 cache.
FFM_CACHE=${RMGS_FFM_CACHE:-/home/ljk/ljk/runtime_cache/rmgs_retail_fastlivo_registered_ffm}
FFM_REQUEST_ONLY="${RMGS_FFM_REQUEST_ONLY:-false}"
FAST_WS=/home/ljk/ljk
FAST_CFG=$FAST_WS/src/FAST-LIVO2/config/avia.yaml
FAST_CAM=$FAST_WS/src/FAST-LIVO2/config/camera_pinhole.yaml
FAST_BIN=$FAST_WS/devel/lib/fast_livo/fastlivo_mapping
EVAL_SCRIPT=$BASE/src/GS-LIVM/scripts/evaluate_novel_view.py
EXP_ID=${RMGS_EXPERIMENT_ID:-ljk_retail_fastlivo_registered}
OUT=${RMGS_OUTPUT:-/mnt/f/ljk_standalone_results/$EXP_ID}
PORT=${RMGS_ROS_MASTER_PORT:-11372}
PLAY_DURATION=${RMGS_PLAY_DURATION:-135.47}
PLAY_RATE=${RMGS_PLAY_RATE:-0.5}
PLAY_QUEUE=${RMGS_PLAY_QUEUE:-2000}
REPLAY_BAG=${RMGS_REGISTERED_REPLAY_BAG:-}
if [[ -n "$REPLAY_BAG" ]]; then
  BAG="$REPLAY_BAG"
  POSE_AUTHORITY=FAST_LIVO2_REGISTERED_REPLAY_FROZEN
  REGISTERED_IMAGE_TOPIC=/rmgs_replay/image
  REGISTERED_CLOUD_TOPIC=/rmgs_replay/cloud
  REGISTERED_ODOM_TOPIC=/rmgs_replay/odom
  REGISTERED_IMAGE_OFFSET=0.0
  START_FASTLIVO=false
else
  POSE_AUTHORITY=FAST_LIVO2_REGISTERED_FRONTEND
  REGISTERED_IMAGE_TOPIC=/left_camera/image
  REGISTERED_CLOUD_TOPIC=/cloud_registered_vio
  REGISTERED_ODOM_TOPIC=/aft_mapped_to_init_vio
  REGISTERED_IMAGE_OFFSET=0.1
  START_FASTLIVO=true
fi
OPT_ITERS=${RMGS_OPT_ITERS:-200}
EARLY_STOP_ENABLED="${RMGS_CONVERGENCE_EARLY_STOP_ENABLED:-false}"
EARLY_STOP_MIN_ITERS="${RMGS_CONVERGENCE_MIN_ITERATIONS:-60}"
EARLY_STOP_PATIENCE="${RMGS_CONVERGENCE_PATIENCE_WINDOWS:-2}"
EARLY_STOP_RGB="${RMGS_CONVERGENCE_RGB_THRESHOLD:-0.001}"
EARLY_STOP_SSIM="${RMGS_CONVERGENCE_SSIM_THRESHOLD:-0.0025}"
EARLY_STOP_DEPTH="${RMGS_CONVERGENCE_DEPTH_THRESHOLD:-0.0001}"
HISTORY_CAMERA_PERIOD="${RMGS_HISTORY_CAMERA_PERIOD:-1}"
EMPTY_ITERS="${RMGS_EMPTY_ITERATIONS:-100}"
DEPTH_LOSS="${RMGS_DEPTH_LOSS_WEIGHT:-0.01}"
LIDAR_PLANE_LOSS="${RMGS_LIDAR_PLANE_LOSS_WEIGHT:-0.0}"
HIST_MIN_PER_SEG="${RMGS_MAX_GAUSSIANS_MINIMUM_PER_HISTORICAL_SEGMENT:-4000}"
CAPACITY_BALANCE="${RMGS_CAPACITY_BALANCE_BY_INITIAL_SEGMENT_COUNT:-true}"
SHUTDOWN_IDLE=${RMGS_SHUTDOWN_IDLE_SECONDS:-20}
DEFER_OPTIMIZATION_IDLE="${RMGS_DEFER_OPTIMIZATION_UNTIL_INPUT_IDLE_SECONDS:-0}"
FAST_DENSE_MAP="${RMGS_FASTLIVO_DENSE_MAP:-false}"
DUPLICATE_DISTANCE="${RMGS_DUPLICATE_DISTANCE:-0.03}"
[[ ! -e "$OUT" ]] || { echo "Refusing overwrite: $OUT" >&2; exit 3; }
mkdir -p "$OUT/run_logs/ros" "$OUT/run_metadata"
source /home/ljk/ljk/scripts/env/activate_ljk.sh
export ROS_MASTER_URI="http://127.0.0.1:$PORT"
export ROS_LOG_DIR="$OUT/run_logs/ros"
cleanup(){ set +e; for P in ${BAG_PID:-} ${RMGS_PID:-} ${FAST_PID:-} ${CORE_PID:-}; do [[ -n "$P" ]] && kill "$P" 2>/dev/null || true; done; }
trap cleanup EXIT INT TERM
cat > "$OUT/run_metadata/manifest.txt" <<META
pose_authority=$POSE_AUTHORITY
internal_ljk_pose_estimator=DISABLED
external_pose_enabled=false
registered_cloud_topic=$REGISTERED_CLOUD_TOPIC
registered_odometry_topic=$REGISTERED_ODOM_TOPIC
registered_image_topic=$REGISTERED_IMAGE_TOPIC
registered_image_time_offset_seconds=$REGISTERED_IMAGE_OFFSET
fastlivo_img_time_offset=0.1
fastlivo_dense_map=$FAST_DENSE_MAP
play_duration=$PLAY_DURATION
play_rate=$PLAY_RATE
play_queue=$PLAY_QUEUE
optimization_iterations_per_segment=$OPT_ITERS
convergence_early_stop_enabled=$EARLY_STOP_ENABLED
convergence_min_iterations=$EARLY_STOP_MIN_ITERS
convergence_patience_windows=$EARLY_STOP_PATIENCE
convergence_rgb_threshold=$EARLY_STOP_RGB
convergence_ssim_threshold=$EARLY_STOP_SSIM
convergence_depth_threshold=$EARLY_STOP_DEPTH
history_camera_period=$HISTORY_CAMERA_PERIOD
ffm_request_only=$FFM_REQUEST_ONLY
defer_optimization_until_input_idle_seconds=$DEFER_OPTIMIZATION_IDLE
duplicate_distance=$DUPLICATE_DISTANCE
formal_eval=ordinary_global_ply_reload_no_routing_no_refine
META
roscore -p "$PORT" > "$OUT/run_logs/roscore.log" 2>&1 & CORE_PID=$!
for _ in $(seq 1 60); do rosparam list >/dev/null 2>&1 && break; sleep 0.25; done
if [[ "$START_FASTLIVO" == "true" ]]; then
  rosparam load "$FAST_CFG"
  rosparam load "$FAST_CAM" /laserMapping
  rosparam set /time_offset/img_time_offset 0.1
  rosparam set /publish/dense_map_en "$FAST_DENSE_MAP"
  rosparam set /evo/pose_output_en false
  "$FAST_BIN" __name:=laserMapping > "$OUT/run_logs/fastlivo.log" 2>&1 & FAST_PID=$!
  sleep 3
fi
roslaunch gslivm livo_rmgs_paper.launch output_path:="$OUT" config_file:="$CONFIG" bag_path:="$BAG" play_bag:=false  registered_frontend_enabled:=true registered_image_topic:="$REGISTERED_IMAGE_TOPIC" registered_cloud_topic:="$REGISTERED_CLOUD_TOPIC"  registered_odometry_topic:="$REGISTERED_ODOM_TOPIC" registered_world_frame:=camera_init registered_image_time_offset_seconds:="$REGISTERED_IMAGE_OFFSET"  registered_max_sync_gap_seconds:=0.03 registered_sync_queue_size:=300 registered_min_cloud_points:=100  external_pose_enabled:=false image_time_offset_seconds:=0.1 direct_frame_coloring:=true point_filter_num:=1 sh_degree:=3 empty_iterations:="$EMPTY_ITERS"  optimization_iterations_per_segment:="$OPT_ITERS" convergence_early_stop_enabled:="$EARLY_STOP_ENABLED" convergence_min_iterations:="$EARLY_STOP_MIN_ITERS" convergence_patience_windows:="$EARLY_STOP_PATIENCE" convergence_rgb_threshold:="$EARLY_STOP_RGB" convergence_ssim_threshold:="$EARLY_STOP_SSIM" convergence_depth_threshold:="$EARLY_STOP_DEPTH" history_camera_period:="$HISTORY_CAMERA_PERIOD" recent_segment_count:=10 defer_optimization_until_input_idle_seconds:="$DEFER_OPTIMIZATION_IDLE" shutdown_after_input_idle_seconds:="$SHUTDOWN_IDLE"  test_frame_stride:=8 test_frame_offset:=7 export_training_renders:=false export_inmemory_test:=true export_video:=false  sparse_optimizer:=true microbatch_backward:=true historical_refinement_enabled:=false visibility_ba_enabled:=false loop_closure_enabled:=false  ffm_enabled:=true ffm_worker_enabled:=true ffm_reuse_existing:=true ffm_request_only:="$FFM_REQUEST_ONLY" ffm_request_directory:="$FFM_CACHE"  non_model_opacity:=0.1 feature_lr:=0.02 scaling_lr:=0.0025 voxel_size:=0.2 duplicate_distance:="$DUPLICATE_DISTANCE" voxel_min_points:=6  persistent_duplicate_index:=false max_directional_covariance_trace:=0.2 pca_beta_ratio_only:=true pca_beta_min:=0.7 pca_beta_max:=1.4  support_opacity_threshold:=0.05 mask_erosion_radius:=3 depth_loss_weight:="$DEPTH_LOSS" lidar_plane_loss_weight:="$LIDAR_PLANE_LOSS" lidar_plane_covariance_loss_weight:=0.0  canonical_surface_enabled:=false canonical_surface_cell_size_m:=0.08 canonical_surface_max_distance_m:=0.06 canonical_surface_max_normal_distance_m:=0.025  canonical_surface_min_normal_cosine:=0.95 canonical_surface_min_segment_gap:=3 canonical_surface_appearance_fusion_weight:=0.0 max_gaussians:=4000000 max_gaussian_headroom:=30000 max_gaussians_minimum_per_historical_segment:="$HIST_MIN_PER_SEG" capacity_balance_by_initial_segment_count:="$CAPACITY_BALANCE" > "$OUT/run_logs/mapping.log" 2>&1 & RMGS_PID=$!
# Wait until livo_node has actually installed the registered subscriptions.
for _ in $(seq 1 240); do
  if grep -q "\[RMGS\]\[REGISTERED\] frontend enabled" "$OUT/run_logs/mapping.log" 2>/dev/null; then break; fi
  if ! kill -0 "$RMGS_PID" 2>/dev/null; then echo "RMGS exited before registered frontend became ready" >&2; wait "$RMGS_PID"; exit $?; fi
  sleep 0.25
done
grep -q "\[RMGS\]\[REGISTERED\] frontend enabled" "$OUT/run_logs/mapping.log" || { echo "registered frontend readiness timeout" >&2; exit 4; }
rosbag play -q --queue="$PLAY_QUEUE" -r "$PLAY_RATE" --duration="$PLAY_DURATION" "$BAG" > "$OUT/run_logs/rosbag.log" 2>&1 & BAG_PID=$!
wait "$BAG_PID" || true; unset BAG_PID
MAP_RC=0
wait "$RMGS_PID" || MAP_RC=$?
unset RMGS_PID
echo "$MAP_RC" > "$OUT/run_metadata/mapping_exit_status.txt"
[[ -n "${FAST_PID:-}" ]] && kill "$FAST_PID" 2>/dev/null || true; unset FAST_PID
kill "$CORE_PID" 2>/dev/null || true; unset CORE_PID
[[ "$MAP_RC" -eq 0 ]] || exit "$MAP_RC"
if [[ "$FFM_REQUEST_ONLY" == "true" ]]; then
  exit 0
fi
SEQ="$OUT/$(basename "${BAG%.bag}")"
PLY=$(find "$SEQ/point_cloud" -type f -name point_cloud.ply | sort -V | tail -n 1)
SUP="$SEQ/inmemory_eval/test/supervision"; GT="$SEQ/inmemory_eval/test/ground_truth"; FORMAL="$SEQ/formal_ply_eval"
mkdir -p "$FORMAL/rendered_rgb"
"$BASE/devel/lib/gslivm/rmgs_ply_render_eval" --ply "$PLY" --supervision-dir "$SUP" --output-dir "$FORMAL/rendered_rgb"  --stride 1 --ignore-embedded-selective-prefix true --empty-cache-per-frame true > "$OUT/run_logs/formal_ply_render.log" 2>&1
conda run -n g3splat env -u PYTHONPATH python "$EVAL_SCRIPT" --render-dir "$FORMAL/rendered_rgb" --target-dir "$GT"  --metrics-csv "$SEQ/inmemory_eval/test/metrics.csv" --output-prefix "$FORMAL/formal_metrics" --device cuda --lpips-net alex --batch-size 2  > "$OUT/run_logs/formal_metrics.log" 2>&1
cp "$FORMAL/formal_metrics.json" "$OUT/run_metadata/final_metrics.json"
cat "$FORMAL/formal_metrics.json"
