#include "liw/lioOptimization.h"

#include <cnpy.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <torch/nn/functional/pooling.h>
#include "gs/loss_utils.cuh"
#include "rmgs/optimization_utils.hpp"

#define DEBUG_FILE_DIR(name) (std::string(std::string(ROOT_DIR) + "output/" + name))

namespace {

torch::Tensor RmgsLidarFrontSurfaceMask(
    const torch::Tensor& reference_depth,
    int radius_px,
    float depth_threshold_m) {
  TORCH_CHECK(reference_depth.dim() == 2, "RMGS LiDAR depth must be [H,W]");
  const auto valid = reference_depth > 0.f;
  if (radius_px <= 0) {
    return valid.to(torch::kFloat32);
  }
  const int kernel = 2 * radius_px + 1;
  // Invalid sparse-depth pixels must not become the local minimum. Using a
  // very large positive depth means -depth is very negative and therefore
  // ignored by max-pooling. Every valid center pixel contains itself in the
  // window, so its local minimum is always finite.
  const auto filled = torch::where(
      valid,
      reference_depth,
      torch::full_like(reference_depth, 1.0e4f));
  namespace F = torch::nn::functional;
  const auto local_min = -F::max_pool2d(
      -filled.unsqueeze(0).unsqueeze(0),
      F::MaxPool2dFuncOptions(kernel).stride(1).padding(radius_px));
  const auto min_depth = local_min.squeeze(0).squeeze(0);
  return (valid & (reference_depth <= min_depth + depth_threshold_m))
      .to(torch::kFloat32);
}
std::string RmgsCudaMemorySummary() {
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  const cudaError_t status = cudaMemGetInfo(&free_bytes, &total_bytes);
  if (status != cudaSuccess) {
    return std::string("cudaMemGetInfo_error=") + cudaGetErrorString(status);
  }
  std::ostringstream stream;
  stream << "free_mb=" << (free_bytes / (1024 * 1024))
         << " total_mb=" << (total_bytes / (1024 * 1024));
  return stream.str();
}

}  // namespace

void lioOptimization::optimize_vis() {
  std::chrono::time_point<std::chrono::high_resolution_clock> cool_start = std::chrono::high_resolution_clock::now();
  int rmgs_optstats_active_segment_id = -1;
  std::chrono::steady_clock::time_point rmgs_optstats_segment_started_at;
  bool rmgs_optstats_previous_loss_valid = false;
  double rmgs_optstats_previous_total_loss = 0.0;
  double rmgs_optstats_previous_rgb_l1 = 0.0;
  double rmgs_optstats_previous_ssim_loss = 0.0;
  double rmgs_optstats_previous_depth_loss = 0.0;
  torch::Tensor rmgs_optstats_window_rgb_l1_sum;
  torch::Tensor rmgs_optstats_window_ssim_loss_sum;
  torch::Tensor rmgs_optstats_window_depth_loss_sum;
  torch::Tensor rmgs_optstats_window_total_loss_sum;
  int rmgs_optstats_window_iterations = 0;
  int rmgs_optstats_window_supervised_samples = 0;
  int rmgs_optstats_window_depth_samples = 0;
  int rmgs_optstats_window_recent_cameras = 0;
  int rmgs_optstats_window_history_cameras = 0;
  double rmgs_optstats_window_render_ms = 0.0;
  double rmgs_optstats_window_loss_ms = 0.0;
  double rmgs_optstats_window_backward_ms = 0.0;
  double rmgs_optstats_window_optimizer_step_ms = 0.0;
  double rmgs_optstats_window_iteration_total_ms = 0.0;
  bool rmgs_convergence_stop_requested = false;
  int rmgs_convergence_low_gain_windows = 0;
  while (true) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (rmgs_enabled) {
      bool processed_segment = false;
      const bool should_process_segment =
          stop_thread || rmgs_ffm_request_only || rmgs_convergence_stop_requested ||
          rmgs_defer_optimization_until_input_idle_seconds > 0.0 ||
          !is_gs_started ||
          rmgs_optimization_iterations_since_insert >=
              std::max(0, rmgs_optimization_iterations_per_segment);
      if (should_process_segment) {
        do {
          processed_segment = processNextRmgsSegment();
          if (processed_segment && !rmgs_ffm_request_only) {
            rmgs_optimization_iterations_since_insert = 0;
            rmgs_convergence_stop_requested = false;
            rmgs_convergence_low_gain_windows = 0;
          }
        } while (stop_thread && processed_segment);
      }
    }
    if (stop_thread) {
      return;
    }
    if (rmgs_enabled && rmgs_ffm_request_only) {
      bool has_pending_segments = false;
      {
        std::lock_guard<std::mutex> lock(rmgs_pending_segments_mutex);
        has_pending_segments = !rmgs_pending_segments.empty();
      }
      const std::int64_t last_input_ns =
          rmgs_last_input_steady_ns.load(std::memory_order_acquire);
      const std::int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now().time_since_epoch())
                                      .count();
      const double idle_seconds = last_input_ns > 0
          ? static_cast<double>(now_ns - last_input_ns) * 1e-9
          : 0.0;
      const double shutdown_idle_seconds =
          std::max(1.0, rmgs_defer_optimization_until_input_idle_seconds);
      if (last_input_ns > 0 && registeredFrontendPipelineDrained() &&
          idle_seconds >= shutdown_idle_seconds && queueTerminalRmgsSegment()) {
        continue;
      }
      if (last_input_ns > 0 && registeredFrontendPipelineDrained() &&
          !has_pending_segments && idle_seconds >= shutdown_idle_seconds) {
        ROS_INFO_STREAM(
            "[RMGS] request-only input has been idle for " << idle_seconds
                                                            << " seconds; shutting down");
        ros::shutdown();
        return;
      }
      continue;
    }
    if (rmgs_enabled && rmgs_shutdown_after_input_idle_seconds > 0.0) {
      bool has_pending_segments = false;
      {
        std::lock_guard<std::mutex> lock(rmgs_pending_segments_mutex);
        has_pending_segments = !rmgs_pending_segments.empty();
      }
      const std::int64_t last_input_ns =
          rmgs_last_input_steady_ns.load(std::memory_order_acquire);
      const std::int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now().time_since_epoch())
                                      .count();
      const double idle_seconds = last_input_ns > 0
          ? static_cast<double>(now_ns - last_input_ns) * 1e-9
          : 0.0;
      if (last_input_ns > 0 && registeredFrontendPipelineDrained() &&
          idle_seconds >= rmgs_shutdown_after_input_idle_seconds && queueTerminalRmgsSegment()) {
        continue;
      }
      const int required_iterations =
          std::max(0, rmgs_optimization_iterations_per_segment);
      const bool optimizer_budget_complete =
          rmgs_convergence_stop_requested ||
          rmgs_optimization_iterations_since_insert >= required_iterations;
      if (last_input_ns > 0 && registeredFrontendPipelineDrained() &&
          !has_pending_segments &&
          optimizer_budget_complete &&
          idle_seconds >= rmgs_shutdown_after_input_idle_seconds) {
        ROS_INFO_STREAM(
            "[RMGS] input has been idle for " << idle_seconds
                                               << " seconds with all segments optimized; "
                                                  "shutting down cleanly");
        ros::shutdown();
        return;
      }
    }
    if (rmgs_enabled && rmgs_defer_optimization_until_input_idle_seconds > 0.0 &&
        !rmgs_optimization_started) {
      bool has_pending_segments = false;
      {
        std::lock_guard<std::mutex> lock(rmgs_pending_segments_mutex);
        has_pending_segments = !rmgs_pending_segments.empty();
      }
      const std::int64_t last_input_ns =
          rmgs_last_input_steady_ns.load(std::memory_order_acquire);
      const std::int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now().time_since_epoch())
                                      .count();
      const double idle_seconds = last_input_ns > 0
          ? static_cast<double>(now_ns - last_input_ns) * 1e-9
          : 0.0;
      if (!registeredFrontendPipelineDrained() || !is_gs_started || has_pending_segments ||
          idle_seconds < rmgs_defer_optimization_until_input_idle_seconds) {
        continue;
      }
      const int minimum_trainable_segment = std::max(
          0, rmgs_latest_inserted_segment_id - rmgs_recent_segment_count + 1);
      if (rmgs_sparse_optimizer) {
        gaussian_pro->RmgsSparseTrainingSetup(
            gsoptimParams, rmgs_visibility_ba_enabled ? 0 : minimum_trainable_segment);
      } else {
        rmgs::InitializeOptimizerIfNeeded(*gaussian_pro, gsoptimParams);
      }
      rmgs_optimization_started = true;
      ROS_INFO_STREAM(
          "[RMGS] input has been idle for " << idle_seconds
                                             << " seconds; starting deterministic optimization");
    }
    if (!is_gs_started) {
      continue;
    }

    if (!torch::cuda::is_available()) {
      // At the moment, I want to make sure that my GPU is utilized.
      std::cout << "CUDA is not available! Training on CPU." << std::endl;
      exit(-1);
    }

    const auto rmgs_optstats_iteration_started_at = std::chrono::steady_clock::now();
    const int rmgs_optstats_segment_iteration =
        rmgs_enabled ? rmgs_optimization_iterations_since_insert + 1 : 0;
    const bool rmgs_emit_optstats =
        rmgs_enabled && rmgs_optstats_segment_iteration > 0 &&
        rmgs_optstats_segment_iteration % 20 == 0;
    if (rmgs_enabled && rmgs_latest_inserted_segment_id != rmgs_optstats_active_segment_id) {
      rmgs_optstats_active_segment_id = rmgs_latest_inserted_segment_id;
      rmgs_optstats_segment_started_at = rmgs_optstats_iteration_started_at;
      rmgs_optstats_previous_loss_valid = false;
      rmgs_optstats_window_rgb_l1_sum = torch::Tensor();
      rmgs_optstats_window_ssim_loss_sum = torch::Tensor();
      rmgs_optstats_window_depth_loss_sum = torch::Tensor();
      rmgs_optstats_window_total_loss_sum = torch::Tensor();
      rmgs_optstats_window_iterations = 0;
      rmgs_optstats_window_supervised_samples = 0;
      rmgs_optstats_window_depth_samples = 0;
      rmgs_optstats_window_recent_cameras = 0;
      rmgs_optstats_window_history_cameras = 0;
      rmgs_optstats_window_render_ms = 0.0;
      rmgs_optstats_window_loss_ms = 0.0;
      rmgs_optstats_window_backward_ms = 0.0;
      rmgs_optstats_window_optimizer_step_ms = 0.0;
      rmgs_optstats_window_iteration_total_ms = 0.0;
      rmgs_convergence_stop_requested = false;
      rmgs_convergence_low_gain_windows = 0;
    }
    int rmgs_optstats_recent_camera_count = 0;
    int rmgs_optstats_history_camera_count = 0;
    int rmgs_optstats_supervised_camera_count = 0;
    int rmgs_optstats_depth_camera_count = 0;
    torch::Tensor rmgs_optstats_rgb_l1_sum;
    torch::Tensor rmgs_optstats_ssim_loss_sum;
    torch::Tensor rmgs_optstats_depth_loss_sum;
    torch::Tensor rmgs_optstats_total_loss_sum;
    double rmgs_optstats_render_ms = 0.0;
    double rmgs_optstats_backward_ms = 0.0;
    double rmgs_optstats_optimizer_step_ms = 0.0;

    // V85: reclaim inactive CUDA allocator blocks at a safe boundary.
    // Unlike the original end-of-iteration emptyCache(), this runs before
    // any render graph for the new iteration exists. It preserves V64's
    // 200-iteration GC cadence without competing with live backward/prune
    // temporaries.
    if (rmgs_enabled && gsoptimParams.empty_gpu_cache &&
        gsoptimParams.empty_iterations > 0 && iter > 0 &&
        iter % gsoptimParams.empty_iterations == 0) {
      ROS_INFO_STREAM(
          "[RMGS][GC] before iteration=" << iter << ' ' << RmgsCudaMemorySummary());
      const auto gc_started_at = std::chrono::steady_clock::now();
      c10::cuda::CUDACachingAllocator::emptyCache();
      const auto gc_milliseconds =
          std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - gc_started_at)
              .count();
      ROS_INFO_STREAM(
          "[RMGS][GC] after iteration=" << iter
          << " elapsed_ms=" << gc_milliseconds << ' ' << RmgsCudaMemorySummary());
    }

    // loop map queue and add new points to the 3d gaussians
    if (!rmgs_enabled &&
        ((new_gs_points_for_map_count != 0 && iter % 5 == 0) || new_gs_points_for_map_count > 1000)) {
      if (new_gs_points_for_map_count == 0) {
        continue;
      }

      common::Timer::Evaluate(
          gp_options_.log_time,
          ros::Time::now().toSec(),
          [&]() {
            GSLIVM::GsForMaps all_gs;
            processAndMergePointClouds(all_gs);
            gaussian_pro->addNewPointcloud(gsoptimParams, all_gs, iter, 1.f);
          },
          "optimize_vis_gsMapUpdate");
    }

    std::vector<std::vector<Camera>> optimized_cams;
    std::vector<std::vector<Camera>> optimized_cams2;
    std::vector<torch::Tensor> optimized_camera_depths;

    std::size_t camera_size = 0;
    if (rmgs_enabled) {
      std::lock_guard<std::mutex> lock(rmgs_camera_mutex);
      camera_size = std::min(
          _cameras.size(),
          std::min(rmgs_camera_segment_ids.size(), rmgs_camera_depths.size()));
    } else {
      camera_size = _cameras.size();
    }
    const std::size_t minimum_camera_count = rmgs_enabled
        ? 2
        : gp_options_.image_sliding_window * 2 + gp_options_.history_cam_per_iter + 1;
    if (camera_size < minimum_camera_count) {
      std::cout << "<=== wait for enough cameras... "
                << std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::system_clock::now().time_since_epoch())
                       .count()
                << std::endl;
      std::this_thread::sleep_for(std::chrono::seconds(1));
      continue;
    }
    // here
    {
      // std::vector<int> numbers(camera_size);
      // for (int i = 0; i < camera_size; ++i) {
      //   numbers[i] = i;
      // }

      // unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();

      // std::shuffle(numbers.begin(), numbers.end(), std::default_random_engine(seed));

      // auto curr_before = findAndErase(numbers, selected_indices_hist);

      // if (curr_before.empty()) {
      //   selected_indices_hist.clear();
      //   std::cout << "<=== optimize whole history image scequence again... " << std::endl;
      //   continue;
      // }

      // auto cams = _cameras[curr_before[0]];
      // std::cout << curr_before[0] << std::endl;
      // optimized_cams.push_back(cams);
      // for (int ii = 335; ii < 340; ++ii) {
      //   if (ii >= camera_size - 10) {
      //     continue;
      //   }

      //   auto cams = _cameras[ii];
      //   optimized_cams.push_back(cams);
      // }

      // selected_indices_hist.push_back(curr_before[0]);
    }
    if (rmgs_enabled) {
      std::lock_guard<std::mutex> lock(rmgs_camera_mutex);
      const int minimum_recent_segment = std::max(
          0, rmgs_latest_inserted_segment_id - rmgs_recent_segment_count + 1);
      std::vector<int> recent_candidates;
      std::vector<int> history_candidates;
      for (int camera_index = 0; camera_index < static_cast<int>(camera_size); ++camera_index) {
        const int camera_segment_id = rmgs_camera_segment_ids[camera_index];
        if (camera_segment_id > rmgs_latest_inserted_segment_id) {
          continue;
        }
        if (camera_segment_id >= minimum_recent_segment) {
          recent_candidates.push_back(camera_index);
        } else {
          history_candidates.push_back(camera_index);
        }
      }
      std::shuffle(
          recent_candidates.begin(), recent_candidates.end(), rmgs_sampling_generator);
      std::shuffle(
          history_candidates.begin(), history_candidates.end(), rmgs_sampling_generator);

      const int requested_recent_cameras = rmgs_visibility_ba_enabled
          ? rmgs_visibility_ba_recent_cameras_per_iter
          : gp_options_.curr_cam_per_iter;
      const int configured_history_cameras = rmgs_visibility_ba_enabled
          ? rmgs_visibility_ba_history_cameras_per_iter
          : gp_options_.history_cam_per_iter;
      const bool sample_history_this_iteration =
          rmgs_history_camera_period <= 1 ||
          rmgs_optstats_segment_iteration % rmgs_history_camera_period == 0;
      const int requested_history_cameras = sample_history_this_iteration
          ? configured_history_cameras
          : 0;
      const int recent_count = std::min<int>(
          requested_recent_cameras, recent_candidates.size());

      // V110 visibility BA: history replay is most useful when it revisits the
      // same physical surface as the current/recent views. Prefer historical
      // cameras spatially close to the first recent anchor; preserve the prior
      // random order as a fallback outside the configured radius so coverage
      // does not collapse when the trajectory has no nearby revisit.
      if (rmgs_visibility_ba_enabled && recent_count > 0 && !history_candidates.empty()) {
        const Eigen::Vector3f anchor_position =
            _cameras[recent_candidates.front()][0].Get_T();
        const double radius_squared =
            rmgs_visibility_ba_history_radius_m * rmgs_visibility_ba_history_radius_m;
        std::stable_sort(
            history_candidates.begin(),
            history_candidates.end(),
            [&](int lhs, int rhs) {
              const double lhs_distance =
                  (_cameras[lhs][0].Get_T() - anchor_position).squaredNorm();
              const double rhs_distance =
                  (_cameras[rhs][0].Get_T() - anchor_position).squaredNorm();
              const bool lhs_near =
                  rmgs_visibility_ba_history_radius_m <= 0.0 ||
                  lhs_distance <= radius_squared;
              const bool rhs_near =
                  rmgs_visibility_ba_history_radius_m <= 0.0 ||
                  rhs_distance <= radius_squared;
              if (lhs_near != rhs_near) {
                return lhs_near;
              }
              if (lhs_near && rhs_near) {
                return lhs_distance < rhs_distance;
              }
              return false;
            });
      }
      const int history_count = std::min<int>(
          requested_history_cameras, history_candidates.size());
      rmgs_optstats_recent_camera_count = recent_count;
      rmgs_optstats_history_camera_count = history_count;
      for (int index = 0; index < recent_count; ++index) {
        const int camera_index = recent_candidates[index];
        optimized_cams.push_back(_cameras[camera_index]);
        optimized_camera_depths.push_back(rmgs_camera_depths[camera_index]);
      }
      for (int index = 0; index < history_count; ++index) {
        const int camera_index = history_candidates[index];
        optimized_cams.push_back(_cameras[camera_index]);
        optimized_camera_depths.push_back(rmgs_camera_depths[camera_index]);
      }
      if (rmgs_visibility_ba_enabled && iter % 50 == 0) {
        ROS_INFO_STREAM(
            "[RMGS][VisibilityBA] camera_batch recent=" << recent_count
            << " history=" << history_count
            << " latest_segment=" << rmgs_latest_inserted_segment_id);
      }
      if (optimized_cams.empty()) {
        continue;
      }
    } else {
      auto [curr_indices, curr_before] = get_random_indices(
          camera_size,
          selected_indices_curr,
          selected_indices_hist,
          gp_options_.image_sliding_window,
          gp_options_.curr_cam_per_iter,
          gp_options_.history_cam_per_iter);

      curr_indices = findAndErase(curr_indices, selected_indices_curr);
      curr_before = findAndErase(curr_before, selected_indices_hist);

      if (curr_indices.empty() && gp_options_.image_sliding_window != 0) {
        selected_indices_curr.clear();
        std::cout << "<=== optimize whole current image scequence again... " << std::endl;
        continue;
      }

      if (curr_before.empty()) {
        selected_indices_hist.clear();
        std::cout << "<=== optimize whole history image scequence again... " << std::endl;
        continue;
      }

      common::Timer::Evaluate(
          gp_options_.log_time,
          ros::Time::now().toSec(),
          [&]() {
            // current
            // std::cout << "optimized camera: ";
            // for (int camera_index = curr_indices.size() - 1;
            //      camera_index >= std::max((int)curr_indices.size() - gp_options_.curr_cam_per_iter, 0);
            //      camera_index--) {

            int cccount_curr = 0;
            for (auto camera_index : curr_indices) {
              if (cccount_curr >= gp_options_.curr_cam_per_iter) {
                break;
              }
              // first
              selected_indices_curr.push_back(camera_index);

              auto cams = _cameras[camera_index];
              optimized_cams.push_back(cams);
              // std::cout << camera_index << " ";
              // second
              // auto cams_ref = _cameras[camera_index + 1];
              // optimized_cams.push_back(cams_ref);
              cccount_curr++;
            }

            // history
            int cccount_hist = 0;

            // std::cout << camera_size << " camera_size " << std::endl;
            for (auto camera_index : curr_before) {
              if (cccount_hist >= gp_options_.history_cam_per_iter) {
                break;
              }

              // first
              selected_indices_hist.push_back(camera_index);

              auto cams = _cameras[camera_index];
              optimized_cams.push_back(cams);

              // second
              auto cams_ref = _cameras[camera_index + 1];
              optimized_cams.push_back(cams_ref);
              cccount_hist++;

              // std::cout << camera_index << " outer " << std::endl;
              // for (int ii = 326; ii < 329; ++ii) {
              //   if (ii >= camera_size) {
              //     continue;
              //   }

              //   // std::cout << ii << " inter " << _cameras.size() << std::endl;
              //   auto cams = _cameras[ii];
              //   optimized_cams2.push_back(cams);
              // }
            }
            // std::cout << std::endl;
          },
          "optimize_vis_getCameraIndex");
    }

    std::vector<torch::Tensor> losses;
    torch::Tensor rmgs_visibility_filter;
    const bool rmgs_use_microbatch_backward =
        rmgs_enabled && rmgs_microbatch_backward;
    bool rmgs_microbatch_backward_performed = false;

    GSLIVM::GsForLosses all_gs_loss;
    // for similarity loss
    const auto rmgs_optstats_render_loss_started_at = std::chrono::steady_clock::now();
    common::Timer::Evaluate(
        gp_options_.log_time,
        ros::Time::now().toSec(),
        [&]() { processAndMergeLosses(all_gs_loss); },
        "optimize_vis_merge simi points");

    torch::Tensor simi_loss = torch::zeros({});
    common::Timer::Evaluate(
        gp_options_.log_time,
        ros::Time::now().toSec(),
        [&]() {
          if (all_gs_loss._losses.size() != 0) {
            bool re = gaussian_pro->calcSimiLoss(all_gs_loss, simi_loss, gsoptimParams.lambda_depth_simi);
            if (re) {
              losses.push_back(simi_loss);
            }
          }
        },
        "optimize_vis_calc simi loss");

    common::Timer::Evaluate(
        gp_options_.log_time,
        ros::Time::now().toSec(),
        [&]() {
          int cam_index = 0;
          const bool emit_rmgs_diagnostics = rmgs_enabled && iter % 50 == 0;
          int diagnostic_camera_count = 0;
          int diagnostic_supervised_camera_count = 0;
          int diagnostic_depth_camera_count = 0;
          int skipped_camera_count = 0;
          double support_fraction_sum = 0.0;
          double valid_depth_in_support_sum = 0.0;
          double support_pixel_sum = 0.0;
          double valid_depth_pixel_sum = 0.0;
          double safe_depth_pixel_sum = 0.0;
          double all_metric_depth_mae_sum = 0.0;
          double rgb_loss_sum = 0.0;
          double ssim_loss_sum = 0.0;
          double raw_depth_loss_sum = 0.0;
          double valid_normalized_depth_loss_sum = 0.0;
          double legacy_normalized_depth_loss_sum = 0.0;
          double alpha_normalized_depth_loss_sum = 0.0;
          double mean_depth_alpha_sum = 0.0;
          double metric_depth_signed_bias_sum = 0.0;
          double metric_depth_median_abs_sum = 0.0;
          double metric_depth_p90_abs_sum = 0.0;
          double metric_depth_inlier_05_sum = 0.0;
          double metric_depth_inlier_10_sum = 0.0;
          double metric_depth_inlier_20_sum = 0.0;
          double metric_depth_inlier_50_sum = 0.0;
          double reference_depth_mean_sum = 0.0;
          double rendered_metric_depth_mean_sum = 0.0;
          double weighted_depth_loss_sum = 0.0;
          int64_t lidar_plane_supervised_gaussians = 0;
          float lidar_plane_mean_abs_distance_m = 0.f;
          float lidar_plane_raw_loss_value = 0.f;
          float lidar_plane_weighted_loss_value = 0.f;
          int64_t lidar_plane_covariance_supervised_gaussians = 0;
          float lidar_plane_covariance_mean_abs_error_m = 0.f;
          float lidar_plane_covariance_raw_loss_value = 0.f;
          float lidar_plane_covariance_weighted_loss_value = 0.f;
          RmgsLidarPlaneGeometryStats lidar_plane_geometry_stats;

          std::vector<GSLIVM::DeltaSimi> delta_infos;

          for (auto& cam : optimized_cams2) {
            // Render
            const auto rmgs_optstats_render_started_at =
                std::chrono::steady_clock::now();
            auto [image, depth, depth_sol] = render(cam[0], gaussian_pro, background);
            rmgs_optstats_render_ms +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - rmgs_optstats_render_started_at)
                    .count();
            torch::Tensor gt_image = cam[0].Get_original_image_cuda();
            GSLIVM::DeltaSimi _delta;
            _delta.cam_pose_R = cam[0].Get_R();
            _delta.cam_pose_t = cam[0].Get_T();
            _delta.K = cam[0].Get_K().transpose();
            _delta.inv_K = _delta.K.inverse();
            _delta.depth = depth;
            _delta.depth_sol = depth_sol;
            delta_infos.push_back(_delta);

            const auto l1l = gaussian_splatting::l1_loss(image, gt_image);
            const auto ssim_loss =
                gaussian_splatting::ssim(image, gt_image, conv_window, window_size, channel);
            const auto image_loss =
                (1.f - gsoptimParams.lambda_dssim) * l1l +
                gsoptimParams.lambda_dssim * (1.f - ssim_loss);

            losses.push_back(image_loss);
          }

          const float rmgs_camera_loss_scale =
              rmgs_visibility_ba_enabled
                  ? 1.f / static_cast<float>(std::max<std::size_t>(optimized_cams.size(), 1))
                  : 1.f;

          for (auto& cam : optimized_cams) {
            // Render
            torch::Tensor camera_visibility_filter;
            const bool need_rmgs_visibility =
                rmgs_enabled &&
                (rmgs_sparse_optimizer || rmgs_lidar_plane_loss_weight > 0.f ||
                 rmgs_lidar_plane_covariance_loss_weight > 0.f || emit_rmgs_diagnostics);
            const auto rmgs_optstats_render_started_at =
                std::chrono::steady_clock::now();
            auto [image, depth, depth_sol] = render(
                cam[0],
                gaussian_pro,
                background,
                1.f,
                torch::Tensor(),
                need_rmgs_visibility ? &camera_visibility_filter : nullptr);
            rmgs_optstats_render_ms +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - rmgs_optstats_render_started_at)
                    .count();
            if (camera_visibility_filter.defined()) {
              if (rmgs_visibility_filter.defined()) {
                rmgs_visibility_filter.logical_or_(camera_visibility_filter);
              } else {
                rmgs_visibility_filter = camera_visibility_filter;
              }
            }
            torch::Tensor gt_image = cam[0].Get_original_image_cuda();
            if (!rmgs_enabled) {
              GSLIVM::DeltaSimi _delta;
              _delta.cam_pose_R = cam[0].Get_R();
              _delta.cam_pose_t = cam[0].Get_T();
              _delta.K = cam[0].Get_K().transpose();
              _delta.inv_K = _delta.K.inverse();
              _delta.depth = depth;
              _delta.depth_sol = depth_sol;
              delta_infos.push_back(_delta);
            }

            torch::Tensor l1l;
            torch::Tensor ssim_loss;
            torch::Tensor rmgs_camera_depth_loss;
            if (rmgs_enabled) {
              const auto interior_mask = gaussian_splatting::interior_support_mask(
                  depth_sol, rmgs_support_opacity_threshold, rmgs_mask_erosion_radius);
              const float support_pixels = interior_mask.sum().item<float>();
              if (emit_rmgs_diagnostics) {
                ++diagnostic_camera_count;
                support_pixel_sum += support_pixels;
                support_fraction_sum += support_pixels /
                    static_cast<double>(std::max<int64_t>(interior_mask.numel(), 1));
              }
              if (support_pixels < 1.f) {
                ++skipped_camera_count;
                ++cam_index;
                continue;
              }
              l1l = gaussian_splatting::masked_l1_loss(image, gt_image, interior_mask);
              ssim_loss = gaussian_splatting::masked_ssim(
                  image, gt_image, interior_mask, conv_window, window_size, channel);

              if (rmgs_depth_loss_weight > 0.f || emit_rmgs_diagnostics) {
                // Depth maps are stored as FP16 on CPU to control memory,
                // but all metric-depth masking/loss arithmetic is FP32.
                const auto reference_depth = optimized_camera_depths[cam_index]
                    .to(torch::kCUDA, torch::kFloat32, true);
              const auto interior_depth_mask = interior_mask.squeeze(0);
              const auto valid_depth =
                  (reference_depth > 0.f).to(torch::kFloat32) * interior_depth_mask;
              const float valid_depth_pixels = valid_depth.sum().item<float>();

              const auto accumulated_depth = depth.squeeze();
              const auto accumulated_alpha = depth_sol.squeeze().clamp_min(1e-4f);
              // CUDA rasterizer returns D=sum(z_i * alpha_i * T_i), not a
              // metric depth. Condition on a hit to obtain E[z | hit]=D/A
              // before comparing against sparse LiDAR camera-Z.
              const auto metric_depth = accumulated_depth / accumulated_alpha;

              const auto front_surface_mask = RmgsLidarFrontSurfaceMask(
                  reference_depth,
                  rmgs_depth_occlusion_radius_px,
                  rmgs_depth_occlusion_threshold_m);
              const auto alpha_mask =
                  (depth_sol.squeeze() >= rmgs_depth_min_alpha).to(torch::kFloat32);
              const auto safe_depth =
                  valid_depth * front_surface_mask * alpha_mask;
              const float safe_depth_pixels = safe_depth.sum().item<float>();

              if (emit_rmgs_diagnostics) {
                valid_depth_pixel_sum += valid_depth_pixels;
                safe_depth_pixel_sum += safe_depth_pixels;
                valid_depth_in_support_sum += valid_depth_pixels /
                    static_cast<double>(std::max(support_pixels, 1.f));
                if (valid_depth_pixels > 0.f) {
                  all_metric_depth_mae_sum +=
                      ((torch::abs(metric_depth - reference_depth) * valid_depth).sum() /
                       valid_depth.sum().clamp_min(1.f)).item<float>();
                }
              }
              if (safe_depth_pixels > 0.f) {
                const auto accumulated_depth_abs_sum =
                    (torch::abs(accumulated_depth - reference_depth) * safe_depth).sum();
                const auto metric_residual = metric_depth - reference_depth;
                const auto metric_abs_residual = metric_residual.abs();
                const auto metric_depth_abs_sum =
                    (metric_abs_residual * safe_depth).sum();
                const auto valid_normalized_depth_loss =
                    accumulated_depth_abs_sum / safe_depth.sum().clamp_min(1.f);
                const auto alpha_normalized_depth_loss =
                    metric_depth_abs_sum / safe_depth.sum().clamp_min(1.f);
                const auto legacy_normalized_depth_loss =
                    accumulated_depth_abs_sum / interior_mask.sum().clamp_min(1.f);

                // Robust metric-depth supervision. Small residuals are
                // quadratic; large residuals are linear, so any remaining
                // occlusion/calibration outliers cannot dominate geometry.
                const float depth_delta = rmgs_depth_huber_delta_m;
                const auto robust_depth = torch::where(
                    metric_abs_residual < depth_delta,
                    0.5f * metric_residual.square() / depth_delta,
                    metric_abs_residual - 0.5f * depth_delta);
                const auto raw_depth_loss =
                    (robust_depth * safe_depth).sum() / safe_depth.sum().clamp_min(1.f);
                const auto depth_loss = rmgs_depth_loss_weight * raw_depth_loss;
                if (rmgs_depth_loss_weight > 0.f) {
                  const auto optimization_depth_loss =
                      depth_loss * rmgs_camera_loss_scale;
                  rmgs_camera_depth_loss = optimization_depth_loss;
                  if (!rmgs_use_microbatch_backward) {
                    losses.push_back(optimization_depth_loss);
                  }
                }
                if (emit_rmgs_diagnostics) {
                  ++diagnostic_depth_camera_count;
                  raw_depth_loss_sum += raw_depth_loss.item<float>();
                  valid_normalized_depth_loss_sum +=
                      valid_normalized_depth_loss.item<float>();
                  alpha_normalized_depth_loss_sum +=
                      alpha_normalized_depth_loss.item<float>();
                  mean_depth_alpha_sum +=
                      ((depth_sol.squeeze() * safe_depth).sum() /
                       safe_depth.sum().clamp_min(1.f)).item<float>();
                  const auto valid_bool = safe_depth.to(torch::kBool);
                  const auto signed_residual_values =
                      (metric_depth - reference_depth).masked_select(valid_bool);
                  const auto abs_residual_values = signed_residual_values.abs();
                  const auto sorted_abs = std::get<0>(abs_residual_values.sort());
                  const int64_t residual_count = sorted_abs.numel();
                  const int64_t median_index = std::max<int64_t>(0, (residual_count - 1) / 2);
                  const int64_t p90_index = std::max<int64_t>(
                      0, std::min<int64_t>(residual_count - 1,
                          static_cast<int64_t>(std::floor(0.90 * (residual_count - 1)))));
                  metric_depth_signed_bias_sum += signed_residual_values.mean().item<float>();
                  metric_depth_median_abs_sum += sorted_abs[median_index].item<float>();
                  metric_depth_p90_abs_sum += sorted_abs[p90_index].item<float>();
                  metric_depth_inlier_05_sum +=
                      (abs_residual_values <= 0.05f).to(torch::kFloat32).mean().item<float>();
                  metric_depth_inlier_10_sum +=
                      (abs_residual_values <= 0.10f).to(torch::kFloat32).mean().item<float>();
                  metric_depth_inlier_20_sum +=
                      (abs_residual_values <= 0.20f).to(torch::kFloat32).mean().item<float>();
                  metric_depth_inlier_50_sum +=
                      (abs_residual_values <= 0.50f).to(torch::kFloat32).mean().item<float>();
                  reference_depth_mean_sum += reference_depth.masked_select(valid_bool).mean().item<float>();
                  rendered_metric_depth_mean_sum += metric_depth.masked_select(valid_bool).mean().item<float>();
                  legacy_normalized_depth_loss_sum +=
                      legacy_normalized_depth_loss.item<float>();
                  weighted_depth_loss_sum += depth_loss.item<float>();
                }
              }
              }
            } else {
              l1l = gaussian_splatting::l1_loss(image, gt_image);
              ssim_loss =
                  gaussian_splatting::ssim(image, gt_image, conv_window, window_size, channel);
            }

            auto image_loss =
                (1.f - gsoptimParams.lambda_dssim) * l1l +
                gsoptimParams.lambda_dssim * (1.f - ssim_loss);
            const auto optimization_image_loss =
                image_loss * rmgs_camera_loss_scale;

            if (rmgs_enabled) {
              ++rmgs_optstats_supervised_camera_count;
              const auto rgb_l1_detached = l1l.detach();
              const auto ssim_loss_detached = 1.f - ssim_loss.detach();
              const auto image_loss_detached = optimization_image_loss.detach();
              if (rmgs_optstats_rgb_l1_sum.defined()) {
                rmgs_optstats_rgb_l1_sum.add_(rgb_l1_detached);
                rmgs_optstats_ssim_loss_sum.add_(ssim_loss_detached);
                rmgs_optstats_total_loss_sum.add_(image_loss_detached);
              } else {
                rmgs_optstats_rgb_l1_sum = rgb_l1_detached.clone();
                rmgs_optstats_ssim_loss_sum = ssim_loss_detached.clone();
                rmgs_optstats_total_loss_sum = image_loss_detached.clone();
              }
              if (rmgs_camera_depth_loss.defined()) {
                ++rmgs_optstats_depth_camera_count;
                const auto depth_loss_detached = rmgs_camera_depth_loss.detach();
                if (rmgs_optstats_depth_loss_sum.defined()) {
                  rmgs_optstats_depth_loss_sum.add_(depth_loss_detached);
                } else {
                  rmgs_optstats_depth_loss_sum = depth_loss_detached.clone();
                }
                rmgs_optstats_total_loss_sum.add_(depth_loss_detached);
              }
            }

            if (rmgs_use_microbatch_backward) {
              torch::Tensor camera_total_loss = optimization_image_loss;
              if (rmgs_camera_depth_loss.defined()) {
                camera_total_loss = camera_total_loss + rmgs_camera_depth_loss;
              }
              const bool log_microbatch_memory =
                  rmgs_opacity_prune_interval > 0 && iter > 0 &&
                  iter % rmgs_opacity_prune_interval == 0;
              if (log_microbatch_memory) {
                ROS_INFO_STREAM(
                    "[RMGS][Microbatch] before_backward iteration=" << iter
                    << " camera=" << cam_index << ' ' << RmgsCudaMemorySummary());
              }
              const auto rmgs_optstats_backward_started_at =
                  std::chrono::steady_clock::now();
              camera_total_loss.backward();
              rmgs_optstats_backward_ms +=
                  std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() -
                      rmgs_optstats_backward_started_at)
                      .count();
              rmgs_microbatch_backward_performed = true;
              if (log_microbatch_memory) {
                ROS_INFO_STREAM(
                    "[RMGS][Microbatch] after_backward iteration=" << iter
                    << " camera=" << cam_index << ' ' << RmgsCudaMemorySummary());
              }
            } else {
              losses.push_back(optimization_image_loss);
            }
            if (emit_rmgs_diagnostics) {
              ++diagnostic_supervised_camera_count;
              rgb_loss_sum += l1l.item<float>();
              ssim_loss_sum += 1.f - ssim_loss.item<float>();
            }

            // Update status line
            if (iter % 50 == 0 && cam_index == 0) {
              auto psnr_loss = gaussian_splatting::psnr(image, gt_image);
              float psnr_value = psnr_loss.item<float>();
              float ssim_value = ssim_loss.item<float>();

              auto render_image = tensor2CvMat3X(image);
              auto gt_imagexx = tensor2CvMat3X(gt_image);

              cv::Mat mergedImage;
              cv::hconcat(render_image, gt_imagexx, mergedImage);

              std::string imagePath = gsmodelParams.output_path.string() + "/train_debug/" + cam[0].Get_image_name();

              if (!std::filesystem::exists(imagePath)) {
                cv::imwrite(imagePath, mergedImage);
              }

              std::stringstream status_line;
              status_line.imbue(std::locale(""));
              status_line << "\rIter: " << std::setw(6) << iter;
              status_line << "  Left: " << std::setw(6) << time_img_buffer.size();
              status_line << "  UpdateGP: " << std::setw(6) << all_gs_loss._losses.size();
              status_line << "  Cams: " << std::setw(6) << optimized_cams.size();
              status_line << "  Image Loss: " << std::fixed << std::setw(9) << std::setprecision(6)
                          << image_loss.item<float>();
              status_line << "  Simi Loss: " << std::fixed << std::setw(9) << std::setprecision(6)
                          << simi_loss.item<float>();
              status_line << "  Splats: " << std::setw(10) << (int)gaussian_pro->Get_xyz().size(0);
              status_line << "  PSNR: " << std::setw(10) << (float)psnr_value;
              status_line << "  SSIM: " << std::setw(10) << (float)ssim_value;
              const int curlen = status_line.str().length();
              const int ws = last_status_len - curlen;
              if (ws > 0) {
                status_line << std::string(ws, ' ');
              }
              std::cout << status_line.str() << std::flush << std::endl;
              last_status_len = curlen;
            }
            cam_index++;
          }

          if (rmgs_enabled && rmgs_latest_inserted_segment_id >= 0 &&
              rmgs_visibility_filter.defined() &&
              (rmgs_lidar_plane_loss_weight > 0.f ||
               rmgs_lidar_plane_covariance_loss_weight > 0.f ||
               emit_rmgs_diagnostics)) {
            const int minimum_trainable_segment = std::max(
                0, rmgs_latest_inserted_segment_id - rmgs_recent_segment_count + 1);
            auto raw_plane_loss = gaussian_pro->RmgsLidarPlaneLoss(
                rmgs_visibility_filter,
                rmgs_visibility_ba_enabled ? 0 : minimum_trainable_segment,
                rmgs_lidar_plane_huber_delta_m,
                &lidar_plane_supervised_gaussians,
                &lidar_plane_mean_abs_distance_m);
            const float plane_batch_scale = rmgs_visibility_ba_enabled
                ? 1.f
                : static_cast<float>(std::max<std::size_t>(optimized_cams.size(), 1));
            if (raw_plane_loss.defined()) {
              // Legacy RMGS sums per-camera RGB/depth losses. Scale each
              // single map-prior loss by the same camera count so lambda has
              // a stable meaning when the available camera batch changes.
              const auto weighted_plane_loss =
                  rmgs_lidar_plane_loss_weight * plane_batch_scale * raw_plane_loss;
              if (rmgs_lidar_plane_loss_weight > 0.f) {
                losses.push_back(weighted_plane_loss);
              }
              if (emit_rmgs_diagnostics) {
                lidar_plane_raw_loss_value = raw_plane_loss.item<float>();
                lidar_plane_weighted_loss_value = weighted_plane_loss.item<float>();
              }
            }

            auto raw_plane_covariance_loss =
                gaussian_pro->RmgsLidarPlaneCovarianceLoss(
                    rmgs_visibility_filter,
                    rmgs_visibility_ba_enabled ? 0 : minimum_trainable_segment,
                    rmgs_lidar_plane_covariance_huber_delta_m,
                    &lidar_plane_covariance_supervised_gaussians,
                    &lidar_plane_covariance_mean_abs_error_m);
            if (raw_plane_covariance_loss.defined()) {
              const auto weighted_plane_covariance_loss =
                  rmgs_lidar_plane_covariance_loss_weight * plane_batch_scale *
                  raw_plane_covariance_loss;
              if (rmgs_lidar_plane_covariance_loss_weight > 0.f) {
                losses.push_back(weighted_plane_covariance_loss);
              }
              if (emit_rmgs_diagnostics) {
                lidar_plane_covariance_raw_loss_value =
                    raw_plane_covariance_loss.item<float>();
                lidar_plane_covariance_weighted_loss_value =
                    weighted_plane_covariance_loss.item<float>();
              }
            }
            if (emit_rmgs_diagnostics) {
              lidar_plane_geometry_stats =
                  gaussian_pro->RmgsLidarPlaneGeometryStatsForVisibility(
                      rmgs_visibility_filter,
                      rmgs_visibility_ba_enabled ? 0 : minimum_trainable_segment);
            }
          }

          if (emit_rmgs_diagnostics) {
            const double camera_denominator =
                std::max(diagnostic_camera_count, 1);
            const double supervised_denominator =
                std::max(diagnostic_supervised_camera_count, 1);
            const double depth_denominator =
                std::max(diagnostic_depth_camera_count, 1);
            const int64_t visible_gaussian_count = rmgs_visibility_filter.defined()
                ? rmgs_visibility_filter.sum().item<int64_t>()
                : 0;
            std::cout << "[RMGS_DIAG] Iter=" << iter
                      << " MaskFraction=" << support_fraction_sum / camera_denominator
                      << " ValidDepthInMask=" << valid_depth_in_support_sum / camera_denominator
                      << " SupportPixels=" << support_pixel_sum
                      << " DepthPixelsRaw=" << valid_depth_pixel_sum
                      << " DepthPixelsSafe=" << safe_depth_pixel_sum
                      << " DepthGateKeep="
                      << safe_depth_pixel_sum / std::max(valid_depth_pixel_sum, 1.0)
                      << " RGB=" << rgb_loss_sum / supervised_denominator
                      << " SSIMLoss=" << ssim_loss_sum / supervised_denominator
                      << " RawDepthHuber=" << raw_depth_loss_sum / depth_denominator
                      << " DepthAllMetricMean="
                      << all_metric_depth_mae_sum / std::max(diagnostic_camera_count, 1)
                      << " DepthAccumMean="
                      << valid_normalized_depth_loss_sum / depth_denominator
                      << " DepthMetricMean="
                      << alpha_normalized_depth_loss_sum / depth_denominator
                      << " DepthAlphaMean="
                      << mean_depth_alpha_sum / depth_denominator
                      << " DepthSignedBias="
                      << metric_depth_signed_bias_sum / depth_denominator
                      << " DepthMedianAbs="
                      << metric_depth_median_abs_sum / depth_denominator
                      << " DepthP90Abs="
                      << metric_depth_p90_abs_sum / depth_denominator
                      << " DepthIn05="
                      << metric_depth_inlier_05_sum / depth_denominator
                      << " DepthIn10="
                      << metric_depth_inlier_10_sum / depth_denominator
                      << " DepthIn20="
                      << metric_depth_inlier_20_sum / depth_denominator
                      << " DepthIn50="
                      << metric_depth_inlier_50_sum / depth_denominator
                      << " RefDepthMean="
                      << reference_depth_mean_sum / depth_denominator
                      << " RenderDepthMean="
                      << rendered_metric_depth_mean_sum / depth_denominator
                      << " DepthLegacyMean="
                      << legacy_normalized_depth_loss_sum / depth_denominator
                      << " WeightedDepth=" << weighted_depth_loss_sum / depth_denominator
                      << " PlaneTotal=" << gaussian_pro->Get_lidar_plane_count()
                      << " PlaneSupervised=" << lidar_plane_supervised_gaussians
                      << " PlaneMeanAbsM=" << lidar_plane_mean_abs_distance_m
                      << " PlaneRaw=" << lidar_plane_raw_loss_value
                      << " WeightedPlane=" << lidar_plane_weighted_loss_value
                      << " PlaneCovSupervised="
                      << lidar_plane_covariance_supervised_gaussians
                      << " PlaneCovMeanAbsM="
                      << lidar_plane_covariance_mean_abs_error_m
                      << " PlaneCovRaw=" << lidar_plane_covariance_raw_loss_value
                      << " WeightedPlaneCov="
                      << lidar_plane_covariance_weighted_loss_value
                      << " PlaneNormalSigmaMeanM="
                      << lidar_plane_geometry_stats.normal_sigma_mean_m
                      << " PlaneNormalSigmaP90M="
                      << lidar_plane_geometry_stats.normal_sigma_p90_m
                      << " PlaneTargetSigmaMeanM="
                      << lidar_plane_geometry_stats.target_normal_sigma_mean_m
                      << " PlaneSigmaRatioMean="
                      << lidar_plane_geometry_stats.normal_sigma_ratio_mean
                      << " PlaneSigmaRatioP90="
                      << lidar_plane_geometry_stats.normal_sigma_ratio_p90
                      << " PlaneMinAxisAngleMeanDeg="
                      << lidar_plane_geometry_stats.min_axis_angle_mean_deg
                      << " PlaneMinAxisAngleP90Deg="
                      << lidar_plane_geometry_stats.min_axis_angle_p90_deg
                      << " Cameras=" << diagnostic_camera_count
                      << " Supervised=" << diagnostic_supervised_camera_count
                      << " DepthCameras=" << diagnostic_depth_camera_count
                      << " Skipped=" << skipped_camera_count
                      << " VisibleGaussians=" << visible_gaussian_count
                      << std::endl;
          }

          for (int tmp_i = gp_options_.curr_cam_per_iter;
               !rmgs_enabled && tmp_i < optimized_cams.size();
               tmp_i += 2) {
            auto renderedimage = gaussian_pro->calcDeltaSimi(delta_infos[tmp_i], delta_infos[tmp_i + 1]);

            auto inv_renderedimage = gaussian_splatting::inv_depth(renderedimage);
            auto inv_ref_depth = gaussian_splatting::inv_depth(delta_infos[tmp_i + 1].depth);

            auto mask_src = torch::ones_like(delta_infos[tmp_i].depth_sol, torch::kCUDA);
            auto mask_condition = delta_infos[tmp_i].depth_sol < 0.5;
            mask_src.masked_fill_(mask_condition, 0);

            auto mask_ref = torch::ones_like(delta_infos[tmp_i + 1].depth_sol, torch::kCUDA);
            auto mask_condition_ref = delta_infos[tmp_i + 1].depth_sol < 0.5;
            mask_ref.masked_fill_(mask_condition_ref, 0);

            auto rendered_image_mask = inv_renderedimage * mask_src * mask_ref;
            auto rendered_ref_image_mask = inv_ref_depth * mask_ref * mask_src;

            auto gap = torch::abs((rendered_image_mask - rendered_ref_image_mask));

            auto delta_simi_loss = gsoptimParams.lambda_delta_depth_simi * gap.mean();

            losses.push_back(delta_simi_loss);
            if (iter % 200 == 0 || delta_simi_loss.item<float>() > 0.5) {
              auto rep_image = tensor2CvMat2X(renderedimage);
              auto ref_image = tensor2CvMat2X(delta_infos[tmp_i + 1].depth);
              cv::Mat mergeddepthImage;
              cv::hconcat(rep_image, ref_image, mergeddepthImage);
              cv::imwrite(gsmodelParams.output_path.string() + "/train_debug/latest_depth.jpg", mergeddepthImage);

              // saveDepthMapAsNPY(
              //     delta_infos[tmp_i + 1].depth_sol, gsmodelParams.output_path.string() + "/train_debug/latest_sol.npy");
              // torch::Tensor merged_depth = torch::cat({rendered_image_mask, rendered_ref_image_mask}, 1);
              // saveDepthMapAsNPY(merged_depth, gsmodelParams.output_path.string() + "/train_debug/latest_depth.npy");
            }
          }
        },
        "GS_Render_verbose");

    const double rmgs_optstats_render_loss_total_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - rmgs_optstats_render_loss_started_at)
            .count();
    const double rmgs_optstats_loss_ms = std::max(
        0.0,
        rmgs_optstats_render_loss_total_ms - rmgs_optstats_render_ms -
            rmgs_optstats_backward_ms);

    common::Timer::Evaluate(
        gp_options_.log_time,
        ros::Time::now().toSec(),
        [&]() {
          torch::Tensor loss = torch::zeros({}).to(torch::kCUDA);
          for (auto& los : losses) {
            loss += los;
          }
          const bool rmgs_prune_iteration =
              rmgs_enabled && rmgs_opacity_prune_interval > 0 && iter > 0 &&
              iter % rmgs_opacity_prune_interval == 0;
          const bool has_deferred_losses = !losses.empty();
          if (has_deferred_losses) {
            if (rmgs_prune_iteration) {
              ROS_INFO_STREAM(
                  "[RMGS][Stage] before_deferred_backward iteration=" << iter << ' '
                  << RmgsCudaMemorySummary());
            }
            const auto rmgs_optstats_backward_started_at =
                std::chrono::steady_clock::now();
            loss.backward();
            rmgs_optstats_backward_ms +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() -
                    rmgs_optstats_backward_started_at)
                    .count();
            if (rmgs_prune_iteration) {
              ROS_INFO_STREAM(
                  "[RMGS][Stage] after_deferred_backward iteration=" << iter << ' '
                  << RmgsCudaMemorySummary());
            }
          }
          if (has_deferred_losses || rmgs_microbatch_backward_performed) {
            if (rmgs_enabled && rmgs_latest_inserted_segment_id >= 0) {
              const int minimum_trainable_segment = std::max(
                  0, rmgs_latest_inserted_segment_id - rmgs_recent_segment_count + 1);
              if (rmgs_sparse_optimizer) {
                const int sparse_minimum_trainable_segment =
                    rmgs_visibility_ba_enabled ? 0 : minimum_trainable_segment;
                const bool refine_history =
                    !rmgs_visibility_ba_enabled &&
                    rmgs_historical_refinement_enabled &&
                    rmgs_latest_inserted_segment_id >= rmgs_recent_segment_count &&
                    rmgs_latest_inserted_segment_id %
                            rmgs_historical_refinement_every_segments ==
                        0 &&
                    rmgs_optimization_iterations_since_insert <
                        rmgs_historical_refinement_iterations;
                if (refine_history) {
                  const int64_t refined =
                      gaussian_pro->RmgsHistoricalAppearanceStep(
                          rmgs_visibility_filter,
                          minimum_trainable_segment,
                          rmgs_historical_refinement_learning_rate_scale);
                  if (refined > 0 &&
                      rmgs_optimization_iterations_since_insert == 0) {
                    ROS_INFO_STREAM(
                        "[RMGS][History] appearance refinement at segment "
                        << rmgs_latest_inserted_segment_id << " touches "
                        << refined << " historical visible Gaussians for up to "
                        << rmgs_historical_refinement_iterations
                        << " iterations (lr_scale="
                        << rmgs_historical_refinement_learning_rate_scale << ")");
                  }
                }
                if (rmgs_prune_iteration) {
                  ROS_INFO_STREAM(
                      "[RMGS][Stage] before_sparse_step iteration=" << iter << ' '
                      << RmgsCudaMemorySummary());
                }
                const auto rmgs_optstats_step_started_at =
                    std::chrono::steady_clock::now();
                const int64_t updated_gaussians = gaussian_pro->RmgsSparseStep(
                    rmgs_visibility_filter,
                    sparse_minimum_trainable_segment,
                    rmgs_visibility_ba_enabled
                        ? rmgs_visibility_ba_min_gradient_l1
                        : -1.f);
                rmgs_optstats_optimizer_step_ms +=
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() -
                        rmgs_optstats_step_started_at)
                        .count();
                if (rmgs_visibility_ba_enabled && iter % 50 == 0) {
                  const auto segment_ids = gaussian_pro->Get_segment_ids();
                  const int64_t historical_visible =
                      minimum_trainable_segment > 0 && rmgs_visibility_filter.defined()
                          ? (rmgs_visibility_filter.view({-1}).to(torch::kBool) &
                             (segment_ids < minimum_trainable_segment))
                                .sum()
                                .item<int64_t>()
                          : 0;
                  ROS_INFO_STREAM(
                      "[RMGS][VisibilityBA] updated=" << updated_gaussians
                      << " visible_history=" << historical_visible
                      << " recent_boundary=" << minimum_trainable_segment);
                }
                if (rmgs_prune_iteration) {
                  ROS_INFO_STREAM(
                      "[RMGS][Stage] after_sparse_step iteration=" << iter << ' '
                      << RmgsCudaMemorySummary());
                }
              } else {
                gaussian_pro->MaskGradientsBySegment(minimum_trainable_segment);
              }
            }
          }
          //  Optimizer step
          if (!rmgs_enabled || !rmgs_sparse_optimizer) {
            const auto rmgs_optstats_step_started_at =
                std::chrono::steady_clock::now();
            gaussian_pro->_optimizer->step();
            gaussian_pro->_optimizer->zero_grad(true);
            rmgs_optstats_optimizer_step_ms +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() -
                    rmgs_optstats_step_started_at)
                    .count();
          }
          if (rmgs_enabled && rmgs_opacity_prune_interval > 0 && iter > 0 &&
              iter % rmgs_opacity_prune_interval == 0) {
            // Backward and the optimizer step are complete. Drop the render
            // graphs and visibility union before full-model compaction so
            // index_select does not compete with dead temporaries for VRAM.
            // This changes only tensor lifetime; pruning indices and values
            // remain exactly the same.
            losses.clear();
            rmgs_visibility_filter = torch::Tensor();
            ROS_INFO_STREAM(
                "[RMGS][Stage] before_opacity_prune iteration=" << iter << ' '
                << RmgsCudaMemorySummary());
            const auto prune_started_at = std::chrono::steady_clock::now();
            const int removed = gaussian_pro->PruneLowOpacity(
                rmgs_opacity_prune_threshold, rmgs_max_prune_ratio);
            const auto prune_milliseconds =
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - prune_started_at)
                    .count();
            if (removed > 0) {
              if (!rmgs_cascaded_init_options.persistent_duplicate_index) {
                rmgs_existing_means_dirty = true;
              }
              ROS_INFO_STREAM(
                  "[RMGS] pruned " << removed << " low-opacity Gaussians at iteration " << iter);
            }
            ROS_INFO_STREAM(
                "[RMGS][Timing] opacity prune iteration=" << iter
                << " removed=" << removed
                << " elapsed_ms=" << prune_milliseconds);
            ROS_INFO_STREAM(
                "[RMGS][Stage] after_opacity_prune iteration=" << iter << ' '
                << RmgsCudaMemorySummary());
          }
        },
        "Backward_Step_verbose");

    common::Timer::Evaluate(
        gp_options_.log_time,
        ros::Time::now().toSec(),
        [&]() {
          if (!rmgs_enabled && gsoptimParams.empty_gpu_cache &&
              iter % gsoptimParams.empty_iterations == 0) {
            c10::cuda::CUDACachingAllocator::emptyCache();
          }
        },
        "optimize_vis_emptyGPUCache");

    if (rmgs_enabled && rmgs_optstats_supervised_camera_count > 0) {
      auto accumulate_window_tensor = [](torch::Tensor& window, const torch::Tensor& value) {
        if (!value.defined()) {
          return;
        }
        if (window.defined()) {
          window.add_(value);
        } else {
          window = value.clone();
        }
      };
      accumulate_window_tensor(
          rmgs_optstats_window_rgb_l1_sum, rmgs_optstats_rgb_l1_sum);
      accumulate_window_tensor(
          rmgs_optstats_window_ssim_loss_sum, rmgs_optstats_ssim_loss_sum);
      accumulate_window_tensor(
          rmgs_optstats_window_depth_loss_sum, rmgs_optstats_depth_loss_sum);
      accumulate_window_tensor(
          rmgs_optstats_window_total_loss_sum, rmgs_optstats_total_loss_sum);
      ++rmgs_optstats_window_iterations;
      rmgs_optstats_window_supervised_samples +=
          rmgs_optstats_supervised_camera_count;
      rmgs_optstats_window_depth_samples += rmgs_optstats_depth_camera_count;
      rmgs_optstats_window_recent_cameras += rmgs_optstats_recent_camera_count;
      rmgs_optstats_window_history_cameras += rmgs_optstats_history_camera_count;
      rmgs_optstats_window_render_ms += rmgs_optstats_render_ms;
      rmgs_optstats_window_loss_ms += rmgs_optstats_loss_ms;
      rmgs_optstats_window_backward_ms += rmgs_optstats_backward_ms;
      rmgs_optstats_window_optimizer_step_ms += rmgs_optstats_optimizer_step_ms;
      const double iteration_total_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() -
              rmgs_optstats_iteration_started_at)
              .count();
      rmgs_optstats_window_iteration_total_ms += iteration_total_ms;

      if (rmgs_emit_optstats && rmgs_optstats_window_iterations > 0) {
        const double supervised_denominator = static_cast<double>(
            std::max(rmgs_optstats_window_supervised_samples, 1));
        const double depth_denominator = static_cast<double>(
            std::max(rmgs_optstats_window_depth_samples, 1));
        const double iteration_denominator =
            static_cast<double>(rmgs_optstats_window_iterations);
        const double rgb_l1 =
            rmgs_optstats_window_rgb_l1_sum.item<double>() /
            supervised_denominator;
        const double ssim_loss =
            rmgs_optstats_window_ssim_loss_sum.item<double>() /
            supervised_denominator;
        const double depth_loss = rmgs_optstats_window_depth_loss_sum.defined()
            ? rmgs_optstats_window_depth_loss_sum.item<double>() / depth_denominator
            : 0.0;
        const double total_loss =
            rmgs_optstats_window_total_loss_sum.item<double>() /
            iteration_denominator;
        const double delta_loss_20 = rmgs_optstats_previous_loss_valid
            ? rmgs_optstats_previous_total_loss - total_loss
            : std::numeric_limits<double>::quiet_NaN();
        const double delta_rgb_20 = rmgs_optstats_previous_loss_valid
            ? rmgs_optstats_previous_rgb_l1 - rgb_l1
            : std::numeric_limits<double>::quiet_NaN();
        const double delta_ssim_20 = rmgs_optstats_previous_loss_valid
            ? rmgs_optstats_previous_ssim_loss - ssim_loss
            : std::numeric_limits<double>::quiet_NaN();
        const double delta_depth_20 = rmgs_optstats_previous_loss_valid
            ? rmgs_optstats_previous_depth_loss - depth_loss
            : std::numeric_limits<double>::quiet_NaN();
        const double segment_elapsed_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() -
                rmgs_optstats_segment_started_at)
                .count();
        ROS_INFO_STREAM(
            std::fixed << std::setprecision(6)
            << "[RMGS][OptStats] segment_id=" << rmgs_optstats_active_segment_id
            << " segment_iteration=" << rmgs_optstats_segment_iteration
            << " global_iteration=" << (iter + 1)
            << " recent_camera_count="
            << rmgs_optstats_window_recent_cameras / iteration_denominator
            << " history_camera_count="
            << rmgs_optstats_window_history_cameras / iteration_denominator
            << " rgb_l1=" << rgb_l1
            << " ssim_loss=" << ssim_loss
            << " depth_loss=" << depth_loss
            << " total_loss=" << total_loss
            << " render_ms="
            << rmgs_optstats_window_render_ms / iteration_denominator
            << " loss_ms="
            << rmgs_optstats_window_loss_ms / iteration_denominator
            << " backward_ms="
            << rmgs_optstats_window_backward_ms / iteration_denominator
            << " optimizer_step_ms="
            << rmgs_optstats_window_optimizer_step_ms / iteration_denominator
            << " iteration_total_ms="
            << rmgs_optstats_window_iteration_total_ms / iteration_denominator
            << " delta_loss_20=" << delta_loss_20
            << " delta_rgb_20=" << delta_rgb_20
            << " delta_ssim_20=" << delta_ssim_20
            << " delta_depth_20=" << delta_depth_20
            << " segment_elapsed_ms=" << segment_elapsed_ms);
        const bool low_gain_window =
            rmgs_convergence_early_stop_enabled &&
            rmgs_optstats_segment_iteration >= rmgs_convergence_min_iterations &&
            rmgs_optstats_previous_loss_valid &&
            std::isfinite(delta_rgb_20) && std::isfinite(delta_ssim_20) &&
            std::isfinite(delta_depth_20) &&
            delta_rgb_20 < rmgs_convergence_rgb_threshold &&
            delta_ssim_20 < rmgs_convergence_ssim_threshold &&
            delta_depth_20 < rmgs_convergence_depth_threshold;
        rmgs_convergence_low_gain_windows = low_gain_window
            ? rmgs_convergence_low_gain_windows + 1
            : 0;
        if (rmgs_convergence_early_stop_enabled &&
            !rmgs_convergence_stop_requested &&
            rmgs_convergence_low_gain_windows >=
                rmgs_convergence_patience_windows) {
          rmgs_convergence_stop_requested = true;
          ROS_INFO_STREAM(
              std::fixed << std::setprecision(6)
              << "[RMGS][EarlyStop] segment_id=" << rmgs_optstats_active_segment_id
              << " effective_iterations=" << rmgs_optstats_segment_iteration
              << " low_gain_windows=" << rmgs_convergence_low_gain_windows
              << " delta_rgb_20=" << delta_rgb_20
              << " delta_ssim_20=" << delta_ssim_20
              << " delta_depth_20=" << delta_depth_20);
        }
        rmgs_optstats_previous_total_loss = total_loss;
        rmgs_optstats_previous_rgb_l1 = rgb_l1;
        rmgs_optstats_previous_ssim_loss = ssim_loss;
        rmgs_optstats_previous_depth_loss = depth_loss;
        rmgs_optstats_previous_loss_valid = true;
        rmgs_optstats_window_rgb_l1_sum = torch::Tensor();
        rmgs_optstats_window_ssim_loss_sum = torch::Tensor();
        rmgs_optstats_window_depth_loss_sum = torch::Tensor();
        rmgs_optstats_window_total_loss_sum = torch::Tensor();
        rmgs_optstats_window_iterations = 0;
        rmgs_optstats_window_supervised_samples = 0;
        rmgs_optstats_window_depth_samples = 0;
        rmgs_optstats_window_recent_cameras = 0;
        rmgs_optstats_window_history_cameras = 0;
        rmgs_optstats_window_render_ms = 0.0;
        rmgs_optstats_window_loss_ms = 0.0;
        rmgs_optstats_window_backward_ms = 0.0;
        rmgs_optstats_window_optimizer_step_ms = 0.0;
        rmgs_optstats_window_iteration_total_ms = 0.0;
      }
    }
    iter++;
    if (rmgs_enabled) {
      ++rmgs_optimization_iterations_since_insert;
    }
    if (rmgs_enabled && rmgs_max_optimization_iterations > 0 &&
        iter >= rmgs_max_optimization_iterations) {
      ROS_INFO_STREAM(
          "[RMGS] reached optimization iteration limit "
          << rmgs_max_optimization_iterations << "; shutting down cleanly");
      ros::shutdown();
      return;
    }
  }
}
std::vector<int> lioOptimization::findAndErase(std::vector<int>& vec1, const std::vector<int>& vec2) {
  for (auto it = vec1.begin(); it != vec1.end();) {
    if (std::find(vec2.begin(), vec2.end(), *it) != vec2.end()) {
      vec1.erase(it);
    } else {
      ++it;
    }
  }
  return vec1;
}
std::pair<std::vector<int>, std::vector<int>> lioOptimization::get_random_indices(
    int max_size,
    std::vector<int> exist_curr,
    std::vector<int> exist_hist,
    int window_size,
    int curr_size,
    int hist_size) {

  const int split_index = std::max(0, max_size - window_size);
  std::vector<int> indices_recent_sample;
  std::vector<int> indices_before_sample;

  if (window_size > 0 && curr_size > 0) {
    std::vector<int> recent_candidates;
    recent_candidates.reserve(max_size - split_index);
    for (int i = split_index; i < max_size; ++i) {
      recent_candidates.push_back(i);
    }

    std::vector<int> valid_recent;
    for (int idx : recent_candidates) {
      if (std::find(exist_curr.begin(), exist_curr.end(), idx) == exist_curr.end()) {
        valid_recent.push_back(idx);
      }
    }

    int sample_count = std::min(curr_size, static_cast<int>(valid_recent.size()));
    indices_recent_sample = std::vector<int>(valid_recent.begin(), valid_recent.begin() + sample_count);
  }

  if (split_index > 0 && hist_size > 0) {
    std::vector<int> before_candidates;
    before_candidates.reserve(split_index);
    for (int i = 0; i < split_index; ++i) {
      before_candidates.push_back(i);
    }

    std::vector<int> valid_before;
    for (int idx : before_candidates) {
      if (std::find(exist_hist.begin(), exist_hist.end(), idx) == exist_hist.end()) {
        valid_before.push_back(idx);
      }
    }

    std::random_device rd;
    std::mt19937 gen(rd());
    std::shuffle(valid_before.begin(), valid_before.end(), gen);

    int sample_count = std::min(hist_size, static_cast<int>(valid_before.size()));
    indices_before_sample = std::vector<int>(valid_before.begin(), valid_before.begin() + sample_count);
  }

  return std::make_pair(indices_recent_sample, indices_before_sample);
}
