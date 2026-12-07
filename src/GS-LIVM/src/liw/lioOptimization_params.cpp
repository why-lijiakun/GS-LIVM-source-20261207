#include "liw/lioOptimization.h"

#include <cnpy.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <torch/nn/functional/pooling.h>
#include "gs/loss_utils.cuh"

#define DEBUG_FILE_DIR(name) (std::string(std::string(ROOT_DIR) + "output/" + name))

void lioOptimization::readParameters() {
  int para_int;
  double para_double;
  float para_float;
  bool para_bool;
  std::string str_temp;

  nh.param<std::string>("bag_path", save_bag_path, "");

  // common
  nh.param<std::string>("common/lidar_topic", lidar_topic, "/points_raw");
  nh.param<std::string>("common/imu_topic", imu_topic, "/imu_raw");
  nh.param<std::string>("common/image_topic", image_topic, "/image_raw");
  nh.param<std::string>("common/image_type", str_temp, "RGB8");
  if (str_temp == "RGB8")
    image_type = RGB8;
  else if (str_temp == "COMPRESSED")
    image_type = COMPRESSED;
  else
    std::cout << "The `image type` " << str_temp << " is not supported." << std::endl;

  nh.param<double>(
      "common/image_time_offset_seconds",
      image_time_offset_seconds,
      0.0);

  nh.param<bool>("frontend/registered/enabled", registered_frontend_enabled, false);
  nh.param<std::string>("frontend/registered/image_topic", registered_image_topic, registered_image_topic);
  nh.param<std::string>("frontend/registered/cloud_topic", registered_cloud_topic, registered_cloud_topic);
  nh.param<std::string>("frontend/registered/odometry_topic", registered_odom_topic, registered_odom_topic);
  nh.param<std::string>("frontend/registered/world_frame", registered_world_frame, registered_world_frame);
  nh.param<double>("frontend/registered/max_sync_gap_seconds", registered_max_sync_gap_seconds, registered_max_sync_gap_seconds);
  nh.param<double>("frontend/registered/image_time_offset_seconds", registered_image_time_offset_seconds, registered_image_time_offset_seconds);
  nh.param<int>("frontend/registered/sync_queue_size", registered_sync_queue_size, registered_sync_queue_size);
  nh.param<int>("frontend/registered/min_cloud_points", registered_min_cloud_points, registered_min_cloud_points);
  registered_sync_queue_size = std::max(10, registered_sync_queue_size);
  registered_min_cloud_points = std::max(1, registered_min_cloud_points);

  nh.param<bool>("external_pose/enabled", external_pose_enabled, false);
  nh.param<bool>(
      "external_pose/consistent_deskew", external_pose_consistent_deskew, false);
  nh.param<std::string>("external_pose/trajectory_file", external_pose_file, "");
  nh.param<std::string>(
      "external_pose/covariance_file", external_pose_covariance_file, "");
  nh.param<double>(
      "external_pose/time_offset_seconds",
      external_pose_time_offset_seconds,
      0.0);
  nh.param<double>(
      "external_pose/max_boundary_gap_seconds",
      external_pose_max_boundary_gap_seconds,
      0.5);
  nh.param<double>(
      "external_pose/max_interpolation_gap_seconds",
      external_pose_max_interpolation_gap_seconds,
      0.2);
  nh.param<double>(
      "external_pose/fallback_translation_stddev",
      external_pose_fallback_translation_stddev,
      0.02);
  double external_pose_fallback_rotation_stddev_deg = 0.2;
  nh.param<double>(
      "external_pose/fallback_rotation_stddev_deg",
      external_pose_fallback_rotation_stddev_deg,
      0.2);
  external_pose_fallback_rotation_stddev_rad =
      external_pose_fallback_rotation_stddev_deg * M_PI / 180.0;

  nh.param<int>("common/point_filter_num", para_int, 1);
  cloud_pro->setPointFilterNum(para_int);
  nh.param<int>("common/image_filter_num", image_filter_num, 1);
  nh.param<std::vector<double>>("common/gravity_acc", v_G, std::vector<double>());
  nh.param<bool>("debug_output", debug_output, false);
  nh.param<std::string>("output_path", output_path, gsmodelParams.output_path.string());
  gsmodelParams.output_path = output_path;
  std::filesystem::create_directories(gsmodelParams.output_path / "train_debug");

  // LiDAR parameter
  nh.param<int>("lidar_parameter/lidar_type", para_int, LIVOX);
  cloud_pro->setLidarType(para_int);
  nh.param<int>("lidar_parameter/N_SCANS", para_int, -16);
  cloud_pro->setNumScans(para_int);
  nh.param<int>("lidar_parameter/SCAN_RATE", para_int, -10);
  cloud_pro->setScanRate(para_int);
  nh.param<int>("lidar_parameter/time_unit", para_int, US);
  cloud_pro->setTimeUnit(para_int);
  nh.param<double>("lidar_parameter/blind", para_double, -0.01);
  cloud_pro->setBlind(para_double);
  nh.param<double>("lidar_parameter/det_range", para_double, -100);
  cloud_pro->setDetRange(para_double);

  // IMU parameter
  nh.param<double>("imu_parameter/acc_cov", para_double, -0.1);
  eskf_pro->setAccCov(para_double);
  nh.param<double>("imu_parameter/gyr_cov", para_double, -0.1);
  eskf_pro->setGyrCov(para_double);
  nh.param<double>("imu_parameter/b_acc_cov", para_double, -0.0001);
  eskf_pro->setBiasAccCov(para_double);
  nh.param<double>("imu_parameter/b_gyr_cov", para_double, -0.0001);
  eskf_pro->setBiasGyrCov(para_double);

  nh.param<bool>("imu_parameter/time_diff_enable", time_diff_enable, false);

  // camera parameter
  nh.param<int>("camera_parameter/image_width", para_int, -640);
  img_pro->setImageWidth(para_int);
  image_width_verify = para_int;
  nh.param<int>("camera_parameter/image_height", para_int, -480);
  img_pro->setImageHeight(para_int);
  image_height_verify = para_int;

  nh.param<double>("camera_parameter/image_resize_ratio", para_double, -1.0);
  img_pro->setImageRatio(para_double);
  nh.param<std::vector<double>>("camera_parameter/camera_intrinsic", v_camera_intrinsic, std::vector<double>());
  nh.param<std::vector<double>>("camera_parameter/camera_dist_coeffs", v_camera_dist_coeffs, std::vector<double>());

  // extrinsic parameter
  nh.param<bool>("extrinsic_parameter/extrinsic_enable", extrin_enable, true);
  nh.param<std::vector<double>>(
      "extrinsic_parameter/extrinsic_t_imu_lidar", v_extrin_t_imu_lidar, std::vector<double>());
  nh.param<std::vector<double>>(
      "extrinsic_parameter/extrinsic_R_imu_lidar", v_extrin_R_imu_lidar, std::vector<double>());
  nh.param<std::vector<double>>(
      "extrinsic_parameter/extrinsic_t_imu_camera", v_extrin_t_imu_camera, std::vector<double>());
  nh.param<std::vector<double>>(
      "extrinsic_parameter/extrinsic_R_imu_camera", v_extrin_R_imu_camera, std::vector<double>());

  // state estimation parameters
  nh.param<double>("odometry_options/init_voxel_size", odometry_options.init_voxel_size, -0.2);
  nh.param<double>("odometry_options/init_sample_voxel_size", odometry_options.init_sample_voxel_size, -1.0);
  nh.param<int>("odometry_options/init_num_frames", odometry_options.init_num_frames, -20);
  nh.param<double>("odometry_options/voxel_size", odometry_options.voxel_size, -0.5);
  nh.param<double>("odometry_options/sample_voxel_size", odometry_options.sample_voxel_size, -1.5);
  nh.param<double>("odometry_options/max_distance", odometry_options.max_distance, -100.0);
  nh.param<int>("odometry_options/max_num_points_in_voxel", odometry_options.max_num_points_in_voxel, -20);
  nh.param<double>("odometry_options/min_distance_points", odometry_options.min_distance_points, -0.1);
  nh.param<double>("odometry_options/distance_error_threshold", odometry_options.distance_error_threshold, -5.0);

  nh.param<std::string>("odometry_options/motion_compensation", str_temp, "CONSTANT_VELOCITY");
  if (str_temp == "IMU")
    odometry_options.motion_compensation = IMU;
  else if (str_temp == "CONSTANT_VELOCITY")
    odometry_options.motion_compensation = CONSTANT_VELOCITY;
  else
    std::cout << "The `motion_compensation` " << str_temp << " is not supported." << std::endl;

  nh.param<std::string>("odometry_options/initialization", str_temp, "INIT_IMU");
  if (str_temp == "INIT_IMU")
    odometry_options.initialization = INIT_IMU;
  else if (str_temp == "INIT_CONSTANT_VELOCITY")
    odometry_options.initialization = INIT_CONSTANT_VELOCITY;
  else
    std::cout << "The `state_initialization` " << str_temp << " is not supported." << std::endl;

  icpOptions optimize_options;
  nh.param<int>(
      "icp_options/threshold_voxel_occupancy", odometry_options.optimize_options.threshold_voxel_occupancy, -1);
  nh.param<double>("icp_options/size_voxel_map", odometry_options.optimize_options.size_voxel_map, -1.0);
  nh.param<int>("icp_options/num_iters_icp", odometry_options.optimize_options.num_iters_icp, -5);
  nh.param<int>("icp_options/min_number_neighbors", odometry_options.optimize_options.min_number_neighbors, -20);
  nh.param<int>("icp_options/voxel_neighborhood", odometry_options.optimize_options.voxel_neighborhood, -1);
  nh.param<double>("icp_options/power_planarity", odometry_options.optimize_options.power_planarity, -2.0);
  nh.param<bool>(
      "icp_options/estimate_normal_from_neighborhood",
      odometry_options.optimize_options.estimate_normal_from_neighborhood,
      true);
  nh.param<int>("icp_options/max_number_neighbors", odometry_options.optimize_options.max_number_neighbors, -20);
  nh.param<double>("icp_options/max_dist_to_plane_icp", odometry_options.optimize_options.max_dist_to_plane_icp, -0.3);
  nh.param<double>(
      "icp_options/threshold_orientation_norm", odometry_options.optimize_options.threshold_orientation_norm, -0.0001);
  nh.param<double>(
      "icp_options/threshold_translation_norm", odometry_options.optimize_options.threshold_translation_norm, -0.001);
  nh.param<int>("icp_options/max_num_residuals", odometry_options.optimize_options.max_num_residuals, -1);
  nh.param<int>("icp_options/min_num_residuals", odometry_options.optimize_options.min_num_residuals, -100);
  nh.param<int>("icp_options/num_closest_neighbors", odometry_options.optimize_options.num_closest_neighbors, -1);
  nh.param<double>("icp_options/weight_alpha", odometry_options.optimize_options.weight_alpha, -0.9);
  nh.param<double>("icp_options/weight_neighborhood", odometry_options.optimize_options.weight_neighborhood, -0.1);
  nh.param<bool>("icp_options/debug_print", odometry_options.optimize_options.debug_print, true);
  nh.param<bool>("icp_options/debug_viz", odometry_options.optimize_options.debug_viz, false);

  nh.param<double>("map_options/size_voxel_map", map_options.size_voxel_map, -0.1);
  nh.param<int>("map_options/max_num_points_in_voxel", map_options.max_num_points_in_voxel, -20);
  nh.param<double>("map_options/min_distance_points", map_options.min_distance_points, -0.01);
  nh.param<int>("map_options/add_point_step", map_options.add_point_step, -4);
  nh.param<int>("map_options/pub_point_minimum_views", map_options.pub_point_minimum_views, -3);

  nh.param<double>("map_options/max_delta_trans", map_options.max_delta_trans, 0.0);
  nh.param<double>("map_options/max_delta_degree", map_options.max_delta_degree, 0.0);

  // gp options
  nh.param<bool>("gp3d/full_cover", gp_options_.full_cover, false);
  nh.param<bool>("gp3d/debug", gp_options_.debug, false);
  nh.param<bool>("gp3d/log_time", gp_options_.log_time, false);
  img_pro->setLogtime(gp_options_.log_time);

  nh.param<int>("gp3d/min_points_num_to_gp", gp_options_.min_points_num_to_gp, 0);
  nh.param<int>("gp3d/num_gp_side", gp_options_.num_gp_side, 0);
  nh.param<int>("gp3d/curr_cam_per_iter", gp_options_.curr_cam_per_iter, 0);
  nh.param<int>("gp3d/neighbour_size", gp_options_.neighbour_size, 0);
  nh.param<int>("gp3d/image_sliding_window", gp_options_.image_sliding_window, 0);

  nh.param<double>("gp3d/grid", gp_options_.grid, 0.0);
  nh.param<double>("gp3d/kernel_size", gp_options_.kernel_size, 0.0);
  nh.param<double>("gp3d/variance_sensor", gp_options_.variance_sensor, 0.0);
  nh.param<double>("gp3d/eigen_1", gp_options_.eigen_1, 0.0);
  nh.param<double>("gp3d/max_var_mean", gp_options_.max_var_mean, 0.0);
  nh.param<int>("gp3d/history_cam_per_iter", gp_options_.history_cam_per_iter, 0.0);

  // gsoptime options
  nh.param<int>("gs/empty_iterations", gsoptimParams.empty_iterations, 0);

  nh.param<float>("gs/scale_factor", gsoptimParams.scale_factor, 0.0f);
  nh.param<float>("gs/position_lr_init", gsoptimParams.position_lr_init, 0.0f);
  nh.param<float>("gs/position_lr_final", gsoptimParams.position_lr_final, 0.0f);
  nh.param<float>("gs/position_lr_delay_mult", gsoptimParams.position_lr_delay_mult, 0.0f);
  nh.param<float>("gs/feature_lr", gsoptimParams.feature_lr, 0.0f);
  nh.param<float>("gs/percent_dense", gsoptimParams.percent_dense, 0.0f);
  nh.param<float>("gs/opacity_lr", gsoptimParams.opacity_lr, 0.0f);
  nh.param<float>("gs/scaling_lr", gsoptimParams.scaling_lr, 0.0f);
  nh.param<float>("gs/rotation_lr", gsoptimParams.rotation_lr, 0.0f);
  nh.param<float>("gs/lambda_dssim", gsoptimParams.lambda_dssim, 0.0f);
  nh.param<float>("gs/lambda_depth_simi", gsoptimParams.lambda_depth_simi, 0.0f);
  nh.param<float>("gs/lambda_delta_depth_simi", gsoptimParams.lambda_delta_depth_simi, 0.0f);

  nh.param<bool>("gs/empty_gpu_cache", gsoptimParams.empty_gpu_cache, false);

  nh.param<int>("gs/sh_degree", gsmodelParams.sh_degree, 0);

  nh.param<bool>("rmgs/enabled", rmgs_enabled, false);
  nh.param<int>("rmgs/min_segment_points", rmgs_min_segment_points, 500);
  nh.param<int>("rmgs/recent_segment_count", rmgs_recent_segment_count, 10);
  nh.param<int>("rmgs/random_seed", rmgs_random_seed, 42);
  rmgs_sampling_generator.seed(static_cast<std::mt19937::result_type>(rmgs_random_seed));
  nh.param<bool>("rmgs/ffm_enabled", rmgs_ffm_enabled, false);
  nh.param<bool>(
      "rmgs/ffm_geometry_enabled",
      rmgs_cascaded_init_options.ffm_geometry_enabled,
      true);
  nh.param<bool>(
      "rmgs/ffm_scale_enabled",
      rmgs_cascaded_init_options.ffm_scale_enabled,
      true);
  nh.param<bool>(
      "rmgs/ffm_scale_normalize_by_max",
      rmgs_cascaded_init_options.ffm_scale_normalize_by_max,
      false);
  nh.param<bool>(
      "rmgs/ffm_rotation_enabled",
      rmgs_cascaded_init_options.ffm_rotation_enabled,
      true);
  nh.param<double>(
      "rmgs/ffm_opacity_override",
      rmgs_cascaded_init_options.ffm_opacity_override,
      -1.0);
  nh.param<bool>("rmgs/ffm_request_only", rmgs_ffm_request_only, false);
  nh.param<bool>(
      "rmgs/ffm_reuse_existing", rmgs_ffm_reuse_existing, false);
  nh.param<int>("rmgs/ffm_timeout_seconds", rmgs_ffm_timeout_seconds, 180);
  nh.param<int>("rmgs/ffm_border_pixels", rmgs_ffm_border_pixels, 8);
  nh.param<float>("rmgs/ffm_minimum_opacity", rmgs_ffm_minimum_opacity, 0.05f);
  nh.param<std::string>(
      "rmgs/ffm_request_directory",
      rmgs_ffm_request_directory,
      (gsmodelParams.output_path / "ffm").string());
  if (rmgs_ffm_request_directory.empty()) {
    rmgs_ffm_request_directory = (gsmodelParams.output_path / "ffm").string();
  }
  nh.param<int>("rmgs/opacity_prune_interval", rmgs_opacity_prune_interval, 100);
  nh.param<int>("rmgs/mask_erosion_radius", rmgs_mask_erosion_radius, 3);
  nh.param<float>(
      "rmgs/support_opacity_threshold", rmgs_support_opacity_threshold, 0.05f);
  nh.param<float>("rmgs/depth_loss_weight", rmgs_depth_loss_weight, 0.0f);
  nh.param<float>("rmgs/depth_min_alpha", rmgs_depth_min_alpha, 0.90f);
  nh.param<int>(
      "rmgs/depth_occlusion_radius_px", rmgs_depth_occlusion_radius_px, 2);
  nh.param<float>(
      "rmgs/depth_occlusion_threshold_m",
      rmgs_depth_occlusion_threshold_m,
      0.20f);
  nh.param<float>(
      "rmgs/depth_huber_delta_m", rmgs_depth_huber_delta_m, 0.10f);
  nh.param<float>(
      "rmgs/lidar_plane_loss_weight", rmgs_lidar_plane_loss_weight, 0.0f);
  nh.param<float>(
      "rmgs/lidar_plane_huber_delta_m", rmgs_lidar_plane_huber_delta_m, 0.02f);
  nh.param<float>(
      "rmgs/lidar_plane_covariance_loss_weight",
      rmgs_lidar_plane_covariance_loss_weight,
      0.0f);
  nh.param<float>(
      "rmgs/lidar_plane_covariance_huber_delta_m",
      rmgs_lidar_plane_covariance_huber_delta_m,
      0.005f);
  rmgs_depth_loss_weight = std::max(0.f, rmgs_depth_loss_weight);
  rmgs_depth_min_alpha = std::clamp(rmgs_depth_min_alpha, 0.f, 1.f);
  rmgs_depth_occlusion_radius_px = std::max(0, rmgs_depth_occlusion_radius_px);
  rmgs_depth_occlusion_threshold_m =
      std::max(0.f, rmgs_depth_occlusion_threshold_m);
  rmgs_depth_huber_delta_m = std::max(1e-4f, rmgs_depth_huber_delta_m);
  rmgs_lidar_plane_loss_weight = std::max(0.f, rmgs_lidar_plane_loss_weight);
  rmgs_lidar_plane_huber_delta_m =
      std::max(1e-4f, rmgs_lidar_plane_huber_delta_m);
  rmgs_lidar_plane_covariance_loss_weight =
      std::max(0.f, rmgs_lidar_plane_covariance_loss_weight);
  rmgs_lidar_plane_covariance_huber_delta_m =
      std::max(1e-5f, rmgs_lidar_plane_covariance_huber_delta_m);
  nh.param<float>("rmgs/opacity_prune_threshold", rmgs_opacity_prune_threshold, 0.01f);
  nh.param<float>("rmgs/max_prune_ratio", rmgs_max_prune_ratio, 0.02f);
  nh.param<int>("rmgs/max_gaussians", rmgs_max_gaussians, 0);
  nh.param<int>(
      "rmgs/max_gaussian_headroom", rmgs_max_gaussian_headroom, 100000);
  rmgs_max_gaussian_headroom = std::max(0, rmgs_max_gaussian_headroom);
  nh.param<int>(
      "rmgs/max_gaussians_minimum_per_historical_segment",
      rmgs_max_gaussians_minimum_per_historical_segment,
      0);
  rmgs_max_gaussians_minimum_per_historical_segment = std::max(
      0, rmgs_max_gaussians_minimum_per_historical_segment);
  nh.param<bool>(
      "rmgs/capacity_balance_by_initial_segment_count",
      rmgs_capacity_balance_by_initial_segment_count,
      false);
  nh.param<int>(
      "rmgs/max_optimization_iterations", rmgs_max_optimization_iterations, 0);
  nh.param<int>(
      "rmgs/optimization_iterations_per_segment",
      rmgs_optimization_iterations_per_segment,
      0);
  nh.param<bool>(
      "rmgs/convergence_early_stop_enabled",
      rmgs_convergence_early_stop_enabled,
      false);
  nh.param<int>(
      "rmgs/convergence_min_iterations",
      rmgs_convergence_min_iterations,
      60);
  nh.param<int>(
      "rmgs/convergence_patience_windows",
      rmgs_convergence_patience_windows,
      2);
  nh.param<float>(
      "rmgs/convergence_rgb_threshold",
      rmgs_convergence_rgb_threshold,
      0.001f);
  nh.param<float>(
      "rmgs/convergence_ssim_threshold",
      rmgs_convergence_ssim_threshold,
      0.0025f);
  nh.param<float>(
      "rmgs/convergence_depth_threshold",
      rmgs_convergence_depth_threshold,
      0.0001f);
  nh.param<int>(
      "rmgs/history_camera_period",
      rmgs_history_camera_period,
      1);
  rmgs_convergence_min_iterations = std::max(40, rmgs_convergence_min_iterations);
  rmgs_convergence_patience_windows =
      std::max(1, rmgs_convergence_patience_windows);
  rmgs_convergence_rgb_threshold =
      std::max(0.f, rmgs_convergence_rgb_threshold);
  rmgs_convergence_ssim_threshold =
      std::max(0.f, rmgs_convergence_ssim_threshold);
  rmgs_convergence_depth_threshold =
      std::max(0.f, rmgs_convergence_depth_threshold);
  rmgs_history_camera_period = std::max(1, rmgs_history_camera_period);
  nh.param<bool>(
      "rmgs/holdout_rejected_keyframes", rmgs_holdout_rejected_keyframes, true);
  nh.param<int>(
      "rmgs/test_frame_stride", rmgs_test_frame_stride, 0);
  nh.param<int>(
      "rmgs/test_frame_offset", rmgs_test_frame_offset, 0);
  rmgs_test_frame_stride = std::max(0, rmgs_test_frame_stride);
  nh.param<bool>(
      "rmgs/export_training_renders", rmgs_export_training_renders, false);
  nh.param<bool>(
      "rmgs/export_inmemory_test", rmgs_export_inmemory_test, true);
  nh.param<bool>("rmgs/export_video", rmgs_export_video, false);
  nh.param<bool>(
      "rmgs/direct_frame_coloring", rmgs_direct_frame_coloring, false);
  nh.param<bool>("rmgs/sparse_optimizer", rmgs_sparse_optimizer, true);
  nh.param<bool>("rmgs/microbatch_backward", rmgs_microbatch_backward, false);
  nh.param<bool>("rmgs/visibility_ba_enabled", rmgs_visibility_ba_enabled, false);
  nh.param<int>(
      "rmgs/visibility_ba_recent_cameras_per_iter",
      rmgs_visibility_ba_recent_cameras_per_iter,
      2);
  nh.param<int>(
      "rmgs/visibility_ba_history_cameras_per_iter",
      rmgs_visibility_ba_history_cameras_per_iter,
      4);
  nh.param<double>(
      "rmgs/visibility_ba_history_radius_m",
      rmgs_visibility_ba_history_radius_m,
      6.0);
  nh.param<float>(
      "rmgs/visibility_ba_min_gradient_l1",
      rmgs_visibility_ba_min_gradient_l1,
      0.0f);
  rmgs_visibility_ba_recent_cameras_per_iter =
      std::max(1, rmgs_visibility_ba_recent_cameras_per_iter);
  rmgs_visibility_ba_history_cameras_per_iter =
      std::max(0, rmgs_visibility_ba_history_cameras_per_iter);
  rmgs_visibility_ba_history_radius_m =
      std::max(0.0, rmgs_visibility_ba_history_radius_m);
  rmgs_visibility_ba_min_gradient_l1 =
      std::max(0.f, rmgs_visibility_ba_min_gradient_l1);
  nh.param<bool>(
      "rmgs/historical_refinement_enabled",
      rmgs_historical_refinement_enabled,
      false);
  nh.param<int>(
      "rmgs/historical_refinement_every_segments",
      rmgs_historical_refinement_every_segments,
      10);
  nh.param<int>(
      "rmgs/historical_refinement_iterations",
      rmgs_historical_refinement_iterations,
      20);
  nh.param<float>(
      "rmgs/historical_refinement_learning_rate_scale",
      rmgs_historical_refinement_learning_rate_scale,
      0.1f);
  rmgs_historical_refinement_every_segments =
      std::max(1, rmgs_historical_refinement_every_segments);
  rmgs_historical_refinement_iterations =
      std::max(0, rmgs_historical_refinement_iterations);
  rmgs_historical_refinement_learning_rate_scale =
      std::max(0.f, rmgs_historical_refinement_learning_rate_scale);
  nh.param<double>(
      "rmgs/defer_optimization_until_input_idle_seconds",
      rmgs_defer_optimization_until_input_idle_seconds,
      0.0);
  nh.param<double>(
      "rmgs/shutdown_after_input_idle_seconds",
      rmgs_shutdown_after_input_idle_seconds,
      0.0);
  nh.param<bool>(
      "rmgs/loop_closure_enabled", rmgs_loop_closure_enabled, false);
  nh.param<double>(
      "rmgs/loop_candidate_radius", rmgs_loop_candidate_radius, 1.5);
  nh.param<int>(
      "rmgs/loop_minimum_segment_separation",
      rmgs_loop_minimum_segment_separation,
      60);
  nh.param<int>(
      "rmgs/loop_maximum_candidates",
      rmgs_loop_maximum_candidates,
      8);
  rmgs_loop_maximum_candidates = std::max(1, rmgs_loop_maximum_candidates);
  nh.param<int>(
      "rmgs/loop_minimum_closure_interval",
      rmgs_loop_minimum_closure_interval,
      10);
  nh.param<int>(
      "rmgs/loop_neighbor_segment_radius",
      rmgs_loop_neighbor_segment_radius,
      3);
  nh.param<double>(
      "rmgs/loop_maximum_correction_translation",
      rmgs_loop_maximum_correction_translation,
      0.5);
  double rmgs_loop_maximum_correction_rotation_deg = 3.0;
  nh.param<double>(
      "rmgs/loop_maximum_correction_rotation_deg",
      rmgs_loop_maximum_correction_rotation_deg,
      3.0);
  rmgs_loop_maximum_correction_translation =
      std::max(0.0, rmgs_loop_maximum_correction_translation);
  rmgs_loop_maximum_correction_rotation_rad =
      std::max(0.0, rmgs_loop_maximum_correction_rotation_deg) * M_PI / 180.0;
  nh.param<bool>(
      "rmgs/loop_photometric_guard_enabled",
      rmgs_loop_photometric_guard_enabled,
      true);
  nh.param<int>(
      "rmgs/loop_probe_camera_count", rmgs_loop_probe_camera_count, 6);
  rmgs_loop_probe_camera_count = std::max(2, rmgs_loop_probe_camera_count);
  nh.param<double>(
      "rmgs/loop_maximum_probe_psnr_drop",
      rmgs_loop_maximum_probe_psnr_drop,
      0.25);
  nh.param<double>(
      "rmgs/loop_maximum_probe_ssim_drop",
      rmgs_loop_maximum_probe_ssim_drop,
      0.01);
  rmgs_loop_maximum_probe_psnr_drop =
      std::max(0.0, rmgs_loop_maximum_probe_psnr_drop);
  rmgs_loop_maximum_probe_ssim_drop =
      std::max(0.0, rmgs_loop_maximum_probe_ssim_drop);
  nh.param<double>(
      "rmgs/loop_maximum_camera_distance",
      rmgs_loop_target_options.maximum_camera_distance,
      30.0);
  nh.param<double>(
      "rmgs/loop_minimum_opacity",
      rmgs_loop_target_options.minimum_opacity,
      0.05);
  nh.param<int>(
      "rmgs/loop_image_border", rmgs_loop_target_options.image_border, 8);
  nh.param<double>(
      "rmgs/loop_gicp_normal_variance",
      rmgs_gaussian_gicp_options.planar_normal_variance,
      1e-3);
  nh.param<double>(
      "rmgs/loop_gicp_voxel_size",
      rmgs_gaussian_gicp_options.voxel_size,
      0.15);
  nh.param<double>(
      "rmgs/loop_gicp_maximum_correspondence_distance",
      rmgs_gaussian_gicp_options.maximum_correspondence_distance,
      1.0);
  nh.param<double>(
      "rmgs/loop_gicp_maximum_accepted_rmse",
      rmgs_gaussian_gicp_options.maximum_accepted_rmse,
      0.20);
  nh.param<double>(
      "rmgs/loop_gicp_maximum_accepted_mahalanobis_error",
      rmgs_gaussian_gicp_options.maximum_accepted_mahalanobis_error,
      5.0);
  nh.param<double>(
      "rmgs/loop_gicp_minimum_inlier_ratio",
      rmgs_gaussian_gicp_options.minimum_inlier_ratio,
      0.20);
  nh.param<int>(
      "rmgs/loop_gicp_maximum_outer_iterations",
      rmgs_gaussian_gicp_options.maximum_outer_iterations,
      20);
  nh.param<int>(
      "rmgs/loop_gicp_maximum_inner_iterations",
      rmgs_gaussian_gicp_options.maximum_inner_iterations,
      15);
  int rmgs_loop_gicp_maximum_source_points = 30000;
  int rmgs_loop_gicp_maximum_target_points = 100000;
  nh.param<int>(
      "rmgs/loop_gicp_maximum_source_points",
      rmgs_loop_gicp_maximum_source_points,
      30000);
  nh.param<int>(
      "rmgs/loop_gicp_maximum_target_points",
      rmgs_loop_gicp_maximum_target_points,
      100000);
  rmgs_gaussian_gicp_options.maximum_source_points =
      std::max(0, rmgs_loop_gicp_maximum_source_points);
  rmgs_gaussian_gicp_options.maximum_target_points =
      std::max(0, rmgs_loop_gicp_maximum_target_points);
  nh.param<double>(
      "rmgs/loop_odometry_translation_stddev",
      rmgs_loop_odometry_translation_stddev,
      0.05);
  double rmgs_loop_odometry_rotation_stddev_deg = 1.0;
  nh.param<double>(
      "rmgs/loop_odometry_rotation_stddev_deg",
      rmgs_loop_odometry_rotation_stddev_deg,
      1.0);
  rmgs_loop_odometry_rotation_stddev_rad =
      rmgs_loop_odometry_rotation_stddev_deg * M_PI / 180.0;
  nh.param<double>(
      "rmgs/loop_edge_translation_stddev",
      rmgs_loop_edge_translation_stddev,
      0.03);
  double rmgs_loop_edge_rotation_stddev_deg = 0.5;
  nh.param<double>(
      "rmgs/loop_edge_rotation_stddev_deg",
      rmgs_loop_edge_rotation_stddev_deg,
      0.5);
  rmgs_loop_edge_rotation_stddev_rad =
      rmgs_loop_edge_rotation_stddev_deg * M_PI / 180.0;
  nh.param<int>(
      "rmgs/loop_pose_graph_maximum_iterations",
      rmgs_pose_graph_options.maximum_iterations,
      100);
  nh.param<double>(
      "rmgs/loop_pose_graph_robust_loss_scale",
      rmgs_pose_graph_options.robust_loop_loss_scale,
      1.0);
  nh.param<int>(
      "rmgs/keyframe_index_gap", rmgs_loopframe_options.keyframe_index_gap, 2);
  nh.param<double>(
      "rmgs/loop_translation_threshold", rmgs_loopframe_options.translation_threshold, 0.5);
  nh.param<double>(
      "rmgs/loop_rotation_threshold_rad", rmgs_loopframe_options.rotation_threshold_rad, 0.17453292519943295);
  nh.param<double>("rmgs/voxel_size", rmgs_voxel_pca_options.voxel_size, 0.2);
  nh.param<int>("rmgs/voxel_min_points", rmgs_voxel_pca_options.min_points, 8);
  nh.param<bool>("rmgs/multiscale_pca_enabled", rmgs_multiscale_pca_enabled, false);
  nh.param<double>("rmgs/fine_voxel_size", rmgs_fine_voxel_size, 0.08);
  nh.param<int>("rmgs/fine_voxel_min_points", rmgs_fine_voxel_min_points, 6);
  rmgs_fine_voxel_size = std::max(0.01, rmgs_fine_voxel_size);
  rmgs_fine_voxel_min_points = std::max(3, rmgs_fine_voxel_min_points);
  nh.param<double>(
      "rmgs/plane_eigenvalue_threshold",
      rmgs_voxel_pca_options.plane_eigenvalue_threshold,
      2.5e-4);
  nh.param<double>(
      "rmgs/line_eigenvalue_ratio_threshold",
      rmgs_voxel_pca_options.line_eigenvalue_ratio_threshold,
      15.0);
  nh.param<double>(
      "rmgs/max_directional_covariance_trace",
      rmgs_voxel_pca_options.max_directional_covariance_trace,
      0.02);
  nh.param<double>("rmgs/min_scale", rmgs_voxel_pca_options.min_scale, 0.005);
  nh.param<double>("rmgs/max_scale", rmgs_voxel_pca_options.max_scale, 0.5);
  nh.param<double>("rmgs/duplicate_distance", rmgs_cascaded_init_options.duplicate_distance, 0.03);
  nh.param<bool>(
      "rmgs/persistent_duplicate_index",
      rmgs_cascaded_init_options.persistent_duplicate_index,
      true);
  nh.param<bool>(
      "rmgs/canonical_surface_enabled",
      rmgs_canonical_surface_options.enabled,
      false);
  nh.param<double>(
      "rmgs/canonical_surface_cell_size_m",
      rmgs_canonical_surface_options.spatial_cell_size_m,
      0.08);
  nh.param<double>(
      "rmgs/canonical_surface_max_distance_m",
      rmgs_canonical_surface_options.maximum_euclidean_distance_m,
      0.06);
  nh.param<double>(
      "rmgs/canonical_surface_max_normal_distance_m",
      rmgs_canonical_surface_options.maximum_normal_distance_m,
      0.025);
  nh.param<double>(
      "rmgs/canonical_surface_min_normal_cosine",
      rmgs_canonical_surface_options.minimum_normal_cosine,
      0.95);
  nh.param<int>(
      "rmgs/canonical_surface_min_segment_gap",
      rmgs_canonical_surface_options.minimum_segment_gap,
      3);
  nh.param<double>(
      "rmgs/canonical_surface_appearance_fusion_weight",
      rmgs_canonical_surface_options.appearance_fusion_weight,
      0.0);
  nh.param<double>("rmgs/pca_beta_min", rmgs_cascaded_init_options.pca_beta_min, 0.7);
  nh.param<double>("rmgs/pca_beta_max", rmgs_cascaded_init_options.pca_beta_max, 1.4);
  nh.param<bool>(
      "rmgs/pca_beta_ratio_only",
      rmgs_cascaded_init_options.pca_beta_ratio_only,
      true);
  nh.param<double>(
      "rmgs/non_model_opacity", rmgs_cascaded_init_options.non_model_opacity, 0.5);
  nh.param<double>("rmgs/fallback_depth", rmgs_cascaded_init_options.fallback_depth, 10.0);
  nh.param<double>("rmgs/fallback_focal", rmgs_cascaded_init_options.fallback_focal, 500.0);
  nh.param<double>("rmgs/lidar_range_stddev", rmgs_lidar_range_stddev, 0.02);
  double rmgs_lidar_angular_stddev_deg = 0.1;
  nh.param<double>(
      "rmgs/lidar_angular_stddev_deg", rmgs_lidar_angular_stddev_deg, 0.1);
  rmgs_lidar_angular_stddev_rad = rmgs_lidar_angular_stddev_deg * M_PI / 180.0;

  // map_options.recordParameters();
  // odometry_options.recordParameters();
}
bool lioOptimization::loadExternalPoseTrajectory() {
  if (external_pose_file.empty()) {
    ROS_ERROR("external_pose/enabled is true but external_pose/trajectory_file is empty");
    return false;
  }

  std::ifstream stream(external_pose_file);
  if (!stream.is_open()) {
    ROS_ERROR_STREAM("Cannot open external pose trajectory: " << external_pose_file);
    return false;
  }

  std::vector<ExternalPoseSample, Eigen::aligned_allocator<ExternalPoseSample>> loaded;
  double timestamp = 0.0;
  double tx = 0.0;
  double ty = 0.0;
  double tz = 0.0;
  double qx = 0.0;
  double qy = 0.0;
  double qz = 0.0;
  double qw = 1.0;
  while (stream >> timestamp >> tx >> ty >> tz >> qx >> qy >> qz >> qw) {
    ExternalPoseSample sample;
    sample.timestamp = timestamp;
    sample.translation = Eigen::Vector3d(tx, ty, tz);
    sample.rotation = Eigen::Quaterniond(qw, qx, qy, qz);
    if (!std::isfinite(sample.timestamp) || !sample.translation.allFinite() ||
        !sample.rotation.coeffs().allFinite() || sample.rotation.norm() < 1e-9) {
      ROS_WARN_STREAM("Ignoring invalid pose sample at timestamp " << sample.timestamp);
      continue;
    }
    sample.rotation.normalize();
    loaded.push_back(std::move(sample));
  }

  std::sort(
      loaded.begin(),
      loaded.end(),
      [](const ExternalPoseSample& lhs, const ExternalPoseSample& rhs) {
        return lhs.timestamp < rhs.timestamp;
      });
  external_poses.clear();
  external_poses.reserve(loaded.size());
  for (const auto& sample : loaded) {
    if (!external_poses.empty() &&
        std::abs(sample.timestamp - external_poses.back().timestamp) < 1e-9) {
      external_poses.back() = sample;
    } else {
      external_poses.push_back(sample);
    }
  }

  if (external_poses.size() < 2) {
    ROS_ERROR_STREAM(
        "External pose trajectory must contain at least two valid poses: "
        << external_pose_file);
    external_poses.clear();
    return false;
  }

  Eigen::Matrix<double, 6, 6> fallback_covariance =
      Eigen::Matrix<double, 6, 6>::Zero();
  fallback_covariance.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity() *
      external_pose_fallback_translation_stddev *
      external_pose_fallback_translation_stddev;
  fallback_covariance.bottomRightCorner<3, 3>() = Eigen::Matrix3d::Identity() *
      external_pose_fallback_rotation_stddev_rad *
      external_pose_fallback_rotation_stddev_rad;
  for (auto& pose : external_poses) {
    pose.covariance = fallback_covariance;
  }

  std::size_t matched_covariances = 0;
  if (!external_pose_covariance_file.empty()) {
    std::ifstream covariance_stream(external_pose_covariance_file);
    if (!covariance_stream.is_open()) {
      ROS_ERROR_STREAM(
          "Cannot open external pose covariance trajectory: "
          << external_pose_covariance_file);
      return false;
    }

    std::vector<double> covariance_timestamps;
    std::vector<
        Eigen::Matrix<double, 6, 6>,
        Eigen::aligned_allocator<Eigen::Matrix<double, 6, 6>>>
        covariances;
    double covariance_timestamp = 0.0;
    while (covariance_stream >> covariance_timestamp) {
      Eigen::Matrix<double, 6, 6> covariance;
      bool complete = true;
      for (int row = 0; row < 6 && complete; ++row) {
        for (int column = 0; column < 6; ++column) {
          if (!(covariance_stream >> covariance(row, column))) {
            complete = false;
            break;
          }
        }
      }
      if (!complete) {
        ROS_ERROR_STREAM(
            "Incomplete covariance row in " << external_pose_covariance_file);
        return false;
      }
      covariance = (0.5 * (covariance + covariance.transpose())).eval();
      if (!std::isfinite(covariance_timestamp) || !covariance.allFinite()) {
        continue;
      }
      for (int diagonal = 0; diagonal < 6; ++diagonal) {
        covariance(diagonal, diagonal) =
            std::max(0.0, covariance(diagonal, diagonal));
      }
      covariance_timestamps.push_back(covariance_timestamp);
      covariances.push_back(std::move(covariance));
    }

    std::size_t covariance_index = 0;
    for (auto& pose : external_poses) {
      while (covariance_index + 1 < covariance_timestamps.size() &&
             std::abs(covariance_timestamps[covariance_index + 1] - pose.timestamp) <
                 std::abs(covariance_timestamps[covariance_index] - pose.timestamp)) {
        ++covariance_index;
      }
      if (covariance_index < covariance_timestamps.size() &&
          std::abs(covariance_timestamps[covariance_index] - pose.timestamp) < 1e-4) {
        pose.covariance = covariances[covariance_index];
        ++matched_covariances;
      }
    }
    if (matched_covariances != external_poses.size()) {
      ROS_ERROR_STREAM(
          "External covariance trajectory matched " << matched_covariances << " / "
                                                     << external_poses.size()
                                                     << " pose timestamps");
      return false;
    }
  }

  external_pose_current_covariance = external_poses.front().covariance;

  ROS_INFO_STREAM(
      "Loaded " << external_poses.size() << " external poses from " << external_pose_file
                 << " covering [" << std::fixed << std::setprecision(6)
                 << external_poses.front().timestamp << ", "
                 << external_poses.back().timestamp << "] using "
                 << (external_pose_covariance_file.empty()
                         ? "fallback covariance"
                         : std::to_string(matched_covariances) + " IESKF covariances"));
  return true;
}
bool lioOptimization::interpolateExternalPose(
    double timestamp,
    state* output_state,
    Eigen::Matrix<double, 6, 6>* output_covariance) const {
  if (output_state == nullptr || output_covariance == nullptr || external_poses.empty()) {
    return false;
  }

  const auto assign_pose = [output_state, output_covariance](const ExternalPoseSample& sample) {
    output_state->translation = sample.translation;
    output_state->rotation = sample.rotation;
    output_state->velocity.setZero();
    *output_covariance = sample.covariance;
  };

  if (timestamp <= external_poses.front().timestamp) {
    if (external_poses.front().timestamp - timestamp >
        external_pose_max_boundary_gap_seconds) {
      return false;
    }
    assign_pose(external_poses.front());
    return true;
  }
  if (timestamp >= external_poses.back().timestamp) {
    if (timestamp - external_poses.back().timestamp >
        external_pose_max_boundary_gap_seconds) {
      return false;
    }
    assign_pose(external_poses.back());
    return true;
  }

  const auto upper = std::lower_bound(
      external_poses.begin(),
      external_poses.end(),
      timestamp,
      [](const ExternalPoseSample& sample, double value) {
        return sample.timestamp < value;
      });
  const auto lower = std::prev(upper);
  const double interval = upper->timestamp - lower->timestamp;
  if (interval <= 0.0 || interval > external_pose_max_interpolation_gap_seconds) {
    return false;
  }

  const double alpha = std::clamp((timestamp - lower->timestamp) / interval, 0.0, 1.0);
  output_state->translation =
      (1.0 - alpha) * lower->translation + alpha * upper->translation;
  output_state->rotation = lower->rotation.slerp(alpha, upper->rotation).normalized();
  output_state->velocity = (upper->translation - lower->translation) / interval;
  *output_covariance =
      (1.0 - alpha) * lower->covariance + alpha * upper->covariance;
  *output_covariance =
      (0.5 * (*output_covariance + output_covariance->transpose())).eval();
  return true;
}
bool lioOptimization::deskewFrameWithExternalPose(
    std::vector<point3D>& points,
    double time_frame_begin,
    const state& end_state) const {
  if (!external_pose_enabled || external_poses.empty()) {
    return false;
  }
  const Eigen::Matrix3d R_world_imu_end = end_state.rotation.toRotationMatrix();
  const Eigen::Vector3d t_world_imu_end = end_state.translation;
  const Eigen::Matrix3d R_imu_world_end = R_world_imu_end.transpose();
  const Eigen::Matrix3d R_lidar_imu = R_imu_lidar.transpose();

  state sample_state;
  Eigen::Matrix<double, 6, 6> unused_covariance;
  for (auto& point : points) {
    const double point_timestamp =
        time_frame_begin + point.relative_time / 1000.0 + external_pose_time_offset_seconds;
    if (!interpolateExternalPose(point_timestamp, &sample_state, &unused_covariance)) {
      return false;
    }

    const Eigen::Vector3d point_imu_at_capture =
        R_imu_lidar * point.raw_point + t_imu_lidar;
    const Eigen::Vector3d point_world =
        sample_state.rotation.toRotationMatrix() * point_imu_at_capture +
        sample_state.translation;
    const Eigen::Vector3d point_imu_at_end =
        R_imu_world_end * (point_world - t_world_imu_end);
    point.raw_point = R_lidar_imu * (point_imu_at_end - t_imu_lidar);
    point.imu_point = point_imu_at_end;
  }
  return true;
}
