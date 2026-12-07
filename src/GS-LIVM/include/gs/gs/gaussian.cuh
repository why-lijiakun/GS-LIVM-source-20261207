// Copyright (c) 2023 Janusch Patas.
// All rights reserved. Derived from 3D Gaussian Splatting for Real-Time Radiance Field Rendering software by Inria and MPII.

#pragma once

#include <torch/torch.h>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include "camera.cuh"
#include "general_utils.cuh"
#include "parameters.cuh"
#include "sh_utils.cuh"

#include <pcl/io/ply_io.h>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <tinyply.h>

#include <gp3d/gp_types.h>
#include <rmgs/gaussian_tensor_batch.hpp>
#include <rmgs/canonical_surface_manager.hpp>
#include <rmgs/gaussian_loop_closure.hpp>

struct RmgsLidarPlaneGeometryStats {
  int64_t supervised_gaussians = 0;
  float normal_sigma_mean_m = 0.f;
  float normal_sigma_p90_m = 0.f;
  float target_normal_sigma_mean_m = 0.f;
  float normal_sigma_ratio_mean = 0.f;
  float normal_sigma_ratio_p90 = 0.f;
  float min_axis_angle_mean_deg = 0.f;
  float min_axis_angle_p90_deg = 0.f;
};

class GaussianModel {
 public:
  explicit GaussianModel(int sh_degree);
  // Copy constructor
  GaussianModel(const GaussianModel& other) = delete;
  // Copy assignment operator
  GaussianModel& operator=(const GaussianModel& other) = delete;
  // Move constructor
  GaussianModel(GaussianModel&& other) = default;
  // Move assignment operator
  GaussianModel& operator=(GaussianModel&& other) = default;

 public:
  inline void Incre_gs_cache_size(int _para) { _gs_cache_size += _para; }

  inline int Get_gs_cache_size() const { return _gs_cache_size; }

  // Getters
  inline torch::Tensor Get_xyz() const { return _xyz; }

  inline torch::Tensor Get_opacity() const { return torch::sigmoid(_opacity); }

  inline torch::Tensor Get_rotation() const { return torch::nn::functional::normalize(_rotation); }

  inline torch::Tensor Get_segment_ids() const { return _segment_ids; }
  inline torch::Tensor Get_rmgs_stable_ids() const { return _rmgs_stable_ids; }
  inline int64_t Get_lidar_plane_count() const {
    return _rmgs_plane_indices.defined() ? _rmgs_plane_indices.numel() : 0;
  }

  std::vector<rmgs::CanonicalSurfaceRecord> ExportRmgsCanonicalPlaneRecords() const;

  int64_t FuseRmgsCanonicalAppearance(
      const std::vector<rmgs::CanonicalFusionObservation>& observations,
      float fusion_weight);

  // Explicit lifecycle removal used by contributor-aware canonical replacement.
  // The caller provides full-model Gaussian indices. All optimizer and sparse
  // LiDAR auxiliary state is remapped through ApplyPruneIndices, so the final
  // model remains a normal ordinary-Ply GaussianModel.
  int64_t PruneRmgsGaussianIndices(const std::vector<int64_t>& remove_indices);

  inline torch::Tensor Get_features() const {
    auto features_dc = _features_dc;
    auto features_rest = _features_rest;
    return torch::cat({features_dc, features_rest}, 1);
  }

  int Get_max_sh_degree() const { return _max_sh_degree; }

  torch::Tensor Get_scaling() { return torch::exp(_scaling); }

  void Create_from_pcd(const gs::param::OptimizationParameters& params, GSLIVM::GsForMaps& pcd, float spatial_lr_scale);

  void addNewPointcloud(
      const gs::param::OptimizationParameters& params,
      GSLIVM::GsForMaps& pcd,
      int& iter,
      float spatial_lr_scale);

  void Create_from_rmgs(
      const gs::param::OptimizationParameters& params,
      const rmgs::GaussianTensorBatch& batch,
      float spatial_lr_scale);

  void addRmgsPrimitives(
      const gs::param::OptimizationParameters& params,
      const rmgs::GaussianTensorBatch& batch,
      int& iter,
      float spatial_lr_scale);

  rmgs::LoopGaussianVector ExportRmgsLoopGaussians(
      float minimum_opacity,
      int64_t chunk_size = 100000) const;

  void ApplyRmgsSegmentTransforms(
      const rmgs::PoseVector& segment_transforms,
      int64_t chunk_size = 100000);

  void MaskGradientsBySegment(int minimum_trainable_segment_id);

  void RmgsSparseTrainingSetup(
      const gs::param::OptimizationParameters& params,
      int minimum_trainable_segment_id);

  int64_t RmgsSparseStep(
      const torch::Tensor& visibility_filter,
      int minimum_trainable_segment_id,
      float minimum_gradient_l1 = -1.f);

  // Robust point-to-plane constraint for Gaussians backed by reliable LiDAR
  // PCA planes. Plane state is sparse and training-only; it is never written
  // into the ordinary PLY. Returns an undefined tensor when no supervised
  // Gaussian is active/visible.
  torch::Tensor RmgsLidarPlaneLoss(
      const torch::Tensor& visibility_filter,
      int minimum_trainable_segment_id,
      float huber_delta_m,
      int64_t* supervised_gaussians = nullptr,
      float* mean_abs_distance_m = nullptr);

  RmgsLidarPlaneGeometryStats RmgsLidarPlaneGeometryStatsForVisibility(
      const torch::Tensor& visibility_filter,
      int minimum_trainable_segment_id);

  torch::Tensor RmgsLidarPlaneCovarianceLoss(
      const torch::Tensor& visibility_filter,
      int minimum_trainable_segment_id,
      float huber_delta_m,
      int64_t* supervised_gaussians = nullptr,
      float* mean_abs_sigma_error_m = nullptr);

  int64_t RmgsHistoricalAppearanceStep(
      const torch::Tensor& visibility_filter,
      int minimum_trainable_segment_id,
      float learning_rate_scale);

  bool UsingRmgsSparseOptimizer() const { return _rmgs_sparse_optimizer_enabled; }

  int PruneLowOpacity(float opacity_threshold, float maximum_removal_ratio);

  int PruneToMaximumCount(
      int64_t maximum_count,
      int minimum_preserved_segment_id,
      int64_t minimum_gaussians_per_historical_segment = 0,
      bool balance_by_initial_segment_count = false);

  void Training_setup(const gs::param::OptimizationParameters& params);

  // Offline canonical/global refinement.  This intentionally supports a
  // reduced parameter set so a full-map appearance/opacity distillation can
  // run on 8 GB GPUs without allocating Adam state for frozen geometry.
  void CanonicalRefineTrainingSetup(
      const gs::param::OptimizationParameters& params,
      bool optimize_xyz,
      bool optimize_dc,
      bool optimize_sh,
      bool optimize_scale,
      bool optimize_rotation,
      bool optimize_opacity);

  void Save_ply(const std::filesystem::path& file_path, int iteration, bool isLastIteration);
  //   std::pair<Eigen::Vector3f, float> getNerfppNorm(std::vector<CameraInfo>& cam_info);

  bool calcSimiLoss(GSLIVM::GsForLosses& items, torch::Tensor& loss, float& lambda);
  torch::Tensor calcDeltaSimi(GSLIVM::DeltaSimi& cam, GSLIVM::DeltaSimi& cam_ref);

 public:
  std::unique_ptr<torch::optim::Adam> _optimizer;
  torch::Tensor _max_radii2D;

 private:
  void densification_postfix(
      torch::Tensor& new_xyz,
      torch::Tensor& new_features_dc,
      torch::Tensor& new_features_rest,
      torch::Tensor& new_scaling,
      torch::Tensor& new_rotation,
      torch::Tensor& new_opacity,
      const torch::Tensor& new_segment_ids);

  std::vector<std::string> construct_list_of_attributes();

  void prune_optimizer(
      torch::optim::Adam* optimizer,
      const torch::Tensor& mask,
      torch::Tensor& old_tensor,
      int param_position);

  void cat_tensors_to_optimizer(
      torch::optim::Adam* optimizer,
      torch::Tensor& extension_tensor,
      torch::Tensor& old_tensor,
      int param_position);

  void ApplyPruneIndices(const torch::Tensor& keep_indices);

  torch::Tensor rotation_matrix_to_quaternion(const torch::Tensor& rotation_matrix);
  void decomposeSR(torch::Tensor& covs, torch::Tensor& scale_p, torch::Tensor& quat_p);
  torch::Tensor compute_min_distance(
      const torch::Tensor& points,
      const torch::Tensor& spheres_positions,
      const torch::Tensor& scales);

  void UpdateRmgsSparseActiveWindow(int minimum_trainable_segment_id);

 private:
  struct RmgsSparseAdamState {
    torch::Tensor first_moment;
    torch::Tensor second_moment;
  };

  int _active_sh_degree = 0;
  int _max_sh_degree = 0;
  float _spatial_lr_scale = 0.f;
  float _percent_dense = 0.f;
  float _max_clip_scaling = 0.005f;

  int _gs_cache_size = 0;

  torch::Tensor _denom;
  torch::Tensor _xyz;
  torch::Tensor _features_dc;
  torch::Tensor _features_rest;
  torch::Tensor _scaling;
  torch::Tensor _rotation;
  torch::Tensor _xyz_gradient_accum;
  torch::Tensor _opacity;
  torch::Tensor _segment_ids;
  // Internal-only stable identity for lifecycle evidence. It follows append/prune
  // but is deliberately NOT serialized into ordinary PLY.
  torch::Tensor _rmgs_stable_ids;
  int64_t _rmgs_next_stable_id = 0;
  // Sparse LiDAR plane priors. _rmgs_plane_indices indexes rows in the dense
  // Gaussian tensors; equations are [nx, ny, nz, d], n normalized.
  torch::Tensor _rmgs_plane_indices;              // [M], int64 CUDA
  torch::Tensor _rmgs_plane_equations;            // [M, 4], float32 CUDA
  torch::Tensor _rmgs_plane_normal_sigma_targets; // [M], float32 CUDA meters
  // Original insertion counts survive pruning so the hard 8 GB capacity cap
  // can preserve a comparable retention ratio across historical segments.
  std::unordered_map<int64_t, int64_t> _rmgs_initial_segment_counts;

  void ResetRmgsStableIds(int64_t count);
  void AppendRmgsStableIds(int64_t new_count);

  bool _rmgs_sparse_optimizer_enabled = false;
  int64_t _rmgs_sparse_active_start = 0;
  int64_t _rmgs_sparse_step = 0;
  std::array<float, 6> _rmgs_sparse_learning_rates{};
  std::array<RmgsSparseAdamState, 6> _rmgs_sparse_adam_states;

  std::unordered_map<std::size_t, std::vector<int>> gs_hash_indexes_;
};

void Write_output_ply(
    const std::filesystem::path& file_path,
    const std::vector<torch::Tensor>& tensors,
    const std::vector<std::string>& attributes_names);
