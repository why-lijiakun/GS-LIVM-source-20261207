#pragma once

#include "rmgs/voxel_pca.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <memory>
#include <optional>
#include <vector>

namespace rmgs {

struct CameraModel {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  int view_id = -1;
  int width = 0;
  int height = 0;
  double fx = 1.0;
  double fy = 1.0;
  double cx = 0.0;
  double cy = 0.0;
  Eigen::Isometry3d pose_world_camera = Eigen::Isometry3d::Identity();

  bool Project(const Eigen::Vector3d& point_world, Eigen::Vector2d* pixel, double* depth) const;
};

struct FfmAttributes {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Eigen::Quaterniond rotation_camera = Eigen::Quaterniond::Identity();
  Eigen::Vector3d anisotropy = Eigen::Vector3d::Ones();
  Eigen::VectorXd sh_rest;
  double opacity = 0.5;
  bool valid = false;
};

class FfmAttributeProvider {
 public:
  virtual ~FfmAttributeProvider() = default;
  virtual std::optional<Eigen::Vector2i> RasterCell(
      int view_id, const Eigen::Vector2d& pixel) const;
  virtual std::optional<FfmAttributes> Query(
      int view_id, const Eigen::Vector2d& pixel) const = 0;
};

struct InitPoint {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Eigen::Vector3d position_world = Eigen::Vector3d::Zero();
  Eigen::Vector3d color = Eigen::Vector3d::Zero();
};

enum class InitBranch { kModel = 0, kVoxelPca = 1, kHeuristic = 2 };

struct CascadedInitStats {
  std::size_t input_points = 0;
  std::size_t views = 0;
  std::size_t projection_attempts = 0;
  std::size_t valid_projections = 0;
  std::size_t raster_projections = 0;
  std::size_t ffm_queries = 0;
  std::size_t ffm_valid_candidates = 0;
  std::size_t model_candidates = 0;
  std::size_t pca_fine_candidates = 0;
  std::size_t pca_coarse_candidates = 0;
  std::size_t heuristic_candidates = 0;
  std::size_t invalid_position_rejects = 0;
  std::size_t duplicate_rejects = 0;
  std::size_t duplicate_model_rejects = 0;
  std::size_t duplicate_pca_fine_rejects = 0;
  std::size_t duplicate_pca_coarse_rejects = 0;
  std::size_t duplicate_heuristic_rejects = 0;
  std::size_t accepted_model = 0;
  std::size_t accepted_pca_fine = 0;
  std::size_t accepted_pca_coarse = 0;
  std::size_t accepted_heuristic = 0;
  double beta = 0.0;
  double projection_ms = 0.0;
  double ffm_select_ms = 0.0;
  double classify_build_ms = 0.0;
  double total_ms = 0.0;
};

struct GaussianPrimitive {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
  Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
  Eigen::Vector3d log_scale = Eigen::Vector3d::Constant(-5.0);
  Eigen::Vector3d color = Eigen::Vector3d::Zero();
  Eigen::VectorXd sh_rest;
  double opacity = 0.5;
  // Optional LiDAR/PCA plane prior in world coordinates: n.dot(x) + d = 0.
  // It is training-only auxiliary state and is not serialized into the final PLY.
  Eigen::Vector4d lidar_plane = Eigen::Vector4d::Zero();
  // Target one-sigma thickness along the reliable LiDAR plane normal.
  // This is training-only and is not serialized into the ordinary PLY.
  double lidar_plane_normal_sigma_m = 0.0;
  bool has_lidar_plane = false;
  int segment_id = -1;
  int source_view_id = -1;
  InitBranch branch = InitBranch::kHeuristic;
};

struct CascadedInitOptions {
  double duplicate_distance = 0.03;
  bool persistent_duplicate_index = false;
  double pca_beta_min = 0.7;
  double pca_beta_max = 1.4;
  // Eq. (5): beta is the reliable-without-model point ratio.
  bool pca_beta_ratio_only = true;
  double non_model_opacity = 0.5;
  bool ffm_geometry_enabled = true;
  bool ffm_scale_enabled = true;
  // False preserves only axis-wise shape ratios by unit RMS (Eq. 4).
  bool ffm_scale_normalize_by_max = false;
  bool ffm_rotation_enabled = true;
  double ffm_opacity_override = -1.0;
  int sh_rest_dimensions = 0;
  double fallback_depth = 10.0;
  double fallback_focal = 500.0;
};

class CascadedInitializer {
 public:
  explicit CascadedInitializer(CascadedInitOptions options);
  ~CascadedInitializer();

  // Rebuild only after a large prune or a pose-graph world transform. Normal
  // segment insertion is appended incrementally by InitializeSegment().
  void ResetDuplicateIndex(
      const std::vector<Eigen::Vector3d>& existing_means);

  std::vector<GaussianPrimitive> InitializeSegment(
      int segment_id,
      const std::vector<InitPoint>& points,
      const std::vector<CameraModel>& loopframe_views,
      const std::unordered_map<VoxelKey, VoxelPcaPrior, VoxelKeyHash>& pca_priors,
      const VoxelPcaFitter& fitter,
      const FfmAttributeProvider* ffm,
      const std::vector<Eigen::Vector3d>& existing_means = {},
      const std::unordered_map<VoxelKey, VoxelPcaPrior, VoxelKeyHash>* fine_pca_priors = nullptr,
      const VoxelPcaFitter* fine_fitter = nullptr,
      CascadedInitStats* stats = nullptr) const;

 private:
  struct DuplicateIndex;

  GaussianPrimitive FromFfm(
      int segment_id,
      const InitPoint& point,
      const CameraModel& view,
      const FfmAttributes& attributes,
      double depth) const;

  GaussianPrimitive FromPca(
      int segment_id,
      const InitPoint& point,
      const VoxelPcaPrior& prior,
      double beta) const;

  GaussianPrimitive FromHeuristic(
      int segment_id,
      const InitPoint& point,
      double depth,
      double focal) const;

  CascadedInitOptions options_;
  std::unique_ptr<DuplicateIndex> duplicate_index_;
};

}  // namespace rmgs
