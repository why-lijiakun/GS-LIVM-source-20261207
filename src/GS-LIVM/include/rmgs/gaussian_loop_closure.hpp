#pragma once

#include <cstddef>
#include <vector>

#include <Eigen/Geometry>

namespace rmgs {

struct LoopGaussian {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
  Eigen::Matrix3d covariance = Eigen::Matrix3d::Identity();
  int segment_id = -1;
  double opacity = 1.0;
};

using LoopGaussianVector =
    std::vector<LoopGaussian, Eigen::aligned_allocator<LoopGaussian>>;

struct LoopCamera {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Eigen::Isometry3d pose_world_camera = Eigen::Isometry3d::Identity();
  double fx = 1.0;
  double fy = 1.0;
  double cx = 0.0;
  double cy = 0.0;
  int width = 0;
  int height = 0;
};

using LoopCameraVector =
    std::vector<LoopCamera, Eigen::aligned_allocator<LoopCamera>>;

struct LoopTargetOptions {
  double maximum_camera_distance = 30.0;
  double minimum_opacity = 0.05;
  int image_border = 0;
};

Eigen::Matrix3d RegularizePlanarCovariance(
    const Eigen::Matrix3d& covariance,
    double normal_variance = 1e-3);

bool IsVisibleFromLoopCamera(
    const Eigen::Vector3d& point_world,
    const LoopCamera& camera,
    const LoopTargetOptions& options);

LoopGaussianVector SelectLoopTargetGaussians(
    const LoopGaussianVector& global_gaussians,
    const LoopCameraVector& historical_views,
    int source_segment_id,
    int historical_segment_id,
    int historical_segment_radius,
    const LoopTargetOptions& options);

LoopGaussianVector VoxelDownsampleLoopGaussians(
    const LoopGaussianVector& input,
    double voxel_size,
    std::size_t maximum_points = 0);

struct GaussianGicpOptions {
  double planar_normal_variance = 1e-3;
  double voxel_size = 0.10;
  double maximum_correspondence_distance = 1.0;
  double maximum_accepted_rmse = 0.25;
  // Mean squared Mahalanobis residual from Eq. (16). A value near the
  // three-dimensional residual DOF is expected for a statistically
  // consistent alignment; keep the threshold configurable because the
  // paper does not publish its numeric acceptance threshold.
  double maximum_accepted_mahalanobis_error = 5.0;
  double minimum_inlier_ratio = 0.20;
  int maximum_outer_iterations = 20;
  int maximum_inner_iterations = 15;
  int minimum_correspondences = 50;
  std::size_t maximum_source_points = 30000;
  std::size_t maximum_target_points = 100000;
  double translation_convergence = 1e-4;
  double rotation_convergence_rad = 1e-4;
  double robust_loss_scale = 2.0;
};

struct GaussianGicpResult {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  bool converged = false;
  bool accepted = false;
  Eigen::Isometry3d transform_target_source = Eigen::Isometry3d::Identity();
  int outer_iterations = 0;
  std::size_t source_points = 0;
  std::size_t target_points = 0;
  std::size_t correspondences = 0;
  double inlier_ratio = 0.0;
  double euclidean_rmse = 0.0;
  double mean_mahalanobis_error = 0.0;
};

GaussianGicpResult AlignGaussianSets(
    const LoopGaussianVector& source,
    const LoopGaussianVector& target,
    const GaussianGicpOptions& options,
    const Eigen::Isometry3d& initial_transform = Eigen::Isometry3d::Identity());

struct PoseGraphEdge {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  int from = -1;
  int to = -1;
  Eigen::Isometry3d measurement_from_to = Eigen::Isometry3d::Identity();
  double translation_stddev = 0.05;
  double rotation_stddev_rad = 0.02;
  bool loop = false;
};

using PoseVector =
    std::vector<Eigen::Isometry3d, Eigen::aligned_allocator<Eigen::Isometry3d>>;

struct LoopCandidate {
  int node_index = -1;
  double spatial_distance = 0.0;
};

std::vector<LoopCandidate> FindLoopCandidates(
    const PoseVector& loopframe_poses,
    int current_node,
    int minimum_node_separation,
    double candidate_radius,
    std::size_t maximum_candidates = 0);

bool IsBetterLoopAlignment(
    const GaussianGicpResult& candidate,
    const GaussianGicpResult& incumbent);

using PoseGraphEdgeVector =
    std::vector<PoseGraphEdge, Eigen::aligned_allocator<PoseGraphEdge>>;

bool AppendInterpolatedPoseGraphGap(
    int target_node,
    const Eigen::Isometry3d& target_pose,
    double translation_stddev,
    double rotation_stddev_rad,
    PoseVector* poses,
    PoseGraphEdgeVector* edges);

struct PoseGraphOptions {
  int maximum_iterations = 100;
  double robust_loop_loss_scale = 1.0;
};

struct PoseGraphResult {
  bool converged = false;
  PoseVector optimized_poses;
  PoseVector corrections;
  double initial_cost = 0.0;
  double final_cost = 0.0;
};

PoseGraphResult OptimizeSegmentPoseGraph(
    const PoseVector& initial_poses,
    const PoseGraphEdgeVector& edges,
    const PoseGraphOptions& options = {});

}  // namespace rmgs
