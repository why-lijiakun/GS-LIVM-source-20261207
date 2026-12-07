#include "rmgs/gaussian_loop_closure.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include <ceres/ceres.h>
#include <ceres/local_parameterization.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace rmgs {
namespace {

constexpr double kMinimumVariance = 1e-9;

struct VoxelKey {
  std::int64_t x = 0;
  std::int64_t y = 0;
  std::int64_t z = 0;

  bool operator==(const VoxelKey& other) const {
    return x == other.x && y == other.y && z == other.z;
  }
};

struct VoxelKeyHash {
  std::size_t operator()(const VoxelKey& key) const {
    std::size_t seed = std::hash<std::int64_t>{}(key.x);
    seed ^= std::hash<std::int64_t>{}(key.y) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    seed ^= std::hash<std::int64_t>{}(key.z) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    return seed;
  }
};

Eigen::Quaterniond NormalizedQuaternion(const Eigen::Matrix3d& rotation) {
  Eigen::Quaterniond quaternion(rotation);
  quaternion.normalize();
  if (quaternion.w() < 0.0) {
    quaternion.coeffs() *= -1.0;
  }
  return quaternion;
}

double RotationAngle(const Eigen::Matrix3d& rotation) {
  return Eigen::AngleAxisd(rotation).angle();
}

struct GaussianCorrespondence {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Eigen::Vector3d source_mean;
  Eigen::Matrix3d source_covariance;
  Eigen::Vector3d target_mean;
  Eigen::Matrix3d target_covariance;
  double squared_distance = 0.0;
};

using CorrespondenceVector = std::vector<
    GaussianCorrespondence,
    Eigen::aligned_allocator<GaussianCorrespondence>>;

struct GaussianMahalanobisResidual {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  GaussianMahalanobisResidual(const GaussianCorrespondence& correspondence)
      : source_mean(correspondence.source_mean),
        source_covariance(correspondence.source_covariance),
        target_mean(correspondence.target_mean),
        target_covariance(correspondence.target_covariance) {}

  template <typename T>
  bool operator()(const T* quaternion_xyzw, const T* translation, T* residual) const {
    const Eigen::Map<const Eigen::Quaternion<T>> rotation(quaternion_xyzw);
    const Eigen::Map<const Eigen::Matrix<T, 3, 1>> offset(translation);
    const Eigen::Matrix<T, 3, 3> rotation_matrix = rotation.toRotationMatrix();
    const Eigen::Matrix<T, 3, 1> transformed =
        rotation * source_mean.cast<T>() + offset;
    const Eigen::Matrix<T, 3, 1> error = target_mean.cast<T>() - transformed;
    Eigen::Matrix<T, 3, 3> covariance =
        target_covariance.cast<T>() +
        rotation_matrix * source_covariance.cast<T>() * rotation_matrix.transpose();
    covariance.diagonal().array() += T(kMinimumVariance);
    const T squared_mahalanobis =
        error.dot(covariance.inverse() * error) + T(kMinimumVariance);
    residual[0] = ceres::sqrt(squared_mahalanobis);
    return true;
  }

  Eigen::Vector3d source_mean;
  Eigen::Matrix3d source_covariance;
  Eigen::Vector3d target_mean;
  Eigen::Matrix3d target_covariance;
};

CorrespondenceVector FindCorrespondences(
    const LoopGaussianVector& source,
    const LoopGaussianVector& target,
    const pcl::KdTreeFLANN<pcl::PointXYZ>& target_tree,
    const Eigen::Isometry3d& transform,
    double maximum_distance) {
  CorrespondenceVector correspondences;
  correspondences.reserve(source.size());
  const double maximum_squared_distance = maximum_distance * maximum_distance;
  std::vector<int> nearest_index(1);
  std::vector<float> nearest_squared_distance(1);
  for (const auto& source_gaussian : source) {
    const Eigen::Vector3d transformed = transform * source_gaussian.mean;
    pcl::PointXYZ query;
    query.x = static_cast<float>(transformed.x());
    query.y = static_cast<float>(transformed.y());
    query.z = static_cast<float>(transformed.z());
    if (target_tree.nearestKSearch(query, 1, nearest_index, nearest_squared_distance) != 1 ||
        nearest_squared_distance[0] > maximum_squared_distance) {
      continue;
    }
    const auto& target_gaussian = target[nearest_index[0]];
    GaussianCorrespondence correspondence;
    correspondence.source_mean = source_gaussian.mean;
    correspondence.source_covariance = source_gaussian.covariance;
    correspondence.target_mean = target_gaussian.mean;
    correspondence.target_covariance = target_gaussian.covariance;
    correspondence.squared_distance = nearest_squared_distance[0];
    correspondences.push_back(std::move(correspondence));
  }
  return correspondences;
}

double MahalanobisError(
    const GaussianCorrespondence& correspondence,
    const Eigen::Isometry3d& transform) {
  const Eigen::Matrix3d rotation = transform.linear();
  const Eigen::Vector3d error =
      correspondence.target_mean - transform * correspondence.source_mean;
  Eigen::Matrix3d covariance =
      correspondence.target_covariance +
      rotation * correspondence.source_covariance * rotation.transpose();
  covariance.diagonal().array() += kMinimumVariance;
  return error.dot(covariance.inverse() * error);
}

struct RelativePoseResidual {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  explicit RelativePoseResidual(const PoseGraphEdge& edge)
      : measured_rotation(NormalizedQuaternion(edge.measurement_from_to.linear())),
        measured_translation(edge.measurement_from_to.translation()),
        inverse_translation_stddev(1.0 / std::max(edge.translation_stddev, 1e-6)),
        inverse_rotation_stddev(1.0 / std::max(edge.rotation_stddev_rad, 1e-6)) {}

  template <typename T>
  bool operator()(
      const T* from_quaternion_xyzw,
      const T* from_translation,
      const T* to_quaternion_xyzw,
      const T* to_translation,
      T* residual) const {
    const Eigen::Map<const Eigen::Quaternion<T>> from_rotation(from_quaternion_xyzw);
    const Eigen::Map<const Eigen::Matrix<T, 3, 1>> from_offset(from_translation);
    const Eigen::Map<const Eigen::Quaternion<T>> to_rotation(to_quaternion_xyzw);
    const Eigen::Map<const Eigen::Matrix<T, 3, 1>> to_offset(to_translation);

    const Eigen::Quaternion<T> predicted_rotation = from_rotation.conjugate() * to_rotation;
    const Eigen::Matrix<T, 3, 1> predicted_translation =
        from_rotation.conjugate() * (to_offset - from_offset);
    const Eigen::Quaternion<T> rotation_error =
        measured_rotation.cast<T>().conjugate() * predicted_rotation;
    const Eigen::Matrix<T, 3, 1> translation_error =
        predicted_translation - measured_translation.cast<T>();

    residual[0] = T(inverse_translation_stddev) * translation_error.x();
    residual[1] = T(inverse_translation_stddev) * translation_error.y();
    residual[2] = T(inverse_translation_stddev) * translation_error.z();
    residual[3] = T(2.0 * inverse_rotation_stddev) * rotation_error.x();
    residual[4] = T(2.0 * inverse_rotation_stddev) * rotation_error.y();
    residual[5] = T(2.0 * inverse_rotation_stddev) * rotation_error.z();
    return true;
  }

  Eigen::Quaterniond measured_rotation;
  Eigen::Vector3d measured_translation;
  double inverse_translation_stddev;
  double inverse_rotation_stddev;
};

}  // namespace

Eigen::Matrix3d RegularizePlanarCovariance(
    const Eigen::Matrix3d& covariance,
    double normal_variance) {
  const Eigen::Matrix3d symmetric = 0.5 * (covariance + covariance.transpose());
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(symmetric);
  if (solver.info() != Eigen::Success || !solver.eigenvectors().allFinite()) {
    return Eigen::Vector3d(
               std::clamp(normal_variance, kMinimumVariance, 1.0), 1.0, 1.0)
        .asDiagonal();
  }
  Eigen::Vector3d regularized_eigenvalues(
      std::clamp(normal_variance, kMinimumVariance, 1.0), 1.0, 1.0);
  return solver.eigenvectors() * regularized_eigenvalues.asDiagonal() *
      solver.eigenvectors().transpose();
}

bool IsVisibleFromLoopCamera(
    const Eigen::Vector3d& point_world,
    const LoopCamera& camera,
    const LoopTargetOptions& options) {
  if (!point_world.allFinite() || camera.width <= 0 || camera.height <= 0 ||
      camera.fx <= 0.0 || camera.fy <= 0.0) {
    return false;
  }
  const Eigen::Vector3d relative =
      point_world - camera.pose_world_camera.translation();
  if (relative.squaredNorm() >
      options.maximum_camera_distance * options.maximum_camera_distance) {
    return false;
  }
  const Eigen::Vector3d point_camera =
      camera.pose_world_camera.linear().transpose() * relative;
  if (!point_camera.allFinite() || point_camera.z() <= 0.0) {
    return false;
  }
  const double pixel_x = camera.fx * point_camera.x() / point_camera.z() + camera.cx;
  const double pixel_y = camera.fy * point_camera.y() / point_camera.z() + camera.cy;
  const int border = std::max(0, options.image_border);
  return pixel_x >= border && pixel_x < camera.width - border &&
      pixel_y >= border && pixel_y < camera.height - border;
}

LoopGaussianVector SelectLoopTargetGaussians(
    const LoopGaussianVector& global_gaussians,
    const LoopCameraVector& historical_views,
    int source_segment_id,
    int historical_segment_id,
    int historical_segment_radius,
    const LoopTargetOptions& options) {
  LoopGaussianVector selected;
  if (historical_views.empty()) {
    return selected;
  }
  const int segment_radius = std::max(0, historical_segment_radius);
  selected.reserve(global_gaussians.size() / 8);
  for (const auto& gaussian : global_gaussians) {
    if (gaussian.segment_id < 0 || gaussian.segment_id == source_segment_id ||
        std::abs(gaussian.segment_id - historical_segment_id) > segment_radius ||
        gaussian.opacity < options.minimum_opacity || !gaussian.mean.allFinite()) {
      continue;
    }
    const bool visible = std::any_of(
        historical_views.begin(),
        historical_views.end(),
        [&](const LoopCamera& camera) {
          return IsVisibleFromLoopCamera(gaussian.mean, camera, options);
        });
    if (visible) {
      selected.push_back(gaussian);
    }
  }
  return selected;
}

LoopGaussianVector VoxelDownsampleLoopGaussians(
    const LoopGaussianVector& input,
    double voxel_size,
    std::size_t maximum_points) {
  if (input.empty()) {
    return {};
  }
  if (voxel_size <= 0.0) {
    LoopGaussianVector output = input;
    if (maximum_points > 0 && output.size() > maximum_points) {
      LoopGaussianVector limited;
      limited.reserve(maximum_points);
      const double stride = static_cast<double>(output.size()) / maximum_points;
      for (std::size_t index = 0; index < maximum_points; ++index) {
        limited.push_back(output[std::min(
            output.size() - 1,
            static_cast<std::size_t>(std::floor(index * stride)))]);
      }
      return limited;
    }
    return output;
  }

  std::unordered_map<VoxelKey, std::size_t, VoxelKeyHash> voxel_indexes;
  voxel_indexes.reserve(input.size());
  LoopGaussianVector output;
  output.reserve(input.size());
  for (const auto& gaussian : input) {
    const VoxelKey key{
        static_cast<std::int64_t>(std::floor(gaussian.mean.x() / voxel_size)),
        static_cast<std::int64_t>(std::floor(gaussian.mean.y() / voxel_size)),
        static_cast<std::int64_t>(std::floor(gaussian.mean.z() / voxel_size))};
    const auto [entry, inserted] = voxel_indexes.emplace(key, output.size());
    if (inserted) {
      output.push_back(gaussian);
    } else if (gaussian.opacity > output[entry->second].opacity) {
      output[entry->second] = gaussian;
    }
  }
  if (maximum_points > 0 && output.size() > maximum_points) {
    LoopGaussianVector limited;
    limited.reserve(maximum_points);
    const double stride = static_cast<double>(output.size()) / maximum_points;
    for (std::size_t index = 0; index < maximum_points; ++index) {
      limited.push_back(output[std::min(
          output.size() - 1,
          static_cast<std::size_t>(std::floor(index * stride)))]);
    }
    return limited;
  }
  return output;
}

GaussianGicpResult AlignGaussianSets(
    const LoopGaussianVector& source_input,
    const LoopGaussianVector& target_input,
    const GaussianGicpOptions& options,
    const Eigen::Isometry3d& initial_transform) {
  GaussianGicpResult result;
  auto source = VoxelDownsampleLoopGaussians(
      source_input, options.voxel_size, options.maximum_source_points);
  auto target = VoxelDownsampleLoopGaussians(
      target_input, options.voxel_size, options.maximum_target_points);
  for (auto& gaussian : source) {
    gaussian.covariance = RegularizePlanarCovariance(
        gaussian.covariance, options.planar_normal_variance);
  }
  for (auto& gaussian : target) {
    gaussian.covariance = RegularizePlanarCovariance(
        gaussian.covariance, options.planar_normal_variance);
  }
  result.source_points = source.size();
  result.target_points = target.size();
  if (source.size() < static_cast<std::size_t>(options.minimum_correspondences) ||
      target.size() < static_cast<std::size_t>(options.minimum_correspondences)) {
    return result;
  }

  auto target_cloud = pcl::PointCloud<pcl::PointXYZ>::Ptr(
      new pcl::PointCloud<pcl::PointXYZ>);
  target_cloud->reserve(target.size());
  for (const auto& gaussian : target) {
    target_cloud->emplace_back(
        static_cast<float>(gaussian.mean.x()),
        static_cast<float>(gaussian.mean.y()),
        static_cast<float>(gaussian.mean.z()));
  }
  pcl::KdTreeFLANN<pcl::PointXYZ> target_tree;
  target_tree.setInputCloud(target_cloud);

  Eigen::Isometry3d transform = initial_transform;
  bool usable_solution = false;
  for (int outer_iteration = 0;
       outer_iteration < options.maximum_outer_iterations;
       ++outer_iteration) {
    auto correspondences = FindCorrespondences(
        source,
        target,
        target_tree,
        transform,
        options.maximum_correspondence_distance);
    if (correspondences.size() <
        static_cast<std::size_t>(options.minimum_correspondences)) {
      break;
    }

    Eigen::Quaterniond rotation = NormalizedQuaternion(transform.linear());
    std::array<double, 4> quaternion = {
        rotation.x(), rotation.y(), rotation.z(), rotation.w()};
    std::array<double, 3> translation = {
        transform.translation().x(),
        transform.translation().y(),
        transform.translation().z()};
    ceres::Problem problem;
    problem.AddParameterBlock(
        quaternion.data(), 4, new ceres::EigenQuaternionParameterization());
    problem.AddParameterBlock(translation.data(), 3);
    for (const auto& correspondence : correspondences) {
      auto* cost = new ceres::AutoDiffCostFunction<
          GaussianMahalanobisResidual,
          1,
          4,
          3>(new GaussianMahalanobisResidual(correspondence));
      ceres::LossFunction* loss = options.robust_loss_scale > 0.0
          ? static_cast<ceres::LossFunction*>(new ceres::HuberLoss(options.robust_loss_scale))
          : nullptr;
      problem.AddResidualBlock(cost, loss, quaternion.data(), translation.data());
    }

    ceres::Solver::Options solver_options;
    solver_options.max_num_iterations = options.maximum_inner_iterations;
    solver_options.linear_solver_type = ceres::DENSE_QR;
    solver_options.num_threads = 1;
    solver_options.minimizer_progress_to_stdout = false;
    ceres::Solver::Summary summary;
    ceres::Solve(solver_options, &problem, &summary);
    if (!summary.IsSolutionUsable()) {
      break;
    }
    usable_solution = true;

    Eigen::Quaterniond updated_rotation(
        quaternion[3], quaternion[0], quaternion[1], quaternion[2]);
    updated_rotation.normalize();
    Eigen::Isometry3d updated = Eigen::Isometry3d::Identity();
    updated.linear() = updated_rotation.toRotationMatrix();
    updated.translation() =
        Eigen::Vector3d(translation[0], translation[1], translation[2]);
    const Eigen::Isometry3d increment = transform.inverse() * updated;
    transform = updated;
    result.outer_iterations = outer_iteration + 1;
    if (increment.translation().norm() <= options.translation_convergence &&
        RotationAngle(increment.linear()) <= options.rotation_convergence_rad) {
      break;
    }
  }

  const auto final_correspondences = FindCorrespondences(
      source,
      target,
      target_tree,
      transform,
      options.maximum_correspondence_distance);
  result.transform_target_source = transform;
  result.correspondences = final_correspondences.size();
  result.inlier_ratio = source.empty()
      ? 0.0
      : static_cast<double>(result.correspondences) / source.size();
  if (!final_correspondences.empty()) {
    double squared_error_sum = 0.0;
    double mahalanobis_sum = 0.0;
    for (const auto& correspondence : final_correspondences) {
      const Eigen::Vector3d error =
          correspondence.target_mean - transform * correspondence.source_mean;
      squared_error_sum += error.squaredNorm();
      mahalanobis_sum += MahalanobisError(correspondence, transform);
    }
    result.euclidean_rmse =
        std::sqrt(squared_error_sum / final_correspondences.size());
    result.mean_mahalanobis_error =
        mahalanobis_sum / final_correspondences.size();
  }
  result.converged = usable_solution &&
      result.correspondences >= static_cast<std::size_t>(options.minimum_correspondences);
  result.accepted = result.converged &&
      result.inlier_ratio >= options.minimum_inlier_ratio &&
      result.euclidean_rmse <= options.maximum_accepted_rmse &&
      result.mean_mahalanobis_error <=
          options.maximum_accepted_mahalanobis_error;
  return result;
}

std::vector<LoopCandidate> FindLoopCandidates(
    const PoseVector& loopframe_poses,
    int current_node,
    int minimum_node_separation,
    double candidate_radius,
    std::size_t maximum_candidates) {
  std::vector<LoopCandidate> candidates;
  if (current_node < 0 || current_node >= static_cast<int>(loopframe_poses.size()) ||
      minimum_node_separation < 1 || candidate_radius < 0.0) {
    return candidates;
  }
  const int last_candidate_node = current_node - minimum_node_separation;
  if (last_candidate_node < 0) {
    return candidates;
  }
  const Eigen::Vector3d current_position =
      loopframe_poses[current_node].translation();
  for (int node = 0; node <= last_candidate_node; ++node) {
    const double distance =
        (loopframe_poses[node].translation() - current_position).norm();
    if (std::isfinite(distance) && distance <= candidate_radius) {
      candidates.push_back({node, distance});
    }
  }
  std::sort(
      candidates.begin(),
      candidates.end(),
      [](const LoopCandidate& lhs, const LoopCandidate& rhs) {
        if (lhs.spatial_distance != rhs.spatial_distance) {
          return lhs.spatial_distance < rhs.spatial_distance;
        }
        return lhs.node_index < rhs.node_index;
      });
  if (maximum_candidates > 0 && candidates.size() > maximum_candidates) {
    candidates.resize(maximum_candidates);
  }
  return candidates;
}

bool IsBetterLoopAlignment(
    const GaussianGicpResult& candidate,
    const GaussianGicpResult& incumbent) {
  if (!candidate.accepted) {
    return false;
  }
  if (!incumbent.accepted) {
    return true;
  }
  constexpr double kScoreTolerance = 1e-9;
  if (std::abs(candidate.euclidean_rmse - incumbent.euclidean_rmse) >
      kScoreTolerance) {
    return candidate.euclidean_rmse < incumbent.euclidean_rmse;
  }
  if (std::abs(candidate.inlier_ratio - incumbent.inlier_ratio) >
      kScoreTolerance) {
    return candidate.inlier_ratio > incumbent.inlier_ratio;
  }
  if (std::abs(
          candidate.mean_mahalanobis_error -
          incumbent.mean_mahalanobis_error) > kScoreTolerance) {
    return candidate.mean_mahalanobis_error <
        incumbent.mean_mahalanobis_error;
  }
  const double candidate_translation =
      candidate.transform_target_source.translation().norm();
  const double incumbent_translation =
      incumbent.transform_target_source.translation().norm();
  if (std::abs(candidate_translation - incumbent_translation) >
      kScoreTolerance) {
    return candidate_translation < incumbent_translation;
  }
  return RotationAngle(candidate.transform_target_source.linear()) <
      RotationAngle(incumbent.transform_target_source.linear());
}

bool AppendInterpolatedPoseGraphGap(
    int target_node,
    const Eigen::Isometry3d& target_pose,
    double translation_stddev,
    double rotation_stddev_rad,
    PoseVector* poses,
    PoseGraphEdgeVector* edges) {
  if (poses == nullptr || edges == nullptr || poses->empty() ||
      !target_pose.matrix().allFinite()) {
    return false;
  }
  const int initial_node = static_cast<int>(poses->size()) - 1;
  if (target_node < initial_node) {
    return false;
  }
  if (target_node == initial_node) {
    return true;
  }

  const Eigen::Isometry3d initial_pose = poses->back();
  Eigen::Quaterniond initial_rotation(initial_pose.linear());
  Eigen::Quaterniond target_rotation(target_pose.linear());
  initial_rotation.normalize();
  target_rotation.normalize();
  const int span = target_node - initial_node;
  for (int step = 1; step <= span; ++step) {
    const double alpha = static_cast<double>(step) / span;
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear() = initial_rotation.slerp(alpha, target_rotation)
                        .normalized()
                        .toRotationMatrix();
    pose.translation() =
        (1.0 - alpha) * initial_pose.translation() +
        alpha * target_pose.translation();

    PoseGraphEdge edge;
    edge.from = initial_node + step - 1;
    edge.to = initial_node + step;
    edge.measurement_from_to = poses->back().inverse() * pose;
    edge.translation_stddev = translation_stddev;
    edge.rotation_stddev_rad = rotation_stddev_rad;
    poses->push_back(pose);
    edges->push_back(edge);
  }
  return true;
}

PoseGraphResult OptimizeSegmentPoseGraph(
    const PoseVector& initial_poses,
    const PoseGraphEdgeVector& edges,
    const PoseGraphOptions& options) {
  PoseGraphResult result;
  if (initial_poses.empty()) {
    return result;
  }

  std::vector<std::array<double, 4>> quaternions(initial_poses.size());
  std::vector<std::array<double, 3>> translations(initial_poses.size());
  ceres::Problem problem;
  for (std::size_t index = 0; index < initial_poses.size(); ++index) {
    const Eigen::Quaterniond rotation =
        NormalizedQuaternion(initial_poses[index].linear());
    quaternions[index] = {rotation.x(), rotation.y(), rotation.z(), rotation.w()};
    translations[index] = {
        initial_poses[index].translation().x(),
        initial_poses[index].translation().y(),
        initial_poses[index].translation().z()};
    problem.AddParameterBlock(
        quaternions[index].data(),
        4,
        new ceres::EigenQuaternionParameterization());
    problem.AddParameterBlock(translations[index].data(), 3);
  }
  problem.SetParameterBlockConstant(quaternions.front().data());
  problem.SetParameterBlockConstant(translations.front().data());

  int valid_edges = 0;
  for (const auto& edge : edges) {
    if (edge.from < 0 || edge.to < 0 ||
        edge.from >= static_cast<int>(initial_poses.size()) ||
        edge.to >= static_cast<int>(initial_poses.size()) || edge.from == edge.to) {
      continue;
    }
    auto* cost = new ceres::AutoDiffCostFunction<
        RelativePoseResidual,
        6,
        4,
        3,
        4,
        3>(new RelativePoseResidual(edge));
    ceres::LossFunction* loss = edge.loop && options.robust_loop_loss_scale > 0.0
        ? static_cast<ceres::LossFunction*>(
              new ceres::HuberLoss(options.robust_loop_loss_scale))
        : nullptr;
    problem.AddResidualBlock(
        cost,
        loss,
        quaternions[edge.from].data(),
        translations[edge.from].data(),
        quaternions[edge.to].data(),
        translations[edge.to].data());
    ++valid_edges;
  }
  if (valid_edges == 0) {
    result.optimized_poses = initial_poses;
    result.corrections.assign(initial_poses.size(), Eigen::Isometry3d::Identity());
    return result;
  }

  ceres::Solver::Options solver_options;
  solver_options.max_num_iterations = options.maximum_iterations;
  solver_options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
  solver_options.num_threads = 1;
  solver_options.minimizer_progress_to_stdout = false;
  ceres::Solver::Summary summary;
  ceres::Solve(solver_options, &problem, &summary);
  result.converged = summary.IsSolutionUsable();
  result.initial_cost = summary.initial_cost;
  result.final_cost = summary.final_cost;
  result.optimized_poses.reserve(initial_poses.size());
  result.corrections.reserve(initial_poses.size());
  for (std::size_t index = 0; index < initial_poses.size(); ++index) {
    Eigen::Quaterniond rotation(
        quaternions[index][3],
        quaternions[index][0],
        quaternions[index][1],
        quaternions[index][2]);
    rotation.normalize();
    Eigen::Isometry3d optimized = Eigen::Isometry3d::Identity();
    optimized.linear() = rotation.toRotationMatrix();
    optimized.translation() = Eigen::Vector3d(
        translations[index][0], translations[index][1], translations[index][2]);
    result.optimized_poses.push_back(optimized);
    result.corrections.push_back(optimized * initial_poses[index].inverse());
  }
  return result;
}

}  // namespace rmgs
