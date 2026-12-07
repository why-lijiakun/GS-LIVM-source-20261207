#include "rmgs/voxel_pca.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace rmgs {
namespace {

Eigen::Matrix3d Skew(const Eigen::Vector3d& vector) {
  Eigen::Matrix3d skew;
  skew << 0.0, -vector.z(), vector.y(),
      vector.z(), 0.0, -vector.x(),
      -vector.y(), vector.x(), 0.0;
  return skew;
}

Eigen::Matrix3d Symmetrize(const Eigen::Matrix3d& matrix) {
  return 0.5 * (matrix + matrix.transpose());
}

double Clamp(double value, double minimum, double maximum) {
  return std::max(minimum, std::min(value, maximum));
}

}  // namespace

std::size_t VoxelKeyHash::operator()(const VoxelKey& key) const {
  const auto hx = static_cast<std::uint64_t>(static_cast<std::int64_t>(key.x)) * 73856093ULL;
  const auto hy = static_cast<std::uint64_t>(static_cast<std::int64_t>(key.y)) * 19349663ULL;
  const auto hz = static_cast<std::uint64_t>(static_cast<std::int64_t>(key.z)) * 83492791ULL;
  return static_cast<std::size_t>(hx ^ hy ^ hz);
}

Eigen::Matrix3d ComputeLidarMeasurementCovariance(
    const Eigen::Vector3d& point_lidar,
    double range_stddev,
    double angular_stddev_rad) {
  const double range = point_lidar.norm();
  if (!std::isfinite(range) || range < 1e-9) {
    return Eigen::Matrix3d::Identity() * range_stddev * range_stddev;
  }

  const Eigen::Vector3d direction = point_lidar / range;
  const Eigen::Matrix3d radial = direction * direction.transpose();
  const Eigen::Matrix3d tangential = Eigen::Matrix3d::Identity() - radial;
  const double radial_variance = range_stddev * range_stddev;
  const double tangential_stddev = range * angular_stddev_rad;
  return Symmetrize(radial_variance * radial +
                    tangential_stddev * tangential_stddev * tangential);
}

Eigen::Matrix3d ComputeWorldPointCovariance(
    const Eigen::Vector3d& point_lidar,
    const Eigen::Matrix3d& rotation_imu_lidar,
    const Eigen::Vector3d& translation_imu_lidar,
    const Eigen::Matrix3d& rotation_world_imu,
    const Eigen::Matrix<double, 6, 6>& pose_covariance_translation_rotation,
    double range_stddev,
    double angular_stddev_rad) {
  const Eigen::Matrix3d lidar_covariance =
      ComputeLidarMeasurementCovariance(point_lidar, range_stddev, angular_stddev_rad);
  const Eigen::Matrix3d rotation_world_lidar = rotation_world_imu * rotation_imu_lidar;
  const Eigen::Vector3d point_imu = rotation_imu_lidar * point_lidar + translation_imu_lidar;

  Eigen::Matrix<double, 3, 6> pose_jacobian = Eigen::Matrix<double, 3, 6>::Zero();
  pose_jacobian.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
  pose_jacobian.block<3, 3>(0, 3) = -rotation_world_imu * Skew(point_imu);

  const Eigen::Matrix3d measurement_covariance =
      rotation_world_lidar * lidar_covariance * rotation_world_lidar.transpose();
  const Eigen::Matrix3d pose_covariance =
      pose_jacobian * pose_covariance_translation_rotation * pose_jacobian.transpose();
  return Symmetrize(measurement_covariance + pose_covariance);
}

VoxelPcaFitter::VoxelPcaFitter(VoxelPcaOptions options) : options_(options) {
  if (options_.voxel_size <= 0.0) {
    throw std::invalid_argument("voxel_size must be positive");
  }
  if (options_.min_points < 1) {
    throw std::invalid_argument("min_points must be at least one");
  }
}

VoxelKey VoxelPcaFitter::KeyOf(const Eigen::Vector3d& point) const {
  return {
      static_cast<int>(std::floor(point.x() / options_.voxel_size)),
      static_cast<int>(std::floor(point.y() / options_.voxel_size)),
      static_cast<int>(std::floor(point.z() / options_.voxel_size))};
}

std::unordered_map<VoxelKey, VoxelPcaPrior, VoxelKeyHash> VoxelPcaFitter::Fit(
    const std::vector<ColoredPoint>& points) const {
  std::unordered_map<VoxelKey, std::vector<ColoredPoint>, VoxelKeyHash> buckets;
  buckets.reserve(points.size());
  for (const auto& point : points) {
    if (point.position.allFinite() && point.world_covariance.allFinite()) {
      buckets[KeyOf(point.position)].push_back(point);
    }
  }

  std::unordered_map<VoxelKey, VoxelPcaPrior, VoxelKeyHash> priors;
  priors.reserve(buckets.size());
  for (const auto& bucket : buckets) {
    priors.emplace(bucket.first, FitOne(bucket.second));
  }
  return priors;
}

VoxelPcaPrior VoxelPcaFitter::FitOne(const std::vector<ColoredPoint>& points) const {
  VoxelPcaPrior prior;
  prior.point_count = static_cast<int>(points.size());
  if (points.empty()) {
    return prior;
  }

  for (const auto& point : points) {
    prior.mean += point.position;
    prior.color += point.color;
  }
  const double inverse_count = 1.0 / static_cast<double>(points.size());
  prior.mean *= inverse_count;
  prior.color *= inverse_count;

  if (prior.point_count < options_.min_points) {
    prior.log_scale = Eigen::Vector3d::Constant(std::log(options_.voxel_size));
    return prior;
  }

  for (const auto& point : points) {
    const Eigen::Vector3d centered = point.position - prior.mean;
    prior.covariance += centered * centered.transpose();
  }
  prior.covariance *= inverse_count;

  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(prior.covariance);
  if (solver.info() != Eigen::Success) {
    return prior;
  }
  prior.eigenvalues = solver.eigenvalues().cwiseMax(0.0);
  prior.rotation = solver.eigenvectors();
  if (prior.rotation.determinant() < 0.0) {
    prior.rotation.col(2) *= -1.0;
  }

  int direction_index = -1;
  if (prior.eigenvalues.x() < options_.plane_eigenvalue_threshold) {
    prior.type = GeometryType::kPlane;
    direction_index = 0;
  } else {
    const double line_ratio = prior.eigenvalues.z() /
        std::max(prior.eigenvalues.x(), options_.min_eigenvalue);
    if (line_ratio > options_.line_eigenvalue_ratio_threshold) {
      prior.type = GeometryType::kLine;
      direction_index = 2;
    }
  }

  bool degenerate_direction = direction_index < 0;
  if (direction_index >= 0) {
    const Eigen::Vector3d direction = prior.rotation.col(direction_index);
    for (const auto& point : points) {
      Eigen::Matrix3d coefficient_jacobian = Eigen::Matrix3d::Zero();
      const Eigen::Vector3d centered = point.position - prior.mean;
      for (int eigen_index = 0; eigen_index < 3; ++eigen_index) {
        if (eigen_index == direction_index) {
          continue;
        }
        const double eigenvalue_gap =
            prior.eigenvalues[direction_index] - prior.eigenvalues[eigen_index];
        if (std::abs(eigenvalue_gap) < options_.min_eigenvalue_gap) {
          degenerate_direction = true;
          continue;
        }
        const Eigen::Vector3d other_direction = prior.rotation.col(eigen_index);
        const Eigen::Matrix3d symmetric_outer =
            other_direction * direction.transpose() + direction * other_direction.transpose();
        coefficient_jacobian.row(eigen_index) =
            centered.transpose() * symmetric_outer /
            (static_cast<double>(points.size()) * eigenvalue_gap);
      }

      Eigen::Matrix<double, 6, 3> descriptor_jacobian =
          Eigen::Matrix<double, 6, 3>::Zero();
      descriptor_jacobian.topRows<3>() = prior.rotation * coefficient_jacobian;
      descriptor_jacobian.bottomRows<3>() =
          Eigen::Matrix3d::Identity() * inverse_count;
      prior.descriptor_covariance +=
          descriptor_jacobian * point.world_covariance * descriptor_jacobian.transpose();
    }
    prior.descriptor_covariance =
        0.5 * (prior.descriptor_covariance + prior.descriptor_covariance.transpose());
  }

  prior.directional_covariance_trace =
      prior.descriptor_covariance.topLeftCorner<3, 3>().trace();
  if (degenerate_direction) {
    prior.directional_covariance_trace = std::numeric_limits<double>::infinity();
  }
  prior.reliable = prior.type != GeometryType::kUnreliable &&
      std::isfinite(prior.directional_covariance_trace) &&
      prior.directional_covariance_trace <= options_.max_directional_covariance_trace;

  for (int axis = 0; axis < 3; ++axis) {
    const double scale = Clamp(
        std::sqrt(std::max(prior.eigenvalues[axis], options_.min_eigenvalue)),
        options_.min_scale,
        options_.max_scale);
    prior.log_scale[axis] = std::log(scale);
  }
  return prior;
}

}  // namespace rmgs
