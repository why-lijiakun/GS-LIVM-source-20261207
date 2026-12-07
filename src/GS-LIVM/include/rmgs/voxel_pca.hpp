#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace rmgs {

using Matrix6d = Eigen::Matrix<double, 6, 6>;

struct ColoredPoint {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Eigen::Vector3d position = Eigen::Vector3d::Zero();
  Eigen::Vector3d color = Eigen::Vector3d::Zero();
  Eigen::Matrix3d world_covariance = Eigen::Matrix3d::Identity() * 1e-4;
};

enum class GeometryType { kUnreliable = 0, kPlane = 1, kLine = 2 };

struct VoxelPcaPrior {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
  Eigen::Vector3d color = Eigen::Vector3d::Zero();
  Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
  Eigen::Vector3d eigenvalues = Eigen::Vector3d::Zero();
  Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
  Eigen::Vector3d log_scale = Eigen::Vector3d::Constant(-5.0);
  Matrix6d descriptor_covariance = Matrix6d::Zero();
  GeometryType type = GeometryType::kUnreliable;
  bool reliable = false;
  double directional_covariance_trace = 0.0;
  int point_count = 0;
};

struct VoxelPcaOptions {
  double voxel_size = 0.08;
  int min_points = 8;
  double plane_eigenvalue_threshold = 2.5e-4;
  double line_eigenvalue_ratio_threshold = 15.0;
  double max_directional_covariance_trace = 0.02;
  double min_eigenvalue = 1e-10;
  double min_eigenvalue_gap = 1e-9;
  double min_scale = 1e-4;
  double max_scale = 1.0;
};

struct VoxelKey {
  int x = 0;
  int y = 0;
  int z = 0;

  bool operator==(const VoxelKey& rhs) const {
    return x == rhs.x && y == rhs.y && z == rhs.z;
  }
};

struct VoxelKeyHash {
  std::size_t operator()(const VoxelKey& key) const;
};

Eigen::Matrix3d ComputeLidarMeasurementCovariance(
    const Eigen::Vector3d& point_lidar,
    double range_stddev,
    double angular_stddev_rad);

Eigen::Matrix3d ComputeWorldPointCovariance(
    const Eigen::Vector3d& point_lidar,
    const Eigen::Matrix3d& rotation_imu_lidar,
    const Eigen::Vector3d& translation_imu_lidar,
    const Eigen::Matrix3d& rotation_world_imu,
    const Eigen::Matrix<double, 6, 6>& pose_covariance_translation_rotation,
    double range_stddev,
    double angular_stddev_rad);

class VoxelPcaFitter {
 public:
  explicit VoxelPcaFitter(VoxelPcaOptions options);

  std::unordered_map<VoxelKey, VoxelPcaPrior, VoxelKeyHash> Fit(
      const std::vector<ColoredPoint>& points) const;

  VoxelKey KeyOf(const Eigen::Vector3d& point) const;

 private:
  VoxelPcaPrior FitOne(const std::vector<ColoredPoint>& points) const;

  VoxelPcaOptions options_;
};

}  // namespace rmgs
