#include "rmgs/gaussian_loop_closure.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct TrajectoryPose {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  double timestamp = 0.0;
  Eigen::Isometry3d pose_world_camera = Eigen::Isometry3d::Identity();
};

using Trajectory = std::vector<
    TrajectoryPose,
    Eigen::aligned_allocator<TrajectoryPose>>;

Trajectory LoadCameraTrajectory(const std::string& path) {
  std::ifstream stream(path);
  if (!stream) {
    throw std::runtime_error("cannot open trajectory: " + path);
  }
  Eigen::Matrix3d rotation_imu_camera;
  // RetailStreet calibration from FAST-LIVO2 config/avia.yaml:
  // R_imu_camera = Rcl^T,
  // t_imu_camera = t_imu_lidar - Rcl^T * Pcl.
  rotation_imu_camera <<
      0.00610193, -0.00615449, 0.999962,
      -0.999863, 0.0153796, 0.00619598,
      -0.0154172, -0.999863, -0.0060598;
  const Eigen::Vector3d translation_imu_camera(
      0.06736994, 0.04124177, 0.07642167);
  Trajectory trajectory;
  double timestamp = 0.0;
  double tx = 0.0;
  double ty = 0.0;
  double tz = 0.0;
  double qx = 0.0;
  double qy = 0.0;
  double qz = 0.0;
  double qw = 1.0;
  while (stream >> timestamp >> tx >> ty >> tz >> qx >> qy >> qz >> qw) {
    Eigen::Quaterniond rotation_world_imu(qw, qx, qy, qz);
    rotation_world_imu.normalize();
    TrajectoryPose pose;
    pose.timestamp = timestamp;
    pose.pose_world_camera.linear() =
        rotation_world_imu.toRotationMatrix() * rotation_imu_camera;
    pose.pose_world_camera.translation() =
        rotation_world_imu * translation_imu_camera + Eigen::Vector3d(tx, ty, tz);
    trajectory.push_back(std::move(pose));
  }
  if (trajectory.empty()) {
    throw std::runtime_error("trajectory is empty: " + path);
  }
  return trajectory;
}

std::vector<int> BuildLoopframeRows(const Trajectory& trajectory) {
  std::vector<int> loopframes = {0};
  for (int row = 2; row < static_cast<int>(trajectory.size()); row += 2) {
    const auto& previous = trajectory[loopframes.back()].pose_world_camera;
    const auto& current = trajectory[row].pose_world_camera;
    const Eigen::Isometry3d relative = previous.inverse() * current;
    if (relative.translation().norm() >= 0.5 ||
        Eigen::AngleAxisd(relative.linear()).angle() >= 10.0 * M_PI / 180.0) {
      loopframes.push_back(row);
    }
  }
  return loopframes;
}

rmgs::LoopCameraVector BuildHistoricalViews(
    const Trajectory& trajectory,
    const std::vector<int>& loopframes,
    int historical_node,
    int neighbor_keyframes) {
  if (historical_node < 0 || historical_node >= static_cast<int>(loopframes.size())) {
    throw std::runtime_error("historical node is outside the reconstructed pose graph");
  }
  const int accepted_index = loopframes[historical_node] / 2;
  const int first = std::max(0, accepted_index - neighbor_keyframes);
  const int last = std::min(
      static_cast<int>((trajectory.size() - 1) / 2),
      accepted_index + neighbor_keyframes);
  rmgs::LoopCameraVector views;
  for (int keyframe = first; keyframe <= last; ++keyframe) {
    const int row = keyframe * 2;
    rmgs::LoopCamera camera;
    camera.pose_world_camera = trajectory[row].pose_world_camera;
    camera.fx = 646.78472;
    camera.fy = 646.65775;
    camera.cx = 313.456795;
    camera.cy = 261.399612;
    camera.width = 640;
    camera.height = 512;
    views.push_back(std::move(camera));
  }
  return views;
}

struct PlyLayout {
  std::uint64_t vertex_count = 0;
  std::vector<std::string> properties;
};

PlyLayout ReadPlyHeader(std::ifstream& stream) {
  PlyLayout layout;
  std::string line;
  if (!std::getline(stream, line) || line != "ply") {
    throw std::runtime_error("input is not a PLY file");
  }
  bool in_vertices = false;
  while (std::getline(stream, line)) {
    std::istringstream fields(line);
    std::string keyword;
    fields >> keyword;
    if (keyword == "format") {
      std::string format;
      fields >> format;
      if (format != "binary_little_endian") {
        throw std::runtime_error("only binary little-endian PLY is supported");
      }
    } else if (keyword == "element") {
      std::string element;
      std::uint64_t count = 0;
      fields >> element >> count;
      in_vertices = element == "vertex";
      if (in_vertices) {
        layout.vertex_count = count;
      }
    } else if (keyword == "property" && in_vertices) {
      std::string type;
      std::string name;
      fields >> type >> name;
      if (type != "float") {
        throw std::runtime_error("probe expects float PLY vertex properties");
      }
      layout.properties.push_back(name);
    } else if (keyword == "end_header") {
      break;
    }
  }
  if (layout.vertex_count == 0 || layout.properties.empty()) {
    throw std::runtime_error("PLY contains no vertex records");
  }
  return layout;
}

int PropertyIndex(const PlyLayout& layout, const std::string& name) {
  const auto entry = std::find(layout.properties.begin(), layout.properties.end(), name);
  if (entry == layout.properties.end()) {
    throw std::runtime_error("PLY is missing property: " + name);
  }
  return static_cast<int>(std::distance(layout.properties.begin(), entry));
}

std::pair<rmgs::LoopGaussianVector, rmgs::LoopGaussianVector> LoadLoopSets(
    const std::string& path,
    int source_segment,
    const rmgs::LoopCameraVector& historical_views,
    const rmgs::LoopTargetOptions& target_options) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("cannot open PLY: " + path);
  }
  const PlyLayout layout = ReadPlyHeader(stream);
  const int x_index = PropertyIndex(layout, "x");
  const int y_index = PropertyIndex(layout, "y");
  const int z_index = PropertyIndex(layout, "z");
  const int opacity_index = PropertyIndex(layout, "opacity");
  const int scale_index = PropertyIndex(layout, "scale_0");
  const int rotation_index = PropertyIndex(layout, "rot_0");
  const int segment_index = PropertyIndex(layout, "segment_id");
  std::vector<float> row(layout.properties.size());
  rmgs::LoopGaussianVector source;
  rmgs::LoopGaussianVector target;
  for (std::uint64_t vertex = 0; vertex < layout.vertex_count; ++vertex) {
    stream.read(
        reinterpret_cast<char*>(row.data()),
        static_cast<std::streamsize>(row.size() * sizeof(float)));
    if (!stream) {
      throw std::runtime_error("PLY ended before all vertices were read");
    }
    const double opacity = 1.0 / (1.0 + std::exp(-row[opacity_index]));
    if (!std::isfinite(opacity) || opacity < target_options.minimum_opacity) {
      continue;
    }
    rmgs::LoopGaussian gaussian;
    gaussian.mean = Eigen::Vector3d(row[x_index], row[y_index], row[z_index]);
    gaussian.segment_id = static_cast<int>(std::llround(row[segment_index]));
    gaussian.opacity = opacity;
    if (!gaussian.mean.allFinite()) {
      continue;
    }
    Eigen::Quaterniond rotation(
        row[rotation_index],
        row[rotation_index + 1],
        row[rotation_index + 2],
        row[rotation_index + 3]);
    rotation.normalize();
    const Eigen::Vector3d scale = Eigen::Vector3d(
        row[scale_index], row[scale_index + 1], row[scale_index + 2])
                                      .array()
                                      .exp();
    gaussian.covariance = rotation.toRotationMatrix() *
        scale.array().square().matrix().asDiagonal() *
        rotation.toRotationMatrix().transpose();
    if (gaussian.segment_id == source_segment) {
      source.push_back(std::move(gaussian));
      continue;
    }
    const bool visible = std::any_of(
        historical_views.begin(),
        historical_views.end(),
        [&](const rmgs::LoopCamera& camera) {
          return rmgs::IsVisibleFromLoopCamera(
              gaussian.mean, camera, target_options);
        });
    if (visible) {
      target.push_back(std::move(gaussian));
    }
  }
  return {std::move(source), std::move(target)};
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5 || argc > 6) {
    std::cerr << "usage: " << argv[0]
              << " POINT_CLOUD.ply TRAJECTORY.txt SOURCE_SEGMENT HISTORICAL_NODE"
                 " [NEIGHBOR_KEYFRAMES=8]\n";
    return 2;
  }
  try {
    const int source_segment = std::stoi(argv[3]);
    const int historical_node = std::stoi(argv[4]);
    const int neighbor_keyframes = argc == 6 ? std::stoi(argv[5]) : 8;
    const auto trajectory = LoadCameraTrajectory(argv[2]);
    const auto loopframes = BuildLoopframeRows(trajectory);
    const auto historical_views = BuildHistoricalViews(
        trajectory, loopframes, historical_node, neighbor_keyframes);
    rmgs::LoopTargetOptions target_options;
    target_options.maximum_camera_distance = 30.0;
    target_options.minimum_opacity = 0.05;
    target_options.image_border = 8;
    auto [source, target] = LoadLoopSets(
        argv[1], source_segment, historical_views, target_options);

    rmgs::GaussianGicpOptions options;
    options.voxel_size = 0.15;
    options.maximum_correspondence_distance = 1.0;
    options.maximum_accepted_rmse = 0.20;
    options.minimum_inlier_ratio = 0.20;
    options.maximum_source_points = 30000;
    options.maximum_target_points = 100000;
    const auto result = rmgs::AlignGaussianSets(source, target, options);
    std::cout << std::setprecision(9)
              << "reconstructed_loopframes=" << loopframes.size()
              << " historical_views=" << historical_views.size()
              << " raw_source=" << source.size()
              << " raw_target=" << target.size() << '\n'
              << "accepted=" << std::boolalpha << result.accepted
              << " converged=" << result.converged
              << " source=" << result.source_points
              << " target=" << result.target_points
              << " correspondences=" << result.correspondences
              << " inlier_ratio=" << result.inlier_ratio
              << " rmse=" << result.euclidean_rmse
              << " mahalanobis=" << result.mean_mahalanobis_error << '\n'
              << "translation="
              << result.transform_target_source.translation().transpose()
              << " norm=" << result.transform_target_source.translation().norm() << '\n'
              << "rotation_deg="
              << Eigen::AngleAxisd(result.transform_target_source.linear()).angle() *
                     180.0 / M_PI
              << '\n'
              << "transform=\n" << result.transform_target_source.matrix() << '\n';
    return result.accepted ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
