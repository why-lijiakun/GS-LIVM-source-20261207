#include "rmgs/cascaded_initializer.hpp"
#include "rmgs/canonical_surface_manager.hpp"
#include "rmgs/dense_ffm_provider.hpp"
#include "rmgs/loopframe_segmenter.hpp"
#include "rmgs/voxel_pca.hpp"

#include <Eigen/Geometry>

#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void Check(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void CheckNear(double actual, double expected, double tolerance, const std::string& message) {
  if (std::abs(actual - expected) > tolerance) {
    throw std::runtime_error(
        message + ": actual=" + std::to_string(actual) +
        ", expected=" + std::to_string(expected));
  }
}

std::vector<rmgs::ColoredPoint> MakePlane(double point_variance) {
  std::vector<rmgs::ColoredPoint> points;
  for (int x = 0; x < 5; ++x) {
    for (int y = 0; y < 5; ++y) {
      rmgs::ColoredPoint point;
      point.position = Eigen::Vector3d(0.2 + 0.1 * x, 0.2 + 0.1 * y, 0.5);
      point.color = Eigen::Vector3d(0.2, 0.4, 0.6);
      point.world_covariance = Eigen::Matrix3d::Identity() * point_variance;
      points.push_back(point);
    }
  }
  return points;
}

void TestVoxelPcaEquation() {
  rmgs::VoxelPcaOptions options;
  options.voxel_size = 1.0;
  options.min_points = 8;
  options.plane_eigenvalue_threshold = 1e-6;
  options.max_directional_covariance_trace = 1e6;
  rmgs::VoxelPcaFitter fitter(options);

  const auto priors = fitter.Fit(MakePlane(1e-6));
  Check(priors.size() == 1, "plane points should occupy one voxel");
  const auto& prior = priors.begin()->second;
  Check(prior.type == rmgs::GeometryType::kPlane, "plane classification failed");
  Check(prior.reliable, "well-conditioned plane should be reliable");
  CheckNear(prior.mean.x(), 0.4, 1e-12, "plane mean x");
  CheckNear(prior.mean.y(), 0.4, 1e-12, "plane mean y");
  Check(std::abs(prior.rotation.col(0).dot(Eigen::Vector3d::UnitZ())) > 0.999,
        "minimum-eigenvalue axis should be the plane normal");
  Check(prior.directional_covariance_trace > 0.0,
        "equation (2) should propagate non-zero directional covariance");

  const auto scaled_priors = fitter.Fit(MakePlane(4e-6));
  const double covariance_ratio =
      scaled_priors.begin()->second.directional_covariance_trace /
      prior.directional_covariance_trace;
  CheckNear(covariance_ratio, 4.0, 1e-9,
            "descriptor covariance must scale linearly with point covariance");

  std::vector<rmgs::ColoredPoint> line_points;
  for (int index = 0; index < 30; ++index) {
    rmgs::ColoredPoint point;
    point.position = Eigen::Vector3d(
        0.1 + 0.025 * index,
        0.5 + 0.01 * std::sin(0.7 * index),
        0.5 + 0.02 * std::cos(1.1 * index));
    point.world_covariance = Eigen::Matrix3d::Identity() * 1e-6;
    line_points.push_back(point);
  }
  options.plane_eigenvalue_threshold = 0.0;
  options.line_eigenvalue_ratio_threshold = 20.0;
  rmgs::VoxelPcaFitter line_fitter(options);
  const auto line_priors = line_fitter.Fit(line_points);
  Check(line_priors.begin()->second.type == rmgs::GeometryType::kLine,
        "line classification failed");
  Check(std::abs(line_priors.begin()->second.rotation.col(2).dot(Eigen::Vector3d::UnitX())) > 0.99,
        "maximum-eigenvalue axis should follow the line");
}

void TestWorldPointCovariance() {
  Eigen::Matrix<double, 6, 6> pose_covariance = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix3d covariance = rmgs::ComputeWorldPointCovariance(
      Eigen::Vector3d(0.0, 0.0, 10.0),
      Eigen::Matrix3d::Identity(),
      Eigen::Vector3d::Zero(),
      Eigen::Matrix3d::Identity(),
      pose_covariance,
      0.2,
      0.01);
  CheckNear(covariance(0, 0), 0.01, 1e-12, "angular covariance x");
  CheckNear(covariance(1, 1), 0.01, 1e-12, "angular covariance y");
  CheckNear(covariance(2, 2), 0.04, 1e-12, "range covariance z");

  pose_covariance.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity() * 0.25;
  covariance = rmgs::ComputeWorldPointCovariance(
      Eigen::Vector3d(0.0, 0.0, 10.0),
      Eigen::Matrix3d::Identity(),
      Eigen::Vector3d::Zero(),
      Eigen::Matrix3d::Identity(),
      pose_covariance,
      0.2,
      0.01);
  CheckNear(covariance(2, 2), 0.29, 1e-12, "pose translation covariance");
}

rmgs::KeyframeRecord MakeKeyframe(int index, double x, double yaw = 0.0) {
  rmgs::KeyframeRecord keyframe;
  keyframe.frame_index = index;
  keyframe.pose_world_sensor.translation() = Eigen::Vector3d(x, 0.0, 0.0);
  keyframe.pose_world_sensor.linear() =
      Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  return keyframe;
}

void TestDeterministicTestSplit() {
  Check(!rmgs::IsDeterministicTestFrame(7, 0, 7),
        "disabled deterministic split selected a frame");
  Check(rmgs::IsDeterministicTestFrame(7, 8, 7),
        "deterministic split missed its first test frame");
  Check(rmgs::IsDeterministicTestFrame(15, 8, 7),
        "deterministic split missed a later test frame");
  Check(!rmgs::IsDeterministicTestFrame(14, 8, 7),
        "deterministic split selected a training frame");
  Check(rmgs::IsDeterministicTestFrame(7, 8, -1),
        "negative test offset was not normalized");
}

void TestLoopframeSegmentation() {
  rmgs::LoopframeOptions options;
  options.keyframe_index_gap = 2;
  options.translation_threshold = 1.0;
  options.rotation_threshold_rad = 0.5;
  rmgs::LoopframeSegmenter segmenter(options);

  auto event = segmenter.Observe(MakeKeyframe(0, 0.0));
  Check(event.accepted_keyframe && event.created_loopframe && !event.closed_segment,
        "first keyframe should establish the first loopframe");
  event = segmenter.Observe(MakeKeyframe(1, 0.2));
  Check(!event.accepted_keyframe, "frame-index gap should reject frame 1");
  event = segmenter.Observe(MakeKeyframe(2, 0.4));
  Check(event.accepted_keyframe && !event.created_loopframe,
        "sub-threshold keyframe should remain in the open segment");
  event = segmenter.Observe(MakeKeyframe(4, 1.2));
  Check(event.closed_segment.has_value(), "translation should close a segment");
  Check(event.closed_segment->segment_id == 0, "first segment id");
  Check(event.closed_segment->keyframes.size() == 3,
        "closed segment should include both boundary loopframes");

  event = segmenter.Observe(MakeKeyframe(6, 1.2, 0.6));
  Check(event.closed_segment.has_value(), "rotation should close a segment");
  Check(event.closed_segment->segment_id == 1, "second segment id");
  Check(event.closed_segment->keyframes.size() == 2,
        "successive segments should share one boundary loopframe");
}

class SyntheticFfm final : public rmgs::FfmAttributeProvider {
 public:
  std::optional<Eigen::Vector2i> RasterCell(
      int view_id, const Eigen::Vector2d& pixel) const override {
    (void)view_id;
    return Eigen::Vector2i(
        static_cast<int>(std::floor(pixel.x() / 2.0)),
        static_cast<int>(std::floor(pixel.y() / 2.0)));
  }

  std::optional<rmgs::FfmAttributes> Query(
      int view_id, const Eigen::Vector2d& pixel) const override {
    rmgs::FfmAttributes attributes;
    attributes.valid = pixel.x() < 60.0;
    attributes.anisotropy = Eigen::Vector3d(1.0, 2.0, 4.0);
    attributes.rotation_camera = Eigen::Quaterniond(
        Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitX()));
    attributes.opacity = 0.8;
    attributes.sh_rest = Eigen::VectorXd::Constant(1, static_cast<double>(view_id));
    return attributes;
  }
};

void TestMultiscalePcaPrefersFineReliablePrior() {
  rmgs::VoxelPcaOptions coarse_options;
  coarse_options.voxel_size = 1.0;
  rmgs::VoxelPcaFitter coarse_fitter(coarse_options);
  auto fine_options = coarse_options;
  fine_options.voxel_size = 0.1;
  rmgs::VoxelPcaFitter fine_fitter(fine_options);

  std::vector<rmgs::InitPoint> points(1);
  points[0].position_world = Eigen::Vector3d(0.05, 0.05, 2.0);
  points[0].color = Eigen::Vector3d(0.2, 0.3, 0.4);
  std::vector<rmgs::CameraModel> views;

  rmgs::VoxelPcaPrior coarse_prior;
  coarse_prior.reliable = true;
  coarse_prior.type = rmgs::GeometryType::kPlane;
  coarse_prior.log_scale = Eigen::Vector3d::Constant(std::log(0.2));
  std::unordered_map<rmgs::VoxelKey, rmgs::VoxelPcaPrior, rmgs::VoxelKeyHash> coarse_priors;
  coarse_priors.emplace(coarse_fitter.KeyOf(points[0].position_world), coarse_prior);

  rmgs::VoxelPcaPrior fine_prior = coarse_prior;
  fine_prior.log_scale = Eigen::Vector3d::Constant(std::log(0.04));
  std::unordered_map<rmgs::VoxelKey, rmgs::VoxelPcaPrior, rmgs::VoxelKeyHash> fine_priors;
  fine_priors.emplace(fine_fitter.KeyOf(points[0].position_world), fine_prior);

  rmgs::CascadedInitOptions options;
  options.duplicate_distance = 0.0;
  options.pca_beta_min = 1.0;
  options.pca_beta_max = 1.0;
  rmgs::CascadedInitializer initializer(options);
  const auto fine_gaussians = initializer.InitializeSegment(
      0, points, views, coarse_priors, coarse_fitter, nullptr, {},
      &fine_priors, &fine_fitter);
  Check(fine_gaussians.size() == 1, "multiscale PCA should initialize one Gaussian");
  CheckNear(std::exp(fine_gaussians[0].log_scale[0]), 0.04, 1e-12,
            "fine reliable PCA prior must be preferred");

  fine_priors.begin()->second.reliable = false;
  const auto coarse_gaussians = initializer.InitializeSegment(
      1, points, views, coarse_priors, coarse_fitter, nullptr, {},
      &fine_priors, &fine_fitter);
  CheckNear(std::exp(coarse_gaussians[0].log_scale[0]), 0.2, 1e-12,
            "coarse PCA prior must be the fallback when fine is unreliable");
}

void TestCascadedInitialization() {
  rmgs::VoxelPcaOptions pca_options;
  pca_options.voxel_size = 1.0;
  rmgs::VoxelPcaFitter fitter(pca_options);

  std::vector<rmgs::CameraModel> views(2);
  for (auto& view : views) {
    view.width = 100;
    view.height = 100;
    view.fx = 100.0;
    view.fy = 100.0;
    view.cx = 50.0;
    view.cy = 50.0;
  }
  views[0].view_id = 10;
  views[1].view_id = 20;
  views[1].pose_world_camera.translation().z() = 1.0;

  std::vector<rmgs::InitPoint> points(3);
  points[0].position_world = Eigen::Vector3d(0.0, 0.0, 2.0);
  points[1].position_world = Eigen::Vector3d(0.04, 0.0, 4.0);
  points[2].position_world = Eigen::Vector3d(1.0, 0.0, 4.0);

  rmgs::VoxelPcaPrior pca_prior;
  pca_prior.reliable = true;
  pca_prior.type = rmgs::GeometryType::kPlane;
  pca_prior.mean = points[1].position_world;
  pca_prior.rotation = Eigen::Matrix3d::Identity();
  pca_prior.log_scale = Eigen::Vector3d::Constant(-2.0);
  std::unordered_map<rmgs::VoxelKey, rmgs::VoxelPcaPrior, rmgs::VoxelKeyHash> priors;
  priors.emplace(fitter.KeyOf(points[1].position_world), pca_prior);

  rmgs::CascadedInitOptions options;
  Check(options.pca_beta_ratio_only,
        "Eq. (5) ratio-only PCA beta should be the default");
  options.duplicate_distance = 0.01;
  options.pca_beta_min = 0.7;
  options.pca_beta_max = 2.0;
  options.non_model_opacity = 0.25;
  options.sh_rest_dimensions = 4;
  rmgs::CascadedInitializer initializer(options);
  SyntheticFfm ffm;
  const auto gaussians = initializer.InitializeSegment(
      7, points, views, priors, fitter, &ffm);

  Check(gaussians.size() == 3, "one Gaussian should be initialized per unique point");
  Check(gaussians[0].branch == rmgs::InitBranch::kModel,
        "near FFM-raster z-buffer winner should use model attributes");
  Check(gaussians[0].source_view_id == 20,
        "closer valid loopframe view should be selected");
  CheckNear(gaussians[0].log_scale[0], std::log(0.01 / std::sqrt(7.0)), 1e-12,
            "RMS-normalized model scale x");
  CheckNear(gaussians[0].log_scale[2], std::log(0.04 / std::sqrt(7.0)), 1e-12,
            "RMS-normalized model scale z");
  CheckNear(gaussians[0].sh_rest[0], 20.0, 1e-12, "selected view attributes");

  auto appearance_options = options;
  appearance_options.ffm_geometry_enabled = false;
  rmgs::CascadedInitializer appearance_initializer(appearance_options);
  const auto appearance_gaussians = appearance_initializer.InitializeSegment(
      7, points, views, priors, fitter, &ffm);
  Check(appearance_gaussians[0].branch == rmgs::InitBranch::kModel,
        "appearance-only FFM point should retain its model source");
  CheckNear(appearance_gaussians[0].log_scale[0], std::log(0.01), 1e-12,
            "appearance-only FFM point should use heuristic geometry");
  CheckNear(
      (appearance_gaussians[0].rotation - Eigen::Matrix3d::Identity()).norm(),
      0.0,
      1e-12,
      "appearance-only FFM point should not use model rotation");
  CheckNear(appearance_gaussians[0].opacity, 0.8, 1e-12,
            "appearance-only FFM point should retain model opacity");
  CheckNear(appearance_gaussians[0].sh_rest[0], 20.0, 1e-12,
            "appearance-only FFM point should retain model SH");

  auto rotation_only_options = options;
  rotation_only_options.ffm_scale_enabled = false;
  rmgs::CascadedInitializer rotation_only_initializer(rotation_only_options);
  const auto rotation_only_gaussians = rotation_only_initializer.InitializeSegment(
      7, points, views, priors, fitter, &ffm);
  CheckNear(rotation_only_gaussians[0].log_scale[0], std::log(0.01), 1e-12,
            "rotation-only FFM point should use heuristic scale");
  Check(
      (rotation_only_gaussians[0].rotation - Eigen::Matrix3d::Identity()).norm() > 0.1,
      "rotation-only FFM point should retain model rotation");

  auto scale_only_options = options;
  scale_only_options.ffm_rotation_enabled = false;
  rmgs::CascadedInitializer scale_only_initializer(scale_only_options);
  const auto scale_only_gaussians = scale_only_initializer.InitializeSegment(
      7, points, views, priors, fitter, &ffm);
  CheckNear(
      scale_only_gaussians[0].log_scale[0],
      std::log(0.01 / std::sqrt(7.0)),
      1e-12,
      "scale-only FFM point should retain model scale");
  CheckNear(
      (scale_only_gaussians[0].rotation - Eigen::Matrix3d::Identity()).norm(),
      0.0,
      1e-12,
      "scale-only FFM point should use heuristic rotation");

  auto max_scale_options = options;
  max_scale_options.ffm_scale_normalize_by_max = true;
  rmgs::CascadedInitializer max_scale_initializer(max_scale_options);
  const auto max_scale_gaussians = max_scale_initializer.InitializeSegment(
      7, points, views, priors, fitter, &ffm);
  CheckNear(
      max_scale_gaussians[0].log_scale[0],
      std::log(0.0025),
      1e-12,
      "max-normalized model scale x");
  CheckNear(
      max_scale_gaussians[0].log_scale[2],
      std::log(0.01),
      1e-12,
      "max-normalized model scale z");

  auto opacity_options = options;
  opacity_options.ffm_opacity_override = 0.1;
  rmgs::CascadedInitializer opacity_initializer(opacity_options);
  const auto opacity_gaussians = opacity_initializer.InitializeSegment(
      7, points, views, priors, fitter, &ffm);
  CheckNear(opacity_gaussians[0].opacity, 0.1, 1e-12,
            "FFM opacity override should replace model opacity");

  Check(gaussians[1].branch == rmgs::InitBranch::kVoxelPca,
        "occluded point should fall back to voxel-PCA");
  CheckNear(gaussians[1].log_scale[0], -2.0 + std::log(0.7), 1e-12,
            "bounded Eq. (5) ratio-only PCA factor");
  CheckNear(gaussians[1].opacity, 0.25, 1e-12, "constant non-model opacity");
  Check(gaussians[1].has_lidar_plane,
        "reliable PCA plane should be carried into the Gaussian prior");
  CheckNear(gaussians[1].lidar_plane.head<3>().norm(), 1.0, 1e-12,
            "LiDAR plane normal must be normalized");
  CheckNear(gaussians[1].lidar_plane.head<3>().dot(gaussians[1].mean) +
                gaussians[1].lidar_plane[3],
            0.0, 1e-12, "newborn PCA Gaussian should lie on its LiDAR plane");
  Check(gaussians[1].sh_rest.size() == 4 && gaussians[1].sh_rest.isZero(),
        "non-model SH coefficients should be zero");

  auto legacy_beta_options = options;
  legacy_beta_options.pca_beta_ratio_only = false;
  rmgs::CascadedInitializer legacy_beta_initializer(legacy_beta_options);
  const auto legacy_beta_gaussians = legacy_beta_initializer.InitializeSegment(
      7, points, views, priors, fitter, &ffm);
  CheckNear(
      legacy_beta_gaussians[1].log_scale[0],
      -2.0 + std::log(4.0 / 3.0),
      1e-12,
      "legacy one-plus-ratio PCA factor remains available for ablation");

  auto ratio_only_options = options;
  ratio_only_options.pca_beta_min = 0.1;
  rmgs::CascadedInitializer ratio_only_initializer(ratio_only_options);
  const auto ratio_only_gaussians = ratio_only_initializer.InitializeSegment(
      7, points, views, priors, fitter, &ffm);
  CheckNear(
      ratio_only_gaussians[1].log_scale[0],
      -2.0 + std::log(1.0 / 3.0),
      1e-12,
      "ratio-only dynamic PCA factor");

  Check(gaussians[2].branch == rmgs::InitBranch::kHeuristic,
        "invalid model and geometry should use heuristic initialization");
  CheckNear(gaussians[2].log_scale[0], std::log(0.03), 1e-12,
            "heuristic depth-to-focal scale");

  const auto filtered = initializer.InitializeSegment(
      7, points, views, priors, fitter, &ffm, {points[0].position_world});
  Check(filtered.size() == 2, "spatial proximity filter should reject revisited duplicates");
}

void TestDenseFfmProvider() {
  constexpr int width = 4;
  constexpr int height = 2;
  constexpr int sh_dimensions = 3;
  constexpr int stride = 8 + sh_dimensions;
  std::vector<float> values(2 * width * height * stride, 0.f);
  for (int view = 0; view < 2; ++view) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        float* record = values.data() +
            ((view * height * width + y * width + x) * stride);
        record[0] = 0.8f;
        record[1] = static_cast<float>(1 + x + 2 * y);
        record[2] = 2.f;
        record[3] = 0.f;
        record[4] = 1.f;
        record[5] = 0.f;
        record[6] = 0.f;
        record[7] = 0.f;
        record[8] = 10.f;
        record[9] = 20.f;
        record[10] = 30.f;
      }
    }
  }

  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "rmgs_dense_ffm_test.bin";
  {
    std::ofstream stream(path, std::ios::binary);
    const char magic[8] = {'G', '3', 'F', 'F', 'M', '0', '1', '\0'};
    const std::uint32_t version = 1;
    const std::uint32_t views = 2;
    const std::uint32_t map_width = width;
    const std::uint32_t map_height = height;
    const std::uint32_t dimensions = sh_dimensions;
    stream.write(magic, sizeof(magic));
    stream.write(reinterpret_cast<const char*>(&version), sizeof(version));
    stream.write(reinterpret_cast<const char*>(&views), sizeof(views));
    stream.write(reinterpret_cast<const char*>(&map_width), sizeof(map_width));
    stream.write(reinterpret_cast<const char*>(&map_height), sizeof(map_height));
    stream.write(reinterpret_cast<const char*>(&dimensions), sizeof(dimensions));
    stream.write(
        reinterpret_cast<const char*>(values.data()),
        static_cast<std::streamsize>(values.size() * sizeof(float)));
  }

  std::vector<rmgs::CameraModel> views(2);
  views[0].view_id = 10;
  views[1].view_id = 20;
  for (auto& view : views) {
    view.width = 2 * width;
    view.height = 2 * height;
  }
  views[1].pose_world_camera.linear() =
      Eigen::AngleAxisd(M_PI_2, Eigen::Vector3d::UnitZ()).toRotationMatrix();

  rmgs::DenseFfmProviderOptions options;
  options.minimum_opacity = 0.1;
  options.border_pixels = 0;
  options.expected_sh_rest_dimensions = sh_dimensions;
  std::string error;
  auto provider = rmgs::DenseFfmAttributeProvider::Load(path, views, options, &error);
  Check(provider != nullptr, "dense FFM map should load: " + error);

  Check(
      !provider->Query(20, Eigen::Vector2d(0.5, 0.5)).has_value(),
      "dense FFM query should reject the padded region outside the centered model crop");
  const auto cell_a = provider->RasterCell(20, Eigen::Vector2d(3.1, 1.5));
  const auto cell_b = provider->RasterCell(20, Eigen::Vector2d(3.9, 1.5));
  Check(cell_a && cell_b && *cell_a == *cell_b,
        "source pixels sharing one FFM raster cell should collide");
  const auto attributes = provider->Query(20, Eigen::Vector2d(3.5, 1.5));
  Check(attributes.has_value(), "dense FFM bilinear query should be valid");
  CheckNear(attributes->anisotropy.x(), 3.5, 1e-6, "bilinear scale interpolation");
  CheckNear(attributes->anisotropy.z(), 0.0, 1e-12,
            "zero model scale should be preserved for initializer flooring");
  CheckNear(attributes->opacity, 0.8, 1e-6, "bilinear opacity interpolation");
  CheckNear(attributes->sh_rest[1], 20.0, 1e-6, "bilinear SH interpolation");
  const Eigen::Matrix3d world_rotation =
      views[1].pose_world_camera.linear() *
      attributes->rotation_camera.toRotationMatrix();
  CheckNear(
      (world_rotation - Eigen::Matrix3d::Identity()).norm(),
      0.0,
      1e-9,
      "canonical G3Splat rotation should be converted to the query camera frame");

  auto truncated_options = options;
  truncated_options.expected_sh_rest_dimensions = 1;
  std::string truncated_error;
  auto truncated_provider = rmgs::DenseFfmAttributeProvider::Load(
      path, views, truncated_options, &truncated_error);
  Check(truncated_provider != nullptr,
        "dense FFM map should truncate SH coefficients: " + truncated_error);
  Check(truncated_provider->sh_rest_dimensions() == 1,
        "truncated dense FFM provider should expose the requested SH dimension");
  const auto truncated_attributes =
      truncated_provider->Query(20, Eigen::Vector2d(3.5, 1.5));
  Check(truncated_attributes && truncated_attributes->sh_rest.size() == 1,
        "truncated dense FFM query should contain one SH coefficient");
  CheckNear(truncated_attributes->sh_rest[0], 10.0, 1e-6,
            "truncated dense FFM query should preserve low-order SH coefficients");

  auto oversized_options = options;
  oversized_options.expected_sh_rest_dimensions = sh_dimensions + 1;
  std::string oversized_error;
  Check(!rmgs::DenseFfmAttributeProvider::Load(
             path, views, oversized_options, &oversized_error),
        "dense FFM map should reject unavailable SH coefficients");
  std::filesystem::remove(path);
}

void TestCanonicalSurfaceAssociation() {
  rmgs::VoxelPcaOptions pca_options;
  pca_options.voxel_size = 1.0;
  rmgs::VoxelPcaFitter fitter(pca_options);

  rmgs::VoxelPcaPrior prior;
  prior.reliable = true;
  prior.type = rmgs::GeometryType::kPlane;
  prior.mean = Eigen::Vector3d(0.0, 0.0, 0.5);
  prior.rotation = Eigen::Matrix3d::Identity();
  // PCA convention: column 0 is the plane normal.
  prior.rotation.col(0) = Eigen::Vector3d::UnitZ();
  prior.rotation.col(1) = Eigen::Vector3d::UnitX();
  prior.rotation.col(2) = Eigen::Vector3d::UnitY();

  std::unordered_map<rmgs::VoxelKey, rmgs::VoxelPcaPrior, rmgs::VoxelKeyHash> priors;
  priors.emplace(fitter.KeyOf(Eigen::Vector3d(0.03, 0.0, 0.51)), prior);

  rmgs::CanonicalSurfaceOptions options;
  options.enabled = true;
  options.spatial_cell_size_m = 0.08;
  options.maximum_euclidean_distance_m = 0.06;
  options.maximum_normal_distance_m = 0.025;
  options.minimum_normal_cosine = 0.95;
  options.minimum_segment_gap = 3;
  rmgs::CanonicalSurfaceManager manager(options);

  rmgs::CanonicalSurfaceRecord record;
  record.gaussian_index = 7;
  record.segment_id = 0;
  record.mean = Eigen::Vector3d(0.0, 0.0, 0.5);
  record.plane = Eigen::Vector4d(0.0, 0.0, 1.0, -0.5);
  manager.Rebuild({record});

  rmgs::InitPoint matched;
  matched.position_world = Eigen::Vector3d(0.03, 0.0, 0.51);
  matched.color = Eigen::Vector3d(100.0, 120.0, 140.0);
  auto result = manager.Associate(10, {matched}, priors, fitter);
  Check(result.stats.associated_points == 1, "canonical revisit point should associate");
  Check(result.novel_points.empty(), "canonical revisit point should not spawn a duplicate");
  Check(result.fusion_observations.size() == 1 &&
            result.fusion_observations[0].gaussian_index == 7,
        "canonical association should target the existing Gaussian");

  // A nearby segment must not be fused: this protects local surface density.
  result = manager.Associate(2, {matched}, priors, fitter);
  Check(result.stats.associated_points == 0 && result.novel_points.size() == 1,
        "canonical association must honor the minimum segment gap");

  rmgs::InitPoint off_plane = matched;
  off_plane.position_world.z() = 0.54;
  priors.clear();
  priors.emplace(fitter.KeyOf(off_plane.position_world), prior);
  result = manager.Associate(10, {off_plane}, priors, fitter);
  Check(result.stats.associated_points == 0 && result.novel_points.size() == 1,
        "point beyond the plane-normal gate must stay novel");
}

void TestDenseFfmIntegrationFile(const std::filesystem::path& path) {
  std::vector<rmgs::CameraModel> views(2);
  for (int view_index = 0; view_index < 2; ++view_index) {
    views[view_index].view_id = view_index;
    views[view_index].width = 640;
    views[view_index].height = 512;
  }

  rmgs::DenseFfmProviderOptions options;
  options.minimum_opacity = 0.0;
  options.border_pixels = 0;
  options.expected_sh_rest_dimensions = 45;
  std::string error;
  auto provider = rmgs::DenseFfmAttributeProvider::Load(path, views, options, &error);
  Check(provider != nullptr, "real dense FFM map should load: " + error);
  const int model_extent = std::min(provider->width(), provider->height());
  Check(model_extent == 256, "real dense FFM model crop should be 256 pixels");
  const int model_left = (provider->width() - model_extent) / 2;
  const int model_top = (provider->height() - model_extent) / 2;

  std::size_t samples = 0;
  double opacity_sum = 0.0;
  double minimum_scale = std::numeric_limits<double>::infinity();
  double maximum_scale = 0.0;
  for (int view_id = 0; view_id < 2; ++view_id) {
    for (int map_y = model_top + 8; map_y < model_top + model_extent - 8; map_y += 16) {
      for (int map_x = model_left + 8; map_x < model_left + model_extent - 8; map_x += 16) {
        const double source_x =
            (map_x + 0.5) * views[view_id].width / provider->width() - 0.5;
        const double source_y =
            (map_y + 0.5) * views[view_id].height / provider->height() - 0.5;
        const auto attributes = provider->Query(
            view_id, Eigen::Vector2d(source_x, source_y));
        Check(attributes.has_value(), "real dense FFM grid sample should be valid");
        Check(attributes->sh_rest.size() == 45,
              "real dense FFM should provide degree-3 SH remainder");
        opacity_sum += attributes->opacity;
        minimum_scale = std::min(minimum_scale, attributes->anisotropy.minCoeff());
        maximum_scale = std::max(maximum_scale, attributes->anisotropy.maxCoeff());
        ++samples;
      }
    }
  }
  Check(samples > 0, "real dense FFM sample count");
  std::cout << "G3Splat integration samples=" << samples
            << " mean_opacity=" << opacity_sum / samples
            << " scale_range=[" << minimum_scale << ", " << maximum_scale << "]"
            << std::endl;
}

}  // namespace

int main() {
  try {
    TestVoxelPcaEquation();
    TestWorldPointCovariance();
    TestMultiscalePcaPrefersFineReliablePrior();
    TestDeterministicTestSplit();
    TestLoopframeSegmentation();
    TestCascadedInitialization();
    TestCanonicalSurfaceAssociation();
    TestDenseFfmProvider();
    if (const char* integration_path = std::getenv("RMGS_FFM_INTEGRATION_FILE")) {
      TestDenseFfmIntegrationFile(integration_path);
    }
  } catch (const std::exception& error) {
    std::cerr << "RMGS core test failed: " << error.what() << std::endl;
    return 1;
  }
  std::cout << "RMGS core tests passed" << std::endl;
  return 0;
}
