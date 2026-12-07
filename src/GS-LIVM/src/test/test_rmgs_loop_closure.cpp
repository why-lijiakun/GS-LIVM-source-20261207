#include "rmgs/gaussian_loop_closure.hpp"

#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {

void Expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

double RotationError(
    const Eigen::Matrix3d& lhs,
    const Eigen::Matrix3d& rhs) {
  return Eigen::AngleAxisd(lhs.transpose() * rhs).angle();
}

rmgs::LoopGaussian MakeGaussian(
    const Eigen::Vector3d& mean,
    const Eigen::Vector3d& normal,
    int segment_id,
    double opacity = 1.0) {
  rmgs::LoopGaussian gaussian;
  gaussian.mean = mean;
  gaussian.segment_id = segment_id;
  gaussian.opacity = opacity;
  const Eigen::Quaterniond orientation =
      Eigen::Quaterniond::FromTwoVectors(Eigen::Vector3d::UnitZ(), normal.normalized());
  gaussian.covariance = orientation.toRotationMatrix() *
      Eigen::Vector3d(0.04, 0.02, 0.0004).asDiagonal() *
      orientation.toRotationMatrix().transpose();
  return gaussian;
}

void TestFrustumTargetSelection() {
  rmgs::LoopCamera camera;
  camera.fx = 100.0;
  camera.fy = 100.0;
  camera.cx = 50.0;
  camera.cy = 40.0;
  camera.width = 100;
  camera.height = 80;
  rmgs::LoopGaussianVector map;
  map.push_back(MakeGaussian({0.0, 0.0, 5.0}, Eigen::Vector3d::UnitZ(), 0));
  map.push_back(MakeGaussian({10.0, 0.0, 5.0}, Eigen::Vector3d::UnitZ(), 0));
  map.push_back(MakeGaussian({0.1, 0.0, 5.0}, Eigen::Vector3d::UnitZ(), 1));
  map.push_back(MakeGaussian({0.2, 0.0, 5.0}, Eigen::Vector3d::UnitZ(), 2));
  map.push_back(MakeGaussian({0.0, 0.0, 5.0}, Eigen::Vector3d::UnitZ(), 7));
  map.push_back(MakeGaussian({0.0, 0.0, 50.0}, Eigen::Vector3d::UnitZ(), 1));

  rmgs::LoopTargetOptions options;
  options.maximum_camera_distance = 20.0;
  const auto selected =
      rmgs::SelectLoopTargetGaussians(map, {camera}, 7, 0, 1, options);
  Expect(selected.size() == 2,
         "historical target selection did not apply frustum and segment filters");
  Expect(selected[0].segment_id == 0 && selected[1].segment_id == 1,
         "historical target included a source or out-of-neighborhood segment");
}

void TestGaussianGicp() {
  std::mt19937 generator(17);
  std::uniform_real_distribution<double> xy(-2.0, 2.0);
  std::uniform_real_distribution<double> z(0.2, 2.0);
  rmgs::LoopGaussianVector target;
  for (int index = 0; index < 350; ++index) {
    Eigen::Vector3d point;
    Eigen::Vector3d normal;
    if (index % 3 == 0) {
      point = {xy(generator), xy(generator), 0.15 * std::sin(xy(generator))};
      normal = Eigen::Vector3d::UnitZ();
    } else if (index % 3 == 1) {
      point = {1.7, xy(generator), z(generator)};
      normal = Eigen::Vector3d::UnitX();
    } else {
      point = {xy(generator), -1.6, z(generator)};
      normal = Eigen::Vector3d::UnitY();
    }
    target.push_back(MakeGaussian(point, normal, 0));
  }

  Eigen::Isometry3d expected = Eigen::Isometry3d::Identity();
  expected.linear() = (
      Eigen::AngleAxisd(0.045, Eigen::Vector3d::UnitZ()) *
      Eigen::AngleAxisd(-0.025, Eigen::Vector3d::UnitY()))
                          .toRotationMatrix();
  expected.translation() = Eigen::Vector3d(0.16, -0.11, 0.07);
  rmgs::LoopGaussianVector source;
  source.reserve(target.size());
  for (const auto& target_gaussian : target) {
    auto source_gaussian = target_gaussian;
    source_gaussian.mean = expected.inverse() * target_gaussian.mean;
    source_gaussian.covariance = expected.linear().transpose() *
        target_gaussian.covariance * expected.linear();
    source_gaussian.segment_id = 4;
    source.push_back(std::move(source_gaussian));
  }

  rmgs::GaussianGicpOptions options;
  options.voxel_size = 0.0;
  options.maximum_correspondence_distance = 0.6;
  options.maximum_accepted_rmse = 0.04;
  options.minimum_inlier_ratio = 0.9;
  options.minimum_correspondences = 100;
  options.maximum_source_points = 1000;
  options.maximum_target_points = 1000;
  const auto result = rmgs::AlignGaussianSets(source, target, options);
  Expect(result.accepted, "Gaussian-GICP rejected a valid synthetic alignment");
  Expect(
      (result.transform_target_source.translation() - expected.translation()).norm() < 0.02,
      "Gaussian-GICP translation recovery is inaccurate");
  Expect(
      RotationError(result.transform_target_source.linear(), expected.linear()) < 0.01,
      "Gaussian-GICP rotation recovery is inaccurate");

  auto strict_mahalanobis_options = options;
  strict_mahalanobis_options.maximum_accepted_mahalanobis_error = 0.0;
  const auto mahalanobis_rejected = rmgs::AlignGaussianSets(
      source, target, strict_mahalanobis_options);
  Expect(
      !mahalanobis_rejected.accepted,
      "Gaussian-GICP ignored the Eq. (16) Mahalanobis acceptance threshold");
}

void TestLoopCandidateRanking() {
  rmgs::PoseVector poses(6, Eigen::Isometry3d::Identity());
  poses[0].translation() = Eigen::Vector3d(0.0, 0.0, 0.0);
  poses[1].translation() = Eigen::Vector3d(0.7, 0.0, 0.0);
  poses[2].translation() = Eigen::Vector3d(2.0, 0.0, 0.0);
  poses[3].translation() = Eigen::Vector3d(4.0, 0.0, 0.0);
  poses[4].translation() = Eigen::Vector3d(5.0, 0.0, 0.0);
  poses[5].translation() = Eigen::Vector3d(0.2, 0.0, 0.0);

  const auto candidates = rmgs::FindLoopCandidates(poses, 5, 3, 1.0, 8);
  Expect(candidates.size() == 2, "loop candidate search lost valid spatial neighbors");
  Expect(candidates[0].node_index == 0, "loop candidates are not distance sorted");
  Expect(candidates[1].node_index == 1, "loop candidate search returned wrong node");
  const auto limited = rmgs::FindLoopCandidates(poses, 5, 3, 1.0, 1);
  Expect(limited.size() == 1 && limited[0].node_index == 0,
         "loop candidate limit did not retain the closest node");
}

void TestBestLoopAlignmentSelection() {
  rmgs::GaussianGicpResult incumbent;
  incumbent.accepted = true;
  incumbent.euclidean_rmse = 0.19;
  incumbent.inlier_ratio = 0.95;
  incumbent.mean_mahalanobis_error = 0.20;
  incumbent.transform_target_source.translation() =
      Eigen::Vector3d(0.6, 0.0, 0.0);

  rmgs::GaussianGicpResult lower_residual = incumbent;
  lower_residual.euclidean_rmse = 0.16;
  lower_residual.inlier_ratio = 0.90;
  Expect(rmgs::IsBetterLoopAlignment(lower_residual, incumbent),
         "lower-RMSE accepted loop was not preferred");

  rmgs::GaussianGicpResult rejected = lower_residual;
  rejected.accepted = false;
  Expect(!rmgs::IsBetterLoopAlignment(rejected, incumbent),
         "rejected loop replaced an accepted loop");

  rmgs::GaussianGicpResult higher_inlier = incumbent;
  higher_inlier.inlier_ratio = 0.97;
  Expect(rmgs::IsBetterLoopAlignment(higher_inlier, incumbent),
         "inlier ratio did not break an equal-RMSE tie");

  rmgs::GaussianGicpResult empty;
  Expect(rmgs::IsBetterLoopAlignment(incumbent, empty),
         "accepted loop did not replace an empty incumbent");
}

void TestInterpolatedPoseGraphGap() {
  rmgs::PoseVector poses(1, Eigen::Isometry3d::Identity());
  rmgs::PoseGraphEdgeVector edges;
  Eigen::Isometry3d target = Eigen::Isometry3d::Identity();
  target.translation() = Eigen::Vector3d(3.0, 6.0, -1.5);
  target.linear() =
      Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()).toRotationMatrix();

  Expect(
      rmgs::AppendInterpolatedPoseGraphGap(
          3, target, 0.05, 0.02, &poses, &edges),
      "pose graph gap interpolation rejected a valid gap");
  Expect(poses.size() == 4, "pose graph gap interpolation created wrong node count");
  Expect(edges.size() == 3, "pose graph gap interpolation created wrong edge count");
  for (int node = 0; node < 3; ++node) {
    Expect(
        edges[node].from == node && edges[node].to == node + 1,
        "pose graph gap interpolation created non-contiguous edge indexes");
  }
  Expect(
      (poses[1].translation() - target.translation() / 3.0).norm() < 1e-12,
      "pose graph gap translation interpolation is inaccurate");
  Expect(
      RotationError(
          poses[1].linear(),
          Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitZ()).toRotationMatrix()) <
          1e-12,
      "pose graph gap rotation interpolation is inaccurate");
  Expect(
      (poses.back().matrix() - target.matrix()).norm() < 1e-12,
      "pose graph gap did not end at the requested pose");

  const std::size_t edge_count = edges.size();
  Expect(
      rmgs::AppendInterpolatedPoseGraphGap(
          3, target, 0.05, 0.02, &poses, &edges),
      "pose graph gap rejected an already-present target node");
  Expect(edges.size() == edge_count, "pose graph gap duplicated existing edges");
  Expect(
      !rmgs::AppendInterpolatedPoseGraphGap(
          2, target, 0.05, 0.02, &poses, &edges),
      "pose graph gap accepted a target behind the current graph");
}

void TestPoseGraphCorrection() {
  rmgs::PoseVector poses(5, Eigen::Isometry3d::Identity());
  poses[1].translation() = Eigen::Vector3d(1.0, 0.0, 0.0);
  poses[2].translation() = Eigen::Vector3d(1.0, 1.0, 0.0);
  poses[3].translation() = Eigen::Vector3d(0.0, 1.0, 0.0);
  poses[4].translation() = Eigen::Vector3d(0.15, 0.20, 0.0);
  poses[4].linear() = Eigen::AngleAxisd(0.08, Eigen::Vector3d::UnitZ()).toRotationMatrix();

  rmgs::PoseGraphEdgeVector edges;
  for (int index = 0; index < 4; ++index) {
    rmgs::PoseGraphEdge edge;
    edge.from = index;
    edge.to = index + 1;
    edge.measurement_from_to = poses[index].inverse() * poses[index + 1];
    edge.translation_stddev = 0.08;
    edge.rotation_stddev_rad = 0.04;
    edges.push_back(edge);
  }
  rmgs::PoseGraphEdge loop;
  loop.from = 0;
  loop.to = 4;
  loop.measurement_from_to = Eigen::Isometry3d::Identity();
  loop.translation_stddev = 0.01;
  loop.rotation_stddev_rad = 0.01;
  loop.loop = true;
  edges.push_back(loop);

  const auto result = rmgs::OptimizeSegmentPoseGraph(poses, edges);
  Expect(result.converged, "pose graph did not converge");
  Expect(result.optimized_poses.size() == poses.size(), "pose graph lost nodes");
  Expect(
      result.optimized_poses.back().translation().norm() < 0.03,
      "pose graph did not satisfy the loop translation");
  Expect(
      RotationError(result.optimized_poses.back().linear(), Eigen::Matrix3d::Identity()) < 0.02,
      "pose graph did not satisfy the loop rotation");
  Expect(result.final_cost < result.initial_cost, "pose graph did not reduce its objective");
}

}  // namespace

int main() {
  try {
    TestFrustumTargetSelection();
    TestGaussianGicp();
    TestLoopCandidateRanking();
    TestBestLoopAlignmentSelection();
    TestInterpolatedPoseGraphGap();
    TestPoseGraphCorrection();
    std::cout << "RMGS loop-closure tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "RMGS loop-closure test failed: " << error.what() << '\n';
    return 1;
  }
}
