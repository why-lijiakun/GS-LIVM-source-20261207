#include "gs/camera.cuh"
#include "gs/gaussian.cuh"

#include <torch/torch.h>

#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void Check(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

rmgs::GaussianTensorBatch MakeBatch(const std::vector<std::int64_t>& segment_ids) {
  const std::int64_t count = static_cast<std::int64_t>(segment_ids.size());
  const auto float_options = torch::TensorOptions().dtype(torch::kFloat32);

  rmgs::GaussianTensorBatch batch;
  batch.xyz = torch::arange(count, float_options).unsqueeze(1).repeat({1, 3}) * 0.01f;
  batch.rgb = torch::full({count, 3}, 128.f, float_options);
  batch.log_scaling = torch::full({count, 3}, -3.f, float_options);
  batch.rotation = torch::zeros({count, 4}, float_options);
  batch.rotation.select(1, 0).fill_(1.f);
  batch.opacity = torch::full({count, 1}, 0.5f, float_options);
  batch.sh_rest = torch::zeros({count, 15, 3}, float_options);
  batch.segment_ids = torch::tensor(
      segment_ids, torch::TensorOptions().dtype(torch::kInt64));
  return batch;
}

gs::param::OptimizationParameters MakeParameters() {
  gs::param::OptimizationParameters parameters{};
  parameters.position_lr_init = 5e-4f;
  parameters.feature_lr = 1e-3f;
  parameters.scaling_lr = 2.5e-3f;
  parameters.rotation_lr = 2.5e-3f;
  parameters.opacity_lr = 2.5e-2f;
  parameters.percent_dense = 0.01f;
  return parameters;
}

void TestProjectionUsesPrincipalPoint() {
  constexpr int width = 640;
  constexpr int height = 512;
  constexpr float principal_x = 320.3404f;
  constexpr float principal_y = 259.1696f;
  const auto projection = getProjectionMatrix(
      0.01f,
      100.f,
      431.71205f,
      431.70855f,
      principal_x,
      principal_y,
      width,
      height)
                              .contiguous()
                              .view({-1});

  // CUDA's transformPoint4x4 consumes the transposed Eigen matrix layout.
  const float projected_w = projection[11].item<float>();
  const float ndc_x = projection[8].item<float>() / projected_w;
  const float ndc_y = projection[9].item<float>() / projected_w;
  const float pixel_x = ((ndc_x + 1.f) * width - 1.f) * 0.5f;
  const float pixel_y = ((ndc_y + 1.f) * height - 1.f) * 0.5f;
  Check(std::abs(pixel_x - principal_x) < 1e-4f, "projection ignored principal x");
  Check(std::abs(pixel_y - principal_y) < 1e-4f, "projection ignored principal y");
}

void TestCameraWorldTransform() {
  const auto image = torch::zeros(
      {3, 8, 8}, torch::TensorOptions().dtype(torch::kUInt8));
  Camera camera(
      0,
      Eigen::Matrix3f::Identity(),
      Eigen::Vector3f::Zero(),
      4.f,
      4.f,
      4.f,
      4.f,
      static_cast<float>(M_PI / 2.0),
      static_cast<float>(M_PI / 2.0),
      image,
      "test",
      0);
  Eigen::Isometry3f correction = Eigen::Isometry3f::Identity();
  correction.linear() =
      Eigen::AngleAxisf(0.2f, Eigen::Vector3f::UnitY()).toRotationMatrix();
  correction.translation() = Eigen::Vector3f(1.f, 2.f, 3.f);
  camera.ApplyWorldTransform(correction);
  const auto pose = camera.Get_pose_world_camera();
  Check(
      pose.matrix().isApprox(correction.matrix(), 1e-6f),
      "camera did not apply the pose-graph world transform");
  Check(
      camera.Get_world_view_transform().defined() &&
          camera.Get_full_proj_transform().defined() &&
          camera.Get_camera_center().defined(),
      "camera transform did not refresh renderer tensors");
}

void TestPruneWithLaggingSparseState() {
  Check(torch::cuda::is_available(), "CUDA is required for the Gaussian state test");

  const auto parameters = MakeParameters();
  GaussianModel model(3);
  model.Create_from_rmgs(
      parameters, MakeBatch({0, 0, 0, 0, 1, 1, 1, 1}), 1.f);
  model.RmgsSparseTrainingSetup(parameters, 1);

  int iteration = 0;
  model.addRmgsPrimitives(
      parameters, MakeBatch({2, 2, 2, 2}), iteration, 1.f);
  Check(model.Get_xyz().size(0) == 12, "test setup should append four Gaussians");

  // Deliberately prune before an optimizer step has extended the sparse moments.
  ::setenv("RMGS_FORCE_CPU_PRUNE_STAGING", "1", 1);
  const int removed = model.PruneToMaximumCount(8, 1);
  ::unsetenv("RMGS_FORCE_CPU_PRUNE_STAGING");
  torch::cuda::synchronize();
  Check(removed == 4, "capacity prune should remove the four old-segment Gaussians");
  Check(model.Get_xyz().size(0) == 8, "capacity prune should retain eight Gaussians");
  Check(
      model.Get_segment_ids().min().item<std::int64_t>() >= 1,
      "capacity prune should preserve recent segments when old candidates suffice");

  auto xyz = model.Get_xyz();
  xyz.mutable_grad() = torch::ones_like(xyz);
  const auto visibility = torch::ones(
      {model.Get_xyz().size(0)},
      torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA));
  model.RmgsSparseStep(visibility, 1);
  torch::cuda::synchronize();
}

void TestSparseLidarPlaneLossAndPruneRemap() {
  Check(torch::cuda::is_available(), "CUDA is required for the LiDAR plane test");
  const auto parameters = MakeParameters();
  auto batch = MakeBatch({0, 1, 1, 2});
  batch.plane_equation = torch::tensor(
      {{1.f, 0.f, 0.f, 0.f},
       {1.f, 0.f, 0.f, 0.f},
       {1.f, 0.f, 0.f, 0.f},
       {1.f, 0.f, 0.f, 0.f}},
      torch::TensorOptions().dtype(torch::kFloat32));
  batch.plane_normal_sigma = torch::full(
      {4}, 0.02f, torch::TensorOptions().dtype(torch::kFloat32));
  batch.plane_valid = torch::tensor(
      {true, true, true, true}, torch::TensorOptions().dtype(torch::kBool));

  GaussianModel model(3);
  model.Create_from_rmgs(parameters, batch, 1.f);
  Check(model.Get_lidar_plane_count() == 4, "plane priors were not imported sparsely");

  const auto visibility = torch::tensor(
      {true, true, false, true},
      torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA));
  int64_t supervised = 0;
  float mean_abs = 0.f;
  auto loss = model.RmgsLidarPlaneLoss(visibility, 1, 0.01f, &supervised, &mean_abs);
  Check(loss.defined(), "LiDAR plane loss should be defined for visible plane rows");
  Check(supervised == 2, "LiDAR plane loss selected the wrong visible/trainable rows");
  Check(std::abs(mean_abs - 0.02f) < 1e-5f, "LiDAR plane mean distance is incorrect");
  Check(std::abs(loss.item<float>() - 0.015f) < 1e-5f, "LiDAR plane Huber loss is incorrect");

  // Remove the only segment-0 row. Sparse plane indices must remap from
  // [0,1,2,3] to [0,1,2] without allocating a dense old->new table.
  const int removed = model.PruneToMaximumCount(3, 1);
  Check(removed == 1, "plane prune-remap test removed the wrong number of rows");
  Check(model.Get_lidar_plane_count() == 3, "plane sparse state did not follow pruning");
  const auto visibility_after = torch::ones(
      {3}, torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA));
  supervised = 0;
  mean_abs = 0.f;
  loss = model.RmgsLidarPlaneLoss(visibility_after, 1, 0.01f, &supervised, &mean_abs);
  Check(loss.defined() && supervised == 3, "remapped plane state cannot supervise retained rows");
}

void TestLidarPlaneCovarianceLossMovesNormalScale() {
  Check(torch::cuda::is_available(), "CUDA is required for the plane covariance test");
  const auto parameters = MakeParameters();
  auto batch = MakeBatch({1});
  batch.log_scaling = torch::log(torch::tensor(
      {{0.05f, 0.10f, 0.10f}}, torch::TensorOptions().dtype(torch::kFloat32)));
  batch.plane_equation = torch::tensor(
      {{1.f, 0.f, 0.f, 0.f}}, torch::TensorOptions().dtype(torch::kFloat32));
  batch.plane_normal_sigma = torch::tensor(
      {0.02f}, torch::TensorOptions().dtype(torch::kFloat32));
  batch.plane_valid = torch::tensor(
      {true}, torch::TensorOptions().dtype(torch::kBool));

  GaussianModel model(3);
  model.Create_from_rmgs(parameters, batch, 1.f);
  model.RmgsSparseTrainingSetup(parameters, 1);
  const auto visibility = torch::ones(
      {1}, torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA));
  const auto before = model.Get_scaling().detach().cpu();
  int64_t supervised = 0;
  float mean_abs_sigma_error = 0.f;
  auto loss = model.RmgsLidarPlaneCovarianceLoss(
      visibility, 1, 0.005f, &supervised, &mean_abs_sigma_error);
  Check(loss.defined() && supervised == 1,
        "plane covariance loss did not select its Gaussian");
  Check(std::abs(mean_abs_sigma_error - 0.03f) < 1e-5f,
        "plane covariance loss measured the wrong normal thickness error");
  loss.backward();
  const auto updated = model.RmgsSparseStep(visibility, 1);
  torch::cuda::synchronize();
  Check(updated == 1, "plane covariance gradient did not reach sparse optimizer");
  const auto after = model.Get_scaling().detach().cpu();
  Check(after[0][0].item<float>() < before[0][0].item<float>(),
        "plane covariance loss failed to reduce excessive normal scale");
  Check(std::abs(after[0][1].item<float>() - before[0][1].item<float>()) < 1e-6f &&
            std::abs(after[0][2].item<float>() - before[0][2].item<float>()) < 1e-6f,
        "plane covariance loss unexpectedly changed tangent scales");
}

void TestVisibilityBaUpdatesHistoricalGradientRows() {
  Check(torch::cuda::is_available(), "CUDA is required for the visibility BA test");
  const auto parameters = MakeParameters();
  GaussianModel model(3);
  model.Create_from_rmgs(parameters, MakeBatch({0, 0, 10, 10}), 1.f);

  // Global visibility BA deliberately uses minimum segment 0 so old rows keep
  // sparse Adam moments and can be revisited by historical cameras.
  model.RmgsSparseTrainingSetup(parameters, 0);
  const auto before = model.Get_xyz().detach().clone();

  auto xyz = model.Get_xyz();
  auto gradient = torch::zeros_like(xyz);
  gradient[0].fill_(1.f);   // historical + visible + responsible
  gradient[2].fill_(1.f);   // responsible but not visible
  gradient[3].fill_(1.f);   // recent + visible + responsible
  xyz.mutable_grad() = gradient;
  const auto visibility = torch::tensor(
      {true, true, false, true},
      torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA));

  const int64_t updated = model.RmgsSparseStep(visibility, 0, 0.f);
  torch::cuda::synchronize();
  const auto after = model.Get_xyz().detach();

  Check(updated == 2, "visibility BA should update exactly the two visible gradient rows");
  Check(
      !torch::allclose(after[0], before[0]),
      "visibility BA did not reopen the historical Gaussian");
  Check(
      torch::allclose(after[1], before[1]),
      "zero-gradient visible Gaussian should not move");
  Check(
      torch::allclose(after[2], before[2]),
      "invisible Gaussian should not move even with a synthetic gradient");
  Check(
      !torch::allclose(after[3], before[3]),
      "recent visible gradient row did not update");
}

void TestCapacityPrunePreservesHistoricalCoverage() {
  Check(torch::cuda::is_available(), "CUDA is required for the Gaussian state test");
  const auto parameters = MakeParameters();
  GaussianModel model(3);
  model.Create_from_rmgs(
      parameters,
      MakeBatch({0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2}),
      1.f);

  const int removed = model.PruneToMaximumCount(8, 3, 2, true);
  torch::cuda::synchronize();
  Check(removed == 4, "balanced capacity prune removed the wrong number of Gaussians");
  const auto segment_ids = model.Get_segment_ids();
  for (int segment_id = 0; segment_id < 3; ++segment_id) {
    const auto retained = (segment_ids == segment_id).sum().item<std::int64_t>();
    Check(
        retained >= 2,
        "balanced capacity prune erased a historical segment below its quota");
  }
}

void TestCanonicalAppearanceFusionKeepsGeometry() {
  Check(torch::cuda::is_available(), "CUDA is required for canonical fusion test");
  const auto parameters = MakeParameters();
  auto batch = MakeBatch({0, 5});
  batch.plane_equation = torch::tensor(
      {{0.f, 0.f, 1.f, 0.f}, {0.f, 0.f, 0.f, 0.f}},
      torch::TensorOptions().dtype(torch::kFloat32));
  batch.plane_normal_sigma = torch::tensor(
      {0.01f, 0.f}, torch::TensorOptions().dtype(torch::kFloat32));
  batch.plane_valid = torch::tensor(
      {true, false}, torch::TensorOptions().dtype(torch::kBool));

  GaussianModel model(3);
  model.Create_from_rmgs(parameters, batch, 1.f);
  model.RmgsSparseTrainingSetup(parameters, 0);
  const auto xyz_before = model.Get_xyz().detach().clone();
  const auto segment_before = model.Get_segment_ids().detach().clone();
  const auto features_before = model.Get_features().detach().clone();

  const auto records = model.ExportRmgsCanonicalPlaneRecords();
  Check(records.size() == 1, "canonical export should include only LiDAR-backed rows");
  Check(records[0].gaussian_index == 0 && records[0].segment_id == 0,
        "canonical export lost row or segment ownership");

  rmgs::CanonicalFusionObservation observation;
  observation.gaussian_index = 0;
  observation.color = Eigen::Vector3d(255.0, 0.0, 0.0);
  observation.confidence = 1.0;
  const int64_t fused = model.FuseRmgsCanonicalAppearance({observation}, 0.5f);
  torch::cuda::synchronize();
  Check(fused == 1, "canonical appearance fusion did not update its target row");

  const auto features_after = model.Get_features().detach();
  Check(!torch::allclose(features_after[0][0], features_before[0][0]),
        "canonical appearance fusion did not modify DC appearance");
  Check(torch::allclose(features_after[1], features_before[1]),
        "canonical appearance fusion modified an unrelated Gaussian");
  Check(torch::allclose(model.Get_xyz().detach(), xyz_before),
        "canonical appearance fusion must not move metric geometry");
  Check(torch::equal(model.Get_segment_ids().detach(), segment_before),
        "canonical appearance fusion must not change segment ownership");
}

void TestSegmentRigidTransform() {
  Check(torch::cuda::is_available(), "CUDA is required for the segment transform test");
  const auto parameters = MakeParameters();
  auto batch = MakeBatch({0, 1});
  batch.plane_equation = torch::tensor(
      {{1.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}},
      torch::TensorOptions().dtype(torch::kFloat32));
  batch.plane_normal_sigma = torch::tensor(
      {0.02f, 0.0f}, torch::TensorOptions().dtype(torch::kFloat32));
  batch.plane_valid = torch::tensor(
      {true, false}, torch::TensorOptions().dtype(torch::kBool));
  GaussianModel model(3);
  model.Create_from_rmgs(parameters, batch, 1.f);
  const auto before = model.Get_xyz().detach().clone();
  const auto plane_visibility = torch::ones(
      {2}, torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA));
  int64_t plane_supervised = 0;
  float plane_mean_abs = 0.f;
  auto plane_loss = model.RmgsLidarPlaneLoss(
      plane_visibility, 0, 0.01f, &plane_supervised, &plane_mean_abs);
  Check(plane_loss.defined() && plane_supervised == 1,
        "segment transform test did not import its plane prior");
  Check(std::abs(plane_mean_abs) < 1e-6f,
        "segment transform test plane prior is inconsistent before correction");

  rmgs::PoseVector transforms(2, Eigen::Isometry3d::Identity());
  transforms[0].linear() =
      Eigen::AngleAxisd(M_PI / 2.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  transforms[0].translation() = Eigen::Vector3d(1.0, 2.0, 3.0);
  model.ApplyRmgsSegmentTransforms(transforms, 1);
  torch::cuda::synchronize();

  plane_supervised = 0;
  plane_mean_abs = 0.f;
  plane_loss = model.RmgsLidarPlaneLoss(
      plane_visibility, 0, 0.01f, &plane_supervised, &plane_mean_abs);
  Check(plane_loss.defined() && plane_supervised == 1,
        "segment transform lost its sparse plane prior");
  Check(std::abs(plane_mean_abs) < 1e-5f,
        "segment transform did not move LiDAR plane with its Gaussian");

  const auto after = model.Get_xyz().detach().cpu();
  Check(
      torch::allclose(
          after[0],
          torch::tensor({1.f, 2.f, 3.f}),
          1e-5,
          1e-5),
      "segment transform did not update the selected mean");
  Check(
      torch::allclose(after[1], before[1].cpu(), 1e-5, 1e-5),
      "segment transform modified an unrelated segment");

  const auto rotations = model.Get_rotation().detach().cpu();
  const float expected = std::sqrt(0.5f);
  Check(
      std::abs(rotations[0][0].item<float>() - expected) < 1e-5f,
      "segment transform produced an incorrect quaternion scalar");
  Check(
      std::abs(rotations[0][3].item<float>() - expected) < 1e-5f,
      "segment transform produced an incorrect quaternion z component");
  Check(
      std::abs(rotations[1][0].item<float>() - 1.f) < 1e-5f,
      "segment transform modified an unrelated rotation");

  const auto exported = model.ExportRmgsLoopGaussians(0.1f, 1);
  Check(exported.size() == 2, "loop snapshot lost valid Gaussians");
  Check(
      exported[0].segment_id == 0 && exported[1].segment_id == 1,
      "loop snapshot lost segment ownership");
  Check(exported[0].covariance.allFinite(), "loop snapshot covariance is invalid");
}

}  // namespace

int main() {
  try {
    TestProjectionUsesPrincipalPoint();
    TestCameraWorldTransform();
    TestPruneWithLaggingSparseState();
    TestSparseLidarPlaneLossAndPruneRemap();
    TestLidarPlaneCovarianceLossMovesNormalScale();
    TestVisibilityBaUpdatesHistoricalGradientRows();
    TestCapacityPrunePreservesHistoricalCoverage();
    TestCanonicalAppearanceFusionKeepsGeometry();
    TestSegmentRigidTransform();
    std::cout << "RMGS Gaussian tests passed" << std::endl;
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "RMGS Gaussian test failure: " << error.what() << std::endl;
    return 1;
  }
}
