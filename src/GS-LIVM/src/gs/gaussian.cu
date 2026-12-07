#include <algorithm>
#include <exception>
#include <cmath>
#include <ranges>
#include <thread>
#include <vector>

#include "gs/debug_utils.cuh"
#include "gs/gaussian.cuh"

namespace {

void ValidateRmgsBatch(const rmgs::GaussianTensorBatch& batch, int sh_degree) {
  const int64_t count = batch.size();
  const int64_t sh_rest_count = (sh_degree + 1) * (sh_degree + 1) - 1;
  TORCH_CHECK(count > 0, "RMGS Gaussian batch must not be empty");
  TORCH_CHECK(batch.xyz.dim() == 2 && batch.xyz.size(1) == 3, "RMGS xyz must have shape [N, 3]");
  TORCH_CHECK(batch.rgb.dim() == 2 && batch.rgb.sizes() == batch.xyz.sizes(), "RMGS rgb must have shape [N, 3]");
  TORCH_CHECK(
      batch.log_scaling.dim() == 2 && batch.log_scaling.sizes() == batch.xyz.sizes(),
      "RMGS log_scaling must have shape [N, 3]");
  TORCH_CHECK(
      batch.rotation.dim() == 2 && batch.rotation.size(0) == count && batch.rotation.size(1) == 4,
      "RMGS rotation must have shape [N, 4]");
  TORCH_CHECK(
      batch.opacity.dim() == 2 && batch.opacity.size(0) == count && batch.opacity.size(1) == 1,
      "RMGS opacity must have shape [N, 1]");
  TORCH_CHECK(
      batch.segment_ids.dim() == 1 && batch.segment_ids.size(0) == count,
      "RMGS segment_ids must have shape [N]");
  TORCH_CHECK(
      batch.sh_rest.dim() == 3 && batch.sh_rest.size(0) == count &&
          batch.sh_rest.size(1) == sh_rest_count && batch.sh_rest.size(2) == 3,
      "RMGS sh_rest has a shape inconsistent with the configured SH degree");
  if (batch.plane_equation.defined() || batch.plane_normal_sigma.defined() ||
      batch.plane_valid.defined()) {
    TORCH_CHECK(
        batch.plane_equation.defined() && batch.plane_normal_sigma.defined() &&
            batch.plane_valid.defined(),
        "RMGS LiDAR plane equation, normal sigma, and validity tensors must be provided together");
    TORCH_CHECK(
        batch.plane_equation.dim() == 2 && batch.plane_equation.size(0) == count &&
            batch.plane_equation.size(1) == 4,
        "RMGS plane_equation must have shape [N, 4]");
    TORCH_CHECK(
        batch.plane_normal_sigma.dim() == 1 &&
            batch.plane_normal_sigma.size(0) == count,
        "RMGS plane_normal_sigma must have shape [N]");
    TORCH_CHECK(
        batch.plane_valid.dim() == 1 && batch.plane_valid.size(0) == count,
        "RMGS plane_valid must have shape [N]");
  }
}

torch::Tensor NormalizeQuaternionWxyz(const torch::Tensor& quaternion) {
  const auto norm = torch::sqrt(torch::sum(quaternion * quaternion, 1, true)).clamp_min(1e-12);
  return quaternion / norm;
}

}  // namespace


GaussianModel::GaussianModel(int sh_degree) : _max_sh_degree(sh_degree) {}

void GaussianModel::decomposeSR(torch::Tensor& covs, torch::Tensor& scale_p, torch::Tensor& quat_p) {
  scale_p = covs.diagonal(0, -2, -1);

  // seems to be useless
  // auto svd_result = torch::linalg_svd(covs);

  // auto rot_p = std::get<0>(svd_result);

  // TORCH_CHECK(rot_p.dim() == 3, "Input rotation_matrix should be of shape (n, 3, 3)");
  // TORCH_CHECK(rot_p.size(1) == 3 && rot_p.size(2) == 3, "Each rotation matrix should be of shape (3, 3)");
  // int n = rot_p.size(0);
  // quat_p = torch::empty({n, 4}, rot_p.options());

  // auto trace = rot_p.select(1, 0).select(1, 0) + rot_p.select(1, 1).select(1, 1) + rot_p.select(1, 2).select(1, 2);

  // auto mask1 = trace > 0.0f;
  // auto s1 = torch::sqrt(trace + 1.0f) * 2.0f;  // s = 4 * qw
  // auto qw1 = 0.25f * s1;
  // auto qx1 = (rot_p.select(1, 2).select(1, 1) - rot_p.select(1, 1).select(1, 2)) / s1;
  // auto qy1 = (rot_p.select(1, 0).select(1, 2) - rot_p.select(1, 2).select(1, 0)) / s1;
  // auto qz1 = (rot_p.select(1, 1).select(1, 0) - rot_p.select(1, 0).select(1, 1)) / s1;

  // auto mask2 = (rot_p.select(1, 0).select(1, 0) > rot_p.select(1, 1).select(1, 1)) &
  //              (rot_p.select(1, 0).select(1, 0) > rot_p.select(1, 2).select(1, 2));
  // auto s2 =
  //     torch::sqrt(
  //         1.0f + rot_p.select(1, 0).select(1, 0) - rot_p.select(1, 1).select(1, 1) - rot_p.select(1, 2).select(1, 2)) *
  //     2.0f;  // s = 4 * qx
  // auto qw2 = (rot_p.select(1, 2).select(1, 1) - rot_p.select(1, 1).select(1, 2)) / s2;
  // auto qx2 = 0.25f * s2;
  // auto qy2 = (rot_p.select(1, 0).select(1, 1) + rot_p.select(1, 1).select(1, 0)) / s2;
  // auto qz2 = (rot_p.select(1, 0).select(1, 2) + rot_p.select(1, 2).select(1, 0)) / s2;

  // auto mask3 = (rot_p.select(1, 1).select(1, 1) > rot_p.select(1, 2).select(1, 2));
  // auto s3 =
  //     torch::sqrt(
  //         1.0f + rot_p.select(1, 1).select(1, 1) - rot_p.select(1, 0).select(1, 0) - rot_p.select(1, 2).select(1, 2)) *
  //     2.0f;  // s = 4 * qy
  // auto qw3 = (rot_p.select(1, 0).select(1, 2) - rot_p.select(1, 2).select(1, 0)) / s3;
  // auto qx3 = (rot_p.select(1, 0).select(1, 1) + rot_p.select(1, 1).select(1, 0)) / s3;
  // auto qy3 = 0.25f * s3;
  // auto qz3 = (rot_p.select(1, 1).select(1, 2) + rot_p.select(1, 2).select(1, 1)) / s3;

  // auto s4 =
  //     torch::sqrt(
  //         1.0f + rot_p.select(1, 2).select(1, 2) - rot_p.select(1, 0).select(1, 0) - rot_p.select(1, 1).select(1, 1)) *
  //     2.0f;  // s = 4 * qz
  // auto qw4 = (rot_p.select(1, 1).select(1, 0) - rot_p.select(1, 0).select(1, 1)) / s4;
  // auto qx4 = (rot_p.select(1, 0).select(1, 2) + rot_p.select(1, 2).select(1, 0)) / s4;
  // auto qy4 = (rot_p.select(1, 1).select(1, 2) + rot_p.select(1, 2).select(1, 1)) / s4;
  // auto qz4 = 0.25f * s4;

  // quat_p.index_put_({mask1, 0}, qx1.masked_select(mask1));
  // quat_p.index_put_({mask1, 1}, qy1.masked_select(mask1));
  // quat_p.index_put_({mask1, 2}, qz1.masked_select(mask1));
  // quat_p.index_put_({mask1, 3}, qw1.masked_select(mask1));

  // quat_p.index_put_({mask2, 0}, qx2.masked_select(mask2));
  // quat_p.index_put_({mask2, 1}, qy2.masked_select(mask2));
  // quat_p.index_put_({mask2, 2}, qz2.masked_select(mask2));
  // quat_p.index_put_({mask2, 3}, qw2.masked_select(mask2));

  // quat_p.index_put_({mask3, 0}, qx3.masked_select(mask3));
  // quat_p.index_put_({mask3, 1}, qy3.masked_select(mask3));
  // quat_p.index_put_({mask3, 2}, qz3.masked_select(mask3));
  // quat_p.index_put_({mask3, 3}, qw3.masked_select(mask3));

  // quat_p.index_put_(
  //     {torch::logical_not(mask1 | mask2 | mask3), 0}, qx4.masked_select(torch::logical_not(mask1 | mask2 | mask3)));
  // quat_p.index_put_(
  //     {torch::logical_not(mask1 | mask2 | mask3), 1}, qy4.masked_select(torch::logical_not(mask1 | mask2 | mask3)));
  // quat_p.index_put_(
  //     {torch::logical_not(mask1 | mask2 | mask3), 2}, qz4.masked_select(torch::logical_not(mask1 | mask2 | mask3)));
  // quat_p.index_put_(
  //     {torch::logical_not(mask1 | mask2 | mask3), 3}, qw4.masked_select(torch::logical_not(mask1 | mask2 | mask3)));
}

torch::Tensor GaussianModel::compute_min_distance(
    const torch::Tensor& points,
    const torch::Tensor& spheres_positions,
    const torch::Tensor& scales) {

  assert(spheres_positions.requires_grad());
  assert(scales.requires_grad());

  auto radius = scales.mean();

  auto m = points.size(0);
  auto n = spheres_positions.size(0);

  auto points_expanded = points.unsqueeze(1).expand({m, n, 3});
  auto spheres_positions_expanded = spheres_positions.unsqueeze(0).expand({m, n, 3});

  auto relative_positions = points_expanded - spheres_positions_expanded;

  auto distances_to_centers = relative_positions.norm(2, 2);

  auto distances_to_surface = distances_to_centers - radius;

  auto distances_to_surface_clamped = torch::max(distances_to_surface, torch::zeros_like(distances_to_surface));

  auto [min_distances, _] = distances_to_surface_clamped.min(1);

  return min_distances.mean();
}

torch::Tensor GaussianModel::calcDeltaSimi(GSLIVM::DeltaSimi& cam, GSLIVM::DeltaSimi& cam_ref) {
  int height = cam.depth.size(1);
  int width = cam.depth.size(2);

  // 创建网格坐标
  auto meshgrid_x = torch::arange(0, width, torch::kFloat32).to(torch::kCUDA, true).repeat({height, 1});
  auto meshgrid_y = torch::arange(0, height, torch::kFloat32).to(torch::kCUDA, true).unsqueeze(1).repeat({1, width});

  // 创建像素坐标
  auto pix_coords = torch::stack({meshgrid_x.flatten(), meshgrid_y.flatten()}, 0);
  auto ones = torch::ones({1, pix_coords.size(1)}, torch::kFloat32).to(torch::kCUDA, true);
  auto hom_pix_coords = torch::cat({pix_coords, ones}, 0).to(torch::kCUDA, true);

  auto inv_K =
      torch::from_blob(const_cast<float*>(cam.inv_K.data()), {3, 3}, torch::TensorOptions().dtype(torch::kFloat32))
          .to(torch::kCUDA, true);

  auto d_uv = hom_pix_coords * cam.depth.flatten();

  auto cam_points = torch::matmul(inv_K, d_uv).to(torch::kCUDA, true);
  cam_points = torch::cat({cam_points, ones}, 0);

  auto cam_pose_R_tensor =
      torch::from_blob(const_cast<float*>(cam.cam_pose_R.data()), {3, 3}, torch::TensorOptions().dtype(torch::kFloat32))
          .to(torch::kCUDA, true);
  auto cam_pose_t_tensor =
      torch::from_blob(const_cast<float*>(cam.cam_pose_t.data()), {3}, torch::TensorOptions().dtype(torch::kFloat32))
          .to(torch::kCUDA, true);

  auto cam_ref_pose_R_tensor =
      torch::from_blob(
          const_cast<float*>(cam_ref.cam_pose_R.data()), {3, 3}, torch::TensorOptions().dtype(torch::kFloat32))
          .to(torch::kCUDA, true);
  auto cam_ref_t_tensor =
      torch::from_blob(
          const_cast<float*>(cam_ref.cam_pose_t.data()), {3}, torch::TensorOptions().dtype(torch::kFloat32))
          .to(torch::kCUDA, true);

  torch::Tensor T = torch::eye(4, torch::kFloat32).to(torch::kCUDA, true);
  T.index_put_({torch::indexing::Slice(0, 3), torch::indexing::Slice(0, 3)}, cam_pose_R_tensor);
  T.index_put_({torch::indexing::Slice(0, 3), 3}, cam_pose_t_tensor);

  torch::Tensor T_ref = torch::eye(4, torch::kFloat32).to(torch::kCUDA, true);
  T_ref.index_put_({torch::indexing::Slice(0, 3), torch::indexing::Slice(0, 3)}, cam_ref_pose_R_tensor);
  T_ref.index_put_({torch::indexing::Slice(0, 3), 3}, cam_ref_t_tensor);

  torch::Tensor T_trans = torch::matmul(T_ref, torch::inverse(T)).to(torch::kCUDA, true);
  auto proj_cam_points = torch::matmul(T_trans, cam_points);

  auto ref_K =
      torch::from_blob(const_cast<float*>(cam_ref.K.data()), {3, 3}, torch::TensorOptions().dtype(torch::kFloat32))
          .to(torch::kCUDA, true);
  auto proj_2d = torch::matmul(ref_K, proj_cam_points.index({torch::indexing::Slice(0, 3)}));
  auto pix_coords_ref = proj_2d.index({torch::indexing::Slice(0, 2)}) / proj_2d.index({2}).unsqueeze(0);

  auto depth_values = proj_cam_points.index({2});

  pix_coords_ref = pix_coords_ref.view({2, height, width}).permute({1, 2, 0});

  // Normalizing pixel coordinates
  pix_coords_ref.index_put_(
      {torch::indexing::Slice(), torch::indexing::Slice(), 0},
      pix_coords_ref.index({torch::indexing::Slice(), torch::indexing::Slice(), 0}) / (width - 1) * 2 - 1);
  pix_coords_ref.index_put_(
      {torch::indexing::Slice(), torch::indexing::Slice(), 1},
      pix_coords_ref.index({torch::indexing::Slice(), torch::indexing::Slice(), 1}) / (height - 1) * 2 - 1);

  // Creating grid for sampling
  auto grid = pix_coords_ref.unsqueeze(0);  // Shape should be [1, height, width, 2]

  // Setting grid_sample options
  auto options = torch::nn::functional::GridSampleFuncOptions()
                     .mode(torch::kBilinear)
                     .padding_mode(torch::kZeros)
                     .align_corners(true);

  // Performing grid sample on depth values
  torch::Tensor output_depth = torch::nn::functional::grid_sample(
      depth_values.view({1, 1, height, width}).to(torch::kCUDA, true), grid.to(torch::kCUDA, true), options);

  // Convert back to 2D depth map
  auto output = output_depth.squeeze(0).squeeze(0);
  return output;
}

bool GaussianModel::calcSimiLoss(GSLIVM::GsForLosses& losses, torch::Tensor& loss, float& lambda) {
  std::vector<int> mask_indexes;
  torch::Tensor points = torch::empty({0, 3}, torch::kFloat32);

  for (const auto& [key, tensor] : losses._losses) {
    if (gs_hash_indexes_.count(key) > 0) {
      auto& curr_index = gs_hash_indexes_[key];
      mask_indexes.reserve(mask_indexes.size() + curr_index.size());
      mask_indexes.insert(mask_indexes.end(), curr_index.begin(), curr_index.end());
      points = torch::cat({points, tensor}, 0);
    }
  }

  if (points.size(0) == 0) {
    return false;
  }

  auto mask_tensor = torch::from_blob(mask_indexes.data(), {static_cast<long>(mask_indexes.size())}, torch::kInt)
                         .to(torch::kLong)
                         .to(torch::kCUDA, true);

  auto loss_mask = torch::zeros({this->Get_xyz().size(0)}, torch::kLong).to(torch::kCUDA);

  loss_mask.scatter_(0, mask_tensor, 1);
  auto xyz_for_loss = this->Get_xyz().index_select(0, loss_mask.nonzero().squeeze());
  auto scale_for_loss = this->Get_scaling().index_select(0, loss_mask.nonzero().squeeze());

  torch::Tensor selected_points;
  if (points.size(0) < MAX_SIMI) {
    selected_points = points.to(torch::kCUDA, true);
  } else {
    torch::Tensor random_indices = torch::randperm(points.size(0));
    torch::Tensor selected_indices_simi = random_indices.slice(0, 0, MAX_SIMI);
    selected_points = points.index_select(0, selected_indices_simi).to(torch::kCUDA, true);
  }

  loss = lambda * compute_min_distance(selected_points, xyz_for_loss, scale_for_loss);
  return true;
}

void GaussianModel::addNewPointcloud(
    const gs::param::OptimizationParameters& params,
    GSLIVM::GsForMaps& pcd,
    int& iter,
    float spatial_lr_scale) {
  _spatial_lr_scale = spatial_lr_scale;

  torch::Tensor new_xyz = pcd.gs_xyzs.slice(0, 0, pcd.gs_xyzs.size(0)).to(torch::kCUDA, true);

  // assert
  if (pcd.indexes.back().back() != _xyz.size(0) + new_xyz.size(0) - 1) {
    std::cout << "<<< ERROR: indexing mismatch in gaussian addNewPointcloud: " << pcd.indexes.back().back()
              << " != " << _xyz.size(0) << " + " << new_xyz.size(0) - 1 << std::endl;
    exit(-1);
  }

  for (int index = 0; index < pcd.hash_posi_s.size(); index++) {
    auto [it, interted] = gs_hash_indexes_.try_emplace(pcd.hash_posi_s[index], pcd.indexes[index]);
    if (!interted) {
      std::cout << "<<< ERROR:  keys duplicated in gaussian addNewPointcloud : " << pcd.hash_posi_s[index] << std::endl;
      exit(-1);
    }
  }

  // scale & rotation
  torch::Tensor new_scaling;
  {
    // // no initialization of gaussian, uncommont this to verify the code
    // torch::Tensor all_xyz = torch::cat({new_xyz, _xyz}, 0);
    // auto dist = torch::clamp_max(torch::clamp_min(distCUDA2(all_xyz), 0.0000001), _max_clip_scaling);
    // auto dist2 = dist.slice(0, 0, new_xyz.size(0));
    // new_scaling = torch::log(torch::sqrt(dist2)).unsqueeze(-1).repeat({1, 3}).to(torch::kCUDA, true);
  }
  {
    // initialization of gaussian of gs-livom version
    torch::Tensor scale_p;
    torch::Tensor rot_p;
    decomposeSR(pcd.gs_covs, scale_p, rot_p);

    new_scaling = torch::log(torch::sqrt(scale_p * params.scale_factor)).to(torch::kCUDA, true);
  }
  torch::Tensor new_rotation =
      torch::zeros({new_xyz.size(0), 4}).index_put_({torch::indexing::Slice(), 0}, 1).to(torch::kCUDA, true);
  // torch::Tensor new_rotation = rot_p.to(torch::kCUDA, true);

  // opacity
  torch::Tensor new_opacity = inverse_sigmoid(0.5 * torch::ones({new_xyz.size(0), 1})).to(torch::kCUDA, true);
  // colors
  auto fused_color = RGB2SH(pcd.gs_rgbs / 255.f);

  // features
  auto features = torch::zeros({fused_color.size(0), 3, static_cast<long>(std::pow((_max_sh_degree + 1), 2))})
                      .to(torch::kCUDA, true);
  features.index_put_({torch::indexing::Slice(), torch::indexing::Slice(torch::indexing::None, 3), 0}, fused_color);
  features.index_put_(
      {torch::indexing::Slice(),
       torch::indexing::Slice(3, torch::indexing::None),
       torch::indexing::Slice(1, torch::indexing::None)},
      0.0);
  torch::Tensor new_features_dc =
      features.index({torch::indexing::Slice(), torch::indexing::Slice(), torch::indexing::Slice(0, 1)})
          .transpose(1, 2)
          .contiguous()
          .to(torch::kCUDA, true);
  torch::Tensor new_features_rest =
      features
          .index({torch::indexing::Slice(), torch::indexing::Slice(), torch::indexing::Slice(1, torch::indexing::None)})
          .transpose(1, 2)
          .contiguous()
          .to(torch::kCUDA, true);

  auto new_segment_ids = torch::full(
      {new_xyz.size(0)}, -1, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
  densification_postfix(
      new_xyz,
      new_features_dc,
      new_features_rest,
      new_scaling,
      new_rotation,
      new_opacity,
      new_segment_ids);
}


void GaussianModel::ResetRmgsStableIds(int64_t count) {
  count = std::max<int64_t>(0, count);
  const auto options = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
  _rmgs_stable_ids = torch::arange(0, count, options).contiguous();
  _rmgs_next_stable_id = count;
}

void GaussianModel::AppendRmgsStableIds(int64_t new_count) {
  new_count = std::max<int64_t>(0, new_count);
  const int64_t total_count = _segment_ids.defined() ? _segment_ids.size(0) : 0;
  const int64_t old_count = std::max<int64_t>(0, total_count - new_count);
  const auto options = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
  if (!_rmgs_stable_ids.defined() || _rmgs_stable_ids.size(0) != old_count) {
    // This recovery path is only for legacy/non-RMGS initialization. Normal
    // RMGS append/prune keeps the stable-id tensor exactly aligned.
    _rmgs_stable_ids = torch::arange(0, old_count, options).contiguous();
    _rmgs_next_stable_id = old_count;
  }
  if (new_count == 0) {
    return;
  }
  auto appended = torch::arange(
      _rmgs_next_stable_id,
      _rmgs_next_stable_id + new_count,
      options).contiguous();
  _rmgs_stable_ids = torch::cat({_rmgs_stable_ids, appended}, 0).contiguous();
  _rmgs_next_stable_id += new_count;
}

void GaussianModel::Create_from_rmgs(
    const gs::param::OptimizationParameters& params,
    const rmgs::GaussianTensorBatch& batch,
    float spatial_lr_scale) {
  (void)params;
  ValidateRmgsBatch(batch, _max_sh_degree);
  _spatial_lr_scale = spatial_lr_scale;

  _xyz = batch.xyz.to(torch::kCUDA, torch::kFloat32, true).contiguous().set_requires_grad(true);
  _scaling = batch.log_scaling.to(torch::kCUDA, torch::kFloat32, true).contiguous().set_requires_grad(true);
  _rotation = NormalizeQuaternionWxyz(
                  batch.rotation.to(torch::kCUDA, torch::kFloat32, true).contiguous())
                  .set_requires_grad(true);
  _opacity = inverse_sigmoid(
                 batch.opacity.to(torch::kCUDA, torch::kFloat32, true).clamp(1e-4, 1.0 - 1e-4))
                 .contiguous()
                 .set_requires_grad(true);

  const auto fused_color = RGB2SH(batch.rgb.to(torch::kCUDA, torch::kFloat32, true) / 255.f);
  _features_dc = fused_color.unsqueeze(1).contiguous().set_requires_grad(true);
  _features_rest = batch.sh_rest.to(torch::kCUDA, torch::kFloat32, true).contiguous().set_requires_grad(true);
  _segment_ids = batch.segment_ids.to(torch::kCUDA, torch::kInt64, true).contiguous();
  ResetRmgsStableIds(_segment_ids.size(0));
  if (batch.plane_valid.defined()) {
    const auto plane_valid_cpu =
        batch.plane_valid.to(torch::kCPU, torch::kBool).contiguous();
    const auto plane_indices_cpu = torch::nonzero(plane_valid_cpu).view({-1});
    _rmgs_plane_indices =
        plane_indices_cpu.to(torch::kCUDA, torch::kInt64, true).contiguous();
    _rmgs_plane_equations = batch.plane_equation
        .index_select(0, plane_indices_cpu)
        .to(torch::kCUDA, torch::kFloat32, true)
        .contiguous();
    _rmgs_plane_normal_sigma_targets = batch.plane_normal_sigma
        .index_select(0, plane_indices_cpu)
        .to(torch::kCUDA, torch::kFloat32, true)
        .contiguous();
  } else {
    _rmgs_plane_indices = torch::empty(
        {0}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
    _rmgs_plane_equations = torch::empty(
        {0, 4}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    _rmgs_plane_normal_sigma_targets = torch::empty(
        {0}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
  }
  _rmgs_initial_segment_counts.clear();
  {
    const auto segment_ids_cpu =
        batch.segment_ids.to(torch::kCPU, torch::kInt64).contiguous();
    const auto ids = segment_ids_cpu.accessor<int64_t, 1>();
    for (int64_t index = 0; index < segment_ids_cpu.size(0); ++index) {
      if (ids[index] >= 0) {
        ++_rmgs_initial_segment_counts[ids[index]];
      }
    }
  }
  _gs_cache_size = static_cast<int>(_xyz.size(0));
}

void GaussianModel::addRmgsPrimitives(
    const gs::param::OptimizationParameters& params,
    const rmgs::GaussianTensorBatch& batch,
    int& iter,
    float spatial_lr_scale) {
  (void)params;
  (void)iter;
  ValidateRmgsBatch(batch, _max_sh_degree);
  _spatial_lr_scale = spatial_lr_scale;
  const int64_t previous_count = _xyz.defined() ? _xyz.size(0) : 0;

  auto new_xyz = batch.xyz.to(torch::kCUDA, torch::kFloat32, true).contiguous();
  auto new_scaling = batch.log_scaling.to(torch::kCUDA, torch::kFloat32, true).contiguous();
  auto new_rotation = NormalizeQuaternionWxyz(
      batch.rotation.to(torch::kCUDA, torch::kFloat32, true).contiguous());
  auto new_opacity = inverse_sigmoid(
      batch.opacity.to(torch::kCUDA, torch::kFloat32, true).clamp(1e-4, 1.0 - 1e-4));
  const auto fused_color = RGB2SH(batch.rgb.to(torch::kCUDA, torch::kFloat32, true) / 255.f);
  auto new_features_dc = fused_color.unsqueeze(1).contiguous();
  auto new_features_rest = batch.sh_rest.to(torch::kCUDA, torch::kFloat32, true).contiguous();
  auto new_segment_ids = batch.segment_ids.to(torch::kCUDA, torch::kInt64, true).contiguous();
  {
    const auto segment_ids_cpu =
        batch.segment_ids.to(torch::kCPU, torch::kInt64).contiguous();
    const auto ids = segment_ids_cpu.accessor<int64_t, 1>();
    for (int64_t index = 0; index < segment_ids_cpu.size(0); ++index) {
      if (ids[index] >= 0) {
        ++_rmgs_initial_segment_counts[ids[index]];
      }
    }
  }

  if (_optimizer) {
    densification_postfix(
        new_xyz,
        new_features_dc,
        new_features_rest,
        new_scaling,
        new_rotation,
        new_opacity,
        new_segment_ids);
  } else {
    torch::NoGradGuard no_grad;
    auto append_parameter = [](torch::Tensor& parameter, const torch::Tensor& extension) {
      parameter = torch::cat({parameter, extension}, 0).contiguous().set_requires_grad(true);
    };
    append_parameter(_xyz, new_xyz);
    append_parameter(_features_dc, new_features_dc);
    append_parameter(_features_rest, new_features_rest);
    append_parameter(_scaling, new_scaling);
    append_parameter(_rotation, new_rotation);
    append_parameter(_opacity, new_opacity);
    _segment_ids = torch::cat({_segment_ids, new_segment_ids}, 0);
    AppendRmgsStableIds(new_segment_ids.size(0));
  }
  if (batch.plane_valid.defined()) {
    const auto plane_valid_cpu =
        batch.plane_valid.to(torch::kCPU, torch::kBool).contiguous();
    const auto local_plane_indices_cpu = torch::nonzero(plane_valid_cpu).view({-1});
    if (local_plane_indices_cpu.numel() > 0) {
      auto appended_plane_indices =
          local_plane_indices_cpu.to(torch::kCUDA, torch::kInt64, true) + previous_count;
      auto appended_plane_equations = batch.plane_equation
          .index_select(0, local_plane_indices_cpu)
          .to(torch::kCUDA, torch::kFloat32, true)
          .contiguous();
      auto appended_plane_sigma_targets = batch.plane_normal_sigma
          .index_select(0, local_plane_indices_cpu)
          .to(torch::kCUDA, torch::kFloat32, true)
          .contiguous();
      if (!_rmgs_plane_indices.defined()) {
        _rmgs_plane_indices = appended_plane_indices.contiguous();
        _rmgs_plane_equations = appended_plane_equations;
        _rmgs_plane_normal_sigma_targets = appended_plane_sigma_targets;
      } else {
        _rmgs_plane_indices =
            torch::cat({_rmgs_plane_indices, appended_plane_indices}, 0).contiguous();
        _rmgs_plane_equations =
            torch::cat({_rmgs_plane_equations, appended_plane_equations}, 0).contiguous();
        _rmgs_plane_normal_sigma_targets = torch::cat(
            {_rmgs_plane_normal_sigma_targets, appended_plane_sigma_targets}, 0).contiguous();
      }
    }
  }
  _gs_cache_size = static_cast<int>(_xyz.size(0));
}

rmgs::LoopGaussianVector GaussianModel::ExportRmgsLoopGaussians(
    float minimum_opacity,
    int64_t chunk_size) const {
  rmgs::LoopGaussianVector exported;
  if (!_xyz.defined() || _xyz.numel() == 0 || !_segment_ids.defined()) {
    return exported;
  }
  torch::NoGradGuard no_grad;
  const int64_t count = _xyz.size(0);
  chunk_size = std::max<int64_t>(1, chunk_size);
  exported.reserve(static_cast<std::size_t>(count / 2));
  for (int64_t begin = 0; begin < count; begin += chunk_size) {
    const int64_t end = std::min(count, begin + chunk_size);
    auto xyz = _xyz.slice(0, begin, end).detach().cpu().contiguous();
    auto scaling = torch::exp(_scaling.slice(0, begin, end))
                       .detach()
                       .cpu()
                       .contiguous();
    auto rotation = NormalizeQuaternionWxyz(_rotation.slice(0, begin, end))
                        .detach()
                        .cpu()
                        .contiguous();
    auto opacity = torch::sigmoid(_opacity.slice(0, begin, end))
                       .view({-1})
                       .detach()
                       .cpu()
                       .contiguous();
    auto segment_ids = _segment_ids.slice(0, begin, end)
                           .detach()
                           .cpu()
                           .contiguous();
    const auto xyz_values = xyz.accessor<float, 2>();
    const auto scale_values = scaling.accessor<float, 2>();
    const auto rotation_values = rotation.accessor<float, 2>();
    const auto opacity_values = opacity.accessor<float, 1>();
    const auto segment_values = segment_ids.accessor<int64_t, 1>();
    for (int64_t index = 0; index < end - begin; ++index) {
      if (!std::isfinite(opacity_values[index]) ||
          opacity_values[index] < minimum_opacity) {
        continue;
      }
      rmgs::LoopGaussian gaussian;
      gaussian.mean = Eigen::Vector3d(
          xyz_values[index][0], xyz_values[index][1], xyz_values[index][2]);
      if (!gaussian.mean.allFinite()) {
        continue;
      }
      Eigen::Quaterniond orientation(
          rotation_values[index][0],
          rotation_values[index][1],
          rotation_values[index][2],
          rotation_values[index][3]);
      orientation.normalize();
      const Eigen::Vector3d scale(
          scale_values[index][0],
          scale_values[index][1],
          scale_values[index][2]);
      gaussian.covariance = orientation.toRotationMatrix() *
          scale.array().square().matrix().asDiagonal() *
          orientation.toRotationMatrix().transpose();
      gaussian.segment_id = static_cast<int>(segment_values[index]);
      gaussian.opacity = opacity_values[index];
      exported.push_back(std::move(gaussian));
    }
  }
  return exported;
}

void GaussianModel::ApplyRmgsSegmentTransforms(
    const rmgs::PoseVector& segment_transforms,
    int64_t chunk_size) {
  if (segment_transforms.empty() || !_xyz.defined() || _xyz.numel() == 0 ||
      !_segment_ids.defined()) {
    return;
  }
  std::vector<float> rotation_values;
  std::vector<float> translation_values;
  std::vector<float> quaternion_values;
  rotation_values.reserve(segment_transforms.size() * 9);
  translation_values.reserve(segment_transforms.size() * 3);
  quaternion_values.reserve(segment_transforms.size() * 4);
  for (const auto& transform : segment_transforms) {
    const Eigen::Matrix3f rotation = transform.linear().cast<float>();
    const Eigen::Vector3f translation = transform.translation().cast<float>();
    Eigen::Quaternionf quaternion(rotation);
    quaternion.normalize();
    for (int row = 0; row < 3; ++row) {
      for (int column = 0; column < 3; ++column) {
        rotation_values.push_back(rotation(row, column));
      }
    }
    translation_values.insert(
        translation_values.end(), translation.data(), translation.data() + 3);
    quaternion_values.insert(
        quaternion_values.end(),
        {quaternion.w(), quaternion.x(), quaternion.y(), quaternion.z()});
  }

  torch::NoGradGuard no_grad;
  const auto cpu_options = torch::TensorOptions().dtype(torch::kFloat32);
  auto rotations = torch::from_blob(
                       rotation_values.data(),
                       {static_cast<int64_t>(segment_transforms.size()), 3, 3},
                       cpu_options)
                       .clone()
                       .to(_xyz.device());
  auto translations = torch::from_blob(
                          translation_values.data(),
                          {static_cast<int64_t>(segment_transforms.size()), 3},
                          cpu_options)
                          .clone()
                          .to(_xyz.device());
  auto quaternions = torch::from_blob(
                         quaternion_values.data(),
                         {static_cast<int64_t>(segment_transforms.size()), 4},
                         cpu_options)
                         .clone()
                         .to(_xyz.device());
  const int64_t count = _xyz.size(0);
  const int64_t transform_count = static_cast<int64_t>(segment_transforms.size());
  chunk_size = std::max<int64_t>(1, chunk_size);
  for (int64_t begin = 0; begin < count; begin += chunk_size) {
    const int64_t end = std::min(count, begin + chunk_size);
    const auto ids = _segment_ids.slice(0, begin, end);
    const auto valid = (ids >= 0) & (ids < transform_count);
    const auto safe_ids = ids.clamp(0, transform_count - 1);
    const auto point_rotations = rotations.index_select(0, safe_ids);
    const auto point_translations = translations.index_select(0, safe_ids);
    const auto old_xyz = _xyz.slice(0, begin, end);
    const auto transformed_xyz = torch::bmm(
                                     point_rotations,
                                     old_xyz.unsqueeze(2))
                                     .squeeze(2) +
        point_translations;
    old_xyz.copy_(torch::where(valid.unsqueeze(1), transformed_xyz, old_xyz));

    const auto left = quaternions.index_select(0, safe_ids);
    const auto right = NormalizeQuaternionWxyz(_rotation.slice(0, begin, end));
    const auto lw = left.select(1, 0);
    const auto lx = left.select(1, 1);
    const auto ly = left.select(1, 2);
    const auto lz = left.select(1, 3);
    const auto rw = right.select(1, 0);
    const auto rx = right.select(1, 1);
    const auto ry = right.select(1, 2);
    const auto rz = right.select(1, 3);
    auto composed = torch::stack(
        {lw * rw - lx * rx - ly * ry - lz * rz,
         lw * rx + lx * rw + ly * rz - lz * ry,
         lw * ry - lx * rz + ly * rw + lz * rx,
         lw * rz + lx * ry - ly * rx + lz * rw},
        1);
    composed = NormalizeQuaternionWxyz(composed);
    auto old_rotation = _rotation.slice(0, begin, end);
    old_rotation.copy_(
        torch::where(valid.unsqueeze(1), composed, old_rotation));
  }

  // Keep sparse LiDAR plane priors in the same corrected world frame as the
  // Gaussians. If x' = R x + t and n^T x + d = 0, then
  // n' = R n and d' = d - n'^T t. Without this, loop/pose-graph
  // corrections would make the training-only plane anchors stale and pull
  // corrected Gaussians back toward the pre-correction map.
  if (_rmgs_plane_indices.defined() && _rmgs_plane_indices.numel() > 0 &&
      _rmgs_plane_equations.defined()) {
    const auto plane_segment_ids =
        _segment_ids.index_select(0, _rmgs_plane_indices);
    const auto plane_valid =
        (plane_segment_ids >= 0) & (plane_segment_ids < transform_count);
    const auto safe_plane_ids =
        plane_segment_ids.clamp(0, transform_count - 1);
    const auto plane_rotations = rotations.index_select(0, safe_plane_ids);
    const auto plane_translations = translations.index_select(0, safe_plane_ids);
    auto plane_normals = _rmgs_plane_equations.slice(1, 0, 3);
    const auto transformed_normals = torch::bmm(
        plane_rotations, plane_normals.unsqueeze(2)).squeeze(2);
    const auto old_d = _rmgs_plane_equations.select(1, 3);
    const auto transformed_d =
        old_d - (transformed_normals * plane_translations).sum(1);
    plane_normals.copy_(torch::where(
        plane_valid.unsqueeze(1), transformed_normals, plane_normals));
    auto plane_d = _rmgs_plane_equations.select(1, 3);
    plane_d.copy_(torch::where(plane_valid, transformed_d, plane_d));
  }
}

void GaussianModel::MaskGradientsBySegment(int minimum_trainable_segment_id) {
  if (!_segment_ids.defined() || _segment_ids.numel() == 0) {
    return;
  }
  torch::NoGradGuard no_grad;
  const auto row_mask = (_segment_ids >= minimum_trainable_segment_id).to(torch::kFloat32);
  for (auto& group : _optimizer->param_groups()) {
    for (auto& parameter : group.params()) {
      if (!parameter.grad().defined() || parameter.size(0) != row_mask.size(0)) {
        continue;
      }
      std::vector<int64_t> mask_shape(parameter.dim(), 1);
      mask_shape[0] = row_mask.size(0);
      parameter.mutable_grad().mul_(row_mask.view(mask_shape));
    }
  }
}

void GaussianModel::UpdateRmgsSparseActiveWindow(int minimum_trainable_segment_id) {
  TORCH_CHECK(_segment_ids.defined(), "RMGS sparse optimizer requires segment IDs");
  const int64_t parameter_count = _segment_ids.size(0);
  const auto active_indices =
      torch::nonzero(_segment_ids >= minimum_trainable_segment_id).view({-1});
  const int64_t new_active_start =
      active_indices.numel() > 0 ? active_indices[0].item<int64_t>() : parameter_count;
  std::array<torch::Tensor*, 6> parameters = {
      &_xyz, &_features_dc, &_features_rest, &_scaling, &_rotation, &_opacity};

  for (std::size_t index = 0; index < parameters.size(); ++index) {
    auto& state = _rmgs_sparse_adam_states[index];
    const auto& parameter = *parameters[index];
    if (!state.first_moment.defined()) {
      state.first_moment = torch::zeros_like(parameter.slice(0, new_active_start));
      state.second_moment = torch::zeros_like(parameter.slice(0, new_active_start));
      continue;
    }

    if (new_active_start > _rmgs_sparse_active_start) {
      const int64_t removed_prefix = new_active_start - _rmgs_sparse_active_start;
      state.first_moment = state.first_moment.slice(0, removed_prefix).contiguous();
      state.second_moment = state.second_moment.slice(0, removed_prefix).contiguous();
    } else if (new_active_start < _rmgs_sparse_active_start) {
      const auto restored_rows = parameter.slice(
          0, new_active_start, _rmgs_sparse_active_start);
      state.first_moment = torch::cat(
          {torch::zeros_like(restored_rows), state.first_moment}, 0);
      state.second_moment = torch::cat(
          {torch::zeros_like(restored_rows), state.second_moment}, 0);
    }

    const int64_t expected_rows = parameter.size(0) - new_active_start;
    const int64_t state_rows = state.first_moment.size(0);
    if (state_rows < expected_rows) {
      const auto appended_rows = parameter.slice(
          0, parameter.size(0) - (expected_rows - state_rows));
      state.first_moment = torch::cat(
          {state.first_moment, torch::zeros_like(appended_rows)}, 0);
      state.second_moment = torch::cat(
          {state.second_moment, torch::zeros_like(appended_rows)}, 0);
    } else if (state_rows > expected_rows) {
      state.first_moment = state.first_moment.slice(0, 0, expected_rows).contiguous();
      state.second_moment = state.second_moment.slice(0, 0, expected_rows).contiguous();
    }
  }
  _rmgs_sparse_active_start = new_active_start;
}

void GaussianModel::RmgsSparseTrainingSetup(
    const gs::param::OptimizationParameters& params,
    int minimum_trainable_segment_id) {
  _optimizer.reset();
  _percent_dense = params.percent_dense;
  _rmgs_sparse_optimizer_enabled = true;
  _rmgs_sparse_active_start = 0;
  _rmgs_sparse_step = 0;
  _rmgs_sparse_learning_rates = {
      params.position_lr_init * _spatial_lr_scale,
      params.feature_lr,
      params.feature_lr / 20.f,
      params.scaling_lr * _spatial_lr_scale,
      params.rotation_lr,
      params.opacity_lr};
  for (auto& state : _rmgs_sparse_adam_states) {
    state = {};
  }
  UpdateRmgsSparseActiveWindow(minimum_trainable_segment_id);
  std::cout << "[RMGS] sparse Adam tracks "
            << (_xyz.size(0) - _rmgs_sparse_active_start) << " / " << _xyz.size(0)
            << " Gaussians" << std::endl;
}

int64_t GaussianModel::RmgsSparseStep(
    const torch::Tensor& visibility_filter,
    int minimum_trainable_segment_id,
    float minimum_gradient_l1) {
  TORCH_CHECK(_rmgs_sparse_optimizer_enabled, "RMGS sparse optimizer is not initialized");
  UpdateRmgsSparseActiveWindow(minimum_trainable_segment_id);

  std::array<torch::Tensor*, 6> parameters = {
      &_xyz, &_features_dc, &_features_rest, &_scaling, &_rotation, &_opacity};
  const int64_t parameter_count = _xyz.size(0);
  TORCH_CHECK(
      visibility_filter.defined() && visibility_filter.numel() == parameter_count,
      "RMGS visibility filter must contain one value per Gaussian");
  auto active_visibility = visibility_filter.view({-1})
                               .slice(0, _rmgs_sparse_active_start)
                               .to(torch::kBool);

  // V110 visibility BA: radii>0 is only a geometric screen-overlap test.
  // Intersect it with rows that actually received a backward gradient so
  // occluded / zero-responsibility splats do not consume optimizer bandwidth
  // or move only because stale Adam momentum is decayed on every replay.
  if (minimum_gradient_l1 >= 0.f && active_visibility.numel() > 0) {
    auto gradient_active = torch::zeros_like(active_visibility);
    for (auto* parameter : parameters) {
      if (!parameter->grad().defined()) {
        continue;
      }
      const auto active_gradient =
          parameter->grad().slice(0, _rmgs_sparse_active_start);
      if (active_gradient.numel() == 0) {
        continue;
      }
      const auto row_l1 = active_gradient.abs()
                              .reshape({active_gradient.size(0), -1})
                              .sum(1);
      gradient_active.logical_or_(row_l1 > minimum_gradient_l1);
    }
    active_visibility.logical_and_(gradient_active);
  }

  const auto visible_active_indices = torch::nonzero(active_visibility).view({-1});
  if (visible_active_indices.numel() == 0) {
    for (auto* parameter : parameters) {
      parameter->mutable_grad() = torch::Tensor();
    }
    return 0;
  }

  torch::NoGradGuard no_grad;
  ++_rmgs_sparse_step;
  constexpr double beta1 = 0.9;
  constexpr double beta2 = 0.999;
  constexpr double epsilon = 1e-15;
  const double bias_correction1 = 1.0 - std::pow(beta1, _rmgs_sparse_step);
  const double bias_correction2 = 1.0 - std::pow(beta2, _rmgs_sparse_step);
  const auto global_indices = visible_active_indices + _rmgs_sparse_active_start;

  for (std::size_t index = 0; index < parameters.size(); ++index) {
    auto& parameter = *parameters[index];
    if (!parameter.grad().defined()) {
      continue;
    }
    auto& state = _rmgs_sparse_adam_states[index];
    const auto gradient_rows = parameter.grad()
                                   .slice(0, _rmgs_sparse_active_start)
                                   .index_select(0, visible_active_indices);
    auto first_moment_rows = state.first_moment.index_select(0, visible_active_indices);
    auto second_moment_rows = state.second_moment.index_select(0, visible_active_indices);
    first_moment_rows.mul_(beta1).add_(gradient_rows, 1.0 - beta1);
    second_moment_rows.mul_(beta2).addcmul_(
        gradient_rows, gradient_rows, 1.0 - beta2);
    state.first_moment.index_copy_(0, visible_active_indices, first_moment_rows);
    state.second_moment.index_copy_(0, visible_active_indices, second_moment_rows);

    auto denominator = second_moment_rows.sqrt()
                           .div_(std::sqrt(bias_correction2))
                           .add_(epsilon);
    auto parameter_rows = parameter.index_select(0, global_indices);
    parameter_rows.addcdiv_(
        first_moment_rows,
        denominator,
        -_rmgs_sparse_learning_rates[index] / bias_correction1);
    parameter.index_copy_(0, global_indices, parameter_rows);
    parameter.mutable_grad() = torch::Tensor();
  }
  return global_indices.numel();
}

torch::Tensor GaussianModel::RmgsLidarPlaneLoss(
    const torch::Tensor& visibility_filter,
    int minimum_trainable_segment_id,
    float huber_delta_m,
    int64_t* supervised_gaussians,
    float* mean_abs_distance_m) {
  if (supervised_gaussians != nullptr) {
    *supervised_gaussians = 0;
  }
  if (mean_abs_distance_m != nullptr) {
    *mean_abs_distance_m = 0.f;
  }
  if (!_rmgs_plane_indices.defined() || _rmgs_plane_indices.numel() == 0 ||
      !_rmgs_plane_equations.defined() || !_segment_ids.defined()) {
    return torch::Tensor();
  }
  TORCH_CHECK(
      _rmgs_plane_equations.dim() == 2 &&
          _rmgs_plane_equations.size(0) == _rmgs_plane_indices.size(0) &&
          _rmgs_plane_equations.size(1) == 4,
      "RMGS sparse LiDAR plane state is inconsistent");
  auto active =
      _segment_ids.index_select(0, _rmgs_plane_indices) >= minimum_trainable_segment_id;
  if (visibility_filter.defined()) {
    TORCH_CHECK(
        visibility_filter.numel() == _xyz.size(0),
        "RMGS plane-loss visibility filter must contain one value per Gaussian");
    active.logical_and_(
        visibility_filter.view({-1}).to(torch::kBool).index_select(0, _rmgs_plane_indices));
  }
  const auto sparse_rows = torch::nonzero(active).view({-1});
  if (sparse_rows.numel() == 0) {
    return torch::Tensor();
  }
  const auto gaussian_indices = _rmgs_plane_indices.index_select(0, sparse_rows);
  const auto equations = _rmgs_plane_equations.index_select(0, sparse_rows);
  const auto xyz = _xyz.index_select(0, gaussian_indices);
  const auto distances =
      (xyz * equations.slice(1, 0, 3)).sum(1) + equations.select(1, 3);
  const auto absolute = distances.abs();
  const float delta = std::max(huber_delta_m, 1e-6f);
  const auto robust = torch::where(
      absolute < delta,
      0.5f * distances.square() / delta,
      absolute - 0.5f * delta);
  if (supervised_gaussians != nullptr) {
    *supervised_gaussians = gaussian_indices.numel();
  }
  if (mean_abs_distance_m != nullptr) {
    *mean_abs_distance_m = absolute.detach().mean().item<float>();
  }
  return robust.mean();
}

RmgsLidarPlaneGeometryStats GaussianModel::RmgsLidarPlaneGeometryStatsForVisibility(
    const torch::Tensor& visibility_filter,
    int minimum_trainable_segment_id) {
  RmgsLidarPlaneGeometryStats stats;
  if (!_rmgs_plane_indices.defined() || _rmgs_plane_indices.numel() == 0 ||
      !_rmgs_plane_equations.defined() ||
      !_rmgs_plane_normal_sigma_targets.defined() || !_segment_ids.defined()) {
    return stats;
  }
  auto active =
      _segment_ids.index_select(0, _rmgs_plane_indices) >= minimum_trainable_segment_id;
  if (visibility_filter.defined()) {
    TORCH_CHECK(
        visibility_filter.numel() == _xyz.size(0),
        "RMGS plane-stats visibility filter must contain one value per Gaussian");
    active.logical_and_(
        visibility_filter.view({-1}).to(torch::kBool).index_select(0, _rmgs_plane_indices));
  }
  const auto sparse_rows = torch::nonzero(active).view({-1});
  if (sparse_rows.numel() == 0) {
    return stats;
  }

  torch::NoGradGuard no_grad;
  const auto gaussian_indices = _rmgs_plane_indices.index_select(0, sparse_rows);
  const auto equations = _rmgs_plane_equations.index_select(0, sparse_rows);
  const auto targets = _rmgs_plane_normal_sigma_targets
      .index_select(0, sparse_rows).clamp_min(1e-6f);
  const auto normals = equations.slice(1, 0, 3);
  const auto scales = torch::exp(_scaling.index_select(0, gaussian_indices));
  const auto rotations = build_rotation(_rotation.index_select(0, gaussian_indices));
  // R's columns are the Gaussian's local covariance axes in world space.
  // R^T n therefore gives the LiDAR plane normal expressed in those axes.
  const auto normal_components = torch::bmm(
      rotations.transpose(1, 2), normals.unsqueeze(2)).squeeze(2).abs();
  const auto normal_sigma = torch::sqrt(
      (scales.square() * normal_components.square()).sum(1).clamp_min(0.f));

  // For a surfel-like Gaussian the currently smallest scale axis should stay
  // aligned with the LiDAR normal. This diagnostic is branch-agnostic: it
  // chooses the current smallest axis rather than assuming PCA axis 0.
  const auto min_axis = std::get<1>(scales.min(1));
  const auto min_axis_alignment = normal_components
      .gather(1, min_axis.unsqueeze(1)).squeeze(1).clamp(0.f, 1.f);
  constexpr float kRadiansToDegrees = 57.29577951308232f;
  const auto min_axis_angle = torch::acos(min_axis_alignment) * kRadiansToDegrees;

  auto p90 = [](const torch::Tensor& values) -> float {
    const auto sorted = std::get<0>(values.sort());
    const int64_t count = sorted.numel();
    if (count == 0) {
      return 0.f;
    }
    const int64_t index = std::max<int64_t>(
        0, std::min<int64_t>(count - 1,
            static_cast<int64_t>(std::floor(0.90 * static_cast<double>(count - 1)))));
    return sorted[index].item<float>();
  };

  stats.supervised_gaussians = gaussian_indices.numel();
  stats.normal_sigma_mean_m = normal_sigma.mean().item<float>();
  stats.normal_sigma_p90_m = p90(normal_sigma);
  stats.target_normal_sigma_mean_m = targets.mean().item<float>();
  const auto sigma_ratio = normal_sigma / targets;
  stats.normal_sigma_ratio_mean = sigma_ratio.mean().item<float>();
  stats.normal_sigma_ratio_p90 = p90(sigma_ratio);
  stats.min_axis_angle_mean_deg = min_axis_angle.mean().item<float>();
  stats.min_axis_angle_p90_deg = p90(min_axis_angle);
  return stats;
}

torch::Tensor GaussianModel::RmgsLidarPlaneCovarianceLoss(
    const torch::Tensor& visibility_filter,
    int minimum_trainable_segment_id,
    float huber_delta_m,
    int64_t* supervised_gaussians,
    float* mean_abs_sigma_error_m) {
  if (supervised_gaussians != nullptr) {
    *supervised_gaussians = 0;
  }
  if (mean_abs_sigma_error_m != nullptr) {
    *mean_abs_sigma_error_m = 0.f;
  }
  if (!_rmgs_plane_indices.defined() || _rmgs_plane_indices.numel() == 0 ||
      !_rmgs_plane_equations.defined() ||
      !_rmgs_plane_normal_sigma_targets.defined() || !_segment_ids.defined()) {
    return torch::Tensor();
  }
  TORCH_CHECK(
      _rmgs_plane_normal_sigma_targets.numel() == _rmgs_plane_indices.numel(),
      "RMGS plane normal sigma target state is inconsistent");
  auto active =
      _segment_ids.index_select(0, _rmgs_plane_indices) >= minimum_trainable_segment_id;
  if (visibility_filter.defined()) {
    TORCH_CHECK(
        visibility_filter.numel() == _xyz.size(0),
        "RMGS plane-covariance visibility filter must contain one value per Gaussian");
    active.logical_and_(
        visibility_filter.view({-1}).to(torch::kBool).index_select(0, _rmgs_plane_indices));
  }
  const auto sparse_rows = torch::nonzero(active).view({-1});
  if (sparse_rows.numel() == 0) {
    return torch::Tensor();
  }

  const auto gaussian_indices = _rmgs_plane_indices.index_select(0, sparse_rows);
  const auto normals = _rmgs_plane_equations
      .index_select(0, sparse_rows).slice(1, 0, 3);
  const auto targets = _rmgs_plane_normal_sigma_targets
      .index_select(0, sparse_rows).clamp_min(1e-6f);
  const auto scales = torch::exp(_scaling.index_select(0, gaussian_indices));
  const auto rotations = build_rotation(_rotation.index_select(0, gaussian_indices));
  const auto normal_components = torch::bmm(
      rotations.transpose(1, 2), normals.unsqueeze(2)).squeeze(2);
  const auto normal_sigma = torch::sqrt(
      (scales.square() * normal_components.square()).sum(1).clamp_min(1e-12f));
  const auto residual = normal_sigma - targets;
  const auto absolute = residual.abs();
  const float delta = std::max(huber_delta_m, 1e-6f);
  const auto robust = torch::where(
      absolute < delta,
      0.5f * residual.square() / delta,
      absolute - 0.5f * delta);

  if (supervised_gaussians != nullptr) {
    *supervised_gaussians = gaussian_indices.numel();
  }
  if (mean_abs_sigma_error_m != nullptr) {
    *mean_abs_sigma_error_m = absolute.detach().mean().item<float>();
  }
  return robust.mean();
}

int64_t GaussianModel::RmgsHistoricalAppearanceStep(
    const torch::Tensor& visibility_filter,
    int minimum_trainable_segment_id,
    float learning_rate_scale) {
  if (!_segment_ids.defined() || _segment_ids.numel() == 0 ||
      !visibility_filter.defined() || learning_rate_scale <= 0.f ||
      minimum_trainable_segment_id <= 0) {
    return 0;
  }
  TORCH_CHECK(
      visibility_filter.numel() == _segment_ids.numel(),
      "RMGS historical refinement visibility size mismatch");
  const auto historical_visible = visibility_filter.view({-1}).to(torch::kBool) &
      (_segment_ids < minimum_trainable_segment_id);
  auto indices = torch::nonzero(historical_visible).view({-1});
  if (indices.numel() == 0) {
    return 0;
  }

  // A full gather/scatter of features_rest can require hundreds of MiB once
  // the map reaches millions of Gaussians. Bound each replay step so it stays
  // viable on 8 GiB GPUs; repeated scheduled steps sample different visible
  // historical rows and provide broad coverage without touching geometry.
  constexpr int64_t kMaximumRowsPerHistoricalAppearanceStep = 32768;
  if (indices.numel() > kMaximumRowsPerHistoricalAppearanceStep) {
    const auto sample_order = torch::randperm(
        indices.numel(),
        torch::TensorOptions().dtype(torch::kLong).device(indices.device()));
    indices = indices.index_select(
        0, sample_order.slice(0, 0, kMaximumRowsPerHistoricalAppearanceStep));
  }

  // Keep geometry frozen. This optional replay only refreshes appearance for
  // historical Gaussians that are visible in the cameras sampled this step.
  std::array<std::pair<torch::Tensor*, std::size_t>, 3> parameters = {{
      {&_features_dc, 1},
      {&_features_rest, 2},
      {&_opacity, 5},
  }};
  torch::NoGradGuard no_grad;
  for (const auto& entry : parameters) {
    auto& parameter = *entry.first;
    if (!parameter.grad().defined()) {
      continue;
    }
    const auto gradient_rows = parameter.grad().index_select(0, indices);
    auto parameter_rows = parameter.index_select(0, indices);
    parameter_rows.add_(
        gradient_rows,
        -_rmgs_sparse_learning_rates[entry.second] * learning_rate_scale);
    parameter.index_copy_(0, indices, parameter_rows);
  }
  return indices.numel();
}

int GaussianModel::PruneLowOpacity(float opacity_threshold, float maximum_removal_ratio) {
  const int64_t total_count = _xyz.defined() ? _xyz.size(0) : 0;
  if (total_count <= 1 || maximum_removal_ratio <= 0.f || opacity_threshold <= 0.f) {
    return 0;
  }

  torch::NoGradGuard no_grad;
  const auto opacity = Get_opacity().view({-1});
  const auto candidates = torch::nonzero(opacity < opacity_threshold).view({-1});
  const int64_t candidate_count = candidates.numel();
  const int64_t removal_limit = std::min<int64_t>(
      total_count - 1,
      std::max<int64_t>(0, static_cast<int64_t>(std::floor(total_count * maximum_removal_ratio))));
  const int64_t removal_count = std::min(candidate_count, removal_limit);
  if (removal_count == 0) {
    return 0;
  }

  torch::Tensor remove_indices = candidates;
  if (candidate_count > removal_count) {
    const auto candidate_opacity = opacity.index_select(0, candidates);
    const auto order = torch::argsort(candidate_opacity);
    remove_indices = candidates.index_select(0, order.slice(0, 0, removal_count));
  }

  auto keep_mask = torch::ones(
      {total_count}, torch::TensorOptions().dtype(torch::kBool).device(_xyz.device()));
  keep_mask.index_fill_(0, remove_indices, false);
  const auto keep_indices = torch::nonzero(keep_mask).view({-1});

  ApplyPruneIndices(keep_indices);
  return static_cast<int>(removal_count);
}

int GaussianModel::PruneToMaximumCount(
    int64_t maximum_count,
    int minimum_preserved_segment_id,
    int64_t minimum_gaussians_per_historical_segment,
    bool balance_by_initial_segment_count) {
  const int64_t total_count = _xyz.defined() ? _xyz.size(0) : 0;
  if (maximum_count <= 0 || total_count <= maximum_count) {
    return 0;
  }

  torch::NoGradGuard no_grad;
  const int64_t removal_count = total_count - maximum_count;
  auto candidate_indices = torch::nonzero(
      _segment_ids < minimum_preserved_segment_id).view({-1});
  if (candidate_indices.numel() < removal_count) {
    candidate_indices = torch::arange(
        total_count,
        torch::TensorOptions().dtype(torch::kInt64).device(_xyz.device()));
  }

  // Long-sequence capacity balancing.  Do NOT scan the full CUDA tensor once
  // per historical segment: that O(S*N) prototype accumulated asynchronous
  // CUDA work and stalled around segment 113 on RTX 2070.  Instead synchronize
  // once, copy segment ids + opacity to CPU, group in O(N), select each
  // segment's guaranteed quota locally, then upload one keep-index tensor.
  if ((balance_by_initial_segment_count ||
       minimum_gaussians_per_historical_segment > 0) &&
      minimum_preserved_segment_id > 0 &&
      candidate_indices.numel() >= removal_count) {
    const auto segment_ids_cpu =
        _segment_ids.detach().to(torch::kCPU, torch::kInt64).contiguous();
    const auto opacity_cpu = Get_opacity()
                                 .view({-1})
                                 .detach()
                                 .to(torch::kCPU, torch::kFloat32)
                                 .contiguous();
    const auto segment_ids = segment_ids_cpu.accessor<int64_t, 1>();
    const auto opacity_values = opacity_cpu.accessor<float, 1>();

    const int segment_limit = minimum_preserved_segment_id;
    std::vector<int64_t> current_counts(segment_limit, 0);
    int64_t protected_count = 0;
    int64_t negative_count = 0;
    for (int64_t index = 0; index < total_count; ++index) {
      const int64_t segment_id = segment_ids[index];
      if (segment_id >= segment_limit) {
        ++protected_count;
      } else if (segment_id >= 0) {
        ++current_counts[static_cast<std::size_t>(segment_id)];
      } else {
        ++negative_count;
      }
    }

    const int64_t historical_budget = maximum_count - protected_count;
    if (historical_budget > 0) {
      struct ScoredIndex {
        float opacity = 0.0f;
        int64_t index = -1;
      };
      std::vector<std::vector<ScoredIndex>> grouped(segment_limit);
      int64_t active_historical_segments = 0;
      for (int segment_id = 0; segment_id < segment_limit; ++segment_id) {
        const int64_t count = current_counts[static_cast<std::size_t>(segment_id)];
        if (count > 0) {
          grouped[static_cast<std::size_t>(segment_id)].reserve(
              static_cast<std::size_t>(count));
          ++active_historical_segments;
        }
      }
      std::vector<ScoredIndex> negative_indices;
      negative_indices.reserve(static_cast<std::size_t>(negative_count));
      std::vector<int64_t> protected_indices_cpu;
      protected_indices_cpu.reserve(static_cast<std::size_t>(protected_count));
      for (int64_t index = 0; index < total_count; ++index) {
        const int64_t segment_id = segment_ids[index];
        if (segment_id >= segment_limit) {
          protected_indices_cpu.push_back(index);
        } else if (segment_id >= 0) {
          grouped[static_cast<std::size_t>(segment_id)].push_back(
              ScoredIndex{opacity_values[index], index});
        } else {
          negative_indices.push_back(ScoredIndex{opacity_values[index], index});
        }
      }

      const int64_t floor_per_segment = active_historical_segments > 0
          ? std::min<int64_t>(
                std::max<int64_t>(0, minimum_gaussians_per_historical_segment),
                historical_budget / active_historical_segments)
          : 0;
      std::vector<int64_t> guaranteed(segment_limit, 0);
      int64_t base_total = 0;
      for (int segment_id = 0; segment_id < segment_limit; ++segment_id) {
        const int64_t current = current_counts[static_cast<std::size_t>(segment_id)];
        const int64_t base = std::min(current, floor_per_segment);
        guaranteed[static_cast<std::size_t>(segment_id)] = base;
        base_total += base;
      }

      const int64_t proportional_budget =
          std::max<int64_t>(0, historical_budget - base_total);
      int64_t initial_weight_total = 0;
      if (balance_by_initial_segment_count && proportional_budget > 0) {
        for (int segment_id = 0; segment_id < segment_limit; ++segment_id) {
          const int64_t current = current_counts[static_cast<std::size_t>(segment_id)];
          if (current <= guaranteed[static_cast<std::size_t>(segment_id)]) continue;
          const auto it = _rmgs_initial_segment_counts.find(segment_id);
          initial_weight_total += it == _rmgs_initial_segment_counts.end()
              ? current
              : std::max<int64_t>(current, it->second);
        }
      }
      if (initial_weight_total > 0) {
        for (int segment_id = 0; segment_id < segment_limit; ++segment_id) {
          const int64_t current = current_counts[static_cast<std::size_t>(segment_id)];
          const int64_t base = guaranteed[static_cast<std::size_t>(segment_id)];
          if (current <= base) continue;
          const auto it = _rmgs_initial_segment_counts.find(segment_id);
          const int64_t weight = it == _rmgs_initial_segment_counts.end()
              ? current
              : std::max<int64_t>(current, it->second);
          const long double share =
              static_cast<long double>(proportional_budget) *
              static_cast<long double>(weight) /
              static_cast<long double>(initial_weight_total);
          guaranteed[static_cast<std::size_t>(segment_id)] +=
              std::min<int64_t>(
                  current - base,
                  static_cast<int64_t>(std::floor(share)));
        }
      }

      const auto lower_opacity = [](const ScoredIndex& lhs, const ScoredIndex& rhs) {
        if (lhs.opacity != rhs.opacity) return lhs.opacity < rhs.opacity;
        return lhs.index < rhs.index;
      };
      std::vector<int64_t> keep_indices_cpu;
      keep_indices_cpu.reserve(static_cast<std::size_t>(maximum_count));
      std::vector<ScoredIndex> optional_indices;
      optional_indices.reserve(static_cast<std::size_t>(historical_budget));
      int64_t guaranteed_total = 0;
      for (int segment_id = 0; segment_id < segment_limit; ++segment_id) {
        auto& values = grouped[static_cast<std::size_t>(segment_id)];
        const int64_t current = static_cast<int64_t>(values.size());
        const int64_t keep = std::min<int64_t>(
            current, guaranteed[static_cast<std::size_t>(segment_id)]);
        if (keep <= 0) {
          optional_indices.insert(optional_indices.end(), values.begin(), values.end());
          continue;
        }
        if (keep < current) {
          auto split = values.end() - keep;
          std::nth_element(values.begin(), split, values.end(), lower_opacity);
          optional_indices.insert(optional_indices.end(), values.begin(), split);
          for (auto it = split; it != values.end(); ++it) {
            keep_indices_cpu.push_back(it->index);
          }
        } else {
          for (const auto& value : values) keep_indices_cpu.push_back(value.index);
        }
        guaranteed_total += keep;
      }
      optional_indices.insert(
          optional_indices.end(), negative_indices.begin(), negative_indices.end());

      const int64_t optional_keep_count =
          std::max<int64_t>(0, historical_budget - guaranteed_total);
      if (optional_keep_count > 0 && !optional_indices.empty()) {
        const int64_t keep = std::min<int64_t>(
            optional_keep_count, static_cast<int64_t>(optional_indices.size()));
        if (keep < static_cast<int64_t>(optional_indices.size())) {
          auto split = optional_indices.end() - keep;
          std::nth_element(
              optional_indices.begin(), split, optional_indices.end(), lower_opacity);
          for (auto it = split; it != optional_indices.end(); ++it) {
            keep_indices_cpu.push_back(it->index);
          }
        } else {
          for (const auto& value : optional_indices) {
            keep_indices_cpu.push_back(value.index);
          }
        }
      }
      keep_indices_cpu.insert(
          keep_indices_cpu.end(),
          protected_indices_cpu.begin(),
          protected_indices_cpu.end());

      if (static_cast<int64_t>(keep_indices_cpu.size()) == maximum_count) {
        std::sort(keep_indices_cpu.begin(), keep_indices_cpu.end());
        const auto cpu_options =
            torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU);
        const auto keep_cpu = torch::from_blob(
            keep_indices_cpu.data(),
            {static_cast<int64_t>(keep_indices_cpu.size())},
            cpu_options).clone();
        const auto keep_indices = keep_cpu.to(_xyz.device());
        ApplyPruneIndices(keep_indices);
        return static_cast<int>(removal_count);
      }
    }
  }
  const auto candidate_opacity =
      Get_opacity().view({-1}).index_select(0, candidate_indices);
  const auto order = torch::argsort(candidate_opacity);
  const auto remove_indices = candidate_indices.index_select(
      0, order.slice(0, 0, removal_count));
  auto keep_mask = torch::ones(
      {total_count}, torch::TensorOptions().dtype(torch::kBool).device(_xyz.device()));
  keep_mask.index_fill_(0, remove_indices, false);
  const auto keep_indices = torch::nonzero(keep_mask).view({-1});

  ApplyPruneIndices(keep_indices);
  return static_cast<int>(removal_count);
}

void GaussianModel::ApplyPruneIndices(const torch::Tensor& keep_indices) {
  torch::NoGradGuard no_grad;
  TORCH_CHECK(
      keep_indices.defined() && keep_indices.dim() == 1 &&
          keep_indices.scalar_type() == torch::kInt64,
      "Gaussian prune indices must be a one-dimensional int64 tensor");
  const int64_t total_count = _xyz.size(0);
  if (keep_indices.numel() > 0) {
    const int64_t minimum_index = keep_indices.min().item<int64_t>();
    const int64_t maximum_index = keep_indices.max().item<int64_t>();
    TORCH_CHECK(
        minimum_index >= 0 && maximum_index < total_count,
        "Gaussian prune index range [", minimum_index, ", ", maximum_index,
        "] is invalid for ", total_count, " parameters");
  }
  if (_rmgs_sparse_optimizer_enabled) {
    const int64_t previous_active_start = _rmgs_sparse_active_start;
    const auto active_keep_indices =
        keep_indices.masked_select(keep_indices >= previous_active_start) -
        previous_active_start;
    _rmgs_sparse_active_start =
        (keep_indices < previous_active_start).sum().item<int64_t>();
    std::array<torch::Tensor*, 6> parameters = {
        &_xyz, &_features_dc, &_features_rest, &_scaling, &_rotation, &_opacity};
    for (std::size_t index = 0; index < parameters.size(); ++index) {
      auto& parameter = *parameters[index];
      auto& state = _rmgs_sparse_adam_states[index];
      if (state.first_moment.defined()) {
        TORCH_CHECK(
            state.second_moment.defined(),
            "RMGS sparse Adam second moment is missing for parameter ", index);
        const int64_t expected_active_rows = total_count - previous_active_start;
        auto reconcile_moment_rows = [&](torch::Tensor& moment) {
          TORCH_CHECK(
              moment.dim() == parameter.dim(),
              "RMGS sparse Adam state rank does not match parameter ", index);
          const int64_t state_rows = moment.size(0);
          if (state_rows < expected_active_rows) {
            const auto missing_parameter_rows = parameter.slice(
                0,
                previous_active_start + state_rows,
                previous_active_start + expected_active_rows);
            moment = torch::cat(
                {moment, torch::zeros_like(missing_parameter_rows)}, 0);
          } else if (state_rows > expected_active_rows) {
            moment = moment.slice(0, 0, expected_active_rows).contiguous();
          }
        };
        reconcile_moment_rows(state.first_moment);
        reconcile_moment_rows(state.second_moment);
        TORCH_CHECK(
            state.first_moment.size(0) == expected_active_rows &&
                state.second_moment.size(0) == expected_active_rows,
            "RMGS sparse Adam state could not be reconciled before pruning parameter ",
            index);
        state.first_moment = state.first_moment.index_select(0, active_keep_indices);
        state.second_moment = state.second_moment.index_select(0, active_keep_indices);
      }
      parameter = parameter.index_select(0, keep_indices).set_requires_grad(true);
    }
  } else if (_optimizer) {
    prune_optimizer(_optimizer.get(), keep_indices, _xyz, 0);
    prune_optimizer(_optimizer.get(), keep_indices, _features_dc, 1);
    prune_optimizer(_optimizer.get(), keep_indices, _features_rest, 2);
    prune_optimizer(_optimizer.get(), keep_indices, _scaling, 3);
    prune_optimizer(_optimizer.get(), keep_indices, _rotation, 4);
    prune_optimizer(_optimizer.get(), keep_indices, _opacity, 5);
  } else {
    std::array<torch::Tensor*, 6> parameters = {
        &_xyz, &_features_dc, &_features_rest, &_scaling, &_rotation, &_opacity};
    for (auto* parameter : parameters) {
      *parameter = parameter->index_select(0, keep_indices).set_requires_grad(true);
    }
  }
  _segment_ids = _segment_ids.index_select(0, keep_indices);
  if (_rmgs_stable_ids.defined()) {
    TORCH_CHECK(
        _rmgs_stable_ids.size(0) == total_count,
        "RMGS stable-id tensor is inconsistent before pruning: ",
        _rmgs_stable_ids.size(0), " != ", total_count);
    _rmgs_stable_ids = _rmgs_stable_ids.index_select(0, keep_indices).contiguous();
  }

  if (_rmgs_plane_indices.defined() && _rmgs_plane_indices.numel() > 0) {
    if (keep_indices.numel() == 0) {
      _rmgs_plane_indices = torch::empty(
          {0}, torch::TensorOptions().dtype(torch::kInt64).device(_xyz.device()));
      _rmgs_plane_equations = torch::empty(
          {0, 4}, torch::TensorOptions().dtype(torch::kFloat32).device(_xyz.device()));
      _rmgs_plane_normal_sigma_targets = torch::empty(
          {0}, torch::TensorOptions().dtype(torch::kFloat32).device(_xyz.device()));
    } else {
      // keep_indices is sorted because all pruning paths build it via nonzero
      // or explicitly sort the CPU selection. searchsorted remaps sparse
      // plane rows without allocating an O(N) dense old->new index table.
      const auto positions = torch::searchsorted(keep_indices, _rmgs_plane_indices);
      const auto safe_positions = positions.clamp(0, keep_indices.numel() - 1);
      const auto matched =
          (positions < keep_indices.numel()) &
          (keep_indices.index_select(0, safe_positions) == _rmgs_plane_indices);
      const auto plane_keep = torch::nonzero(matched).view({-1});
      _rmgs_plane_indices = positions.index_select(0, plane_keep).contiguous();
      _rmgs_plane_equations =
          _rmgs_plane_equations.index_select(0, plane_keep).contiguous();
      _rmgs_plane_normal_sigma_targets =
          _rmgs_plane_normal_sigma_targets.index_select(0, plane_keep).contiguous();
    }
  }

  auto prune_auxiliary = [&](torch::Tensor& tensor) {
    if (tensor.defined() && tensor.dim() > 0 && tensor.size(0) == total_count) {
      tensor = tensor.index_select(0, keep_indices);
    }
  };
  prune_auxiliary(_max_radii2D);
  prune_auxiliary(_xyz_gradient_accum);
  prune_auxiliary(_denom);
  _gs_cache_size = static_cast<int>(_xyz.size(0));
}

/**
 * @brief Initialize Gaussian Model from a Point Cloud.
 *
 * This function creates a Gaussian model from a given PointCloud object. It also sets
 * the spatial learning rate scale. The model's features, scales, rotations, and opacities
 * are initialized based on the input point cloud.
 *
 * @param pcd The input point cloud
 * @param spatial_lr_scale The spatial learning rate scale
 */
void GaussianModel::Create_from_pcd(
    const gs::param::OptimizationParameters& params,
    GSLIVM::GsForMaps& pcd,
    float spatial_lr_scale) {
  _spatial_lr_scale = spatial_lr_scale;

  _xyz = pcd.gs_xyzs.to(torch::kCUDA).set_requires_grad(true);

  if (pcd.indexes.back().back() != _xyz.size(0) - 1) {
    std::cout << "<<< ERROR: indexing mismatch in gaussian Create_from_pcd: " << pcd.indexes.back().back()
              << " != " << _xyz.size(0) - 1 << std::endl;
    exit(-1);
  }

  for (int index = 0; index < pcd.hash_posi_s.size(); index++) {
    auto [it, interted] = gs_hash_indexes_.try_emplace(pcd.hash_posi_s[index], pcd.indexes[index]);
    if (!interted) {
      std::cout << "<<< ERROR:  keys duplicated in gaussian Create_from_pcd" << std::endl;
      exit(-1);
    }
  }

  // scale & rotation
  torch::Tensor scale_p;
  torch::Tensor rot_p;
  decomposeSR(pcd.gs_covs, scale_p, rot_p);

  // torch::Tensor scale_climp = torch::clamp_max(torch::clamp_min(scale_p, 0.000001), _max_clip_scaling);
  _scaling = torch::log(torch::sqrt(scale_p * params.scale_factor)).to(torch::kCUDA, true).set_requires_grad(true);
  _rotation = torch::zeros({_xyz.size(0), 4})
                  .index_put_({torch::indexing::Slice(), 0}, 1)
                  .to(torch::kCUDA, true)
                  .set_requires_grad(true);
  // _rotation = rot_p.to(torch::kCUDA, true).set_requires_grad(true);

  // opacities
  _opacity = inverse_sigmoid(0.5 * torch::ones({_xyz.size(0), 1})).to(torch::kCUDA, true).set_requires_grad(true);
  // _max_radii2D = torch::zeros({_xyz.size(0)}).to(torch::kCUDA, true);

  // colors
  auto fused_color = RGB2SH(pcd.gs_rgbs / 255.f);

  // features
  auto features =
      torch::zeros({fused_color.size(0), 3, static_cast<long>(std::pow((_max_sh_degree + 1), 2))}).to(torch::kCUDA);
  features.index_put_({torch::indexing::Slice(), torch::indexing::Slice(torch::indexing::None, 3), 0}, fused_color);
  features.index_put_(
      {torch::indexing::Slice(),
       torch::indexing::Slice(3, torch::indexing::None),
       torch::indexing::Slice(1, torch::indexing::None)},
      0.0);
  _features_dc = features.index({torch::indexing::Slice(), torch::indexing::Slice(), torch::indexing::Slice(0, 1)})
                     .transpose(1, 2)
                     .contiguous()
                     .set_requires_grad(true);
  _features_rest =
      features
          .index({torch::indexing::Slice(), torch::indexing::Slice(), torch::indexing::Slice(1, torch::indexing::None)})
          .transpose(1, 2)
          .contiguous()
          .set_requires_grad(true);
  _segment_ids = torch::full(
      {_xyz.size(0)}, -1, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
  ResetRmgsStableIds(_segment_ids.size(0));
}

/**
 * @brief Setup the Gaussian Model for training
 *
 * This function sets up the Gaussian model for training by initializing several
 * parameters and settings based on the provided OptimizationParameters object.
 *
 * @param params The OptimizationParameters object providing the settings for training
 */
void GaussianModel::CanonicalRefineTrainingSetup(
    const gs::param::OptimizationParameters& params,
    bool optimize_xyz,
    bool optimize_dc,
    bool optimize_sh,
    bool optimize_scale,
    bool optimize_rotation,
    bool optimize_opacity) {
  _rmgs_sparse_optimizer_enabled = false;
  for (auto& state : _rmgs_sparse_adam_states) {
    state = {};
  }

  auto prepare = [](torch::Tensor& tensor, bool enabled) {
    if (tensor.grad().defined()) {
      tensor.mutable_grad() = torch::Tensor();
    }
    tensor.set_requires_grad(enabled);
  };
  prepare(_xyz, optimize_xyz);
  prepare(_features_dc, optimize_dc);
  prepare(_features_rest, optimize_sh);
  prepare(_scaling, optimize_scale);
  prepare(_rotation, optimize_rotation);
  prepare(_opacity, optimize_opacity);

  std::vector<torch::optim::OptimizerParamGroup> groups;
  auto add_group = [&](torch::Tensor& tensor, float learning_rate) {
    groups.emplace_back(
        std::vector<torch::Tensor>{tensor},
        std::make_unique<torch::optim::AdamOptions>(learning_rate));
    static_cast<torch::optim::AdamOptions&>(groups.back().options()).eps(1e-15);
  };
  if (optimize_xyz) add_group(_xyz, params.position_lr_init * _spatial_lr_scale);
  if (optimize_dc) add_group(_features_dc, params.feature_lr);
  if (optimize_sh) add_group(_features_rest, params.feature_lr / 20.f);
  if (optimize_scale) add_group(_scaling, params.scaling_lr * _spatial_lr_scale);
  if (optimize_rotation) add_group(_rotation, params.rotation_lr);
  if (optimize_opacity) add_group(_opacity, params.opacity_lr);
  TORCH_CHECK(!groups.empty(), "canonical refinement requested no trainable parameters");
  _optimizer = std::make_unique<torch::optim::Adam>(
      groups, torch::optim::AdamOptions(0.f).eps(1e-15));
  std::cout << "[RMGS][CANONICAL_REFINE] optimizer groups=" << groups.size()
            << " xyz=" << optimize_xyz
            << " dc=" << optimize_dc
            << " sh=" << optimize_sh
            << " scale=" << optimize_scale
            << " rotation=" << optimize_rotation
            << " opacity=" << optimize_opacity << std::endl;
}

void GaussianModel::Training_setup(const gs::param::OptimizationParameters& params) {
  _rmgs_sparse_optimizer_enabled = false;
  for (auto& state : _rmgs_sparse_adam_states) {
    state = {};
  }
  this->_percent_dense = params.percent_dense;
  // this->_xyz_gradient_accum = torch::zeros({this->_xyz.size(0), 1}).to(torch::kCUDA);
  // this->_denom = torch::zeros({this->_xyz.size(0), 1}).to(torch::kCUDA);

  std::vector<torch::optim::OptimizerParamGroup> optimizer_params_groups;
  optimizer_params_groups.reserve(6);
  optimizer_params_groups.push_back(
      torch::optim::OptimizerParamGroup(
          {_xyz}, std::make_unique<torch::optim::AdamOptions>(params.position_lr_init * this->_spatial_lr_scale)));
  optimizer_params_groups.push_back(
      torch::optim::OptimizerParamGroup(
          {_features_dc}, std::make_unique<torch::optim::AdamOptions>(params.feature_lr)));
  optimizer_params_groups.push_back(
      torch::optim::OptimizerParamGroup(
          {_features_rest}, std::make_unique<torch::optim::AdamOptions>(params.feature_lr / 20.)));
  optimizer_params_groups.push_back(
      torch::optim::OptimizerParamGroup(
          {_scaling}, std::make_unique<torch::optim::AdamOptions>(params.scaling_lr * this->_spatial_lr_scale)));
  optimizer_params_groups.push_back(
      torch::optim::OptimizerParamGroup({_rotation}, std::make_unique<torch::optim::AdamOptions>(params.rotation_lr)));
  optimizer_params_groups.push_back(
      torch::optim::OptimizerParamGroup({_opacity}, std::make_unique<torch::optim::AdamOptions>(params.opacity_lr)));

  static_cast<torch::optim::AdamOptions&>(optimizer_params_groups[0].options()).eps(1e-15);
  static_cast<torch::optim::AdamOptions&>(optimizer_params_groups[1].options()).eps(1e-15);
  static_cast<torch::optim::AdamOptions&>(optimizer_params_groups[2].options()).eps(1e-15);
  static_cast<torch::optim::AdamOptions&>(optimizer_params_groups[3].options()).eps(1e-15);
  static_cast<torch::optim::AdamOptions&>(optimizer_params_groups[4].options()).eps(1e-15);
  static_cast<torch::optim::AdamOptions&>(optimizer_params_groups[5].options()).eps(1e-15);

  _optimizer = std::make_unique<torch::optim::Adam>(optimizer_params_groups, torch::optim::AdamOptions(0.f).eps(1e-15));
}

void GaussianModel::prune_optimizer(
    torch::optim::Adam* optimizer,
    const torch::Tensor& mask,
    torch::Tensor& old_tensor,
    int param_position) {
  auto adamParamStates = std::make_unique<torch::optim::AdamParamState>(
      static_cast<torch::optim::AdamParamState&>(*optimizer->state()[c10::guts::to_string(
          optimizer->param_groups()[param_position].params()[0].unsafeGetTensorImpl())]));
  optimizer->state().erase(
      c10::guts::to_string(optimizer->param_groups()[param_position].params()[0].unsafeGetTensorImpl()));

  adamParamStates->exp_avg(adamParamStates->exp_avg().index_select(0, mask));
  adamParamStates->exp_avg_sq(adamParamStates->exp_avg_sq().index_select(0, mask));

  optimizer->param_groups()[param_position].params()[0] = old_tensor.index_select(0, mask).set_requires_grad(true);
  old_tensor = optimizer->param_groups()[param_position].params()[0];  // update old tensor
  optimizer
      ->state()[c10::guts::to_string(optimizer->param_groups()[param_position].params()[0].unsafeGetTensorImpl())] =
      std::move(adamParamStates);
}

void GaussianModel::cat_tensors_to_optimizer(
    torch::optim::Adam* optimizer,
    torch::Tensor& extension_tensor,
    torch::Tensor& old_tensor,
    int param_position) {
  auto adamParamStates = std::make_unique<torch::optim::AdamParamState>(
      static_cast<torch::optim::AdamParamState&>(*optimizer->state()[c10::guts::to_string(
          optimizer->param_groups()[param_position].params()[0].unsafeGetTensorImpl())]));
  optimizer->state().erase(
      c10::guts::to_string(optimizer->param_groups()[param_position].params()[0].unsafeGetTensorImpl()));

  adamParamStates->exp_avg(torch::cat({adamParamStates->exp_avg(), torch::zeros_like(extension_tensor)}, 0));
  adamParamStates->exp_avg_sq(torch::cat({adamParamStates->exp_avg_sq(), torch::zeros_like(extension_tensor)}, 0));

  optimizer->param_groups()[param_position].params()[0] =
      torch::cat({old_tensor, extension_tensor}, 0).set_requires_grad(true);
  old_tensor = optimizer->param_groups()[param_position].params()[0];
  old_tensor.retain_grad();
  optimizer
      ->state()[c10::guts::to_string(optimizer->param_groups()[param_position].params()[0].unsafeGetTensorImpl())] =
      std::move(adamParamStates);
}

std::vector<std::string> GaussianModel::construct_list_of_attributes() {
  std::vector<std::string> attributes = {"x", "y", "z", "nx", "ny", "nz"};

  for (int i = 0; i < _features_dc.size(1) * _features_dc.size(2); ++i)
    attributes.push_back("f_dc_" + std::to_string(i));

  for (int i = 0; i < _features_rest.size(1) * _features_rest.size(2); ++i)
    attributes.push_back("f_rest_" + std::to_string(i));

  attributes.emplace_back("opacity");

  for (int i = 0; i < _scaling.size(1); ++i)
    attributes.push_back("scale_" + std::to_string(i));

  for (int i = 0; i < _rotation.size(1); ++i)
    attributes.push_back("rot_" + std::to_string(i));

  attributes.emplace_back("segment_id");

  return attributes;
}

void GaussianModel::Save_ply(const std::filesystem::path& file_path, int iteration, bool isLastIteration) {
  // std::cout << "Saving at " << std::to_string(iteration) << " iterations\n";
  auto folder = file_path / ("point_cloud/iteration_" + std::to_string(iteration));
  std::filesystem::create_directories(folder);

  auto xyz = _xyz.cpu().contiguous();
  auto normals = torch::zeros_like(xyz);
  auto f_dc = _features_dc.transpose(1, 2).flatten(1).cpu().contiguous();
  auto f_rest = _features_rest.transpose(1, 2).flatten(1).cpu().contiguous();
  auto opacities = _opacity.cpu();
  auto scale = _scaling.cpu();
  auto rotation = _rotation.cpu();
  auto segment_ids = _segment_ids.to(torch::kFloat32).unsqueeze(1).cpu().contiguous();

  std::vector<torch::Tensor> tensor_attributes = {
      xyz.clone(),
      normals.clone(),
      f_dc.clone(),
      f_rest.clone(),
      opacities.clone(),
      scale.clone(),
      rotation.clone(),
      segment_ids.clone()};
  auto attributes = construct_list_of_attributes();
  std::thread t = std::thread([folder, tensor_attributes, attributes]() {
    Write_output_ply(folder / "point_cloud.ply", tensor_attributes, attributes);
  });

  if (isLastIteration) {
    t.join();
  } else {
    t.detach();
  }
}

void GaussianModel::densification_postfix(
    torch::Tensor& new_xyz,
    torch::Tensor& new_features_dc,
    torch::Tensor& new_features_rest,
    torch::Tensor& new_scaling,
    torch::Tensor& new_rotation,
    torch::Tensor& new_opacity,
    const torch::Tensor& new_segment_ids) {
  cat_tensors_to_optimizer(_optimizer.get(), new_xyz, _xyz, 0);
  cat_tensors_to_optimizer(_optimizer.get(), new_features_dc, _features_dc, 1);
  cat_tensors_to_optimizer(_optimizer.get(), new_features_rest, _features_rest, 2);
  cat_tensors_to_optimizer(_optimizer.get(), new_scaling, _scaling, 3);
  cat_tensors_to_optimizer(_optimizer.get(), new_rotation, _rotation, 4);
  cat_tensors_to_optimizer(_optimizer.get(), new_opacity, _opacity, 5);
  _segment_ids = torch::cat({_segment_ids, new_segment_ids}, 0);
  AppendRmgsStableIds(new_segment_ids.size(0));

  // _xyz_gradient_accum = torch::zeros({_xyz.size(0), 1}).to(torch::kCUDA);
  // _denom = torch::zeros({_xyz.size(0), 1}).to(torch::kCUDA);
  // _max_radii2D = torch::zeros({_xyz.size(0)}).to(torch::kCUDA);
}

void Write_output_ply(
    const std::filesystem::path& file_path,
    const std::vector<torch::Tensor>& tensors,
    const std::vector<std::string>& attribute_names) {
  tinyply::PlyFile plyFile;

  size_t attribute_offset = 0;  // An offset to track the attribute names

  for (size_t i = 0; i < tensors.size(); ++i) {
    // Calculate the number of columns in the tensor.
    size_t columns = tensors[i].size(1);

    std::vector<std::string> current_attributes;
    for (size_t j = 0; j < columns; ++j) {
      current_attributes.push_back(attribute_names[attribute_offset + j]);
    }

    plyFile.add_properties_to_element(
        "vertex",
        current_attributes,
        tinyply::Type::FLOAT32,
        tensors[i].size(0),
        reinterpret_cast<uint8_t*>(tensors[i].data_ptr<float>()),
        tinyply::Type::INVALID,
        0);

    attribute_offset += columns;  // Increase the offset for the next tensor.
  }

  std::filebuf fb;
  fb.open(file_path, std::ios::out | std::ios::binary);
  std::ostream outputStream(&fb);
  plyFile.write(outputStream, true);  // 'true' for binary format
}
