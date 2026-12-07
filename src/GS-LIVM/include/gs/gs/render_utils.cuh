// Copyright (c) 2023 Janusch Patas.
// All rights reserved. Derived from 3D Gaussian Splatting for Real-Time Radiance Field Rendering software by Inria and MPII.
#pragma once

#include <torch/torch.h>
#include <cmath>
#include "camera.cuh"
#include "gaussian.cuh"
#include "parameters.cuh"
#include "rasterizer.cuh"
#include "sh_utils.cuh"

inline std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> render(
    Camera& viewpoint_camera,
    std::unique_ptr<GaussianModel>& gaussianModel,
    torch::Tensor& bg_color,
    float scaling_modifier = 1.0,
    torch::Tensor override_color = torch::empty({}),
    torch::Tensor* visibility_filter = nullptr,
    torch::Tensor primitive_filter = torch::Tensor(),
    torch::Tensor primitive_opacity_weight = torch::Tensor(),
    int64_t primitive_prefix_count = -1,
    torch::Tensor* radii_output = nullptr,
    torch::Tensor* main_gaussian_id_output = nullptr,
    torch::Tensor* main_gaussian_contribution_output = nullptr,
    torch::Tensor layer_reference_depth = torch::Tensor(),
    float layer_threshold_m = 0.12f,
    torch::Tensor* layer_mass_output = nullptr,
    torch::Tensor* layer_main_gaussian_id_output = nullptr,
    torch::Tensor* layer_main_contribution_output = nullptr,
    torch::Tensor* layer_depth_moment_output = nullptr) {
  // Ensure background tensor (bg_color) is on GPU!
  bg_color = bg_color.to(torch::kCUDA);

  // Set up rasterization configuration
  GaussianRasterizationSettings raster_settings = {
      .image_height = static_cast<int>(viewpoint_camera.Get_image_height()),
      .image_width = static_cast<int>(viewpoint_camera.Get_image_width()),
      .tanfovx = std::tan(viewpoint_camera.Get_FoVx() * 0.5f),
      .tanfovy = std::tan(viewpoint_camera.Get_FoVy() * 0.5f),
      .bg = bg_color,
      .scale_modifier = scaling_modifier,
      .viewmatrix = viewpoint_camera.Get_world_view_transform(),
      .projmatrix = viewpoint_camera.Get_full_proj_transform(),
      .sh_degree = gaussianModel->Get_max_sh_degree(),
      .camera_center = viewpoint_camera.Get_camera_center(),
      .prefiltered = false};

  GaussianRasterizer rasterizer = GaussianRasterizer(raster_settings);

  auto means3D = gaussianModel->Get_xyz();
  auto opacity = gaussianModel->Get_opacity();
  auto scales = gaussianModel->Get_scaling();
  auto rotations = gaussianModel->Get_rotation();
  auto shs = gaussianModel->Get_features();
  const int64_t full_primitive_count = means3D.size(0);
  const bool prefix_limited =
      primitive_prefix_count >= 0 && primitive_prefix_count < full_primitive_count;
  if (prefix_limited) {
    const int64_t count = std::max<int64_t>(0, primitive_prefix_count);
    means3D = means3D.slice(0, 0, count);
    opacity = opacity.slice(0, 0, count);
    scales = scales.slice(0, 0, count);
    rotations = rotations.slice(0, 0, count);
    shs = shs.slice(0, 0, count);
    if (primitive_filter.defined() && primitive_filter.numel() == full_primitive_count) {
      primitive_filter = primitive_filter.slice(0, 0, count);
    }
    if (primitive_opacity_weight.defined() &&
        primitive_opacity_weight.numel() == full_primitive_count) {
      primitive_opacity_weight = primitive_opacity_weight.slice(0, 0, count);
    }
  }
  torch::Tensor selected_indices;
  const bool filtered = primitive_filter.defined() && primitive_filter.numel() > 0;
  if (filtered) {
    TORCH_CHECK(primitive_filter.numel() == means3D.size(0),
                "primitive filter must have one entry per Gaussian");
    selected_indices = torch::nonzero(
        primitive_filter.to(means3D.device(), torch::kBool)).view({-1});
    means3D = means3D.index_select(0, selected_indices);
    opacity = opacity.index_select(0, selected_indices);
    scales = scales.index_select(0, selected_indices);
    rotations = rotations.index_select(0, selected_indices);
    shs = shs.index_select(0, selected_indices);
  }
  if (primitive_opacity_weight.defined() && primitive_opacity_weight.numel() > 0) {
    TORCH_CHECK(primitive_opacity_weight.numel() == gaussianModel->Get_xyz().size(0),
                "opacity weights must have one entry per Gaussian");
    auto weights = primitive_opacity_weight.to(opacity.device(), opacity.dtype()).view({-1, 1});
    if (filtered) {
      weights = weights.index_select(0, selected_indices);
    }
    opacity = opacity * weights;
  }
  auto means2D = torch::zeros_like(means3D).requires_grad_(true);
  means2D.retain_grad();

  auto cov3D_precomp = torch::Tensor();
  torch::Tensor colors_precomp = torch::Tensor();

  torch::cuda::synchronize();

  // Rasterize visible Gaussians to image, obtain their radii (on screen).
  torch::Tensor color;
  torch::Tensor radii;
  torch::Tensor depth;
  torch::Tensor depth_acc;
  torch::Tensor main_gaussian_id;
  torch::Tensor main_gaussian_contribution;
  torch::Tensor layer_mass;
  torch::Tensor layer_depth_moment;
  torch::Tensor layer_main_gaussian_id;
  torch::Tensor layer_main_contribution;
  const bool depth_layer_analysis =
      layer_reference_depth.defined() && layer_reference_depth.numel() > 0 &&
      (layer_mass_output != nullptr || layer_main_gaussian_id_output != nullptr ||
       layer_main_contribution_output != nullptr || layer_depth_moment_output != nullptr);
  if (depth_layer_analysis) {
    // The direct diagnostic CUDA path bypasses GaussianRasterizer::forward(),
    // so define its optional tensors locally. Do not mutate the standard path:
    // it relies on undefined tensors to enforce SH-vs-precomputed-color semantics.
    auto direct_colors_precomp = colors_precomp;
    auto direct_cov3D_precomp = cov3D_precomp;
    if (!direct_colors_precomp.defined()) {
      direct_colors_precomp = torch::empty({0}, means3D.options());
    }
    if (!direct_cov3D_precomp.defined()) {
      direct_cov3D_precomp = torch::empty({0}, means3D.options());
    }
    auto [num_rendered, color_raw, depth_raw, acc_raw, radii_raw, geom_buffer,
          binning_buffer, img_buffer, main_id_raw, main_contribution_raw, layer_mass_raw,
          layer_depth_moment_raw, layer_main_id_raw, layer_main_contribution_raw] =
        RasterizeGaussiansCUDA(
            bg_color, means3D, direct_colors_precomp, opacity, scales, rotations,
            scaling_modifier, direct_cov3D_precomp, raster_settings.viewmatrix,
            raster_settings.projmatrix, raster_settings.tanfovx, raster_settings.tanfovy,
            raster_settings.image_height, raster_settings.image_width, shs,
            raster_settings.sh_degree, raster_settings.camera_center,
            raster_settings.prefiltered, false, layer_reference_depth, layer_threshold_m);
    (void)num_rendered;
    (void)geom_buffer;
    (void)binning_buffer;
    (void)img_buffer;
    color = color_raw;
    radii = radii_raw;
    depth = depth_raw;
    depth_acc = acc_raw;
    main_gaussian_id = main_id_raw;
    main_gaussian_contribution = main_contribution_raw;
    layer_mass = layer_mass_raw;
    layer_depth_moment = layer_depth_moment_raw;
    layer_main_gaussian_id = layer_main_id_raw;
    layer_main_contribution = layer_main_contribution_raw;
  } else {
    auto standard =
        rasterizer.forward(means3D, means2D, opacity, shs, colors_precomp, scales, rotations, cov3D_precomp);
    color = std::get<0>(standard);
    radii = std::get<1>(standard);
    depth = std::get<2>(standard);
    depth_acc = std::get<3>(standard);
    main_gaussian_id = std::get<4>(standard);
    main_gaussian_contribution = std::get<5>(standard);
  }
  if (visibility_filter != nullptr) {
    if (!filtered && !prefix_limited) {
      *visibility_filter = radii > 0;
    } else {
      auto full_visibility = torch::zeros(
          {full_primitive_count},
          torch::TensorOptions().dtype(torch::kBool).device(radii.device()));
      if (filtered) {
        full_visibility.index_put_({selected_indices}, radii > 0);
      } else {
        full_visibility.slice(0, 0, primitive_prefix_count).copy_(radii > 0);
      }
      *visibility_filter = full_visibility;
    }
  }
  if (radii_output != nullptr) {
    if (!filtered && !prefix_limited) {
      *radii_output = radii;
    } else {
      auto full_radii = torch::zeros(
          {full_primitive_count}, radii.options());
      if (filtered) {
        full_radii.index_put_({selected_indices}, radii);
      } else {
        full_radii.slice(0, 0, primitive_prefix_count).copy_(radii);
      }
      *radii_output = full_radii;
    }
  }

  if (layer_mass_output != nullptr && layer_mass.defined()) {
    *layer_mass_output = layer_mass;
  }
  if (layer_depth_moment_output != nullptr && layer_depth_moment.defined()) {
    *layer_depth_moment_output = layer_depth_moment;
  }
  if (layer_main_contribution_output != nullptr && layer_main_contribution.defined()) {
    *layer_main_contribution_output = layer_main_contribution;
  }

  if (main_gaussian_contribution_output != nullptr) {
    // Per-pixel alpha*T weight of the dominant primitive. This is already
    // image-space and requires no primitive-index remapping.
    *main_gaussian_contribution_output = main_gaussian_contribution;
  }

  if (main_gaussian_id_output != nullptr) {
    // Rasterizer IDs are local to the primitive tensor handed to CUDA.
    // Convert them back to full-model indices so mapping/lifecycle code can
    // safely consume the result even when a render uses a primitive filter.
    auto local_ids = main_gaussian_id.to(torch::kInt64);
    if (filtered) {
      auto flat_local = local_ids.reshape({-1});
      auto valid = flat_local >= 0;
      auto flat_global = torch::full_like(flat_local, -1);
      auto valid_local = flat_local.masked_select(valid);
      if (valid_local.numel() > 0) {
        auto global_ids = selected_indices.index_select(0, valid_local);
        flat_global.masked_scatter_(valid, global_ids);
      }
      *main_gaussian_id_output = flat_global.reshape_as(local_ids);
    } else {
      // Prefix rendering preserves the original zero-based indices, so no
      // remapping is required in the prefix-limited case.
      *main_gaussian_id_output = local_ids;
    }
  }

  if (layer_main_gaussian_id_output != nullptr && layer_main_gaussian_id.defined()) {
    auto local_layer_ids = layer_main_gaussian_id.to(torch::kInt64);
    if (filtered) {
      auto flat_local = local_layer_ids.reshape({-1});
      auto valid = flat_local >= 0;
      auto flat_global = torch::full_like(flat_local, -1);
      auto valid_local = flat_local.masked_select(valid);
      if (valid_local.numel() > 0) {
        auto global_ids = selected_indices.index_select(0, valid_local);
        flat_global.masked_scatter_(valid, global_ids);
      }
      *layer_main_gaussian_id_output = flat_global.reshape_as(local_layer_ids);
    } else {
      *layer_main_gaussian_id_output = local_layer_ids;
    }
  }

  return {color, depth, depth_acc};
}
