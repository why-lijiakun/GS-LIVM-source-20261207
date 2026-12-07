/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <torch/extension.h>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include "cuda_rasterizer/config.h"
#include "cuda_rasterizer/rasterizer.h"

/**
 * 创建一个用于动态调整张量大小的函数对象
 * 
 * @param t 张量的引用，用于在创建的函数对象内部进行大小调整操作
 * @return 返回一个函数对象，该对象接受一个大小参数N，并返回调整大小后的张量的指针
 * 
 * 该函数创建了一个lambda表达式，该表达式捕获了一个张量的引用，并返回一个函数对象
 * 返回的函数对象可以根据参数N调整张量的大小，并返回调整大小后的张量的指针
 */
std::function<char*(size_t N)> resizeFunctional(torch::Tensor& t) {
  auto lambda = [&t](size_t N) {
    // 调整张量大小
    t.resize_({(long long)N});
    // 返回调整大小后的张量的指针
    return reinterpret_cast<char*>(t.contiguous().data_ptr());
  };
  return lambda;
}

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansCUDA(
    const torch::Tensor& background,
    const torch::Tensor& means3D,
    const torch::Tensor& colors,
    const torch::Tensor& opacity,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    const float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    const float tan_fovx,
    const float tan_fovy,
    const int image_height,
    const int image_width,
    const torch::Tensor& sh,
    const int degree,
    const torch::Tensor& campos,
    const bool prefiltered,
    const bool debug,
    const torch::Tensor& layer_reference_depth,
    const float layer_threshold_m) {
  if (means3D.ndimension() != 2 || means3D.size(1) != 3) {
    AT_ERROR("means3D must have dimensions (num_points, 3)");
  }

  const int P = means3D.size(0);
  const int H = image_height;
  const int W = image_width;

  auto int_opts = means3D.options().dtype(torch::kInt32);
  auto float_opts = means3D.options().dtype(torch::kFloat32);

  torch::Tensor out_color = torch::full({NUM_CHANNELS, H, W}, 0.0, float_opts);
  torch::Tensor out_depth = torch::full({1, H, W}, 0.0, float_opts);
  torch::Tensor out_acc = torch::full({1, H, W}, 0.0, float_opts);
  torch::Tensor out_main_gaussian_id = torch::full({1, H, W}, -1, int_opts);
  torch::Tensor out_main_contribution = torch::zeros({1, H, W}, float_opts);
  torch::Tensor out_layer_mass = torch::zeros({3, H, W}, float_opts);
  torch::Tensor out_layer_depth_moment = torch::zeros({3, H, W}, float_opts);
  torch::Tensor out_layer_main_gaussian_id = torch::full({3, H, W}, -1, int_opts);
  torch::Tensor out_layer_main_contribution = torch::zeros({3, H, W}, float_opts);
  torch::Tensor radii = torch::full({P}, 0, means3D.options().dtype(torch::kInt32));

  torch::Device device(torch::kCUDA);
  torch::TensorOptions options(torch::kByte);
  torch::Tensor geomBuffer = torch::empty({0}, options.device(device));
  torch::Tensor binningBuffer = torch::empty({0}, options.device(device));
  torch::Tensor imgBuffer = torch::empty({0}, options.device(device));
  std::function<char*(size_t)> geomFunc = resizeFunctional(geomBuffer);
  std::function<char*(size_t)> binningFunc = resizeFunctional(binningBuffer);
  std::function<char*(size_t)> imgFunc = resizeFunctional(imgBuffer);

  const bool have_layer_reference =
      layer_reference_depth.defined() && layer_reference_depth.numel() == H * W;
  torch::Tensor layer_reference_cuda;
  if (have_layer_reference) {
    layer_reference_cuda = layer_reference_depth.to(means3D.device(), torch::kFloat32).contiguous();
  }

  int rendered = 0;
  if (P != 0) {
    int M = 0;
    if (sh.size(0) != 0) {
      M = sh.size(1);
    }

    rendered = CudaRasterizer::Rasterizer::forward(
        geomFunc,
        binningFunc,
        imgFunc,
        P,
        degree,
        M,
        background.contiguous().data<float>(),
        W,
        H,
        means3D.contiguous().data<float>(),
        sh.contiguous().data_ptr<float>(),
        colors.contiguous().data<float>(),
        opacity.contiguous().data<float>(),
        scales.contiguous().data_ptr<float>(),
        scale_modifier,
        rotations.contiguous().data_ptr<float>(),
        cov3D_precomp.contiguous().data<float>(),
        viewmatrix.contiguous().data<float>(),
        projmatrix.contiguous().data<float>(),
        campos.contiguous().data<float>(),
        tan_fovx,
        tan_fovy,
        prefiltered,
        out_color.contiguous().data<float>(),
        out_depth.contiguous().data<float>(),
        out_acc.contiguous().data<float>(),
        out_main_gaussian_id.contiguous().data<int>(),
        out_main_contribution.contiguous().data<float>(),
        have_layer_reference ? layer_reference_cuda.data_ptr<float>() : nullptr,
        layer_threshold_m,
        out_layer_mass.contiguous().data<float>(),
        out_layer_depth_moment.contiguous().data<float>(),
        out_layer_main_gaussian_id.contiguous().data<int>(),
        out_layer_main_contribution.contiguous().data<float>(),
        radii.contiguous().data<int>(),
        debug);
  }
  return std::make_tuple(
      rendered, out_color, out_depth, out_acc, radii, geomBuffer, binningBuffer, imgBuffer,
      out_main_gaussian_id, out_main_contribution, out_layer_mass, out_layer_depth_moment,
      out_layer_main_gaussian_id, out_layer_main_contribution);
}

std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor>
RasterizeGaussiansBackwardCUDA(
    const torch::Tensor& background,
    const torch::Tensor& means3D,
    const torch::Tensor& radii,
    const torch::Tensor& colors,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    const float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    const float tan_fovx,
    const float tan_fovy,
    const torch::Tensor& dL_dout_color,
    const torch::Tensor& dL_dout_depth,
    const torch::Tensor& dL_dout_acc,
    const torch::Tensor& sh,
    const int degree,
    const torch::Tensor& campos,
    const torch::Tensor& geomBuffer,
    const int R,
    const torch::Tensor& binningBuffer,
    const torch::Tensor& imageBuffer,
    const bool debug) {
  const int P = means3D.size(0);
  const int H = dL_dout_color.size(1);
  const int W = dL_dout_color.size(2);

  int M = 0;
  if (sh.size(0) != 0) {
    M = sh.size(1);
  }

  torch::Tensor dL_dmeans3D = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_dmeans2D = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_dcolors = torch::zeros({P, NUM_CHANNELS}, means3D.options());
  torch::Tensor dL_dconic = torch::zeros({P, 2, 2}, means3D.options());
  torch::Tensor dL_dopacity = torch::zeros({P, 1}, means3D.options());
  torch::Tensor dL_ddepth_gaussian = torch::zeros({P}, means3D.options());
  torch::Tensor dL_dcov3D = torch::zeros({P, 6}, means3D.options());
  torch::Tensor dL_dsh = torch::zeros({P, M, 3}, means3D.options());
  torch::Tensor dL_dscales = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_drotations = torch::zeros({P, 4}, means3D.options());

  if (P != 0) {
    CudaRasterizer::Rasterizer::backward(
        P,
        degree,
        M,
        R,
        background.contiguous().data<float>(),
        W,
        H,
        means3D.contiguous().data<float>(),
        sh.contiguous().data<float>(),
        colors.contiguous().data<float>(),
        scales.data_ptr<float>(),
        scale_modifier,
        rotations.data_ptr<float>(),
        cov3D_precomp.contiguous().data<float>(),
        viewmatrix.contiguous().data<float>(),
        projmatrix.contiguous().data<float>(),
        campos.contiguous().data<float>(),
        tan_fovx,
        tan_fovy,
        radii.contiguous().data<int>(),
        reinterpret_cast<char*>(geomBuffer.contiguous().data_ptr()),
        reinterpret_cast<char*>(binningBuffer.contiguous().data_ptr()),
        reinterpret_cast<char*>(imageBuffer.contiguous().data_ptr()),
        dL_dout_color.contiguous().data<float>(),
        dL_dout_depth.contiguous().data<float>(),
        dL_dout_acc.contiguous().data<float>(),
        dL_dmeans2D.contiguous().data<float>(),
        dL_dconic.contiguous().data<float>(),
        dL_dopacity.contiguous().data<float>(),
        dL_dcolors.contiguous().data<float>(),
        dL_ddepth_gaussian.contiguous().data<float>(),
        dL_dmeans3D.contiguous().data<float>(),
        dL_dcov3D.contiguous().data<float>(),
        dL_dsh.contiguous().data<float>(),
        dL_dscales.contiguous().data<float>(),
        dL_drotations.contiguous().data<float>(),
        debug);
  }

  return std::make_tuple(
      dL_dmeans2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_dsh, dL_dscales, dL_drotations);
}

torch::Tensor markVisible(torch::Tensor& means3D, torch::Tensor& viewmatrix, torch::Tensor& projmatrix) {
  const int P = means3D.size(0);

  torch::Tensor present = torch::full({P}, false, means3D.options().dtype(at::kBool));

  if (P != 0) {
    CudaRasterizer::Rasterizer::markVisible(
        P,
        means3D.contiguous().data<float>(),
        viewmatrix.contiguous().data<float>(),
        projmatrix.contiguous().data<float>(),
        present.contiguous().data<bool>());
  }

  return present;
}
