#pragma once

#include <torch/torch.h>

namespace rmgs {

struct GaussianTensorBatch {
  torch::Tensor xyz;          // [N, 3], world-frame means
  torch::Tensor rgb;          // [N, 3], values in [0, 255]
  torch::Tensor log_scaling;  // [N, 3]
  torch::Tensor rotation;     // [N, 4], quaternion in wxyz order
  torch::Tensor opacity;      // [N, 1], probability in (0, 1)
  torch::Tensor sh_rest;      // [N, (degree + 1)^2 - 1, 3]
  torch::Tensor segment_ids;  // [N], int64
  // Training-only LiDAR plane prior. plane_equation is [nx, ny, nz, d]
  // in world coordinates and plane_valid marks rows backed by a reliable
  // PCA plane. These are not written to the final PLY.
  torch::Tensor plane_equation;     // [N, 4], float32
  torch::Tensor plane_normal_sigma; // [N], float32 target meters
  torch::Tensor plane_valid;        // [N], bool

  int64_t size() const {
    return xyz.defined() && xyz.dim() > 0 ? xyz.size(0) : 0;
  }
};

}  // namespace rmgs
