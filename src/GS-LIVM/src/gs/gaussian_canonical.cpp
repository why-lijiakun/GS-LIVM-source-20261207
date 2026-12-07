#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>

#include "gs/gaussian.cuh"

std::vector<rmgs::CanonicalSurfaceRecord> GaussianModel::ExportRmgsCanonicalPlaneRecords() const {
  std::vector<rmgs::CanonicalSurfaceRecord> records;
  if (!_rmgs_plane_indices.defined() || _rmgs_plane_indices.numel() == 0 ||
      !_rmgs_plane_equations.defined() || !_xyz.defined() || !_segment_ids.defined()) {
    return records;
  }
  torch::NoGradGuard no_grad;
  const auto indices_cpu = _rmgs_plane_indices.detach().to(torch::kCPU, torch::kInt64).contiguous();
  const auto equations_cpu = _rmgs_plane_equations.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  const auto xyz_cpu = _xyz.detach().index_select(0, _rmgs_plane_indices)
                           .to(torch::kCPU, torch::kFloat64).contiguous();
  const auto segment_cpu = _segment_ids.detach().index_select(0, _rmgs_plane_indices)
                               .to(torch::kCPU, torch::kInt64).contiguous();
  const auto indices = indices_cpu.accessor<int64_t, 1>();
  const auto equations = equations_cpu.accessor<double, 2>();
  const auto xyz = xyz_cpu.accessor<double, 2>();
  const auto segments = segment_cpu.accessor<int64_t, 1>();
  records.reserve(static_cast<std::size_t>(indices_cpu.numel()));
  for (int64_t row = 0; row < indices_cpu.numel(); ++row) {
    rmgs::CanonicalSurfaceRecord record;
    record.gaussian_index = indices[row];
    record.segment_id = static_cast<int>(segments[row]);
    record.mean = Eigen::Vector3d(xyz[row][0], xyz[row][1], xyz[row][2]);
    record.plane = Eigen::Vector4d(
        equations[row][0], equations[row][1], equations[row][2], equations[row][3]);
    records.push_back(std::move(record));
  }
  return records;
}

int64_t GaussianModel::FuseRmgsCanonicalAppearance(
    const std::vector<rmgs::CanonicalFusionObservation>& observations,
    float fusion_weight) {
  if (observations.empty() || !_features_dc.defined()) {
    return 0;
  }
  const float base_weight = std::clamp(fusion_weight, 0.f, 1.f);
  if (base_weight <= 0.f) {
    return 0;
  }
  struct Accum { Eigen::Vector3d weighted_color = Eigen::Vector3d::Zero(); double weight = 0.0; };
  std::unordered_map<int64_t, Accum> grouped;
  grouped.reserve(observations.size());
  const int64_t count = _features_dc.size(0);
  for (const auto& observation : observations) {
    if (observation.gaussian_index < 0 || observation.gaussian_index >= count ||
        !observation.color.allFinite() || !std::isfinite(observation.confidence)) {
      continue;
    }
    const double w = std::clamp(observation.confidence, 0.0, 1.0);
    if (w <= 0.0) continue;
    auto& accum = grouped[observation.gaussian_index];
    accum.weighted_color += w * observation.color;
    accum.weight += w;
  }
  if (grouped.empty()) return 0;

  std::vector<int64_t> cpu_indices;
  std::vector<float> cpu_rgb;
  cpu_indices.reserve(grouped.size());
  cpu_rgb.reserve(grouped.size() * 3);
  for (const auto& [index, accum] : grouped) {
    if (accum.weight <= 0.0) continue;
    const Eigen::Vector3d color = accum.weighted_color / accum.weight;
    cpu_indices.push_back(index);
    for (int channel = 0; channel < 3; ++channel) {
      cpu_rgb.push_back(static_cast<float>(std::clamp(color[channel], 0.0, 255.0)));
    }
  }
  if (cpu_indices.empty()) return 0;

  torch::NoGradGuard no_grad;
  auto indices = torch::from_blob(
      cpu_indices.data(), {static_cast<int64_t>(cpu_indices.size())},
      torch::TensorOptions().dtype(torch::kInt64)).clone().to(torch::kCUDA, true);
  auto rgb = torch::from_blob(
      cpu_rgb.data(), {static_cast<int64_t>(cpu_indices.size()), 3},
      torch::TensorOptions().dtype(torch::kFloat32)).clone().to(torch::kCUDA, true);
  auto target_dc = RGB2SH(rgb / 255.f).unsqueeze(1);
  auto current_dc = _features_dc.index_select(0, indices);
  auto blended_dc = current_dc.lerp(target_dc, base_weight);
  _features_dc.index_copy_(0, indices, blended_dc);

  if (_rmgs_sparse_optimizer_enabled && _rmgs_sparse_adam_states[1].first_moment.defined()) {
    auto active = indices >= _rmgs_sparse_active_start;
    auto global_active = indices.masked_select(active);
    if (global_active.numel() > 0) {
      auto local = global_active - _rmgs_sparse_active_start;
      _rmgs_sparse_adam_states[1].first_moment.index_fill_(0, local, 0.f);
      _rmgs_sparse_adam_states[1].second_moment.index_fill_(0, local, 0.f);
    }
  }
  return static_cast<int64_t>(cpu_indices.size());
}



int64_t GaussianModel::PruneRmgsGaussianIndices(
    const std::vector<int64_t>& remove_indices) {
  if (remove_indices.empty() || !_xyz.defined() || _xyz.size(0) <= 1) {
    return 0;
  }
  const int64_t count = _xyz.size(0);
  std::vector<int64_t> valid;
  valid.reserve(remove_indices.size());
  for (const int64_t index : remove_indices) {
    if (index >= 0 && index < count) {
      valid.push_back(index);
    }
  }
  if (valid.empty()) {
    return 0;
  }
  std::sort(valid.begin(), valid.end());
  valid.erase(std::unique(valid.begin(), valid.end()), valid.end());
  if (static_cast<int64_t>(valid.size()) >= count) {
    valid.resize(static_cast<std::size_t>(count - 1));
  }
  if (valid.empty()) {
    return 0;
  }

  torch::NoGradGuard no_grad;
  auto remove = torch::from_blob(
      valid.data(),
      {static_cast<int64_t>(valid.size())},
      torch::TensorOptions().dtype(torch::kInt64)).clone().to(_xyz.device(), true);
  auto keep_mask = torch::ones(
      {count}, torch::TensorOptions().dtype(torch::kBool).device(_xyz.device()));
  keep_mask.index_fill_(0, remove, false);
  auto keep_indices = torch::nonzero(keep_mask).view({-1}).to(torch::kInt64).contiguous();
  ApplyPruneIndices(keep_indices);
  return static_cast<int64_t>(valid.size());
}
