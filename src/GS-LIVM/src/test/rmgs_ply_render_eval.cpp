#include "gs/gaussian.cuh"
#include "gs/render_utils.cuh"
#include "gs/loss_utils.cuh"
#include "rmgs/gaussian_tensor_batch.hpp"

#include <Eigen/Core>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <torch/torch.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr float kShC0 = 0.28209479177387814f;

struct Options {
  std::filesystem::path ply;
  std::filesystem::path supervision_dir;
  std::filesystem::path output_dir;
  float scale_multiplier = 1.f;
  float major_axis_multiplier = 1.f;
  float opacity_multiplier = 1.f;
  int max_frames = 0;
  int stride = 1;
  int segment_window_back = -1;
  int segment_window_forward = -1;
  int local_owner_window = -1;
  float local_owner_radius = -1.f;
  float segment_opacity_tau = -1.f;
  float segment_opacity_floor = 0.f;
  int prefix_margin = -1;
  std::filesystem::path selective_prefix_segments;
  bool ignore_embedded_selective_prefix = false;
  std::filesystem::path route_reference_dir;
  float route_lookahead_m = 4.f;
  bool empty_cache_per_frame = true;
  int refine_iterations = 0;
  float refine_position_lr = 0.f;
  float refine_feature_lr = 0.001f;
  float refine_opacity_lr = 0.025f;
  float refine_scaling_lr = 0.0025f;
  float refine_rotation_lr = 0.0025f;
  float refine_lambda_dssim = 0.2f;
  float refine_hard_pixel_weight = 0.f;
  float refine_hard_pixel_scale = 0.08f;
  float refine_mse_weight = 0.f;
  bool refine_sparse_visibility_ba = false;
  float refine_sparse_min_gradient_l1 = 0.f;
  int refine_batch_size = 1;
  // V110-H: optional TRAINING-only causal route-teacher distillation.
  float refine_route_teacher_weight = 0.f;
  int refine_route_teacher_prefix_margin = -1;
  float refine_route_teacher_min_gain = 0.f;
  bool refine_optimize_xyz = false;
  bool refine_optimize_scale = false;
  bool refine_optimize_rotation = false;
  int refine_log_every = 25;
  int refine_seed = 12345;
  std::string refine_active_segments;
  int refine_active_segment_radius = 0;
  std::int64_t refine_active_index_start = -1;
  std::int64_t refine_active_index_end = -1;
  std::filesystem::path visibility_counts_output;
  std::filesystem::path auxiliary_output_dir;
  std::filesystem::path gaussian_diagnostic_dir;
};

struct PlyLayout {
  std::uint64_t vertex_count = 0;
  std::vector<std::string> properties;
};

struct CameraMetadata {
  int frame_index = 0;
  int segment_id = -1;
  int width = 0;
  int height = 0;
  float fx = 0.f;
  float fy = 0.f;
  float cx = 0.f;
  float cy = 0.f;
  Eigen::Matrix4f pose_world_camera = Eigen::Matrix4f::Identity();
};

Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    auto value = [&]() -> std::string {
      if (++index >= argc) {
        throw std::runtime_error("missing value after " + argument);
      }
      return argv[index];
    };
    if (argument == "--ply") {
      options.ply = value();
    } else if (argument == "--supervision-dir") {
      options.supervision_dir = value();
    } else if (argument == "--output-dir") {
      options.output_dir = value();
    } else if (argument == "--scale-multiplier") {
      options.scale_multiplier = std::stof(value());
    } else if (argument == "--opacity-multiplier") {
      options.opacity_multiplier = std::stof(value());
    } else if (argument == "--major-axis-multiplier") {
      options.major_axis_multiplier = std::stof(value());
    } else if (argument == "--max-frames") {
      options.max_frames = std::stoi(value());
    } else if (argument == "--stride") {
      options.stride = std::stoi(value());
    } else if (argument == "--segment-window-back") {
      options.segment_window_back = std::stoi(value());
    } else if (argument == "--segment-window-forward") {
      options.segment_window_forward = std::stoi(value());
    } else if (argument == "--local-owner-window") {
      options.local_owner_window = std::stoi(value());
    } else if (argument == "--local-owner-radius") {
      options.local_owner_radius = std::stof(value());
    } else if (argument == "--segment-opacity-tau") {
      options.segment_opacity_tau = std::stof(value());
    } else if (argument == "--segment-opacity-floor") {
      options.segment_opacity_floor = std::stof(value());
    } else if (argument == "--prefix-margin") {
      options.prefix_margin = std::stoi(value());
    } else if (argument == "--selective-prefix-segments") {
      options.selective_prefix_segments = value();
    } else if (argument == "--ignore-embedded-selective-prefix") {
      const std::string enabled = value();
      options.ignore_embedded_selective_prefix =
          enabled == "1" || enabled == "true" || enabled == "TRUE";
    } else if (argument == "--route-reference-dir") {
      options.route_reference_dir = value();
    } else if (argument == "--route-lookahead-m") {
      options.route_lookahead_m = std::stof(value());
    } else if (argument == "--empty-cache-per-frame") {
      const std::string enabled = value();
      options.empty_cache_per_frame =
          enabled == "1" || enabled == "true" || enabled == "TRUE" || enabled == "on";
    } else if (argument == "--refine-iterations") {
      options.refine_iterations = std::stoi(value());
    } else if (argument == "--refine-position-lr") {
      options.refine_position_lr = std::stof(value());
    } else if (argument == "--refine-feature-lr") {
      options.refine_feature_lr = std::stof(value());
    } else if (argument == "--refine-opacity-lr") {
      options.refine_opacity_lr = std::stof(value());
    } else if (argument == "--refine-scaling-lr") {
      options.refine_scaling_lr = std::stof(value());
    } else if (argument == "--refine-rotation-lr") {
      options.refine_rotation_lr = std::stof(value());
    } else if (argument == "--refine-lambda-dssim") {
      options.refine_lambda_dssim = std::stof(value());
    } else if (argument == "--refine-hard-pixel-weight") {
      options.refine_hard_pixel_weight = std::stof(value());
    } else if (argument == "--refine-hard-pixel-scale") {
      options.refine_hard_pixel_scale = std::stof(value());
    } else if (argument == "--refine-mse-weight") {
      options.refine_mse_weight = std::stof(value());
    } else if (argument == "--refine-sparse-visibility-ba") {
      const std::string enabled = value();
      options.refine_sparse_visibility_ba =
          enabled == "1" || enabled == "true" || enabled == "TRUE" || enabled == "on";
    } else if (argument == "--refine-sparse-min-gradient-l1") {
      options.refine_sparse_min_gradient_l1 = std::stof(value());
    } else if (argument == "--refine-batch-size") {
      options.refine_batch_size = std::stoi(value());
    } else if (argument == "--refine-route-teacher-weight") {
      options.refine_route_teacher_weight = std::stof(value());
    } else if (argument == "--refine-route-teacher-prefix-margin") {
      options.refine_route_teacher_prefix_margin = std::stoi(value());
    } else if (argument == "--refine-route-teacher-min-gain") {
      options.refine_route_teacher_min_gain = std::stof(value());
    } else if (argument == "--refine-optimize-xyz") {
      const std::string enabled = value();
      options.refine_optimize_xyz =
          enabled == "1" || enabled == "true" || enabled == "TRUE" || enabled == "on";
    } else if (argument == "--refine-optimize-scale") {
      const std::string enabled = value();
      options.refine_optimize_scale =
          enabled == "1" || enabled == "true" || enabled == "TRUE" || enabled == "on";
    } else if (argument == "--refine-optimize-rotation") {
      const std::string enabled = value();
      options.refine_optimize_rotation =
          enabled == "1" || enabled == "true" || enabled == "TRUE" || enabled == "on";
    } else if (argument == "--refine-log-every") {
      options.refine_log_every = std::stoi(value());
    } else if (argument == "--refine-seed") {
      options.refine_seed = std::stoi(value());
    } else if (argument == "--refine-active-segments") {
      options.refine_active_segments = value();
    } else if (argument == "--refine-active-segment-radius") {
      options.refine_active_segment_radius = std::stoi(value());
    } else if (argument == "--refine-active-index-start") {
      options.refine_active_index_start = std::stoll(value());
    } else if (argument == "--refine-active-index-end") {
      options.refine_active_index_end = std::stoll(value());
    } else if (argument == "--visibility-counts-output") {
      options.visibility_counts_output = value();
    } else if (argument == "--auxiliary-output-dir") {
      options.auxiliary_output_dir = value();
    } else if (argument == "--gaussian-diagnostic-dir") {
      options.gaussian_diagnostic_dir = value();
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }
  if (options.ply.empty() || options.supervision_dir.empty() || options.output_dir.empty()) {
    throw std::runtime_error(
        "required: --ply FILE --supervision-dir DIR --output-dir DIR");
  }
  if (options.scale_multiplier <= 0.f || options.major_axis_multiplier <= 0.f ||
      options.opacity_multiplier <= 0.f || options.stride <= 0 || options.max_frames < 0 ||
      options.route_lookahead_m < 0.f || options.refine_iterations < 0 ||
      options.refine_position_lr < 0.f || options.refine_feature_lr < 0.f || options.refine_opacity_lr < 0.f ||
      options.refine_scaling_lr < 0.f || options.refine_rotation_lr < 0.f ||
      options.refine_lambda_dssim < 0.f || options.refine_lambda_dssim > 1.f ||
      options.refine_route_teacher_weight < 0.f || options.refine_route_teacher_min_gain < 0.f ||
      options.refine_sparse_min_gradient_l1 < 0.f || options.refine_batch_size <= 0 ||
      options.refine_log_every <= 0 || options.refine_active_segment_radius < 0) {
    throw std::runtime_error(
        "multipliers and stride must be positive; max frames/lookahead cannot be negative");
  }
  return options;
}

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
      if (type != "float" && type != "float32") {
        throw std::runtime_error("renderer expects float PLY vertex properties");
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
  const auto found = std::find(layout.properties.begin(), layout.properties.end(), name);
  if (found == layout.properties.end()) {
    throw std::runtime_error("PLY is missing property: " + name);
  }
  return static_cast<int>(std::distance(layout.properties.begin(), found));
}

rmgs::GaussianTensorBatch LoadPly(const Options& options) {
  std::ifstream stream(options.ply, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("cannot open PLY: " + options.ply.string());
  }
  const PlyLayout layout = ReadPlyHeader(stream);
  const int x = PropertyIndex(layout, "x");
  const int f_dc = PropertyIndex(layout, "f_dc_0");
  const int opacity = PropertyIndex(layout, "opacity");
  const int scale = PropertyIndex(layout, "scale_0");
  const int rotation = PropertyIndex(layout, "rot_0");
  const int segment = PropertyIndex(layout, "segment_id");
  std::vector<int> f_rest(45);
  for (int coefficient = 0; coefficient < 45; ++coefficient) {
    f_rest[coefficient] = PropertyIndex(layout, "f_rest_" + std::to_string(coefficient));
  }

  const std::int64_t count = static_cast<std::int64_t>(layout.vertex_count);
  std::vector<float> xyz(count * 3);
  std::vector<float> rgb(count * 3);
  std::vector<float> log_scaling(count * 3);
  std::vector<float> rotations(count * 4);
  std::vector<float> opacities(count);
  std::vector<float> sh_rest(count * 15 * 3);
  std::vector<std::int64_t> segment_ids(count);
  std::vector<float> row(layout.properties.size());
  for (std::int64_t vertex = 0; vertex < count; ++vertex) {
    stream.read(
        reinterpret_cast<char*>(row.data()),
        static_cast<std::streamsize>(row.size() * sizeof(float)));
    if (!stream) {
      throw std::runtime_error("PLY ended before all vertices were read");
    }
    for (int axis = 0; axis < 3; ++axis) {
      xyz[vertex * 3 + axis] = row[x + axis];
      rgb[vertex * 3 + axis] = (row[f_dc + axis] * kShC0 + 0.5f) * 255.f;
      log_scaling[vertex * 3 + axis] = row[scale + axis];
    }
    const auto largest_axis = std::max_element(
        log_scaling.begin() + vertex * 3,
        log_scaling.begin() + vertex * 3 + 3);
    *largest_axis += std::log(options.major_axis_multiplier);
    for (int component = 0; component < 4; ++component) {
      rotations[vertex * 4 + component] = row[rotation + component];
    }
    const float probability = 1.f / (1.f + std::exp(-row[opacity]));
    opacities[vertex] = std::clamp(
        probability * options.opacity_multiplier, 1e-4f, 1.f - 1e-4f);
    for (int channel = 0; channel < 3; ++channel) {
      for (int coefficient = 0; coefficient < 15; ++coefficient) {
        sh_rest[(vertex * 15 + coefficient) * 3 + channel] =
            row[f_rest[channel * 15 + coefficient]];
      }
    }
    segment_ids[vertex] = static_cast<std::int64_t>(std::llround(row[segment]));
  }

  rmgs::GaussianTensorBatch batch;
  batch.xyz = torch::from_blob(xyz.data(), {count, 3}, torch::kFloat32).clone();
  batch.rgb = torch::from_blob(rgb.data(), {count, 3}, torch::kFloat32).clone();
  batch.log_scaling =
      torch::from_blob(log_scaling.data(), {count, 3}, torch::kFloat32).clone();
  batch.rotation =
      torch::from_blob(rotations.data(), {count, 4}, torch::kFloat32).clone();
  batch.opacity =
      torch::from_blob(opacities.data(), {count, 1}, torch::kFloat32).clone();
  batch.sh_rest =
      torch::from_blob(sh_rest.data(), {count, 15, 3}, torch::kFloat32).clone();
  batch.segment_ids =
      torch::from_blob(segment_ids.data(), {count}, torch::kInt64).clone();
  return batch;
}

CameraMetadata LoadMetadata(const std::filesystem::path& path) {
  std::ifstream stream(path);
  if (!stream) {
    throw std::runtime_error("cannot open camera metadata: " + path.string());
  }
  std::map<std::string, std::string> values;
  std::string line;
  while (std::getline(stream, line)) {
    const std::size_t separator = line.find('=');
    if (separator != std::string::npos) {
      values[line.substr(0, separator)] = line.substr(separator + 1);
    }
  }
  CameraMetadata metadata;
  metadata.frame_index = std::stoi(values.at("frame_index"));
  const auto segment_found = values.find("segment_id");
  if (segment_found != values.end()) {
    metadata.segment_id = std::stoi(segment_found->second);
  }
  metadata.width = std::stoi(values.at("width"));
  metadata.height = std::stoi(values.at("height"));
  metadata.fx = std::stof(values.at("fx"));
  metadata.fy = std::stof(values.at("fy"));
  metadata.cx = std::stof(values.at("cx"));
  metadata.cy = std::stof(values.at("cy"));
  for (int row = 0; row < 4; ++row) {
    for (int column = 0; column < 4; ++column) {
      metadata.pose_world_camera(row, column) =
          std::stof(values.at("pose_" + std::to_string(row) + std::to_string(column)));
    }
  }
  return metadata;
}


std::vector<CameraMetadata> LoadRouteReferences(const std::filesystem::path& directory) {
  std::vector<std::pair<int, CameraMetadata>> indexed;
  if (directory.empty()) {
    return {};
  }
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    const std::string name = entry.path().filename().string();
    const std::string suffix = "_meta.txt";
    if (name.size() <= suffix.size() ||
        name.substr(name.size() - suffix.size()) != suffix) {
      continue;
    }
    const int index = std::stoi(name.substr(0, name.size() - suffix.size()));
    indexed.emplace_back(index, LoadMetadata(entry.path()));
  }
  std::sort(indexed.begin(), indexed.end(), [](const auto& left, const auto& right) {
    return left.first < right.first;
  });
  std::vector<CameraMetadata> references;
  references.reserve(indexed.size());
  for (auto& item : indexed) {
    if (item.second.segment_id >= 0) {
      references.push_back(std::move(item.second));
    }
  }
  if (references.empty()) {
    throw std::runtime_error("route reference directory contains no usable *_meta.txt files");
  }
  return references;
}

float RotationAngleRad(const Eigen::Matrix3f& left, const Eigen::Matrix3f& right) {
  const Eigen::Matrix3f relative = left.transpose() * right;
  const float cosine = std::clamp((relative.trace() - 1.f) * 0.5f, -1.f, 1.f);
  return std::acos(cosine);
}

int InferRouteSegment(
    const CameraMetadata& query,
    const std::vector<CameraMetadata>& references,
    const float lookahead_m,
    float* best_translation,
    float* best_angle_deg,
    float* best_score) {
  if (references.empty()) {
    return query.segment_id;
  }
  int segment = -1;
  float score = std::numeric_limits<float>::infinity();
  float translation = 0.f;
  float angle = 0.f;
  const Eigen::Vector3f query_position = query.pose_world_camera.block<3, 1>(0, 3);
  const Eigen::Matrix3f query_rotation = query.pose_world_camera.block<3, 3>(0, 0);
  for (const auto& reference : references) {
    const Eigen::Vector3f reference_position =
        reference.pose_world_camera.block<3, 1>(0, 3);
    const float candidate_translation = (reference_position - query_position).norm();
    const float candidate_angle = RotationAngleRad(
        reference.pose_world_camera.block<3, 3>(0, 0), query_rotation);
    const float candidate_score = candidate_translation + lookahead_m * candidate_angle;
    if (candidate_score < score) {
      score = candidate_score;
      translation = candidate_translation;
      angle = candidate_angle;
      segment = reference.segment_id;
    }
  }
  if (best_translation != nullptr) {
    *best_translation = translation;
  }
  if (best_angle_deg != nullptr) {
    *best_angle_deg = angle * 180.f / static_cast<float>(M_PI);
  }
  if (best_score != nullptr) {
    *best_score = score;
  }
  return segment;
}

torch::Tensor LoadRgbTensor(const std::filesystem::path& path) {
  cv::Mat bgr = cv::imread(path.string(), cv::IMREAD_COLOR);
  if (bgr.empty()) {
    throw std::runtime_error("cannot open RGB image: " + path.string());
  }
  cv::Mat rgb;
  cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
  return torch::from_blob(
             rgb.data,
             {rgb.rows, rgb.cols, 3},
             torch::TensorOptions().dtype(torch::kUInt8))
      .permute({2, 0, 1})
      .contiguous()
      .clone();
}

void SaveRgbTensor(const torch::Tensor& image, const std::filesystem::path& path) {
  torch::Tensor rgb = image.detach()
                          .clamp(0.f, 1.f)
                          .mul(255.f)
                          .round()
                          .to(torch::kUInt8)
                          .permute({1, 2, 0})
                          .contiguous()
                          .cpu();
  cv::Mat rgb_mat(
      static_cast<int>(rgb.size(0)),
      static_cast<int>(rgb.size(1)),
      CV_8UC3,
      rgb.data_ptr<std::uint8_t>());
  cv::Mat bgr;
  cv::cvtColor(rgb_mat, bgr, cv::COLOR_RGB2BGR);
  if (!cv::imwrite(path.string(), bgr)) {
    throw std::runtime_error("failed to write render: " + path.string());
  }
}

void SaveSparseGaussianFrame(
    const torch::Tensor& visibility,
    const torch::Tensor& radii,
    const std::filesystem::path& path) {
  if (!visibility.defined() || !radii.defined() || visibility.numel() != radii.numel()) {
    throw std::runtime_error("invalid per-frame Gaussian visibility/radii tensors");
  }
  auto indices = torch::nonzero(visibility.view({-1}).to(torch::kBool)).view({-1});
  auto indices_cpu = indices.to(torch::kCPU, torch::kInt64).contiguous();
  auto radii_cpu = radii.view({-1}).index_select(0, indices)
                       .to(torch::kCPU, torch::kInt32).contiguous();
  const std::int64_t count = indices_cpu.numel();
  std::ofstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("cannot open Gaussian diagnostic output: " + path.string());
  }
  stream.write(reinterpret_cast<const char*>(&count), sizeof(count));
  if (count > 0) {
    stream.write(
        reinterpret_cast<const char*>(indices_cpu.data_ptr<std::int64_t>()),
        static_cast<std::streamsize>(count * sizeof(std::int64_t)));
    stream.write(
        reinterpret_cast<const char*>(radii_cpu.data_ptr<std::int32_t>()),
        static_cast<std::streamsize>(count * sizeof(std::int32_t)));
  }
}

std::vector<int64_t> ParseSegmentList(const std::string& text) {
  std::vector<int64_t> result;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    if (!item.empty()) result.push_back(std::stoll(item));
  }
  return result;
}

void SaveFloatTensorRaw(
    const torch::Tensor& tensor,
    const std::filesystem::path& path) {
  auto cpu = tensor.detach().to(torch::kCPU, torch::kFloat32).contiguous().squeeze();
  if (cpu.dim() != 2) {
    throw std::runtime_error("auxiliary tensor must be HxW after squeeze");
  }
  const std::int32_t height = static_cast<std::int32_t>(cpu.size(0));
  const std::int32_t width = static_cast<std::int32_t>(cpu.size(1));
  std::ofstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("cannot open auxiliary output: " + path.string());
  stream.write(reinterpret_cast<const char*>(&height), sizeof(height));
  stream.write(reinterpret_cast<const char*>(&width), sizeof(width));
  stream.write(
      reinterpret_cast<const char*>(cpu.data_ptr<float>()),
      static_cast<std::streamsize>(height) * width * sizeof(float));
}

std::vector<std::filesystem::path> ListMetadata(const Options& options) {
  std::vector<std::pair<int, std::filesystem::path>> indexed;
  for (const auto& entry : std::filesystem::directory_iterator(options.supervision_dir)) {
    const std::string name = entry.path().filename().string();
    const std::string suffix = "_meta.txt";
    if (name.size() <= suffix.size() ||
        name.substr(name.size() - suffix.size()) != suffix) {
      continue;
    }
    indexed.emplace_back(std::stoi(name.substr(0, name.size() - suffix.size())), entry.path());
  }
  std::sort(indexed.begin(), indexed.end());
  std::vector<std::filesystem::path> paths;
  for (std::size_t index = 0; index < indexed.size(); index += options.stride) {
    paths.push_back(indexed[index].second);
    if (options.max_frames > 0 && static_cast<int>(paths.size()) >= options.max_frames) {
      break;
    }
  }
  if (paths.empty()) {
    throw std::runtime_error("no *_meta.txt files found in supervision directory");
  }
  return paths;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = ParseOptions(argc, argv);
    const auto metadata_paths = ListMetadata(options);
    const auto route_references = LoadRouteReferences(options.route_reference_dir);
    std::vector<int> selective_prefix_segments;
    int effective_prefix_margin = options.prefix_margin;
    if (!options.selective_prefix_segments.empty()) {
      std::ifstream input(options.selective_prefix_segments);
      if (!input) {
        throw std::runtime_error(
            "cannot open selective prefix segment file: " +
            options.selective_prefix_segments.string());
      }
      int segment = -1;
      while (input >> segment) {
        if (segment >= 0) selective_prefix_segments.push_back(segment);
      }
      std::sort(selective_prefix_segments.begin(), selective_prefix_segments.end());
      selective_prefix_segments.erase(
          std::unique(selective_prefix_segments.begin(), selective_prefix_segments.end()),
          selective_prefix_segments.end());
      std::cout << "[RMGS][SELECTIVE_PREFIX] loaded "
                << selective_prefix_segments.size() << " routed segments from "
                << options.selective_prefix_segments << std::endl;
    } else if (!options.ignore_embedded_selective_prefix) {
      std::ifstream ply_header(options.ply, std::ios::binary);
      std::string line;
      int embedded_margin = -1;
      std::vector<int> embedded_segments;
      while (std::getline(ply_header, line)) {
        if (line == "end_header") break;
        constexpr const char* margin_key = "comment rmgs_selective_prefix_margin ";
        constexpr const char* segments_key = "comment rmgs_selective_prefix_segments ";
        if (line.rfind(margin_key, 0) == 0) {
          embedded_margin = std::stoi(line.substr(std::char_traits<char>::length(margin_key)));
        } else if (line.rfind(segments_key, 0) == 0) {
          std::string values = line.substr(std::char_traits<char>::length(segments_key));
          std::replace(values.begin(), values.end(), ',', ' ');
          std::istringstream input(values);
          int segment = -1;
          while (input >> segment) {
            if (segment >= 0) embedded_segments.push_back(segment);
          }
        }
      }
      if (embedded_margin >= 0 && !embedded_segments.empty()) {
        selective_prefix_segments = std::move(embedded_segments);
        std::sort(selective_prefix_segments.begin(), selective_prefix_segments.end());
        selective_prefix_segments.erase(
            std::unique(selective_prefix_segments.begin(), selective_prefix_segments.end()),
            selective_prefix_segments.end());
        if (effective_prefix_margin < 0) effective_prefix_margin = embedded_margin;
        std::cout << "[RMGS][SELECTIVE_PREFIX] embedded policy margin="
                  << effective_prefix_margin << " routed_segments="
                  << selective_prefix_segments.size() << std::endl;
      }
    }
    if (!route_references.empty()) {
      std::cout << "loaded " << route_references.size()
                << " route reference cameras from " << options.route_reference_dir
                << " (lookahead=" << options.route_lookahead_m << " m)" << std::endl;
    }
    std::cout << "loading " << options.ply << std::endl;
    auto batch = LoadPly(options);
    std::cout << "loaded " << batch.size() << " Gaussians" << std::endl;
    auto model = std::make_unique<GaussianModel>(3);
    gs::param::OptimizationParameters parameters{};
    model->Create_from_rmgs(parameters, batch, 1.f);
    batch = {};
    std::filesystem::create_directories(options.output_dir);
    if (!options.auxiliary_output_dir.empty()) {
      std::filesystem::create_directories(options.auxiliary_output_dir);
    }
    if (!options.gaussian_diagnostic_dir.empty()) {
      std::filesystem::create_directories(options.gaussian_diagnostic_dir);
    }
    auto background = torch::ones(
        {3}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));

    if (options.refine_iterations > 0) {
      parameters.position_lr_init = options.refine_position_lr;
      parameters.feature_lr = options.refine_feature_lr;
      parameters.opacity_lr = options.refine_opacity_lr;
      parameters.scaling_lr = options.refine_scaling_lr;
      parameters.rotation_lr = options.refine_rotation_lr;
      if (options.refine_sparse_visibility_ba) {
        if (!options.refine_optimize_xyz) parameters.position_lr_init = 0.f;
        if (!options.refine_optimize_scale) parameters.scaling_lr = 0.f;
        if (!options.refine_optimize_rotation) parameters.rotation_lr = 0.f;
        model->RmgsSparseTrainingSetup(parameters, 0);
        std::cout << "[RMGS][VISIBILITY_BA] full-map sparse Adam enabled"
                  << " min_gradient_l1=" << options.refine_sparse_min_gradient_l1
                  << std::endl;
      } else {
        model->CanonicalRefineTrainingSetup(
            parameters,
            options.refine_optimize_xyz,
            true,    // DC appearance
            true,    // SH appearance
            options.refine_optimize_scale,
            options.refine_optimize_rotation,
            true);   // opacity resolves cross-segment interference
      }

      torch::Tensor refine_active_mask;
      const auto active_segments = ParseSegmentList(options.refine_active_segments);
      if (!active_segments.empty()) {
        const auto segment_ids = model->Get_segment_ids();
        refine_active_mask = torch::zeros_like(segment_ids, torch::kBool);
        for (const auto segment : active_segments) {
          for (int delta = -options.refine_active_segment_radius;
               delta <= options.refine_active_segment_radius; ++delta) {
            refine_active_mask.logical_or_(segment_ids.eq(segment + delta));
          }
        }
      }
      if (options.refine_active_index_start >= 0 || options.refine_active_index_end >= 0) {
        const auto count = model->Get_xyz().size(0);
        auto index = torch::arange(count, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
        auto index_mask = torch::ones({count}, torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA));
        if (options.refine_active_index_start >= 0) index_mask.logical_and_(index >= options.refine_active_index_start);
        if (options.refine_active_index_end >= 0) index_mask.logical_and_(index < options.refine_active_index_end);
        refine_active_mask = refine_active_mask.defined() ? (refine_active_mask & index_mask) : index_mask;
      }
      if (refine_active_mask.defined()) {
        std::cout << "[RMGS][CANONICAL_REFINE] active-gradient gaussians="
                  << refine_active_mask.sum().item<int64_t>() << "/" << model->Get_xyz().size(0)
                  << " segments=" << options.refine_active_segments
                  << " radius=" << options.refine_active_segment_radius
                  << " index=[" << options.refine_active_index_start << ","
                  << options.refine_active_index_end << ")" << std::endl;
      }

      std::vector<std::unique_ptr<Camera>> refine_cameras;
      std::vector<int> refine_route_segments;
      refine_cameras.reserve(metadata_paths.size());
      refine_route_segments.reserve(metadata_paths.size());
      for (const auto& metadata_path : metadata_paths) {
        const CameraMetadata metadata = LoadMetadata(metadata_path);
        int refine_route_segment = metadata.segment_id;
        if (!route_references.empty()) {
          refine_route_segment = InferRouteSegment(
              metadata, route_references, options.route_lookahead_m, nullptr, nullptr, nullptr);
        }
        refine_route_segments.push_back(refine_route_segment);
        const std::string stem = std::to_string(metadata.frame_index);
        auto target = LoadRgbTensor(options.supervision_dir / (stem + "_rgb.png"));
        refine_cameras.emplace_back(std::make_unique<Camera>(
            metadata.frame_index,
            metadata.pose_world_camera.block<3, 3>(0, 0),
            metadata.pose_world_camera.block<3, 1>(0, 3),
            metadata.fx,
            metadata.fy,
            metadata.cx,
            metadata.cy,
            focal2fov(metadata.fx, metadata.width),
            focal2fov(metadata.fy, metadata.height),
            target,
            stem,
            metadata.frame_index));
      }
      if (refine_cameras.empty()) {
        throw std::runtime_error("canonical refinement has no training cameras");
      }
      std::vector<std::size_t> order(refine_cameras.size());
      std::iota(order.begin(), order.end(), 0);
      std::mt19937 rng(static_cast<std::uint32_t>(options.refine_seed));
      std::shuffle(order.begin(), order.end(), rng);
      std::size_t cursor = 0;
      const int window_size = 11;
      const int channel = 3;
      auto conv_window = gaussian_splatting::create_window(window_size, channel).to(torch::kCUDA);
      double rolling_loss = 0.0;
      double rolling_psnr = 0.0;
      double rolling_route_distill = 0.0;
      double rolling_route_active_fraction = 0.0;
      int rolling_count = 0;
      for (int iteration = 1; iteration <= options.refine_iterations; ++iteration) {
        if (cursor >= order.size()) {
          std::shuffle(order.begin(), order.end(), rng);
          cursor = 0;
        }
        const std::size_t refine_camera_index = order[cursor++];
        Camera& camera = *refine_cameras[refine_camera_index];
        torch::Tensor route_teacher;
        if (options.refine_route_teacher_weight > 0.f &&
            options.refine_route_teacher_prefix_margin >= 0 &&
            refine_route_segments[refine_camera_index] >= 0) {
          torch::NoGradGuard teacher_guard;
          const auto segment_ids = model->Get_segment_ids();
          const int maximum_segment = refine_route_segments[refine_camera_index] +
              options.refine_route_teacher_prefix_margin;
          const auto query = torch::full(
              {1}, maximum_segment + 1,
              torch::TensorOptions().dtype(torch::kInt64).device(segment_ids.device()));
          const int64_t prefix_count = torch::searchsorted(segment_ids, query).item<int64_t>();
          auto teacher_render = render(
              camera, model, background, 1.f, torch::empty({}), nullptr,
              torch::Tensor(), torch::Tensor(), prefix_count);
          route_teacher = std::get<0>(teacher_render).detach();
        }
        torch::Tensor refine_visibility_filter;
        auto [image, depth, accumulated_opacity] = render(
            camera,
            model,
            background,
            1.f,
            torch::empty({}),
            options.refine_sparse_visibility_ba ? &refine_visibility_filter : nullptr);
        auto target = camera.Get_original_image_cuda();
        auto absolute_error = torch::abs(image - target);
        auto pixel_error = torch::mean(absolute_error.detach(), 0, true);
        auto pixel_weight = 1.f + options.refine_hard_pixel_weight *
            torch::clamp(pixel_error / options.refine_hard_pixel_scale, 0.f, 1.f);
        auto weighted_l1 = torch::mean(absolute_error * pixel_weight) / torch::mean(pixel_weight);
        auto ssim_value = gaussian_splatting::ssim(image, target, conv_window, window_size, channel);
        auto mse_loss = torch::mean(torch::pow(image - target, 2));
        auto loss = (1.f - options.refine_lambda_dssim) * weighted_l1 +
                    options.refine_lambda_dssim * (1.f - ssim_value) +
                    options.refine_mse_weight * mse_loss;
        torch::Tensor route_distill_loss;
        torch::Tensor route_active_fraction;
        if (route_teacher.defined()) {
          const auto teacher_error =
              torch::mean(torch::pow(route_teacher - target, 2), 0, true);
          const auto student_error =
              torch::mean(torch::pow(image.detach() - target, 2), 0, true);
          const auto route_better =
              teacher_error + options.refine_route_teacher_min_gain < student_error;
          const auto route_mask = route_better.to(image.scalar_type());
          const auto active_pixels = route_mask.sum();
          const auto denominator = (active_pixels * image.size(0)).clamp_min(1.f);
          route_distill_loss =
              torch::sum(torch::pow(image - route_teacher, 2) * route_mask) / denominator;
          route_active_fraction = active_pixels / static_cast<double>(route_mask.numel());
          loss = loss + options.refine_route_teacher_weight * route_distill_loss;
        }
        loss.backward();
        int64_t sparse_updated = -1;
        if (options.refine_sparse_visibility_ba) {
          if (refine_active_mask.defined()) {
            refine_visibility_filter.logical_and_(refine_active_mask);
          }
          sparse_updated = model->RmgsSparseStep(
              refine_visibility_filter, 0, options.refine_sparse_min_gradient_l1);
        } else {
          if (refine_active_mask.defined()) {
            for (auto& group : model->_optimizer->param_groups()) {
              for (auto& parameter : group.params()) {
                auto grad = parameter.grad();
                if (!grad.defined()) continue;
                auto mask = refine_active_mask;
                while (mask.dim() < grad.dim()) mask = mask.unsqueeze(-1);
                grad.mul_(mask.to(grad.scalar_type()));
              }
            }
          }
          model->_optimizer->step();
          model->_optimizer->zero_grad(true);
        }
        {
          torch::NoGradGuard metric_guard;
          auto mse = torch::mean(torch::pow(image.detach() - target, 2)).clamp_min(1e-12);
          const double psnr = (-10.f * torch::log10(mse)).item<float>();
          rolling_loss += loss.detach().item<float>();
          rolling_psnr += psnr;
          if (route_distill_loss.defined()) {
            rolling_route_distill += route_distill_loss.detach().item<float>();
            rolling_route_active_fraction += route_active_fraction.detach().item<float>();
          }
          ++rolling_count;
        }
        if (iteration % options.refine_log_every == 0 || iteration == options.refine_iterations) {
          std::cout << "[RMGS][CANONICAL_REFINE] iter=" << iteration
                    << "/" << options.refine_iterations
                    << " mean_loss=" << (rolling_loss / std::max(rolling_count, 1))
                    << " mean_psnr=" << (rolling_psnr / std::max(rolling_count, 1));
          if (options.refine_sparse_visibility_ba) {
            std::cout << " last_sparse_updated=" << sparse_updated;
          }
          if (options.refine_route_teacher_weight > 0.f) {
            std::cout << " route_distill="
                      << (rolling_route_distill / std::max(rolling_count, 1))
                      << " route_active_fraction="
                      << (rolling_route_active_fraction / std::max(rolling_count, 1));
          }
          std::cout << std::endl;
          rolling_loss = 0.0;
          rolling_psnr = 0.0;
          rolling_route_distill = 0.0;
          rolling_route_active_fraction = 0.0;
          rolling_count = 0;
        }
      }
      model->Save_ply(options.output_dir, options.refine_iterations, true);
      std::cout << "[RMGS][CANONICAL_REFINE] saved refined PLY under "
                << options.output_dir << std::endl;
    }

    torch::NoGradGuard no_grad;
    torch::Tensor visibility_counts;
    if (!options.visibility_counts_output.empty()) {
      visibility_counts = torch::zeros(
          {model->Get_xyz().size(0)},
          torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
      std::cout << "[RMGS][VISIBILITY] accumulating counts for "
                << model->Get_xyz().size(0) << " Gaussians" << std::endl;
    }
    for (const auto& metadata_path : metadata_paths) {
      if (options.empty_cache_per_frame) {
        c10::cuda::CUDACachingAllocator::emptyCache();
      }
      const CameraMetadata metadata = LoadMetadata(metadata_path);
      const std::string stem = std::to_string(metadata.frame_index);
      const auto rgb_path = options.supervision_dir / (stem + "_rgb.png");
      auto target = LoadRgbTensor(rgb_path);
      Camera camera(
          metadata.frame_index,
          metadata.pose_world_camera.block<3, 3>(0, 0),
          metadata.pose_world_camera.block<3, 1>(0, 3),
          metadata.fx,
          metadata.fy,
          metadata.cx,
          metadata.cy,
          focal2fov(metadata.fx, metadata.width),
          focal2fov(metadata.fy, metadata.height),
          target,
          stem,
          metadata.frame_index);
      int route_segment_id = metadata.segment_id;
      if (!route_references.empty()) {
        float route_translation = 0.f;
        float route_angle_deg = 0.f;
        float route_score = 0.f;
        route_segment_id = InferRouteSegment(
            metadata,
            route_references,
            options.route_lookahead_m,
            &route_translation,
            &route_angle_deg,
            &route_score);
        std::cout << "frame " << stem << " pose-route segment " << route_segment_id
                  << " translation=" << route_translation
                  << " angle_deg=" << route_angle_deg
                  << " score=" << route_score << std::endl;
      }
      torch::Tensor primitive_filter;
      int64_t primitive_prefix_count = -1;
      const bool selective_prefix_enabled = selective_prefix_segments.empty() ||
          std::binary_search(
              selective_prefix_segments.begin(), selective_prefix_segments.end(), route_segment_id);
      if (route_segment_id >= 0 && effective_prefix_margin >= 0 && selective_prefix_enabled) {
        const auto segment_ids = model->Get_segment_ids();
        const int maximum_segment = route_segment_id + effective_prefix_margin;
        const auto query = torch::full(
            {1}, maximum_segment + 1,
            torch::TensorOptions().dtype(torch::kInt64).device(segment_ids.device()));
        primitive_prefix_count = torch::searchsorted(segment_ids, query).item<int64_t>();
        std::cout << "frame " << stem << " route-segment " << route_segment_id
                  << " prefix <= " << maximum_segment << " gaussians "
                  << primitive_prefix_count << std::endl;
      } else if (route_segment_id >= 0 &&
          options.local_owner_window >= 0 &&
          options.local_owner_radius > 0.f) {
        const int minimum_segment = std::max(
            0, route_segment_id - options.local_owner_window);
        const int maximum_segment = route_segment_id + options.local_owner_window;
        const auto segment_ids = model->Get_segment_ids();
        const auto temporal_owner =
            (segment_ids >= minimum_segment) & (segment_ids <= maximum_segment);
        const auto camera_center = camera.Get_camera_center().view({1, 3});
        const auto delta = model->Get_xyz() - camera_center;
        const auto far_from_camera =
            torch::sum(delta * delta, 1) >=
            options.local_owner_radius * options.local_owner_radius;
        primitive_filter = temporal_owner | far_from_camera;
        std::cout << "frame " << stem << " route-segment " << route_segment_id
                  << " local-owner window +/-" << options.local_owner_window
                  << " radius " << options.local_owner_radius << " gaussians "
                  << primitive_filter.sum().item<int64_t>() << std::endl;
      } else if (route_segment_id >= 0 &&
                 options.segment_window_back >= 0 &&
                 options.segment_window_forward >= 0) {
        const int minimum_segment = std::max(
            0, route_segment_id - options.segment_window_back);
        const int maximum_segment = route_segment_id + options.segment_window_forward;
        const auto segment_ids = model->Get_segment_ids();
        primitive_filter =
            (segment_ids >= minimum_segment) & (segment_ids <= maximum_segment);
        std::cout << "frame " << stem << " route-segment " << route_segment_id
                  << " render segments [" << minimum_segment << ", "
                  << maximum_segment << "] gaussians "
                  << primitive_filter.sum().item<int64_t>() << std::endl;
      }
      torch::Tensor opacity_weights;
      if (route_segment_id >= 0 && options.segment_opacity_tau > 0.f) {
        const auto segment_ids = model->Get_segment_ids();
        const auto segment_distance =
            torch::abs(segment_ids - route_segment_id).to(torch::kFloat32);
        opacity_weights = options.segment_opacity_floor +
            (1.f - options.segment_opacity_floor) *
            torch::exp(-segment_distance / options.segment_opacity_tau);
        opacity_weights = torch::where(
            segment_ids < 0, torch::ones_like(opacity_weights), opacity_weights);
      }
      torch::Tensor visibility_filter;
      torch::Tensor frame_radii;
      const bool need_gaussian_diagnostics =
          !options.visibility_counts_output.empty() || !options.gaussian_diagnostic_dir.empty();
      torch::Tensor* visibility_ptr =
          need_gaussian_diagnostics ? &visibility_filter : nullptr;
      torch::Tensor* radii_ptr =
          options.gaussian_diagnostic_dir.empty() ? nullptr : &frame_radii;
      auto [image, depth, accumulated_opacity] =
          render(camera, model, background, options.scale_multiplier,
                 torch::empty({}), visibility_ptr, primitive_filter, opacity_weights,
                 primitive_prefix_count, radii_ptr);
      if (visibility_counts.defined() && visibility_filter.defined()) {
        visibility_counts.add_(visibility_filter.to(torch::kInt32));
      }
      if (!options.gaussian_diagnostic_dir.empty()) {
        SaveSparseGaussianFrame(
            visibility_filter, frame_radii,
            options.gaussian_diagnostic_dir / (stem + "_gaussians.bin"));
      }
      if (!options.auxiliary_output_dir.empty()) {
        SaveFloatTensorRaw(depth, options.auxiliary_output_dir / (stem + "_depth.f32"));
        SaveFloatTensorRaw(
            accumulated_opacity,
            options.auxiliary_output_dir / (stem + "_alpha.f32"));
      }
      SaveRgbTensor(image, options.output_dir / (stem + ".png"));
      std::cout << "rendered frame " << stem << std::endl;
    }
    if (visibility_counts.defined()) {
      auto counts_cpu = visibility_counts.to(torch::kCPU).contiguous();
      std::ofstream stream(options.visibility_counts_output, std::ios::binary);
      if (!stream) {
        throw std::runtime_error(
            "cannot open visibility count output: " + options.visibility_counts_output.string());
      }
      const std::int64_t count = counts_cpu.numel();
      stream.write(reinterpret_cast<const char*>(&count), sizeof(count));
      stream.write(
          reinterpret_cast<const char*>(counts_cpu.data_ptr<std::int32_t>()),
          static_cast<std::streamsize>(count * sizeof(std::int32_t)));
      std::cout << "[RMGS][VISIBILITY] wrote counts to "
                << options.visibility_counts_output << std::endl;
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
