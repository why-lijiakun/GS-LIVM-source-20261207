#include "rmgs/dense_ffm_provider.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>

namespace rmgs {
namespace {

constexpr std::array<char, 8> kMagic = {'G', '3', 'F', 'F', 'M', '0', '1', '\0'};
constexpr std::uint32_t kVersion = 1;
constexpr std::uint64_t kMaximumFloatCount = 1ULL << 31;

template <typename T>
bool ReadValue(std::ifstream* stream, T* value) {
  stream->read(reinterpret_cast<char*>(value), sizeof(T));
  return stream->good();
}

void SetError(std::string* error, const std::string& message) {
  if (error) {
    *error = message;
  }
}

bool FiniteRecord(const float* record, int stride) {
  for (int index = 0; index < stride; ++index) {
    if (!std::isfinite(record[index])) {
      return false;
    }
  }
  return true;
}

}  // namespace

DenseFfmAttributeProvider::DenseFfmAttributeProvider(
    int width,
    int height,
    int sh_rest_dimensions,
    std::vector<CameraModel> source_views,
    DenseFfmProviderOptions options,
    std::vector<float> values)
    : width_(width),
      height_(height),
      sh_rest_dimensions_(sh_rest_dimensions),
      record_stride_(8 + sh_rest_dimensions),
      source_views_(std::move(source_views)),
      options_(options),
      values_(std::move(values)) {
  for (int index = 0; index < static_cast<int>(source_views_.size()); ++index) {
    view_indices_.emplace(source_views_[index].view_id, index);
  }
}

std::unique_ptr<DenseFfmAttributeProvider> DenseFfmAttributeProvider::Load(
    const std::filesystem::path& path,
    const std::vector<CameraModel>& source_views,
    DenseFfmProviderOptions options,
    std::string* error) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream.is_open()) {
    SetError(error, "unable to open FFM attribute map: " + path.string());
    return nullptr;
  }

  std::array<char, 8> magic{};
  stream.read(magic.data(), magic.size());
  std::uint32_t version = 0;
  std::uint32_t view_count = 0;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t sh_rest_dimensions = 0;
  if (!stream.good() || magic != kMagic || !ReadValue(&stream, &version) ||
      !ReadValue(&stream, &view_count) || !ReadValue(&stream, &width) ||
      !ReadValue(&stream, &height) || !ReadValue(&stream, &sh_rest_dimensions)) {
    SetError(error, "invalid FFM attribute map header: " + path.string());
    return nullptr;
  }
  if (version != kVersion || view_count != source_views.size() || width == 0 ||
      height == 0 || width > 8192 || height > 8192 || sh_rest_dimensions > 1024) {
    SetError(error, "unsupported FFM attribute map dimensions or version");
    return nullptr;
  }
  const std::uint32_t target_sh_rest_dimensions =
      options.expected_sh_rest_dimensions >= 0
          ? static_cast<std::uint32_t>(options.expected_sh_rest_dimensions)
          : sh_rest_dimensions;
  if (target_sh_rest_dimensions > sh_rest_dimensions) {
    SetError(
        error,
        "FFM SH dimension mismatch: got " + std::to_string(sh_rest_dimensions) +
            ", expected at least " + std::to_string(target_sh_rest_dimensions));
    return nullptr;
  }
  for (const auto& view : source_views) {
    if (view.width <= 0 || view.height <= 0) {
      SetError(error, "FFM source view has invalid dimensions");
      return nullptr;
    }
  }

  const std::uint64_t record_count =
      static_cast<std::uint64_t>(view_count) * width * height;
  const std::uint64_t source_stride = 8ULL + sh_rest_dimensions;
  const std::uint64_t source_float_count = record_count * source_stride;
  if (source_float_count == 0 || source_float_count > kMaximumFloatCount) {
    SetError(error, "FFM attribute map is unreasonably large");
    return nullptr;
  }

  std::vector<float> source_values(static_cast<std::size_t>(source_float_count));
  stream.read(
      reinterpret_cast<char*>(source_values.data()),
      static_cast<std::streamsize>(source_values.size() * sizeof(float)));
  if (stream.gcount() !=
      static_cast<std::streamsize>(source_values.size() * sizeof(float))) {
    SetError(error, "truncated FFM attribute map: " + path.string());
    return nullptr;
  }
  char trailing = 0;
  if (stream.read(&trailing, 1)) {
    SetError(error, "FFM attribute map contains trailing data");
    return nullptr;
  }

  std::vector<float> values;
  if (target_sh_rest_dimensions == sh_rest_dimensions) {
    values = std::move(source_values);
  } else {
    const std::uint64_t target_stride = 8ULL + target_sh_rest_dimensions;
    const std::uint64_t target_float_count = record_count * target_stride;
    values.resize(static_cast<std::size_t>(target_float_count));
    for (std::uint64_t record_index = 0; record_index < record_count;
         ++record_index) {
      std::copy_n(
          source_values.data() + record_index * source_stride,
          target_stride,
          values.data() + record_index * target_stride);
    }
  }

  return std::unique_ptr<DenseFfmAttributeProvider>(new DenseFfmAttributeProvider(
      static_cast<int>(width),
      static_cast<int>(height),
      static_cast<int>(target_sh_rest_dimensions),
      source_views,
      options,
      std::move(values)));
}

const float* DenseFfmAttributeProvider::Record(int view_index, int x, int y) const {
  const std::size_t record_index =
      (static_cast<std::size_t>(view_index) * height_ * width_ +
       static_cast<std::size_t>(y) * width_ + x) *
      record_stride_;
  return values_.data() + record_index;
}

std::optional<Eigen::Vector2i> DenseFfmAttributeProvider::RasterCell(
    int view_id, const Eigen::Vector2d& pixel) const {
  const auto view_entry = view_indices_.find(view_id);
  if (view_entry == view_indices_.end() || !pixel.allFinite()) {
    return std::nullopt;
  }
  const CameraModel& view = source_views_[view_entry->second];
  const double x =
      (pixel.x() + 0.5) * static_cast<double>(width_) / view.width - 0.5;
  const double y =
      (pixel.y() + 0.5) * static_cast<double>(height_) / view.height - 0.5;
  const int border = std::max(0, options_.border_pixels);
  const int model_extent = std::min(width_, height_);
  const double model_left = 0.5 * (width_ - model_extent);
  const double model_top = 0.5 * (height_ - model_extent);
  if (x < model_left + border || y < model_top + border ||
      x > model_left + model_extent - 1 - border ||
      y > model_top + model_extent - 1 - border) {
    return std::nullopt;
  }
  return Eigen::Vector2i(
      std::clamp(static_cast<int>(std::floor(x)), 0, width_ - 1),
      std::clamp(static_cast<int>(std::floor(y)), 0, height_ - 1));
}

std::optional<FfmAttributes> DenseFfmAttributeProvider::Query(
    int view_id, const Eigen::Vector2d& pixel) const {
  const auto view_entry = view_indices_.find(view_id);
  if (view_entry == view_indices_.end() || !pixel.allFinite()) {
    return std::nullopt;
  }
  const int view_index = view_entry->second;
  const CameraModel& view = source_views_[view_index];
  const double x =
      (pixel.x() + 0.5) * static_cast<double>(width_) / view.width - 0.5;
  const double y =
      (pixel.y() + 0.5) * static_cast<double>(height_) / view.height - 0.5;
  const int border = std::max(0, options_.border_pixels);
  const int model_extent = std::min(width_, height_);
  const double model_left = 0.5 * (width_ - model_extent);
  const double model_top = 0.5 * (height_ - model_extent);
  if (x < model_left + border || y < model_top + border ||
      x > model_left + model_extent - 1 - border ||
      y > model_top + model_extent - 1 - border) {
    return std::nullopt;
  }

  const int x0 = std::clamp(static_cast<int>(std::floor(x)), 0, width_ - 1);
  const int y0 = std::clamp(static_cast<int>(std::floor(y)), 0, height_ - 1);
  const int x1 = std::min(x0 + 1, width_ - 1);
  const int y1 = std::min(y0 + 1, height_ - 1);
  const double tx = x - x0;
  const double ty = y - y0;
  const std::array<double, 4> weights = {
      (1.0 - tx) * (1.0 - ty), tx * (1.0 - ty),
      (1.0 - tx) * ty, tx * ty};
  const std::array<const float*, 4> records = {
      Record(view_index, x0, y0), Record(view_index, x1, y0),
      Record(view_index, x0, y1), Record(view_index, x1, y1)};
  for (const float* record : records) {
    if (!FiniteRecord(record, record_stride_)) {
      return std::nullopt;
    }
  }

  FfmAttributes attributes;
  attributes.anisotropy.setZero();
  attributes.sh_rest = Eigen::VectorXd::Zero(sh_rest_dimensions_);
  Eigen::Vector4d quaternion_wxyz = Eigen::Vector4d::Zero();
  Eigen::Quaterniond reference(
      records[0][4], records[0][5], records[0][6], records[0][7]);
  if (reference.norm() <= 1e-8) {
    return std::nullopt;
  }
  reference.normalize();

  attributes.opacity = 0.0;
  for (int corner = 0; corner < 4; ++corner) {
    const float* record = records[corner];
    attributes.opacity += weights[corner] * record[0];
    for (int axis = 0; axis < 3; ++axis) {
      attributes.anisotropy[axis] += weights[corner] * record[1 + axis];
    }
    Eigen::Quaterniond quaternion(record[4], record[5], record[6], record[7]);
    if (quaternion.norm() <= 1e-8) {
      return std::nullopt;
    }
    quaternion.normalize();
    if (quaternion.coeffs().dot(reference.coeffs()) < 0.0) {
      quaternion.coeffs() *= -1.0;
    }
    quaternion_wxyz += weights[corner] * Eigen::Vector4d(
        quaternion.w(), quaternion.x(), quaternion.y(), quaternion.z());
    for (int coefficient = 0; coefficient < sh_rest_dimensions_; ++coefficient) {
      attributes.sh_rest[coefficient] +=
          weights[corner] * record[8 + coefficient];
    }
  }

  if (!std::isfinite(attributes.opacity) ||
      attributes.opacity < options_.minimum_opacity ||
      attributes.opacity > 1.0 + 1e-4 || !attributes.anisotropy.allFinite() ||
      (attributes.anisotropy.array() < 0.0).any() ||
      quaternion_wxyz.norm() <= 1e-8 || !attributes.sh_rest.allFinite()) {
    return std::nullopt;
  }

  Eigen::Quaterniond canonical_rotation(
      quaternion_wxyz[0], quaternion_wxyz[1],
      quaternion_wxyz[2], quaternion_wxyz[3]);
  canonical_rotation.normalize();
  const Eigen::Matrix3d rotation_query_camera =
      view.pose_world_camera.linear().transpose() *
      source_views_.front().pose_world_camera.linear() *
      canonical_rotation.toRotationMatrix();
  attributes.rotation_camera = Eigen::Quaterniond(rotation_query_camera).normalized();
  attributes.opacity = std::clamp(attributes.opacity, 1e-4, 1.0 - 1e-4);
  attributes.valid = true;
  return attributes;
}

}  // namespace rmgs
