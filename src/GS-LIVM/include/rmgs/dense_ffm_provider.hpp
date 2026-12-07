#pragma once

#include "rmgs/cascaded_initializer.hpp"

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace rmgs {

struct DenseFfmProviderOptions {
  double minimum_opacity = 0.05;
  int border_pixels = 8;
  int expected_sh_rest_dimensions = 45;
};

class DenseFfmAttributeProvider final : public FfmAttributeProvider {
 public:
  static std::unique_ptr<DenseFfmAttributeProvider> Load(
      const std::filesystem::path& path,
      const std::vector<CameraModel>& source_views,
      DenseFfmProviderOptions options,
      std::string* error = nullptr);

  std::optional<Eigen::Vector2i> RasterCell(
      int view_id, const Eigen::Vector2d& pixel) const override;
  std::optional<FfmAttributes> Query(
      int view_id, const Eigen::Vector2d& pixel) const override;

  int width() const { return width_; }
  int height() const { return height_; }
  int sh_rest_dimensions() const { return sh_rest_dimensions_; }

 private:
  DenseFfmAttributeProvider(
      int width,
      int height,
      int sh_rest_dimensions,
      std::vector<CameraModel> source_views,
      DenseFfmProviderOptions options,
      std::vector<float> values);

  const float* Record(int view_index, int x, int y) const;

  int width_ = 0;
  int height_ = 0;
  int sh_rest_dimensions_ = 0;
  int record_stride_ = 0;
  std::vector<CameraModel> source_views_;
  std::unordered_map<int, int> view_indices_;
  DenseFfmProviderOptions options_;
  std::vector<float> values_;
};

}  // namespace rmgs
