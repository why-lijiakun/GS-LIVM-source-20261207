#include "rmgs/cascaded_initializer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace rmgs {
namespace {

struct Projection {
  bool valid = false;
  Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
  double depth = std::numeric_limits<double>::infinity();
  std::optional<Eigen::Vector2i> raster_cell;
};

struct SpatialKey {
  int x = 0;
  int y = 0;
  int z = 0;

  bool operator==(const SpatialKey& rhs) const {
    return x == rhs.x && y == rhs.y && z == rhs.z;
  }
};

struct SpatialKeyHash {
  std::size_t operator()(const SpatialKey& key) const {
    const auto x = static_cast<std::uint64_t>(static_cast<std::int64_t>(key.x)) * 73856093ULL;
    const auto y = static_cast<std::uint64_t>(static_cast<std::int64_t>(key.y)) * 19349663ULL;
    const auto z = static_cast<std::uint64_t>(static_cast<std::int64_t>(key.z)) * 83492791ULL;
    return static_cast<std::size_t>(x ^ y ^ z);
  }
};

bool ValidAttributes(const FfmAttributes& attributes) {
  return attributes.valid && attributes.rotation_camera.coeffs().allFinite() &&
      attributes.rotation_camera.norm() > 1e-9 && attributes.anisotropy.allFinite() &&
      (attributes.anisotropy.array() >= 0.0).all() &&
      attributes.anisotropy.squaredNorm() > 1e-18 && std::isfinite(attributes.opacity);
}

SpatialKey MakeSpatialKey(const Eigen::Vector3d& point, double cell_size) {
  return {
      static_cast<int>(std::floor(point.x() / cell_size)),
      static_cast<int>(std::floor(point.y() / cell_size)),
      static_cast<int>(std::floor(point.z() / cell_size))};
}

std::uint64_t PackRasterCell(const Eigen::Vector2i& cell) {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(cell.x())) << 32) |
      static_cast<std::uint32_t>(cell.y());
}

}  // namespace

struct CascadedInitializer::DuplicateIndex {
  double distance = 0.0;
  std::size_t indexed_existing_count = 0;
  bool initialized = false;
  std::unordered_map<
      SpatialKey,
      std::vector<Eigen::Vector3d>,
      SpatialKeyHash> occupied;

  void Reset(
      const std::vector<Eigen::Vector3d>& means,
      double duplicate_distance) {
    distance = duplicate_distance;
    indexed_existing_count = means.size();
    initialized = true;
    occupied.clear();
    if (distance <= 0.0) {
      return;
    }
    occupied.reserve(means.size());
    for (const auto& mean : means) {
      Insert(mean);
    }
  }

  void Insert(const Eigen::Vector3d& mean) {
    if (distance <= 0.0 || !mean.allFinite()) {
      return;
    }
    occupied[MakeSpatialKey(mean, distance)].push_back(mean);
  }

  bool IsDuplicate(const Eigen::Vector3d& mean) const {
    if (distance <= 0.0 || !mean.allFinite()) {
      return false;
    }
    const SpatialKey center = MakeSpatialKey(mean, distance);
    const double maximum_squared_distance = distance * distance;
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          const auto bucket = occupied.find(
              {center.x + dx, center.y + dy, center.z + dz});
          if (bucket == occupied.end()) {
            continue;
          }
          for (const auto& existing : bucket->second) {
            if ((existing - mean).squaredNorm() < maximum_squared_distance) {
              return true;
            }
          }
        }
      }
    }
    return false;
  }
};

bool CameraModel::Project(
    const Eigen::Vector3d& point_world, Eigen::Vector2d* pixel, double* depth) const {
  const Eigen::Vector3d point_camera = pose_world_camera.inverse() * point_world;
  if (!point_camera.allFinite() || point_camera.z() <= 1e-3) {
    return false;
  }
  const double u = fx * point_camera.x() / point_camera.z() + cx;
  const double v = fy * point_camera.y() / point_camera.z() + cy;
  if (u < 0.0 || v < 0.0 || u >= static_cast<double>(width - 1) ||
      v >= static_cast<double>(height - 1)) {
    return false;
  }
  if (pixel) {
    *pixel = Eigen::Vector2d(u, v);
  }
  if (depth) {
    *depth = point_camera.z();
  }
  return true;
}

std::optional<Eigen::Vector2i> FfmAttributeProvider::RasterCell(
    int view_id, const Eigen::Vector2d& pixel) const {
  (void)view_id;
  if (!pixel.allFinite()) {
    return std::nullopt;
  }
  return Eigen::Vector2i(
      static_cast<int>(std::floor(pixel.x())), static_cast<int>(std::floor(pixel.y())));
}

CascadedInitializer::CascadedInitializer(CascadedInitOptions options)
    : options_(options), duplicate_index_(std::make_unique<DuplicateIndex>()) {
  if (options_.pca_beta_min <= 0.0 || options_.pca_beta_max < options_.pca_beta_min) {
    throw std::invalid_argument("invalid PCA beta bounds");
  }
  if (options_.non_model_opacity <= 0.0 || options_.non_model_opacity >= 1.0) {
    throw std::invalid_argument("non_model_opacity must be in (0, 1)");
  }
}

CascadedInitializer::~CascadedInitializer() = default;

void CascadedInitializer::ResetDuplicateIndex(
    const std::vector<Eigen::Vector3d>& existing_means) {
  duplicate_index_->Reset(existing_means, options_.duplicate_distance);
}

std::vector<GaussianPrimitive> CascadedInitializer::InitializeSegment(
    int segment_id,
    const std::vector<InitPoint>& points,
    const std::vector<CameraModel>& loopframe_views,
    const std::unordered_map<VoxelKey, VoxelPcaPrior, VoxelKeyHash>& pca_priors,
    const VoxelPcaFitter& fitter,
    const FfmAttributeProvider* ffm,
    const std::vector<Eigen::Vector3d>& existing_means,
    const std::unordered_map<VoxelKey, VoxelPcaPrior, VoxelKeyHash>* fine_pca_priors,
    const VoxelPcaFitter* fine_fitter,
    CascadedInitStats* stats) const {
  const auto total_start = std::chrono::steady_clock::now();
  CascadedInitStats local_stats;
  local_stats.input_points = points.size();
  local_stats.views = loopframe_views.size();
  std::vector<std::vector<Projection>> projections(
      points.size(), std::vector<Projection>(loopframe_views.size()));
  std::vector<std::unordered_map<std::uint64_t, int>> closest_point_at_cell(
      loopframe_views.size());
  std::vector<std::unordered_map<std::uint64_t, double>> closest_depth_at_cell(
      loopframe_views.size());

  const auto projection_start = std::chrono::steady_clock::now();
  for (std::size_t point_index = 0; point_index < points.size(); ++point_index) {
    for (std::size_t view_index = 0; view_index < loopframe_views.size(); ++view_index) {
      ++local_stats.projection_attempts;
      const auto& view = loopframe_views[view_index];
      Projection& projection = projections[point_index][view_index];
      projection.valid = view.Project(
          points[point_index].position_world, &projection.pixel, &projection.depth);
      if (!projection.valid) {
        continue;
      }
      ++local_stats.valid_projections;
      if (!ffm) {
        continue;
      }
      projection.raster_cell = ffm->RasterCell(view.view_id, projection.pixel);
      if (!projection.raster_cell) {
        continue;
      }
      ++local_stats.raster_projections;
      const std::uint64_t cell_key = PackRasterCell(*projection.raster_cell);
      auto [depth_entry, inserted] =
          closest_depth_at_cell[view_index].emplace(cell_key, projection.depth);
      if (inserted || projection.depth < depth_entry->second) {
        depth_entry->second = projection.depth;
        closest_point_at_cell[view_index][cell_key] = static_cast<int>(point_index);
      }
    }
  }
  local_stats.projection_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - projection_start).count();

  std::vector<std::optional<FfmAttributes>> selected_attributes(points.size());
  std::vector<int> selected_view(points.size(), -1);
  std::vector<double> selected_depth(
      points.size(), std::numeric_limits<double>::infinity());
  std::vector<int> closest_projected_view(points.size(), -1);
  std::vector<double> closest_projected_depth(
      points.size(), std::numeric_limits<double>::infinity());

  const auto find_reliable_prior = [&](const Eigen::Vector3d& position)
      -> const VoxelPcaPrior* {
    if (fine_pca_priors != nullptr && fine_fitter != nullptr) {
      const auto fine = fine_pca_priors->find(fine_fitter->KeyOf(position));
      if (fine != fine_pca_priors->end() && fine->second.reliable) {
        return &fine->second;
      }
    }
    const auto coarse = pca_priors.find(fitter.KeyOf(position));
    if (coarse != pca_priors.end() && coarse->second.reliable) {
      return &coarse->second;
    }
    return nullptr;
  };

  const auto ffm_select_start = std::chrono::steady_clock::now();
  for (std::size_t point_index = 0; point_index < points.size(); ++point_index) {
    for (std::size_t view_index = 0; view_index < loopframe_views.size(); ++view_index) {
      const Projection& projection = projections[point_index][view_index];
      if (!projection.valid) {
        continue;
      }
      if (projection.depth < closest_projected_depth[point_index]) {
        closest_projected_depth[point_index] = projection.depth;
        closest_projected_view[point_index] = static_cast<int>(view_index);
      }
      if (!ffm || !projection.raster_cell) {
        continue;
      }
      const auto winner = closest_point_at_cell[view_index].find(
          PackRasterCell(*projection.raster_cell));
      if (winner == closest_point_at_cell[view_index].end() ||
          winner->second != static_cast<int>(point_index)) {
        continue;
      }
      ++local_stats.ffm_queries;
      const auto attributes = ffm->Query(loopframe_views[view_index].view_id, projection.pixel);
      if (attributes && ValidAttributes(*attributes)) {
        ++local_stats.ffm_valid_candidates;
      }
      if (attributes && ValidAttributes(*attributes) && projection.depth < selected_depth[point_index]) {
        selected_attributes[point_index] = *attributes;
        selected_view[point_index] = static_cast<int>(view_index);
        selected_depth[point_index] = projection.depth;
      }
    }
  }
  local_stats.ffm_select_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - ffm_select_start).count();

  const auto classify_candidate = [&](std::size_t point_index) {
    if (selected_attributes[point_index]) {
      return 0;
    }
    if (fine_pca_priors != nullptr && fine_fitter != nullptr) {
      const auto fine = fine_pca_priors->find(
          fine_fitter->KeyOf(points[point_index].position_world));
      if (fine != fine_pca_priors->end() && fine->second.reliable) {
        return 1;
      }
    }
    const auto coarse = pca_priors.find(fitter.KeyOf(points[point_index].position_world));
    if (coarse != pca_priors.end() && coarse->second.reliable) {
      return 2;
    }
    return 3;
  };
  for (std::size_t point_index = 0; point_index < points.size(); ++point_index) {
    switch (classify_candidate(point_index)) {
      case 0: ++local_stats.model_candidates; break;
      case 1: ++local_stats.pca_fine_candidates; break;
      case 2: ++local_stats.pca_coarse_candidates; break;
      default: ++local_stats.heuristic_candidates; break;
    }
  }

  const auto classify_build_start = std::chrono::steady_clock::now();
  int reliable_without_model = 0;
  for (std::size_t point_index = 0; point_index < points.size(); ++point_index) {
    if (selected_attributes[point_index]) {
      continue;
    }
    if (find_reliable_prior(points[point_index].position_world) != nullptr) {
      ++reliable_without_model;
    }
  }
  const double ratio = points.empty()
      ? 0.0
      : static_cast<double>(reliable_without_model) / static_cast<double>(points.size());
  const double beta_input = options_.pca_beta_ratio_only ? ratio : 1.0 + ratio;
  const double beta = std::clamp(
      beta_input, options_.pca_beta_min, options_.pca_beta_max);
  local_stats.beta = beta;

  if (!options_.persistent_duplicate_index) {
    duplicate_index_->Reset(existing_means, options_.duplicate_distance);
  } else if (!duplicate_index_->initialized ||
      existing_means.size() < duplicate_index_->indexed_existing_count) {
    duplicate_index_->Reset(existing_means, options_.duplicate_distance);
  } else if (existing_means.size() > duplicate_index_->indexed_existing_count) {
    for (std::size_t index = duplicate_index_->indexed_existing_count;
         index < existing_means.size();
         ++index) {
      duplicate_index_->Insert(existing_means[index]);
    }
    duplicate_index_->indexed_existing_count = existing_means.size();
  }

  std::vector<GaussianPrimitive> initialized;
  initialized.reserve(points.size());
  for (std::size_t point_index = 0; point_index < points.size(); ++point_index) {
    const InitPoint& point = points[point_index];
    if (!point.position_world.allFinite()) {
      ++local_stats.invalid_position_rejects;
      continue;
    }
    if (duplicate_index_->IsDuplicate(point.position_world)) {
      ++local_stats.duplicate_rejects;
      switch (classify_candidate(point_index)) {
        case 0: ++local_stats.duplicate_model_rejects; break;
        case 1: ++local_stats.duplicate_pca_fine_rejects; break;
        case 2: ++local_stats.duplicate_pca_coarse_rejects; break;
        default: ++local_stats.duplicate_heuristic_rejects; break;
      }
      continue;
    }

    GaussianPrimitive gaussian;
    if (selected_attributes[point_index] && options_.ffm_geometry_enabled) {
      const int view_index = selected_view[point_index];
      gaussian = FromFfm(
          segment_id,
          point,
          loopframe_views[view_index],
          *selected_attributes[point_index],
          selected_depth[point_index]);
      if (!options_.ffm_scale_enabled || !options_.ffm_rotation_enabled) {
        GaussianPrimitive fallback;
        const VoxelPcaPrior* prior = find_reliable_prior(point.position_world);
        if (prior != nullptr) {
          fallback = FromPca(segment_id, point, *prior, beta);
        } else {
          double depth = options_.fallback_depth;
          double focal = options_.fallback_focal;
          const int projected_view_index = closest_projected_view[point_index];
          if (projected_view_index >= 0) {
            depth = closest_projected_depth[point_index];
            focal = 0.5 * (loopframe_views[projected_view_index].fx +
                           loopframe_views[projected_view_index].fy);
          }
          fallback = FromHeuristic(segment_id, point, depth, focal);
        }
        if (!options_.ffm_scale_enabled) {
          gaussian.log_scale = fallback.log_scale;
        }
        if (!options_.ffm_rotation_enabled) {
          gaussian.rotation = fallback.rotation;
        }
      }
    } else {
      const VoxelPcaPrior* prior = find_reliable_prior(point.position_world);
      if (prior != nullptr) {
        gaussian = FromPca(segment_id, point, *prior, beta);
      } else {
        double depth = options_.fallback_depth;
        double focal = options_.fallback_focal;
        const int view_index = closest_projected_view[point_index];
        if (view_index >= 0) {
          depth = closest_projected_depth[point_index];
          focal = 0.5 * (loopframe_views[view_index].fx + loopframe_views[view_index].fy);
        }
        gaussian = FromHeuristic(segment_id, point, depth, focal);
      }
      if (selected_attributes[point_index]) {
        const auto& attributes = *selected_attributes[point_index];
        const int view_index = selected_view[point_index];
        gaussian.branch = InitBranch::kModel;
        gaussian.source_view_id = loopframe_views[view_index].view_id;
        gaussian.sh_rest = attributes.sh_rest;
        gaussian.opacity = std::clamp(
            options_.ffm_opacity_override > 0.0
                ? options_.ffm_opacity_override : attributes.opacity, 1e-4, 1.0 - 1e-4);
      }
    }

    // Preserve a reliable LiDAR plane prior independently of the appearance/
    // geometry initialization branch. Even FFM-initialized Gaussians can be
    // anchored to the local LiDAR plane when the voxel PCA normal is stable.
    const VoxelPcaPrior* plane_prior = find_reliable_prior(point.position_world);
    if (plane_prior != nullptr &&
        plane_prior->type == GeometryType::kPlane &&
        plane_prior->rotation.allFinite() &&
        plane_prior->mean.allFinite()) {
      Eigen::Vector3d normal = plane_prior->rotation.col(0);
      const double normal_norm = normal.norm();
      if (std::isfinite(normal_norm) && normal_norm > 1e-9) {
        normal /= normal_norm;
        gaussian.lidar_plane.head<3>() = normal;
        gaussian.lidar_plane[3] = -normal.dot(plane_prior->mean);
        gaussian.lidar_plane_normal_sigma_m =
            std::exp(plane_prior->log_scale[0]) * beta;
        gaussian.has_lidar_plane = gaussian.lidar_plane.allFinite() &&
            std::isfinite(gaussian.lidar_plane_normal_sigma_m) &&
            gaussian.lidar_plane_normal_sigma_m > 0.0;
      }
    }

    if (gaussian.branch == InitBranch::kModel) {
      ++local_stats.accepted_model;
    } else if (gaussian.branch == InitBranch::kVoxelPca) {
      if (classify_candidate(point_index) == 1) {
        ++local_stats.accepted_pca_fine;
      } else {
        ++local_stats.accepted_pca_coarse;
      }
    } else {
      ++local_stats.accepted_heuristic;
    }

    initialized.push_back(std::move(gaussian));
    if (options_.duplicate_distance > 0.0) {
      duplicate_index_->Insert(point.position_world);
    }
  }
  duplicate_index_->indexed_existing_count =
      existing_means.size() + initialized.size();
  local_stats.classify_build_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - classify_build_start).count();
  local_stats.total_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - total_start).count();
  if (stats != nullptr) {
    *stats = local_stats;
  }
  return initialized;
}

GaussianPrimitive CascadedInitializer::FromFfm(
    int segment_id,
    const InitPoint& point,
    const CameraModel& view,
    const FfmAttributes& attributes,
    double depth) const {
  GaussianPrimitive gaussian;
  gaussian.segment_id = segment_id;
  gaussian.mean = point.position_world;
  gaussian.color = point.color;
  gaussian.branch = InitBranch::kModel;
  gaussian.source_view_id = view.view_id;

  const Eigen::Quaterniond normalized_camera_rotation = attributes.rotation_camera.normalized();
  gaussian.rotation =
      view.pose_world_camera.linear() * normalized_camera_rotation.toRotationMatrix();

  const Eigen::Array3d anisotropy = attributes.anisotropy.array().max(1e-6);
  const double scale_normalizer = options_.ffm_scale_normalize_by_max
      ? anisotropy.maxCoeff()
      : std::sqrt(anisotropy.square().mean());
  const Eigen::Array3d normalized_anisotropy =
      anisotropy / scale_normalizer;
  const double focal = 0.5 * (view.fx + view.fy);
  gaussian.log_scale =
      ((std::max(depth / focal, 1e-6)) * normalized_anisotropy).log().matrix();
  gaussian.sh_rest = attributes.sh_rest;
  gaussian.opacity = std::clamp(
      options_.ffm_opacity_override > 0.0
          ? options_.ffm_opacity_override : attributes.opacity, 1e-4, 1.0 - 1e-4);
  return gaussian;
}

GaussianPrimitive CascadedInitializer::FromPca(
    int segment_id,
    const InitPoint& point,
    const VoxelPcaPrior& prior,
    double beta) const {
  GaussianPrimitive gaussian;
  gaussian.segment_id = segment_id;
  gaussian.mean = point.position_world;
  gaussian.rotation = prior.rotation;
  gaussian.log_scale = prior.log_scale.array() + std::log(beta);
  gaussian.color = point.color;
  gaussian.sh_rest = Eigen::VectorXd::Zero(options_.sh_rest_dimensions);
  gaussian.opacity = options_.non_model_opacity;
  gaussian.branch = InitBranch::kVoxelPca;
  return gaussian;
}

GaussianPrimitive CascadedInitializer::FromHeuristic(
    int segment_id,
    const InitPoint& point,
    double depth,
    double focal) const {
  GaussianPrimitive gaussian;
  gaussian.segment_id = segment_id;
  gaussian.mean = point.position_world;
  gaussian.color = point.color;
  gaussian.sh_rest = Eigen::VectorXd::Zero(options_.sh_rest_dimensions);
  gaussian.opacity = options_.non_model_opacity;
  gaussian.log_scale = Eigen::Vector3d::Constant(
      std::log(std::max(depth / focal, 1e-6)));
  gaussian.branch = InitBranch::kHeuristic;
  return gaussian;
}

}  // namespace rmgs
