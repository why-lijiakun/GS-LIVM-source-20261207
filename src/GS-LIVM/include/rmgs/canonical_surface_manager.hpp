#pragma once
#include "rmgs/cascaded_initializer.hpp"
#include <Eigen/Core>
#include <cstdint>
#include <unordered_map>
#include <vector>
namespace rmgs {
struct CanonicalSurfaceOptions {
  bool enabled = false;
  double spatial_cell_size_m = 0.08;
  double maximum_euclidean_distance_m = 0.06;
  double maximum_normal_distance_m = 0.025;
  double minimum_normal_cosine = 0.95;
  int minimum_segment_gap = 3;
  double appearance_fusion_weight = 0.0;
};
struct CanonicalSurfaceRecord {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  int64_t gaussian_index = -1;
  int segment_id = -1;
  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
  Eigen::Vector4d plane = Eigen::Vector4d::Zero();
};
struct CanonicalFusionObservation {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  int64_t gaussian_index = -1;
  Eigen::Vector3d color = Eigen::Vector3d::Zero();
  double confidence = 0.0;
};
struct CanonicalAssociationStats {
  int64_t input_points = 0;
  int64_t reliable_plane_points = 0;
  int64_t associated_points = 0;
  int64_t novel_points = 0;
  int64_t candidate_tests = 0;
  double mean_match_distance_m = 0.0;
  double mean_normal_distance_m = 0.0;
};
struct CanonicalAssociationResult {
  std::vector<InitPoint> novel_points;
  // Points suppressed by an optional canonical match. Immediate/render-aware
  // birth is evaluated before this module and is not owned by canonical.
  std::vector<InitPoint> associated_points;
  std::vector<CanonicalFusionObservation> fusion_observations;
  CanonicalAssociationStats stats;
};
class CanonicalSurfaceManager {
 public:
  explicit CanonicalSurfaceManager(CanonicalSurfaceOptions options);
  void Rebuild(const std::vector<CanonicalSurfaceRecord>& records);
  CanonicalAssociationResult Associate(
      int segment_id,
      const std::vector<InitPoint>& points,
      const std::unordered_map<VoxelKey, VoxelPcaPrior, VoxelKeyHash>& pca_priors,
      const VoxelPcaFitter& fitter) const;
  const CanonicalSurfaceOptions& options() const { return options_; }
  std::size_t record_count() const { return records_.size(); }
 private:
  struct SpatialKey {
    int x=0,y=0,z=0;
    bool operator==(const SpatialKey& rhs) const { return x==rhs.x&&y==rhs.y&&z==rhs.z; }
  };
  struct SpatialKeyHash { std::size_t operator()(const SpatialKey& key) const; };
  SpatialKey KeyOf(const Eigen::Vector3d& point) const;
  CanonicalSurfaceOptions options_;
  std::vector<CanonicalSurfaceRecord> records_;
  std::unordered_map<SpatialKey,std::vector<std::size_t>,SpatialKeyHash> buckets_;
};
} // namespace rmgs
