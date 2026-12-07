#include "rmgs/canonical_surface_manager.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
namespace rmgs {
std::size_t CanonicalSurfaceManager::SpatialKeyHash::operator()(const SpatialKey& key) const {
  const auto x=static_cast<std::uint64_t>(static_cast<std::int64_t>(key.x))*73856093ULL;
  const auto y=static_cast<std::uint64_t>(static_cast<std::int64_t>(key.y))*19349663ULL;
  const auto z=static_cast<std::uint64_t>(static_cast<std::int64_t>(key.z))*83492791ULL;
  return static_cast<std::size_t>(x^y^z);
}
CanonicalSurfaceManager::CanonicalSurfaceManager(CanonicalSurfaceOptions options):options_(std::move(options)) {
  options_.spatial_cell_size_m=std::max(1e-3,options_.spatial_cell_size_m);
  options_.maximum_euclidean_distance_m=std::max(0.0,options_.maximum_euclidean_distance_m);
  options_.maximum_normal_distance_m=std::max(0.0,options_.maximum_normal_distance_m);
  options_.minimum_normal_cosine=std::clamp(options_.minimum_normal_cosine,0.0,1.0);
  options_.minimum_segment_gap=std::max(0,options_.minimum_segment_gap);
  options_.appearance_fusion_weight=std::clamp(options_.appearance_fusion_weight,0.0,1.0);
}
CanonicalSurfaceManager::SpatialKey CanonicalSurfaceManager::KeyOf(const Eigen::Vector3d& point) const {
  const double c=options_.spatial_cell_size_m;
  return {static_cast<int>(std::floor(point.x()/c)),static_cast<int>(std::floor(point.y()/c)),static_cast<int>(std::floor(point.z()/c))};
}
void CanonicalSurfaceManager::Rebuild(const std::vector<CanonicalSurfaceRecord>& records) {
  records_.clear(); buckets_.clear(); if(!options_.enabled) return;
  records_.reserve(records.size());
  for(const auto& r:records){
    if(r.gaussian_index<0||r.segment_id<0||!r.mean.allFinite()||!r.plane.allFinite()) continue;
    const double norm=r.plane.head<3>().norm(); if(!std::isfinite(norm)||norm<1e-9) continue;
    CanonicalSurfaceRecord n=r; n.plane/=norm;
    const std::size_t idx=records_.size(); records_.push_back(std::move(n)); buckets_[KeyOf(records_.back().mean)].push_back(idx);
  }
}
CanonicalAssociationResult CanonicalSurfaceManager::Associate(
    int segment_id,
    const std::vector<InitPoint>& points,
    const std::unordered_map<VoxelKey,VoxelPcaPrior,VoxelKeyHash>& pca_priors,
    const VoxelPcaFitter& fitter) const {
  CanonicalAssociationResult out;
  out.stats.input_points=static_cast<int64_t>(points.size());
  out.novel_points.reserve(points.size());
  out.associated_points.reserve(points.size()/2);
  out.fusion_observations.reserve(points.size()/4);
  if(!options_.enabled||records_.empty()){
    out.novel_points=points; out.stats.novel_points=static_cast<int64_t>(points.size()); return out;
  }
  double dist_sum=0.0,normal_dist_sum=0.0;
  const int radius=std::max(1,static_cast<int>(std::ceil(options_.maximum_euclidean_distance_m/options_.spatial_cell_size_m)));
  for(const auto& point:points){
    if(!point.position_world.allFinite()) continue;
    const auto pit=pca_priors.find(fitter.KeyOf(point.position_world));
    if(pit==pca_priors.end()||!pit->second.reliable||pit->second.type!=GeometryType::kPlane||!pit->second.rotation.allFinite()){
      out.novel_points.push_back(point); continue;
    }
    ++out.stats.reliable_plane_points;
    Eigen::Vector3d new_normal=pit->second.rotation.col(0);
    const double nn=new_normal.norm(); if(!std::isfinite(nn)||nn<1e-9){out.novel_points.push_back(point);continue;} new_normal/=nn;
    const SpatialKey center=KeyOf(point.position_world);
    const CanonicalSurfaceRecord* best=nullptr; double best_score=std::numeric_limits<double>::infinity(); double best_dist=0.0,best_nd=0.0;
    for(int dx=-radius;dx<=radius;++dx)for(int dy=-radius;dy<=radius;++dy)for(int dz=-radius;dz<=radius;++dz){
      const auto bit=buckets_.find({center.x+dx,center.y+dy,center.z+dz}); if(bit==buckets_.end()) continue;
      for(std::size_t ri:bit->second){
        const auto& rec=records_[ri]; if(segment_id-rec.segment_id<options_.minimum_segment_gap) continue;
        ++out.stats.candidate_tests;
        const Eigen::Vector3d delta=point.position_world-rec.mean; const double euclidean=delta.norm();
        if(!std::isfinite(euclidean)||euclidean>options_.maximum_euclidean_distance_m) continue;
        const Eigen::Vector3d old_normal=rec.plane.head<3>();
        if(std::abs(new_normal.dot(old_normal))<options_.minimum_normal_cosine) continue;
        const double nd=std::abs(old_normal.dot(point.position_world)+rec.plane[3]);
        if(nd>options_.maximum_normal_distance_m) continue;
        const double score=nd/std::max(options_.maximum_normal_distance_m,1e-6)+0.25*euclidean/std::max(options_.maximum_euclidean_distance_m,1e-6);
        if(score<best_score){best_score=score;best=&rec;best_dist=euclidean;best_nd=nd;}
      }
    }
    if(!best){out.novel_points.push_back(point);continue;}
    const double confidence=std::clamp(1.0-0.5*best_score,0.05,1.0);
    out.associated_points.push_back(point);
    out.fusion_observations.push_back({best->gaussian_index,point.color,confidence});
    ++out.stats.associated_points; dist_sum+=best_dist; normal_dist_sum+=best_nd;
  }
  out.stats.novel_points=static_cast<int64_t>(out.novel_points.size());
  if(out.stats.associated_points>0){out.stats.mean_match_distance_m=dist_sum/out.stats.associated_points;out.stats.mean_normal_distance_m=normal_dist_sum/out.stats.associated_points;}
  return out;
}
} // namespace rmgs
