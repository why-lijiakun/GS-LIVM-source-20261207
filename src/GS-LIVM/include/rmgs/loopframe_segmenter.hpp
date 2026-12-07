#pragma once

#include <Eigen/Geometry>

#include <optional>
#include <vector>

namespace rmgs {

struct LoopframeOptions {
  int keyframe_index_gap = 5;
  double translation_threshold = 1.0;
  double rotation_threshold_rad = 0.20;
};

bool IsDeterministicTestFrame(int frame_index, int stride, int offset);

struct KeyframeRecord {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  int frame_index = -1;
  Eigen::Isometry3d pose_world_sensor = Eigen::Isometry3d::Identity();
};

struct ClosedSegment {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  int segment_id = -1;
  KeyframeRecord previous_loopframe;
  KeyframeRecord current_loopframe;
  std::vector<KeyframeRecord> keyframes;
};

struct LoopframeEvent {
  bool accepted_keyframe = false;
  bool created_loopframe = false;
  std::optional<ClosedSegment> closed_segment;
};

class LoopframeSegmenter {
 public:
  explicit LoopframeSegmenter(LoopframeOptions options);

  LoopframeEvent Observe(const KeyframeRecord& frame);
  void Reset();

  int next_segment_id() const { return next_segment_id_; }

 private:
  bool MotionThresholdExceeded(const Eigen::Isometry3d& pose_world_sensor) const;

  LoopframeOptions options_;
  int last_keyframe_index_ = -1;
  int next_segment_id_ = 0;
  std::optional<KeyframeRecord> latest_loopframe_;
  std::vector<KeyframeRecord> open_segment_keyframes_;
};

}  // namespace rmgs
