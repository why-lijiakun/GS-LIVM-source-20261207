#include "rmgs/loopframe_segmenter.hpp"

#include <Eigen/Geometry>

#include <stdexcept>

namespace rmgs {

bool IsDeterministicTestFrame(int frame_index, int stride, int offset) {
  if (frame_index < 0 || stride <= 0) {
    return false;
  }
  const int normalized_offset = ((offset % stride) + stride) % stride;
  return frame_index % stride == normalized_offset;
}

LoopframeSegmenter::LoopframeSegmenter(LoopframeOptions options) : options_(options) {
  if (options_.keyframe_index_gap < 1) {
    throw std::invalid_argument("keyframe_index_gap must be at least one");
  }
  if (options_.translation_threshold < 0.0 || options_.rotation_threshold_rad < 0.0) {
    throw std::invalid_argument("loopframe motion thresholds must be non-negative");
  }
}

LoopframeEvent LoopframeSegmenter::Observe(const KeyframeRecord& frame) {
  LoopframeEvent event;
  if (last_keyframe_index_ >= 0 &&
      frame.frame_index - last_keyframe_index_ < options_.keyframe_index_gap) {
    return event;
  }

  event.accepted_keyframe = true;
  last_keyframe_index_ = frame.frame_index;

  if (!latest_loopframe_) {
    latest_loopframe_ = frame;
    open_segment_keyframes_.push_back(frame);
    event.created_loopframe = true;
    return event;
  }

  open_segment_keyframes_.push_back(frame);
  if (!MotionThresholdExceeded(frame.pose_world_sensor)) {
    return event;
  }

  ClosedSegment segment;
  segment.segment_id = next_segment_id_++;
  segment.previous_loopframe = *latest_loopframe_;
  segment.current_loopframe = frame;
  segment.keyframes = open_segment_keyframes_;
  event.closed_segment = std::move(segment);
  event.created_loopframe = true;

  latest_loopframe_ = frame;
  open_segment_keyframes_.clear();
  open_segment_keyframes_.push_back(frame);
  return event;
}

void LoopframeSegmenter::Reset() {
  last_keyframe_index_ = -1;
  next_segment_id_ = 0;
  latest_loopframe_.reset();
  open_segment_keyframes_.clear();
}

bool LoopframeSegmenter::MotionThresholdExceeded(
    const Eigen::Isometry3d& pose_world_sensor) const {
  const Eigen::Isometry3d relative = latest_loopframe_->pose_world_sensor.inverse() * pose_world_sensor;
  const double translation = relative.translation().norm();
  const double rotation = Eigen::AngleAxisd(relative.linear()).angle();
  return translation >= options_.translation_threshold ||
      rotation >= options_.rotation_threshold_rad;
}

}  // namespace rmgs
