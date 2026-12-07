#include "liw/lioOptimization.h"

#include <cnpy.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <torch/nn/functional/pooling.h>
#include "gs/loss_utils.cuh"
#include "rmgs/optimization_utils.hpp"

#define DEBUG_FILE_DIR(name) (std::string(std::string(ROOT_DIR) + "output/" + name))

namespace {

std::uint64_t Fnv1a64(const cv::Mat& image) {
  constexpr std::uint64_t kOffsetBasis = 14695981039346656037ULL;
  constexpr std::uint64_t kPrime = 1099511628211ULL;
  std::uint64_t hash = kOffsetBasis;
  auto append = [&](const void* data, std::size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t index = 0; index < size; ++index) {
      hash ^= bytes[index];
      hash *= kPrime;
    }
  };
  const std::array<int, 3> metadata = {image.rows, image.cols, image.type()};
  append(metadata.data(), metadata.size() * sizeof(metadata.front()));
  const std::size_t row_bytes =
      static_cast<std::size_t>(image.cols) * image.elemSize();
  for (int row = 0; row < image.rows; ++row) {
    append(image.ptr(row), row_bytes);
  }
  return hash;
}
std::string HexFingerprint(const cv::Mat& image) {
  std::ostringstream stream;
  stream << std::hex << std::setfill('0') << std::setw(16) << Fnv1a64(image);
  return stream.str();
}
bool CachedImageMatches(
    const std::filesystem::path& path,
    const cv::Mat& expected,
    std::string* error) {
  const cv::Mat cached = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
  if (cached.empty()) {
    if (error) {
      *error = "missing cached source image " + path.string();
    }
    return false;
  }
  if (cached.rows != expected.rows || cached.cols != expected.cols ||
      cached.type() != expected.type()) {
    if (error) {
      *error = "cached source image shape/type mismatch for " + path.string();
    }
    return false;
  }
  if (Fnv1a64(cached) != Fnv1a64(expected) ||
      cv::norm(cached, expected, cv::NORM_INF) != 0.0) {
    if (error) {
      *error = "cached source image content mismatch for " + path.string();
    }
    return false;
  }
  return true;
}
rmgs::CameraModel MakeRmgsCameraModel(const cloudFrame& frame, int view_id) {
  rmgs::CameraModel camera;
  camera.view_id = view_id;
  camera.width = frame.image_cols;
  camera.height = frame.image_rows;
  camera.fx = frame.p_state->fx;
  camera.fy = frame.p_state->fy;
  camera.cx = frame.p_state->cx;
  camera.cy = frame.p_state->cy;
  camera.pose_world_camera.linear() = frame.p_state->q_world_camera.toRotationMatrix();
  camera.pose_world_camera.translation() = frame.p_state->t_world_camera;
  return camera;
}
rmgs::LoopCamera MakeRmgsLoopCamera(const Camera& camera) {
  rmgs::LoopCamera loop_camera;
  loop_camera.pose_world_camera = camera.Get_pose_world_camera().cast<double>();
  loop_camera.fx = camera.Get_K()(0, 0);
  loop_camera.fy = camera.Get_K()(1, 1);
  loop_camera.cx = camera.Get_K()(0, 2);
  loop_camera.cy = camera.Get_K()(1, 2);
  loop_camera.width = camera.Get_image_width();
  loop_camera.height = camera.Get_image_height();
  return loop_camera;
}
void ApplyWorldTransform(
    const Eigen::Isometry3d& transform,
    rmgs::CameraModel* camera) {
  if (camera != nullptr) {
    camera->pose_world_camera = transform * camera->pose_world_camera;
  }
}
void ApplyWorldTransform(
    const Eigen::Isometry3d& transform,
    std::vector<rmgs::ColoredPoint>* points) {
  if (points == nullptr) {
    return;
  }
  for (auto& point : *points) {
    point.position = transform * point.position;
    point.world_covariance = transform.linear() * point.world_covariance *
        transform.linear().transpose();
  }
}
void ApplyWorldTransform(
    const Eigen::Isometry3d& transform,
    PendingRmgsSegment* segment) {
  if (segment == nullptr) {
    return;
  }
  ApplyWorldTransform(transform, &segment->points);
  for (auto& view : segment->loopframe_views) {
    ApplyWorldTransform(transform, &view);
  }
}
double RotationAngle(const Eigen::Matrix3d& rotation) {
  return Eigen::AngleAxisd(rotation).angle();
}
torch::Tensor MakeProjectedDepthImage(const cloudFrame& frame) {
  std::vector<float> depth_values(
      static_cast<std::size_t>(frame.image_rows) * frame.image_cols, 0.f);
  for (const auto& point : frame.point_frame) {
    const Eigen::Vector3d point_camera =
        frame.p_state->q_camera_world.toRotationMatrix() * point.point +
        frame.p_state->t_camera_world;
    if (!point_camera.allFinite() || point_camera.z() <= 0.1) {
      continue;
    }
    const double u = frame.p_state->fx * point_camera.x() / point_camera.z() + frame.p_state->cx;
    const double v = frame.p_state->fy * point_camera.y() / point_camera.z() + frame.p_state->cy;
    const int pixel_x = static_cast<int>(std::floor(u + 0.5));
    const int pixel_y = static_cast<int>(std::floor(v + 0.5));
    if (pixel_x < 0 || pixel_x >= frame.image_cols || pixel_y < 0 || pixel_y >= frame.image_rows) {
      continue;
    }
    float& stored_depth = depth_values[pixel_y * frame.image_cols + pixel_x];
    if (stored_depth == 0.f || point_camera.z() < stored_depth) {
      stored_depth = static_cast<float>(point_camera.z());
    }
  }
  return torch::from_blob(
             depth_values.data(),
             {frame.image_rows, frame.image_cols},
             torch::TensorOptions().dtype(torch::kFloat32))
      .clone()
      .to(torch::kFloat16);
}
rmgs::GaussianTensorBatch MakeRmgsTensorBatch(
    const std::vector<rmgs::GaussianPrimitive>& gaussians,
    int sh_degree) {
  const int64_t count = static_cast<int64_t>(gaussians.size());
  const int64_t sh_rest_count = (sh_degree + 1) * (sh_degree + 1) - 1;
  const auto float_options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
  const auto long_options = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU);

  rmgs::GaussianTensorBatch batch;
  batch.xyz = torch::empty({count, 3}, float_options);
  batch.rgb = torch::empty({count, 3}, float_options);
  batch.log_scaling = torch::empty({count, 3}, float_options);
  batch.rotation = torch::empty({count, 4}, float_options);
  batch.opacity = torch::empty({count, 1}, float_options);
  batch.sh_rest = torch::zeros({count, sh_rest_count, 3}, float_options);
  batch.segment_ids = torch::empty({count}, long_options);
  batch.plane_equation = torch::zeros({count, 4}, float_options);
  batch.plane_normal_sigma = torch::zeros({count}, float_options);
  batch.plane_valid = torch::zeros(
      {count}, torch::TensorOptions().dtype(torch::kBool).device(torch::kCPU));

  auto xyz = batch.xyz.accessor<float, 2>();
  auto rgb = batch.rgb.accessor<float, 2>();
  auto scaling = batch.log_scaling.accessor<float, 2>();
  auto rotation = batch.rotation.accessor<float, 2>();
  auto opacity = batch.opacity.accessor<float, 2>();
  auto sh_rest = batch.sh_rest.accessor<float, 3>();
  auto segment_ids = batch.segment_ids.accessor<int64_t, 1>();
  auto plane_equation = batch.plane_equation.accessor<float, 2>();
  auto plane_normal_sigma = batch.plane_normal_sigma.accessor<float, 1>();
  auto plane_valid = batch.plane_valid.accessor<bool, 1>();

  for (int64_t index = 0; index < count; ++index) {
    const auto& gaussian = gaussians[index];
    for (int axis = 0; axis < 3; ++axis) {
      xyz[index][axis] = static_cast<float>(gaussian.mean[axis]);
      rgb[index][axis] = static_cast<float>(gaussian.color[axis]);
      scaling[index][axis] = static_cast<float>(gaussian.log_scale[axis]);
    }

    Eigen::Quaterniond quaternion(gaussian.rotation);
    quaternion.normalize();
    if (quaternion.w() < 0.0) {
      quaternion.coeffs() *= -1.0;
    }
    rotation[index][0] = static_cast<float>(quaternion.w());
    rotation[index][1] = static_cast<float>(quaternion.x());
    rotation[index][2] = static_cast<float>(quaternion.y());
    rotation[index][3] = static_cast<float>(quaternion.z());
    opacity[index][0] = static_cast<float>(gaussian.opacity);
    segment_ids[index] = gaussian.segment_id;
    plane_valid[index] = gaussian.has_lidar_plane;
    if (gaussian.has_lidar_plane) {
      for (int axis = 0; axis < 4; ++axis) {
        plane_equation[index][axis] = static_cast<float>(gaussian.lidar_plane[axis]);
      }
      plane_normal_sigma[index] =
          static_cast<float>(gaussian.lidar_plane_normal_sigma_m);
    }

    if (gaussian.sh_rest.size() == sh_rest_count * 3) {
      for (int64_t coefficient = 0; coefficient < sh_rest_count; ++coefficient) {
        for (int channel = 0; channel < 3; ++channel) {
          sh_rest[index][coefficient][channel] =
              static_cast<float>(gaussian.sh_rest[coefficient * 3 + channel]);
        }
      }
    }
  }
  return batch;
}

}  // namespace

void lioOptimization::processAndMergePointClouds(GSLIVM::GsForMaps& all_gs) {
  std::vector<GSLIVM::GsForMaps> new_gs_points_copy;
  {
    std::lock_guard<std::mutex> lock(gs_point_for_map_mutex);
    new_gs_points_copy = new_gs_for_map_points;
    new_gs_for_map_points.clear();
    new_gs_points_for_map_count = 0;
  }

  int index = 0;
  for (const auto& cloud : new_gs_points_copy) {
    if (index == 0) {
      all_gs.hash_posi_s = cloud.hash_posi_s;
      all_gs.indexes = cloud.indexes;
      all_gs.gs_xyzs = cloud.gs_xyzs;
      all_gs.gs_rgbs = cloud.gs_rgbs;
      all_gs.gs_covs = cloud.gs_covs;
    } else {
      all_gs.hash_posi_s.reserve(all_gs.hash_posi_s.size() + cloud.hash_posi_s.size());
      all_gs.hash_posi_s.insert(all_gs.hash_posi_s.end(), cloud.hash_posi_s.begin(), cloud.hash_posi_s.end());

      all_gs.indexes.reserve(all_gs.indexes.size() + cloud.indexes.size());
      all_gs.indexes.insert(all_gs.indexes.end(), cloud.indexes.begin(), cloud.indexes.end());

      all_gs.gs_xyzs = torch::cat({all_gs.gs_xyzs, cloud.gs_xyzs}, 0);
      all_gs.gs_rgbs = torch::cat({all_gs.gs_rgbs, cloud.gs_rgbs}, 0);
      all_gs.gs_covs = torch::cat({all_gs.gs_covs, cloud.gs_covs}, 0);
    }
    index++;
  }
}
void lioOptimization::processAndMergeLosses(GSLIVM::GsForLosses& all_gs_losses) {
  std::vector<GSLIVM::GsForLosses> new_gs_losses_copy;
  {
    std::lock_guard<std::mutex> lock(gs_point_for_loss_mutex);
    new_gs_losses_copy = new_gs_for_loss_points;
    new_gs_for_loss_points.clear();
  }

  for (const auto& losses_item : new_gs_losses_copy) {
    for (const auto& [key, tensor] : losses_item._losses) {
      if (all_gs_losses._losses.find(key) == all_gs_losses._losses.end()) {
        all_gs_losses._losses[key] = tensor;
      } else {
        all_gs_losses._losses[key] = torch::cat({all_gs_losses._losses[key], tensor}, 0);
      }
    }
  }
}
void lioOptimization::applyRmgsActiveWorldCorrection(state* current_state) {
  if (!rmgs_loop_closure_enabled || current_state == nullptr) {
    return;
  }
  Eigen::Isometry3d correction = Eigen::Isometry3d::Identity();
  {
    std::lock_guard<std::mutex> lock(rmgs_world_correction_mutex);
    correction = rmgs_active_world_correction;
  }
  if (correction.translation().squaredNorm() < 1e-18 &&
      RotationAngle(correction.linear()) < 1e-12) {
    return;
  }

  const Eigen::Quaterniond correction_rotation(correction.linear());
  current_state->rotation =
      (correction_rotation * current_state->rotation).normalized();
  current_state->translation = correction * current_state->translation;
  current_state->velocity = correction.linear() * current_state->velocity;
}
void lioOptimization::processRmgsFrame(cloudFrame* p_frame) {
  const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now().time_since_epoch())
                          .count();
  rmgs_last_input_steady_ns.store(now_ns, std::memory_order_release);
  const auto save_test_camera = [&]() {
    if (rmgs_ffm_request_only) {
      return;
    }
    std::vector<Camera> cameras;
    gsAddCamera(p_frame, cameras);
    std::lock_guard<std::mutex> lock(rmgs_camera_mutex);
    rmgs_test_cameras.push_back(std::move(cameras));
    rmgs_test_camera_segment_ids.push_back(
        rmgs_loopframe_segmenter->next_segment_id());
  };

  const bool deterministic_test_frame = rmgs::IsDeterministicTestFrame(
      image_frame_id, rmgs_test_frame_stride, rmgs_test_frame_offset);
  if (deterministic_test_frame) {
    save_test_camera();
    return;
  }

  rmgs::KeyframeRecord keyframe;
  keyframe.frame_index = image_frame_id;
  keyframe.pose_world_sensor.linear() = p_frame->p_state->q_world_camera.toRotationMatrix();
  keyframe.pose_world_sensor.translation() = p_frame->p_state->t_world_camera;
  const rmgs::LoopframeEvent event = rmgs_loopframe_segmenter->Observe(keyframe);
  if (!event.accepted_keyframe && rmgs_test_frame_stride <= 0) {
    if (rmgs_holdout_rejected_keyframes) {
      save_test_camera();
    }
    return;
  }

  pcl::PointCloud<pcl::PointXYZRGB> newly_colored_points;
  if (p_frame->rgb_image.empty() || p_frame->rgb_image.type() != CV_8UC3) {
    ROS_ERROR("[RMGS] registered backend requires a valid CV_8UC3 image");
    return;
  }
  {
    const int width = p_frame->image_cols;
    const int height = p_frame->image_rows;
    std::vector<int> closest_point(
        static_cast<std::size_t>(width) * height, -1);
    std::vector<double> closest_depth(
        static_cast<std::size_t>(width) * height,
        std::numeric_limits<double>::infinity());

    for (int point_index = 0;
         point_index < static_cast<int>(p_frame->point_frame.size());
         ++point_index) {
      const Eigen::Vector3d& point_world = p_frame->point_frame[point_index].point;
      const Eigen::Vector3d point_camera =
          p_frame->p_state->q_camera_world.toRotationMatrix() * point_world +
          p_frame->p_state->t_camera_world;
      if (!point_camera.allFinite() || point_camera.z() <= 0.1) {
        continue;
      }
      const double u = p_frame->p_state->fx * point_camera.x() / point_camera.z() +
          p_frame->p_state->cx;
      const double v = p_frame->p_state->fy * point_camera.y() / point_camera.z() +
          p_frame->p_state->cy;
      const int pixel_x = static_cast<int>(std::floor(u + 0.5));
      const int pixel_y = static_cast<int>(std::floor(v + 0.5));
      if (pixel_x < 0 || pixel_x >= width || pixel_y < 0 || pixel_y >= height) {
        continue;
      }
      const int pixel_index = pixel_y * width + pixel_x;
      if (point_camera.z() < closest_depth[pixel_index]) {
        closest_depth[pixel_index] = point_camera.z();
        closest_point[pixel_index] = point_index;
      }
    }

    newly_colored_points.reserve(p_frame->point_frame.size());
    for (int pixel_index = 0; pixel_index < width * height; ++pixel_index) {
      const int point_index = closest_point[pixel_index];
      if (point_index < 0) {
        continue;
      }
      const int pixel_x = pixel_index % width;
      const int pixel_y = pixel_index / width;
      const cv::Vec3b bgr = p_frame->rgb_image.at<cv::Vec3b>(pixel_y, pixel_x);
      const Eigen::Vector3d& position = p_frame->point_frame[point_index].point;
      pcl::PointXYZRGB copied;
      copied.x = position.x();
      copied.y = position.y();
      copied.z = position.z();
      copied.r = bgr[2];
      copied.g = bgr[1];
      copied.b = bgr[0];
      newly_colored_points.push_back(copied);
    }
  }
  ROS_INFO_STREAM_THROTTLE(
      2.0, "[RMGS] direct frame coloring retained " << newly_colored_points.size()
                                                      << " visible LiDAR points");
  {
    std::lock_guard<std::mutex> guard(color_points_mutex);
    color_points_world->clear();
  }

  if (!rmgs_ffm_request_only) {
    std::vector<Camera> cameras;
    gsAddCamera(p_frame, cameras);
    {
      std::lock_guard<std::mutex> lock(rmgs_camera_mutex);
      _cameras.push_back(std::move(cameras));
      rmgs_camera_segment_ids.push_back(
          event.closed_segment ? event.closed_segment->segment_id
                               : rmgs_loopframe_segmenter->next_segment_id());
      rmgs_camera_depths.push_back(MakeProjectedDepthImage(*p_frame));
    }
  }

  // FAST-LIVO2 is the only pose/covariance authority in the pure backend.
  const Eigen::Matrix<double, 6, 6>& pose_covariance =
      registered_pose_current_covariance;
  const Eigen::Matrix3d rotation_world_imu = p_frame->p_state->rotation.toRotationMatrix();
  const Eigen::Vector3d translation_world_imu = p_frame->p_state->translation;

  std::vector<rmgs::ColoredPoint> current_points;
  current_points.reserve(newly_colored_points.size());
  for (const auto& point : newly_colored_points.points) {
    rmgs::ColoredPoint colored_point;
    colored_point.position = Eigen::Vector3d(point.x, point.y, point.z);
    colored_point.color = Eigen::Vector3d(point.r, point.g, point.b);
    const Eigen::Vector3d point_imu =
        rotation_world_imu.transpose() * (colored_point.position - translation_world_imu);
    const Eigen::Vector3d point_lidar =
        R_imu_lidar.transpose() * (point_imu - t_imu_lidar);
    colored_point.world_covariance = rmgs::ComputeWorldPointCovariance(
        point_lidar,
        R_imu_lidar,
        t_imu_lidar,
        rotation_world_imu,
        pose_covariance,
        rmgs_lidar_range_stddev,
        rmgs_lidar_angular_stddev_rad);
    current_points.push_back(std::move(colored_point));
  }

  const rmgs::CameraModel current_view = MakeRmgsCameraModel(*p_frame, image_frame_id);
  {
    std::lock_guard<std::mutex> segment_lock(rmgs_open_segment_mutex);
    rmgs_open_segment_points.insert(
        rmgs_open_segment_points.end(), current_points.begin(), current_points.end());
    rmgs_latest_keyframe_view = current_view;
    rmgs_latest_keyframe_image = p_frame->rgb_image.clone();

    bool advance_segment_start =
        !event.closed_segment || !rmgs_previous_loopframe_view;
    if (event.closed_segment && rmgs_previous_loopframe_view) {
      if (static_cast<int>(rmgs_open_segment_points.size()) >= rmgs_min_segment_points) {
        PendingRmgsSegment pending;
        pending.segment_id = event.closed_segment->segment_id;
        pending.points = std::move(rmgs_open_segment_points);
        pending.loopframe_views = {*rmgs_previous_loopframe_view, current_view};
        pending.loopframe_images = {
            rmgs_previous_loopframe_image.clone(), p_frame->rgb_image.clone()};
        const std::size_t pending_point_count = pending.points.size();
        {
          std::lock_guard<std::mutex> lock(rmgs_pending_segments_mutex);
          rmgs_pending_segments.push_back(std::move(pending));
        }
        ROS_INFO_STREAM(
            "[RMGS] queued segment " << event.closed_segment->segment_id << " with "
                                     << pending_point_count << " colored points");
        rmgs_open_segment_points = current_points;
        advance_segment_start = true;
      } else {
        ROS_WARN_STREAM(
            "[RMGS] deferred segment " << event.closed_segment->segment_id << " with only "
                                       << rmgs_open_segment_points.size()
                                       << " accumulated colored points");
      }
    }

    if (event.created_loopframe && advance_segment_start) {
      rmgs_previous_loopframe_view = current_view;
      rmgs_previous_loopframe_image = p_frame->rgb_image.clone();
    }
  }
}
bool lioOptimization::queueTerminalRmgsSegment() {
  PendingRmgsSegment pending;
  std::size_t point_count = 0;
  {
    std::lock_guard<std::mutex> segment_lock(rmgs_open_segment_mutex);
    if (rmgs_terminal_segment_finalized) {
      return false;
    }
    if (!rmgs_previous_loopframe_view || !rmgs_latest_keyframe_view ||
        rmgs_previous_loopframe_view->view_id == rmgs_latest_keyframe_view->view_id ||
        rmgs_open_segment_points.empty()) {
      ROS_WARN_STREAM_THROTTLE(
          2.0,
          "[RMGS][Terminal] not ready previous=" << static_cast<bool>(rmgs_previous_loopframe_view)
          << " latest=" << static_cast<bool>(rmgs_latest_keyframe_view)
          << " same_view="
          << (rmgs_previous_loopframe_view && rmgs_latest_keyframe_view
                  ? rmgs_previous_loopframe_view->view_id == rmgs_latest_keyframe_view->view_id
                  : false)
          << " open_points=" << rmgs_open_segment_points.size());
      return false;
    }
    rmgs_terminal_segment_finalized = true;
    pending.segment_id = rmgs_loopframe_segmenter->next_segment_id();
    pending.points = std::move(rmgs_open_segment_points);
    pending.loopframe_views = {
        *rmgs_previous_loopframe_view, *rmgs_latest_keyframe_view};
    pending.loopframe_images = {
        rmgs_previous_loopframe_image.clone(), rmgs_latest_keyframe_image.clone()};
    point_count = pending.points.size();
  }
  const int segment_id = pending.segment_id;
  {
    std::lock_guard<std::mutex> lock(rmgs_pending_segments_mutex);
    rmgs_pending_segments.push_back(std::move(pending));
  }
  ROS_INFO_STREAM(
      "[RMGS] queued terminal segment " << segment_id << " with " << point_count
                                        << " colored points");
  return true;
}
std::unique_ptr<rmgs::DenseFfmAttributeProvider>
lioOptimization::requestFfmAttributes(const PendingRmgsSegment& pending) const {
  if (!rmgs_ffm_enabled) {
    return nullptr;
  }
  if (pending.loopframe_views.size() != 2 || pending.loopframe_images.size() != 2) {
    ROS_WARN_STREAM(
        "[RMGS] segment " << pending.segment_id
                           << " has no complete loopframe pair for G3Splat");
    return nullptr;
  }

  const std::filesystem::path request_directory(rmgs_ffm_request_directory);
  std::error_code filesystem_error;
  std::filesystem::create_directories(request_directory, filesystem_error);
  if (filesystem_error) {
    ROS_WARN_STREAM(
        "[RMGS] failed to create G3Splat request directory: "
        << filesystem_error.message());
    return nullptr;
  }

  const std::string stem = "segment_" + std::to_string(pending.segment_id);
  const std::filesystem::path image0 = request_directory / (stem + "_view0.png");
  const std::filesystem::path image1 = request_directory / (stem + "_view1.png");
  const std::filesystem::path output = request_directory / (stem + ".bin");
  const std::filesystem::path error_path(output.string() + ".error");
  const std::filesystem::path request = request_directory / ("request_" + stem + ".txt");
  const std::filesystem::path temporary_request(request.string() + ".tmp");
  auto load_output = [&](std::string* load_error) {
    rmgs::DenseFfmProviderOptions options;
    options.minimum_opacity = rmgs_ffm_minimum_opacity;
    options.border_pixels = rmgs_ffm_border_pixels;
    options.expected_sh_rest_dimensions =
        rmgs_cascaded_init_options.sh_rest_dimensions;
    return rmgs::DenseFfmAttributeProvider::Load(
        output, pending.loopframe_views, options, load_error);
  };
  if (rmgs_ffm_reuse_existing && std::filesystem::exists(output)) {
    std::string identity_error;
    if (!CachedImageMatches(image0, pending.loopframe_images[0], &identity_error) ||
        !CachedImageMatches(image1, pending.loopframe_images[1], &identity_error)) {
      ROS_WARN_STREAM(
          "[RMGS] invalidating stale cached G3Splat attributes for segment "
          << pending.segment_id << ": " << identity_error
          << "; regenerating for the current source-image pair");
      std::filesystem::remove(output, filesystem_error);
      filesystem_error.clear();
      std::filesystem::remove(image0, filesystem_error);
      filesystem_error.clear();
      std::filesystem::remove(image1, filesystem_error);
      filesystem_error.clear();
      std::filesystem::remove(error_path, filesystem_error);
      filesystem_error.clear();
    } else {
      std::string load_error;
      auto provider = load_output(&load_error);
      if (provider) {
        ROS_INFO_STREAM(
            "[RMGS] reused G3Splat attributes for segment " << pending.segment_id
                                                             << " at " << provider->width()
                                                             << "x" << provider->height());
        return provider;
      }
      ROS_WARN_STREAM(
          "[RMGS] cached G3Splat attributes for segment " << pending.segment_id
                                                           << " are invalid: " << load_error
                                                           << "; regenerating");
      std::filesystem::remove(output, filesystem_error);
      filesystem_error.clear();
    }
  }
  if (!cv::imwrite(image0.string(), pending.loopframe_images[0]) ||
      !cv::imwrite(image1.string(), pending.loopframe_images[1])) {
    ROS_WARN_STREAM("[RMGS] failed to write G3Splat loopframe images for " << stem);
    return nullptr;
  }
  std::filesystem::remove(output, filesystem_error);
  filesystem_error.clear();
  std::filesystem::remove(error_path, filesystem_error);
  filesystem_error.clear();

  std::ofstream stream(temporary_request);
  if (!stream.is_open()) {
    ROS_WARN_STREAM("[RMGS] failed to create G3Splat request for " << stem);
    return nullptr;
  }
  stream << std::setprecision(17);
  stream << "version=1\n";
  stream << "segment_id=" << pending.segment_id << "\n";
  stream << "image0=" << image0.string() << "\n";
  stream << "image1=" << image1.string() << "\n";
  stream << "image0_fingerprint=" << HexFingerprint(pending.loopframe_images[0]) << "\n";
  stream << "image1_fingerprint=" << HexFingerprint(pending.loopframe_images[1]) << "\n";
  stream << "output=" << output.string() << "\n";
  for (int view_index = 0; view_index < 2; ++view_index) {
    const auto& view = pending.loopframe_views[view_index];
    stream << "fx" << view_index << "=" << view.fx / view.width << "\n";
    stream << "fy" << view_index << "=" << view.fy / view.height << "\n";
    stream << "cx" << view_index << "=" << view.cx / view.width << "\n";
    stream << "cy" << view_index << "=" << view.cy / view.height << "\n";
  }
  const Eigen::Matrix3d canonical_to_world =
      pending.loopframe_views.front().pose_world_camera.linear();
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      stream << "r" << row << column << "="
             << canonical_to_world(row, column) << "\n";
    }
  }
  stream.close();
  if (!stream.good()) {
    ROS_WARN_STREAM("[RMGS] failed to finish G3Splat request for " << stem);
    return nullptr;
  }
  std::filesystem::rename(temporary_request, request, filesystem_error);
  if (filesystem_error) {
    ROS_WARN_STREAM(
        "[RMGS] failed to publish G3Splat request for " << stem << ": "
                                                         << filesystem_error.message());
    return nullptr;
  }

  if (rmgs_ffm_request_only) {
    ROS_INFO_STREAM("[RMGS] published G3Splat request for segment " << pending.segment_id);
    return nullptr;
  }

  ROS_INFO_STREAM("[RMGS] waiting for G3Splat attributes for segment " << pending.segment_id);
  const auto deadline = std::chrono::steady_clock::now() +
      std::chrono::seconds(std::max(1, rmgs_ffm_timeout_seconds));
  while (std::chrono::steady_clock::now() < deadline) {
    if (std::filesystem::exists(output)) {
      std::string load_error;
      auto provider = load_output(&load_error);
      if (!provider) {
        ROS_WARN_STREAM(
            "[RMGS] invalid G3Splat attributes for segment " << pending.segment_id
                                                              << ": " << load_error);
        return nullptr;
      }
      ROS_INFO_STREAM(
          "[RMGS] loaded G3Splat attributes for segment " << pending.segment_id
                                                           << " at " << provider->width()
                                                           << "x" << provider->height());
      return provider;
    }
    if (std::filesystem::exists(error_path)) {
      std::ifstream error_stream(error_path);
      std::string first_line;
      std::getline(error_stream, first_line);
      ROS_WARN_STREAM(
          "[RMGS] G3Splat failed for segment " << pending.segment_id << ": "
                                                << first_line);
      return nullptr;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  ROS_WARN_STREAM(
      "[RMGS] G3Splat timed out for segment " << pending.segment_id << " after "
                                               << rmgs_ffm_timeout_seconds << " seconds");
  return nullptr;
}
void lioOptimization::refreshRmgsExistingMeans() {
  if (!gaussian_pro || !is_gs_started) {
    rmgs_existing_means.clear();
    if (rmgs_cascaded_initializer) {
      rmgs_cascaded_initializer->ResetDuplicateIndex(rmgs_existing_means);
    }
    rmgs_existing_means_dirty = false;
    return;
  }
  const torch::Tensor xyz_cpu = gaussian_pro->Get_xyz()
                                      .detach()
                                      .to(torch::kCPU)
                                      .to(torch::kFloat64)
                                      .contiguous();
  if (xyz_cpu.dim() != 2 || xyz_cpu.size(1) != 3) {
    ROS_ERROR_STREAM(
        "[RMGS] cannot refresh duplicate index from Gaussian tensor with shape "
        << xyz_cpu.sizes());
    return;
  }
  const auto xyz = xyz_cpu.accessor<double, 2>();
  std::vector<Eigen::Vector3d> refreshed;
  refreshed.reserve(static_cast<std::size_t>(xyz_cpu.size(0)));
  for (int64_t index = 0; index < xyz_cpu.size(0); ++index) {
    refreshed.emplace_back(xyz[index][0], xyz[index][1], xyz[index][2]);
  }
  rmgs_existing_means.swap(refreshed);
  rmgs_cascaded_initializer->ResetDuplicateIndex(rmgs_existing_means);
  rmgs_existing_means_dirty = false;
  ROS_INFO_STREAM(
      "[RMGS] refreshed duplicate index with " << rmgs_existing_means.size()
                                                 << " active Gaussians");
}
rmgs::LoopCameraVector lioOptimization::collectRmgsHistoricalLoopViews(
    int historical_node) {
  rmgs::LoopCameraVector views;
  std::lock_guard<std::mutex> lock(rmgs_camera_mutex);
  const std::size_t count = std::min(_cameras.size(), rmgs_camera_segment_ids.size());
  for (std::size_t camera_index = 0; camera_index < count; ++camera_index) {
    if (std::abs(rmgs_camera_segment_ids[camera_index] - historical_node) >
        rmgs_loop_neighbor_segment_radius) {
      continue;
    }
    for (const auto& camera : _cameras[camera_index]) {
      views.push_back(MakeRmgsLoopCamera(camera));
    }
  }
  return views;
}
std::pair<double, double> lioOptimization::evaluateRmgsLoopProbe(
    int historical_segment,
    int current_segment) {
  const double unavailable = std::numeric_limits<double>::quiet_NaN();
  std::vector<Camera> probes;
  std::vector<std::size_t> selected_indexes;
  {
    std::lock_guard<std::mutex> lock(rmgs_camera_mutex);
    const std::size_t count = std::min(_cameras.size(), rmgs_camera_segment_ids.size());
    const auto append_near = [&](int center, int limit) {
      std::vector<std::pair<int, std::size_t>> candidates;
      candidates.reserve(count);
      for (std::size_t camera_index = 0; camera_index < count; ++camera_index) {
        if (_cameras[camera_index].empty()) {
          continue;
        }
        const int distance = std::abs(rmgs_camera_segment_ids[camera_index] - center);
        if (distance <= rmgs_loop_neighbor_segment_radius) {
          candidates.emplace_back(distance, camera_index);
        }
      }
      std::sort(candidates.begin(), candidates.end());
      for (const auto& candidate : candidates) {
        if (static_cast<int>(probes.size()) >= rmgs_loop_probe_camera_count || limit <= 0) {
          break;
        }
        if (std::find(
                selected_indexes.begin(), selected_indexes.end(), candidate.second) !=
            selected_indexes.end()) {
          continue;
        }
        selected_indexes.push_back(candidate.second);
        probes.push_back(_cameras[candidate.second].front());
        --limit;
      }
    };
    const int historical_limit = (rmgs_loop_probe_camera_count + 1) / 2;
    append_near(historical_segment, historical_limit);
    append_near(current_segment, rmgs_loop_probe_camera_count - historical_limit);
  }
  if (probes.size() < 2) {
    ROS_WARN_STREAM(
        "[RMGS][Loop] photometric guard has only " << probes.size()
        << " probe camera(s)");
    return {unavailable, unavailable};
  }

  try {
    torch::NoGradGuard no_grad;
    double psnr_sum = 0.0;
    double ssim_sum = 0.0;
    for (auto& camera : probes) {
      auto [image, depth, depth_sol] = render(camera, gaussian_pro, background);
      auto ground_truth = camera.Get_original_image_cuda();
      psnr_sum += gaussian_splatting::psnr(image, ground_truth).item<float>();
      ssim_sum += gaussian_splatting::ssim(
          image, ground_truth, conv_window, window_size, channel).item<float>();
    }
    const double denominator = static_cast<double>(probes.size());
    return {psnr_sum / denominator, ssim_sum / denominator};
  } catch (const std::exception& error) {
    ROS_ERROR_STREAM(
        "[RMGS][Loop] photometric guard render failed: " << error.what());
    return {unavailable, unavailable};
  }
}
void lioOptimization::applyRmgsPoseGraphCorrections(
    const rmgs::PoseGraphResult& graph_result) {
  if (!graph_result.converged || graph_result.corrections.size() < 2 ||
      graph_result.optimized_poses.size() != graph_result.corrections.size()) {
    return;
  }
  rmgs::PoseVector segment_transforms;
  segment_transforms.reserve(graph_result.corrections.size() - 1);
  for (std::size_t segment = 0; segment + 1 < graph_result.corrections.size(); ++segment) {
    segment_transforms.push_back(graph_result.corrections[segment + 1]);
  }
  gaussian_pro->ApplyRmgsSegmentTransforms(segment_transforms);

  {
    std::lock_guard<std::mutex> lock(rmgs_camera_mutex);
    const auto transform_cameras = [&](
                                       std::vector<std::vector<Camera>>& cameras,
                                       const std::vector<int>& segment_ids) {
      const std::size_t count = std::min(cameras.size(), segment_ids.size());
      for (std::size_t camera_index = 0; camera_index < count; ++camera_index) {
        const int transform_index = std::clamp(
            segment_ids[camera_index],
            0,
            static_cast<int>(segment_transforms.size()) - 1);
        const Eigen::Isometry3f correction =
            segment_transforms[transform_index].cast<float>();
        for (auto& camera : cameras[camera_index]) {
          camera.ApplyWorldTransform(correction);
        }
      }
    };
    transform_cameras(_cameras, rmgs_camera_segment_ids);
    transform_cameras(rmgs_test_cameras, rmgs_test_camera_segment_ids);
  }

  const Eigen::Isometry3d latest_correction = graph_result.corrections.back();
  {
    std::lock_guard<std::mutex> lock(rmgs_pending_segments_mutex);
    for (auto& pending : rmgs_pending_segments) {
      const int transform_index = std::clamp(
          pending.segment_id,
          0,
          static_cast<int>(segment_transforms.size()) - 1);
      ApplyWorldTransform(segment_transforms[transform_index], &pending);
    }
  }
  {
    std::lock_guard<std::mutex> lock(rmgs_open_segment_mutex);
    ApplyWorldTransform(latest_correction, &rmgs_open_segment_points);
    if (rmgs_previous_loopframe_view) {
      ApplyWorldTransform(latest_correction, &*rmgs_previous_loopframe_view);
    }
    if (rmgs_latest_keyframe_view) {
      ApplyWorldTransform(latest_correction, &*rmgs_latest_keyframe_view);
    }
  }
  {
    std::lock_guard<std::mutex> lock(rmgs_world_correction_mutex);
    rmgs_active_world_correction =
        latest_correction * rmgs_active_world_correction;
  }
  rmgs_loopframe_poses = graph_result.optimized_poses;
  rmgs_existing_means_dirty = true;
  rmgs_optimization_iterations_since_insert = 0;
  if (rmgs_sparse_optimizer &&
      (rmgs_defer_optimization_until_input_idle_seconds <= 0.0 ||
       rmgs_optimization_started)) {
    const int minimum_trainable_segment = std::max(
        0, rmgs_latest_inserted_segment_id - rmgs_recent_segment_count + 1);
    gaussian_pro->RmgsSparseTrainingSetup(
        gsoptimParams, rmgs_visibility_ba_enabled ? 0 : minimum_trainable_segment);
  } else if (gaussian_pro->_optimizer) {
    gaussian_pro->_optimizer->zero_grad(true);
  }
  ROS_INFO_STREAM(
      "[RMGS][Loop] propagated pose-graph corrections to "
      << segment_transforms.size() << " Gaussian segments and supervisory views"
      << " (graph cost " << graph_result.initial_cost << " -> "
      << graph_result.final_cost << ")");
}
void lioOptimization::registerRmgsSegmentAndMaybeCloseLoop(
    const PendingRmgsSegment& pending) {
  if (!rmgs_loop_closure_enabled || pending.loopframe_views.size() != 2 ||
      !gaussian_pro || !is_gs_started) {
    return;
  }
  const Eigen::Isometry3d start_pose =
      pending.loopframe_views.front().pose_world_camera;
  const Eigen::Isometry3d end_pose =
      pending.loopframe_views.back().pose_world_camera;
  if (rmgs_loopframe_poses.empty()) {
    if (pending.segment_id != 0) {
      ROS_WARN_STREAM(
          "[RMGS][Loop] cannot initialize pose graph at segment "
          << pending.segment_id << " because segment 0 was skipped");
      return;
    }
    rmgs_loopframe_poses.push_back(start_pose);
  }
  const int expected_segment =
      static_cast<int>(rmgs_loopframe_poses.size()) - 1;
  if (pending.segment_id < expected_segment) {
    ROS_WARN_STREAM(
        "[RMGS][Loop] expected segment " << expected_segment
                                         << " but received " << pending.segment_id
                                         << "; pose graph update skipped");
    return;
  }
  if (pending.segment_id > expected_segment) {
    if (!rmgs::AppendInterpolatedPoseGraphGap(
            pending.segment_id,
            start_pose,
            rmgs_loop_odometry_translation_stddev,
            rmgs_loop_odometry_rotation_stddev_rad,
            &rmgs_loopframe_poses,
            &rmgs_pose_graph_edges)) {
      ROS_WARN_STREAM(
          "[RMGS][Loop] failed to bridge skipped segments "
          << expected_segment << ".." << pending.segment_id - 1);
      return;
    }
    ROS_WARN_STREAM(
        "[RMGS][Loop] bridged " << pending.segment_id - expected_segment
                                 << " skipped segment node(s) before segment "
                                 << pending.segment_id);
  }

  rmgs_loopframe_poses.push_back(end_pose);
  rmgs::PoseGraphEdge odometry_edge;
  odometry_edge.from = pending.segment_id;
  odometry_edge.to = pending.segment_id + 1;
  odometry_edge.measurement_from_to = start_pose.inverse() * end_pose;
  odometry_edge.translation_stddev = rmgs_loop_odometry_translation_stddev;
  odometry_edge.rotation_stddev_rad = rmgs_loop_odometry_rotation_stddev_rad;
  rmgs_pose_graph_edges.push_back(odometry_edge);

  const int current_node = static_cast<int>(rmgs_loopframe_poses.size()) - 1;
  if (current_node < rmgs_loop_minimum_segment_separation ||
      (rmgs_last_loop_closure_segment >= 0 &&
       pending.segment_id - rmgs_last_loop_closure_segment <
           rmgs_loop_minimum_closure_interval)) {
    return;
  }

  const auto loop_candidates = rmgs::FindLoopCandidates(
      rmgs_loopframe_poses,
      current_node,
      rmgs_loop_minimum_segment_separation,
      rmgs_loop_candidate_radius,
      static_cast<std::size_t>(rmgs_loop_maximum_candidates));
  if (loop_candidates.empty()) {
    return;
  }

  // Do not force the CUDA caching allocator to return memory here. RMGS maps
  // can occupy nearly all of an 8 GiB GPU, and emptyCache() then synchronizes
  // and migrates pages for minutes or hours. Cached blocks remain reusable by
  // the following export without changing tensor values.
  const auto global_gaussians = gaussian_pro->ExportRmgsLoopGaussians(
      static_cast<float>(rmgs_loop_target_options.minimum_opacity));
  rmgs::LoopGaussianVector source;
  source.reserve(global_gaussians.size() / std::max(1, pending.segment_id + 1));
  for (const auto& gaussian : global_gaussians) {
    if (gaussian.segment_id == pending.segment_id) {
      source.push_back(gaussian);
    }
  }

  int historical_node = -1;
  double candidate_distance = 0.0;
  rmgs::GaussianGicpResult best_alignment;
  for (const auto& candidate : loop_candidates) {
    const auto historical_views = collectRmgsHistoricalLoopViews(candidate.node_index);
    if (historical_views.empty()) {
      ROS_WARN_STREAM(
          "[RMGS][Loop] candidate " << candidate.node_index << " -> "
                                     << current_node
                                     << " has no neighboring supervisory views");
      continue;
    }
    ROS_INFO_STREAM(
        "[RMGS][Loop] testing candidate " << candidate.node_index << " -> "
                                           << current_node << " at "
                                           << candidate.spatial_distance << " m using "
                                           << historical_views.size()
                                           << " historical views");
    const auto target = rmgs::SelectLoopTargetGaussians(
        global_gaussians,
        historical_views,
        pending.segment_id,
        candidate.node_index,
        rmgs_loop_neighbor_segment_radius,
        rmgs_loop_target_options);
    int target_min_segment = std::numeric_limits<int>::max();
    int target_max_segment = std::numeric_limits<int>::min();
    for (const auto& gaussian : target) {
      target_min_segment = std::min(target_min_segment, gaussian.segment_id);
      target_max_segment = std::max(target_max_segment, gaussian.segment_id);
    }
    ROS_INFO_STREAM(
        "[RMGS][Loop] historical target for candidate " << candidate.node_index
        << " contains " << target.size() << " Gaussians from segment range "
        << (target.empty() ? -1 : target_min_segment) << ".."
        << (target.empty() ? -1 : target_max_segment));
    const auto alignment = rmgs::AlignGaussianSets(
        source, target, rmgs_gaussian_gicp_options);
    const double correction_translation =
        alignment.transform_target_source.translation().norm();
    const double correction_rotation =
        RotationAngle(alignment.transform_target_source.linear());
    const bool correction_is_plausible =
        correction_translation <= rmgs_loop_maximum_correction_translation &&
        correction_rotation <= rmgs_loop_maximum_correction_rotation_rad;
    ROS_INFO_STREAM(
        "[RMGS][Loop] Gaussian-GICP "
        << (alignment.accepted && correction_is_plausible ? "accepted" : "rejected")
        << " candidate " << candidate.node_index << " -> " << current_node
        << ": source=" << alignment.source_points
        << ", target=" << alignment.target_points
        << ", correspondences=" << alignment.correspondences
        << ", inlier_ratio=" << alignment.inlier_ratio
        << ", rmse=" << alignment.euclidean_rmse
        << ", mahalanobis=" << alignment.mean_mahalanobis_error
        << ", correction_t="
        << correction_translation
        << ", correction_deg="
        << correction_rotation * 180.0 / M_PI);
    if (alignment.accepted && !correction_is_plausible) {
      ROS_WARN_STREAM(
          "[RMGS][Loop] rejected implausible correction for candidate "
          << candidate.node_index << " -> " << current_node
          << ": translation=" << correction_translation
          << " m (maximum=" << rmgs_loop_maximum_correction_translation
          << "), rotation=" << correction_rotation * 180.0 / M_PI
          << " deg (maximum="
          << rmgs_loop_maximum_correction_rotation_rad * 180.0 / M_PI << ")");
      continue;
    }
    if (rmgs::IsBetterLoopAlignment(alignment, best_alignment)) {
      historical_node = candidate.node_index;
      candidate_distance = candidate.spatial_distance;
      best_alignment = alignment;
    }
  }
  if (historical_node < 0) {
    return;
  }
  ROS_INFO_STREAM(
      "[RMGS][Loop] selected candidate " << historical_node << " -> "
                                          << current_node << " at "
                                          << candidate_distance
                                          << " m with rmse="
                                          << best_alignment.euclidean_rmse
                                          << ", inlier_ratio="
                                          << best_alignment.inlier_ratio);

  rmgs::PoseGraphEdge loop_edge;
  loop_edge.from = historical_node;
  loop_edge.to = current_node;
  loop_edge.measurement_from_to =
      rmgs_loopframe_poses[historical_node].inverse() *
      best_alignment.transform_target_source * rmgs_loopframe_poses[current_node];
  loop_edge.translation_stddev = rmgs_loop_edge_translation_stddev;
  loop_edge.rotation_stddev_rad = rmgs_loop_edge_rotation_stddev_rad;
  loop_edge.loop = true;
  rmgs_pose_graph_edges.push_back(loop_edge);
  const auto graph_result = rmgs::OptimizeSegmentPoseGraph(
      rmgs_loopframe_poses, rmgs_pose_graph_edges, rmgs_pose_graph_options);
  if (!graph_result.converged) {
    rmgs_pose_graph_edges.pop_back();
    ROS_WARN_STREAM(
        "[RMGS][Loop] pose graph rejected candidate " << historical_node
                                                       << " -> " << current_node);
    return;
  }
  const auto previous_loopframe_poses = rmgs_loopframe_poses;
  const auto probe_before = rmgs_loop_photometric_guard_enabled
      ? evaluateRmgsLoopProbe(historical_node, pending.segment_id)
      : std::make_pair(
            std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::quiet_NaN());
  if (rmgs_loop_photometric_guard_enabled &&
      (!std::isfinite(probe_before.first) || !std::isfinite(probe_before.second))) {
    rmgs_pose_graph_edges.pop_back();
    ROS_WARN_STREAM(
        "[RMGS][Loop] rejected candidate " << historical_node << " -> "
        << current_node << " because the pre-commit photometric probe was unavailable");
    return;
  }
  applyRmgsPoseGraphCorrections(graph_result);
  if (rmgs_loop_photometric_guard_enabled) {
    const auto probe_after =
        evaluateRmgsLoopProbe(historical_node, pending.segment_id);
    const bool probe_unavailable =
        !std::isfinite(probe_after.first) || !std::isfinite(probe_after.second);
    const bool quality_regressed = !probe_unavailable &&
        (probe_after.first + rmgs_loop_maximum_probe_psnr_drop < probe_before.first ||
         probe_after.second + rmgs_loop_maximum_probe_ssim_drop < probe_before.second);
    ROS_INFO_STREAM(
        "[RMGS][Loop] photometric probe before/after: PSNR "
        << probe_before.first << " -> " << probe_after.first << ", SSIM "
        << probe_before.second << " -> " << probe_after.second);
    if (probe_unavailable || quality_regressed) {
      rmgs::PoseGraphResult rollback = graph_result;
      rollback.optimized_poses = previous_loopframe_poses;
      for (auto& correction : rollback.corrections) {
        correction = correction.inverse();
      }
      rollback.initial_cost = graph_result.final_cost;
      rollback.final_cost = graph_result.initial_cost;
      applyRmgsPoseGraphCorrections(rollback);
      rmgs_pose_graph_edges.pop_back();
      ROS_WARN_STREAM(
          "[RMGS][Loop] rolled back candidate " << historical_node << " -> "
          << current_node << " because the photometric probe "
          << (probe_unavailable ? "was unavailable" : "regressed"));
      return;
    }
  }
  rmgs_last_loop_closure_segment = pending.segment_id;
}
bool lioOptimization::processNextRmgsSegment() {
  PendingRmgsSegment pending;
  {
    std::lock_guard<std::mutex> lock(rmgs_pending_segments_mutex);
    if (rmgs_pending_segments.empty()) {
      return false;
    }
    pending = std::move(rmgs_pending_segments.front());
    rmgs_pending_segments.pop_front();
  }

  if (rmgs_ffm_request_only) {
    requestFfmAttributes(pending);
    return true;
  }
  if (rmgs_existing_means_dirty) {
    refreshRmgsExistingMeans();
  }

  const auto priors = rmgs_voxel_pca_fitter->Fit(pending.points);
  std::unique_ptr<rmgs::VoxelPcaFitter> fine_pca_fitter;
  std::unordered_map<rmgs::VoxelKey, rmgs::VoxelPcaPrior, rmgs::VoxelKeyHash> fine_priors;
  if (rmgs_multiscale_pca_enabled &&
      rmgs_fine_voxel_size < rmgs_voxel_pca_options.voxel_size) {
    auto fine_options = rmgs_voxel_pca_options;
    fine_options.voxel_size = rmgs_fine_voxel_size;
    fine_options.min_points = rmgs_fine_voxel_min_points;
    fine_pca_fitter = std::make_unique<rmgs::VoxelPcaFitter>(fine_options);
    fine_priors = fine_pca_fitter->Fit(pending.points);
    std::size_t fine_reliable_voxels = 0;
    std::size_t fine_reliable_points = 0;
    for (const auto& [key, prior] : fine_priors) {
      (void)key;
      if (prior.reliable) {
        ++fine_reliable_voxels;
        fine_reliable_points += prior.point_count;
      }
    }
    ROS_INFO_STREAM(
        "[RMGS][MULTISCALE_PCA] segment=" << pending.segment_id
        << " fine_voxel=" << rmgs_fine_voxel_size
        << " fine_voxels=" << fine_priors.size()
        << " fine_reliable=" << fine_reliable_voxels
        << " fine_reliable_points=" << fine_reliable_points
        << " coarse_voxel=" << rmgs_voxel_pca_options.voxel_size);
  }
  std::size_t plane_voxels = 0;
  std::size_t line_voxels = 0;
  std::size_t reliable_voxels = 0;
  std::size_t reliable_point_coverage = 0;
  std::vector<double> finite_directional_traces;
  finite_directional_traces.reserve(priors.size());
  for (const auto& [key, prior] : priors) {
    (void)key;
    if (prior.type == rmgs::GeometryType::kPlane) {
      ++plane_voxels;
    } else if (prior.type == rmgs::GeometryType::kLine) {
      ++line_voxels;
    }
    if (prior.reliable) {
      ++reliable_voxels;
      reliable_point_coverage += prior.point_count;
    }
    if (std::isfinite(prior.directional_covariance_trace) &&
        prior.type != rmgs::GeometryType::kUnreliable) {
      finite_directional_traces.push_back(prior.directional_covariance_trace);
    }
  }
  std::sort(finite_directional_traces.begin(), finite_directional_traces.end());
  auto trace_quantile = [&](double fraction) {
    if (finite_directional_traces.empty()) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    const std::size_t index = std::min(
        finite_directional_traces.size() - 1,
        static_cast<std::size_t>(fraction * (finite_directional_traces.size() - 1)));
    return finite_directional_traces[index];
  };
  ROS_INFO_STREAM(
      "[RMGS] segment " << pending.segment_id << " PCA stats: voxels=" << priors.size()
                         << ", plane=" << plane_voxels << ", line=" << line_voxels
                         << ", reliable=" << reliable_voxels
                         << ", reliable_points=" << reliable_point_coverage
                         << ", trace_p50=" << trace_quantile(0.5)
                         << ", trace_p90=" << trace_quantile(0.9));
  std::vector<rmgs::InitPoint> init_points;
  init_points.reserve(pending.points.size());
  for (const auto& point : pending.points) {
    rmgs::InitPoint init_point;
    init_point.position_world = point.position;
    init_point.color = point.color;
    init_points.push_back(std::move(init_point));
  }

  rmgs::CanonicalAssociationResult canonical_association;
  int64_t canonical_fused_gaussians = 0;
  if (rmgs_canonical_surface_manager &&
      rmgs_canonical_surface_options.enabled &&
      is_gs_started && gaussian_pro) {
    const auto canonical_records = gaussian_pro->ExportRmgsCanonicalPlaneRecords();
    rmgs_canonical_surface_manager->Rebuild(canonical_records);
    canonical_association = rmgs_canonical_surface_manager->Associate(
        pending.segment_id, init_points, priors, *rmgs_voxel_pca_fitter);
    init_points.swap(canonical_association.novel_points);

    canonical_fused_gaussians = gaussian_pro->FuseRmgsCanonicalAppearance(
        canonical_association.fusion_observations,
        static_cast<float>(rmgs_canonical_surface_options.appearance_fusion_weight));
    const auto& stats = canonical_association.stats;
    ROS_INFO_STREAM(
        "[RMGS][Canonical] segment=" << pending.segment_id
        << " records=" << canonical_records.size()
        << " input=" << stats.input_points
        << " reliable_plane=" << stats.reliable_plane_points
        << " associated=" << stats.associated_points
        << " novel=" << stats.novel_points
        << " fused_gaussians=" << canonical_fused_gaussians
        << " mean_match_m=" << stats.mean_match_distance_m
        << " mean_normal_m=" << stats.mean_normal_distance_m
        << " candidate_tests=" << stats.candidate_tests);
  }

  if (init_points.empty()) {
    ROS_INFO_STREAM(
        "[RMGS][Canonical] segment " << pending.segment_id
        << " is fully represented by existing canonical surfaces; no new Gaussians inserted");
    rmgs_latest_inserted_segment_id =
        std::max(rmgs_latest_inserted_segment_id, pending.segment_id);
    rmgs_optimization_iterations_since_insert = 0;
    registerRmgsSegmentAndMaybeCloseLoop(pending);
    return true;
  }

  auto ffm_provider = requestFfmAttributes(pending);
  rmgs::CascadedInitStats init_stats;
  const auto initialized = rmgs_cascaded_initializer->InitializeSegment(
      pending.segment_id,
      init_points,
      pending.loopframe_views,
      priors,
      *rmgs_voxel_pca_fitter,
      ffm_provider.get(),
      rmgs_existing_means,
      fine_pca_fitter ? &fine_priors : nullptr,
      fine_pca_fitter.get(),
      &init_stats);
  ROS_INFO_STREAM(
      "[RMGS][CascadeStats] segment=" << pending.segment_id
      << " input=" << init_stats.input_points
      << " views=" << init_stats.views
      << " proj_valid=" << init_stats.valid_projections << "/" << init_stats.projection_attempts
      << " raster=" << init_stats.raster_projections
      << " ffm_queries=" << init_stats.ffm_queries
      << " ffm_valid=" << init_stats.ffm_valid_candidates
      << " candidates=model:" << init_stats.model_candidates
      << ",pca_fine:" << init_stats.pca_fine_candidates
      << ",pca_coarse:" << init_stats.pca_coarse_candidates
      << ",heur:" << init_stats.heuristic_candidates
      << " duplicate=" << init_stats.duplicate_rejects
      << " duplicate_by_branch=model:" << init_stats.duplicate_model_rejects
      << ",pca_fine:" << init_stats.duplicate_pca_fine_rejects
      << ",pca_coarse:" << init_stats.duplicate_pca_coarse_rejects
      << ",heur:" << init_stats.duplicate_heuristic_rejects
      << " accepted=model:" << init_stats.accepted_model
      << ",pca_fine:" << init_stats.accepted_pca_fine
      << ",pca_coarse:" << init_stats.accepted_pca_coarse
      << ",heur:" << init_stats.accepted_heuristic
      << " invalid=" << init_stats.invalid_position_rejects
      << " beta=" << init_stats.beta
      << " ms=projection:" << init_stats.projection_ms
      << ",ffm:" << init_stats.ffm_select_ms
      << ",classify_build:" << init_stats.classify_build_ms
      << ",total:" << init_stats.total_ms);
  if (initialized.empty()) {
    ROS_WARN_STREAM("[RMGS] segment " << pending.segment_id << " produced no unique Gaussians");
    return true;
  }

  std::array<int, 3> branch_counts = {0, 0, 0};
  int lidar_plane_gaussian_count = 0;
  std::array<std::vector<double>, 3> branch_max_scales;
  for (const auto& gaussian : initialized) {
    const int branch = static_cast<int>(gaussian.branch);
    ++branch_counts[branch];
    if (gaussian.has_lidar_plane) {
      ++lidar_plane_gaussian_count;
    }
    const double maximum_scale = gaussian.log_scale.array().exp().maxCoeff();
    if (std::isfinite(maximum_scale)) {
      branch_max_scales[branch].push_back(maximum_scale);
    }
  }
  for (auto& scales : branch_max_scales) {
    std::sort(scales.begin(), scales.end());
  }
  const auto branch_scale_quantile = [&branch_max_scales](int branch, double fraction) {
    const auto& scales = branch_max_scales[branch];
    if (scales.empty()) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    const std::size_t index = std::min(
        scales.size() - 1,
        static_cast<std::size_t>(fraction * (scales.size() - 1)));
    return scales[index];
  };
  ROS_INFO_STREAM(
      "[RMGS] segment " << pending.segment_id
                         << " initial max-axis p50/p90 m: model="
                         << branch_scale_quantile(0, 0.5) << "/"
                         << branch_scale_quantile(0, 0.9) << ", PCA="
                         << branch_scale_quantile(1, 0.5) << "/"
                         << branch_scale_quantile(1, 0.9) << ", heuristic="
                         << branch_scale_quantile(2, 0.5) << "/"
                         << branch_scale_quantile(2, 0.9));
  rmgs::GaussianTensorBatch batch = MakeRmgsTensorBatch(initialized, gsmodelParams.sh_degree);

  if (!is_gs_started) {
    gaussian_pro->Create_from_rmgs(gsoptimParams, batch, 1.f);
    if (rmgs_defer_optimization_until_input_idle_seconds <= 0.0) {
      const int minimum_trainable_segment = std::max(
          0, pending.segment_id - rmgs_recent_segment_count + 1);
      if (rmgs_sparse_optimizer) {
        gaussian_pro->RmgsSparseTrainingSetup(
            gsoptimParams, rmgs_visibility_ba_enabled ? 0 : minimum_trainable_segment);
      } else {
        rmgs::InitializeOptimizerIfNeeded(*gaussian_pro, gsoptimParams);
      }
    }
    is_gs_started = true;
  } else {
    const int64_t incoming_count = batch.xyz.size(0);
    const int64_t maximum_count = std::max(0, rmgs_max_gaussians);
    if (maximum_count > 0) {
      if (incoming_count >= maximum_count) {
        ROS_ERROR_STREAM(
            "[RMGS] segment " << pending.segment_id << " contains " << incoming_count
                               << " Gaussians, which is not below rmgs/max_gaussians="
                               << maximum_count << "; skipping the segment");
        return true;
      }
      const int64_t current_count = gaussian_pro->Get_xyz().size(0);
      if (current_count + incoming_count > maximum_count) {
        const int64_t configured_headroom = std::min<int64_t>(
            rmgs_max_gaussian_headroom, maximum_count - 1);
        const int64_t reserved_count =
            std::max(incoming_count, configured_headroom);
        const int64_t target_before_insert =
            std::max<int64_t>(1, maximum_count - reserved_count);
        const int minimum_preserved_segment = std::max(
            0, pending.segment_id - rmgs_recent_segment_count + 1);
        const auto capacity_prune_start = std::chrono::steady_clock::now();
        const int removed = gaussian_pro->PruneToMaximumCount(
            target_before_insert,
            minimum_preserved_segment,
            rmgs_max_gaussians_minimum_per_historical_segment,
            rmgs_capacity_balance_by_initial_segment_count);
        const auto capacity_prune_elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - capacity_prune_start).count();
        if (removed > 0) {
          rmgs_existing_means_dirty = true;
        }
        ROS_INFO_STREAM(
            "[RMGS] capacity-pruned " << removed << " low-opacity Gaussians before segment "
                                       << pending.segment_id << " (remaining="
                                       << gaussian_pro->Get_xyz().size(0)
                                       << ", reserved=" << reserved_count
                                       << ", maximum=" << maximum_count
                                       << ", elapsed_ms=" << capacity_prune_elapsed_ms << ")");
      }
    }
    gaussian_pro->addRmgsPrimitives(gsoptimParams, batch, iter, 1.f);
  }
  rmgs_latest_inserted_segment_id =
      std::max(rmgs_latest_inserted_segment_id, pending.segment_id);

  rmgs_existing_means.reserve(rmgs_existing_means.size() + initialized.size());
  for (const auto& gaussian : initialized) {
    rmgs_existing_means.push_back(gaussian.mean);
  }
  ROS_INFO_STREAM(
      "[RMGS] inserted segment " << pending.segment_id << ": " << initialized.size()
                                 << " Gaussians (model=" << branch_counts[0]
                                 << ", PCA=" << branch_counts[1]
                                 << ", heuristic=" << branch_counts[2]
                                 << ", lidar_plane=" << lidar_plane_gaussian_count << ")");
  registerRmgsSegmentAndMaybeCloseLoop(pending);
  return true;
}
