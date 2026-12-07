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
#include <torch/nn/functional/pooling.h>
#include <sstream>
#include "gs/loss_utils.cuh"

#define DEBUG_FILE_DIR(name) (std::string(std::string(ROOT_DIR) + "output/" + name))

namespace {















}  // namespace

cloudFrame::cloudFrame(std::vector<point3D>& point_frame_, state* p_state_) {
  point_frame.insert(point_frame.end(), point_frame_.begin(), point_frame_.end());

  p_state = p_state_;
}

cloudFrame::cloudFrame(cloudFrame* p_cloud_frame) {
  time_sweep_begin = p_cloud_frame->time_sweep_begin;
  time_sweep_end = p_cloud_frame->time_sweep_end;
  time_frame_begin = p_cloud_frame->time_frame_begin;
  time_frame_end = p_cloud_frame->time_frame_end;

  id = p_cloud_frame->id;
  sub_id = p_cloud_frame->sub_id;
  frame_id = p_cloud_frame->frame_id;

  p_state = p_cloud_frame->p_state;

  point_frame.insert(point_frame.end(), p_cloud_frame->point_frame.begin(), p_cloud_frame->point_frame.end());

  offset_begin = p_cloud_frame->offset_begin;
  offset_end = p_cloud_frame->offset_end;
  dt_offset = p_cloud_frame->dt_offset;
}

void cloudFrame::release() {
  std::vector<point3D>().swap(point_frame);
  if (p_state != nullptr) {
    p_state->release();
    delete p_state;
    p_state = nullptr;
  }

  if (!rgb_image.empty()) {
    rgb_image.release();
  }

  if (!gray_image.empty()) {
    gray_image.release();
  }
}

bool cloudFrame::if2dPointsAvailable(const double& u, const double& v, const double& scale, double fov_mar) {
  double used_fov_margin = p_state->fov_margin;

  if (fov_mar > 0.0)
    used_fov_margin = fov_mar;

  if ((u / scale >= (used_fov_margin * image_cols + 1)) &&
      (std::ceil(u / scale) < ((1 - used_fov_margin) * image_cols)) &&
      (v / scale >= (used_fov_margin * image_rows + 1)) &&
      (std::ceil(v / scale) < ((1 - used_fov_margin) * image_rows)))
    return true;
  else
    return false;
}

bool cloudFrame::getRgb(const double& u, const double& v, int& r, int& g, int& b) {
  r = rgb_image.at<cv::Vec3b>(v, u)[2];
  g = rgb_image.at<cv::Vec3b>(v, u)[1];
  b = rgb_image.at<cv::Vec3b>(v, u)[0];

  return true;
}

template <typename T>
inline T getSubPixel(cv::Mat& mat, const double& row, const double& col, double pyramid_layer = 0) {
  int floor_row = floor(row);
  int floor_col = floor(col);

  double frac_row = row - floor_row;
  double frac_col = col - floor_col;

  int ceil_row = floor_row + 1;
  int ceil_col = floor_col + 1;

  if (pyramid_layer != 0) {
    int pos_bias = pow(2, pyramid_layer - 1);

    floor_row -= pos_bias;
    floor_col -= pos_bias;
    ceil_row += pos_bias;
    ceil_row += pos_bias;
  }

  return ((1.0 - frac_row) * (1.0 - frac_col) * (T)mat.ptr<T>(floor_row)[floor_col]) +
         (frac_row * (1.0 - frac_col) * (T)mat.ptr<T>(ceil_row)[floor_col]) +
         ((1.0 - frac_row) * frac_col * (T)mat.ptr<T>(floor_row)[ceil_col]) +
         (frac_row * frac_col * (T)mat.ptr<T>(ceil_row)[ceil_col]);
}

Eigen::Vector3d cloudFrame::getRgb(double& u, double& v, int layer, Eigen::Vector3d* rgb_dx, Eigen::Vector3d* rgb_dy) {
  const int ssd = 5;

  cv::Vec3b rgb = getSubPixel<cv::Vec3b>(rgb_image, v, u, layer);

  if (rgb_dx != nullptr) {
    cv::Vec3f rgb_left(0, 0, 0), rgb_right(0, 0, 0);

    float pixel_dif = 0;

    for (int bias_idx = 1; bias_idx < ssd; bias_idx++) {
      rgb_left += getSubPixel<cv::Vec3b>(rgb_image, v, u - bias_idx, layer);
      rgb_right += getSubPixel<cv::Vec3b>(rgb_image, v, u + bias_idx, layer);
      pixel_dif += 2 * bias_idx;
    }

    cv::Vec3f cv_rgb_dx = rgb_right - rgb_left;
    *rgb_dx = Eigen::Vector3d(cv_rgb_dx(0), cv_rgb_dx(1), cv_rgb_dx(2)) / pixel_dif;
  }

  if (rgb_dy != nullptr) {
    cv::Vec3f rgb_down(0, 0, 0), rgb_up(0, 0, 0);

    float pixel_dif = 0;

    for (int bias_idx = 1; bias_idx < ssd; bias_idx++) {
      rgb_down += getSubPixel<cv::Vec3b>(rgb_image, v - bias_idx, u, layer);
      rgb_up += getSubPixel<cv::Vec3b>(rgb_image, v + bias_idx, u, layer);
      pixel_dif += 2 * bias_idx;
    }

    cv::Vec3f cv_rgb_dy = rgb_up - rgb_down;
    *rgb_dy = Eigen::Vector3d(cv_rgb_dy(0), cv_rgb_dy(1), cv_rgb_dy(2)) / pixel_dif;
  }

  return Eigen::Vector3d(rgb(0), rgb(1), rgb(2));
}

bool cloudFrame::project3dTo2d(const pcl::PointXYZI& point_in, double& u, double& v, const double& scale) {
  Eigen::Vector3d point_world(point_in.x, point_in.y, point_in.z);

  Eigen::Vector3d point_camera = p_state->q_camera_world.toRotationMatrix() * point_world + p_state->t_camera_world;

  if (point_camera(2, 0) < 0.001) {
    return false;
  }

  u = (point_camera(0) * p_state->fx / point_camera(2) + p_state->cx) * scale;
  v = (point_camera(1) * p_state->fy / point_camera(2) + p_state->cy) * scale;

  return true;
}

bool cloudFrame::project3dPointInThisImage(
    const pcl::PointXYZI& point_in,
    double& u,
    double& v,
    pcl::PointXYZRGB* rgb_point,
    double intrinsic_scale) {
  if (project3dTo2d(point_in, u, v, intrinsic_scale) == false)
    return false;

  if (if2dPointsAvailable(u, v, intrinsic_scale) == false)
    return false;

  if (rgb_point != nullptr) {
    int r = 0;
    int g = 0;
    int b = 0;
    getRgb(u, v, r, g, b);
    rgb_point->x = point_in.x;
    rgb_point->y = point_in.y;
    rgb_point->z = point_in.z;
    rgb_point->r = r;
    rgb_point->g = g;
    rgb_point->b = b;
    rgb_point->a = 255;
  }

  return true;
}

bool cloudFrame::project3dPointInThisImage(
    const Eigen::Vector3d& point_in,
    double& u,
    double& v,
    pcl::PointXYZRGB* rgb_point,
    double intrinsic_scale) {
  pcl::PointXYZI temp_point;
  temp_point.x = point_in(0);
  temp_point.y = point_in(1);
  temp_point.z = point_in(2);

  return project3dPointInThisImage(temp_point, u, v, rgb_point, intrinsic_scale);
}

void cloudFrame::refreshPoseForProjection() {
  p_state->q_camera_world = p_state->q_world_camera.inverse();
  p_state->t_camera_world = -p_state->q_camera_world.toRotationMatrix() * p_state->t_world_camera;
}

estimationSummary::estimationSummary() {}

void estimationSummary::release() {}

lioOptimization::lioOptimization() {
  allocateMemory();

  readParameters();

  if (registered_frontend_enabled && external_pose_enabled) {
    throw std::runtime_error(
        "registered_frontend_enabled and external_pose_enabled are mutually exclusive; "
        "FAST-LIVO2 registered frontend must be the sole pose authority");
  }
  if (registered_frontend_enabled) {
    // The registered FAST-LIVO2 frontend is the sole pose/deskew authority.
    // Drop the legacy internal ESKF object so it cannot silently influence
    // covariance, pose, or future control flow in this mode.
    eskf_pro.reset();
  }

  ROS_INFO_STREAM(
      "[RMGS][PoseAuthority] source="
      << (registered_frontend_enabled
              ? "FAST_LIVO2_REGISTERED"
              : (external_pose_enabled ? "EXTERNAL" : "INTERNAL_LIO"))
      << " image_time_offset_seconds=" << image_time_offset_seconds
      << " motion_compensation="
      << (odometry_options.motion_compensation == IMU ? "IMU" : "CONSTANT_VELOCITY")
      << " external_consistent_deskew="
      << (external_pose_consistent_deskew ? "true" : "false"));

  if (external_pose_enabled && !loadExternalPoseTrajectory()) {
    throw std::runtime_error("Failed to load the configured external pose trajectory");
  }

  gaussian_pro.reset(new GaussianModel(gsmodelParams.sh_degree));
  if (rmgs_enabled) {
    rmgs_cascaded_init_options.sh_rest_dimensions =
        3 * ((gsmodelParams.sh_degree + 1) * (gsmodelParams.sh_degree + 1) - 1);
    rmgs_voxel_pca_fitter = std::make_unique<rmgs::VoxelPcaFitter>(rmgs_voxel_pca_options);
    rmgs_loopframe_segmenter = std::make_unique<rmgs::LoopframeSegmenter>(rmgs_loopframe_options);
    rmgs_cascaded_initializer =
        std::make_unique<rmgs::CascadedInitializer>(rmgs_cascaded_init_options);
    rmgs_canonical_surface_manager =
        std::make_unique<rmgs::CanonicalSurfaceManager>(rmgs_canonical_surface_options);
  }

  initialValue();

  pub_odom = nh.advertise<nav_msgs::Odometry>("/Odometry", 5);

  if (ENABLE_PUBLISH) {
    pub_cloud_body = nh.advertise<sensor_msgs::PointCloud2>("/cloud_registered_current", 2);
    pub_cloud_world = nh.advertise<sensor_msgs::PointCloud2>("/cloud_global_map", 2);
    pub_path = nh.advertise<nav_msgs::Path>("/path", 5);
    pub_cloud_color = nh.advertise<sensor_msgs::PointCloud2>("/color_global_map", 2);
    pub_cloud_test = nh.advertise<sensor_msgs::PointCloud2>("/pub_cloud_test", 2);
    pub_cloud_color_vec.resize(1000);
  }

  if (registered_frontend_enabled) {
    registered_image_filter = std::make_unique<RmgsRegisteredImageFilter>();
    registered_raw_image_sub = nh.subscribe<sensor_msgs::Image>(
        registered_image_topic, registered_sync_queue_size,
        &lioOptimization::registeredFrontendImageHandler, this);
    registered_cloud_sub.reset(new message_filters::Subscriber<sensor_msgs::PointCloud2>(
        nh, registered_cloud_topic, registered_sync_queue_size));
    registered_odom_sub.reset(new message_filters::Subscriber<nav_msgs::Odometry>(
        nh, registered_odom_topic, registered_sync_queue_size));
    registered_sync.reset(new message_filters::Synchronizer<RegisteredSyncPolicy>(
        RegisteredSyncPolicy(registered_sync_queue_size),
        *registered_image_filter, *registered_cloud_sub, *registered_odom_sub));
    registered_sync->setMaxIntervalDuration(ros::Duration(registered_max_sync_gap_seconds));
    registered_sync->registerCallback(boost::bind(
        &lioOptimization::registeredFrontendHandler, this,
        boost::placeholders::_1, boost::placeholders::_2, boost::placeholders::_3));
    ROS_INFO_STREAM("[RMGS][REGISTERED] frontend enabled image=" << registered_image_topic
                    << " cloud=" << registered_cloud_topic
                    << " odom=" << registered_odom_topic
                    << " world=" << registered_world_frame
                    << " image_time_offset=" << registered_image_time_offset_seconds
                    << " max_sync_gap=" << registered_max_sync_gap_seconds);
  } else {
    if (cloud_pro->getLidarType() == LIVOX)
      sub_cloud_ori = nh.subscribe<livox_ros_driver2::CustomMsg>(lidar_topic, 20, &lioOptimization::livoxHandler, this);
    else
      sub_cloud_ori =
          nh.subscribe<sensor_msgs::PointCloud2>(lidar_topic, 20, &lioOptimization::standardCloudHandler, this);

    sub_imu_ori = nh.subscribe<sensor_msgs::Imu>(imu_topic, 500, &lioOptimization::imuHandler, this);

    if (image_type == RGB8)
      sub_img_ori = nh.subscribe(image_topic, 20, &lioOptimization::imageHandler, this);
    else if (image_type == COMPRESSED)
      sub_img_ori = nh.subscribe(image_topic, 20, &lioOptimization::compressedImageHandler, this);
  }

  check_timer = nh.createTimer(ros::Duration(1000.0), &lioOptimization::heartHandler, this);

  path.header.stamp = ros::Time::now();
  path.header.frame_id = "camera_init";
  points_world.reset(new pcl::PointCloud<pcl::PointXYZI>());

  gpmap_pro.reset(new GSLIVM::GpMap(gp_options_));
  gpprocess_pro.reset(new gpProcess(gp_options_));
}










void lioOptimization::allocateMemory() {
  cloud_pro.reset(new cloudProcessing());
  eskf_pro.reset(new eskfEstimator());
  img_pro.reset(new imageProcessing());

  color_points_world.reset(new pcl::PointCloud<pcl::PointXYZRGB>());

  conv_window = gaussian_splatting::create_window(window_size, channel).to(torch::kFloat32).to(torch::kCUDA, true);
  // blue sky
  // background = gsmodelParams.white_background
  //                  ? torch::tensor({0.38f, 0.482f, 0.59f})
  //                  : torch::tensor({0.f, 0.f, 0.f}, torch::TensorOptions().dtype(torch::kFloat32)).to(torch::kCUDA);
  // white sky
  background = gsmodelParams.white_background
                   ? torch::tensor({1.0f, 1.0f, 1.0f})
                   : torch::tensor({0.f, 0.f, 0.f}, torch::TensorOptions().dtype(torch::kFloat32)).to(torch::kCUDA);
}

void lioOptimization::initialValue() {
  laser_point_cov = 0.001;

  G = vec3FromArray(v_G);
  G_norm = G.norm();

  // Til
  R_imu_lidar = mat33FromArray(v_extrin_R_imu_lidar);
  t_imu_lidar = vec3FromArray(v_extrin_t_imu_lidar);
  Til.block<3, 3>(0, 0) = R_imu_lidar;
  Til.block<3, 1>(0, 3) = t_imu_lidar;

  // Tic
  R_imu_camera = mat33FromArray(v_extrin_R_imu_camera);
  t_imu_camera = vec3FromArray(v_extrin_t_imu_camera);
  Eigen::Matrix4d Tic = Eigen::Matrix4d::Identity();
  Tic.block<3, 3>(0, 0) = R_imu_camera;
  Tic.block<3, 1>(0, 3) = t_imu_camera;

  cloud_pro->setExtrinR(R_imu_lidar);
  cloud_pro->setExtrinT(t_imu_lidar);

  img_pro->setCameraIntrinsic(v_camera_intrinsic);
  img_pro->setCameraDistCoeffs(v_camera_dist_coeffs);
  img_pro->initCameraParams();
  img_pro->setExtrinR(R_imu_camera);
  img_pro->setExtrinT(t_imu_camera);

  // Tcl
  Tcl = Tic.inverse() * Til;
  R_camera_lidar = Tcl.block<3, 3>(0, 0);
  t_camera_lidar = Tcl.block<3, 1>(0, 3);

  dt_sum = 0;

  start_time_img = -1.0;

  last_time_lidar = -1.0;
  last_time_imu = -1.0;
  last_time_img = -1.0;
  last_get_measurement = -1.0;
  last_rendering = false;
  last_time_frame = -1.0;
  current_time = -1.0;

  index_frame = 1;

  odometry_options.optimize_options.init_num_frames = odometry_options.init_num_frames;

  img_pro->printParameter();
  // std::cout << "R_imu_lidar: \n" << std::fixed << R_imu_lidar << std::endl;
  // std::cout << "t_imu_lidar: \n" << std::fixed << t_imu_lidar.transpose() << std::endl;
  // std::cout << "R_camera_lidar: \n" << std::fixed << R_camera_lidar << std::endl;
  // std::cout << "t_camera_lidar: \n" << std::fixed << t_camera_lidar.transpose() << std::endl;
}

void lioOptimization::addPointToMap(
    voxelHashMap& map,
    rgbPoint& point,
    double voxel_size,
    int max_num_points_in_voxel,
    double min_distance_points,
    int min_num_points,
    cloudFrame* p_frame) {
  short kx = static_cast<short>(point.getPosition().x() / voxel_size);
  short ky = static_cast<short>(point.getPosition().y() / voxel_size);
  short kz = static_cast<short>(point.getPosition().z() / voxel_size);

  voxelHashMap::iterator search = map.find(voxel(kx, ky, kz));

  if (search != map.end()) {
    auto& voxel_block = (search.value());

    if (!voxel_block.IsFull()) {
      double sq_dist_min_to_points = 10 * voxel_size * voxel_size;

      for (int i(0); i < voxel_block.NumPoints(); ++i) {
        auto& _point = voxel_block.points[i];
        double sq_dist = (_point.getPosition() - point.getPosition()).squaredNorm();
        if (sq_dist < sq_dist_min_to_points) {
          sq_dist_min_to_points = sq_dist;
        }
      }

      if (sq_dist_min_to_points > (min_distance_points * min_distance_points)) {
        if (min_num_points <= 0 || voxel_block.NumPoints() >= min_num_points) {
          voxel_block.AddPoint(point);
          addPointToPcl(points_world, point, p_frame);
        }
      }
    }
  } else {
    if (min_num_points <= 0) {
      voxelBlock voxel_block(max_num_points_in_voxel);
      voxel_block.AddPoint(point);
      map[voxel(kx, ky, kz)] = std::move(voxel_block);
    }
  }
}

void lioOptimization::addPointToColorMap(
    voxelHashMap& map,
    rgbPoint& point,
    double voxel_size,
    int max_num_points_in_voxel,
    double min_distance_points,
    int min_num_points,
    cloudFrame* p_frame,
    std::vector<voxelId>& voxels_recent_visited_temp) {
  bool add_point = true;

  int point_map_kx = static_cast<short>(point.getPosition().x() / min_distance_points);
  int point_map_ky = static_cast<short>(point.getPosition().y() / min_distance_points);
  int point_map_kz = static_cast<short>(point.getPosition().z() / min_distance_points);

  int kx = static_cast<short>(point.getPosition().x() / voxel_size);
  int ky = static_cast<short>(point.getPosition().y() / voxel_size);
  int kz = static_cast<short>(point.getPosition().z() / voxel_size);

  if (hashmap_3d_points.if_exist(point_map_kx, point_map_ky, point_map_kz)) {
    add_point = false;
  }

  voxelHashMap::iterator search = map.find(voxel(kx, ky, kz));

  if (search != map.end()) {
    auto& voxel_block = (search.value());

    if (!voxel_block.IsFull()) {
      if (min_num_points <= 0 || voxel_block.NumPoints() >= min_num_points) {
        voxel_block.AddPoint(point);

        if (add_point) {
          std::lock_guard<std::mutex> lock(*img_pro->map_tracker->mutex_rgb_points_vec);
          point.point_index = img_pro->map_tracker->rgb_points_vec.size();
          img_pro->map_tracker->rgb_points_vec.push_back(&voxel_block.points.back());
          hashmap_3d_points.insert(
              point_map_kx, point_map_ky, point_map_kz, img_pro->map_tracker->rgb_points_vec.back());
        }
      }
    }

    if (fabs(p_frame->time_sweep_end - img_pro->time_last_process) > 1e-5 &&
        fabs(voxel_block.last_visited_time - p_frame->time_sweep_end) > 1e-5) {
      voxel_block.last_visited_time = p_frame->time_sweep_end;
      voxels_recent_visited_temp.push_back(voxelId(kx, ky, kz));
    }
  } else {
    if (min_num_points <= 0) {
      voxelBlock voxel_block(max_num_points_in_voxel);
      voxel_block.AddPoint(point);
      map[voxel(kx, ky, kz)] = std::move(voxel_block);

      if (add_point) {
        std::lock_guard<std::mutex> lock(*img_pro->map_tracker->mutex_rgb_points_vec);
        point.point_index = img_pro->map_tracker->rgb_points_vec.size();
        img_pro->map_tracker->rgb_points_vec.push_back(&map[voxel(kx, ky, kz)].points.back());
        hashmap_3d_points.insert(point_map_kx, point_map_ky, point_map_kz, img_pro->map_tracker->rgb_points_vec.back());
      }

      if (fabs(p_frame->time_sweep_end - img_pro->time_last_process) > 1e-5 &&
          fabs(map[voxel(kx, ky, kz)].last_visited_time - p_frame->time_sweep_end) > 1e-5) {
        map[voxel(kx, ky, kz)].last_visited_time = p_frame->time_sweep_end;
        voxels_recent_visited_temp.push_back(voxelId(kx, ky, kz));
      }
    }
  }
}

void lioOptimization::addPointsToMap(
    voxelHashMap& map,
    cloudFrame* p_frame,
    double voxel_size,
    int max_num_points_in_voxel,
    double min_distance_points,
    int min_num_points,
    bool to_rendering) {
  if (to_rendering) {
    voxels_recent_visited_temp.clear();
    std::vector<voxelId>().swap(voxels_recent_visited_temp);
  }

  int number_of_voxels_before_add = voxels_recent_visited_temp.size();

  int point_idx = 0;

  for (const auto& point : p_frame->point_frame) {
    rgbPoint rgb_point(point.point);
    addPointToMap(map, rgb_point, voxel_size, max_num_points_in_voxel, min_distance_points, min_num_points, p_frame);

    if (point_idx % map_options.add_point_step == 0)
      addPointToColorMap(
          color_voxel_map,
          rgb_point,
          map_options.size_voxel_map,
          map_options.max_num_points_in_voxel,
          map_options.min_distance_points,
          0,
          p_frame,
          voxels_recent_visited_temp);

    point_idx++;
  }

  if (to_rendering) {
    img_pro->map_tracker->voxels_recent_visited.clear();
    std::vector<voxelId>().swap(img_pro->map_tracker->voxels_recent_visited);
    img_pro->map_tracker->voxels_recent_visited = voxels_recent_visited_temp;
    img_pro->map_tracker->number_of_new_visited_voxel =
        img_pro->map_tracker->voxels_recent_visited.size() - number_of_voxels_before_add;
  }

  if (ENABLE_PUBLISH) {
    publishCLoudWorld(pub_cloud_world, points_world, p_frame);
  }
  points_world->clear();
}

void lioOptimization::removePointsFarFromLocation(voxelHashMap& map, const Eigen::Vector3d& location, double distance) {
  std::vector<voxel> voxels_to_erase;

  for (auto& pair : map) {
    rgbPoint rgb_point = pair.second.points[0];
    Eigen::Vector3d pt = rgb_point.getPosition();
    if ((pt - location).squaredNorm() > (distance * distance)) {
      voxels_to_erase.push_back(pair.first);
    }
  }

  for (auto& vox : voxels_to_erase)
    map.erase(vox);

  std::vector<voxel>().swap(voxels_to_erase);
}

size_t lioOptimization::mapSize(const voxelHashMap& map) {
  size_t map_size(0);
  for (auto& itr_voxel_map : map) {
    map_size += (itr_voxel_map.second).NumPoints();
  }
  return map_size;
}

void lioOptimization::standardCloudHandler(const sensor_msgs::PointCloud2::ConstPtr& msg) {
  assert(msg->header.stamp.toSec() > last_time_lidar);

  cloud_pro->process(msg, point_buffer);

  assert(msg->header.stamp.toSec() > last_time_lidar);
  last_time_lidar = msg->header.stamp.toSec();
}

void lioOptimization::livoxHandler(const livox_ros_driver2::CustomMsg::ConstPtr& msg) {
  assert(msg->header.stamp.toSec() > last_time_lidar);

  cloud_pro->livoxHandler(msg, point_buffer);

  assert(msg->header.stamp.toSec() > last_time_lidar);
  last_time_lidar = msg->header.stamp.toSec();
}

void lioOptimization::heartHandler(const ros::TimerEvent& event) {
  if (!rmgs_enabled && is_gs_started && !is_received_data) {
    stop_thread = true;
  }
  is_received_data = false;
}

void lioOptimization::imuHandler(const sensor_msgs::Imu::ConstPtr& msg) {
  is_received_data = true;
  sensor_msgs::Imu::Ptr msg_temp(new sensor_msgs::Imu(*msg));

  if (abs(time_diff) > 0.1 && time_diff_enable) {
    msg_temp->header.stamp = ros::Time().fromSec(time_diff + msg->header.stamp.toSec());
  }

  assert(msg_temp->header.stamp.toSec() > last_time_imu);

  imu_buffer.push(msg_temp);

  assert(msg_temp->header.stamp.toSec() > last_time_imu);
  last_time_imu = msg_temp->header.stamp.toSec();

  if (last_get_measurement < 0) {
    last_get_measurement = last_time_imu;
  }
}

void lioOptimization::registeredFrontendImageHandler(
    const sensor_msgs::ImageConstPtr& image_msg) {
  if (!registered_frontend_enabled || !registered_image_filter || !image_msg) {
    return;
  }
  if (std::abs(registered_image_time_offset_seconds) < 1e-12) {
    registered_image_filter->Add(image_msg);
    return;
  }
  sensor_msgs::ImagePtr shifted(new sensor_msgs::Image(*image_msg));
  shifted->header.stamp += ros::Duration(registered_image_time_offset_seconds);
  registered_image_filter->Add(shifted);
}

void lioOptimization::registeredFrontendHandler(
    const sensor_msgs::ImageConstPtr& image_msg,
    const sensor_msgs::PointCloud2ConstPtr& cloud_msg,
    const nav_msgs::OdometryConstPtr& odometry_msg) {
  if (!registered_frontend_enabled || !image_msg || !cloud_msg || !odometry_msg) return;
  ++registered_received;
  const double image_stamp = image_msg->header.stamp.toSec();
  const double cloud_stamp = cloud_msg->header.stamp.toSec();
  const double odom_stamp = odometry_msg->header.stamp.toSec();
  const double min_stamp = std::min(image_stamp, std::min(cloud_stamp, odom_stamp));
  const double max_stamp = std::max(image_stamp, std::max(cloud_stamp, odom_stamp));
  const double sync_gap = max_stamp - min_stamp;
  if (!std::isfinite(sync_gap) || sync_gap > registered_max_sync_gap_seconds + 1e-9) {
    ++registered_rejected;
    ROS_WARN_STREAM_THROTTLE(1.0, "[RMGS][REGISTERED] rejected queued tuple sync_gap=" << sync_gap);
    return;
  }
  if ((!registered_world_frame.empty() && cloud_msg->header.frame_id != registered_world_frame) ||
      (!registered_world_frame.empty() && odometry_msg->header.frame_id != registered_world_frame)) {
    ++registered_rejected;
    ROS_ERROR_STREAM_THROTTLE(1.0, "[RMGS][REGISTERED] queued frame mismatch");
    return;
  }
  {
    std::lock_guard<std::mutex> lock(registered_queue_mutex);
    if (image_stamp <= registered_last_queued_stamp + 1e-9) {
      ++registered_rejected;
      ROS_WARN_STREAM_THROTTLE(1.0, "[RMGS][REGISTERED] rejected non-monotonic queued image stamp=" << image_stamp);
      return;
    }
    registered_pending_tuples.push_back(RegisteredFrontendTuple{image_msg, cloud_msg, odometry_msg, image_stamp});
    registered_last_queued_stamp = image_stamp;
    registered_queue_depth.store(registered_pending_tuples.size(), std::memory_order_release);
  }
  const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
  rmgs_last_input_steady_ns.store(now_ns, std::memory_order_release);
  registered_queue_cv.notify_one();
}

bool lioOptimization::registeredFrontendPipelineDrained() const {
  return !registered_frontend_enabled ||
      (registered_queue_depth.load(std::memory_order_acquire) == 0 &&
       !registered_worker_busy.load(std::memory_order_acquire));
}

void lioOptimization::runRegisteredFrontendWorker() {
  if (!registered_frontend_enabled) return;
  while (true) {
    RegisteredFrontendTuple tuple;
    {
      std::unique_lock<std::mutex> lock(registered_queue_mutex);
      registered_queue_cv.wait_for(lock, std::chrono::milliseconds(50), [&]() {
        return stop_thread.load() || !registered_pending_tuples.empty();
      });
      if (registered_pending_tuples.empty()) {
        if (stop_thread.load()) return;
        continue;
      }
      tuple = registered_pending_tuples.front();
      registered_pending_tuples.pop_front();
      registered_queue_depth.store(registered_pending_tuples.size(), std::memory_order_release);
      registered_worker_busy.store(true, std::memory_order_release);
    }
    processRegisteredFrontendTuple(tuple.image, tuple.cloud, tuple.odometry);
    registered_worker_busy.store(false, std::memory_order_release);
  }
}

void lioOptimization::processRegisteredFrontendTuple(
    const sensor_msgs::ImageConstPtr& image_msg,
    const sensor_msgs::PointCloud2ConstPtr& cloud_msg,
    const nav_msgs::OdometryConstPtr& odometry_msg) {
  if (!registered_frontend_enabled || !image_msg || !cloud_msg || !odometry_msg) {
    return;
  }
  const double image_stamp = image_msg->header.stamp.toSec();
  const double cloud_stamp = cloud_msg->header.stamp.toSec();
  const double odom_stamp = odometry_msg->header.stamp.toSec();
  const double min_stamp = std::min(image_stamp, std::min(cloud_stamp, odom_stamp));
  const double max_stamp = std::max(image_stamp, std::max(cloud_stamp, odom_stamp));
  const double sync_gap = max_stamp - min_stamp;
  if (!std::isfinite(sync_gap) || sync_gap > registered_max_sync_gap_seconds + 1e-9 ||
      image_stamp <= registered_last_stamp + 1e-9) {
    ++registered_rejected;
    ROS_WARN_STREAM_THROTTLE(1.0, "[RMGS][REGISTERED] rejected tuple sync_gap=" << sync_gap);
    return;
  }
  if ((!registered_world_frame.empty() && cloud_msg->header.frame_id != registered_world_frame) ||
      (!registered_world_frame.empty() && odometry_msg->header.frame_id != registered_world_frame)) {
    ++registered_rejected;
    ROS_ERROR_STREAM_THROTTLE(
        1.0, "[RMGS][REGISTERED] frame mismatch cloud=" << cloud_msg->header.frame_id
             << " odom=" << odometry_msg->header.frame_id
             << " expected=" << registered_world_frame);
    return;
  }

  cv::Mat raw_image;
  try {
    raw_image = cv_bridge::toCvCopy(image_msg, sensor_msgs::image_encodings::BGR8)->image.clone();
  } catch (const cv_bridge::Exception& error) {
    ++registered_rejected;
    ROS_ERROR_STREAM_THROTTLE(1.0, "[RMGS][REGISTERED] image conversion failed: " << error.what());
    return;
  }
  if (raw_image.empty() || raw_image.cols != image_width_verify || raw_image.rows != image_height_verify) {
    ++registered_rejected;
    ROS_ERROR_STREAM_THROTTLE(1.0, "[RMGS][REGISTERED] unexpected image size "
                             << raw_image.cols << "x" << raw_image.rows);
    return;
  }

  Eigen::Quaterniond rotation_world_imu(
      odometry_msg->pose.pose.orientation.w,
      odometry_msg->pose.pose.orientation.x,
      odometry_msg->pose.pose.orientation.y,
      odometry_msg->pose.pose.orientation.z);
  if (!std::isfinite(rotation_world_imu.norm()) || rotation_world_imu.norm() < 1e-9) {
    ++registered_rejected;
    return;
  }
  rotation_world_imu.normalize();
  const Eigen::Vector3d translation_world_imu(
      odometry_msg->pose.pose.position.x,
      odometry_msg->pose.pose.position.y,
      odometry_msg->pose.pose.position.z);
  if (!translation_world_imu.allFinite()) {
    ++registered_rejected;
    return;
  }

  pcl::PointCloud<pcl::PointXYZI> world_cloud;
  pcl::fromROSMsg(*cloud_msg, world_cloud);
  if (static_cast<int>(world_cloud.size()) < registered_min_cloud_points) {
    ++registered_rejected;
    return;
  }

  state* current_state = new state();
  current_state->rotation = rotation_world_imu;
  current_state->translation = translation_world_imu;
  current_state->fx = img_pro->getCameraIntrinsic()(0, 0);
  current_state->fy = img_pro->getCameraIntrinsic()(1, 1);
  current_state->cx = img_pro->getCameraIntrinsic()(0, 2);
  current_state->cy = img_pro->getCameraIntrinsic()(1, 2);
  current_state->R_imu_camera = R_imu_camera;
  current_state->t_imu_camera = t_imu_camera;
  current_state->q_world_camera = Eigen::Quaterniond(
      rotation_world_imu.toRotationMatrix() * R_imu_camera);
  current_state->t_world_camera =
      rotation_world_imu.toRotationMatrix() * t_imu_camera + translation_world_imu;
  current_state->q_camera_world = current_state->q_world_camera.inverse();
  current_state->t_camera_world =
      -current_state->q_camera_world.toRotationMatrix() * current_state->t_world_camera;

  std::vector<point3D> points;
  points.reserve(world_cloud.size());
  const Eigen::Matrix3d rotation_imu_world = rotation_world_imu.toRotationMatrix().transpose();
  const Eigen::Matrix3d rotation_lidar_imu = R_imu_lidar.transpose();
  for (const auto& source : world_cloud.points) {
    if (!pcl::isFinite(source)) continue;
    const Eigen::Vector3d point_world(source.x, source.y, source.z);
    const Eigen::Vector3d point_imu = rotation_imu_world * (point_world - translation_world_imu);
    const Eigen::Vector3d point_lidar = rotation_lidar_imu * (point_imu - t_imu_lidar);
    if (!point_lidar.allFinite()) continue;
    point3D point;
    point.raw_point = point_lidar;
    point.imu_point = point_imu;
    point.point = point_world;
    point.intensity = source.intensity;
    point.ring = 0;
    point.timespan = 0.0;
    point.alpha_time = 1.0;
    point.relative_time = 0.0;
    point.timestamp = cloud_stamp;
    point.index_frame = index_frame;
    points.push_back(point);
  }
  if (static_cast<int>(points.size()) < registered_min_cloud_points) {
    delete current_state;
    ++registered_rejected;
    return;
  }

  int image_cols = 0;
  int image_rows = 0;
  cv::Mat projection_image =
      img_pro->preprocessForRegisteredFrontend(raw_image, &image_cols, &image_rows);
  if (projection_image.empty()) {
    delete current_state;
    ++registered_rejected;
    return;
  }

  registered_pose_current_covariance.setZero();
  double registered_covariance_max_abs = 0.0;
  for (int row = 0; row < 6; ++row) {
    for (int col = 0; col < 6; ++col) {
      const double value =
          odometry_msg->pose.covariance[static_cast<std::size_t>(row * 6 + col)];
      registered_pose_current_covariance(row, col) = value;
      registered_covariance_max_abs =
          std::max(registered_covariance_max_abs, std::abs(value));
    }
  }
  registered_pose_covariance_valid =
      registered_pose_current_covariance.allFinite() && registered_covariance_max_abs > 0.0;
  if (!registered_pose_covariance_valid) {
    ROS_WARN_STREAM_THROTTLE(
        2.0,
        "[RMGS][REGISTERED] pose covariance is zero/invalid; "
        "FAST-LIVO2 should publish its IESKF covariance");
  }

  cloudFrame* frame = new cloudFrame(points, current_state);
  frame->time_sweep_begin = cloud_stamp;
  frame->time_sweep_end = cloud_stamp;
  frame->time_frame_begin = image_stamp;
  frame->time_frame_end = image_stamp;
  frame->id = index_frame;
  frame->sub_id = 0;
  frame->frame_id = index_frame;
  frame->offset_begin = 0.0;
  frame->offset_end = 0.0;
  frame->dt_offset = 0.0;
  frame->success = true;
  frame->rgb_image = projection_image;
  frame->image_cols = image_cols;
  frame->image_rows = image_rows;

  processRmgsFrame(frame);
  ++image_frame_id;
  ++index_frame;
  registered_last_stamp = image_stamp;
  is_received_data = true;
  ++registered_integrated;
  ROS_INFO_STREAM_THROTTLE(
      2.0, "[RMGS][REGISTERED] integrated=" << registered_integrated.load()
           << " rejected=" << registered_rejected.load()
           << " queued=" << registered_queue_depth.load()
           << " points=" << points.size() << " sync_gap_ms=" << sync_gap * 1000.0);

  frame->release();
  delete frame;
}

void lioOptimization::imageHandler(const sensor_msgs::ImageConstPtr& msg) {
  if (image_filter_index % image_filter_num != 0) {
    image_filter_index++;
    return;
  }
  image_filter_index = 1;

  cv::Mat image = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8)->image.clone();

  if (image.cols != image_width_verify || image.rows != image_height_verify) {
    std::cout << image.cols << " != " << image_width_verify << " && " << image.rows << " != " << image_height_verify
              << std::endl;
    exit(-1);
  }

  const double corrected_timestamp =
      msg->header.stamp.toSec() + image_time_offset_seconds;
  assert(corrected_timestamp > last_time_img);

  ImageTs img_ts;
  img_ts.image = image;
  img_ts.timestamp = corrected_timestamp;
  time_img_buffer.push(img_ts);

  assert(corrected_timestamp > last_time_img);
  if (last_time_img == -1.0) {
    start_time_img = corrected_timestamp;
  }
  last_time_img = corrected_timestamp;
}

void lioOptimization::compressedImageHandler(const sensor_msgs::CompressedImageConstPtr& msg) {
  if (image_filter_index % image_filter_num != 0) {
    image_filter_index++;
    return;
  }
  image_filter_index = 1;

  cv::Mat image;

  try {
    cv_bridge::CvImagePtr cv_ptr_compressed = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
    image = cv_ptr_compressed->image;
    cv_ptr_compressed->image.release();
  } catch (cv_bridge::Exception& e) {
    printf("Could not convert from '%s' to 'bgr8' !!! ", msg->format.c_str());
  }

  if (image.cols != image_width_verify || image.rows != image_height_verify) {
    std::cout << image.cols << " != " << image_width_verify << " && " << image.rows << " != " << image_height_verify
              << std::endl;
    exit(-1);
  }

  const double corrected_timestamp =
      msg->header.stamp.toSec() + image_time_offset_seconds;
  assert(corrected_timestamp > last_time_img);

  ImageTs img_ts;
  img_ts.image = image;
  img_ts.timestamp = corrected_timestamp;
  time_img_buffer.push(img_ts);

  if (last_time_img == -1.0) {
    start_time_img = corrected_timestamp;
  }
  last_time_img = corrected_timestamp;
}

std::vector<Measurements> lioOptimization::getMeasurements() {
  std::vector<Measurements> measurements;

  while (true) {
    if (imu_buffer.empty() || time_img_buffer.empty() || point_buffer.empty()) {
      return measurements;
    }

    if (point_buffer.back().timestamp <= time_img_buffer.front().timestamp) {
      return measurements;
    }

    if (abs(point_buffer.front().timestamp - time_img_buffer.front().timestamp) > 1e3) {
      std::cout << "data time fault " << point_buffer.empty() << std::endl;
      std::cout << "points: " << point_buffer.front().timestamp << ", " << time_img_buffer.front().timestamp << " "
                << (point_buffer.front().timestamp < time_img_buffer.front().timestamp) << std::endl;

      std::cout << point_buffer.size() << " " << time_img_buffer.size() << " " << time_img_buffer.size() << std::endl;
      point_buffer.pop();
    }

    if (point_buffer.front().timestamp >= time_img_buffer.front().timestamp) {
      time_img_buffer.front().image.release();
      time_img_buffer.pop();
      continue;
    }

    // std::cout << "imu: " << imu_buffer.front()->header.stamp.toSec() << ", " << time_img_buffer.front().timestamp << std::endl;

    if (imu_buffer.back()->header.stamp.toSec() <= time_img_buffer.front().timestamp) {
      return measurements;
    }

    if (imu_buffer.front()->header.stamp.toSec() >= time_img_buffer.front().timestamp) {
      time_img_buffer.front().image.release();
      time_img_buffer.pop();
      continue;
    }

    Measurements measurement;

    if (last_get_measurement + cloud_pro->getSweepInterval() <
        time_img_buffer.front().timestamp - 1 * cloud_pro->getSweepInterval()) {
      measurement.time_image = last_get_measurement + cloud_pro->getSweepInterval();

      while (imu_buffer.front()->header.stamp.toSec() < last_get_measurement + cloud_pro->getSweepInterval()) {
        measurement.imu_measurements.emplace_back(imu_buffer.front());
        imu_buffer.pop();
      }

      measurement.imu_measurements.emplace_back(imu_buffer.front());

      while (point_buffer.front().timestamp < last_get_measurement + cloud_pro->getSweepInterval()) {
        measurement.lidar_points.push_back(point_buffer.front());
        point_buffer.pop();
      }

      measurement.time_sweep.first = last_get_measurement;
      measurement.time_sweep.second = cloud_pro->getSweepInterval();

      measurement.rendering = false;

      if (measurement.lidar_points.size() > 0) {
        measurements.emplace_back(measurement);
        last_rendering = measurement.rendering;
      }

      last_get_measurement = last_get_measurement + cloud_pro->getSweepInterval();

      break;
    } else {
      measurement.time_image = time_img_buffer.front().timestamp;
      measurement.image = time_img_buffer.front().image.clone();

      time_img_buffer.front().image.release();
      time_img_buffer.pop();

      while (imu_buffer.front()->header.stamp.toSec() < measurement.time_image) {
        measurement.imu_measurements.emplace_back(imu_buffer.front());
        imu_buffer.pop();
      }

      measurement.imu_measurements.emplace_back(imu_buffer.front());

      while (point_buffer.front().timestamp < measurement.time_image) {
        measurement.lidar_points.push_back(point_buffer.front());
        point_buffer.pop();
      }

      measurement.time_sweep.first = last_get_measurement;
      measurement.time_sweep.second = measurement.time_image - last_get_measurement;

      measurement.rendering = true;

      if (measurement.lidar_points.size() > 0) {
        measurements.emplace_back(measurement);
        last_rendering = measurement.rendering;
      }

      last_get_measurement = measurement.time_image;

      break;
    }
  }

  return measurements;
}

void lioOptimization::makePointTimestamp(std::vector<point3D>& sweep, double time_begin, double time_end) {
  if (cloud_pro->isPointTimeEnable()) {
    double delta_t = time_end - time_begin;

    for (int i = 0; i < sweep.size(); i++) {
      sweep[i].relative_time = sweep[i].timestamp - time_begin;
      sweep[i].alpha_time = sweep[i].relative_time / delta_t;
      sweep[i].relative_time = sweep[i].relative_time * 1000.0;
      if (sweep[i].alpha_time > 1.0)
        sweep[i].alpha_time = 1.0 - 1e-5;
    }
  } else {
    double delta_t = time_end - time_begin;

    std::vector<point3D>::iterator iter = sweep.begin();

    while (iter != sweep.end()) {
      if ((*iter).timestamp > time_end)
        iter = sweep.erase(iter);
      else if ((*iter).timestamp < time_begin)
        iter = sweep.erase(iter);
      else {
        (*iter).relative_time = (*iter).timestamp - time_begin;
        (*iter).alpha_time = (*iter).relative_time / delta_t;
        (*iter).relative_time = (*iter).relative_time * 1000.0;
        iter++;
      }
    }
  }
}

cloudFrame* lioOptimization::buildFrame(
    std::vector<point3D>& cut_sweep,
    state* cur_state,
    double timestamp_begin,
    double timestamp_offset) {
  std::vector<point3D> frame(cut_sweep);

  double offset_begin = 0;
  double offset_end = timestamp_offset;

  double time_sweep_begin = timestamp_begin;
  double time_frame_begin = timestamp_begin;

  makePointTimestamp(frame, time_frame_begin, timestamp_begin + timestamp_offset);

  if (!external_pose_enabled && !imu_states.empty()) {
    const double frame_reference_time = timestamp_begin + timestamp_offset;
    const double deskew_reference_time = imu_states.back().timestamp;
    ROS_INFO_STREAM_THROTTLE(
        2.0,
        "[RMGS][PoseConsistency] source=INTERNAL_LIVO frame_end="
            << std::fixed << std::setprecision(6) << frame_reference_time
            << " imu_deskew_ref=" << deskew_reference_time
            << " deskew_ref_dt_ms="
            << 1000.0 * (deskew_reference_time - frame_reference_time)
            << " imu_states=" << imu_states.size());
  }

  bool used_external_pose_deskew = false;
  if (external_pose_enabled && external_pose_consistent_deskew) {
    used_external_pose_deskew = deskewFrameWithExternalPose(frame, time_frame_begin, *cur_state);
    if (!used_external_pose_deskew) {
      ROS_WARN_STREAM_THROTTLE(
          1.0,
          "External-pose-consistent deskew unavailable for sweep starting at "
              << std::fixed << std::setprecision(6) << time_frame_begin
              << "; falling back to the internal motion model");
    }
  }
  if (!used_external_pose_deskew) {
    if (odometry_options.motion_compensation == CONSTANT_VELOCITY)
      distortFrameByConstant(frame, imu_states, time_frame_begin, R_imu_lidar, t_imu_lidar);
    else if (odometry_options.motion_compensation == IMU)
      distortFrameByImu(frame, imu_states, time_frame_begin, R_imu_lidar, t_imu_lidar);
  }

  double sample_size =
      index_frame < odometry_options.init_num_frames ? odometry_options.init_voxel_size : odometry_options.voxel_size;

  std::default_random_engine engine(std::chrono::system_clock::now().time_since_epoch().count());
  std::shuffle(frame.begin(), frame.end(), engine);

  if (odometry_options.voxel_size > 0) {
    subSampleFrame(frame, sample_size);

    std::shuffle(frame.begin(), frame.end(), engine);
  }

  if (!used_external_pose_deskew) {
    transformAllImuPoint(frame, imu_states, R_imu_lidar, t_imu_lidar);
  }

  double dt_offset = 0;

  if (index_frame > 1)
    dt_offset -= time_frame_begin - all_cloud_frame.back()->time_sweep_end;

  if (index_frame <= 2) {
    for (auto& point_temp : frame) {
      point_temp.alpha_time = 1.0;
    }
  }

  if (external_pose_enabled || index_frame > 2) {
    for (auto& point_temp : frame) {
      transformPoint(point_temp, cur_state->rotation, cur_state->translation, R_imu_lidar, t_imu_lidar);
    }
  } else {
    for (auto& point_temp : frame) {
      Eigen::Quaterniond q_identity = Eigen::Quaterniond::Identity();
      Eigen::Vector3d t_zero = Eigen::Vector3d::Zero();
      transformPoint(point_temp, q_identity, t_zero, R_imu_lidar, t_imu_lidar);
    }
  }

  cloudFrame* p_frame = new cloudFrame(frame, cur_state);
  p_frame->time_sweep_begin = time_sweep_begin;
  p_frame->time_sweep_end = timestamp_begin + timestamp_offset;
  p_frame->time_frame_begin = time_frame_begin;
  p_frame->time_frame_end = p_frame->time_sweep_end;
  p_frame->offset_begin = offset_begin;
  p_frame->offset_end = offset_end;
  p_frame->dt_offset = dt_offset;
  p_frame->id = all_cloud_frame.size();
  p_frame->sub_id = 0;
  p_frame->frame_id = index_frame;

  all_cloud_frame.push_back(p_frame);

  return p_frame;
}

void lioOptimization::stateInitialization(state* cur_state) {
  if (index_frame <= 2) {
    cur_state->rotation = Eigen::Quaterniond::Identity();
    cur_state->translation = Eigen::Vector3d::Zero();
  } else if (index_frame == 3) {
    if (odometry_options.initialization == INIT_CONSTANT_VELOCITY) {
      Eigen::Quaterniond q_next_end = all_cloud_frame[all_cloud_frame.size() - 1]->p_state->rotation *
                                      all_cloud_frame[all_cloud_frame.size() - 2]->p_state->rotation.inverse() *
                                      all_cloud_frame[all_cloud_frame.size() - 1]->p_state->rotation;

      Eigen::Vector3d t_next_end = all_cloud_frame[all_cloud_frame.size() - 1]->p_state->translation +
                                   all_cloud_frame[all_cloud_frame.size() - 1]->p_state->rotation *
                                       all_cloud_frame[all_cloud_frame.size() - 2]->p_state->rotation.inverse() *
                                       (all_cloud_frame[all_cloud_frame.size() - 1]->p_state->translation -
                                        all_cloud_frame[all_cloud_frame.size() - 2]->p_state->translation);

      cur_state->rotation = q_next_end;
      cur_state->translation = t_next_end;
    } else if (odometry_options.initialization == INIT_IMU) {
      if (initial_flag) {
        cur_state->rotation = eskf_pro->getRotation();
        cur_state->translation = eskf_pro->getTranslation();
      } else {
        Eigen::Quaterniond q_next_end = all_cloud_frame[all_cloud_frame.size() - 1]->p_state->rotation *
                                        all_cloud_frame[all_cloud_frame.size() - 2]->p_state->rotation.inverse() *
                                        all_cloud_frame[all_cloud_frame.size() - 1]->p_state->rotation;

        Eigen::Vector3d t_next_end = all_cloud_frame[all_cloud_frame.size() - 1]->p_state->translation +
                                     all_cloud_frame[all_cloud_frame.size() - 1]->p_state->rotation *
                                         all_cloud_frame[all_cloud_frame.size() - 2]->p_state->rotation.inverse() *
                                         (all_cloud_frame[all_cloud_frame.size() - 1]->p_state->translation -
                                          all_cloud_frame[all_cloud_frame.size() - 2]->p_state->translation);

        cur_state->rotation = q_next_end;
        cur_state->translation = t_next_end;
      }
    } else {
      cur_state->rotation = all_cloud_frame[all_cloud_frame.size() - 1]->p_state->rotation;
      cur_state->translation = all_cloud_frame[all_cloud_frame.size() - 1]->p_state->translation;
    }
  } else {
    if (odometry_options.initialization == INIT_CONSTANT_VELOCITY) {
      Eigen::Quaterniond q_next_end = all_cloud_frame[all_cloud_frame.size() - 1]->p_state->rotation *
                                      all_cloud_frame[all_cloud_frame.size() - 2]->p_state->rotation.inverse() *
                                      all_cloud_frame[all_cloud_frame.size() - 1]->p_state->rotation;

      Eigen::Vector3d t_next_end = all_cloud_frame[all_cloud_frame.size() - 1]->p_state->translation +
                                   all_cloud_frame[all_cloud_frame.size() - 1]->p_state->rotation *
                                       all_cloud_frame[all_cloud_frame.size() - 2]->p_state->rotation.inverse() *
                                       (all_cloud_frame[all_cloud_frame.size() - 1]->p_state->translation -
                                        all_cloud_frame[all_cloud_frame.size() - 2]->p_state->translation);

      cur_state->rotation = q_next_end;
      cur_state->translation = t_next_end;
    } else if (odometry_options.initialization == INIT_IMU) {
      if (initial_flag) {
        cur_state->rotation = eskf_pro->getRotation();
        cur_state->translation = eskf_pro->getTranslation();
      } else {
        Eigen::Quaterniond q_next_end = all_cloud_frame[all_cloud_frame.size() - 1]->p_state->rotation *
                                        all_cloud_frame[all_cloud_frame.size() - 2]->p_state->rotation.inverse() *
                                        all_cloud_frame[all_cloud_frame.size() - 1]->p_state->rotation;

        Eigen::Vector3d t_next_end = all_cloud_frame[all_cloud_frame.size() - 1]->p_state->translation +
                                     all_cloud_frame[all_cloud_frame.size() - 1]->p_state->rotation *
                                         all_cloud_frame[all_cloud_frame.size() - 2]->p_state->rotation.inverse() *
                                         (all_cloud_frame[all_cloud_frame.size() - 1]->p_state->translation -
                                          all_cloud_frame[all_cloud_frame.size() - 2]->p_state->translation);

        cur_state->rotation = q_next_end;
        cur_state->translation = t_next_end;
      }
    } else {
      cur_state->rotation = all_cloud_frame[all_cloud_frame.size() - 1]->p_state->rotation;
      cur_state->translation = all_cloud_frame[all_cloud_frame.size() - 1]->p_state->translation;
    }
  }
}

optimizeSummary lioOptimization::stateEstimation(cloudFrame* p_frame, bool to_rendering) {
  icpOptions optimize_options = odometry_options.optimize_options;
  const double kSizeVoxelInitSample = odometry_options.voxel_size;

  const double kSizeVoxelMap = optimize_options.size_voxel_map;
  const double kMinDistancePoints = odometry_options.min_distance_points;
  const int kMaxNumPointsInVoxel = odometry_options.max_num_points_in_voxel;

  optimizeSummary optimize_summary;

  if (external_pose_enabled) {
    optimize_summary.success = true;
  } else if (p_frame->frame_id > 1) {
    bool good_enough_registration = false;
    double sample_voxel_size = p_frame->frame_id < odometry_options.init_num_frames
                                   ? odometry_options.init_sample_voxel_size
                                   : odometry_options.sample_voxel_size;
    double min_voxel_size = std::min(odometry_options.init_voxel_size, odometry_options.voxel_size);

    optimize_summary = optimize(p_frame, optimize_options, sample_voxel_size);

    if (!optimize_summary.success) {
      return optimize_summary;
    }
  } else {
    p_frame->p_state->translation = eskf_pro->getTranslation();
    p_frame->p_state->rotation = eskf_pro->getRotation();
    p_frame->p_state->velocity = eskf_pro->getVelocity();
    p_frame->p_state->ba = eskf_pro->getBa();
    p_frame->p_state->bg = eskf_pro->getBg();
    G = eskf_pro->getGravity();
    G_norm = G.norm();
  }

  addPointsToMap(voxel_map, p_frame, kSizeVoxelMap, kMaxNumPointsInVoxel, kMinDistancePoints, 0, to_rendering);

  return optimize_summary;
}

bool lioOptimization::compareStatesImageAdd(
    const Eigen::Quaterniond& R1,
    const Eigen::Vector3d& t1,
    double& time_1,
    const Eigen::Quaterniond& R2,
    const Eigen::Vector3d& t2,
    double& time_2) {
  Eigen::Quaterniond dq = R1 * R2.conjugate();
  dq.normalize();

  auto deltaR = 2 * acos(dq.w()) * 180 / M_PI;

  auto deltaT = t1 - t2;

  auto deltaTime = time_2 - time_1;

  assert(deltaTime > 0);
  return deltaT.norm() > map_options.max_delta_trans || abs(deltaR) > map_options.max_delta_degree;
}

void lioOptimization::gsPointCloudUpdate(
    cloudFrame*& p_frame,
    int& updated_voxel_count,
    GSLIVM::GsForMaps& final_gs_sample,
    GSLIVM::GsForLosses& final_gs_calc_loss) {
  auto tmp_pc = std::make_shared<pcl::PointCloud<pcl::PointXYZRGB>>();

  {
    std::lock_guard<std::mutex> guard(color_points_mutex);
    *tmp_pc = *color_points_world;
    color_points_world->clear();
  }

  if (tmp_pc->size() == 0) {
    return;
  }

  GSLIVM::ImageRt last_image2gp;
  last_image2gp.image = p_frame->rgb_image;
  last_image2gp.R = p_frame->p_state->rotation;
  last_image2gp.t = p_frame->p_state->translation;
  last_image2gp.R_imu_lidar = R_imu_lidar;
  last_image2gp.t_imu_lidar = t_imu_lidar;
  last_image2gp.R_camera_lidar = R_camera_lidar;
  last_image2gp.t_camera_lidar = t_camera_lidar;

  std::vector<GSLIVM::needGPUdata> updataMapData;
  std::vector<GSLIVM::GsForLoss> vector_final_gs_calc_loss;

  // gp reconstruction
  common::Timer::Evaluate(
      gp_options_.log_time,
      ros::Time::now().toSec(),
      [&]() {
        std::size_t num_points = tmp_pc->points.size();

        Eigen::Matrix<double, 3, -1> points_curr;
        points_curr.resize(3, num_points);

        for (size_t i = 0; i < num_points; ++i) {
          const auto& point = tmp_pc->points[i];
          points_curr(0, i) = static_cast<double>(point.x);
          points_curr(1, i) = static_cast<double>(point.y);
          points_curr(2, i) = static_cast<double>(point.z);
        }

        gpmap_pro->dividePointsIntoCellInitMap(
            last_image2gp, is_gs_started, points_curr, updataMapData, vector_final_gs_calc_loss);
      },
      "dividePointsIntoCellInitMap");

  if (updataMapData.size() != 0) {
    updated_voxel_count = updataMapData.size();
    std::vector<GSLIVM::varianceUpdate> updateVas;

    gpprocess_pro->updateCamParams(img_pro->getfx(), img_pro->getfy(), img_pro->getcx(), img_pro->getcy());

    std::vector<GSLIVM::GsForMap> vector_final_gs_sample;

    gpprocess_pro->forward_gp3d(
        updataMapData, updateVas, last_image2gp, vector_final_gs_sample, vector_final_gs_calc_loss);

    if (vector_final_gs_sample.size() > 0) {
      // for map
      std::vector<torch::Tensor> tensors_to_map_xyz, tensors_to_map_rgb, tensors_to_map_cov;

      for (int count = 0; count < vector_final_gs_sample.size(); count++) {
        final_gs_sample.hash_posi_s.push_back(vector_final_gs_sample[count].hash_posi_);

        int added_count = vector_final_gs_sample[count].gs_xyz.size(0);
        if (added_count == 0) {
          continue;
        }
        std::vector<int> tmp_indices(added_count);
        std::iota(tmp_indices.begin(), tmp_indices.end(), gaussian_pro->Get_gs_cache_size());
        // total len update
        gaussian_pro->Incre_gs_cache_size(added_count);

        final_gs_sample.indexes.push_back(tmp_indices);
        tensors_to_map_xyz.push_back(vector_final_gs_sample[count].gs_xyz);
        tensors_to_map_rgb.push_back(vector_final_gs_sample[count].gs_rgb);
        tensors_to_map_cov.push_back(vector_final_gs_sample[count].gs_cov);
      }
      final_gs_sample.gs_xyzs = torch::cat(tensors_to_map_xyz, 0);
      final_gs_sample.gs_rgbs = torch::cat(tensors_to_map_rgb, 0);
      final_gs_sample.gs_covs = torch::cat(tensors_to_map_cov, 0);
    }

    // for loss
    // if (vector_final_gs_calc_loss.size() > 0) {
    //   for (int count = 0; count < vector_final_gs_calc_loss.size(); count++) {
    //     final_gs_calc_loss._losses.try_emplace(
    //         vector_final_gs_calc_loss[count].hash_posi_, vector_final_gs_calc_loss[count].gs_xyz);
    //   }
    // }

    if (vector_final_gs_calc_loss.size() > 0) {
      for (const auto& entry : vector_final_gs_calc_loss) {
        std::size_t key = entry.hash_posi_;
        const torch::Tensor& tensor = entry.gs_xyz;

        if (final_gs_calc_loss._losses.find(key) == final_gs_calc_loss._losses.end()) {
          final_gs_calc_loss._losses[key] = tensor;
        } else {
          torch::Tensor existing_tensor = final_gs_calc_loss._losses[key];
          final_gs_calc_loss._losses[key] = torch::cat({existing_tensor, tensor}, 0);
        }
      }
    }

    // update variance
    gpmap_pro->updateVariance(updateVas);

    // for verbose in every n iters
    updateVas_size_iter_debug = updateVas.size();
  }
}

void lioOptimization::process(
    std::vector<point3D>& cut_sweep,
    double timestamp_begin,
    double timestamp_offset,
    cv::Mat& cur_image,
    bool to_rendering) {
  state* cur_state = new state();

  std::vector<point3D> const_frame;

  if (external_pose_enabled) {
    const double pose_timestamp =
        timestamp_begin + timestamp_offset + external_pose_time_offset_seconds;
    if (!interpolateExternalPose(
            pose_timestamp, cur_state, &external_pose_current_covariance)) {
      ROS_WARN_STREAM_THROTTLE(
          1.0,
          "No external pose for LiDAR frame timestamp " << std::fixed
                                                         << std::setprecision(6)
                                                         << pose_timestamp);
      delete cur_state;
      return;
    }
  } else {
    common::Timer::Evaluate(
        gp_options_.log_time,
        ros::Time::now().toSec(),
        [&]() { stateInitialization(cur_state); },
        "stateInitialization");
  }
  applyRmgsActiveWorldCorrection(cur_state);

  const_frame.insert(const_frame.end(), cut_sweep.begin(), cut_sweep.end());

  cloudFrame* p_frame;
  common::Timer::Evaluate(
      gp_options_.log_time,
      ros::Time::now().toSec(),
      [&]() { p_frame = buildFrame(const_frame, cur_state, timestamp_begin, timestamp_offset); },
      "buildFrame");
  dt_sum = 0;

  common::Timer::Evaluate(
      gp_options_.log_time,
      ros::Time::now().toSec(),
      [&]() {
        stateEstimation(p_frame, to_rendering);

        if (all_cloud_frame.size() < 3) {
          p_frame->p_state->fx = img_pro->getCameraIntrinsic()(0, 0);
          p_frame->p_state->fy = img_pro->getCameraIntrinsic()(1, 1);
          p_frame->p_state->cx = img_pro->getCameraIntrinsic()(0, 2);
          p_frame->p_state->cy = img_pro->getCameraIntrinsic()(1, 2);

          p_frame->p_state->R_imu_camera = R_imu_camera;
          p_frame->p_state->t_imu_camera = t_imu_camera;
        } else {
          p_frame->p_state->fx = all_cloud_frame[all_cloud_frame.size() - 2]->p_state->fx;
          p_frame->p_state->fy = all_cloud_frame[all_cloud_frame.size() - 2]->p_state->fy;
          p_frame->p_state->cx = all_cloud_frame[all_cloud_frame.size() - 2]->p_state->cx;
          p_frame->p_state->cy = all_cloud_frame[all_cloud_frame.size() - 2]->p_state->cy;

          p_frame->p_state->R_imu_camera = all_cloud_frame[all_cloud_frame.size() - 2]->p_state->R_imu_camera;
          p_frame->p_state->t_imu_camera = all_cloud_frame[all_cloud_frame.size() - 2]->p_state->t_imu_camera;
        }

        p_frame->p_state->q_world_camera =
            Eigen::Quaterniond(p_frame->p_state->rotation.toRotationMatrix() * p_frame->p_state->R_imu_camera);
        p_frame->p_state->t_world_camera =
            p_frame->p_state->rotation.toRotationMatrix() * p_frame->p_state->t_imu_camera +
            p_frame->p_state->translation;
        p_frame->refreshPoseForProjection();

        if (to_rendering) {
          p_frame->rgb_image = cur_image;
          img_pro->process(color_voxel_map, p_frame);
        }
      },
      "StateEstimation_verbose");
  if (to_rendering && rmgs_enabled) {
    processRmgsFrame(p_frame);
    image_frame_id++;
  } else if (to_rendering) {
    common::Timer::Evaluate(
        gp_options_.log_time,
        ros::Time::now().toSec(),
        [&]() {
          if (image_frame_id == 0 || compareStatesImageAdd(
                                         last_image_rotation,
                                         last_image_trans,
                                         last_image_time,
                                         p_frame->p_state->rotation,
                                         p_frame->p_state->translation,
                                         p_frame->time_frame_begin)) {
            std::vector<Camera> add_cams;
            gsAddCamera(p_frame, add_cams);

            _cameras.push_back(add_cams);

            last_image_rotation = p_frame->p_state->rotation;
            last_image_trans = p_frame->p_state->translation;
            last_image_time = p_frame->time_frame_begin;
          }
        },
        "GS_CameraExpansion_verbose");

    // build map and calculate loss
    GSLIVM::GsForMaps final_gs_sample;
    GSLIVM::GsForLosses final_gs_calc_loss;
    int updated_voxel_count = 0;
    common::Timer::Evaluate(
        gp_options_.log_time,
        ros::Time::now().toSec(),
        [&]() { gsPointCloudUpdate(p_frame, updated_voxel_count, final_gs_sample, final_gs_calc_loss); },
        "GS_MapExpansion_verbose");

    // add initial gaussians into map queue
    if (final_gs_sample.gs_xyzs.size(0) != 0) {
      std::lock_guard<std::mutex> lock(gs_point_for_map_mutex);
      new_gs_for_map_points.push_back(final_gs_sample);
      new_gs_points_for_map_count += final_gs_sample.gs_xyzs.size(0);
    }

    // add initial gaussians into loss queue
    if (final_gs_calc_loss._losses.size() != 0) {
      std::lock_guard<std::mutex> lock(gs_point_for_loss_mutex);
      new_gs_for_loss_points.push_back(final_gs_calc_loss);
    }

    if (!is_gs_started && new_gs_points_for_map_count > 1000) {
      GSLIVM::GsForMaps all_gs;
      processAndMergePointClouds(all_gs);

      gaussian_pro->Create_from_pcd(gsoptimParams, all_gs, 1.f);
      gaussian_pro->Training_setup(gsoptimParams);

      // warm up
      {
        auto [image, depth, depth_sol] = render(_cameras[0][0], gaussian_pro, background);
        auto gt_image = _cameras[0][0].Get_original_image_cuda();
        auto ssim_loss = gaussian_splatting::ssim(image, gt_image, conv_window, window_size, channel);

        ssim_loss.backward();
        gaussian_pro->_optimizer->step();
        gaussian_pro->_optimizer->zero_grad(true);
      }
      is_gs_started = true;
    } else {
    }
    image_frame_id++;
  }

  if (ENABLE_PUBLISH) {
    publish_path(pub_path, p_frame);
  }

  if (debug_output) {
    pcl::PointCloud<pcl::PointXYZINormal>::Ptr p_cloud_temp;
    p_cloud_temp.reset(new pcl::PointCloud<pcl::PointXYZINormal>());
    point3DtoPCL(p_frame->point_frame, p_cloud_temp);

    std::string pcd_path(output_path + "/cloud_frame/" + std::to_string(index_frame) + std::string(".pcd"));
    saveCutCloud(pcd_path, p_cloud_temp);
  }

  int num_remove = 0;

  if (initial_flag) {
    if (index_frame > 1) {
      while (all_cloud_frame.size() > 2) {
        if (gp_options_.debug) {
          recordSinglePose(all_cloud_frame[0]);
        }
        all_cloud_frame[0]->release();
        all_cloud_frame.erase(all_cloud_frame.begin());
        num_remove++;
      }
      assert(all_cloud_frame.size() == 2);
    }
  } else {
    while (all_cloud_frame.size() > odometry_options.num_for_initialization) {
      if (gp_options_.debug) {
        recordSinglePose(all_cloud_frame[0]);
      }
      all_cloud_frame[0]->release();
      all_cloud_frame.erase(all_cloud_frame.begin());
      num_remove++;
    }
  }

  for (int i = 0; i < all_cloud_frame.size(); i++) {
    all_cloud_frame[i]->id = all_cloud_frame[i]->id - num_remove;
  }
}


















void lioOptimization::run() {
  while (true) {
    if (registered_frontend_enabled) {
      if (stop_thread) {
        std::cout << "Stop run thread." << std::endl;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      continue;
    }
    if (stop_thread) {
      std::cout << "Stop run thread." << std::endl;
      break;
    }

    std::vector<Measurements> measurements = getMeasurements();

    for (auto& measurement : measurements) {
      // process
      double time_frame = measurement.time_image;
      double dx = 0, dy = 0, dz = 0, rx = 0, ry = 0, rz = 0;

      if (!initial_flag) {
        for (auto& imu_msg : measurement.imu_measurements) {
          double time_imu = imu_msg->header.stamp.toSec();

          if (time_imu <= time_frame) {
            current_time = time_imu;
            dx = imu_msg->linear_acceleration.x;
            dy = imu_msg->linear_acceleration.y;
            dz = imu_msg->linear_acceleration.z;
            rx = imu_msg->angular_velocity.x;
            ry = imu_msg->angular_velocity.y;
            rz = imu_msg->angular_velocity.z;

            imu_meas.emplace_back(
                current_time, std::make_pair(Eigen::Vector3d(rx, ry, rz), Eigen::Vector3d(dx, dy, dz)));
          } else {
            double dt_1 = time_frame - current_time;
            double dt_2 = time_imu - time_frame;
            current_time = time_frame;
            assert(dt_1 >= 0);
            assert(dt_2 >= 0);
            assert(dt_1 + dt_2 > 0);
            double w1 = dt_2 / (dt_1 + dt_2);
            double w2 = dt_1 / (dt_1 + dt_2);
            dx = w1 * dx + w2 * imu_msg->linear_acceleration.x;
            dy = w1 * dy + w2 * imu_msg->linear_acceleration.y;
            dz = w1 * dz + w2 * imu_msg->linear_acceleration.z;
            rx = w1 * rx + w2 * imu_msg->angular_velocity.x;
            ry = w1 * ry + w2 * imu_msg->angular_velocity.y;
            rz = w1 * rz + w2 * imu_msg->angular_velocity.z;

            imu_meas.emplace_back(
                current_time, std::make_pair(Eigen::Vector3d(rx, ry, rz), Eigen::Vector3d(dx, dy, dz)));
          }
        }
        eskf_pro->tryInit(imu_meas);
        imu_meas.clear();

        last_time_frame = time_frame;

        std::vector<point3D>().swap(measurement.lidar_points);

        if (measurement.rendering) {
          measurement.image.release();
        }
        continue;
      }

      if (initial_flag) {
        imuState imu_state_temp;

        imu_state_temp.timestamp = current_time;

        imu_state_temp.un_acc =
            eskf_pro->getRotation().toRotationMatrix() * (eskf_pro->getLastAcc() - eskf_pro->getBa());
        imu_state_temp.un_gyr = eskf_pro->getLastGyr() - eskf_pro->getBg();
        imu_state_temp.trans = eskf_pro->getTranslation();
        imu_state_temp.quat = eskf_pro->getRotation();
        imu_state_temp.vel = eskf_pro->getVelocity();

        imu_states.push_back(imu_state_temp);
      }

      common::Timer::Evaluate(
          gp_options_.log_time,
          ros::Time::now().toSec(),
          [&]() {
            for (auto& imu_msg : measurement.imu_measurements) {
              double time_imu = imu_msg->header.stamp.toSec();

              if (time_imu <= time_frame) {
                double dt = time_imu - current_time;

                if (dt < -1e-6)
                  continue;
                assert(dt >= 0);
                current_time = time_imu;
                dx = imu_msg->linear_acceleration.x;
                dy = imu_msg->linear_acceleration.y;
                dz = imu_msg->linear_acceleration.z;
                rx = imu_msg->angular_velocity.x;
                ry = imu_msg->angular_velocity.y;
                rz = imu_msg->angular_velocity.z;

                imuState imu_state_temp;

                imu_state_temp.timestamp = current_time;

                imu_state_temp.un_acc =
                    eskf_pro->getRotation().toRotationMatrix() *
                    (0.5 * (eskf_pro->getLastAcc() + Eigen::Vector3d(dx, dy, dz)) - eskf_pro->getBa());
                imu_state_temp.un_gyr =
                    0.5 * (eskf_pro->getLastGyr() + Eigen::Vector3d(rx, ry, rz)) - eskf_pro->getBg();

                dt_sum = dt_sum + dt;
                eskf_pro->predict(dt, Eigen::Vector3d(dx, dy, dz), Eigen::Vector3d(rx, ry, rz));

                imu_state_temp.trans = eskf_pro->getTranslation();
                imu_state_temp.quat = eskf_pro->getRotation();
                imu_state_temp.vel = eskf_pro->getVelocity();

                imu_states.push_back(imu_state_temp);
              } else {
                double dt_1 = time_frame - current_time;
                double dt_2 = time_imu - time_frame;
                current_time = time_frame;
                assert(dt_1 >= 0);
                assert(dt_2 >= 0);
                assert(dt_1 + dt_2 > 0);
                double w1 = dt_2 / (dt_1 + dt_2);
                double w2 = dt_1 / (dt_1 + dt_2);
                dx = w1 * dx + w2 * imu_msg->linear_acceleration.x;
                dy = w1 * dy + w2 * imu_msg->linear_acceleration.y;
                dz = w1 * dz + w2 * imu_msg->linear_acceleration.z;
                rx = w1 * rx + w2 * imu_msg->angular_velocity.x;
                ry = w1 * ry + w2 * imu_msg->angular_velocity.y;
                rz = w1 * rz + w2 * imu_msg->angular_velocity.z;

                imuState imu_state_temp;

                imu_state_temp.timestamp = current_time;

                imu_state_temp.un_acc =
                    eskf_pro->getRotation().toRotationMatrix() *
                    (0.5 * (eskf_pro->getLastAcc() + Eigen::Vector3d(dx, dy, dz)) - eskf_pro->getBa());
                imu_state_temp.un_gyr =
                    0.5 * (eskf_pro->getLastGyr() + Eigen::Vector3d(rx, ry, rz)) - eskf_pro->getBg();

                dt_sum = dt_sum + dt_1;
                eskf_pro->predict(dt_1, Eigen::Vector3d(dx, dy, dz), Eigen::Vector3d(rx, ry, rz));

                imu_state_temp.trans = eskf_pro->getTranslation();
                imu_state_temp.quat = eskf_pro->getRotation();
                imu_state_temp.vel = eskf_pro->getVelocity();

                imu_states.push_back(imu_state_temp);
              }

              nav_msgs::Odometry odomAftMapped;
              odomAftMapped.header.frame_id = "camera_init";
              odomAftMapped.child_frame_id = "body";
              odomAftMapped.header.stamp = imu_msg->header.stamp;
              Eigen::Vector3d p_predict = eskf_pro->getTranslation();
              Eigen::Quaterniond q_predict = eskf_pro->getRotation();
              odomAftMapped.pose.pose.orientation.x = q_predict.x();
              odomAftMapped.pose.pose.orientation.y = q_predict.y();
              odomAftMapped.pose.pose.orientation.z = q_predict.z();
              odomAftMapped.pose.pose.orientation.w = q_predict.w();
              odomAftMapped.pose.pose.position.x = p_predict.x();
              odomAftMapped.pose.pose.position.y = p_predict.y();
              odomAftMapped.pose.pose.position.z = p_predict.z();
              pub_odom.publish(odomAftMapped);
            }
          },
          "stateSLAM");

      process(
          measurement.lidar_points,
          measurement.time_sweep.first,
          measurement.time_sweep.second,
          measurement.image,
          measurement.rendering);

      imu_states.clear();

      last_time_frame = time_frame;
      index_frame++;

      std::vector<point3D>().swap(measurement.lidar_points);

      if (measurement.rendering) {
        measurement.image.release();
      }
    }
  }
}

int main(int argc, char** argv) {

  ros::init(argc, argv, "livo_node");

  std::shared_ptr<lioOptimization> lio;
  lio.reset(new lioOptimization());

#ifdef _OPENMP
  int NUM_THREADS = omp_get_num_procs() / 4;
  omp_set_num_threads(NUM_THREADS);
  std::cout << "OpenMP available. Number of threads: " << omp_get_max_threads() << std::endl;
#else
  puts("OpenMp unavailable");
  exit(-1);
#endif

  std::thread add_color_pointcloud(&lioOptimization::threadAddColorPoints, lio);
  std::thread optimizevis(&lioOptimization::optimize_vis, lio);
  std::thread odom_low(&lioOptimization::run, lio);
  std::thread registered_worker(&lioOptimization::runRegisteredFrontendWorker, lio);

  ros::MultiThreadedSpinner spinner(6);
  spinner.spin();

  lio->stop_thread = true;
  add_color_pointcloud.join();
  optimizevis.join();
  odom_low.join();
  registered_worker.join();

  lio->saveRender();
  lio->saveColorPoints();

  sleep(1);
  return 0;
}
