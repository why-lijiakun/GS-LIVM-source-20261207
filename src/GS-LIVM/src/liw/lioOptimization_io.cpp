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
#include <torch/nn/functional/pooling.h>
#include "gs/loss_utils.cuh"

#define DEBUG_FILE_DIR(name) (std::string(std::string(ROOT_DIR) + "output/" + name))

namespace {

std::string extractLastPathComponent(const std::string& path) {
  size_t last_slash = path.find_last_of('/');
  if (last_slash == std::string::npos) {
    throw std::runtime_error("Invalid path format");
  }

  std::string last_component = path.substr(last_slash + 1);

  size_t dot_pos = last_component.find_last_of('.');
  if (dot_pos != std::string::npos) {
    last_component = last_component.substr(0, dot_pos);
  }

  return last_component;
}

}  // namespace

void lioOptimization::gsAddCamera(cloudFrame* p_frame, std::vector<Camera>& cams) {
  torch::Tensor original_image_tensor;
  cv::Mat rgbimage;
  cv::cvtColor(p_frame->rgb_image, rgbimage, cv::COLOR_BGR2RGB);
  original_image_tensor = torch::from_blob(rgbimage.data, {p_frame->image_rows, p_frame->image_cols, 3}, torch::kUInt8);
  original_image_tensor = original_image_tensor.permute({2, 0, 1}).clone();

  cams.push_back(Camera(
      index_frame,
      p_frame->p_state->q_world_camera.toRotationMatrix().cast<float>(),
      p_frame->p_state->t_world_camera.cast<float>(),
      static_cast<float>(p_frame->p_state->fx),
      static_cast<float>(p_frame->p_state->fy),
      static_cast<float>(p_frame->p_state->cx),
      static_cast<float>(p_frame->p_state->cy),
      focal2fov(static_cast<float>(p_frame->p_state->fx), p_frame->image_cols),
      focal2fov(static_cast<float>(p_frame->p_state->fy), p_frame->image_rows),
      original_image_tensor,
      std::to_string(index_frame) + "_" + std::to_string(0) + ".png",
      index_frame));
}
void lioOptimization::recordSinglePose(cloudFrame* p_frame) {
  std::ofstream foutC(std::string(output_path + "/pose.txt"), std::ios::app);

  foutC.setf(std::ios::scientific, std::ios::floatfield);
  foutC.precision(6);

  foutC << std::fixed << p_frame->time_sweep_end << " ";
  foutC << p_frame->p_state->translation.x() << " " << p_frame->p_state->translation.y() << " "
        << p_frame->p_state->translation.z() << " ";
  foutC << p_frame->p_state->rotation.x() << " " << p_frame->p_state->rotation.y() << " "
        << p_frame->p_state->rotation.z() << " " << p_frame->p_state->rotation.w();
  foutC << std::endl;

  foutC.close();

  if (initial_flag) {
    std::ofstream foutC2(std::string(output_path + "/velocity.txt"), std::ios::app);

    foutC2.setf(std::ios::scientific, std::ios::floatfield);
    foutC2.precision(6);

    foutC2 << std::fixed << p_frame->time_sweep_end << " ";
    foutC2 << p_frame->p_state->velocity.x() << " " << p_frame->p_state->velocity.y() << " "
           << p_frame->p_state->velocity.z();
    foutC2 << std::endl;

    foutC2.close();

    std::ofstream foutC3(std::string(output_path + "/bias.txt"), std::ios::app);

    foutC3.setf(std::ios::scientific, std::ios::floatfield);
    foutC3.precision(6);

    foutC3 << std::fixed << p_frame->time_sweep_end << " ";
    foutC3 << p_frame->p_state->ba.x() << " " << p_frame->p_state->ba.y() << " " << p_frame->p_state->ba.z() << " ";
    foutC3 << p_frame->p_state->bg.x() << " " << p_frame->p_state->bg.y() << " " << p_frame->p_state->bg.z();
    foutC3 << std::endl;

    foutC3.close();
  }
}
void lioOptimization::set_posestamp(geometry_msgs::PoseStamped& body_pose_out, cloudFrame* p_frame) {
  body_pose_out.pose.position.x = p_frame->p_state->translation.x();
  body_pose_out.pose.position.y = p_frame->p_state->translation.y();
  body_pose_out.pose.position.z = p_frame->p_state->translation.z();

  body_pose_out.pose.orientation.x = p_frame->p_state->rotation.x();
  body_pose_out.pose.orientation.y = p_frame->p_state->rotation.y();
  body_pose_out.pose.orientation.z = p_frame->p_state->rotation.z();
  body_pose_out.pose.orientation.w = p_frame->p_state->rotation.w();
}
void lioOptimization::publish_path(ros::Publisher pub_path, cloudFrame* p_frame) {
  set_posestamp(msg_body_pose, p_frame);
  msg_body_pose.header.stamp = ros::Time().fromSec(p_frame->time_sweep_end);
  msg_body_pose.header.frame_id = "camera_init";

  static int i = 0;
  i++;
  if (i % 20 == 0) {
    path.poses.push_back(msg_body_pose);
    pub_path.publish(path);
  }
}
void lioOptimization::publishCLoudWorld(
    ros::Publisher& pub_cloud_world,
    pcl::PointCloud<pcl::PointXYZI>::Ptr pcl_points,
    cloudFrame* p_frame) {
  sensor_msgs::PointCloud2 laserCloudmsg;
  pcl::toROSMsg(*pcl_points, laserCloudmsg);
  laserCloudmsg.header.stamp = ros::Time().fromSec(p_frame->time_sweep_end);
  laserCloudmsg.header.frame_id = "camera_init";
  pub_cloud_world.publish(laserCloudmsg);
}
void lioOptimization::pubColorPoints(ros::Publisher& pub_cloud_rgb, cloudFrame* p_frame) {
  pcl::PointCloud<pcl::PointXYZRGB> points_rgb_vec;
  sensor_msgs::PointCloud2 ros_points_msg;

  // int num_publish = 0;

  for (int i = 0; i < img_pro->map_tracker->rgb_points_vec.size(); i++) {
    rgbPoint* p_point = img_pro->map_tracker->rgb_points_vec[i];

    if (p_point->N_rgb < map_options.pub_point_minimum_views)
      continue;

    pcl::PointXYZRGB rgb_point;

    rgb_point.x = p_point->getPosition()[0];
    rgb_point.y = p_point->getPosition()[1];
    rgb_point.z = p_point->getPosition()[2];
    rgb_point.r = p_point->getRgb()[2];
    rgb_point.g = p_point->getRgb()[1];
    rgb_point.b = p_point->getRgb()[0];

    points_rgb_vec.push_back(rgb_point);
  }

  pcl::toROSMsg(points_rgb_vec, ros_points_msg);

  ros_points_msg.header.stamp = ros::Time().fromSec(p_frame->time_sweep_end);
  ros_points_msg.header.frame_id = "camera_init";

  pub_cloud_rgb.publish(ros_points_msg);
}
void lioOptimization::threadAddColorPoints() {
  int last_pub_map_index = -1000;
  int sleep_time_after_pub = 10;

  while (1) {
    if (stop_thread) {
      std::cout << "Stop threadAddColorPoints thread.\n" << std::endl;
      break;
    }

    int points_size;
    {
      std::lock_guard<std::mutex> lock(*img_pro->map_tracker->mutex_rgb_points_vec);
      points_size = img_pro->map_tracker->rgb_points_vec.size();
    }

    pcl::PointCloud<pcl::PointXYZRGB>::Ptr points_rgb_vec(new pcl::PointCloud<pcl::PointXYZRGB>());
    int updated_frame_index;
    {
      std::lock_guard<std::mutex> lock(*img_pro->map_tracker->mutex_frame_index);
      updated_frame_index = img_pro->map_tracker->updated_frame_index;
    }

    if (last_pub_map_index == updated_frame_index) {
      continue;
    }

    last_pub_map_index = updated_frame_index;

    for (int i = 0; i < points_size - new_add_point_index; i++) {
      pcl::PointXYZRGB tmp_point;
      {
        std::lock_guard<std::mutex> lock(*img_pro->map_tracker->mutex_rgb_points_vec);
        tmp_point.x = img_pro->map_tracker->rgb_points_vec[new_add_point_index + i]->getPosition()[0];
        tmp_point.y = img_pro->map_tracker->rgb_points_vec[new_add_point_index + i]->getPosition()[1];
        tmp_point.z = img_pro->map_tracker->rgb_points_vec[new_add_point_index + i]->getPosition()[2];
        tmp_point.r = img_pro->map_tracker->rgb_points_vec[new_add_point_index + i]->getRgb()[2];
        tmp_point.g = img_pro->map_tracker->rgb_points_vec[new_add_point_index + i]->getRgb()[1];
        tmp_point.b = img_pro->map_tracker->rgb_points_vec[new_add_point_index + i]->getRgb()[0];
        points_rgb_vec->push_back(tmp_point);
      }
    }
    {
      std::lock_guard<std::mutex> lock(color_points_mutex);
      if (points_rgb_vec->size() > 0) {
        *color_points_world += *points_rgb_vec;
      }
    }

    new_add_point_index = points_size;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
}
void lioOptimization::addPointToPcl(
    pcl::PointCloud<pcl::PointXYZI>::Ptr pcl_points,
    rgbPoint& point,
    cloudFrame* p_frame) {
  pcl::PointXYZI cloudTemp;

  cloudTemp.x = point.getPosition().x();
  cloudTemp.y = point.getPosition().y();
  cloudTemp.z = point.getPosition().z();
  cloudTemp.intensity = 50 * (cloudTemp.z - p_frame->p_state->translation.z());
  pcl_points->points.push_back(cloudTemp);
}
cv::Mat lioOptimization::tensor2CvMat3X(torch::Tensor& tensor) {
  // torch.squeeze(input, dim=None, *, out=None) → Tensor
  // Returns a tensor with all the dimensions of input of size 1 removed.
  // tensor.detach
  // Returns a new Tensor, detached from the current graph.
  // permute dimension, 3x700x700 => 700x700x3
  tensor = tensor.detach().permute({1, 2, 0}).to(torch::kCPU);
  // float to 255 range
  tensor = tensor.mul(255).clamp(0, 255).to(torch::kU8);

  // shape of tensor
  int64_t height = tensor.size(0);
  int64_t width = tensor.size(1);

  // Mat takes data form like {0,0,255,0,0,255,...} ({B,G,R,B,G,R,...})
  // so we must reshape tensor, otherwise we get a 3x3 grid
  tensor = tensor.reshape({width * height * 3});
  // CV_8UC3 is an 8-bit unsigned integer matrix/image with 3 channels
  cv::Mat imgbin(cv::Size(width, height), CV_8UC3, tensor.data_ptr());
  cv::Mat imgbinrgb;
  cv::cvtColor(imgbin, imgbinrgb, cv::COLOR_BGR2RGB);

  return imgbinrgb;
}
void lioOptimization::saveDepthMapAsNPY(torch::Tensor& tensor, const std::string& filename) {
  tensor = tensor.to(torch::kFloat32).detach().cpu();
  cv::Mat depthMap(tensor.size(0), tensor.size(1), CV_32F, tensor.data_ptr<float>());

  // Convert cv::Mat to std::vector<float>
  std::vector<float> depthData(depthMap.begin<float>(), depthMap.end<float>());

  // Save to npy file
  cnpy::npy_save(
      filename, &depthData[0], {static_cast<size_t>(depthMap.rows), static_cast<size_t>(depthMap.cols)}, "w");
}
cv::Mat lioOptimization::tensor2CvMat2X(torch::Tensor& tensor, float maxDepth) {
  tensor = tensor.to(torch::kFloat32).detach().cpu();
  tensor = tensor.squeeze(0);
  cv::Mat depthMap(tensor.size(0), tensor.size(1), CV_32F, tensor.data_ptr<float>());

  depthMap = depthMap * (255.0f / maxDepth);

  cv::Mat depthMap8U;
  depthMap.convertTo(depthMap8U, CV_8U);

  cv::Mat colorMap;
  cv::applyColorMap(depthMap8U, colorMap, cv::COLORMAP_JET);

  return colorMap;
}
void lioOptimization::saveRender() {
  if (_cameras.empty() && rmgs_test_cameras.empty()) {
    ROS_WARN("No camera frames were collected; skipping render export.");
    return;
  }
  const auto gaussian_xyz = gaussian_pro->Get_xyz();
  if (!gaussian_xyz.defined() || gaussian_xyz.numel() == 0) {
    ROS_WARN("No Gaussian primitives were initialized; skipping render export.");
    return;
  }

  const std::filesystem::path save_path =
      gsmodelParams.output_path / extractLastPathComponent(save_bag_path);
  const std::string save_dir = save_path.string();
  std::filesystem::create_directories(save_path);
  std::cout << "Results have been saved to " << save_dir << std::endl;

  gs::param::Write_model_parameters_to_file(gsmodelParams, save_dir);
  const double duration = last_time_img - start_time_img;
  common::Timer::DumpIntoFile(_cameras.size(), duration, save_dir + "/log_time.txt");

  torch::NoGradGuard no_grad;
  gaussian_pro->Save_ply(save_dir, 10086, true);

  const std::filesystem::path eval_root = save_path / "inmemory_eval";
  std::filesystem::create_directories(eval_root);
  {
    std::ofstream note(eval_root / "README.txt");
    note << "DIAGNOSTIC ONLY: renders in this directory come from the in-memory model at shutdown.\n"
         << "They are not the formal ordinary-PLY reload evaluation.\n"
         << "Formal version metrics must be written under formal_ply_eval/.\n";
  }

  auto export_camera_set = [&](
                               std::vector<std::vector<Camera>>& cameras,
                               const std::vector<int>& segment_ids,
                               const std::string& split_name) {
    if (cameras.empty()) {
      return;
    }

    const std::filesystem::path split_root = eval_root / split_name;
    const std::filesystem::path rendered_pair_dir = split_root / "rendered_pairs";
    const std::filesystem::path rendered_rgb_dir = split_root / "rendered_rgb";
    const std::filesystem::path ground_truth_dir = split_root / "ground_truth";
    const std::filesystem::path rendered_depth_dir = split_root / "rendered_depth";
    const std::filesystem::path supervision_dir = split_root / "supervision";
    std::filesystem::create_directories(rendered_pair_dir);
    std::filesystem::create_directories(rendered_rgb_dir);
    std::filesystem::create_directories(ground_truth_dir);
    std::filesystem::create_directories(rendered_depth_dir);
    std::filesystem::create_directories(supervision_dir);

    std::ofstream metrics(split_root / "metrics.csv");
    metrics << "frame,segment_id,psnr,ssim,mean_opacity,support_fraction,white_hole_fraction\n";
    metrics << std::setprecision(9);

    cv::VideoWriter video_writer;
    float psnr_sum = 0.f;
    float ssim_sum = 0.f;
    int count = 0;
    for (auto& camera_group : cameras) {
      if (camera_group.empty()) {
        continue;
      }

      auto gt_image = camera_group[0].Get_original_image_cuda();
      auto [image, depth, depth_sol] = render(camera_group[0], gaussian_pro, background);
      auto frame_psnr = gaussian_splatting::psnr(image, gt_image);
      auto frame_ssim =
          gaussian_splatting::ssim(image, gt_image, conv_window, window_size, channel);
      psnr_sum += frame_psnr.item<float>();
      ssim_sum += frame_ssim.item<float>();

      const float mean_opacity = depth_sol.mean().item<float>();
      const float support_fraction =
          (depth_sol >= rmgs_support_opacity_threshold).to(torch::kFloat32).mean().item<float>();
      const auto near_white = (image >= (250.f / 255.f)).all(0);
      const auto target_not_white = (gt_image < (245.f / 255.f)).any(0);
      const float white_hole_fraction =
          (near_white * target_not_white).to(torch::kFloat32).mean().item<float>();
      const int segment_id = count < static_cast<int>(segment_ids.size())
          ? segment_ids[count]
          : -1;
      const Camera& export_camera = camera_group[0];
      const Eigen::Matrix4f pose_world_camera =
          export_camera.Get_pose_world_camera().matrix();
      const Eigen::Matrix3f& intrinsics = export_camera.Get_K();
      const std::string stem = std::to_string(count);
      std::ofstream metadata(supervision_dir / (stem + "_meta.txt"));
      metadata << std::setprecision(17)
               << "frame_index=" << count << '\n'
               << "segment_id=" << segment_id << '\n'
               << "width=" << export_camera.Get_image_width() << '\n'
               << "height=" << export_camera.Get_image_height() << '\n'
               << "fx=" << intrinsics(0, 0) << '\n'
               << "fy=" << intrinsics(1, 1) << '\n'
               << "cx=" << intrinsics(0, 2) << '\n'
               << "cy=" << intrinsics(1, 2) << '\n';
      for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 4; ++column) {
          metadata << "pose_" << row << column << '='
                   << pose_world_camera(row, column) << '\n';
        }
      }
      metrics << count << ',' << segment_id << ',' << frame_psnr.item<float>() << ','
              << frame_ssim.item<float>() << ',' << mean_opacity << ',' << support_fraction
              << ',' << white_hole_fraction << '\n';

      auto render_image = tensor2CvMat3X(image);
      auto ground_truth_image = tensor2CvMat3X(gt_image);
      auto depth_image = tensor2CvMat2X(depth);
      cv::Mat merged_image;
      cv::hconcat(render_image, ground_truth_image, merged_image);

      cv::imwrite((rendered_pair_dir / (stem + ".png")).string(), merged_image);
      cv::imwrite((rendered_rgb_dir / (stem + ".png")).string(), render_image);
      cv::imwrite((ground_truth_dir / (stem + ".png")).string(), ground_truth_image);
      cv::imwrite((supervision_dir / (stem + "_rgb.png")).string(), ground_truth_image);
      cv::imwrite((rendered_depth_dir / (stem + "_depth.png")).string(), depth_image);

      if (rmgs_export_video) {
        if (!video_writer.isOpened()) {
          video_writer.open(
              (split_root / "comparison.mp4").string(),
              cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
              10,
              merged_image.size(),
              true);
        }
        if (video_writer.isOpened()) {
          video_writer << merged_image;
        }
      }
      ++count;
    }

    if (count == 0) {
      return;
    }
    const float mean_psnr = psnr_sum / count;
    const float mean_ssim = ssim_sum / count;
    metrics << "mean,-1," << mean_psnr << ',' << mean_ssim << ",,,\n";
    video_writer.release();
    std::cout << "in-memory " << split_name << " cameras: " << count
              << ", mean psnr: " << mean_psnr << ", mean ssim: " << mean_ssim
              << std::endl;
  };

  if (rmgs_export_training_renders) {
    export_camera_set(_cameras, rmgs_camera_segment_ids, "train");
  }
  if (rmgs_export_inmemory_test) {
    export_camera_set(rmgs_test_cameras, rmgs_test_camera_segment_ids, "test");
  }
}
void lioOptimization::saveColorPoints() {
  if (rmgs_ffm_request_only) {
    ROS_INFO("RMGS request-only mode: skipping colored point-cloud export.");
    return;
  }
  std::string pcd_path = std::string(output_path + "/rgb_map.pcd");
  std::cout << "Save colored points to " << pcd_path << std::endl;

  pcl::PointCloud<pcl::PointXYZRGB> pcd_rgb;

  long point_size = img_pro->map_tracker->rgb_points_vec.size();
  pcd_rgb.resize(point_size);

  long point_count = 0;

  for (long i = point_size - 1; i > 0; i--) {
    int N_rgb;
    {
      std::lock_guard<std::mutex> lock(*img_pro->map_tracker->mutex_rgb_points_vec);
      N_rgb = img_pro->map_tracker->rgb_points_vec[i]->N_rgb;
    }

    if (N_rgb < map_options.pub_point_minimum_views) {
      continue;
    }

    pcl::PointXYZRGB point;
    {
      std::lock_guard<std::mutex> lock(*img_pro->map_tracker->mutex_rgb_points_vec);
      pcd_rgb.points[point_count].x = img_pro->map_tracker->rgb_points_vec[i]->getPosition()[0];
      pcd_rgb.points[point_count].y = img_pro->map_tracker->rgb_points_vec[i]->getPosition()[1];
      pcd_rgb.points[point_count].z = img_pro->map_tracker->rgb_points_vec[i]->getPosition()[2];
      pcd_rgb.points[point_count].r = img_pro->map_tracker->rgb_points_vec[i]->getRgb()[2];
      pcd_rgb.points[point_count].g = img_pro->map_tracker->rgb_points_vec[i]->getRgb()[1];
      pcd_rgb.points[point_count].b = img_pro->map_tracker->rgb_points_vec[i]->getRgb()[0];
    }
    point_count++;
  }

  pcd_rgb.resize(point_count);

  // Registered-frontend mode intentionally bypasses the legacy RGB map tracker.
  // PCL throws pcl::IOException when asked to write an empty cloud, so treat
  // an empty legacy RGB map as a valid no-op rather than an exit-time failure.
  if (pcd_rgb.empty()) {
    ROS_INFO_STREAM("Skipping legacy rgb_map.pcd export: no RGB-map points available.");
    return;
  }

  // std::cout << "Total have " << point_count << " points." << std::endl;
  // std::cout << "Now write to: " << pcd_path << std::endl;
  pcl::io::savePCDFileBinary(pcd_path, pcd_rgb);
}
