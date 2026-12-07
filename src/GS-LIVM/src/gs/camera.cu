#include <torch/torch.h>
#include <string>
#include <utility>
#include "gs/camera.cuh"

Camera::Camera(
    int imported_colmap_id,
    Eigen::Matrix3f R,
    Eigen::Vector3f T,
    float f_x,
    float f_y,
    float c_x,
    float c_y,
    float FoVx,
    float FoVy,
    torch::Tensor image,
    std::string image_name,
    int uid,
    float scale)
    : _colmap_id(imported_colmap_id),
      _R(R),
      _T(T),
      _FoVx(FoVx),
      _FoVy(FoVy),
      _image_name(std::move(std::move(image_name))),
      _uid(uid),
      _scale(scale) {

  auto cpu_image = image.detach().cpu().contiguous();
  if (cpu_image.scalar_type() == torch::kUInt8) {
    this->_original_image = std::move(cpu_image);
  } else {
    this->_original_image =
        torch::clamp(cpu_image, 0.f, 1.f).mul(255.f).round().to(torch::kUInt8).contiguous();
  }
  this->_image_width = this->_original_image.size(2);
  this->_image_height = this->_original_image.size(1);

  this->_zfar = 100.f;
  this->_znear = 0.01f;

  this->_projection_matrix =
      getProjectionMatrix(
          this->_znear,
          this->_zfar,
          f_x,
          f_y,
          c_x,
          c_y,
          this->_image_width,
          this->_image_height)
          .to(torch::kCUDA, true);

  this->_K = Eigen::Matrix3f::Identity();
  this->_K(0, 0) = f_x;
  this->_K(1, 1) = f_y;
  this->_K(0, 2) = c_x;
  this->_K(1, 2) = c_y;
  RefreshPoseTransforms();
}

Eigen::Isometry3f Camera::Get_pose_world_camera() const {
  Eigen::Isometry3f pose = Eigen::Isometry3f::Identity();
  pose.linear() = _R;
  pose.translation() = _T;
  return pose;
}

void Camera::ApplyWorldTransform(const Eigen::Isometry3f& transform_world_world) {
  const Eigen::Isometry3f transformed =
      transform_world_world * Get_pose_world_camera();
  _R = transformed.linear();
  _T = transformed.translation();
  RefreshPoseTransforms();
}

void Camera::RefreshPoseTransforms() {
  Eigen::Matrix4f Tcw = Eigen::Matrix4f::Identity();
  Tcw.block<3, 3>(0, 0) = _R.transpose();
  Tcw.block<3, 1>(0, 3) = -_R.transpose() * _T;
  torch::Tensor world_view_transform =
      torch::from_blob(Tcw.data(), {4, 4}, torch::kFloat32);
  _world_view_transform = world_view_transform.clone().to(torch::kCUDA, true);
  _full_proj_transform =
      _world_view_transform.unsqueeze(0).bmm(_projection_matrix.unsqueeze(0)).squeeze(0);
  _camera_center = _world_view_transform.inverse()[3].slice(0, 0, 3);
}

torch::Tensor Camera::Get_original_image_cuda() const {
  return _original_image.to(torch::kCUDA, torch::kFloat32, true).div_(255.f);
}

torch::Tensor getProjectionMatrix(
    float znear,
    float zfar,
    float focal_x,
    float focal_y,
    float principal_x,
    float principal_y,
    int width,
    int height) {
  Eigen::Matrix4f P = Eigen::Matrix4f::Zero();

  P(0, 0) = 2.f * focal_x / static_cast<float>(width);
  P(1, 1) = 2.f * focal_y / static_cast<float>(height);
  // ndc2Pix maps NDC -1 to pixel center -0.5, hence the +1 term.
  P(0, 2) = (2.f * principal_x + 1.f) / static_cast<float>(width) - 1.f;
  P(1, 2) = (2.f * principal_y + 1.f) / static_cast<float>(height) - 1.f;
  P(3, 2) = 1.f;
  P(2, 2) = zfar / (zfar - znear);
  P(2, 3) = -(zfar * znear) / (zfar - znear);

  auto PTensor = torch::from_blob(P.data(), {4, 4}, torch::kFloat32);
  return PTensor.clone();
}

float fov2focal(float fov, int pixels) {
  return static_cast<float>(pixels) / (2.f * std::tan(fov / 2.f));
}

float focal2fov(float focal, int pixels) {
  return 2 * std::atan(static_cast<float>(pixels) / (2.f * focal));
}

// Eigen::Matrix3f qvec2rotmat(const Eigen::Quaternionf& q) {
//   Eigen::Vector4f qvec = q.coeffs();  // [x, y, z, w]

//   Eigen::Matrix3f rotmat;
//   rotmat << 1.f - 2.f * qvec[2] * qvec[2] - 2.f * qvec[3] * qvec[3], 2.f * qvec[1] * qvec[2] - 2.f * qvec[0] * qvec[3],
//       2.f * qvec[3] * qvec[1] + 2.f * qvec[0] * qvec[2], 2.f * qvec[1] * qvec[2] + 2.f * qvec[0] * qvec[3],
//       1.f - 2.f * qvec[1] * qvec[1] - 2.f * qvec[3] * qvec[3], 2.f * qvec[2] * qvec[3] - 2.f * qvec[0] * qvec[1],
//       2.f * qvec[3] * qvec[1] - 2.f * qvec[0] * qvec[2], 2.f * qvec[2] * qvec[3] + 2.f * qvec[0] * qvec[1],
//       1.f - 2.f * qvec[1] * qvec[1] - 2.f * qvec[2] * qvec[2];

//   return rotmat;
// }

// Eigen::Quaternionf rotmat2qvec(const Eigen::Matrix3f& R) {
//   Eigen::Quaternionf qvec(R);
//   // the order of coefficients is different in python implementation.
//   // Might be a bug here if data comes in wrong order! TODO: check
//   if (qvec.w() < 0.f) {
//     qvec.coeffs() *= -1.f;
//   }
//   return qvec;
// }

// torch::Tensor getWorld2View2(
//     const Eigen::Matrix3f& R,
//     const Eigen::Vector3f& t,
//     const Eigen::Vector3f& translate /*= Eigen::Vector3d::Zero()*/,
//     float scale /*= 1.0*/) {
//   Eigen::Matrix4f Rt = Eigen::Matrix4f::Identity();
//   Rt.block<3, 3>(0, 0) = R.transpose();
//   Rt.block<3, 1>(0, 3) = -R.transpose() * t;

//   Eigen::Matrix4f C2W = Rt.inverse();
//   Eigen::Vector3f cam_center = C2W.block<3, 1>(0, 3);
//   cam_center = (cam_center + translate) * scale;
//   C2W.block<3, 1>(0, 3) = cam_center;
//   Rt = C2W.inverse();
//   // Here we create a torch::Tensor from the Eigen::Matrix
//   // Note that the tensor will be on the CPU, you may want to move it to the desired device later
//   torch::Tensor RtTensor = torch::from_blob(Rt.data(), {4, 4}, torch::kFloat32);
//   // clone the tensor to allocate new memory, as from_blob shares the same memory
//   // this step is important if Rt will go out of scope and the tensor will be used later
//   return RtTensor.clone();
// }

// Eigen::Matrix4f getWorld2View2Eigen(
//     const Eigen::Matrix3f& R,
//     const Eigen::Vector3f& t,
//     const Eigen::Vector3f& translate /*= Eigen::Vector3d::Zero()*/,
//     float scale /*= 1.0*/) {
//   Eigen::Matrix4f Rt = Eigen::Matrix4f::Identity();
//   Rt.block<3, 3>(0, 0) = R.transpose();
//   Rt.block<3, 1>(0, 3) = -R.transpose() * t;
//   // Rt.block<3, 1>(0, 3) = t;

//   Eigen::Matrix4f C2W = Rt.inverse();
//   Eigen::Vector3f cam_center = C2W.block<3, 1>(0, 3);
//   cam_center = (cam_center + translate) * scale;
//   C2W.block<3, 1>(0, 3) = cam_center;
//   Rt = C2W.inverse();
//   return Rt;
// }
