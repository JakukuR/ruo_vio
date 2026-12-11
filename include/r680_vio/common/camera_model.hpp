#pragma once

#include <Eigen/Core>
#include <concepts>
#include <memory>
#include <variant>

#include "r680_vio/common/config.hpp"
#include "r680_vio/common/types.hpp"

namespace r680_vio {

// C++20 concept constraining zero-overhead camera projection models.
template <typename T>
concept CameraProjectionModel = requires(const T& cam, const Vec3d& p_c, const Vec2d& uv_in,
                                         Vec2d* uv_out, Eigen::Matrix<double, 2, 3>* jac,
                                         Vec3d* bearing) {
  { cam.Type() }
  noexcept->std::same_as<CameraModelType>;
  { cam.Width() }
  noexcept->std::same_as<int>;
  { cam.Height() }
  noexcept->std::same_as<int>;
  { cam.Project(p_c, uv_out, jac) } -> std::same_as<bool>;
  { cam.Unproject(uv_in, bearing) } -> std::same_as<bool>;
};

// Abstract camera projection model supporting analytical Jacobians.
// Tracking operates directly on raw (distorted) images to avoid costly
// full-frame undistortion on Cortex-A55 (RDK-X5) and preserve wide FOV.
class CameraModel {
 public:
  virtual ~CameraModel() = default;

  [[nodiscard]] virtual CameraModelType Type() const noexcept = 0;
  [[nodiscard]] virtual int Width() const noexcept = 0;
  [[nodiscard]] virtual int Height() const noexcept = 0;

  // Projects 3D point p_c in camera frame to pixel uv.
  // If d_uv_d_pc != nullptr, writes exact 2x3 analytical Jacobian.
  [[nodiscard]] virtual bool Project(const Vec3d& p_c, Vec2d* uv,
                                     Eigen::Matrix<double, 2, 3>* d_uv_d_pc = nullptr) const = 0;

  // Unprojects pixel uv to a unit bearing vector in camera frame.
  [[nodiscard]] virtual bool Unproject(const Vec2d& uv, Vec3d* bearing) const = 0;

  [[nodiscard]] bool InBounds(const Vec2d& uv, double margin = 0.0) const noexcept {
    return uv.x() >= margin && uv.y() >= margin &&
           uv.x() <= static_cast<double>(Width() - 1) - margin &&
           uv.y() <= static_cast<double>(Height() - 1) - margin;
  }

  [[nodiscard]] static std::unique_ptr<CameraModel> Create(const CameraIntrinsics& intrinsics);
};

// Standard pinhole with radial-tangential distortion (k1, k2, p1, p2) - D455 / narrow lenses.
class PinholeRadTanCamera final : public CameraModel {
 public:
  explicit PinholeRadTanCamera(const CameraIntrinsics& intrinsics);

  [[nodiscard]] CameraModelType Type() const noexcept override {
    return CameraModelType::kPinholeRadTan;
  }
  [[nodiscard]] int Width() const noexcept override { return width_; }
  [[nodiscard]] int Height() const noexcept override { return height_; }

  [[nodiscard]] bool Project(const Vec3d& p_c, Vec2d* uv,
                             Eigen::Matrix<double, 2, 3>* d_uv_d_pc = nullptr) const override;
  [[nodiscard]] bool Unproject(const Vec2d& uv, Vec3d* bearing) const override;

 private:
  int width_ = 0;
  int height_ = 0;
  double fx_ = 0.0;
  double fy_ = 0.0;
  double cx_ = 0.0;
  double cy_ = 0.0;
  double k1_ = 0.0;
  double k2_ = 0.0;
  double p1_ = 0.0;
  double p2_ = 0.0;
  double k3_ = 0.0;
  double k4_ = 0.0;
  double k5_ = 0.0;
  double k6_ = 0.0;
};

// Kannala-Brandt 4 / ROS equidistant fisheye model [k1, k2, k3, k4] (OAK-D Pro W / OV9281).
class KannalaBrandt4Camera final : public CameraModel {
 public:
  explicit KannalaBrandt4Camera(const CameraIntrinsics& intrinsics);

  [[nodiscard]] CameraModelType Type() const noexcept override {
    return CameraModelType::kKannalaBrandt4;
  }
  [[nodiscard]] int Width() const noexcept override { return width_; }
  [[nodiscard]] int Height() const noexcept override { return height_; }

  [[nodiscard]] bool Project(const Vec3d& p_c, Vec2d* uv,
                             Eigen::Matrix<double, 2, 3>* d_uv_d_pc = nullptr) const override;
  [[nodiscard]] bool Unproject(const Vec2d& uv, Vec3d* bearing) const override;

 private:
  int width_ = 0;
  int height_ = 0;
  double fx_ = 0.0;
  double fy_ = 0.0;
  double cx_ = 0.0;
  double cy_ = 0.0;
  double k1_ = 0.0;
  double k2_ = 0.0;
  double k3_ = 0.0;
  double k4_ = 0.0;
};

// Double Sphere camera model (Usenko et al., 3DV 2018) - ideal for wide-angle / fisheye OV9281.
// Closed-form projection and unprojection with zero trigonometric operations.
class DoubleSphereCamera final : public CameraModel {
 public:
  explicit DoubleSphereCamera(const CameraIntrinsics& intrinsics);

  [[nodiscard]] CameraModelType Type() const noexcept override {
    return CameraModelType::kDoubleSphere;
  }
  [[nodiscard]] int Width() const noexcept override { return width_; }
  [[nodiscard]] int Height() const noexcept override { return height_; }

  [[nodiscard]] bool Project(const Vec3d& p_c, Vec2d* uv,
                             Eigen::Matrix<double, 2, 3>* d_uv_d_pc = nullptr) const override;
  [[nodiscard]] bool Unproject(const Vec2d& uv, Vec3d* bearing) const override;

 private:
  int width_ = 0;
  int height_ = 0;
  double fx_ = 0.0;
  double fy_ = 0.0;
  double cx_ = 0.0;
  double cy_ = 0.0;
  double xi_ = 0.0;
  double alpha_ = 0.5;
};

static_assert(CameraProjectionModel<PinholeRadTanCamera>);
static_assert(CameraProjectionModel<DoubleSphereCamera>);
static_assert(CameraProjectionModel<KannalaBrandt4Camera>);

// Closed variant for static-dispatch hot paths (std::visit without vtable indirection).
using CameraVariant = std::variant<PinholeRadTanCamera, DoubleSphereCamera, KannalaBrandt4Camera>;

[[nodiscard]] inline CameraVariant MakeCameraVariant(const CameraIntrinsics& intrinsics) {
  switch (intrinsics.model) {
    case CameraModelType::kPinholeRadTan:
      return PinholeRadTanCamera(intrinsics);
    case CameraModelType::kDoubleSphere:
      return DoubleSphereCamera(intrinsics);
    case CameraModelType::kKannalaBrandt4:
      return KannalaBrandt4Camera(intrinsics);
  }
  return PinholeRadTanCamera(intrinsics);
}

}  // namespace r680_vio
