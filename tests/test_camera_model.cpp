#include <gtest/gtest.h>

#include <cmath>

#include "r680_vio/common/camera_model.hpp"

namespace r680_vio {
namespace {

void VerifyProjectUnprojectAndJacobian(const CameraModel& cam, const Vec3d& p_c) {
  Vec2d uv;
  Eigen::Matrix<double, 2, 3> j_ana;
  ASSERT_TRUE(cam.Project(p_c, &uv, &j_ana));

  // Unproject round-trip check.
  Vec3d bearing;
  ASSERT_TRUE(cam.Unproject(uv, &bearing));
  EXPECT_NEAR(bearing.norm(), 1.0, 1e-10);
  EXPECT_LT((bearing - p_c.normalized()).norm(), 1e-7);

  // Numerical central finite difference Jacobian check.
  constexpr double kEps = 1e-6;
  Eigen::Matrix<double, 2, 3> j_num;
  for (int c = 0; c < 3; ++c) {
    Vec3d dp = Vec3d::Zero();
    dp(c) = kEps;
    Vec2d uv_p;
    Vec2d uv_m;
    ASSERT_TRUE(cam.Project(p_c + dp, &uv_p));
    ASSERT_TRUE(cam.Project(p_c - dp, &uv_m));
    j_num.col(c) = (uv_p - uv_m) / (2.0 * kEps);
  }
  EXPECT_LT((j_ana - j_num).cwiseAbs().maxCoeff(), 1e-5) << "Analytical:\n"
                                                         << j_ana << "\nNumerical:\n"
                                                         << j_num;
}

TEST(CameraModelTest, PinholeRadTanRoundTripAndJacobian) {
  CameraIntrinsics intr;
  intr.model = CameraModelType::kPinholeRadTan;
  intr.width = 640;
  intr.height = 480;
  intr.fx = 385.0;
  intr.fy = 384.0;
  intr.cx = 319.5;
  intr.cy = 240.2;
  intr.distortion = {-0.12, 0.04, 0.001, -0.002};

  const auto cam = CameraModel::Create(intr);
  VerifyProjectUnprojectAndJacobian(*cam, Vec3d(0.35, -0.25, 1.8));
  VerifyProjectUnprojectAndJacobian(*cam, Vec3d(-0.8, 0.6, 2.5));
  VerifyProjectUnprojectAndJacobian(*cam, Vec3d(0.0, 0.0, 3.0));
}

TEST(CameraModelTest, DoubleSphereFisheyeRoundTripAndJacobian) {
  CameraIntrinsics intr;
  intr.model = CameraModelType::kDoubleSphere;
  intr.width = 640;
  intr.height = 400;
  intr.fx = 275.0;
  intr.fy = 276.0;
  intr.cx = 320.0;
  intr.cy = 200.0;
  intr.distortion = {-0.18, 0.58};

  const auto cam = CameraModel::Create(intr);
  VerifyProjectUnprojectAndJacobian(*cam, Vec3d(0.4, -0.3, 1.2));
  VerifyProjectUnprojectAndJacobian(*cam, Vec3d(-1.5, 0.9, 1.0));  // Wide-angle ray (> 60 deg)
  VerifyProjectUnprojectAndJacobian(*cam, Vec3d(0.0, 0.0, 2.0));
}

TEST(CameraModelTest, KannalaBrandt4AndRationalPolynomialJacobians) {
  CameraIntrinsics kb4;
  kb4.model = CameraModelType::kKannalaBrandt4;
  kb4.width = 640;
  kb4.height = 400;
  kb4.fx = 250.0;
  kb4.fy = 250.0;
  kb4.cx = 320.0;
  kb4.cy = 200.0;
  kb4.distortion = {-0.02, 0.005, -0.001, 0.0002};
  const auto cam_kb = CameraModel::Create(kb4);
  VerifyProjectUnprojectAndJacobian(*cam_kb, Vec3d(0.4, -0.3, 1.2));
  VerifyProjectUnprojectAndJacobian(*cam_kb, Vec3d(-1.4, 0.8, 0.9));
  VerifyProjectUnprojectAndJacobian(*cam_kb, Vec3d(0.0, 0.0, 2.0));

  CameraIntrinsics rat;
  rat.model = CameraModelType::kPinholeRadTan;
  rat.width = 640;
  rat.height = 400;
  rat.fx = 310.0;
  rat.fy = 310.0;
  rat.cx = 320.0;
  rat.cy = 200.0;
  rat.distortion = {-0.15, 0.05, 0.001, -0.001, -0.004, 0.08, 0.02, -0.002};
  const auto cam_rat = CameraModel::Create(rat);
  VerifyProjectUnprojectAndJacobian(*cam_rat, Vec3d(0.35, -0.25, 1.5));
  VerifyProjectUnprojectAndJacobian(*cam_rat, Vec3d(-0.7, 0.5, 2.0));
}

}  // namespace
}  // namespace r680_vio
