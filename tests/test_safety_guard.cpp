#include <gtest/gtest.h>

#include <limits>

#include "r680_vio/backend/safety_guard.hpp"

namespace r680_vio {
namespace {

VioEstimate MakeHealthyEstimate(TimestampNs ts, const Vec3d& pos) {
  VioEstimate est;
  est.timestamp_ns = ts;
  est.t_w_b = SE3d(SO3d(), pos);
  est.velocity_w = Vec3d(0.2, 0.0, 0.0);
  est.bias.gyro = Vec3d(0.01, -0.01, 0.005);
  est.bias.accel = Vec3d(0.05, -0.03, 0.02);
  est.pose_covariance = Mat6d::Identity() * 1e-3;
  est.tracked_features = 80;
  est.stereo_features = 60;
  return est;
}

TEST(SafetyGuardTest, RejectsNegativeDiagonalAsymmetricAndNanCovariance) {
  SafetyGuardConfig cfg;
  SafetyGuard guard(cfg);

  // Regression test for R680 frame-239 negative covariance diagonal (-0.002283).
  auto bad_neg = MakeHealthyEstimate(1'000'000'000, Vec3d::Zero());
  bad_neg.pose_covariance(2, 2) = -0.002283;
  const auto res_neg = guard.Evaluate(bad_neg, true);
  EXPECT_FALSE(res_neg.passed);
  EXPECT_EQ(res_neg.status, VioHealthStatus::kFaultInvalidCovariance);

  auto bad_nan = MakeHealthyEstimate(1'033'000'000, Vec3d::Zero());
  bad_nan.pose_covariance(0, 0) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(guard.Evaluate(bad_nan, true).passed);

  auto bad_asym = MakeHealthyEstimate(1'066'000'000, Vec3d::Zero());
  bad_asym.pose_covariance(0, 1) = 0.02;
  bad_asym.pose_covariance(1, 0) = -0.02;
  EXPECT_FALSE(guard.Evaluate(bad_asym, true).passed);
}

TEST(SafetyGuardTest, RejectsBiasDivergenceAndPoseJump) {
  SafetyGuardConfig cfg;
  SafetyGuard guard(cfg);

  const auto ok0 = MakeHealthyEstimate(1'000'000'000, Vec3d::Zero());
  const auto res0 = guard.Evaluate(ok0, true);
  ASSERT_TRUE(res0.passed);
  EXPECT_EQ(res0.status, VioHealthStatus::kTrackingInertialReady);

  // Accel bias divergence.
  auto bad_bias = MakeHealthyEstimate(1'033'000'000, Vec3d(0.05, 0.0, 0.0));
  bad_bias.bias.accel = Vec3d(0.0, 0.0, 3.2);
  const auto res_bias = guard.Evaluate(bad_bias, true);
  EXPECT_FALSE(res_bias.passed);
  EXPECT_EQ(res_bias.status, VioHealthStatus::kFaultBiasDiverged);

  // Visual-only mode ignores IMU bias check.
  const auto res_vis = guard.Evaluate(bad_bias, false);
  EXPECT_TRUE(res_vis.passed);
  EXPECT_EQ(res_vis.status, VioHealthStatus::kTrackingVisualReady);

  // Single-step pose jump > 1.5 m over 33 ms must still be rejected.
  auto jump = MakeHealthyEstimate(1'066'000'000, Vec3d(2.5, 0.0, 0.0));
  const auto res_jump = guard.Evaluate(jump, true);
  EXPECT_FALSE(res_jump.passed);
  EXPECT_EQ(res_jump.status, VioHealthStatus::kFaultPoseJump);

  // After a 1.0 s visual blackout while moving smoothly at 5 m/s (5 m displacement),
  // the time-scaled threshold must allow clean recovery rather than permanently latching.
  auto recovered = MakeHealthyEstimate(2'033'000'000, Vec3d(5.0, 0.0, 0.0));
  const auto res_rec = guard.Evaluate(recovered, true);
  EXPECT_TRUE(res_rec.passed);
  EXPECT_EQ(res_rec.status, VioHealthStatus::kTrackingInertialReady);
}

}  // namespace
}  // namespace r680_vio
