#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>

#include "r680_vio/imu/preintegrator.hpp"

namespace r680_vio {
namespace {

TEST(ImuPreintegratorTest, ExactMotionAndBiasJacobians) {
  ImuNoiseConfig noise;
  ImuBias lin_bias;
  lin_bias.gyro = Vec3d(0.01, -0.02, 0.005);
  lin_bias.accel = Vec3d(0.05, -0.04, 0.03);

  ImuPreintegrator pre(noise, lin_bias);
  const Vec3d gyro_meas(0.25, -0.15, 0.40);
  const Vec3d accel_meas(0.4, -0.3, 9.95);
  constexpr double kDt = 0.005;
  for (int i = 0; i < 40; ++i) {
    pre.Integrate(gyro_meas, accel_meas, gyro_meas, accel_meas, kDt);
  }
  EXPECT_NEAR(pre.TotalDt(), 0.2, 1e-12);

  // Covariance must be symmetric positive definite.
  const Mat9d cov = pre.Covariance();
  EXPECT_LT((cov - cov.transpose()).cwiseAbs().maxCoeff(), 1e-12);
  const Eigen::SelfAdjointEigenSolver<Mat9d> eig(cov);
  EXPECT_GT(eig.eigenvalues().minCoeff(), 0.0);

  // Verify analytical bias Jacobians against finite differences on re-integration.
  constexpr double kEps = 1e-6;
  for (int axis = 0; axis < 3; ++axis) {
    ImuBias b_plus = lin_bias;
    b_plus.gyro(axis) += kEps;
    ImuPreintegrator pre_bg(noise, b_plus);
    for (int i = 0; i < 40; ++i) {
      pre_bg.Integrate(gyro_meas, accel_meas, gyro_meas, accel_meas, kDt);
    }
    const Vec3d num_dr_dbg = (pre.DeltaR().inverse() * pre_bg.DeltaR()).log() / kEps;
    const Vec3d num_dv_dbg = (pre_bg.DeltaV() - pre.DeltaV()) / kEps;
    const Vec3d num_dp_dbg = (pre_bg.DeltaP() - pre.DeltaP()) / kEps;
    EXPECT_LT((num_dr_dbg - pre.DrDbg().col(axis)).norm(), 1e-4);
    EXPECT_LT((num_dv_dbg - pre.DvDbg().col(axis)).norm(), 1e-4);
    EXPECT_LT((num_dp_dbg - pre.DpDbg().col(axis)).norm(), 1e-4);

    ImuBias ba_plus = lin_bias;
    ba_plus.accel(axis) += kEps;
    ImuPreintegrator pre_ba(noise, ba_plus);
    for (int i = 0; i < 40; ++i) {
      pre_ba.Integrate(gyro_meas, accel_meas, gyro_meas, accel_meas, kDt);
    }
    const Vec3d num_dv_dba = (pre_ba.DeltaV() - pre.DeltaV()) / kEps;
    const Vec3d num_dp_dba = (pre_ba.DeltaP() - pre.DeltaP()) / kEps;
    EXPECT_LT((num_dv_dba - pre.DvDba().col(axis)).norm(), 1e-4);
    EXPECT_LT((num_dp_dba - pre.DpDba().col(axis)).norm(), 1e-4);
  }

  // Verify residual Jacobians (9x15) wrt state_i and state_j via finite differences.
  const SE3d t_i(SO3d::exp(Vec3d(0.1, -0.2, 0.3)), Vec3d(1.0, -0.5, 0.2));
  const Vec3d v_i(0.5, -0.2, 0.1);
  SE3d t_j;
  Vec3d v_j;
  const Vec3d g_w(0.0, 0.0, -kGravityMagnitude);
  pre.PredictState(t_i, v_i, lin_bias, g_w, &t_j, &v_j);
  // Perturb state_j slightly so residual is non-zero.
  t_j.translation() += Vec3d(0.02, -0.01, 0.015);
  t_j.so3() = t_j.so3() * SO3d::exp(Vec3d(0.01, -0.02, 0.015));
  v_j += Vec3d(-0.03, 0.02, -0.01);

  Eigen::Matrix<double, 9, 15> j_i;
  Eigen::Matrix<double, 9, 15> j_j;
  const auto r0 = pre.EvaluateResidual(t_i, v_i, lin_bias, t_j, v_j, g_w, &j_i, &j_j);

  for (int k = 0; k < 15; ++k) {
    SE3d ti_p = t_i;
    Vec3d vi_p = v_i;
    ImuBias bi_p = lin_bias;
    if (k < 3)
      ti_p.translation()(k) += kEps;
    else if (k < 6) {
      Vec3d d = Vec3d::Zero();
      d(k - 3) = kEps;
      ti_p.so3() = ti_p.so3() * SO3d::exp(d);
    } else if (k < 9)
      vi_p(k - 6) += kEps;
    else if (k < 12)
      bi_p.gyro(k - 9) += kEps;
    else
      bi_p.accel(k - 12) += kEps;
    const auto rp = pre.EvaluateResidual(ti_p, vi_p, bi_p, t_j, v_j, g_w);
    EXPECT_LT(((rp - r0) / kEps - j_i.col(k)).norm(), 1e-4) << "j_i col=" << k;

    SE3d tj_p = t_j;
    Vec3d vj_p = v_j;
    if (k < 3)
      tj_p.translation()(k) += kEps;
    else if (k < 6) {
      Vec3d d = Vec3d::Zero();
      d(k - 3) = kEps;
      tj_p.so3() = tj_p.so3() * SO3d::exp(d);
    } else if (k < 9)
      vj_p(k - 6) += kEps;
    const auto rpj = pre.EvaluateResidual(t_i, v_i, lin_bias, tj_p, vj_p, g_w);
    EXPECT_LT(((rpj - r0) / kEps - j_j.col(k)).norm(), 1e-4) << "j_j col=" << k;
  }
}

TEST(PreintegratorTest, ShockAndSaturationInflateCovarianceAndFlagShock) {
  ImuNoiseConfig noise;
  ImuBias bias;
  ImuPreintegrator calm(noise, bias);
  ImuPreintegrator shocked(noise, bias);

  constexpr double kDt = 0.005;
  for (int i = 0; i < 10; ++i) {
    calm.Integrate(Vec3d(0.1, -0.05, 0.02), Vec3d(0.0, 0.0, kGravityMagnitude),
                   Vec3d(0.1, -0.05, 0.02), Vec3d(0.0, 0.0, kGravityMagnitude), kDt);
    // Simulate a sharp 8g impact + parasitic gyro spike on step 5.
    const Vec3d a0(0.0, 0.0, kGravityMagnitude);
    const Vec3d a1 = (i == 5) ? Vec3d(55.0, -55.0, kGravityMagnitude) : a0;
    const Vec3d w1 = (i == 5) ? Vec3d(2.0, -1.5, 0.5) : Vec3d(0.1, -0.05, 0.02);
    shocked.Integrate(Vec3d(0.1, -0.05, 0.02), a0, w1, a1, kDt);
  }

  EXPECT_FALSE(calm.HasShock());
  EXPECT_FALSE(calm.HasSaturation());
  EXPECT_TRUE(shocked.HasShock());
  EXPECT_TRUE(shocked.HasSaturation());
  EXPECT_GT(shocked.JerkRms(), 1000.0);
  const double shocked_vel_var = shocked.Covariance().block<3, 3>(3, 3).trace();
  const double calm_vel_var = calm.Covariance().block<3, 3>(3, 3).trace();
  EXPECT_GT(shocked_vel_var, 20.0 * calm_vel_var);
  EXPECT_TRUE(shocked.SqrtInformation().allFinite());
}

}  // namespace
}  // namespace r680_vio
