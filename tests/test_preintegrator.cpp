#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <deque>

#include "r680_vio/imu/conditioner.hpp"
#include "r680_vio/imu/keyframe_velocity.hpp"
#include "r680_vio/imu/preintegrator.hpp"

namespace r680_vio {
namespace {

TEST(KeyframeVelocityTest, RevisesThePreviousStampOnlyForAValidInterval) {
  VioEstimate output;
  output.timestamp_ns = 150'000'000;
  output.segment_id = 3;
  output.is_keyframe = true;
  output.valid_output = true;
  EXPECT_FALSE(RevisedKeyframeVelocity(output));
  output.t_w_b = SE3d(SO3d::exp(Vec3d(0., 0., M_PI)), Vec3d::Zero());
  output.velocity_w = Vec3d(4., 3., 1.);
  output.keyframe_motion = KeyframeMotion{
      100'000'000, SE3d(SO3d::exp(Vec3d(0., 0., M_PI / 2.)), Vec3d::Zero()), Vec3d::UnitX()};
  const auto previous = RevisedKeyframeVelocity(output);
  ASSERT_TRUE(previous);
  EXPECT_EQ(previous->timestamp_ns, 100'000'000);
  EXPECT_EQ(previous->segment_id, 3u);
  EXPECT_LT((previous->velocity_w - Vec3d(4., 2., 1.)).norm(), 1e-12);
  output.valid_output = false;
  EXPECT_FALSE(RevisedKeyframeVelocity(output));
  output.valid_output = true;
  output.keyframe_motion->previous_ns = output.timestamp_ns;
  EXPECT_FALSE(RevisedKeyframeVelocity(output));
}

TEST(ImuPreintegratorTest, InterpolatesOnlyBracketedExposureBoundaries) {
  std::deque<ImuSample> samples;
  // Linear acceleration in x, constant angular rate about x.
  for (int ms : {0, 5, 10, 15}) {
    samples.push_back({ms * 1'000'000LL, Vec3d(.5, 0., 0.), Vec3d(.1 * ms, 0., 0.)});
  }
  auto clipped = ImuPreintegrator::Slice(samples, 2'000'000, 14'000'000, .02);
  ASSERT_EQ(clipped.size(), 4u);
  EXPECT_EQ(clipped.front().timestamp_ns, 2'000'000);
  EXPECT_EQ(clipped.back().timestamp_ns, 14'000'000);
  EXPECT_EQ(MeasuredImu(clipped).size(), 2u);
  ImuPreintegrator pre({}, {});
  for (size_t i = 1; i < clipped.size(); ++i) {
    const auto& a = clipped[i - 1];
    const auto& b = clipped[i];
    pre.Integrate(a.gyro_radps, a.accel_mps2, b.gyro_radps, b.accel_mps2,
                  NsToSec(b.timestamp_ns - a.timestamp_ns));
  }
  EXPECT_NEAR(pre.DeltaV().x(), .0096, 1e-12);
  EXPECT_NEAR(pre.DeltaR().log().x(), .006, 1e-12);
  samples.pop_back();
  clipped = ImuPreintegrator::Slice(samples, 2'000'000, 14'000'000, .02);
  EXPECT_EQ(clipped.back().timestamp_ns, 10'000'000);
  samples.push_back({90'000'000, Vec3d::Zero(), Vec3d::Zero()});
  clipped = ImuPreintegrator::Slice(samples, 5'000'000, 80'000'000, .02);
  EXPECT_EQ(clipped.size(), 2u);
  EXPECT_EQ(MeasuredImu(clipped).size(), 2u);
  EXPECT_TRUE(ImuPreintegrator::Slice(samples, 20'000'000, 70'000'000, .02).empty());
}

TEST(ImuPreintegratorTest, CovarianceMatchesPerturbedMotion) {
  ImuNoiseConfig cfg;
  cfg.midpoint_covariance = true;
  cfg.gyro_noise_density = 0.01;
  cfg.accel_noise_density = 0.002;
  // Three independent, piecewise constant rate errors, each affecting both
  // endpoints of its interval. Keep jerk below the adaptive variance gate.
  const double dt[] = {.01, .02, .015};
  const auto integrate = [&](int step, const Vec3d& dw, const Vec3d& da) {
    ImuPreintegrator pre(cfg, {});
    for (int i = 0; i < 3; ++i) {
      Vec3d w(.6, -.5, .3 * i), a(1., .1 * i, 9.);
      if (step == i) {
        w += dw;
        a += da;
      }
      pre.Integrate(w, a, w + Vec3d(.1, .2, -.1), a + Vec3d(.3, -.4, .25), dt[i]);
    }
    return pre;
  };
  const auto ref = integrate(-1, Vec3d::Zero(), Vec3d::Zero());
  Mat9d expected = Mat9d::Zero();
  for (int i = 0; i < 3; ++i) {
    for (int k = 0; k < 6; ++k) {
      auto error = [&](double eps) {
        Vec3d dw = Vec3d::Zero(), da = Vec3d::Zero();
        (k < 3 ? dw : da)[k % 3] = eps;
        const auto p = integrate(i, dw, da);
        Eigen::Matrix<double, 9, 1> e;
        e << (ref.DeltaR().inverse() * p.DeltaR()).log(), p.DeltaV() - ref.DeltaV(),
            p.DeltaP() - ref.DeltaP();
        return e;
      };
      const double sigma = k < 3 ? cfg.gyro_noise_density : cfg.accel_noise_density;
      const auto jac = ((error(1e-5) - error(-1e-5)) / 2e-5).eval();
      expected += sigma * sigma / dt[i] * jac * jac.transpose();
    }
  }
  const Mat9d scale = expected.diagonal().cwiseSqrt().cwiseInverse().asDiagonal();
  EXPECT_LT((scale * (ref.Covariance() - expected) * scale).norm(), 1e-6);
}

TEST(ImuPreintegratorTest, IntegratedFloorIsPositiveAndWhitensVelocityPositionJointly) {
  ImuNoiseConfig noise;
  noise.integrated_velocity_floor = true;
  for (const int count : {1, 10, 20, 80}) {
    ImuPreintegrator pre(noise, ImuBias{});
    const Vec3d w(.2, -.5, .1), a(.1, 1., 9.5);
    for (int i = 0; i < count; ++i)
      pre.Integrate(w, a, w, a, .005);
    const double t = pre.TotalDt();
    Mat9d expected = pre.Covariance();
    expected.block<3, 3>(0, 0).diagonal().array() += 1e-8;
    // Simpson integration is exact for the quadratic covariance integrand.
    for (double u : {0., .5, 1.}) {
      Eigen::Matrix<double, 9, 3> g = Eigen::Matrix<double, 9, 3>::Zero();
      g.block<3, 3>(3, 0).setIdentity();
      g.block<3, 3>(6, 0) = t * (1. - u) * Mat3d::Identity();
      expected += (u == .5 ? 4. : 1.) / 6. * 1e-6 * g * g.transpose();
    }
    const Mat9d wht = pre.SqrtInformation();
    EXPECT_LT((wht * expected * wht.transpose() - Mat9d::Identity()).norm(), 1e-10);
  }
  ImuPreintegrator empty(noise, ImuBias{});
  EXPECT_TRUE(empty.SqrtInformation().allFinite());
}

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

TEST(ImuConditionerTest, OnlineVarianceTracksResidualVibrationAndRecovers) {
  ImuNoiseConfig cfg;
  cfg.adaptive_noise_gain = 1.;
  ImuConditioner filter(cfg);
  auto step = [&](int i, double noise) {
    const double ramp = .002 * i;
    return filter.Process({i * 5000000LL, {ramp, noise, 0}, {0, ramp, 9.81 + 20. * noise}});
  };
  for (int i = 0; i < 100; ++i) {
    auto out = step(i, 0.);
    EXPECT_EQ(out.noise.gyro, 1.);
    EXPECT_EQ(out.noise.accel, 1.);
  }
  EXPECT_EQ(filter.Stats().vibration_samples, 0u);
  for (int i = 100; i < 300; ++i) {
    const double vibration = .25 * std::sin(i * 2 * M_PI * .38);
    auto out = step(i, vibration);
    EXPECT_DOUBLE_EQ(out.gyro_radps.y(), vibration);
    EXPECT_LE(out.noise.gyro, 4.);
    EXPECT_LE(out.noise.accel, 100.);
    if (i > 160) {
      EXPECT_GT(out.noise.gyro, 1.);
      EXPECT_GT(out.noise.accel, 1.);
    }
  }
  EXPECT_GT(filter.Stats().vibration_samples, 120u);
  for (int i = 300; i < 600; ++i)
    step(i, 0.);
  EXPECT_EQ(step(600, 0.).noise.gyro, 1.);
  for (int i = 601; i < 700; ++i)
    step(i, i % 2 ? .2 : -.2);
  EXPECT_EQ(step(720, 0.).noise.accel, 1.);
  EXPECT_EQ(filter.Stats().timing_resets, 1u);
  filter.Reset();
  EXPECT_EQ(filter.Stats().noise_updates, 0u);
  cfg.adaptive_noise_gain = -1.;
  EXPECT_THROW((void)ImuConditioner(cfg), std::invalid_argument);
}

TEST(ImuPreintegratorTest, AdaptiveNoiseChangesInformationButNotTheMean) {
  ImuNoiseConfig cfg;
  cfg.adaptive_noise_gain = 1.;
  ImuPreintegrator quiet(cfg, {}), noisy(cfg, {});
  const Vec3d gyro(.1, .2, .3), accel(.2, .1, 9.81);
  for (int i = 0; i < 20; ++i) {
    quiet.Integrate(gyro, accel, gyro, accel, .005);
    noisy.Integrate(gyro, accel, gyro, accel, .005, {3., 20.});
  }
  EXPECT_EQ(quiet.DeltaP(), noisy.DeltaP());
  EXPECT_EQ(quiet.DeltaV(), noisy.DeltaV());
  EXPECT_TRUE(quiet.DeltaR().matrix().isApprox(noisy.DeltaR().matrix()));
  EXPECT_GT(noisy.Covariance()(0, 0), 2.9 * quiet.Covariance()(0, 0));
  EXPECT_GT(noisy.Covariance()(3, 3), 10. * quiet.Covariance()(3, 3));
  EXPECT_LT(noisy.SqrtInformation().norm(), quiet.SqrtInformation().norm());
}

TEST(ImuConditionerTest, DefaultsAreTransparentAndBadRatesAreRejectedWhenEnabled) {
  ImuNoiseConfig cfg;
  ImuConditioner passthrough(cfg);
  for (int i = 0; i < 200; ++i) {
    ImuSample input{i * 5000000LL, {i % 2 ? 8. : -8., 0., 0.}, {0., 0., i % 2 ? 50. : -50.}};
    const auto output = passthrough.Process(input);
    EXPECT_EQ(output.timestamp_ns, input.timestamp_ns);
    EXPECT_EQ(output.gyro_radps, input.gyro_radps);
    EXPECT_EQ(output.accel_mps2, input.accel_mps2);
  }
  cfg.nominal_rate_hz = 0.;
  cfg.adaptive_notch = true;
  EXPECT_THROW((void)ImuConditioner(cfg), std::invalid_argument);
}

TEST(ImuConditionerTest, RejectsTransientOnAffectedAxesAndReacquiresSustainedStep) {
  ImuNoiseConfig cfg;
  cfg.reject_impulses = true;
  ImuConditioner filter(cfg);
  auto apply = [&](int i, double rate, double accel) {
    return filter.Process({i * 5000000LL, {rate, .02 * i, 0}, {0, accel, 9.81}});
  };
  apply(0, 0, 0);
  for (int i = 1; i <= 2; ++i) {
    const auto clean = apply(i, 8, -45);
    EXPECT_DOUBLE_EQ(clean.gyro_radps.x(), 0.);
    EXPECT_DOUBLE_EQ(clean.gyro_radps.y(), .02 * i);
    EXPECT_DOUBLE_EQ(clean.accel_mps2.y(), 0.);
  }
  EXPECT_DOUBLE_EQ(apply(3, 0, 0).gyro_radps.x(), 0.);
  EXPECT_EQ(filter.Stats().gyro_repairs, 2u);
  EXPECT_EQ(filter.Stats().accel_repairs, 2u);
  apply(4, 4, 0);
  apply(5, 4, 0);
  EXPECT_DOUBLE_EQ(apply(6, 4, 0).gyro_radps.x(), 4.);
  EXPECT_DOUBLE_EQ(apply(12, 0, 0).gyro_radps.x(), 0.);
  EXPECT_EQ(filter.Stats().timing_resets, 1u);
  filter.Reset();
  EXPECT_EQ(filter.Stats().gyro_repairs, 0u);
  EXPECT_DOUBLE_EQ(apply(0, 3, 0).gyro_radps.x(), 3.);
}

TEST(ImuConditionerTest, SuppressesHighFrequencyLinesButPreservesManeuversAndGravity) {
  ImuNoiseConfig cfg;
  cfg.reject_impulses = cfg.adaptive_notch = true;
  ImuConditioner filter(cfg);
  double high = 0., low = 0., high_accel = 0.;
  for (int i = 0; i < 1000; ++i) {
    const double t = i * .005;
    const double motion = 3. * std::sin(2 * M_PI * 3 * t);
    auto clean = filter.Process({i * 5000000LL,
                                 {.5 + .17 * std::sin(2 * M_PI * 69 * t), motion, 0},
                                 {0, 0, 9.81 + 3.5 * std::cos(2 * M_PI * 85 * t)}});
    if (i >= 300) {
      high += std::pow(clean.gyro_radps.x() - .5, 2);
      high_accel += std::pow(clean.accel_mps2.z() - 9.81, 2);
      low += std::pow(clean.gyro_radps.y() - motion, 2);
    }
  }
  EXPECT_LT(std::sqrt(high / 700), .04);
  EXPECT_LT(std::sqrt(high_accel / 700), .65);
  EXPECT_LT(low, 1e-10);
  EXPECT_EQ(filter.Stats().gyro_repairs, 0u);
  EXPECT_GT(filter.Stats().notch_samples, 800u);
}

}  // namespace
}  // namespace r680_vio
