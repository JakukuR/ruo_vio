#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include <array>
#include <cmath>
#include <numbers>
#include <random>

#include "r680_vio/backend/initializer.hpp"
#include "r680_vio/backend/revision_weights.hpp"
#include "r680_vio/backend/safety_guard.hpp"
#include "r680_vio/backend/sliding_window.hpp"
#include "r680_vio/backend/static_prior.hpp"
#include "r680_vio/common/camera_model.hpp"
#include "r680_vio/common/config.hpp"
#include "r680_vio/common/patch_noise.hpp"
#include "r680_vio/vio_system.hpp"

namespace r680_vio {
namespace {

// Non-flat 6DoF analytic trajectory (climbing ramp + gentle pitch/roll + yaw turn).
void EvalGroundTruth(double t, SE3d* t_w_b, Vec3d* vel_w, Vec3d* gyro_b, Vec3d* accel_b) {
  const double x = 0.6 * t;
  const double y = 0.25 * std::sin(0.7 * t);
  const double z = 0.15 * t + 0.05 * std::sin(0.5 * t);  // Non-flat climbing slope!
  const Vec3d p(x, y, z);

  const double vx = 0.6;
  const double vy = 0.25 * 0.7 * std::cos(0.7 * t);
  const double vz = 0.15 + 0.05 * 0.5 * std::cos(0.5 * t);
  const Vec3d v(vx, vy, vz);

  const double ax = 0.0;
  const double ay = -0.25 * 0.49 * std::sin(0.7 * t);
  const double az = -0.05 * 0.25 * std::sin(0.5 * t);
  const Vec3d a_w(ax, ay, az);

  // Smooth non-flat attitude: roll, pitch, yaw.
  const double roll = 0.06 * std::sin(0.8 * t);
  const double pitch = -0.10 + 0.04 * std::cos(0.6 * t);
  const double yaw = 0.20 * std::sin(0.5 * t);
  const SO3d r = SO3d::rotZ(yaw) * SO3d::rotY(pitch) * SO3d::rotX(roll);

  // Numerical angular velocity in body frame from tiny dt.
  constexpr double kDt = 1e-5;
  const double r2 = 0.06 * std::sin(0.8 * (t + kDt));
  const double p2 = -0.10 + 0.04 * std::cos(0.6 * (t + kDt));
  const double y2 = 0.20 * std::sin(0.5 * (t + kDt));
  const SO3d r_next = SO3d::rotZ(y2) * SO3d::rotY(p2) * SO3d::rotX(r2);
  const Vec3d w_b = (r.inverse() * r_next).log() / kDt;

  const Vec3d g_w(0.0, 0.0, -kGravityMagnitude);
  const Vec3d f_b = r.inverse() * (a_w - g_w);

  *t_w_b = SE3d(r, p);
  *vel_w = v;
  *gyro_b = w_b;
  *accel_b = f_b;
}

void CheckNonFlatConvergence(bool enable_lm, bool hosted = false, bool fej = false, bool td = false,
                             double injected_delay = 0.0, bool check_yaw_gauge = false,
                             bool corrupt_stereo = false, BackendConfig be_cfg = {},
                             bool correlated_noise = false) {
  StereoRigConfig rig;
  rig.left.model = CameraModelType::kDoubleSphere;
  rig.left.width = 640;
  rig.left.height = 400;
  rig.left.fx = 280.0;
  rig.left.fy = 280.0;
  rig.left.cx = 320.0;
  rig.left.cy = 200.0;
  rig.left.distortion = {-0.15, 0.55};
  rig.right = rig.left;

  // Optical Z forward (+X body), optical X right (-Y body), optical Y down (-Z body).
  Mat3d r_bc;
  r_bc << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  rig.t_b_c0 = SE3d(SO3d(r_bc), Vec3d(0.0, 0.04, 0.0));
  rig.t_b_c1 = SE3d(SO3d(r_bc), Vec3d(0.0, -0.04, 0.0));  // 80 mm OV9281 baseline

  be_cfg.enable_lm = enable_lm;
  if (corrupt_stereo)
    be_cfg.cauchy_scale_px = 2.;
  be_cfg.inverse_depth = hosted;
  be_cfg.fej = fej;
  be_cfg.estimate_td = td;
  be_cfg.use_imu = true;
  be_cfg.window_size = 6;
  be_cfg.max_gn_iterations = 5;
  be_cfg.min_parallax_px = 4.0;
  be_cfg.enable_zupt = false;
  ImuNoiseConfig imu_cfg;

  const auto cam_l = CameraModel::Create(rig.left);
  const auto cam_r = CameraModel::Create(rig.right);

  // Generate 3D landmarks distributed around the non-flat corridor.
  std::mt19937 rng(2026);
  std::uniform_real_distribution<double> dx(1.5, 8.0);
  std::uniform_real_distribution<double> dy(-3.0, 3.0);
  std::uniform_real_distribution<double> dz(-1.2, 2.2);
  std::normal_distribution<double> px_noise(0.0, 0.3);
  std::vector<Vec3d> world_pts;
  world_pts.reserve(180);
  for (int i = 0; i < 180; ++i) {
    world_pts.emplace_back(dx(rng), dy(rng), dz(rng));
  }

  const ImuBias true_bias{Vec3d(0.008, -0.006, 0.004), Vec3d(0.03, -0.02, 0.04)};

  auto observe_frame = [&](double t, TimestampNs ts_ns) {
    SE3d t_wb;
    Vec3d v_w, g_b, a_b;
    EvalGroundTruth(t, &t_wb, &v_w, &g_b, &a_b);
    const SE3d t_wc0 = t_wb * rig.t_b_c0;
    const SE3d t_wc1 = t_wb * rig.t_b_c1;

    OpticalFlowResult flow;
    flow.timestamp_ns = ts_ns;
    for (size_t i = 0; i < world_pts.size(); ++i) {
      const Vec3d pc0 = t_wc0.inverse() * world_pts[i];
      const Vec3d pc1 = t_wc1.inverse() * world_pts[i];
      Vec2d uv0, uv1;
      if (!cam_l->Project(pc0, &uv0) || !cam_l->InBounds(uv0, 10.0))
        continue;
      TrackedFeature f;
      f.id = static_cast<FeatureId>(i + 1);
      f.uv_left = uv0 + Vec2d(px_noise(rng), px_noise(rng));
      if (cam_r->Project(pc1, &uv1) && cam_r->InBounds(uv1, 10.0)) {
        f.uv_right = uv1 + Vec2d(px_noise(rng), px_noise(rng));
        // Intermittent biased disparity on one eye, including some overconfident outliers.
        if (corrupt_stereo && t > .3 && (i + int(std::lround(t * 10))) % 6 == 0) {
          f.uv_right.x() += 4.;
          f.stereo_sigma_scale = i % 3 ? 2. : 1.;
        }
        f.has_right = true;
        ++flow.num_stereo_matches;
      }
      if (correlated_noise) {
        f.left_cov_px2 = Vec3d(.25, -.5, 1.);
        f.right_cov_px2 = Vec3d(1., .5, .25);
        f.uv_left += Vec2d(.5, -1.) * (px_noise(rng) / .3);
        f.uv_right += Vec2d(1., .5) * (px_noise(rng) / .3);
      }
      if (injected_delay != 0.0) {
        const double phase = t * 9.0 + i;
        f.velocity_left = Vec2d(120.0 * std::sin(phase), 90.0 * std::cos(phase));
        f.velocity_right = f.velocity_left;
        f.uv_left -= injected_delay * f.velocity_left;
        f.uv_right -= injected_delay * f.velocity_right;
      }
      flow.features.push_back(f);
    }
    return flow;
  };

  SlidingWindowSmoother smoother(be_cfg, rig, imu_cfg);

  SE3d gt0;
  Vec3d v0, g0, a0;
  EvalGroundTruth(0.0, &gt0, &v0, &g0, &a0);
  const auto flow0 = observe_frame(0.0, 0);
  ASSERT_GT(flow0.num_stereo_matches, 40);
  smoother.Initialize(0, gt0.so3(), true_bias, flow0);
  const SO3d world_yaw = SO3d::rotZ(0.7);
  std::optional<SlidingWindowSmoother> rotated;
  if (check_yaw_gauge) {
    rotated.emplace(be_cfg, rig, imu_cfg);
    rotated->Initialize(0, world_yaw * gt0.so3(), true_bias, flow0);
  }

  // Run 25 stereo frames at 10 Hz (2.5 seconds -> 1.5 m forward + 0.375 m vertical climb)
  // with 200 Hz IMU samples, exercising window sliding & QR marginalization!
  StageTrace trace;
  trace.probe_factors = be_cfg.coupled_static_prior;
  int probe_count = 0;
  int retries = 0;
  int conditional_rows = 0;
  double max_shift = 0.;
  double max_pos_err = 0.0;
  double max_rot_err_deg = 0.0;
  constexpr double kFrameDt = 0.1;
  constexpr double kImuDt = 0.005;

  for (int k = 1; k <= 25; ++k) {
    const double t_prev = (k - 1) * kFrameDt;
    const double t_curr = k * kFrameDt;
    std::vector<ImuSample> imus;
    for (int j = 0; j <= 20; ++j) {
      const double tj = t_prev + j * kImuDt;
      SE3d gt_j;
      Vec3d vj, gj, aj;
      EvalGroundTruth(tj, &gt_j, &vj, &gj, &aj);
      ImuSample s;
      s.timestamp_ns = static_cast<TimestampNs>(std::llround(tj * kSecToNs));
      s.gyro_radps = gj + true_bias.gyro;
      s.accel_mps2 = aj + true_bias.accel;
      imus.push_back(s);
    }

    const TimestampNs ts_curr = static_cast<TimestampNs>(std::llround(t_curr * kSecToNs));
    const auto flow = observe_frame(t_curr, ts_curr);
    const auto est = smoother.Update(
        flow, imus, std::nullopt, std::nullopt, false, {},
        (be_cfg.conditional_marginalization || trace.probe_factors || be_cfg.max_lm_trials)
            ? &trace
            : nullptr);
    if (be_cfg.max_lm_trials) {
      EXPECT_GT(trace.attempts, 0);
      EXPECT_LE(trace.attempts, be_cfg.max_lm_trials);
    }
    if (be_cfg.coupled_static_prior && est.is_keyframe && !est.is_stationary) {
      for (std::string_view name : {"latest_left", "history_left", "left_only", "live_depth",
                                    "free_ray", "no_velocity_prior", "center_prior"}) {
        const auto item = std::find_if(trace.trials.begin(), trace.trials.end(),
                                       [&](const auto& sample) { return name == sample.name; });
        ASSERT_NE(item, trace.trials.end()) << name;
        EXPECT_TRUE(item->velocity.allFinite());
        EXPECT_TRUE(item->anchor_velocity.allFinite());
      }
      const auto& trial = trace.trials.front();
      EXPECT_STREQ(trial.name, "control");
      EXPECT_LT((trial.current.inverse() * trace.solved).log().norm(), 1e-9);
      EXPECT_LT((trial.velocity - est.velocity_w).norm(), 1e-9);
      EXPECT_EQ(trial.accepted, trace.accepted);
      ASSERT_TRUE(est.keyframe_motion.has_value());
      const auto& motion = *est.keyframe_motion;
      EXPECT_EQ(motion.previous_ns, trace.anchor_ns);
      EXPECT_LT((trial.current.inverse() * trial.anchor * motion.t_previous_current).log().norm(),
                1e-9);
      EXPECT_LT((trial.anchor.so3() * motion.delta_velocity_previous + trial.anchor_velocity -
                 trial.velocity)
                    .norm(),
                1e-9);
      EXPECT_LE(trace.reused_linearizations, trace.attempts - trace.accepted);
      retries += trace.reused_linearizations;
      ++probe_count;
    }
    if (be_cfg.conditional_marginalization) {
      EXPECT_EQ(trace.matches.size(), flow.features.size());
      EXPECT_LE(trace.history.size(), static_cast<size_t>(be_cfg.window_size));
      EXPECT_LE(trace.conditional_rows, 4 * trace.retained_tracks);
      conditional_rows += trace.conditional_rows;
    }
    ASSERT_TRUE(est.valid_output);
    const Vec3d shift = smoother.ConsumeLastGaugeShift();
    if (be_cfg.height_revision_gain || be_cfg.scale_revision_gain) {
      max_shift = std::max(max_shift, shift.norm());
      EXPECT_LE(shift.norm(), .003001);
      if (!be_cfg.scale_revision_gain) {
        EXPECT_LT(shift.head<2>().norm(), 1e-7);
      }
      if (!be_cfg.height_revision_gain) {
        EXPECT_LT(std::abs(shift.z()), 1e-7);
      }
    }
    if (rotated) {
      const auto other = rotated->Update(flow, imus, std::nullopt);
      ASSERT_TRUE(other.valid_output);
      const SafetyGuardConfig guard;
      std::string reason;
      ASSERT_TRUE(SafetyGuard::IsValidCovariance(est.pose_covariance, guard.min_cov_diag,
                                                 guard.max_cov_asymmetry, &reason))
          << reason;
      ASSERT_TRUE(SafetyGuard::IsValidCovariance(other.pose_covariance, guard.min_cov_diag,
                                                 guard.max_cov_asymmetry, &reason))
          << reason;
      EXPECT_LT((other.t_w_b.translation() - world_yaw * est.t_w_b.translation()).norm(), 1e-4);
      EXPECT_LT(((world_yaw * est.t_w_b.so3()).inverse() * other.t_w_b.so3()).log().norm(), 1e-4);
    }
    if (td && k == 25) {
      EXPECT_NEAR(est.td_correction_s, injected_delay, 0.003);
    }

    SE3d gt_curr;
    Vec3d v_gt, g_gt, a_gt;
    EvalGroundTruth(t_curr, &gt_curr, &v_gt, &g_gt, &a_gt);

    const double pos_err = (est.t_w_b.translation() - gt_curr.translation()).norm();
    const double rot_err_deg =
        (gt_curr.so3().inverse() * est.t_w_b.so3()).log().norm() * 180.0 / std::numbers::pi;
    max_pos_err = std::max(max_pos_err, pos_err);
    max_rot_err_deg = std::max(max_rot_err_deg, rot_err_deg);
  }

  if (be_cfg.height_revision_gain || be_cfg.scale_revision_gain) {
    EXPECT_GT(max_shift, 1e-6);
  }
  if (be_cfg.coupled_static_prior) {
    EXPECT_GT(probe_count, 0);
    EXPECT_GT(retries, 0);
  }
  if (be_cfg.conditional_marginalization) {
    EXPECT_GT(conditional_rows, 0);
  }
  EXPECT_LT(max_pos_err, 0.06) << "Max 3D position error over 2.5s non-flat trajectory: "
                               << max_pos_err << " m";
  EXPECT_LT(max_rot_err_deg, 1.5) << "Max attitude error: " << max_rot_err_deg << " deg";
}

TEST(VioPipelineTest, StationaryGravityAlignmentWorksNearAHalfTurn) {
  for (const Vec3d& force : {Vec3d(0, 0, -1), Vec3d(1e-8, -2e-8, -1), Vec3d(0.2, 0.9, 0.3)}) {
    VioInitializer initializer({});
    ImuSample imu;
    imu.accel_mps2 = force.normalized() * kGravityMagnitude;
    for (int i = 0; i <= 100; ++i) {
      imu.timestamp_ns = i * 5'000'000LL;
      initializer.AddImuSample(imu);
    }
    const auto result = initializer.TryInitialize();
    ASSERT_TRUE(result.initialized);
    EXPECT_LT((result.r_w_b_init * imu.accel_mps2 + result.gravity_w).norm(), 1e-10);
  }
}

TEST(VioPipelineTest, NonFlatSixDofStereoInertialConvergence) {
  CheckNonFlatConvergence(false);
}

TEST(VioPipelineTest, TrustRegionNonFlatSixDofConvergence) {
  CheckNonFlatConvergence(true);
}

TEST(VioPipelineTest, HostedWindowConvergence) {
  CheckNonFlatConvergence(true, true);
}

TEST(VioPipelineTest, RobustWindowHandlesIntermittentRightCameraOutliers) {
  for (bool hosted : {false, true})
    CheckNonFlatConvergence(true, hosted, hosted, false, 0., true, true);
}

TEST(VioPipelineTest, DepthWeightingAndRehostingPreserveGaugeThroughStereoOutliers) {
  BackendConfig cfg;
  cfg.min_rehost_keyframes = 3;
  cfg.depth_uncertainty_gain = 1.;
  CheckNonFlatConvergence(true, true, true, false, 0., true, true, cfg);
}

TEST(VioPipelineTest, GravityAlignedRevisionsRespectYawAndClimbingMotion) {
  BackendConfig cfg;
  cfg.gravity_alignment_sigma_mps2 = .05;
  cfg.height_revision_gain = 1.;
  CheckNonFlatConvergence(true, true, true, false, 0., true, false, cfg);
  cfg.height_revision_gain = 0.;
  cfg.scale_revision_gain = 1.;
  CheckNonFlatConvergence(true, true, true, false, 0., true, false, cfg);
  cfg.height_revision_gain = 1.;
  cfg.gravity_alignment_sigma_mps2 = 0.;
  CheckNonFlatConvergence(true, true, true, false, 0., true, true, cfg);
}

TEST(VioPipelineTest, WeakDepthGuardOnlyDampsLongitudinalRevision) {
  const Vec3d track(.5, 0., 0.);
  const Vec3d correction(.002, -.001, 0.);
  const auto guarded = [&](double rotation, double snr) {
    return detail::GuardLongitudinalRevision(correction, track, rotation, .2, snr);
  };
  EXPECT_TRUE(guarded(.2, 6.).isApprox(Vec3d(0., -.001, 0.)));
  EXPECT_TRUE(guarded(.05, 8.).isApprox(Vec3d(.0015, -.001, 0.)));
  EXPECT_TRUE(guarded(.2, 10.).isApprox(correction));
  EXPECT_TRUE(guarded(0., 1.).isApprox(correction));
  EXPECT_TRUE(detail::GuardLongitudinalRevision(correction, Vec3d::Zero(), .2, .2, 6.)
                  .isApprox(correction));
  const SO3d yaw = SO3d::rotZ(1.3);
  EXPECT_TRUE(detail::GuardLongitudinalRevision(yaw * correction, yaw * track, .05, .2, 8.)
                  .isApprox(yaw * guarded(.05, 8.)));
}

TEST(VioPipelineTest, RotationWithoutVelocityChangeRetainsStereoCorrection) {
  EXPECT_DOUBLE_EQ(detail::TranslationExcitationWeight(0., .2, .4), 0.);
  EXPECT_DOUBLE_EQ(detail::TranslationExcitationWeight(.5, .2, .4), .25);
  EXPECT_DOUBLE_EQ(detail::TranslationExcitationWeight(1., .2, .4), 1.);
  EXPECT_DOUBLE_EQ(detail::TranslationExcitationWeight(1., .2, 0.), 1.);
  EXPECT_DOUBLE_EQ(detail::TranslationExcitationWeight(0., .2, 0.), 0.);
}

TEST(VioPipelineTest, HeightExcitationRejectsYawAndWeakMotion) {
  const Vec3d up = Vec3d::UnitZ();
  const Vec3d side = Vec3d::UnitX();
  const auto weight = [&](double tilt, double dv, double seconds) {
    return detail::HeightExcitationWeight(up, up + side * tilt, side + up * dv, seconds);
  };
  EXPECT_DOUBLE_EQ(weight(0., 0., 1.), 0.);
  EXPECT_DOUBLE_EQ(weight(.1, 0., 1.), .25);
  EXPECT_DOUBLE_EQ(weight(0., -.1, 1.), .25);
  EXPECT_DOUBLE_EQ(weight(.2, .1, 2.), .25);
  EXPECT_DOUBLE_EQ(weight(.4, .8, 1.), 1.);
  EXPECT_DOUBLE_EQ(weight(.4, .8, 0.), 0.);
  EXPECT_DOUBLE_EQ(detail::HeightExcitationWeight(side, side, .1 * side, 1.), .25);
}

TEST(VioPipelineTest, AdaptiveRevisionsPreserveYawGaugeDuringStereoOutliers) {
  BackendConfig cfg;
  cfg.guard_longitudinal_revision = cfg.weight_height_by_excitation = true;
  cfg.height_revision_gain = 1.5;
  cfg.scale_revision_gain = 1.;
  CheckNonFlatConvergence(true, true, true, false, 0., true, true, cfg);
}

StereoRigConfig RectifiedTestRig() {
  StereoRigConfig rig;
  rig.left.model = CameraModelType::kPinholeRadTan;
  rig.left.width = 640;
  rig.left.height = 480;
  rig.left.fx = rig.left.fy = 300;
  rig.left.cx = 320;
  rig.left.cy = 240;
  rig.left.distortion = {0., 0., 0., 0.};
  rig.right = rig.left;
  rig.t_b_c1 = SE3d(SO3d(), Vec3d(.1, 0., 0.));
  return rig;
}

TEST(VioPipelineTest, RejectInvalidMetricSettings) {
  const auto rig = RectifiedTestRig();
  BackendConfig cfg;
  cfg.gravity_alignment_sigma_mps2 = -.01;
  EXPECT_THROW(SlidingWindowSmoother(cfg, rig, {}), std::invalid_argument);
  cfg.gravity_alignment_sigma_mps2 = 0.;
  cfg.height_revision_gain = 1.01;
  EXPECT_THROW(SlidingWindowSmoother(cfg, rig, {}), std::invalid_argument);
  cfg.height_revision_gain = 0.;
  cfg.scale_revision_gain = -1.;
  EXPECT_THROW(SlidingWindowSmoother(cfg, rig, {}), std::invalid_argument);
  cfg.scale_revision_gain = 1.;
  cfg.weight_height_by_excitation = true;
  cfg.height_revision_gain = 2.01;
  EXPECT_THROW(SlidingWindowSmoother(cfg, rig, {}), std::invalid_argument);
  cfg.height_revision_gain = 2.;
  cfg.guard_longitudinal_revision = true;
  EXPECT_THROW(SlidingWindowSmoother(cfg, rig, {}), std::invalid_argument);
  cfg.fej = true;
  EXPECT_NO_THROW(SlidingWindowSmoother(cfg, rig, {}));
  cfg.pixel_noise_sigma = 0.;
  EXPECT_THROW(SlidingWindowSmoother(cfg, rig, {}), std::invalid_argument);
}

TEST(VioPipelineTest, WeakDisparityTrustsTheHostBearingMoreThanTheNoisyRightPixel) {
  const auto rig = RectifiedTestRig();
  const auto host_error = [&](double gain, double disparity) {
    BackendConfig cfg;
    cfg.inverse_depth = true;
    cfg.cauchy_scale_px = 3.;
    cfg.depth_uncertainty_gain = gain;
    SlidingWindowSmoother smoother(cfg, rig, {});
    OpticalFlowResult flow;
    TrackedFeature f;
    f.id = 1;
    f.uv_left = {320., 240.};
    f.uv_right = {320. - disparity, 240.5};
    f.has_right = true;
    flow.features.push_back(f);
    smoother.Initialize(0, SO3d(), {}, flow);
    const auto points = smoother.ActiveLandmarkSnapshots();
    EXPECT_EQ(points.size(), 1u);
    return points.at(0).mean_reproj_px;
  };
  EXPECT_LT(host_error(1., 2.), .90 * host_error(0., 2.));
  EXPECT_NEAR(host_error(1., 30.), host_error(0., 30.), .002);
}

TEST(VioPipelineTest, RetainDepthThroughRightCameraDropoutWhenOldestHostLeaves) {
  const auto rig = RectifiedTestRig();
  BackendConfig cfg;
  cfg.inverse_depth = cfg.fej = true;
  cfg.use_imu = cfg.enable_zupt = false;
  cfg.window_size = 3;
  cfg.min_rehost_keyframes = 3;
  cfg.depth_uncertainty_gain = 1.;
  cfg.min_parallax_px = 0.;
  SlidingWindowSmoother smoother(cfg, rig, {});
  OpticalFlowResult flow;
  for (int i = 0; i < 40; ++i) {
    TrackedFeature f;
    f.id = i + 1;
    f.has_right = true;
    f.uv_left = {200. + 35. * (i % 8), 140. + 40. * (i / 8)};
    f.uv_right = f.uv_left - Vec2d(2. + i % 5, 0.);
    flow.features.push_back(f);
  }
  flow.timestamp_ns = 1000000000LL;
  flow.num_stereo_matches = flow.features.size();
  smoother.Initialize(flow.timestamp_ns, SO3d(), {}, flow, Vec3d::Zero(), true);
  for (int i = 0; i < 3; ++i) {
    flow.timestamp_ns += 50000000;
    for (auto& f : flow.features) {
      ++f.age;
      // The last track has only one surviving stereo pair.
      f.has_right = i != 2 && !(i == 1 && f.id == 40);
    }
    flow.num_stereo_matches = i == 2 ? 0 : (i == 1 ? 39 : 40);
    const auto state = smoother.Update(flow, {}, std::nullopt);
    ASSERT_TRUE(state.valid_output);
    ASSERT_TRUE(state.is_keyframe);
  }
  const auto points = smoother.ActiveLandmarkSnapshots();
  ASSERT_EQ(points.size(), flow.features.size() - 1);
  for (const auto& lm : points) {
    EXPECT_NE(lm.id, 40);
    EXPECT_EQ(lm.kf_obs_count, 3);
    EXPECT_EQ(lm.host_kf_id, 2);
    EXPECT_NEAR(lm.p_w.z(), 30. / (2. + (lm.id - 1) % 5), 1e-5);
    EXPECT_LT(lm.mean_reproj_px, 1e-6);
  }
}

TEST(VioPipelineTest, RejectInvalidBackendGeometrySettings) {
  const auto rig = RectifiedTestRig();
  BackendConfig cfg;
  cfg.min_rehost_keyframes = 3;
  EXPECT_THROW(SlidingWindowSmoother(cfg, rig, {}), std::invalid_argument);
  cfg.inverse_depth = true;
  cfg.estimate_td = true;
  EXPECT_THROW(SlidingWindowSmoother(cfg, rig, {}), std::invalid_argument);
  cfg.estimate_td = false;
  cfg.min_rehost_keyframes = 2;
  EXPECT_THROW(SlidingWindowSmoother(cfg, rig, {}), std::invalid_argument);
  cfg.min_rehost_keyframes = 0;
  cfg.depth_uncertainty_gain = -1.;
  EXPECT_THROW(SlidingWindowSmoother(cfg, rig, {}), std::invalid_argument);
}

TEST(VioPipelineTest, PatchWhiteningPreservesCorrelationAndScalarFloor) {
  const Vec3d cov(2., -.8, .5);
  const Mat2d w = PatchWhitener(cov, 1.25);
  Mat2d obs{{2., -.8}, {-.8, .5}};
  obs.diagonal().array() += 1.25 * 1.25;
  EXPECT_TRUE((w * obs * w.transpose()).isApprox(Mat2d::Identity() * (1.25 * 1.25), 1.e-12));
  EXPECT_TRUE(PatchWhitener(Vec3d::Zero(), 1.).isIdentity());
  EXPECT_TRUE(PatchWhitener(Vec3d(1., 2., 1.), 1.).isIdentity());
}

TEST(VioPipelineTest, ApertureUncertaintyFollowsTheEdge) {
  Eigen::VectorXf horizontal(81), vertical(81), reference(81);
  for (int y = 0; y < 9; ++y)
    for (int x = 0; x < 9; ++x) {
      horizontal[y * 9 + x] = std::sin(y);
      vertical[y * 9 + x] = std::sin(x);
      reference[y * 9 + x] = std::sin(y + .25);
    }
  for (auto* p : {&horizontal, &vertical, &reference}) {
    p->array() -= p->mean();
    p->normalize();
  }
  const Vec3d h = PatchCovariance<9>(reference.data(), horizontal.data());
  const Vec3d v = PatchCovariance<9>(horizontal.data(), vertical.data());
  const Vec3d precise = PatchCovariance<9>(horizontal.data(), horizontal.data());
  EXPECT_GT(h.x(), h.z());
  EXPECT_GT(v.z(), v.x());
  EXPECT_GT(h.z(), precise.z());
  EXPECT_NEAR(h.y(), 0., 1.e-8);
  EXPECT_TRUE(precise.allFinite());
  EXPECT_LE(precise.x(), 81. / 12.);
}

TEST(VioPipelineTest, FreeBearingPreservesGaugeThroughMarginalizationAndStereoOutliers) {
  BackendConfig cfg;
  cfg.optimize_host_bearing = true;
  CheckNonFlatConvergence(true, true, true, false, 0., true, true, cfg);
  CheckNonFlatConvergence(true, true, true, false, 0., true, true, cfg, true);
  cfg.estimate_td = true;
  EXPECT_THROW((SlidingWindowSmoother(cfg, StereoRigConfig{}, ImuNoiseConfig{})),
               std::invalid_argument);
}

TEST(VioPipelineTest, HostedFejTrajectoryFollowsTheInitialYawGauge) {
  CheckNonFlatConvergence(true, true, true, false, 0.0, true);
}
TEST(VioPipelineTest, HostedFejAndTimeOffsetConvergence) {
  CheckNonFlatConvergence(true, true, true, true);
}

TEST(VioPipelineTest, RecoversSignedVisualTimingCorrection) {
  CheckNonFlatConvergence(true, true, true, true, 0.01);
  CheckNonFlatConvergence(true, true, true, true, -0.01);
}

// Project a static scene at the delayed exposure time. All pixel velocities are
// backwards differences, as in the tracker, and IMU samples use their own clock.
TEST(VioPipelineTest, EstimatesExposureDelayFromAcceleratingStereoMotion) {
  StereoRigConfig rig;
  rig.left.model = CameraModelType::kPinholeRadTan;
  rig.left.width = 640;
  rig.left.height = 480;
  rig.left.fx = rig.left.fy = 300;
  rig.left.cx = 320;
  rig.left.cy = 240;
  rig.right = rig.left;
  rig.t_b_c1.translation().x() = 0.12;
  const auto camera = CameraModel::Create(rig.left);
  BackendConfig backend;
  backend.fej = backend.estimate_td = true;
  backend.enable_zupt = false;
  backend.window_size = 6;
  backend.min_parallax_px = 4.0;
  const auto pose = [](double t) {
    return SE3d(SO3d::rotY(0.22 * (1 - std::cos(4 * t))) * SO3d::rotZ(0.15 * (1 - std::cos(3 * t))),
                Vec3d(0.12 * (1 - std::cos(2 * t)), 0, 0));
  };
  constexpr double period = 0.025;
  for (const auto [delay, held] :
       {std::pair{-0.010, false}, std::pair{0.010, false}, std::pair{0.010, true}}) {
    SCOPED_TRACE(delay);
    SCOPED_TRACE(held);
    backend.hold_td_at_nominal = held;
    SlidingWindowSmoother smoother(backend, rig, {});
    VioEstimate estimate;
    for (int k = 0; k <= 140; ++k) {
      const double t = k * period;
      OpticalFlowResult flow;
      flow.timestamp_ns = std::llround(t * kSecToNs);
      if (k > 0)
        flow.velocity_reference_ns = std::llround((t - period) * kSecToNs);
      const SE3d exposure = pose(t - delay), previous = pose(t - period - delay);
      for (int i = 0; i < 90; ++i) {
        const Vec3d point(((i % 10) - 4.5) * 0.24, ((i / 10) - 4) * 0.17, 3.0 + (i % 7) * 0.45);
        TrackedFeature feature;
        feature.id = i + 1;
        Vec2d last_left, last_right;
        const auto project = [&](const SE3d& body, const SE3d& extr, Vec2d* pixel) {
          return camera->Project((body * extr).inverse() * point, pixel) &&
                 camera->InBounds(*pixel, 5);
        };
        if (!project(exposure, rig.t_b_c0, &feature.uv_left) ||
            !project(exposure, rig.t_b_c1, &feature.uv_right) ||
            !project(previous, rig.t_b_c0, &last_left) ||
            !project(previous, rig.t_b_c1, &last_right))
          continue;
        feature.has_right = true;
        feature.velocity_left = (feature.uv_left - last_left) / period;
        feature.velocity_right = (feature.uv_right - last_right) / period;
        flow.features.push_back(feature);
        ++flow.num_stereo_matches;
      }
      if (!k) {
        smoother.Initialize(0, pose(0).so3(), {}, flow);
        continue;
      }
      std::vector<ImuSample> samples;
      for (int j = 0; j <= 5; ++j) {
        const double tj = (k - 1) * period + 0.005 * j;
        const SO3d rotation = pose(tj).so3();
        ImuSample sample;
        sample.timestamp_ns = std::llround(tj * kSecToNs);
        sample.gyro_radps = (rotation.inverse() * pose(tj + 1e-6).so3()).log() / 1e-6;
        sample.accel_mps2 =
            rotation.inverse() * Vec3d(0.48 * std::cos(2 * tj), 0, kGravityMagnitude);
        samples.push_back(sample);
      }
      estimate = smoother.Update(flow, samples, std::nullopt);
      ASSERT_TRUE(estimate.valid_output);
      if (held)
        EXPECT_DOUBLE_EQ(estimate.td_correction_s, 0.0);
    }
    if (!held)
      EXPECT_NEAR(estimate.td_correction_s, delay, 0.003);
  }
}

TEST(VioPipelineTest, ContinuingStereoTracksConstrainMotionAfterOldestFrameLeaves) {
  StereoRigConfig rig;
  rig.t_b_c1.translation().x() = 0.10;
  BackendConfig cfg;
  cfg.use_imu = false;
  cfg.inverse_depth = true;
  cfg.window_size = 3;
  SlidingWindowSmoother smoother(cfg, rig, {});
  const auto observe = [&](int frame) {
    OpticalFlowResult flow;
    flow.timestamp_ns = frame * 50'000'000LL;
    for (int i = 0; i < 40; ++i) {
      const double depth = 2.5 + 0.2 * (i % 5);
      TrackedFeature f;
      f.id = i + 1;
      f.age = frame + 1;
      f.has_right = true;
      f.uv_left = Vec2d(180 + 35 * (i % 8) - rig.left.fx * 0.01 * frame / depth,
                        110 + 32 * (i / 8));
      f.uv_right = f.uv_left - Vec2d(rig.right.fx * 0.10 / depth, 0);
      ++flow.num_stereo_matches;
      flow.features.push_back(f);
    }
    return flow;
  };
  smoother.Initialize(0, SO3d(), {}, observe(0));
  double start = 0;
  for (int frame = 1; frame <= 15; ++frame) {
    const auto est = smoother.Update(observe(frame), {}, std::nullopt);
    if (frame == 5)
      start = est.t_w_b.translation().x();
  }
  EXPECT_GT(smoother.LatestPose().translation().x() - start, 0.05);
}

TEST(VioPipelineTest, BoundedLmCountsRejectedStepsAndTracksNonFlatMotion) {
  BackendConfig cfg;
  cfg.max_lm_trials = 3;
  CheckNonFlatConvergence(true, true, true, false, 0., true, true, cfg);
}

TEST(VioPipelineTest, ConfirmedRestKeepsPositionButReleasesOnMotion) {
  StereoRigConfig rig;
  rig.t_b_c1.translation().x() = 0.1;
  BackendConfig cfg;
  cfg.enable_lm = cfg.inverse_depth = cfg.fej = true;
  cfg.enable_local_map_reproj = false;
  cfg.hold_confirmed_rest = true;
  cfg.window_size = 4;
  OpticalFlowResult flow;
  flow.median_flow_px = 0.;
  for (int i = 0; i < 40; ++i) {
    TrackedFeature f;
    f.id = i + 1;
    f.age = 3;
    f.uv_left = Vec2d(160 + 30 * (i % 8), 90 + 24 * (i / 8));
    f.uv_right = f.uv_left - Vec2d(10, 0);
    f.has_right = true;
    flow.features.push_back(f);
  }
  flow.num_stereo_matches = 40;
  SlidingWindowSmoother smoother(cfg, rig, {});
  smoother.Initialize(0, SO3d(), {}, flow, Vec3d::Zero(), true);
  auto tick = [&](double gyro) {
    std::array<ImuSample, 10> imu;
    for (auto& s : imu) {
      flow.timestamp_ns += 5'000'000;
      s.timestamp_ns = flow.timestamp_ns;
      s.gyro_radps.z() = gyro;
      s.accel_mps2 = Vec3d(0, 0, kGravityMagnitude + 0.12);
    }
    return smoother.Update(flow, imu, std::nullopt);
  };
  for (int i = 0; i < 20; ++i)
    tick(0.);
  const auto anchor = tick(0.);
  ASSERT_TRUE(anchor.is_stationary);
  for (int i = 0; i < 20; ++i) {
    const auto still = tick(0.);
    ASSERT_TRUE(still.valid_output && still.is_stationary);
    EXPECT_LT((still.t_w_b.translation() - anchor.t_w_b.translation()).norm(), 1e-9);
    EXPECT_TRUE(still.pose_covariance.allFinite());
  }
  // Quiet IMU alone cannot distinguish rest from constant translation.
  // Conflicting visual evidence must release the hard constraint immediately.
  flow.median_flow_px = 2.;
  for (auto& f : flow.features) {
    f.uv_left.x() += 2.;
    f.uv_right.x() += 2.;
  }
  const auto moving = tick(0.);
  ASSERT_TRUE(moving.valid_output);
  EXPECT_GT((moving.t_w_b.translation() - anchor.t_w_b.translation()).norm(), 1e-8);
  EXPECT_FALSE(tick(0.3).is_stationary);
}

TEST(VioPipelineTest, SlowYawWithCoherentImageMotionDoesNotBecomeGyroBias) {
  StereoRigConfig rig;
  rig.t_b_c0 = SE3d(SO3d::rotY(M_PI / 2.), Vec3d(.16, .03, 0.));
  rig.t_b_c1 = rig.t_b_c0 * SE3d(SO3d(), Vec3d(.1, 0., 0.));
  BackendConfig cfg;
  cfg.enable_lm = cfg.inverse_depth = cfg.fej = cfg.enable_zupt = true;
  cfg.hold_confirmed_rest = true;
  auto cam = CameraModel::Create(rig.left);
  // Alternating vibration has real per-frame motion but no net yaw.
  // A vertically scrolling scene with transverse gyro bias is not a yaw cue.
  struct Trial {
    double rate;
    bool vibration;
    bool scrolling;
    double depth = 3.;
  };
  for (const auto& [rate, vibration, scrolling, depth] :
       {Trial{-.018, false, false}, Trial{.012, false, false}, Trial{0., false, false},
        Trial{0., true, false}, Trial{0., false, true}, Trial{.018, false, false, 6.},
        Trial{-.012, false, false, 6.}}) {
    SCOPED_TRACE(depth);
    SCOPED_TRACE(rate);
    SlidingWindowSmoother smoother(cfg, rig, {});
    OpticalFlowResult flow;
    flow.median_flow_px = 0.;  // Derotation removes a genuine pure turn.
    VioEstimate estimate;
    for (int k = 0; k <= 40; ++k) {
      const int steps = std::max(k - 10, 0);
      const double yaw = .05 * (vibration ? .012 * (steps % 2) : rate * steps);
      const SE3d pose(scrolling ? SO3d::rotY(.012 * .05 * steps) : SO3d::rotZ(yaw), Vec3d::Zero());
      for (int i = 0; i < 48; ++i) {
        const Vec3d p = rig.t_b_c0 * Vec3d(.25 * (i % 8 - 3.5), .24 * (i / 8 - 2.5), depth);
        TrackedFeature f;
        f.id = i + 1;
        f.age = k + 1;
        ASSERT_TRUE(cam->Project((pose * rig.t_b_c0).inverse() * p, &f.uv_left));
        f.has_right = cam->Project((pose * rig.t_b_c1).inverse() * p, &f.uv_right);
        if (k == 0) {
          flow.features.push_back(f);
        } else {
          f.has_left_velocity = true;
          f.velocity_left = (f.uv_left - flow.features[i].uv_left) / .05;
          flow.features[i] = f;
        }
      }
      flow.num_stereo_matches = flow.features.size();
      if (k == 0) {
        smoother.Initialize(0, SO3d(), {}, flow);
        continue;
      }
      flow.velocity_reference_ns = flow.timestamp_ns;
      std::array<ImuSample, 10> imu;
      for (auto& sample : imu) {
        flow.timestamp_ns += 5000000;
        sample.timestamp_ns = flow.timestamp_ns;
        sample.accel_mps2.z() = kGravityMagnitude;
        // A small unmodelled acceleration bias must not induce translation
        // while rotating about the IMU (the optical centre moves).
        if (rate != 0. && steps > 0)
          sample.accel_mps2.x() = .06;
        // Same nonzero gyro reading with static pixels should still learn a bias.
        const double measured = vibration ? (k % 2 ? .012 : -.012) : (rate == 0. ? .012 : rate);
        sample.gyro_radps[scrolling ? 1 : 2] = k <= 10 ? 0. : measured;
      }
      estimate = smoother.Update(flow, imu, std::nullopt);
      ASSERT_TRUE(estimate.valid_output);
    }
    if (rate != 0.) {
      EXPECT_LT(estimate.velocity_w.norm(), .005);
      EXPECT_LT(estimate.t_w_b.translation().norm(), .005);
    }
    EXPECT_EQ(estimate.is_stationary, rate == 0.);
    EXPECT_NEAR(estimate.t_w_b.so3().log().z(), 1.5 * rate, .002);
    EXPECT_NEAR(estimate.bias.gyro[scrolling ? 1 : 2], rate == 0. && !vibration ? .012 : 0., .003);
  }
}

TEST(VioPipelineTest, ASlowSlideMustNotBecomeRestEvenDuringYaw) {
  StereoRigConfig rig;
  rig.t_b_c0 = SE3d(SO3d::rotY(M_PI / 2.), Vec3d(.16, .03, 0.));
  rig.t_b_c1 = rig.t_b_c0 * SE3d(SO3d(), Vec3d(.1, 0., 0.));
  BackendConfig cfg;
  cfg.enable_lm = cfg.inverse_depth = cfg.fej = cfg.enable_zupt = true;
  cfg.hold_confirmed_rest = true;
  const auto cam = CameraModel::Create(rig.left);
  // The last trial replays the same moving scene with a stationary IMU.
  struct Trial {
    double rate;
    bool moving_scene;
  };
  for (auto [rate, moving_scene] :
       {Trial{0., false}, Trial{.018, false}, Trial{-.018, false}, Trial{0., true}}) {
    SCOPED_TRACE(moving_scene);
    SCOPED_TRACE(rate);
    SlidingWindowSmoother smoother(cfg, rig, {});
    OpticalFlowResult flow;
    VioEstimate estimate;
    // Start from rest, move laterally with a half-cosine position profile.
    constexpr double w = M_PI / 4.;
    for (int k = 0; k <= 90; ++k) {
      const double t = std::max(0., .05 * (k - 10));
      const SE3d pose(SO3d::rotZ(rate * t), Vec3d(0., .2 * (1. - std::cos(w * t)), 0.));
      flow.median_flow_px = rig.left.fy * .05 * .2 * w * std::sin(w * t) / 3.;
      for (int i = 0; i < 48; ++i) {
        const Vec3d p =
            rig.t_b_c0 * Vec3d(.25 * (i % 8 - 3.5), .24 * (i / 8 - 2.5), 2.5 + .2 * (i % 6));
        TrackedFeature f;
        f.id = i + 1;
        f.age = k + 1;
        ASSERT_TRUE(cam->Project((pose * rig.t_b_c0).inverse() * p, &f.uv_left));
        f.has_right = cam->Project((pose * rig.t_b_c1).inverse() * p, &f.uv_right);
        if (!k) {
          flow.features.push_back(f);
        } else {
          f.has_left_velocity = true;
          f.velocity_left = (f.uv_left - flow.features[i].uv_left) / .05;
          flow.features[i] = f;
        }
      }
      flow.num_stereo_matches = flow.features.size();
      if (!k) {
        smoother.Initialize(0, SO3d(), {}, flow);
        continue;
      }
      flow.velocity_reference_ns = flow.timestamp_ns;
      std::array<ImuSample, 10> imu;
      for (auto& s : imu) {
        flow.timestamp_ns += 5000000;
        s.timestamp_ns = flow.timestamp_ns;
        const double u = NsToSec(s.timestamp_ns) - .5;
        s.accel_mps2.z() = kGravityMagnitude;
        if (u > 0. && !moving_scene) {
          s.gyro_radps.z() = rate;
          s.accel_mps2 += SO3d::rotZ(-rate * u) * Vec3d(0., .2 * w * w * std::cos(w * u), 0.);
        }
      }
      // One frame of unresolved parallax must not re-lock a confirmed slide.
      if (k == 20) {
        flow.median_flow_px = .10;
        for (auto& f : flow.features) {
          f.has_left_velocity = false;
          f.velocity_left.setZero();
        }
      }
      estimate = smoother.Update(flow, imu, std::nullopt);
      ASSERT_TRUE(estimate.valid_output);
      if (moving_scene) {
        EXPECT_TRUE(estimate.is_stationary);
        EXPECT_LT(estimate.t_w_b.translation().norm(), .005);
        continue;
      }
      if (k == 20) {
        EXPECT_FALSE(estimate.is_stationary);
      }
      if (k == 50) {
        EXPECT_FALSE(estimate.is_stationary);
        EXPECT_NEAR(estimate.velocity_w.y(), .2 * w, .03);
      }
    }
    EXPECT_NEAR(estimate.t_w_b.translation().y(), moving_scene ? 0. : .4, .04);
    EXPECT_NEAR(estimate.t_w_b.so3().log().z(), 4. * rate, .01);
  }
}

TEST(VioPipelineTest, StationaryHoldDoesNotReuseAnAnchorAcrossMotion) {
  StereoRigConfig rig;
  rig.t_b_c1.translation().x() = 0.1;
  BackendConfig backend;
  backend.fej = backend.estimate_td = true;
  SlidingWindowSmoother smoother(backend, rig, {});
  OpticalFlowResult flow;
  flow.median_flow_px = 0.0;
  // Low parallax with enough shared tracks would normally yield a disposable frame.
  for (int i = 0; i < 64; ++i) {
    TrackedFeature track;
    track.id = i + 1;
    track.age = 2;
    track.uv_left = Vec2d(160 + 30 * (i % 8), 90 + 24 * (i / 8));
    flow.features.push_back(track);
  }
  smoother.Initialize(0, SO3d(), {}, flow);
  auto tick = [&](double accel_x) {
    std::array<ImuSample, 10> imu;
    for (auto& sample : imu) {
      flow.timestamp_ns += 5'000'000;
      sample.timestamp_ns = flow.timestamp_ns;
      sample.accel_mps2 = Vec3d(accel_x, 0, kGravityMagnitude);
    }
    return smoother.Update(flow, imu, std::nullopt);
  };
  tick(1.0);
  for (int i = 0; i < 10; ++i)
    tick(0.0);
  ASSERT_TRUE(smoother.IsStationary());
  const FrameId old_stop = smoother.LastKeyframeId();
  const VioEstimate moving = tick(1.0);
  ASSERT_FALSE(moving.is_stationary);
  const VioEstimate stopped = tick(0.0);
  ASSERT_TRUE(stopped.is_stationary);
  EXPECT_GT(stopped.frame_id, moving.frame_id);
  EXPECT_NE(stopped.frame_id, old_stop);
  const VioEstimate held = tick(0.0);
  EXPECT_TRUE(held.is_stationary);
  EXPECT_GE(held.frame_id, stopped.frame_id);
  EXPECT_LT((held.t_w_b.inverse() * stopped.t_w_b).translation().norm(), 0.002);
}

TEST(VioPipelineTest, ConditionalMarginalizationPreservesGauge) {
  BackendConfig cfg;
  cfg.conditional_marginalization = true;
  for (bool bearing : {false, true}) {
    cfg.optimize_host_bearing = bearing;
    CheckNonFlatConvergence(true, true, true, false, 0., true, true, cfg);
  }
  cfg.inverse_depth = true;
  cfg.optimize_host_bearing = false;
  cfg.estimate_td = true;
  EXPECT_THROW((SlidingWindowSmoother(cfg, StereoRigConfig{}, ImuNoiseConfig{})),
               std::invalid_argument);
  cfg.estimate_td = false;
  StereoRigConfig rolling;
  rolling.left.line_readout_time_s = 0.00001;
  EXPECT_THROW((SlidingWindowSmoother(cfg, rolling, ImuNoiseConfig{})), std::invalid_argument);
}

TEST(VioPipelineTest, StaticForceJacobianPreservesUnobservableDirections) {
  const Vec3d up = Vec3d(.5, -.1, -.7).normalized();
  const Mat3d root = 100. * (Mat3d::Identity() - up * up.transpose());
  const Mat3d j = detail::StaticTiltJacobian(up, kGravityMagnitude, root);
  EXPECT_LT((j * up).norm(), 1e-12);
  EXPECT_LT((root * up).norm(), 1e-12);
  // A change in orientation and compensating transverse bias leave the
  // measured force fixed. Use the nonlinear model to check the sign.
  const Vec3d dtheta(2e-6, -1e-6, 3e-6);
  const Vec3d db = kGravityMagnitude * (up - SO3d::exp(-dtheta) * up);
  EXPECT_LT((root * dtheta + j * db).norm(), 1e-9);
  EXPECT_GT((root * dtheta).norm(), 1e-4);
}

TEST(VioPipelineTest, CoupledStaticPriorPreservesGaugeDuringMarginalization) {
  BackendConfig cfg;
  cfg.coupled_static_prior = true;
  EXPECT_THROW((SlidingWindowSmoother(cfg, StereoRigConfig{}, ImuNoiseConfig{})),
               std::invalid_argument);
  CheckNonFlatConvergence(true, true, true, false, 0., true, true, cfg);
}

void CheckStationaryAnchor(bool estimate_td) {
  StereoRigConfig rig;
  rig.left.model = CameraModelType::kPinholeRadTan;
  rig.left.width = 640;
  rig.left.height = 480;
  rig.left.fx = rig.left.fy = 300;
  rig.left.cx = 320;
  rig.left.cy = 240;
  rig.right = rig.left;
  rig.t_b_c1.translation().x() = 0.12;
  BackendConfig backend;
  backend.fej = true;
  backend.inverse_depth = true;
  backend.estimate_td = estimate_td;
  backend.refresh_stationary_anchor = !estimate_td;
  SlidingWindowSmoother early(backend, rig, {}), recent(backend, rig, {});
  constexpr TimestampNs period = 50'000'000;
  // The first pair has an old disparity and a small common pixel displacement.
  // Both histories subsequently observe exactly the same scene and IMU stream.
  auto observe = [&](int frame, bool old_pair) {
    OpticalFlowResult flow;
    flow.timestamp_ns = frame * period;
    for (int i = 0; i < 48; ++i) {
      TrackedFeature f;
      f.id = i + 1;
      f.age = frame + 1;
      f.has_right = f.has_left_velocity = f.has_right_velocity = true;
      const double depth = 3.0 + 0.1 * (i % 7);
      const double dx = frame > 4 ? 0.5 * 2.0 * 0.05 * 0.05 : 0.0;
      f.uv_left = Vec2d(190 + 30 * (i % 8) - 300 * dx / depth, 150 + 32 * (i / 8));
      if (old_pair)
        f.uv_left.x() += 3.0;
      f.uv_right = f.uv_left - Vec2d(36.0 / depth + (old_pair ? 0.5 : 0.0), 0);
      f.velocity_left = f.velocity_right = Vec2d(-300 * dx / (0.05 * depth), 0);
      flow.features.push_back(f);
      ++flow.num_stereo_matches;
    }
    return flow;
  };
  early.Initialize(0, SO3d(), {}, observe(0, true));
  recent.Initialize(0, SO3d(), {}, observe(0, false));
  StageTrace trace;
  trace.probe_factors = true;
  for (int k = 1; k <= 5; ++k) {
    std::vector<ImuSample> imu;
    for (int i = 0; i <= 10; ++i) {
      ImuSample sample;
      sample.timestamp_ns = (k - 1) * period + i * (period / 10);
      sample.accel_mps2 = Vec3d(k == 5 ? 2.0 : 0.0, 0, kGravityMagnitude);
      imu.push_back(sample);
    }
    auto a = early.Update(observe(k, false), imu, std::nullopt, std::nullopt, false, {}, &trace);
    auto b = recent.Update(observe(k, false), imu, std::nullopt);
    ASSERT_TRUE(a.valid_output && b.valid_output);
    ASSERT_EQ(a.is_stationary, k < 5);
    ASSERT_EQ(b.is_stationary, k < 5);
    EXPECT_TRUE(trace.probe_factors);
    if (!a.is_keyframe) {
      EXPECT_TRUE(trace.trials.empty());
      EXPECT_FALSE(a.keyframe_motion.has_value());
    }
    if (k == 5) {
      EXPECT_EQ(trace.anchor_exposure_ns, 4 * period);
      EXPECT_EQ(trace.anchor_ns, trace.anchor_exposure_ns);
      EXPECT_NEAR(a.td_correction_s, b.td_correction_s, 1e-8);
      EXPECT_LT((a.t_w_b.inverse() * b.t_w_b).log().norm(), 1e-7);
    }
  }
}

TEST(VioPipelineTest, TimingUsesTheLastStereoExposureOfAStationaryAnchor) {
  CheckStationaryAnchor(true);
}

TEST(VioPipelineTest, FixedClockRefreshUsesTheLastStationaryExposure) {
  CheckStationaryAnchor(false);
}

TEST(VioPipelineTest, MultiViewMonocularTriangulationTracksDistantScene) {
  // Verify that landmarks observed ONLY on the left camera at 12-30 m distance (beyond
  // reliable 8 cm stereo baseline) are triangulated via multi-view motion parallax and
  // constrain the 6-DoF sliding-window smoother accurately.
  StereoRigConfig rig;
  rig.left.model = CameraModelType::kPinholeRadTan;
  rig.left.width = 640;
  rig.left.height = 400;
  rig.left.fx = 320.0;
  rig.left.fy = 320.0;
  rig.left.cx = 320.0;
  rig.left.cy = 200.0;
  rig.left.distortion = {0.0, 0.0, 0.0, 0.0};
  rig.right = rig.left;

  Mat3d r_bc;
  r_bc << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  rig.t_b_c0 = SE3d(SO3d(r_bc), Vec3d(0.0, 0.04, 0.0));
  rig.t_b_c1 = SE3d(SO3d(r_bc), Vec3d(0.0, -0.04, 0.0));

  BackendConfig be_cfg;
  be_cfg.use_imu = true;
  be_cfg.window_size = 7;
  be_cfg.max_gn_iterations = 5;
  be_cfg.min_parallax_px = 4.0;
  be_cfg.enable_zupt = false;
  ImuNoiseConfig imu_cfg;

  const auto cam_l = CameraModel::Create(rig.left);

  std::mt19937 rng(4242);
  std::uniform_real_distribution<double> dx(12.0, 30.0);
  std::uniform_real_distribution<double> dy(-10.0, 10.0);
  std::uniform_real_distribution<double> dz(-4.0, 6.0);
  std::normal_distribution<double> px_noise(0.0, 0.25);
  std::vector<Vec3d> world_pts;
  for (int i = 0; i < 160; ++i) {
    world_pts.emplace_back(dx(rng), dy(rng), dz(rng));
  }

  const ImuBias true_bias{Vec3d(0.004, -0.003, 0.002), Vec3d(0.02, -0.01, 0.02)};
  // Smooth trajectory starting from rest (v(0) = 0) with observable acceleration so monocular
  // IMU scale is physically observable, moving ~3 m laterally & forward relative to 15-30 m points.
  auto eval_accel_gt = [&](double t, SE3d* t_w_b, Vec3d* vel_w, Vec3d* gyro_b, Vec3d* accel_b) {
    const Vec3d p(0.35 * t * t, 0.30 * (1.0 - std::cos(1.2 * t)), 0.08 * t * t);
    const Vec3d v(0.70 * t, 0.30 * 1.2 * std::sin(1.2 * t), 0.16 * t);
    const Vec3d a_w(0.70, 0.30 * 1.44 * std::cos(1.2 * t), 0.16);
    const double yaw = 0.12 * (1.0 - std::cos(0.8 * t));
    const double yaw_rate = 0.12 * 0.8 * std::sin(0.8 * t);
    const SO3d r = SO3d::rotZ(yaw);
    const Vec3d g_w(0.0, 0.0, -kGravityMagnitude);
    *t_w_b = SE3d(r, p);
    *vel_w = v;
    *gyro_b = Vec3d(0.0, 0.0, yaw_rate);
    *accel_b = r.inverse() * (a_w - g_w);
  };

  auto observe_mono = [&](double t, TimestampNs ts_ns) {
    SE3d t_wb;
    Vec3d v_w, g_b, a_b;
    eval_accel_gt(t, &t_wb, &v_w, &g_b, &a_b);
    const SE3d t_wc0 = t_wb * rig.t_b_c0;
    OpticalFlowResult flow;
    flow.timestamp_ns = ts_ns;
    for (size_t i = 0; i < world_pts.size(); ++i) {
      const Vec3d pc0 = t_wc0.inverse() * world_pts[i];
      Vec2d uv0;
      if (!cam_l->Project(pc0, &uv0) || !cam_l->InBounds(uv0, 10.0)) {
        continue;
      }
      TrackedFeature f;
      f.id = static_cast<FeatureId>(i + 1);
      f.uv_left = uv0 + Vec2d(px_noise(rng), px_noise(rng));
      f.has_right = false;  // Strictly monocular!
      flow.features.push_back(f);
    }
    return flow;
  };

  SlidingWindowSmoother smoother(be_cfg, rig, imu_cfg);
  SE3d gt0;
  Vec3d v0, g0, a0;
  eval_accel_gt(0.0, &gt0, &v0, &g0, &a0);
  smoother.Initialize(0, gt0.so3(), true_bias, observe_mono(0.0, 0));

  double max_pos_err = 0.0;
  for (int k = 1; k <= 25; ++k) {
    const double t_prev = (k - 1) * 0.1;
    const double t_curr = k * 0.1;
    std::vector<ImuSample> imus;
    for (int j = 0; j <= 20; ++j) {
      const double tj = t_prev + j * 0.005;
      SE3d gt_j;
      Vec3d vj, gj, aj;
      eval_accel_gt(tj, &gt_j, &vj, &gj, &aj);
      ImuSample s;
      s.timestamp_ns = static_cast<TimestampNs>(std::llround(tj * kSecToNs));
      s.gyro_radps = gj + true_bias.gyro;
      s.accel_mps2 = aj + true_bias.accel;
      imus.push_back(s);
    }
    const auto est = smoother.Update(
        observe_mono(t_curr, static_cast<TimestampNs>(std::llround(t_curr * kSecToNs))), imus,
        std::nullopt);
    ASSERT_TRUE(est.valid_output);
    SE3d gt_curr;
    Vec3d v_gt, g_gt, a_gt;
    eval_accel_gt(t_curr, &gt_curr, &v_gt, &g_gt, &a_gt);
    max_pos_err = std::max(max_pos_err, (est.t_w_b.translation() - gt_curr.translation()).norm());
  }
  EXPECT_LT(max_pos_err, 0.15) << "Monocular distant-scene max error: " << max_pos_err << " m";
}

TEST(VioPipelineTest, StationaryZuptResistsChasingLedIllusion) {
  StereoRigConfig rig;
  rig.left.model = CameraModelType::kPinholeRadTan;
  rig.left.width = 640;
  rig.left.height = 400;
  rig.left.fx = 200.0;
  rig.left.fy = 200.0;
  rig.left.cx = 320.0;
  rig.left.cy = 200.0;
  rig.left.distortion = {0.0, 0.0, 0.0, 0.0};
  rig.right = rig.left;

  Mat3d r_bc;
  r_bc << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  rig.t_b_c0 = SE3d(SO3d(r_bc), Vec3d(0.0, 0.04, 0.0));
  rig.t_b_c1 = SE3d(SO3d(r_bc), Vec3d(0.0, -0.04, 0.0));

  BackendConfig be_cfg;
  be_cfg.use_imu = true;
  be_cfg.enable_zupt = true;
  be_cfg.window_size = 7;
  ImuNoiseConfig imu_cfg;
  imu_cfg.nominal_rate_hz = 100.0;  // 100 Hz IMU / 30 Hz camera => only 3 samples/frame!

  const auto cam_l = CameraModel::Create(rig.left);
  const auto cam_r = CameraModel::Create(rig.right);
  std::mt19937 rng(77);
  std::uniform_real_distribution<double> dx(2.0, 8.0);
  std::uniform_real_distribution<double> dy(-3.0, 3.0);
  std::uniform_real_distribution<double> dz(-1.5, 1.5);
  std::normal_distribution<double> vib_g(0.0, 0.03);
  std::normal_distribution<double> vib_a(0.0, 0.25);

  std::vector<Vec3d> world_pts;
  world_pts.reserve(80);
  for (int i = 0; i < 80; ++i) {
    world_pts.emplace_back(dx(rng), dy(rng), dz(rng));
  }

  const SE3d gt_pose(SO3d(), Vec3d::Zero());
  const SE3d t_wc0 = gt_pose * rig.t_b_c0;
  const SE3d t_wc1 = gt_pose * rig.t_b_c1;

  auto make_flow = [&](int frame_idx, TimestampNs ts_ns) {
    OpticalFlowResult flow;
    flow.timestamp_ns = ts_ns;
    flow.median_flow_px = (frame_idx == 0) ? -1.0 : 0.15;
    for (size_t i = 0; i < world_pts.size(); ++i) {
      // 30% of landmarks are "chasing LED strips" sliding forward (+X) at 1.5 m/s!
      Vec3d pw = world_pts[i];
      if (i % 10 < 3) {
        pw.x() += 0.05 * static_cast<double>(frame_idx);
      }
      Vec2d uv0, uv1;
      if (!cam_l->Project(t_wc0.inverse() * pw, &uv0) || !cam_l->InBounds(uv0, 10.0)) {
        continue;
      }
      TrackedFeature f;
      f.id = static_cast<FeatureId>(i + 1);
      f.uv_left = uv0;
      f.age = frame_idx + 1;
      if (cam_r->Project(t_wc1.inverse() * pw, &uv1) && cam_r->InBounds(uv1, 10.0)) {
        f.uv_right = uv1;
        f.has_right = true;
        ++flow.num_stereo_matches;
      }
      flow.features.push_back(f);
    }
    return flow;
  };

  SlidingWindowSmoother smoother(be_cfg, rig, imu_cfg);
  smoother.Initialize(0, SO3d(), ImuBias{}, make_flow(0, 0));

  double max_drift_m = 0.0;
  // 90 frames at 30 Hz (3.0 s) with 100 Hz vibrating IMU (only 3 IMU samples per camera frame).
  for (int k = 1; k <= 90; ++k) {
    const double t_prev = (k - 1) / 30.0;
    const double t_curr = k / 30.0;
    std::vector<ImuSample> imus;
    for (int j = 1; j <= 3; ++j) {
      const double tj = t_prev + (t_curr - t_prev) * (static_cast<double>(j) / 3.0);
      ImuSample s;
      s.timestamp_ns = static_cast<TimestampNs>(std::llround(tj * kSecToNs));
      s.gyro_radps = Vec3d(vib_g(rng), vib_g(rng), vib_g(rng));
      s.accel_mps2 = Vec3d(vib_a(rng), vib_a(rng), kGravityMagnitude + vib_a(rng));
      imus.push_back(s);
    }
    const auto est =
        smoother.Update(make_flow(k, static_cast<TimestampNs>(std::llround(t_curr * kSecToNs))),
                        imus, std::nullopt);
    ASSERT_TRUE(est.valid_output);
    max_drift_m = std::max(max_drift_m, est.t_w_b.translation().norm());
  }
  EXPECT_TRUE(smoother.IsStationary());
  EXPECT_LT(max_drift_m, 0.05) << "Stationary ZUPT drift under chasing LEDs: " << max_drift_m;
}

TEST(VioPipelineTest, LoadsExampleYamlConfigs) {
  const std::string cfg_dir = std::string(R680_VIO_SOURCE_DIR) + "/config/";
  const auto base = VioConfig::LoadFromYaml(cfg_dir + "euroc_hf_direct.yaml");
  EXPECT_FALSE(base.backend.optimize_host_bearing);
  EXPECT_EQ(base.backend.max_lm_trials, 0);
  EXPECT_FALSE(base.backend.hold_confirmed_rest);
  EXPECT_FALSE(base.frontend.patch_covariance);
  const auto joint = VioConfig::LoadFromYaml(cfg_dir + "euroc_hf_direct_joint.yaml");
  EXPECT_TRUE(joint.backend.optimize_host_bearing);
  EXPECT_TRUE(joint.frontend.patch_covariance);
  const auto original = VioConfig::LoadFromYaml(cfg_dir + "euroc_hf_direct_metric.yaml");
  EXPECT_FALSE(original.backend.guard_longitudinal_revision);
  EXPECT_FALSE(original.backend.weight_height_by_excitation);
  const auto adaptive = VioConfig::LoadFromYaml(cfg_dir + "euroc_hf_direct_adaptive.yaml");
  EXPECT_TRUE(adaptive.backend.guard_longitudinal_revision);
  EXPECT_TRUE(adaptive.backend.weight_height_by_excitation);
  EXPECT_DOUBLE_EQ(adaptive.backend.height_revision_gain, 1.5);

  const auto d455_cfg = VioConfig::LoadFromYaml(cfg_dir + "d455_dark_infra.yaml");
  EXPECT_EQ(d455_cfg.rig.left.model, CameraModelType::kPinholeRadTan);
  EXPECT_EQ(d455_cfg.rig.left.width, 640);

  const auto ov_cfg = VioConfig::LoadFromYaml(cfg_dir + "ov9281_fisheye.yaml");
  EXPECT_EQ(ov_cfg.rig.left.model, CameraModelType::kDoubleSphere);
  EXPECT_EQ(ov_cfg.rig.left.height, 400);
  EXPECT_TRUE(ov_cfg.backend.enable_wheel_prior);
}

void CheckGuardRollback(bool revise, bool adaptive = false) {
  StereoRigConfig rig;
  rig.left.model = CameraModelType::kPinholeRadTan;
  rig.left.width = 640;
  rig.left.height = 400;
  rig.left.fx = 320.0;
  rig.left.fy = 320.0;
  rig.left.cx = 320.0;
  rig.left.cy = 200.0;
  rig.right = rig.left;
  Mat3d r_bc;
  r_bc << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  rig.t_b_c0 = SE3d(SO3d(r_bc), Vec3d(0.0, 0.05, 0.0));
  rig.t_b_c1 = SE3d(SO3d(r_bc), Vec3d(0.0, -0.05, 0.0));

  BackendConfig be_cfg;
  if (revise) {
    be_cfg.inverse_depth = be_cfg.fej = true;
    be_cfg.scale_revision_gain = be_cfg.height_revision_gain = 1.;
    be_cfg.guard_longitudinal_revision = be_cfg.weight_height_by_excitation = adaptive;
  }
  be_cfg.use_imu = true;
  be_cfg.window_size = 6;
  be_cfg.enable_zupt = false;
  ImuNoiseConfig imu_cfg;
  const auto cam_l = CameraModel::Create(rig.left);
  const auto cam_r = CameraModel::Create(rig.right);

  std::mt19937 rng(777);
  std::uniform_real_distribution<double> dx(2.0, 7.0), dy(-2.5, 2.5), dz(-1.0, 1.5);
  std::vector<Vec3d> pts;
  for (int i = 0; i < 120; ++i) {
    pts.emplace_back(dx(rng), dy(rng), dz(rng));
  }

  auto make_flow = [&](double t, TimestampNs ts, double shift_x, double right_shift_x) {
    SE3d t_wb;
    Vec3d v_w, g_b, a_b;
    EvalGroundTruth(t, &t_wb, &v_w, &g_b, &a_b);
    const SE3d t_wc0 = t_wb * rig.t_b_c0;
    const SE3d t_wc1 = t_wb * rig.t_b_c1;
    OpticalFlowResult flow;
    flow.timestamp_ns = ts;
    for (size_t i = 0; i < pts.size(); ++i) {
      Vec2d uv0, uv1;
      if (!cam_l->Project(t_wc0.inverse() * pts[i], &uv0) || !cam_l->InBounds(uv0, 10.0))
        continue;
      TrackedFeature f;
      f.id = static_cast<FeatureId>(i + 1);
      f.uv_left = uv0 + Vec2d(shift_x, 0.0);
      if (cam_r->Project(t_wc1.inverse() * pts[i], &uv1) && cam_r->InBounds(uv1, 10.0)) {
        f.uv_right = uv1 + Vec2d(shift_x + right_shift_x, 0.0);
        f.has_right = true;
        ++flow.num_stereo_matches;
      }
      flow.features.push_back(f);
    }
    return flow;
  };

  auto make_imus = [&](double t0, double t1) {
    std::vector<ImuSample> imus;
    for (int j = 1; j <= 10; ++j) {
      const double tj = t0 + (t1 - t0) * (static_cast<double>(j) / 10.0);
      SE3d t_wb;
      Vec3d v_w, g_b, a_b;
      EvalGroundTruth(tj, &t_wb, &v_w, &g_b, &a_b);
      ImuSample s;
      s.timestamp_ns = static_cast<TimestampNs>(std::llround(tj * kSecToNs));
      s.gyro_radps = g_b;
      s.accel_mps2 = a_b;
      imus.push_back(s);
    }
    return imus;
  };

  SlidingWindowSmoother smoother(be_cfg, rig, imu_cfg);
  SE3d gt0;
  Vec3d v0, g0, a0;
  EvalGroundTruth(0.0, &gt0, &v0, &g0, &a0);
  smoother.Initialize(0, gt0.so3(), ImuBias{}, make_flow(0.0, 0, 0.0, 0.0));

  for (int k = 1; k <= 8; ++k) {
    const double t = k * 0.1;
    const auto ts = static_cast<TimestampNs>(std::llround(t * kSecToNs));
    const auto est = smoother.Update(make_flow(t, ts, 0.0, 0.0), make_imus((k - 1) * 0.1, t),
                                     std::nullopt, std::nullopt, /*defer_commit=*/true);
    ASSERT_TRUE(est.valid_output);
    smoother.CommitPendingFrame();
  }

  (void)smoother.ConsumeLastGaugeShift();
  // Frame 9: inject deceptive whole-image + stereo shift (+60 px left, +35 px right disparity).
  // Update(..., defer_commit=true) automatically snapshots pre-solve state; RollbackAndPropagateImu
  // restores the pre-solve snapshot cleanly without corrupting the marginalization prior.
  const auto imus9 = make_imus(0.8, 0.9);
  const auto ts9 = static_cast<TimestampNs>(std::llround(0.9 * kSecToNs));
  const auto bad_est = smoother.Update(make_flow(0.9, ts9, 60.0, 35.0), imus9, std::nullopt,
                                       std::nullopt, /*defer_commit=*/true);
  (void)bad_est;
  const auto rolled = smoother.RollbackAndPropagateImu(ts9, imus9);
  EXPECT_TRUE(smoother.ConsumeLastGaugeShift().isZero());
  EXPECT_FALSE(rolled.valid_output);
  // Pose after rollback must stay close to true pose (no corrupted residual jump).
  SE3d gt9;
  EvalGroundTruth(0.9, &gt9, &v0, &g0, &a0);
  EXPECT_LT((rolled.t_w_b.translation() - gt9.translation()).norm(), 0.25);

  // Frame 10..12: clean frames resume and track tightly after rollback.
  double final_err = 0.0;
  for (int k = 10; k <= 12; ++k) {
    const double t = k * 0.1;
    const auto ts = static_cast<TimestampNs>(std::llround(t * kSecToNs));
    const auto est = smoother.Update(make_flow(t, ts, 0.0, 0.0), make_imus((k - 1) * 0.1, t),
                                     std::nullopt, std::nullopt, /*defer_commit=*/true);
    ASSERT_TRUE(est.valid_output);
    smoother.CommitPendingFrame();
    SE3d gt_k;
    EvalGroundTruth(t, &gt_k, &v0, &g0, &a0);
    final_err = (est.t_w_b.translation() - gt_k.translation()).norm();
  }
  EXPECT_LT(final_err, 0.12) << "Post-rollback error too large: " << final_err;
}

TEST(VioPipelineTest, SafetyGuardRollbackPreservesStateOnDeceptiveBadFrame) {
  CheckGuardRollback(false);
}

TEST(VioPipelineTest, RollbackDiscardsUnpublishedMetricShift) {
  CheckGuardRollback(true);
  CheckGuardRollback(true, true);
}

TEST(VioPipelineTest, RecoveryStateMachineEntersRelocAndReinitOnExtendedBlackout) {
  VioConfig cfg;
  cfg.rig.left.model = CameraModelType::kPinholeRadTan;
  cfg.rig.left.width = 320;
  cfg.rig.left.height = 240;
  cfg.rig.left.fx = 220.0;
  cfg.rig.left.fy = 220.0;
  cfg.rig.left.cx = 160.0;
  cfg.rig.left.cy = 120.0;
  cfg.rig.right = cfg.rig.left;
  Mat3d r_bc;
  r_bc << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  cfg.rig.t_b_c0 = SE3d(SO3d(r_bc), Vec3d(0.0, 0.05, 0.0));
  cfg.rig.t_b_c1 = SE3d(SO3d(r_bc), Vec3d(0.0, -0.05, 0.0));
  cfg.frontend.max_features = 120;
  cfg.frontend.min_feature_dist_px = 12;
  cfg.edge_aligner.mode = EdgeAlignerMode::kOff;
  cfg.loop_closure.enabled = false;
  cfg.guard.degraded_max_duration_s = 0.35;
  cfg.guard.reloc_timeout_s = 1.0;

  const auto cam_l = CameraModel::Create(cfg.rig.left);
  const auto cam_r = CameraModel::Create(cfg.rig.right);
  std::mt19937 rng(12345);
  std::uniform_real_distribution<double> dx(1.8, 5.5), dy(-2.0, 2.0), dz(-1.2, 1.4);
  std::vector<Vec3d> world_pts;
  world_pts.reserve(160);
  for (int i = 0; i < 160; ++i) {
    world_pts.emplace_back(dx(rng), dy(rng), dz(rng));
  }

  auto render_pair = [&](const SE3d& t_wb, bool blackout) {
    StereoFrame sf;
    sf.left_gray = cv::Mat(240, 320, CV_8UC1, cv::Scalar(20));
    sf.right_gray = cv::Mat(240, 320, CV_8UC1, cv::Scalar(20));
    if (blackout) {
      sf.left_gray.setTo(cv::Scalar(0));
      sf.right_gray.setTo(cv::Scalar(0));
      return sf;
    }
    const SE3d t_wc0 = t_wb * cfg.rig.t_b_c0;
    const SE3d t_wc1 = t_wb * cfg.rig.t_b_c1;
    for (size_t i = 0; i < world_pts.size(); ++i) {
      Vec2d uv0, uv1;
      const int radius = 3 + static_cast<int>(i % 3);
      const int intensity = 160 + static_cast<int>((i * 37) % 90);
      if (cam_l->Project(t_wc0.inverse() * world_pts[i], &uv0) && cam_l->InBounds(uv0, 6.0)) {
        cv::rectangle(sf.left_gray,
                      cv::Point(static_cast<int>(uv0.x()) - radius,
                                static_cast<int>(uv0.y()) - radius),
                      cv::Point(static_cast<int>(uv0.x()) + radius,
                                static_cast<int>(uv0.y()) + radius),
                      cv::Scalar(intensity), cv::FILLED);
      }
      if (cam_r->Project(t_wc1.inverse() * world_pts[i], &uv1) && cam_r->InBounds(uv1, 6.0)) {
        cv::rectangle(sf.right_gray,
                      cv::Point(static_cast<int>(uv1.x()) - radius,
                                static_cast<int>(uv1.y()) - radius),
                      cv::Point(static_cast<int>(uv1.x()) + radius,
                                static_cast<int>(uv1.y()) + radius),
                      cv::Scalar(intensity), cv::FILLED);
      }
    }
    return sf;
  };

  StereoInertialVio vio(cfg);
  // Stationary + gentle oscillation so landmarks remain in view for local reloc & reinit.
  constexpr double kDt = 0.05;  // 20 Hz
  constexpr int kImuPerFrame = 5;
  int total_frames = 140;  // 7.0 s
  // Frames 0..34 (1.75 s): normal init + tracking
  // Frames 35..50 (0.80 s > degraded_max 0.35 s, < degraded+reloc 1.35 s): force RELOC -> TRACKING
  // Frames 51..69 (0.95 s): normal tracking on segment 0
  // Frames 70..104 (1.75 s > degraded_max + reloc_timeout 1.35 s): force RELOC -> INIT (segment 1)
  // Frames 105..139 (1.75 s): normal tracking after re-init on segment 1
  bool reloc_entered_phase1 = false;
  bool recovered_phase1 = false;
  bool reinit_segment1 = false;
  bool valid_after_reinit = false;
  for (int f = 0; f < total_frames; ++f) {
    const double t_prev = (f > 0) ? (f - 1) * kDt : 0.0;
    const double t_curr = f * kDt;
    for (int j = 1; j <= kImuPerFrame; ++j) {
      const double tj = t_prev + (t_curr - t_prev) * (static_cast<double>(j) / kImuPerFrame);
      ImuSample s;
      s.timestamp_ns = static_cast<TimestampNs>(std::llround(tj * kSecToNs));
      s.gyro_radps = Vec3d::Zero();
      s.accel_mps2 = Vec3d(0.0, 0.0, kGravityMagnitude);
      vio.PushImu(s);
    }
    const bool blackout = (f >= 35 && f <= 50) || (f >= 70 && f <= 104);
    auto sf = render_pair(SE3d(), blackout);
    sf.timestamp_ns = static_cast<TimestampNs>(std::llround(t_curr * kSecToNs));
    const auto est = vio.PushStereo(sf);
    if (f == 50) {
      reloc_entered_phase1 = (vio.RelocEntryCount() >= 1);
    }
    if (f >= 51 && f < 70 && est.valid_output && vio.SegmentId() == 0) {
      recovered_phase1 = true;
    }
    if (f >= 104 && vio.SegmentId() >= 1) {
      reinit_segment1 = true;
    }
    if (f >= 120 && vio.IsInitialized() && est.valid_output && vio.SegmentId() >= 1) {
      valid_after_reinit = true;
    }
  }
  EXPECT_TRUE(reloc_entered_phase1) << "Expected RELOC entry during 0.8s blackout";
  EXPECT_TRUE(recovered_phase1) << "Expected recovery back to TRACKING on segment 0";
  EXPECT_TRUE(reinit_segment1) << "Expected REINIT (segment_id >= 1) after 1.75s blackout";
  EXPECT_TRUE(valid_after_reinit) << "Expected valid tracking after re-initialization on segment 1";
}

TEST(VioPipelineTest, ResistsMovingTvMonitorCovering60PercentFov) {
  // Simulates a TideSense-like 5 cm baseline rig viewing a desk where 60% of tracked landmarks
  // lie on a coherently scrolling TV/RViz monitor (0.5 m) and 40% lie on the static surround.
  StereoRigConfig rig;
  rig.left.model = CameraModelType::kPinholeRadTan;
  rig.left.width = 640;
  rig.left.height = 400;
  rig.left.fx = rig.left.fy = 290.0;
  rig.left.cx = 320.0;
  rig.left.cy = 200.0;
  rig.right = rig.left;
  rig.t_b_c0 = SE3d();
  rig.t_b_c1 = SE3d(SO3d(), Vec3d(0.05, 0.0, 0.0));

  BackendConfig backend;
  backend.use_imu = true;
  backend.enable_zupt = true;
  backend.window_size = 7;

  SlidingWindowSmoother smoother(backend, rig, ImuNoiseConfig{});
  constexpr TimestampNs kPeriodNs = 50'000'000;  // 20 Hz

  struct PtSpec {
    FeatureId id;
    Vec3d pw0;
    bool is_tv;
  };
  std::vector<PtSpec> specs;
  FeatureId fid = 1;
  // 20 static surround points (40%) at 0.55..1.4 m
  for (int i = 0; i < 20; ++i) {
    const double u = (i % 2 == 0) ? (40.0 + (i / 2) * 14.0) : (520.0 + (i / 2) * 10.0);
    const double v = 50.0 + (i % 10) * 32.0;
    const double z = (i % 3 == 0) ? 0.55 : 1.2;
    specs.push_back({fid++, Vec3d((u - 320.0) * z / 290.0, (v - 200.0) * z / 290.0, z), false});
  }
  // 30 coherent moving TV/monitor points (60%) in the center at 0.50 m
  for (int i = 0; i < 30; ++i) {
    const double u = 180.0 + (i % 6) * 48.0;
    const double v = 80.0 + (i / 6) * 48.0;
    const double z = 0.50;
    specs.push_back({fid++, Vec3d((u - 320.0) * z / 290.0, (v - 200.0) * z / 290.0, z), true});
  }

  auto make_flow = [&](int k, const Vec3d& cam_pos, double tv_shift_m) {
    OpticalFlowResult flow;
    flow.timestamp_ns = k * kPeriodNs;
    flow.median_flow_px = (k == 0) ? 0.0 : 8.0;  // TV motion inflates median optical flow
    for (const auto& sp : specs) {
      Vec3d pw = sp.pw0;
      if (sp.is_tv) {
        pw.x() += tv_shift_m;  // Coherent rigid horizontal scroll on TV screen
      }
      const Vec3d pc0 = pw - cam_pos;
      const Vec3d pc1 = pc0 - Vec3d(0.05, 0.0, 0.0);
      TrackedFeature f;
      f.id = sp.id;
      f.age = k + 1;
      f.uv_left = Vec2d(290.0 * pc0.x() / pc0.z() + 320.0, 290.0 * pc0.y() / pc0.z() + 200.0);
      f.uv_right = Vec2d(290.0 * pc1.x() / pc1.z() + 320.0, 290.0 * pc1.y() / pc1.z() + 200.0);
      f.has_right = true;
      if (f.uv_left.x() > 10 && f.uv_left.x() < 630 && f.uv_right.x() > 10 &&
          f.uv_right.x() < 630) {
        flow.features.push_back(f);
        ++flow.num_stereo_matches;
      }
    }
    return flow;
  };

  smoother.Initialize(0, SO3d(), ImuBias{}, make_flow(0, Vec3d::Zero(), 0.0));
  Vec3d true_pos = Vec3d::Zero();
  Vec3d true_vel = Vec3d::Zero();
  VioEstimate last_est;
  for (int k = 1; k <= 35; ++k) {
    // Frames 1..15: genuine motion above ZUPT threshold (+1.2 m/s^2 for 5 frames, coast 5, brake 5).
    // Frames 16..35: completely stationary camera while TV screen keeps scrolling at 0.36 m/s!
    double ax = 0.0;
    if (k >= 1 && k <= 5) ax = 1.2;
    else if (k >= 11 && k <= 15) ax = -1.2;

    const double dt = 0.05;
    std::vector<ImuSample> imu;
    for (int j = 1; j <= 10; ++j) {
      ImuSample s;
      s.timestamp_ns = (k - 1) * kPeriodNs + j * (kPeriodNs / 10);
      s.accel_mps2 = Vec3d(ax, 0.0, kGravityMagnitude);
      s.gyro_radps = Vec3d::Zero();
      imu.push_back(s);
    }
    true_pos += true_vel * dt + 0.5 * Vec3d(ax, 0.0, 0.0) * dt * dt;
    true_vel += Vec3d(ax, 0.0, 0.0) * dt;
    if (k >= 15) true_vel.setZero();

    // TV starts scrolling violently from frame 3 onward (~10 px/frame coherent rigid drift!).
    const double tv_shift_m = (k >= 3) ? (k - 2) * 0.018 : 0.0;
    last_est = smoother.Update(make_flow(k, true_pos, tv_shift_m), imu, std::nullopt);
    ASSERT_TRUE(last_est.valid_output);
  }
  const double pos_err = (last_est.t_w_b.translation() - true_pos).norm();
  EXPECT_LT(pos_err, 0.05) << "Moving 60%-FOV TV monitor pulled VIO pose off by " << pos_err << " m";
  EXPECT_LT(last_est.velocity_w.norm(), 0.05)
      << "Velocity failed to stay bounded under moving TV monitor";
}

TEST(VioPipelineTest, RecoversFromResidualAccelBiasAndStationaryRunaway) {
  // Reproduces the exact live rZcXZJ end-of-run failure: after normal motion populates the
  // sliding window, the camera sits motionless on a desk (0.45-1.5 m) while carrying a ~0.85 m/s^2
  // residual accel-bias / tilt error (> 0.65 m/s^2). Previously this vetoed ZUPT, grew non-KF
  // IMU preintegration unboundedly, and flew >20 m away.
  StereoRigConfig rig;
  rig.left.model = CameraModelType::kPinholeRadTan;
  rig.left.width = 640;
  rig.left.height = 400;
  rig.left.fx = rig.left.fy = 290.0;
  rig.left.cx = 320.0;
  rig.left.cy = 200.0;
  rig.right = rig.left;
  rig.t_b_c0 = SE3d();
  rig.t_b_c1 = SE3d(SO3d(), Vec3d(0.05, 0.0, 0.0));

  BackendConfig backend;
  backend.use_imu = true;
  backend.enable_zupt = true;
  backend.window_size = 7;

  SlidingWindowSmoother smoother(backend, rig, ImuNoiseConfig{});
  constexpr TimestampNs kPeriodNs = 50'000'000;  // 20 Hz

  std::vector<Vec3d> pts;
  for (int i = 0; i < 40; ++i) {
    const double u = 70.0 + (i % 8) * 70.0;
    const double v = 60.0 + (i / 8) * 68.0;
    const double z = 0.48 + 0.25 * static_cast<double>(i % 4);
    pts.emplace_back((u - 320.0) * z / 290.0, (v - 200.0) * z / 290.0, z);
  }

  auto make_flow = [&](int k, const Vec3d& cam_pos, double median_flow_px) {
    OpticalFlowResult flow;
    flow.timestamp_ns = k * kPeriodNs;
    flow.median_flow_px = median_flow_px;
    for (size_t i = 0; i < pts.size(); ++i) {
      const Vec3d pc0 = pts[i] - cam_pos;
      const Vec3d pc1 = pc0 - Vec3d(0.05, 0.0, 0.0);
      TrackedFeature f;
      f.id = static_cast<FeatureId>(i + 1);
      f.age = k + 1;
      f.uv_left = Vec2d(290.0 * pc0.x() / pc0.z() + 320.0, 290.0 * pc0.y() / pc0.z() + 200.0);
      f.uv_right = Vec2d(290.0 * pc1.x() / pc1.z() + 320.0, 290.0 * pc1.y() / pc1.z() + 200.0);
      f.has_right = true;
      if (f.uv_left.x() > 10 && f.uv_left.x() < 630 && f.uv_right.x() > 10 &&
          f.uv_right.x() < 630) {
        flow.features.push_back(f);
        ++flow.num_stereo_matches;
      }
    }
    return flow;
  };

  smoother.Initialize(0, SO3d(), ImuBias{}, make_flow(0, Vec3d::Zero(), 0.0));
  Vec3d true_pos = Vec3d::Zero();
  Vec3d true_vel = Vec3d::Zero();
  VioEstimate last_est;
  bool zupt_engaged_during_rest = false;
  double max_rest_err_m = 0.0;
  Vec3d rest_lock_pos = Vec3d::Zero();
  Vec3d rest_settled_pos = Vec3d::Zero();
  double rest_post_lock_drift_m = 0.0;
  double rest_late_drift_m = 0.0;

  // Constant unmodeled residual accel bias (~0.85 m/s^2, equivalent to ~5 deg gravity tilt error).
  const Vec3d residual_accel_bias(0.60, -0.60, -0.05);

  for (int k = 1; k <= 105; ++k) {
    const double dt = 0.05;
    double ax = 0.0;
    Vec3d bias_err = Vec3d::Zero();
    double med_flow = 0.05;

    if (k <= 6) {
      ax = 0.8;
      med_flow = 4.0;
    } else if (k <= 12) {
      ax = -0.8;
      med_flow = 4.0;
    } else if (k <= 92) {
      // 4.0 seconds completely motionless on desk, with 0.85 m/s^2 unmodeled accel residual!
      ax = 0.0;
      bias_err = residual_accel_bias;
      med_flow = 0.05;
    } else {
      // Genuine launch after stationary lock: must unlock immediately and track motion.
      ax = 1.5;
      bias_err = residual_accel_bias;
      med_flow = 5.0;
    }

    std::vector<ImuSample> imu;
    for (int j = 1; j <= 10; ++j) {
      ImuSample s;
      s.timestamp_ns = (k - 1) * kPeriodNs + j * (kPeriodNs / 10);
      s.accel_mps2 = Vec3d(ax, 0.0, kGravityMagnitude) + bias_err;
      s.gyro_radps = Vec3d::Zero();
      imu.push_back(s);
    }

    true_pos += true_vel * dt + 0.5 * Vec3d(ax, 0.0, 0.0) * dt * dt;
    true_vel += Vec3d(ax, 0.0, 0.0) * dt;
    if (k >= 12 && k <= 92) {
      true_vel.setZero();
    }

    last_est = smoother.Update(make_flow(k, true_pos, med_flow), imu, std::nullopt);
    ASSERT_TRUE(last_est.valid_output);

    if (k >= 25 && k <= 92) {
      if (smoother.IsStationary()) {
        if (!zupt_engaged_during_rest) {
          rest_lock_pos = last_est.t_w_b.translation();
        }
        zupt_engaged_during_rest = true;
      }
      if (zupt_engaged_during_rest) {
        rest_post_lock_drift_m =
            std::max(rest_post_lock_drift_m, (last_est.t_w_b.translation() - rest_lock_pos).norm());
      }
      if (k == 60) {
        rest_settled_pos = last_est.t_w_b.translation();
      } else if (k > 60) {
        rest_late_drift_m =
            std::max(rest_late_drift_m, (last_est.t_w_b.translation() - rest_settled_pos).norm());
      }
      max_rest_err_m = std::max(max_rest_err_m, (last_est.t_w_b.translation() - true_pos).norm());
    }
    if (k == 92) {
      EXPECT_LT(last_est.velocity_w.norm(), 0.05)
          << "Velocity drifted during stationary desk interval: " << last_est.velocity_w.norm();
    }
  }

  EXPECT_TRUE(zupt_engaged_during_rest)
      << "Bias-free Tier 2b ZUPT failed to engage under 0.85 m/s^2 accel residual";
  EXPECT_LT(rest_post_lock_drift_m, 0.07)
      << "Post-lock stationary drift too large: " << rest_post_lock_drift_m << " m";
  EXPECT_LT(rest_late_drift_m, 0.02)
      << "Late stationary drift (t=3.0..4.6s) did not settle: " << rest_late_drift_m << " m";
  EXPECT_LT(max_rest_err_m, 0.12) << "Stationary desk error too large: " << max_rest_err_m << " m";
  EXPECT_FALSE(smoother.IsStationary()) << "ZUPT failed to release on real 1.5 m/s^2 launch";
  EXPECT_LT((last_est.t_w_b.translation() - true_pos).norm(), 0.12)
      << "Post-launch tracking error too large";
}

TEST(VioPipelineTest, StaticInitAndSideRollWithLargeMemsAccelBias) {
  // Regression for TideSense live hardware whose MEMS accelerometer exhibits a real
  // -1.17 m/s^2 static Z-axis zero-g offset (|a_cal| = 8.63 m/s^2 vs g = 9.80665).
  // Previously: static init hardcoded b_a = 0 and kInvVarBa (sigma = 0.30 m/s^2) yanked
  // b_a back toward 0, causing a 90-deg side roll to rotate the uncompensated bias into
  // horizontal world -X and trigger a 50+ m velocity runaway.
  BackendConfig be_cfg;
  be_cfg.use_imu = true;
  be_cfg.enable_zupt = true;
  be_cfg.window_size = 7;

  StereoRigConfig rig;
  rig.left.model = CameraModelType::kPinholeRadTan;
  rig.left.width = 640;
  rig.left.height = 400;
  rig.left.fx = 290.0;
  rig.left.fy = 290.0;
  rig.left.cx = 320.0;
  rig.left.cy = 200.0;
  rig.right = rig.left;
  rig.t_b_c0 = SE3d(SO3d(), Vec3d(-0.025, 0.0, 0.0));
  rig.t_b_c1 = SE3d(SO3d(), Vec3d(+0.025, 0.0, 0.0));

  ImuNoiseConfig imu_cfg;
  imu_cfg.gyro_noise_density = 0.00125;
  imu_cfg.accel_noise_density = 0.0135;
  imu_cfg.gyro_random_walk = 0.0009;
  imu_cfg.accel_random_walk = 0.0085;
  imu_cfg.nominal_rate_hz = 200.0;

  const Vec3d true_ba(0.0, 0.0, -1.20);
  const Vec3d true_bg(-0.002, 0.013, -0.001);

  // 1) Static initialization must immediately observe the -1.20 m/s^2 gravity-aligned bias.
  VioInitializer init(be_cfg);
  for (int i = 0; i < 120; ++i) {
    ImuSample s;
    s.timestamp_ns = static_cast<TimestampNs>(i) * 5'000'000LL;
    s.gyro_radps = true_bg;
    s.accel_mps2 = Vec3d(0.0, 0.0, kGravityMagnitude) + true_ba;
    init.AddImuSample(s);
  }
  const InitResult ir = init.TryInitialize();
  ASSERT_TRUE(ir.initialized);
  EXPECT_NEAR(ir.bias_init.accel.z(), true_ba.z(), 0.02);
  EXPECT_NEAR(ir.bias_init.gyro.y(), true_bg.y(), 1e-4);

  // 2) Roll smoothly to -90 deg (putting body Z along horizontal world Y) and translate slowly
  // while observing close-range 3D features — must NOT drift or run away!
  auto cam_l = CameraModel::Create(rig.left);
  auto cam_r = CameraModel::Create(rig.right);
  std::vector<Vec3d> world_pts;
  for (int ix = -4; ix <= 4; ++ix) {
    for (int iy = -3; iy <= 3; ++iy) {
      const double z = 0.8 + 0.15 * ((ix + iy) & 3);
      world_pts.emplace_back(0.22 * ix, 0.22 * iy, z);
    }
  }

  auto make_flow = [&](TimestampNs ts, const SE3d& t_wb, double med_flow) {
    OpticalFlowResult flow;
    flow.timestamp_ns = ts;
    flow.median_flow_px = med_flow;
    const SE3d t_wc0 = t_wb * rig.t_b_c0;
    const SE3d t_wc1 = t_wb * rig.t_b_c1;
    for (size_t i = 0; i < world_pts.size(); ++i) {
      Vec2d uvl, uvr;
      if (!cam_l->Project(t_wc0.inverse() * world_pts[i], &uvl) || !cam_l->InBounds(uvl, 8.0))
        continue;
      TrackedFeature f;
      f.id = static_cast<FeatureId>(i + 1);
      f.uv_left = uvl;
      if (cam_r->Project(t_wc1.inverse() * world_pts[i], &uvr) && cam_r->InBounds(uvr, 8.0)) {
        f.uv_right = uvr;
        f.has_right = true;
        ++flow.num_stereo_matches;
      }
      flow.features.push_back(f);
    }
    return flow;
  };

  SlidingWindowSmoother smoother(be_cfg, rig, imu_cfg);
  smoother.Initialize(0, ir.r_w_b_init, ir.bias_init, make_flow(0, SE3d(ir.r_w_b_init, Vec3d::Zero()), 0.0));

  constexpr double kDt = 0.05;
  const Vec3d g_w(0.0, 0.0, -kGravityMagnitude);
  VioEstimate last_est;
  double max_pos_err = 0.0;
  for (int k = 1; k <= 80; ++k) {
    const double t0 = (k - 1) * kDt;
    const double t1 = k * kDt;
    // Roll from 0 -> -90 deg over [0, 1.5s], then hold at -90 deg while oscillating gently.
    auto eval_pose = [&](double t, SE3d* t_wb, Vec3d* w_b, Vec3d* a_w) {
      const double roll = (t < 1.5) ? (-0.5 * M_PI * (t / 1.5)) : (-0.5 * M_PI);
      const double w_roll = (t < 1.5) ? (-0.5 * M_PI / 1.5) : 0.0;
      const double px = 0.06 * std::sin(1.5 * t);
      const double ax = -0.06 * 1.5 * 1.5 * std::sin(1.5 * t);
      *t_wb = SE3d(SO3d::rotX(roll), Vec3d(px, 0.0, 0.0));
      *w_b = Vec3d(w_roll, 0.0, 0.0);
      *a_w = Vec3d(ax, 0.0, 0.0);
    };

    std::vector<ImuSample> imu;
    for (int j = 1; j <= 10; ++j) {
      const double tj = t0 + kDt * (static_cast<double>(j) / 10.0);
      SE3d twb_j;
      Vec3d wb_j, aw_j;
      eval_pose(tj, &twb_j, &wb_j, &aw_j);
      ImuSample s;
      s.timestamp_ns = static_cast<TimestampNs>(std::llround(tj * kSecToNs));
      s.gyro_radps = wb_j + true_bg;
      s.accel_mps2 = twb_j.so3().inverse() * (aw_j - g_w) + true_ba;
      imu.push_back(s);
    }

    SE3d twb_end;
    Vec3d wb_end, aw_end;
    eval_pose(t1, &twb_end, &wb_end, &aw_end);
    const auto ts1 = static_cast<TimestampNs>(std::llround(t1 * kSecToNs));
    last_est = smoother.Update(make_flow(ts1, twb_end, 3.0), imu, std::nullopt);
    ASSERT_TRUE(last_est.valid_output);
    max_pos_err = std::max(max_pos_err, (last_est.t_w_b.translation() - twb_end.translation()).norm());
  }

  EXPECT_LT(max_pos_err, 0.12) << "Large MEMS accel bias caused drift/runaway during 90-deg roll";
  EXPECT_NEAR(last_est.bias.accel.z(), true_ba.z(), 0.25)
      << "Accel bias z was pulled away from true -1.20 m/s^2";
}

TEST(VioPipelineTest, SurvivesMidTrajectoryImpactAndBiasStepJump) {
  // Simulates a sudden 8g mechanical impact + permanent +0.55 m/s^2 accel bias step jump
  // mid-trajectory. With shock covariance inflation, IMU Huber robust kernel, and post-shock
  // bias random-walk relaxation, the sliding window must NOT diverge and must keep tracking
  // tightly without blacklisting static landmarks during the impact frame.
  BackendConfig be_cfg;
  be_cfg.use_imu = true;
  be_cfg.enable_zupt = false;
  be_cfg.window_size = 7;

  StereoRigConfig rig;
  rig.left.model = CameraModelType::kPinholeRadTan;
  rig.left.width = 640;
  rig.left.height = 400;
  rig.left.fx = 290.0;
  rig.left.fy = 290.0;
  rig.left.cx = 320.0;
  rig.left.cy = 200.0;
  rig.right = rig.left;
  rig.t_b_c0 = SE3d(SO3d(), Vec3d(-0.025, 0.0, 0.0));
  rig.t_b_c1 = SE3d(SO3d(), Vec3d(+0.025, 0.0, 0.0));

  ImuNoiseConfig imu_cfg;
  imu_cfg.gyro_noise_density = 0.00125;
  imu_cfg.accel_noise_density = 0.0135;
  imu_cfg.gyro_random_walk = 0.0009;
  imu_cfg.accel_random_walk = 0.0085;
  imu_cfg.nominal_rate_hz = 200.0;

  auto cam_l = CameraModel::Create(rig.left);
  auto cam_r = CameraModel::Create(rig.right);
  std::vector<Vec3d> world_pts;
  for (int ix = -4; ix <= 4; ++ix) {
    for (int iy = -3; iy <= 3; ++iy) {
      const double z = 1.2 + 0.25 * ((ix + iy) & 3);
      world_pts.emplace_back(0.30 * ix, 0.25 * iy, z);
    }
  }

  auto make_flow = [&](TimestampNs ts, const SE3d& t_wb) {
    OpticalFlowResult flow;
    flow.timestamp_ns = ts;
    flow.median_flow_px = 3.5;
    const SE3d t_wc0 = t_wb * rig.t_b_c0;
    const SE3d t_wc1 = t_wb * rig.t_b_c1;
    for (size_t i = 0; i < world_pts.size(); ++i) {
      Vec2d uvl, uvr;
      if (!cam_l->Project(t_wc0.inverse() * world_pts[i], &uvl) || !cam_l->InBounds(uvl, 8.0))
        continue;
      TrackedFeature f;
      f.id = static_cast<FeatureId>(i + 1);
      f.uv_left = uvl;
      if (cam_r->Project(t_wc1.inverse() * world_pts[i], &uvr) && cam_r->InBounds(uvr, 8.0)) {
        f.uv_right = uvr;
        f.has_right = true;
        ++flow.num_stereo_matches;
      }
      flow.features.push_back(f);
    }
    return flow;
  };

  auto eval_pose = [](double t, SE3d* t_wb, Vec3d* w_b, Vec3d* a_w) {
    const double px = 0.12 * std::sin(1.8 * t);
    const double py = 0.08 * std::sin(1.2 * t);
    const double yaw = 0.20 * std::sin(1.4 * t);
    const double roll = 0.18 * std::sin(1.1 * t);
    const double ax = -0.12 * 1.8 * 1.8 * std::sin(1.8 * t);
    const double ay = -0.08 * 1.2 * 1.2 * std::sin(1.2 * t);
    const SO3d r = SO3d::rotZ(yaw) * SO3d::rotX(roll);
    *t_wb = SE3d(r, Vec3d(px, py, 0.0));
    *a_w = Vec3d(ax, ay, 0.0);
    // Finite-difference angular velocity in body frame
    const double eps = 1e-5;
    const SO3d r_p = SO3d::rotZ(0.20 * std::sin(1.4 * (t + eps))) *
                     SO3d::rotX(0.18 * std::sin(1.1 * (t + eps)));
    *w_b = (r.inverse() * r_p).log() / eps;
  };

  SlidingWindowSmoother smoother(be_cfg, rig, imu_cfg);
  SE3d t0_wb;
  Vec3d w0, a0;
  eval_pose(0.0, &t0_wb, &w0, &a0);
  smoother.Initialize(0, t0_wb.so3(), ImuBias{}, make_flow(0, t0_wb));

  constexpr double kDt = 0.05;
  const Vec3d g_w(0.0, 0.0, -kGravityMagnitude);
  double max_err_after_shock = 0.0;
  VioEstimate last_est;
  for (int k = 1; k <= 60; ++k) {
    const double t0 = (k - 1) * kDt;
    const double t1 = k * kDt;
    std::vector<ImuSample> imu;
    for (int j = 1; j <= 10; ++j) {
      const double tj = t0 + kDt * (static_cast<double>(j) / 10.0);
      SE3d twb_j;
      Vec3d wb_j, aw_j;
      eval_pose(tj, &twb_j, &wb_j, &aw_j);
      ImuSample s;
      s.timestamp_ns = static_cast<TimestampNs>(std::llround(tj * kSecToNs));
      s.gyro_radps = wb_j;
      s.accel_mps2 = twb_j.so3().inverse() * (aw_j - g_w);
      // Frame 20: inject sharp 8g impact + parasitic gyro spike on samples 4..6,
      // followed by a permanent +0.55 m/s^2 accel bias step jump for k >= 20.
      if (k == 20 && j >= 4 && j <= 6) {
        s.accel_mps2 += Vec3d(60.0, -55.0, 30.0);
        s.gyro_radps += Vec3d(3.5, -2.5, 2.0);
      } else if (k >= 20) {
        s.accel_mps2 += Vec3d(0.45, -0.30, 0.15);
      }
      imu.push_back(s);
    }

    SE3d twb_end;
    Vec3d wb_end, aw_end;
    eval_pose(t1, &twb_end, &wb_end, &aw_end);
    const auto ts1 = static_cast<TimestampNs>(std::llround(t1 * kSecToNs));
    last_est = smoother.Update(make_flow(ts1, twb_end), imu, std::nullopt);
    ASSERT_TRUE(last_est.valid_output);
    if (k >= 20) {
      max_err_after_shock =
          std::max(max_err_after_shock, (last_est.t_w_b.translation() - twb_end.translation()).norm());
    }
  }

  EXPECT_LT(max_err_after_shock, 0.15)
      << "Mid-trajectory impact + bias step jump caused excessive drift: " << max_err_after_shock;
}

TEST(VioPipelineTest, RejectsRadialApproachingDynamicObjectWithoutYolo) {
  // Simulates a stationary camera observing 30 static background stereo points plus 8 foreground
  // dynamic points moving straight toward the camera along the optical axis (minimal 2D pixel
  // shift near image center, strong stereo depth change). Layer 2 depth-rate consistency must
  // detect and reject the approaching dynamic object without any semantic/YOLO detector.
  BackendConfig be_cfg;
  be_cfg.use_imu = true;
  be_cfg.enable_zupt = false;
  be_cfg.window_size = 6;

  StereoRigConfig rig;
  rig.left.model = CameraModelType::kPinholeRadTan;
  rig.left.width = 640;
  rig.left.height = 400;
  rig.left.fx = 290.0;
  rig.left.fy = 290.0;
  rig.left.cx = 320.0;
  rig.left.cy = 200.0;
  rig.right = rig.left;
  rig.t_b_c0 = SE3d(SO3d(), Vec3d(-0.025, 0.0, 0.0));
  rig.t_b_c1 = SE3d(SO3d(), Vec3d(+0.025, 0.0, 0.0));

  ImuNoiseConfig imu_cfg;
  imu_cfg.nominal_rate_hz = 200.0;
  auto cam_l = CameraModel::Create(rig.left);
  auto cam_r = CameraModel::Create(rig.right);

  std::vector<Vec3d> static_pts;
  for (int ix = -3; ix <= 3; ++ix) {
    for (int iy = -2; iy <= 2; ++iy) {
      if (ix == 0 && iy == 0) continue;
      static_pts.emplace_back(0.35 * ix, 0.30 * iy, 2.2);
    }
  }
  // 8 dynamic points tightly clustered near optical axis (cx, cy) moving radially toward camera.
  std::vector<Vec3d> dyn_pts;
  for (int i = 0; i < 8; ++i) {
    const double ang = 2.0 * M_PI * i / 8.0;
    dyn_pts.emplace_back(0.03 * std::cos(ang), 0.03 * std::sin(ang), 1.6);
  }

  auto make_flow = [&](int k) {
    OpticalFlowResult flow;
    flow.timestamp_ns = static_cast<TimestampNs>(k) * 50'000'000LL;
    flow.median_flow_px = 0.1;
    const SE3d t_wc0 = rig.t_b_c0;
    const SE3d t_wc1 = rig.t_b_c1;
    auto push_pt = [&](FeatureId id, const Vec3d& pw) {
      Vec2d uvl, uvr;
      if (!cam_l->Project(t_wc0.inverse() * pw, &uvl) || !cam_l->InBounds(uvl, 6.0)) return;
      TrackedFeature f;
      f.id = id;
      f.uv_left = uvl;
      if (cam_r->Project(t_wc1.inverse() * pw, &uvr) && cam_r->InBounds(uvr, 6.0)) {
        f.uv_right = uvr;
        f.has_right = true;
        ++flow.num_stereo_matches;
      }
      flow.features.push_back(f);
    };
    for (size_t i = 0; i < static_pts.size(); ++i) push_pt(static_cast<FeatureId>(i + 1), static_pts[i]);
    // After frame 2, dynamic points rush radially toward camera at -0.9 m/s along Z!
    const double dz = (k <= 2) ? 0.0 : (-0.045 * (k - 2));
    for (size_t i = 0; i < dyn_pts.size(); ++i) {
      Vec3d p = dyn_pts[i];
      p.z() = std::max(0.45, p.z() + dz);
      push_pt(static_cast<FeatureId>(1000 + i), p);
    }
    return flow;
  };

  SlidingWindowSmoother smoother(be_cfg, rig, imu_cfg);
  smoother.Initialize(0, SO3d(), ImuBias{}, make_flow(0));
  double max_pose_drift = 0.0;
  for (int k = 1; k <= 20; ++k) {
    std::vector<ImuSample> imu;
    for (int j = 1; j <= 10; ++j) {
      ImuSample s;
      s.timestamp_ns = (k - 1) * 50'000'000LL + j * 5'000'000LL;
      s.accel_mps2 = Vec3d(0.0, 0.0, kGravityMagnitude);
      s.gyro_radps = Vec3d::Zero();
      imu.push_back(s);
    }
    const auto est = smoother.Update(make_flow(k), imu, std::nullopt);
    ASSERT_TRUE(est.valid_output);
    max_pose_drift = std::max(max_pose_drift, est.t_w_b.translation().norm());
  }
  EXPECT_LT(max_pose_drift, 0.025)
      << "Radial approaching dynamic object pulled stationary pose: " << max_pose_drift << " m";
}

TEST(VioPipelineTest, ZaruDoesNotCorruptGyroBiasDuringHandheldMicroSway) {
  // Simulates a handheld pause where visual flow is tiny (< 0.4 px, triggering Tier-2 stationary)
  // while the user's hand gently drifts at 0.05 rad/s. ZARU must stay disabled during handheld
  // sway so b_g is NOT jammed to 0.05 rad/s (which would cause ~3 deg/s yaw drift once moving).
  BackendConfig be_cfg;
  be_cfg.use_imu = true;
  be_cfg.enable_zupt = true;
  be_cfg.window_size = 6;

  StereoRigConfig rig;
  rig.left.model = CameraModelType::kPinholeRadTan;
  rig.left.width = 640;
  rig.left.height = 400;
  rig.left.fx = 290.0;
  rig.left.fy = 290.0;
  rig.left.cx = 320.0;
  rig.left.cy = 200.0;
  rig.right = rig.left;
  rig.t_b_c0 = SE3d(SO3d(), Vec3d(-0.025, 0.0, 0.0));
  rig.t_b_c1 = SE3d(SO3d(), Vec3d(+0.025, 0.0, 0.0));

  ImuNoiseConfig imu_cfg;
  imu_cfg.nominal_rate_hz = 200.0;
  auto cam_l = CameraModel::Create(rig.left);
  auto cam_r = CameraModel::Create(rig.right);

  std::vector<Vec3d> world_pts;
  for (int ix = -4; ix <= 4; ++ix) {
    for (int iy = -3; iy <= 3; ++iy) {
      world_pts.emplace_back(0.35 * ix, 0.28 * iy, 2.0 + 0.2 * ((ix + iy) & 3));
    }
  }

  auto make_flow = [&](TimestampNs ts, const SE3d& t_wb, double median_flow_px, int age) {
    OpticalFlowResult flow;
    flow.timestamp_ns = ts;
    flow.median_flow_px = median_flow_px;
    const SE3d t_wc0 = t_wb * rig.t_b_c0;
    const SE3d t_wc1 = t_wb * rig.t_b_c1;
    for (size_t i = 0; i < world_pts.size(); ++i) {
      Vec2d uvl, uvr;
      if (!cam_l->Project(t_wc0.inverse() * world_pts[i], &uvl) || !cam_l->InBounds(uvl, 8.0))
        continue;
      TrackedFeature f;
      f.id = static_cast<FeatureId>(i + 1);
      f.age = age;
      f.uv_left = uvl;
      if (cam_r->Project(t_wc1.inverse() * world_pts[i], &uvr) && cam_r->InBounds(uvr, 8.0)) {
        f.uv_right = uvr;
        f.has_right = true;
        ++flow.num_stereo_matches;
      }
      flow.features.push_back(f);
    }
    return flow;
  };

  SlidingWindowSmoother smoother(be_cfg, rig, imu_cfg);
  smoother.Initialize(0, SO3d(), ImuBias{}, make_flow(0, SE3d(), 0.0, 1));

  constexpr double kDt = 0.05;
  const Vec3d g_w(0.0, 0.0, -kGravityMagnitude);
  SE3d t_wb;
  Vec3d v_w = Vec3d::Zero();
  double max_bg_err = 0.0;
  bool false_stationary_during_sway = false;
  for (int k = 1; k <= 30; ++k) {
    // Smooth accelerate (k=1..4) -> decelerate to stop (k=5..8) -> handheld slow sway (k=9..30).
    const bool moving_phase = (k <= 8);
    const Vec3d a_w = (k <= 4) ? Vec3d(0.4, 0.0, 0.0) : ((k <= 8) ? Vec3d(-0.4, 0.0, 0.0) : Vec3d::Zero());
    // Gentle handheld rotation (0.055 rad/s around Y) during frames 9..30 with tiny derotated flow.
    const Vec3d w_b = moving_phase ? Vec3d(0.0, 0.25, 0.0) : Vec3d(0.01, -0.055, 0.015);
    std::vector<ImuSample> imu;
    for (int j = 1; j <= 10; ++j) {
      const double step_dt = kDt / 10.0;
      t_wb.translation() += v_w * step_dt + 0.5 * a_w * step_dt * step_dt;
      v_w += a_w * step_dt;
      t_wb.so3() = t_wb.so3() * SO3d::exp(w_b * step_dt);
      ImuSample s;
      s.timestamp_ns = static_cast<TimestampNs>((k - 1) * 50'000'000LL + j * 5'000'000LL);
      s.gyro_radps = w_b;
      // Add slight handheld accel tremor (~0.08 m/s^2) on top of gravity + linear accel.
      const double tremor = moving_phase ? 0.0 : (0.08 * std::sin(2.0 * M_PI * j / 10.0));
      s.accel_mps2 = t_wb.so3().inverse() * (a_w - g_w) + Vec3d(tremor, -tremor, 0.0);
      imu.push_back(s);
    }
    const auto ts = static_cast<TimestampNs>(k) * 50'000'000LL;
    const auto est =
        smoother.Update(make_flow(ts, t_wb, moving_phase ? 3.0 : 0.30, k + 1), imu, std::nullopt);
    ASSERT_TRUE(est.valid_output);
    if (!moving_phase) {
      if (est.is_stationary) {
        false_stationary_during_sway = true;
      }
      max_bg_err = std::max(max_bg_err, est.bias.gyro.norm());
    }
  }
  EXPECT_FALSE(false_stationary_during_sway)
      << "Tier-2 stationary falsely triggered during 0.055 rad/s handheld sway";
  EXPECT_LT(max_bg_err, 0.010)
      << "Handheld slow sway corrupted gyro bias via ZARU/pose-lock: " << max_bg_err << " rad/s";
}

TEST(VioPipelineTest, ConingWhipWithBlurryVisualNoisePreservesGyroBiasAndYaw) {
  // Simulates sustained high-rate (~7 rad/s, high-G centrifugal shock) coning motion with
  // motion-blurred visual observations (asymmetric +3 px bias on half-cycle). Decoupled rotation
  // Huber + tight b_g anchor must prevent b_g from drifting into large yaw error.
  BackendConfig be_cfg;
  be_cfg.use_imu = true;
  be_cfg.enable_zupt = false;
  be_cfg.window_size = 7;

  StereoRigConfig rig;
  rig.left.model = CameraModelType::kPinholeRadTan;
  rig.left.width = 640;
  rig.left.height = 400;
  rig.left.fx = 290.0;
  rig.left.fy = 290.0;
  rig.left.cx = 320.0;
  rig.left.cy = 200.0;
  rig.right = rig.left;
  rig.t_b_c0 = SE3d(SO3d(), Vec3d(-0.025, 0.0, 0.0));
  rig.t_b_c1 = SE3d(SO3d(), Vec3d(+0.025, 0.0, 0.0));

  ImuNoiseConfig imu_cfg;
  imu_cfg.gyro_noise_density = 0.00125;
  imu_cfg.accel_noise_density = 0.0135;
  imu_cfg.gyro_random_walk = 0.00045;
  imu_cfg.accel_random_walk = 0.0028;
  imu_cfg.nominal_rate_hz = 200.0;

  auto cam_l = CameraModel::Create(rig.left);
  auto cam_r = CameraModel::Create(rig.right);
  std::vector<Vec3d> world_pts;
  for (int ix = -5; ix <= 5; ++ix) {
    for (int iy = -4; iy <= 4; ++iy) {
      world_pts.emplace_back(0.35 * ix, 0.30 * iy, 2.2 + 0.3 * ((ix + iy) & 3));
    }
  }

  auto eval_pose = [](double t, SE3d* t_wb, Vec3d* w_b, Vec3d* a_w) {
    // 1.3 Hz coning / circular wrist whip with ~40 deg amplitude (~7 rad/s peak angular rate)
    const double om = 2.0 * M_PI * 1.3;
    const double yaw = 0.55 * std::sin(om * t);
    const double pitch = 0.45 * std::cos(om * t) - 0.45;
    const double roll = 0.25 * std::sin(om * t);
    const double px = 0.06 * std::sin(om * t);
    const double py = 0.06 * std::cos(om * t) - 0.06;
    const SO3d r = SO3d::rotZ(yaw) * SO3d::rotY(pitch) * SO3d::rotX(roll);
    *t_wb = SE3d(r, Vec3d(px, py, 0.0));
    *a_w = Vec3d(-0.06 * om * om * std::sin(om * t), -0.06 * om * om * std::cos(om * t), 0.0);
    constexpr double kEps = 1e-5;
    const double t2 = t + kEps;
    const SO3d r2 = SO3d::rotZ(0.55 * std::sin(om * t2)) *
                    SO3d::rotY(0.45 * std::cos(om * t2) - 0.45) *
                    SO3d::rotX(0.25 * std::sin(om * t2));
    *w_b = (r.inverse() * r2).log() / kEps;
  };

  auto make_flow = [&](TimestampNs ts, const SE3d& t_wb, double blur_bias_px) {
    OpticalFlowResult flow;
    flow.timestamp_ns = ts;
    flow.median_flow_px = 12.0;
    const SE3d t_wc0 = t_wb * rig.t_b_c0;
    const SE3d t_wc1 = t_wb * rig.t_b_c1;
    for (size_t i = 0; i < world_pts.size(); ++i) {
      Vec2d uvl, uvr;
      if (!cam_l->Project(t_wc0.inverse() * world_pts[i], &uvl) || !cam_l->InBounds(uvl, 8.0))
        continue;
      TrackedFeature f;
      f.id = static_cast<FeatureId>(i + 1);
      f.age = 5;
      f.uv_left = uvl + Vec2d(blur_bias_px, 0.0);
      if (cam_r->Project(t_wc1.inverse() * world_pts[i], &uvr) && cam_r->InBounds(uvr, 8.0)) {
        f.uv_right = uvr + Vec2d(blur_bias_px, 0.0);
        f.has_right = true;
        ++flow.num_stereo_matches;
      }
      flow.features.push_back(f);
    }
    return flow;
  };

  SlidingWindowSmoother smoother(be_cfg, rig, imu_cfg);
  SE3d t0_wb;
  Vec3d w0, a0;
  eval_pose(0.0, &t0_wb, &w0, &a0);
  smoother.Initialize(0, t0_wb.so3(), ImuBias{}, make_flow(0, t0_wb, 0.0));

  constexpr double kDt = 0.05;
  const Vec3d g_w(0.0, 0.0, -kGravityMagnitude);
  double max_bg_norm = 0.0;
  double final_rot_err_deg = 0.0;
  for (int k = 1; k <= 60; ++k) {
    const double t0 = (k - 1) * kDt;
    const double t1 = k * kDt;
    std::vector<ImuSample> imu;
    for (int j = 1; j <= 10; ++j) {
      const double tj = t0 + kDt * (static_cast<double>(j) / 10.0);
      SE3d twb_j;
      Vec3d wb_j, aw_j;
      eval_pose(tj, &twb_j, &wb_j, &aw_j);
      ImuSample s;
      s.timestamp_ns = static_cast<TimestampNs>(std::llround(tj * kSecToNs));
      s.gyro_radps = wb_j;
      // Inject strong high-G linear shock vibrations (~36 m/s^2 peak) to trigger HasShock().
      const double vib = (j % 2 == 0) ? 28.0 : -28.0;
      s.accel_mps2 = twb_j.so3().inverse() * (aw_j - g_w) + Vec3d(vib, 0.0, 0.0);
      imu.push_back(s);
    }
    SE3d twb_end;
    Vec3d wb_end, aw_end;
    eval_pose(t1, &twb_end, &wb_end, &aw_end);
    const double blur_bias = (wb_end.z() > 0.0) ? 3.5 : 0.0;
    const auto ts1 = static_cast<TimestampNs>(std::llround(t1 * kSecToNs));
    const auto est = smoother.Update(make_flow(ts1, twb_end, blur_bias), imu, std::nullopt);
    ASSERT_TRUE(est.valid_output);
    max_bg_norm = std::max(max_bg_norm, est.bias.gyro.norm());
    if (k == 60) {
      final_rot_err_deg =
          (twb_end.so3().inverse() * est.t_w_b.so3()).log().norm() * (180.0 / M_PI);
    }
  }
  EXPECT_LT(max_bg_norm, 0.015) << "Coning whip + blur pulled b_g off-center: " << max_bg_norm;
  EXPECT_LT(final_rot_err_deg, 5.0)
      << "Coning whip + blur caused excessive orientation drift: " << final_rot_err_deg << " deg";
}

TEST(VioPipelineTest, RollingShutterRowConsistentProjectionBeatsGlobalShutterUnderFastMotion) {
  // Simulates a 30 ms rolling-shutter stereo camera (line_readout_time_s = 75 us/row, 400 rows)
  // undergoing brisk oscillatory rotation + translation (~4.5 rad/s peak). Each 3D point is
  // projected via fixed-point iteration at its exact row exposure time t_k + (v - v_mid)*t_line.
  // Verifies FAST-LIVO-RS style piecewise-linear row poses + endpoint Jacobian distribution
  // dramatically reduce pose error compared to treating the RS camera as global shutter.
  constexpr double kLineReadoutS = 7.5e-5;  // 400 rows * 75 us = 30 ms readout
  constexpr int kHeight = 400;
  constexpr double kVMid = 0.5 * (kHeight - 1);

  StereoRigConfig rig;
  rig.left.model = CameraModelType::kPinholeRadTan;
  rig.left.width = 640;
  rig.left.height = kHeight;
  rig.left.fx = 290.0;
  rig.left.fy = 290.0;
  rig.left.cx = 320.0;
  rig.left.cy = 200.0;
  rig.right = rig.left;
  rig.t_b_c0 = SE3d(SO3d(), Vec3d(-0.025, 0.0, 0.0));
  rig.t_b_c1 = SE3d(SO3d(), Vec3d(+0.025, 0.0, 0.0));

  ImuNoiseConfig imu_cfg;
  imu_cfg.gyro_noise_density = 0.0012;
  imu_cfg.accel_noise_density = 0.012;
  imu_cfg.gyro_random_walk = 0.0004;
  imu_cfg.accel_random_walk = 0.0025;
  imu_cfg.nominal_rate_hz = 200.0;

  auto cam_l = CameraModel::Create(rig.left);
  auto cam_r = CameraModel::Create(rig.right);
  std::vector<Vec3d> world_pts;
  for (int ix = -5; ix <= 5; ++ix) {
    for (int iy = -4; iy <= 4; ++iy) {
      world_pts.emplace_back(0.32 * ix, 0.28 * iy, 2.0 + 0.25 * ((ix + iy) & 3));
    }
  }

  auto eval_pose = [](double t, SE3d* t_wb, Vec3d* w_b, Vec3d* a_w) {
    const double om = 2.0 * M_PI * 0.9;
    const double yaw = 0.55 * std::sin(om * t);
    const double pitch = 0.25 * std::cos(om * t) - 0.25;
    const double px = 0.18 * std::sin(om * t);
    const double py = 0.10 * (1.0 - std::cos(om * t));
    const SO3d r = SO3d::rotZ(yaw) * SO3d::rotY(pitch);
    *t_wb = SE3d(r, Vec3d(px, py, 0.0));
    *a_w = Vec3d(-0.18 * om * om * std::sin(om * t), 0.10 * om * om * std::cos(om * t), 0.0);
    constexpr double kEps = 1e-5;
    const double t2 = t + kEps;
    const SO3d r2 = SO3d::rotZ(0.55 * std::sin(om * t2)) *
                    SO3d::rotY(0.25 * std::cos(om * t2) - 0.25);
    *w_b = (r.inverse() * r2).log() / kEps;
  };

  auto project_rs_gt = [&](double t_frame, const Vec3d& pw, const CameraModel& cam,
                           const SE3d& t_bc, Vec2d* uv_out) {
    double v = kVMid;
    Vec2d uv = Vec2d::Zero();
    for (int iter = 0; iter < 5; ++iter) {
      const double t_row = t_frame + (v - kVMid) * kLineReadoutS;
      SE3d twb;
      Vec3d wb, aw;
      eval_pose(t_row, &twb, &wb, &aw);
      const Vec3d pc = (twb * t_bc).inverse() * pw;
      if (pc.z() <= 0.15 || !cam.Project(pc, &uv)) return false;
      if (std::abs(uv.y() - v) < 1e-4) break;
      v = std::clamp(uv.y(), 0.0, static_cast<double>(kHeight - 1));
    }
    *uv_out = uv;
    return cam.InBounds(uv, 8.0);
  };

  auto make_rs_flow = [&](double t_frame, TimestampNs ts) {
    OpticalFlowResult flow;
    flow.timestamp_ns = ts;
    flow.median_flow_px = 6.0;
    for (size_t i = 0; i < world_pts.size(); ++i) {
      Vec2d uvl, uvr;
      if (!project_rs_gt(t_frame, world_pts[i], *cam_l, rig.t_b_c0, &uvl)) continue;
      TrackedFeature f;
      f.id = static_cast<FeatureId>(i + 1);
      f.age = 5;
      f.uv_left = uvl;
      if (project_rs_gt(t_frame, world_pts[i], *cam_r, rig.t_b_c1, &uvr)) {
        f.uv_right = uvr;
        f.has_right = true;
        ++flow.num_stereo_matches;
      }
      flow.features.push_back(f);
    }
    return flow;
  };

  auto run_trial = [&](double configured_line_readout_s) {
    StereoRigConfig trial_rig = rig;
    trial_rig.left.line_readout_time_s = configured_line_readout_s;
    trial_rig.right.line_readout_time_s = configured_line_readout_s;

    BackendConfig be_cfg;
    be_cfg.use_imu = true;
    be_cfg.enable_zupt = false;
    be_cfg.window_size = 7;

    SlidingWindowSmoother smoother(be_cfg, trial_rig, imu_cfg);
    SE3d t0_wb;
    Vec3d w0, a0;
    eval_pose(0.0, &t0_wb, &w0, &a0);
    smoother.Initialize(0, t0_wb.so3(), ImuBias{}, make_rs_flow(0.0, 0));

    constexpr double kDt = 0.05;
    const Vec3d g_w(0.0, 0.0, -kGravityMagnitude);
    double sum_pos_err = 0.0;
    double sum_rot_err_deg = 0.0;
    int count = 0;
    for (int k = 1; k <= 50; ++k) {
      const double t0 = (k - 1) * kDt;
      const double t1 = k * kDt;
      std::vector<ImuSample> imu;
      for (int j = 1; j <= 10; ++j) {
        const double tj = t0 + kDt * (static_cast<double>(j) / 10.0);
        SE3d twb_j;
        Vec3d wb_j, aw_j;
        eval_pose(tj, &twb_j, &wb_j, &aw_j);
        ImuSample s;
        s.timestamp_ns = static_cast<TimestampNs>(std::llround(tj * kSecToNs));
        s.gyro_radps = wb_j;
        s.accel_mps2 = twb_j.so3().inverse() * (aw_j - g_w);
        imu.push_back(s);
      }
      SE3d twb_end;
      Vec3d wb_end, aw_end;
      eval_pose(t1, &twb_end, &wb_end, &aw_end);
      const auto ts1 = static_cast<TimestampNs>(std::llround(t1 * kSecToNs));
      const auto est = smoother.Update(make_rs_flow(t1, ts1), imu, std::nullopt);
      EXPECT_TRUE(est.valid_output);
      if (k >= 10) {
        sum_pos_err += (est.t_w_b.translation() - twb_end.translation()).norm();
        sum_rot_err_deg +=
            (twb_end.so3().inverse() * est.t_w_b.so3()).log().norm() * (180.0 / M_PI);
        ++count;
      }
    }
    return std::pair<double, double>(sum_pos_err / count, sum_rot_err_deg / count);
  };

  const auto [gs_pos_m, gs_rot_deg] = run_trial(0.0);
  const auto [rs_pos_m, rs_rot_deg] = run_trial(kLineReadoutS);
  EXPECT_LT(rs_pos_m, 0.06) << "RS-aware mean position error too large: " << rs_pos_m << " m";
  EXPECT_LT(rs_rot_deg, 2.0) << "RS-aware mean rotation error too large: " << rs_rot_deg << " deg";
  EXPECT_LT(rs_pos_m, gs_pos_m * 0.75)
      << "RS modeling did not improve position over GS assumption (rs=" << rs_pos_m
      << " m vs gs=" << gs_pos_m << " m)";
}

TEST(VioPipelineTest, AdaptiveAccelerationExcitationMetricsTrackAngularAndLinearAccel) {
  ImuNoiseConfig noise;
  ImuBias bias;
  ImuPreintegrator calm(noise, bias);
  ImuPreintegrator dynamic_seg(noise, bias);
  constexpr double kDt = 0.005;
  for (int i = 0; i < 20; ++i) {
    calm.Integrate(Vec3d(0.2, 0.0, 0.0), Vec3d(0.0, 0.0, kGravityMagnitude),
                   Vec3d(0.2, 0.0, 0.0), Vec3d(0.0, 0.0, kGravityMagnitude), kDt);
    const double w0 = 0.2 * i;
    const double w1 = 0.2 * (i + 1);  // 40 rad/s^2 angular acceleration
    dynamic_seg.Integrate(Vec3d(0.0, w0, 0.0), Vec3d(8.0, 0.0, kGravityMagnitude),
                          Vec3d(0.0, w1, 0.0), Vec3d(8.0, 0.0, kGravityMagnitude), kDt);
  }
  EXPECT_LT(calm.AngAccelRms(), 0.1);
  EXPECT_LT(calm.LinAccelRms(), 0.1);
  EXPECT_GT(dynamic_seg.AngAccelRms(), 30.0);
  EXPECT_GT(dynamic_seg.LinAccelRms(), 2.5);
  EXPECT_NEAR(dynamic_seg.EndGyroBody().y(), 4.0, 1e-6);
}

TEST(VioPipelineTest, LocalMapMicroLoopFactorsConstrainDriftAndPreservePriorHealth) {
  StereoRigConfig rig;
  rig.left.model = CameraModelType::kPinholeRadTan;
  rig.left.width = 640;
  rig.left.height = 400;
  rig.left.fx = 320.0;
  rig.left.fy = 320.0;
  rig.left.cx = 320.0;
  rig.left.cy = 200.0;
  rig.left.distortion = {0.0, 0.0, 0.0, 0.0};
  rig.right = rig.left;

  Mat3d r_bc;
  r_bc << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  rig.t_b_c0 = SE3d(SO3d(r_bc), Vec3d(0.0, 0.04, 0.0));
  rig.t_b_c1 = SE3d(SO3d(r_bc), Vec3d(0.0, -0.04, 0.0));

  BackendConfig be_cfg;
  be_cfg.enable_lm = true;
  be_cfg.inverse_depth = true;
  be_cfg.fej = true;
  be_cfg.use_imu = true;
  be_cfg.window_size = 5;
  be_cfg.enable_zupt = false;
  be_cfg.enable_local_map_reproj = true;
  ImuNoiseConfig imu_cfg;

  const auto cam_l = CameraModel::Create(rig.left);
  const auto cam_r = CameraModel::Create(rig.right);

  std::mt19937 rng(9001);
  std::uniform_real_distribution<double> dx(1.8, 6.0), dy(-2.2, 2.2), dz(-1.0, 1.5);
  std::vector<Vec3d> world_pts;
  for (int i = 0; i < 140; ++i) {
    world_pts.emplace_back(dx(rng), dy(rng), dz(rng));
  }

  auto make_flow = [&](double t, TimestampNs ts_ns, double noise_sigma) {
    SE3d t_wb;
    Vec3d v_w, g_b, a_b;
    EvalGroundTruth(t, &t_wb, &v_w, &g_b, &a_b);
    const SE3d t_wc0 = t_wb * rig.t_b_c0;
    const SE3d t_wc1 = t_wb * rig.t_b_c1;
    std::normal_distribution<double> px_n(0.0, noise_sigma);
    OpticalFlowResult flow;
    flow.timestamp_ns = ts_ns;
    for (size_t i = 0; i < world_pts.size(); ++i) {
      Vec2d uv0, uv1;
      if (!cam_l->Project(t_wc0.inverse() * world_pts[i], &uv0) || !cam_l->InBounds(uv0, 10.0))
        continue;
      TrackedFeature f;
      f.id = static_cast<FeatureId>(i + 1);
      f.uv_left = uv0 + Vec2d(px_n(rng), px_n(rng));
      if (cam_r->Project(t_wc1.inverse() * world_pts[i], &uv1) && cam_r->InBounds(uv1, 10.0)) {
        f.uv_right = uv1 + Vec2d(px_n(rng), px_n(rng));
        f.has_right = true;
        ++flow.num_stereo_matches;
      }
      flow.features.push_back(f);
    }
    return flow;
  };

  SlidingWindowSmoother smoother(be_cfg, rig, imu_cfg);
  SE3d gt0;
  Vec3d v0, g0, a0;
  EvalGroundTruth(0.0, &gt0, &v0, &g0, &a0);
  smoother.Initialize(0, gt0.so3(), ImuBias{}, make_flow(0.0, 0, 0.2));

  // Maintain a gauge-consistent copy of ground-truth landmarks as local-map anchors.
  std::vector<Vec3d> gauge_pts = world_pts;
  Vec3d total_gauge_shift = Vec3d::Zero();
  double max_pos_err = 0.0;
  int total_injected = 0;

  for (int k = 1; k <= 20; ++k) {
    const double t_prev = (k - 1) * 0.1;
    const double t_curr = k * 0.1;
    std::vector<ImuSample> imus;
    for (int j = 0; j <= 20; ++j) {
      const double tj = t_prev + j * 0.005;
      SE3d gt_j;
      Vec3d vj, gj, aj;
      EvalGroundTruth(tj, &gt_j, &vj, &gj, &aj);
      ImuSample s;
      s.timestamp_ns = static_cast<TimestampNs>(std::llround(tj * kSecToNs));
      s.gyro_radps = gj;
      s.accel_mps2 = aj;
      imus.push_back(s);
    }
    const auto ts_curr = static_cast<TimestampNs>(std::llround(t_curr * kSecToNs));
    const auto flow = make_flow(t_curr, ts_curr, 0.4);

    // Build synthetic local-map observations from landmarks NOT currently active in the smoother.
    std::vector<LocalMapObservation> lmap_obs;
    if (k >= 6) {
      SE3d gt_curr;
      EvalGroundTruth(t_curr, &gt_curr, &v0, &g0, &a0);
      const SE3d t_wc0 = gt_curr * rig.t_b_c0;
      for (size_t i = 0; i < 16 && i < gauge_pts.size(); ++i) {
        const FeatureId synthetic_retired_id = static_cast<FeatureId>(50000 + i);
        Vec2d uv;
        if (cam_l->Project(t_wc0.inverse() * world_pts[i], &uv) && cam_l->InBounds(uv, 10.0)) {
          lmap_obs.push_back({synthetic_retired_id, gauge_pts[i], uv, 2.5});
        }
      }
    }

    const auto est = smoother.Update(flow, imus, std::nullopt, std::nullopt, false, lmap_obs);
    ASSERT_TRUE(est.valid_output);
    EXPECT_EQ(est.local_map_matches, static_cast<int>(lmap_obs.size()));
    total_injected += est.local_map_matches;

    const Vec3d dp_gauge = smoother.ConsumeLastGaugeShift();
    total_gauge_shift += dp_gauge;
    if (dp_gauge.squaredNorm() > 0.0) {
      for (auto& p : gauge_pts) p -= dp_gauge;
    }

    const SafetyGuardConfig guard;
    std::string reason;
    ASSERT_TRUE(SafetyGuard::IsValidCovariance(est.pose_covariance, guard.min_cov_diag,
                                               guard.max_cov_asymmetry, &reason))
        << reason;

    SE3d gt_curr;
    EvalGroundTruth(t_curr, &gt_curr, &v0, &g0, &a0);
    const Vec3d gt_in_gauge = gt_curr.translation() - total_gauge_shift;
    max_pos_err = std::max(max_pos_err, (est.t_w_b.translation() - gt_in_gauge).norm());
  }

  EXPECT_GT(total_injected, 80);
  EXPECT_LT(max_pos_err, 0.06) << "Local-map constrained max 3D position error: " << max_pos_err;
}

TEST(VioPipelineTest, StereoInertialVioLocalMapMicroLoopFiresOnRevisit) {
  // Full end-to-end StereoInertialVio test on synthetic textured stereo walls:
  // 1) Initialize stationary looking at wall A (t = 0..0.4s),
  // 2) Sweep sideways (+1.4 m) over 2.4 s so wall A landmarks exit FOV and get marginalized into
  //    the short-term local map cache,
  // 3) Sweep back to wall A over 2.4 s and verify QueryLocalMapMicroLoop matches retired Host
  //    templates via SE(2) alignment + PnP RANSAC!
  VioConfig cfg;
  cfg.rig.left.model = CameraModelType::kPinholeRadTan;
  cfg.rig.left.width = 320;
  cfg.rig.left.height = 200;
  cfg.rig.left.fx = 220.0;
  cfg.rig.left.fy = 220.0;
  cfg.rig.left.cx = 160.0;
  cfg.rig.left.cy = 100.0;
  cfg.rig.left.distortion = {0.0, 0.0, 0.0, 0.0};
  cfg.rig.right = cfg.rig.left;

  // Optical Z forward (+X body), optical X right (-Y body), optical Y down (-Z body).
  Mat3d r_bc;
  r_bc << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  cfg.rig.t_b_c0 = SE3d(SO3d(r_bc), Vec3d(0.0, 0.04, 0.0));
  cfg.rig.t_b_c1 = SE3d(SO3d(r_bc), Vec3d(0.0, -0.04, 0.0));

  cfg.frontend.max_features = 120;
  cfg.frontend.min_feature_dist_px = 14;
  cfg.frontend.enable_host_anchored_klt = true;
  cfg.frontend.enable_hybrid_frontend = false;
  cfg.backend.enable_lm = true;
  cfg.backend.inverse_depth = true;
  cfg.backend.fej = true;
  cfg.backend.window_size = 5;
  cfg.backend.enable_zupt = false;
  cfg.backend.enable_local_map_reproj = true;
  cfg.backend.local_map_max_kf_age = 60;
  cfg.backend.local_map_min_zncc = 0.78;
  cfg.loop_closure.enabled = false;
  cfg.edge_aligner.mode = EdgeAlignerMode::kOff;
  cfg.backend.init_min_imu_samples = 20;
  cfg.backend.init_stationary_s = 0.2;

  // Build a high-contrast synthetic 3D planar scene at X_w = 2.5 m spanning Y_w in [-3.5, +1.5],
  // Z_w in [-1.5, +1.5], with distinct multi-scale corner/dot features at unique positions.
  constexpr double kWallX = 2.5;
  constexpr int kTexW = 1600;
  constexpr int kTexH = 960;
  constexpr double kYMin = -3.5;
  constexpr double kYMax = 1.5;
  constexpr double kZMin = -1.5;
  constexpr double kZMax = 1.5;
  cv::Mat wall_tex(kTexH, kTexW, CV_8UC1, cv::Scalar(128));
  std::mt19937 tex_rng(20261210);
  std::uniform_int_distribution<int> rx(24, kTexW - 25);
  std::uniform_int_distribution<int> ry(24, kTexH - 25);
  std::uniform_int_distribution<int> rsz(5, 11);
  std::uniform_int_distribution<int> rcol(0, 1);
  for (int i = 0; i < 650; ++i) {
    const int x = rx(tex_rng);
    const int y = ry(tex_rng);
    const int s = rsz(tex_rng);
    const int c = rcol(tex_rng) ? 235 : 25;
    cv::rectangle(wall_tex, cv::Point(x - s, y - s), cv::Point(x + s, y + s), cv::Scalar(c), -1);
    cv::rectangle(wall_tex, cv::Point(x - s, y - s), cv::Point(x, y), cv::Scalar(260 - c), -1);
  }
  cv::GaussianBlur(wall_tex, wall_tex, cv::Size(3, 3), 0.7);

  auto render_cam = [&](const SE3d& t_wc) {
    cv::Mat img(cfg.rig.left.height, cfg.rig.left.width, CV_8UC1, cv::Scalar(128));
    const Mat3d r_wc = t_wc.so3().matrix();
    const Vec3d p_wc = t_wc.translation();
    const double fx = cfg.rig.left.fx;
    const double fy = cfg.rig.left.fy;
    const double cx = cfg.rig.left.cx;
    const double cy = cfg.rig.left.cy;
    for (int v = 0; v < img.rows; ++v) {
      auto* row = img.ptr<uint8_t>(v);
      const double yc = (static_cast<double>(v) - cy) / fy;
      for (int u = 0; u < img.cols; ++u) {
        const double xc = (static_cast<double>(u) - cx) / fx;
        const Vec3d dir_w = r_wc * Vec3d(xc, yc, 1.0);
        if (dir_w.x() <= 1e-4) continue;
        const double lam = (kWallX - p_wc.x()) / dir_w.x();
        if (lam <= 0.1) continue;
        const Vec3d pw = p_wc + lam * dir_w;
        const double tx = (pw.y() - kYMin) / (kYMax - kYMin) * (kTexW - 1);
        const double ty = (pw.z() - kZMin) / (kZMax - kZMin) * (kTexH - 1);
        if (tx >= 1.0 && tx < kTexW - 2 && ty >= 1.0 && ty < kTexH - 2) {
          const int x0 = static_cast<int>(tx);
          const int y0 = static_cast<int>(ty);
          const double ax = tx - x0;
          const double ay = ty - y0;
          const double v00 = wall_tex.at<uint8_t>(y0, x0);
          const double v10 = wall_tex.at<uint8_t>(y0, x0 + 1);
          const double v01 = wall_tex.at<uint8_t>(y0 + 1, x0);
          const double v11 = wall_tex.at<uint8_t>(y0 + 1, x0 + 1);
          const double val =
              (1 - ay) * ((1 - ax) * v00 + ax * v10) + ay * ((1 - ax) * v01 + ax * v11);
          row[u] = static_cast<uint8_t>(std::clamp(std::lround(val), 0L, 255L));
        }
      }
    }
    return img;
  };

  // Smooth lateral round-trip trajectory: stay stationary at y=0 for t in [0, 0.6], then sweep to
  // y=-2.2 m (completely leaving initial FOV at wall X=2.5m) and return smoothly to y=0 at t=4.6s!
  auto eval_sweep = [](double t, SE3d* t_wb, Vec3d* a_w) {
    double y = 0.0;
    double ay = 0.0;
    if (t > 0.6 && t < 4.6) {
      const double tau = t - 0.6;
      constexpr double kPeriod = 4.0;
      const double w = 2.0 * M_PI / kPeriod;
      y = -1.1 * (1.0 - std::cos(w * tau));  // 0 -> -2.2 m at t=2.6s -> 0 m at t=4.6s
      ay = -1.1 * w * w * std::cos(w * tau);
    }
    *t_wb = SE3d(SO3d(), Vec3d(0.0, y, 0.0));
    *a_w = Vec3d(0.0, ay, 0.0);
  };

  StereoInertialVio vio(cfg);
  const Vec3d g_w(0.0, 0.0, -kGravityMagnitude);
  constexpr double kFrameDt = 0.1;  // 10 Hz -> 49 frames over 4.8 s
  constexpr double kImuDt = 0.005;  // 200 Hz IMU

  int total_lmap_matches = 0;
  int lmap_frames = 0;
  Vec3d start_pos = Vec3d::Zero();
  bool has_start_pos = false;
  double return_pos_err = 999.0;

  for (int k = 0; k <= 48; ++k) {
    const double t_curr = k * kFrameDt;
    if (k > 0) {
      const double t_prev = (k - 1) * kFrameDt;
      for (int j = 1; j <= 20; ++j) {
        const double tj = t_prev + j * kImuDt;
        SE3d twb_j;
        Vec3d aw_j;
        eval_sweep(tj, &twb_j, &aw_j);
        ImuSample s;
        s.timestamp_ns = static_cast<TimestampNs>(std::llround(tj * kSecToNs));
        s.gyro_radps = Vec3d::Zero();
        s.accel_mps2 = twb_j.so3().inverse() * (aw_j - g_w);
        vio.PushImu(s);
      }
    } else {
      for (int j = 0; j < 25; ++j) {
        ImuSample s;
        s.timestamp_ns = static_cast<TimestampNs>(j * 1'000'000LL) - 25'000'000LL;
        s.gyro_radps = Vec3d::Zero();
        s.accel_mps2 = Vec3d(0.0, 0.0, kGravityMagnitude);
        vio.PushImu(s);
      }
    }

    SE3d twb;
    Vec3d aw;
    eval_sweep(t_curr, &twb, &aw);
    StereoFrame sf;
    sf.timestamp_ns = static_cast<TimestampNs>(std::llround(t_curr * kSecToNs));
    sf.left_gray = render_cam(twb * cfg.rig.t_b_c0);
    sf.right_gray = render_cam(twb * cfg.rig.t_b_c1);
    const VioEstimate est = vio.PushStereo(sf);

    if (k >= 6) {
      ASSERT_TRUE(est.valid_output) << "Frame " << k << " lost tracking";
      if (!has_start_pos) {
        start_pos = est.t_w_b.translation();
        has_start_pos = true;
      }
    }
    if (est.local_map_matches > 0) {
      ++lmap_frames;
      total_lmap_matches += est.local_map_matches;
    }
    if (k == 46) {
      return_pos_err = (est.t_w_b.translation() - start_pos).norm();
    }
  }

  EXPECT_GT(lmap_frames, 0) << "Local map micro-loop never fired during revisit!";
  EXPECT_GT(total_lmap_matches, 6) << "Too few local map micro-loop matches: " << total_lmap_matches;
  EXPECT_LT(return_pos_err, 0.10) << "Round-trip revisit position error: " << return_pos_err << " m";
}

}  // namespace
}  // namespace r680_vio
