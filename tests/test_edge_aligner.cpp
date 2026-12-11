#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <opencv2/imgproc.hpp>

#include "r680_vio/frontend/edge_aligner.hpp"
#include "r680_vio/vio_system.hpp"

namespace r680_vio {
namespace {

struct SyntheticWireframe {
  std::vector<Vec3d> edge_points_world;
};

// Creates a realistic 3D indoor wireframe (doorframe, desk, shelves, wall posters) at 2.0-4.5 m
// depth.
SyntheticWireframe MakeIndoorScene() {
  SyntheticWireframe scene;
  auto add_rect = [&](const Vec3d& center, double w, double h, int steps_x, int steps_y) {
    for (int i = 0; i <= steps_x; ++i) {
      const double u = -0.5 * w + w * (static_cast<double>(i) / steps_x);
      scene.edge_points_world.emplace_back(center.x() + u, center.y() - 0.5 * h, center.z());
      scene.edge_points_world.emplace_back(center.x() + u, center.y() + 0.5 * h, center.z());
    }
    for (int j = 1; j < steps_y; ++j) {
      const double v = -0.5 * h + h * (static_cast<double>(j) / steps_y);
      scene.edge_points_world.emplace_back(center.x() - 0.5 * w, center.y() + v, center.z());
      scene.edge_points_world.emplace_back(center.x() + 0.5 * w, center.y() + v, center.z());
    }
  };

  add_rect(Vec3d(-0.85, -0.35, 2.2), 0.6, 0.8, 30, 35);
  add_rect(Vec3d(0.75, 0.25, 2.6), 0.7, 0.6, 32, 24);
  add_rect(Vec3d(0.0, -0.55, 3.2), 0.7, 0.5, 30, 22);
  add_rect(Vec3d(-0.25, 0.55, 2.0), 0.5, 0.4, 20, 16);
  add_rect(Vec3d(0.95, -0.45, 3.0), 0.5, 0.6, 20, 24);
  return scene;
}

// Renders filled 3D rectangles into a camera view under arbitrary illumination (brightness,
// spotlight, or complete contrast polarity flip simulating nighttime room lights turning on/off).
cv::Mat RenderTargetImage(const CameraModel& cam, const SE3d& t_target_world, double gain,
                          double offset, bool invert_polarity, bool add_spotlight) {
  cv::Mat img(cam.Height(), cam.Width(), CV_8UC1, cv::Scalar(40));

  auto draw_rect = [&](const Vec3d& center, double w, double h, int intensity) {
    // Sample polygon boundary densely so straight 3D edges curve properly under DoubleSphere
    // fisheye.
    std::vector<cv::Point> poly;
    auto push_seg = [&](const Vec3d& a, const Vec3d& b) {
      constexpr int kSegs = 16;
      for (int i = 0; i < kSegs; ++i) {
        const double alpha = static_cast<double>(i) / kSegs;
        const Vec3d pt = (1.0 - alpha) * a + alpha * b;
        Vec2d uv;
        if (cam.Project(t_target_world * pt, &uv)) {
          poly.emplace_back(static_cast<int>(std::lround(uv.x())),
                            static_cast<int>(std::lround(uv.y())));
        }
      }
    };
    const Vec3d c0(center.x() - 0.5 * w, center.y() - 0.5 * h, center.z());
    const Vec3d c1(center.x() + 0.5 * w, center.y() - 0.5 * h, center.z());
    const Vec3d c2(center.x() + 0.5 * w, center.y() + 0.5 * h, center.z());
    const Vec3d c3(center.x() - 0.5 * w, center.y() + 0.5 * h, center.z());
    push_seg(c0, c1);
    push_seg(c1, c2);
    push_seg(c2, c3);
    push_seg(c3, c0);
    if (poly.size() >= 16) {
      cv::fillPoly(img, std::vector<std::vector<cv::Point>>{poly}, cv::Scalar(intensity));
    }
  };

  draw_rect(Vec3d(-0.85, -0.35, 2.2), 0.6, 0.8, 190);
  draw_rect(Vec3d(0.75, 0.25, 2.6), 0.7, 0.6, 175);
  draw_rect(Vec3d(0.0, -0.55, 3.2), 0.7, 0.5, 210);
  draw_rect(Vec3d(-0.25, 0.55, 2.0), 0.5, 0.4, 160);
  draw_rect(Vec3d(0.95, -0.45, 3.0), 0.5, 0.6, 200);

  // Apply dynamic illumination distortion (light switch off / spotlight / polarity inversion).
  for (int y = 0; y < img.rows; ++y) {
    uint8_t* row = img.ptr<uint8_t>(y);
    for (int x = 0; x < img.cols; ++x) {
      double v = static_cast<double>(row[x]);
      if (invert_polarity) {
        v = 255.0 - v;
      }
      if (add_spotlight) {
        const double dx = static_cast<double>(x - img.cols / 3) / 140.0;
        const double dy = static_cast<double>(y - img.rows / 3) / 120.0;
        v += 85.0 * std::exp(-0.5 * (dx * dx + dy * dy));
      }
      v = std::clamp(v * gain + offset, 0.0, 255.0);
      row[x] = static_cast<uint8_t>(std::lround(v));
    }
  }
  return img;
}

TEST(EdgeAlignerTest, ConvergesUnderExtremeLightSwitchAndPolarityInversion) {
  CameraIntrinsics intr;
  intr.model = CameraModelType::kDoubleSphere;  // Verify directly with OV9281 fisheye model!
  intr.width = 640;
  intr.height = 400;
  intr.fx = 280.0;
  intr.fy = 280.0;
  intr.cx = 320.0;
  intr.cy = 200.0;
  intr.distortion = {-0.15, 0.55};

  const auto cam = CameraModel::Create(intr);
  const auto scene = MakeIndoorScene();

  // True 6DoF camera motion between reference and target frames (~10 cm translation, ~5 deg rot).
  const SE3d t_target_ref_gt(SO3d::exp(Vec3d(0.04, -0.06, 0.05)), Vec3d(0.08, -0.05, 0.04));

  EdgeAlignerConfig cfg;
  cfg.pyramid_levels = 3;
  cfg.adaptive_edge_threshold = true;
  DirectEdgeAligner aligner(cfg, intr);

  struct LightingCase {
    const char* name;
    double gain;
    double offset;
    bool invert;
    bool spotlight;
  };
  const std::vector<LightingCase> cases = {
      {"normal_light", 1.0, 0.0, false, false},
      {"lights_switched_off_dim_spotlight", 0.22, 5.0, false, true},
      {"full_contrast_polarity_inversion", 0.85, 10.0, true, true},
  };

  for (const auto& c : cases) {
    const cv::Mat target =
        RenderTargetImage(*cam, t_target_ref_gt, c.gain, c.offset, c.invert, c.spotlight);

    // Start optimization from identity pose (large initial pixel error across the frame).
    const auto res = aligner.Align(scene.edge_points_world, target, SE3d());
    ASSERT_TRUE(res.converged) << "Case failed to converge: " << c.name
                               << ", mean_dt_px=" << res.mean_dt_error_px;

    const SE3d err = t_target_ref_gt.inverse() * res.t_target_ref;
    const double trans_err_m = err.translation().norm();
    const double rot_err_deg = err.so3().log().norm() * 180.0 / std::numbers::pi;
    EXPECT_LT(trans_err_m, 0.025) << "Case " << c.name << " trans_err=" << trans_err_m;
    EXPECT_LT(rot_err_deg, 0.8) << "Case " << c.name << " rot_err_deg=" << rot_err_deg;
    EXPECT_LT(res.mean_dt_error_px, 1.0) << "Case " << c.name;
  }
}

TEST(EdgeAlignerTest, WhitensTransportedAnisotropicCovariance) {
  EdgeAlignmentResult result;
  result.converged = true;
  result.mean_dt_error_px = 2;
  result.covariance.diagonal() << 0.1, 2.0, 0.3, 0.4, 0.05, 0.06;
  result.t_target_ref = SE3d(SO3d::exp(Vec3d(0.3, 0.1, -0.4)), Vec3d(.2, .1, -.1));
  SE3d rig(SO3d::exp(Vec3d(-.2, .4, .1)), Vec3d(.2, .01, -.05));
  const SE3d nominal = rig * result.t_target_ref.inverse() * rig.inverse();
  Mat6d jacobian;
  for (int col = 0; col < 6; ++col) {
    Vec6d perturbation = Vec6d::Zero();
    perturbation[col] = 1e-6;
    auto perturbed =
        rig * (SE3d::exp(perturbation) * result.t_target_ref).inverse() * rig.inverse();
    jacobian.col(col).head<3>() = (perturbed.translation() - nominal.translation()) / 1e-6;
    jacobian.col(col).tail<3>() = (nominal.so3().inverse() * perturbed.so3()).log() / 1e-6;
  }
  EdgeAlignerConfig config;
  Mat6d cov = 4 * jacobian * result.covariance * jacobian.transpose();
  cov.diagonal().head<3>().array() += std::pow(config.pose_trans_sigma_m, 2);
  cov.diagonal().tail<3>().array() += std::pow(config.pose_rot_sigma_rad, 2);
  Mat6d white;
  ASSERT_TRUE(EdgeSqrtInformation(result, rig, config, &white));
  EXPECT_LT((white * cov * white.transpose() - Mat6d::Identity()).norm(), 1e-5);
  result.covariance(0, 0) = -100;
  EXPECT_FALSE(EdgeSqrtInformation(result, rig, config, &white));
}

void CheckLightSwitchSequence(bool phase3) {
  // Full StereoInertialVio test: 7-keyframe sliding window, NO loop closure,
  // violent room light switching (ON -> 0.22x OFF+spotlight -> Polarity Inverted -> ON -> OFF).
  VioConfig cfg;
  cfg.rig.left.model = CameraModelType::kDoubleSphere;
  cfg.rig.left.width = 640;
  cfg.rig.left.height = 400;
  cfg.rig.left.fx = 280.0;
  cfg.rig.left.fy = 280.0;
  cfg.rig.left.cx = 320.0;
  cfg.rig.left.cy = 200.0;
  cfg.rig.left.distortion = {-0.15, 0.55};
  cfg.rig.right = cfg.rig.left;

  // Body frame aligned with left camera frame for clean analytic ground-truth motion;
  // right camera shifted +80 mm along +X (stereo baseline).
  cfg.rig.t_b_c0 = SE3d(SO3d(), Vec3d::Zero());
  cfg.rig.t_b_c1 = SE3d(SO3d(), Vec3d(0.08, 0.0, 0.0));

  cfg.backend.use_imu = true;
  cfg.backend.window_size = 7;
  cfg.backend.init_stationary_s = 0.2;
  cfg.backend.init_min_imu_samples = 20;
  cfg.edge_aligner.mode = EdgeAlignerMode::kAdaptiveFallback;
  cfg.edge_aligner.illum_jump_ratio = 0.15;

  const auto cam_l = CameraModel::Create(cfg.rig.left);
  const auto cam_r = CameraModel::Create(cfg.rig.right);
  cfg.edge_aligner.hessian_weight = phase3;
  cfg.backend.fej = phase3;
  cfg.backend.estimate_td = phase3;
  StereoInertialVio vio(cfg);
  std::unique_ptr<StereoInertialVio> shifted;
  constexpr TimestampNs clock_shift = 10'000'000;
  if (phase3) {
    cfg.rig.cam_imu_time_offset_s = NsToSec(clock_shift);
    shifted = std::make_unique<StereoInertialVio>(cfg);
  }
  auto push_imu = [&](ImuSample sample) {
    vio.PushImu(sample);
    if (shifted) {
      sample.timestamp_ns += clock_shift;
      shifted->PushImu(sample);
    }
  };

  // Feed 0.25 s of stationary IMU samples (world gravity along -Z) for VIO initialization.
  const Vec3d g_w(0.0, 0.0, -kGravityMagnitude);
  for (int i = 0; i <= 50; ++i) {
    ImuSample s;
    s.timestamp_ns = static_cast<TimestampNs>(i * 5'000'000LL);
    s.gyro_radps = Vec3d::Zero();
    s.accel_mps2 = -g_w;
    push_imu(s);
  }

  struct LightSchedule {
    double gain;
    double offset;
    bool invert;
    bool spotlight;
  };
  const std::vector<LightSchedule> lights = {
      {1.0, 0.0, false, false},   // Frame 0: lights ON
      {0.22, 5.0, false, true},   // Frame 1: lights OFF + spotlight
      {0.85, 10.0, true, true},   // Frame 2: full contrast inversion!
      {1.0, 0.0, false, false},   // Frame 3: lights ON
      {0.25, 5.0, false, true},   // Frame 4: lights OFF
      {0.90, 10.0, true, false},  // Frame 5: inverted
      {1.0, 0.0, false, false},   // Frame 6: lights ON
      {0.22, 5.0, false, true},   // Frame 7: lights OFF
      {1.0, 0.0, false, false},   // Frame 8: lights ON
      {0.85, 10.0, true, true},  // Frame 9: inverted (past 7-KF window -> triggers marginalization)
  };

  int edge_triggered_count = 0;
  double max_pos_err = 0.0;
  double max_rot_err_deg = 0.0;

  for (size_t k = 0; k < lights.size(); ++k) {
    const double s = static_cast<double>(k);
    const double t_frame = 0.25 + 0.1 * s;
    const Vec3d omega_const(0.08, -0.12, 0.10);  // rad/s
    const Vec3d accel_w(0.45, -0.20, 0.25);      // m/s^2 (starts smoothly from v=0)
    const auto eval_gt = [&](double t) {
      const double dt = std::max(0.0, t - 0.25);
      return SE3d(SO3d::exp(omega_const * dt), 0.5 * accel_w * dt * dt);
    };

    if (k > 0) {
      const double t_prev = 0.25 + 0.1 * static_cast<double>(k - 1);
      for (int j = 1; j <= 20; ++j) {
        const double tj = t_prev + 0.005 * j;
        const SE3d gt_j = eval_gt(tj);
        ImuSample imu;
        imu.timestamp_ns = static_cast<TimestampNs>(std::llround(tj * kSecToNs));
        imu.gyro_radps = omega_const;
        imu.accel_mps2 = gt_j.so3().inverse() * (accel_w - g_w);
        push_imu(imu);
        if (shifted && j % 2 == 0) {
          // Query off the 200 Hz sample grid, at 100 Hz between stereo frames.
          const auto stamp = imu.timestamp_ns - 1'000'000;
          const auto pred = vio.PredictOdometry(stamp);
          const auto other = shifted->PredictOdometry(stamp);
          ASSERT_TRUE(pred && other);
          EXPECT_EQ(pred->timestamp_ns, stamp);
          EXPECT_LT((pred->t_w_b.inverse() * other->t_w_b).log().norm(), 1e-8);
          const SE3d err = eval_gt(NsToSec(stamp)).inverse() * pred->t_w_b;
          EXPECT_LT(err.translation().norm(), 0.05);
          EXPECT_LT(err.so3().log().norm(), 0.8 * std::numbers::pi / 180.0);
          EXPECT_FALSE(vio.PredictOdometry(imu.timestamp_ns + 1));
        }
      }
    }

    const SE3d t_w_b_gt = eval_gt(t_frame);
    const SE3d t_c0_w = (t_w_b_gt * cfg.rig.t_b_c0).inverse();
    const SE3d t_c1_w = (t_w_b_gt * cfg.rig.t_b_c1).inverse();

    StereoFrame frame;
    frame.timestamp_ns = static_cast<TimestampNs>(std::llround(t_frame * kSecToNs));
    frame.left_gray = RenderTargetImage(*cam_l, t_c0_w, lights[k].gain, lights[k].offset,
                                        lights[k].invert, lights[k].spotlight);
    frame.right_gray = RenderTargetImage(*cam_r, t_c1_w, lights[k].gain, lights[k].offset,
                                         lights[k].invert, lights[k].spotlight);

    const auto est = vio.PushStereo(frame);
    if (shifted) {
      const auto aligned = shifted->PushStereo(frame);
      ASSERT_EQ(aligned.valid_output, est.valid_output);
      EXPECT_LT((est.t_w_b.inverse() * aligned.t_w_b).log().norm(), 1e-8);
      EXPECT_NEAR(est.td_correction_s, aligned.td_correction_s, 1e-10);
    }
    ASSERT_TRUE(est.valid_output) << "Tracking lost at frame " << k
                                  << ", status=" << ToString(est.status);
    if (k > 0 && est.edge_aligned) {
      ++edge_triggered_count;
    }

    const SE3d err = t_w_b_gt.inverse() * est.t_w_b;
    max_pos_err = std::max(max_pos_err, err.translation().norm());
    max_rot_err_deg = std::max(max_rot_err_deg, err.so3().log().norm() * 180.0 / std::numbers::pi);
  }

  if (shifted) {
    const auto anchor = vio.LatestEstimate();
    const auto pred = vio.PredictOdometry(anchor.timestamp_ns);
    ASSERT_TRUE(pred);
    EXPECT_LT((pred->t_w_b.inverse() * anchor.t_w_b).log().norm(), 1e-12);
    EXPECT_FALSE(vio.PredictOdometry(anchor.timestamp_ns - 1));
    vio.Reset();
    EXPECT_FALSE(vio.PredictOdometry(anchor.timestamp_ns));
  }
  EXPECT_GE(edge_triggered_count, 5) << "Adaptive DT edge fallback should fire on light switches";
  EXPECT_LT(max_pos_err, 0.05) << "Max 3D pose error across 10 light-switching frames: "
                               << max_pos_err << " m";
  EXPECT_LT(max_rot_err_deg, 0.8) << "Max attitude error: " << max_rot_err_deg << " deg";
}

TEST(EdgeAlignerTest, LightSwitchSevenKeyframeEndToEnd) {
  CheckLightSwitchSequence(false);
}

TEST(EdgeAlignerTest, HessianEdgesAndOnlineTimingRespectTheCalibratedClock) {
  CheckLightSwitchSequence(true);
}

}  // namespace
}  // namespace r680_vio
