#include <gtest/gtest.h>

#include <cmath>
#include <opencv2/imgproc.hpp>

#include "r680_vio/frontend/optical_flow.hpp"

namespace r680_vio {
namespace {

cv::Mat MakeTexturedImage(int w, int h, double shift_x, double shift_y, double gain = 1.0) {
  cv::Mat img(h, w, CV_8UC1);
  for (int y = 0; y < h; ++y) {
    uint8_t* row = img.ptr<uint8_t>(y);
    for (int x = 0; x < w; ++x) {
      const double xx = static_cast<double>(x) - shift_x;
      const double yy = static_cast<double>(y) - shift_y;
      // Smoothly antialiased 2D checkerboard + multi-frequency blobs (strong 2D corners).
      const double cx = std::tanh(1.2 * std::sin(0.22 * xx));
      const double cy = std::tanh(1.2 * std::sin(0.22 * yy));
      const double blob = std::sin(0.45 * xx) * std::sin(0.45 * yy);
      const double val = 120.0 + 55.0 * (cx * cy) + 30.0 * blob;
      const double scaled = std::clamp(val * gain, 0.0, 255.0);
      row[x] = static_cast<uint8_t>(std::round(scaled));
    }
  }
  return img;
}

TEST(OpticalFlowTest, SubpixelShiftAndExposureInvariance) {
  OpticalFlowConfig fe_cfg;
  StereoRigConfig rig;
  rig.left.width = 320;
  rig.left.height = 240;
  rig.left.fx = 250.0;
  rig.left.fy = 250.0;
  rig.left.cx = 160.0;
  rig.left.cy = 120.0;
  rig.right = rig.left;
  rig.t_b_c0 = SE3d(SO3d(), Vec3d(0.0, 0.0, 0.0));
  rig.t_b_c1 = SE3d(SO3d(), Vec3d(0.08, 0.0, 0.0));  // Right cam shifted +8 cm in X

  PyramidalOpticalFlow flow(fe_cfg, rig);

  // Frame 0: stereo disparity = 8.0 px (left -> right shifted by -8 px in x)
  StereoFrame f0;
  f0.timestamp_ns = 1'000'000'000;
  f0.left_gray = MakeTexturedImage(320, 240, 0.0, 0.0, 1.0);
  f0.right_gray = MakeTexturedImage(320, 240, -8.0, 0.0, 1.0);
  const auto res0 = flow.ProcessFrame(f0);
  ASSERT_GT(res0.features.size(), 30U);
  EXPECT_GT(res0.num_stereo_matches, 20);

  // Frame 1: shift scene by (+3.4, -2.2) px AND change brightness gain by 1.25x!
  StereoFrame f1;
  f1.timestamp_ns = 1'033'333'333;
  f1.left_gray = MakeTexturedImage(320, 240, 3.4, -2.2, 1.25);
  f1.right_gray = MakeTexturedImage(320, 240, 3.4 - 8.0, -2.2, 1.25);
  const auto res1 = flow.ProcessFrame(f1);
  EXPECT_FALSE(res0.velocity_reference_ns);
  EXPECT_EQ(res1.velocity_reference_ns, f0.timestamp_ns);

  std::unordered_map<FeatureId, Vec2d> prev_map;
  for (const auto& f : res0.features)
    prev_map[f.id] = f.uv_left;

  int tracked_old = 0;
  double err_sum = 0.0;
  for (const auto& f : res1.features) {
    const auto it = prev_map.find(f.id);
    if (it != prev_map.end()) {
      const Vec2d d = f.uv_left - it->second;
      err_sum += (d - Vec2d(3.4, -2.2)).norm();
      ++tracked_old;
    }
  }
  ASSERT_GT(tracked_old, 20);
  const double mean_err = err_sum / static_cast<double>(tracked_old);
  EXPECT_LT(mean_err, 0.25) << "Mean KLT tracking error under exposure shift: " << mean_err;
}

TEST(OpticalFlowTest, RecoversMetricStereoOnANearSurface) {
  StereoRigConfig rig;
  rig.left.width = 320;
  rig.left.height = 240;
  rig.left.fx = rig.left.fy = 250;
  rig.left.cx = 160;
  rig.left.cy = 120;
  rig.right = rig.left;
  rig.t_b_c1.translation().x() = 0.08;
  OpticalFlowConfig config;
  config.enable_hybrid_frontend = true;
  PyramidalOpticalFlow tracker(config, rig);
  cv::Mat left(240, 320, CV_8UC1);
  cv::RNG rng(314);
  rng.fill(left, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(left, left, {3, 3}, 0.7);
  const cv::Mat transform = (cv::Mat_<double>(2, 3) << 1, 0, -60, 0, 1, 0);
  cv::Mat right;
  cv::warpAffine(left, right, transform, left.size());
  const auto result = tracker.ProcessFrame({1, left, right});
  int correct = 0;
  for (const auto& track : result.features) {
    if (track.has_right && (track.uv_left - track.uv_right - Vec2d(60, 0)).norm() < 1.)
      ++correct;
  }
  EXPECT_GT(correct, 20);
}

TEST(OpticalFlowTest, CorrectsTheIntervalFlowAtTheExposureEndpoint) {
  StereoRigConfig rig;
  rig.left.width = 320;
  rig.left.height = 240;
  rig.left.fx = rig.left.fy = 250;
  rig.left.cx = 160;
  rig.left.cy = 120;
  rig.right = rig.left;
  rig.t_b_c1.translation().x() = 0.08;
  PyramidalOpticalFlow tracker({}, rig);
  StereoFrame image{1'000'000'000, MakeTexturedImage(320, 240, 0, 0),
                    MakeTexturedImage(320, 240, -8, 0)};
  (void)tracker.ProcessFrame(image);
  image.timestamp_ns += 50'000'000;
  // Zero net rotation/displacement, but a positive endpoint pitch rate.
  const Vec3d rate_delta(0, 0.2, 0);
  const auto result = tracker.ProcessFrame(image, SO3d(), nullptr, &rate_delta);
  EXPECT_FALSE(result.velocity_reference_ns);
  int stereo_derivatives = 0;
  for (const auto& feature : result.features) {
    if (!feature.has_right_velocity || !feature.has_left_velocity)
      continue;
    const double x = (feature.uv_left.x() - rig.left.cx) / rig.left.fx;
    EXPECT_NEAR(feature.velocity_left.x(), -rig.left.fx * (1 + x * x) * rate_delta.y(), 0.1);
    EXPECT_NEAR(feature.velocity_right.y(), feature.velocity_left.y(), 0.1);
    ++stereo_derivatives;
  }
  EXPECT_GT(stereo_derivatives, 15);
}

TEST(OpticalFlowTest, RecoveryAndStereoQueryShareLeftInference) {
  class CountingBackend final : public INeuralFeatureBackend {
   public:
    int calls = 0;
    bool Infer(const cv::Mat&, HfNetRawOutput* raw) override {
      ++calls;
      raw->global_desc_raw = {1.0F};
      raw->global_dim = 1;
      raw->local_dim = 1;
      raw->local_desc_map.assign(raw->grid_w * raw->grid_h, 1.0F);
      raw->score_map.assign(raw->input_width * raw->input_height, 0.0F);
      raw->score_map[100 * raw->input_width + 160] = 1.0F;
      return true;
    }
  };
  OpticalFlowConfig config;
  config.enable_hybrid_frontend = true;
  config.hybrid_low_track_threshold = config.max_features + 1;
  StereoRigConfig rig;
  rig.t_b_c1.translation().x() = 0.08;
  auto backend = std::make_shared<CountingBackend>();
  PyramidalOpticalFlow flow(config, rig, backend);
  StereoFrame frame{1, MakeTexturedImage(640, 400, 0, 0), MakeTexturedImage(640, 400, -10, 0)};
  (void)flow.ProcessFrame(frame);
  EXPECT_EQ(backend->calls, 0);
  const auto first = flow.NeuralStereoFeatures(7, frame.timestamp_ns);
  EXPECT_EQ(first.frame_id, 7U);
  ASSERT_EQ(first.keypoints_px.size(), 1U);
  EXPECT_EQ(backend->calls, 1);
  ++frame.timestamp_ns;
  (void)flow.ProcessFrame(frame);
  EXPECT_EQ(backend->calls, 2);
  const auto second = flow.NeuralStereoFeatures(8, frame.timestamp_ns);
  EXPECT_EQ(second.timestamp_ns, frame.timestamp_ns);
  EXPECT_EQ(second.has_3d.size(), 1U);
  EXPECT_EQ(backend->calls, 2);
  EXPECT_EQ(flow.InferenceStats().successful, 2U);
  EXPECT_EQ(flow.InferenceStats().failed, 0U);
  flow.Reset();
  EXPECT_EQ(flow.InferenceStats().successful, 0U);
  EXPECT_TRUE(flow.NeuralStereoFeatures(8, frame.timestamp_ns).keypoints_px.empty());
}

TEST(OpticalFlowTest, StereoCycleCheckRejectsRepetitiveTextureDisparityJump) {
  StereoRigConfig rig;
  rig.left.width = 320;
  rig.left.height = 240;
  rig.left.fx = 250.0;
  rig.left.fy = 250.0;
  rig.left.cx = 160.0;
  rig.left.cy = 120.0;
  rig.right = rig.left;
  rig.t_b_c0 = SE3d();
  // Baseline = 0.16 m => nominal 2.5 m stereo seed has disparity = 250 * 0.16 / 2.5 = 16.0 px.
  rig.t_b_c1 = SE3d(SO3d(), Vec3d(0.16, 0.0, 0.0));

  // Top half (y < 120): unique non-repeating texture at disp = 16 px.
  // Bottom half (y >= 130): horizontally periodic repetitive texture (period T = 12 px).
  // At f0 disp = 21 px (depth 1.90 m > 1.5 m), nominal seed 16 is closer to 21 (5 px) than alias
  // 21-12=9 (7 px), so MatchStereo locks onto 21 px. At f1 disp = 23 px (smooth +2 px depth step),
  // R0->R1 cleanly tracks to 23 px while MatchStereo (seeded at 16) jumps a full period to alias
  // 23-12=11 px (5 px away vs 7 px), producing a 12 px stereo cycle discrepancy.
  constexpr double kPeriod = 12.0;
  constexpr double kTwoPi = 6.283185307179586;
  cv::Mat top_tex(240, 320, CV_8UC1);
  cv::RNG rng(42);
  rng.fill(top_tex, cv::RNG::UNIFORM, 20, 235);
  cv::GaussianBlur(top_tex, top_tex, {3, 3}, 0.8);

  auto make_periodic_bottom = [&](double shift_x) {
    cv::Mat img(240, 320, CV_8UC1);
    for (int y = 0; y < 240; ++y) {
      uint8_t* row = img.ptr<uint8_t>(y);
      for (int x = 0; x < 320; ++x) {
        const double xx = static_cast<double>(x) - shift_x;
        const double yy = static_cast<double>(y);
        const double v = 128.0 + 90.0 * std::sin(kTwoPi * xx / kPeriod) * std::sin(kTwoPi * yy / 14.0);
        row[x] = static_cast<uint8_t>(std::round(std::clamp(v, 0.0, 255.0)));
      }
    }
    return img;
  };

  cv::Mat left0 = top_tex.clone();
  make_periodic_bottom(0.0).rowRange(125, 240).copyTo(left0.rowRange(125, 240));

  const cv::Mat shift_16 = (cv::Mat_<double>(2, 3) << 1, 0, -16, 0, 1, 0);
  cv::Mat right0(240, 320, CV_8UC1);
  cv::warpAffine(top_tex, right0, shift_16, top_tex.size());
  make_periodic_bottom(-21.0).rowRange(125, 240).copyTo(right0.rowRange(125, 240));

  cv::Mat right1(240, 320, CV_8UC1);
  cv::warpAffine(top_tex, right1, shift_16, top_tex.size());
  make_periodic_bottom(-23.0).rowRange(125, 240).copyTo(right1.rowRange(125, 240));

  auto run_pair = [&](double cycle_max_px) {
    OpticalFlowConfig cfg;
    cfg.stereo_cycle_max_px = cycle_max_px;
    cfg.enable_exposure_comp_klt = false;
    PyramidalOpticalFlow flow(cfg, rig);
    (void)flow.ProcessFrame({1'000'000'000, left0, right0});
    return flow.ProcessFrame({1'050'000'000, left0, right1});
  };

  const auto res_off = run_pair(0.0);
  const auto res_on = run_pair(1.0);
  EXPECT_EQ(res_off.stereo_reject_cycle, 0);
  EXPECT_GT(res_on.stereo_reject_cycle, 5);

  int jumped_bottom_off = 0;
  int jumped_bottom_on = 0;
  int healthy_top_on = 0;
  for (const auto& f : res_off.features) {
    if (f.has_right && f.uv_left.y() > 140.0 &&
        std::abs((f.uv_left.x() - f.uv_right.x()) - 11.0) < 1.5) {
      ++jumped_bottom_off;
    }
  }
  for (const auto& f : res_on.features) {
    if (f.has_right && f.uv_left.y() < 110.0) {
      ++healthy_top_on;
    }
    if (f.has_right && f.uv_left.y() > 140.0 &&
        std::abs((f.uv_left.x() - f.uv_right.x()) - 11.0) < 1.5) {
      ++jumped_bottom_on;
    }
  }
  EXPECT_GT(jumped_bottom_off, 5);
  EXPECT_EQ(jumped_bottom_on, 0);
  EXPECT_GT(healthy_top_on, 15);
}

TEST(OpticalFlowTest, ExposureCompensatedKltImprovesTrackingUnderExposureJumpWithClipping) {
  StereoRigConfig rig;
  rig.left.width = 320;
  rig.left.height = 240;
  rig.left.fx = rig.left.fy = 250.0;
  rig.left.cx = 160.0;
  rig.left.cy = 120.0;
  rig.right = rig.left;
  rig.t_b_c1 = SE3d(SO3d(), Vec3d(0.08, 0.0, 0.0));

  // Crisp textured scene with a 4x exposure jump (0.005s -> 0.020s) that saturates bright peaks
  // at 255 in frame 1 while darker structure remains well-exposed.
  StereoFrame f0{1'000'000'000, MakeTexturedImage(320, 240, 0.0, 0.0, 0.70),
                 MakeTexturedImage(320, 240, -8.0, 0.0, 0.70), 0.005};
  StereoFrame f1{1'033'333'333, MakeTexturedImage(320, 240, 2.4, -1.6, 2.80),
                 MakeTexturedImage(320, 240, 2.4 - 8.0, -1.6, 2.80), 0.020};

  OpticalFlowConfig cfg_off;
  cfg_off.enable_exposure_comp_klt = false;
  PyramidalOpticalFlow flow_off(cfg_off, rig);
  const auto res0_off = flow_off.ProcessFrame(f0);
  ASSERT_GT(res0_off.features.size(), 25U);
  const auto res_off = flow_off.ProcessFrame(f1);

  OpticalFlowConfig cfg_on;
  cfg_on.enable_exposure_comp_klt = true;
  PyramidalOpticalFlow flow_on(cfg_on, rig);
  const auto res0_on = flow_on.ProcessFrame(f0);
  ASSERT_GT(res0_on.features.size(), 25U);
  const auto res_on = flow_on.ProcessFrame(f1);

  EXPECT_FALSE(res_off.exposure_comp_used);
  EXPECT_TRUE(res_on.exposure_comp_used);
  EXPECT_GE(res_on.num_temporal_inliers, res_off.num_temporal_inliers);
  EXPECT_TRUE(res_on.num_temporal_inliers > res_off.num_temporal_inliers ||
              res_on.mean_photo_residual < res_off.mean_photo_residual)
      << "inliers on=" << res_on.num_temporal_inliers << " off=" << res_off.num_temporal_inliers
      << " photo_res on=" << res_on.mean_photo_residual << " off=" << res_off.mean_photo_residual;
}

TEST(OpticalFlowTest, HostAnchoredSe2TracksInPlaneRollWithZeroCumulativeDrift) {
  StereoRigConfig rig;
  rig.left.width = 320;
  rig.left.height = 240;
  rig.left.fx = rig.left.fy = 250.0;
  rig.left.cx = 160.0;
  rig.left.cy = 120.0;
  rig.right = rig.left;
  rig.t_b_c1 = SE3d(SO3d(), Vec3d(0.08, 0.0, 0.0));

  const cv::Mat base_l = MakeTexturedImage(320, 240, 0.0, 0.0, 1.0);
  const cv::Mat base_r = MakeTexturedImage(320, 240, -8.0, 0.0, 1.0);

  auto warp_se2 = [](const cv::Mat& src, double deg, double tx, double ty) {
    cv::Mat m = cv::getRotationMatrix2D(cv::Point2f(160.0F, 120.0F), deg, 1.0);
    m.at<double>(0, 2) += tx;
    m.at<double>(1, 2) += ty;
    cv::Mat dst;
    cv::warpAffine(src, dst, m, src.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
    return dst;
  };

  OpticalFlowConfig cfg;
  cfg.enable_host_anchored_klt = true;
  cfg.enable_exposure_comp_klt = false;
  PyramidalOpticalFlow flow(cfg, rig);

  // Rotate smoothly 0 -> +24 deg over 12 frames, then back +24 -> 0 deg over 12 frames (25 frames).
  const auto res0 = flow.ProcessFrame({1'000'000'000, base_l, base_r});
  ASSERT_GT(res0.features.size(), 30U);
  std::unordered_map<FeatureId, Vec2d> birth_uv;
  for (const auto& f : res0.features) {
    if (f.uv_left.x() > 65.0 && f.uv_left.x() < 255.0 && f.uv_left.y() > 55.0 &&
        f.uv_left.y() < 185.0) {
      birth_uv[f.id] = f.uv_left;
    }
  }

  OpticalFlowResult last;
  double prev_deg = 0.0;
  for (int step = 1; step <= 24; ++step) {
    const double deg = (step <= 12) ? (2.0 * step) : (2.0 * (24 - step));
    const double tx = (step <= 12) ? (0.4 * step) : (0.4 * (24 - step));
    const double ty = (step <= 12) ? (-0.3 * step) : (-0.3 * (24 - step));
    // OpenCV getRotationMatrix2D(+deg) rotates CCW on standard math axes (CW in image y-down),
    // corresponding to -deg around optical +Z.
    const double d_rad = -(deg - prev_deg) * 3.14159265358979323846 / 180.0;
    const SO3d r_step = SO3d::exp(Vec3d(0.0, 0.0, d_rad));
    prev_deg = deg;
    last = flow.ProcessFrame(
        {1'000'000'000 + step * 33'333'333LL, warp_se2(base_l, deg, tx, ty),
         warp_se2(base_r, deg, tx, ty)},
        r_step);
  }

  int survived = 0;
  double err_sum = 0.0;
  for (const auto& f : last.features) {
    const auto it = birth_uv.find(f.id);
    if (it != birth_uv.end()) {
      err_sum += (f.uv_left - it->second).norm();
      ++survived;
    }
  }
  ASSERT_GE(survived, 12);
  const double mean_return_err = err_sum / static_cast<double>(survived);
  EXPECT_LT(mean_return_err, 0.25)
      << "Host-anchored SE(2) return error after 24-frame +/-24 deg roll cycle: "
      << mean_return_err;
}

TEST(OpticalFlowTest, HostAnchoredKltRejectsSlowIdentityDriftOnSlidingOccluder) {
  StereoRigConfig rig;
  rig.left.width = 320;
  rig.left.height = 240;
  rig.left.fx = rig.left.fy = 250.0;
  rig.left.cx = 160.0;
  rig.left.cy = 120.0;
  rig.right = rig.left;
  rig.t_b_c1 = SE3d(SO3d(), Vec3d(0.08, 0.0, 0.0));

  const cv::Mat bg_l = MakeTexturedImage(320, 240, 0.0, 0.0, 1.0);
  const cv::Mat bg_r = MakeTexturedImage(320, 240, -8.0, 0.0, 1.0);
  // Second distinct texture pattern for slow local appearance morph on the bottom half
  // (simulates gradual occlusion/reflection/T-junction identity drift too slow for frame-to-frame
  // FB/RANSAC to catch: only ~6% change per frame, but completely different identity by frame 15).
  const cv::Mat alt_l = MakeTexturedImage(320, 240, 5.5, -4.5, 1.0);
  const cv::Mat alt_r = MakeTexturedImage(320, 240, 5.5 - 8.0, -4.5, 1.0);

  auto make_morphed = [&](const cv::Mat& a, const cv::Mat& b, double alpha) {
    cv::Mat out = a.clone();
    cv::Mat blend;
    cv::addWeighted(a.rowRange(130, 240), 1.0 - alpha, b.rowRange(130, 240), alpha, 0.0, blend);
    blend.copyTo(out.rowRange(130, 240));
    return out;
  };

  auto run_seq = [&](bool host_anchor, int* total_rejected_out) {
    OpticalFlowConfig cfg;
    cfg.enable_host_anchored_klt = host_anchor;
    cfg.enable_exposure_comp_klt = false;
    PyramidalOpticalFlow flow(cfg, rig);
    *total_rejected_out = 0;
    OpticalFlowResult last;
    for (int step = 0; step <= 14; ++step) {
      const double alpha = std::min(0.85, 0.06 * step);
      last = flow.ProcessFrame({1'000'000'000 + step * 33'333'333LL,
                                make_morphed(bg_l, alt_l, alpha),
                                make_morphed(bg_r, alt_r, alpha)});
      *total_rejected_out += last.host_anchor_rejected;
    }
    return last;
  };

  int rej_off = 0;
  int rej_on = 0;
  const auto last_off = run_seq(false, &rej_off);
  const auto last_on = run_seq(true, &rej_on);

  int bottom_drifted_off = 0;
  for (const auto& f : last_off.features) {
    if (f.uv_left.y() > 140.0 && f.age >= 12) ++bottom_drifted_off;
  }
  int bottom_drifted_on = 0;
  int top_survived_on = 0;
  for (const auto& f : last_on.features) {
    if (f.uv_left.y() > 140.0 && f.age >= 12) ++bottom_drifted_on;
    if (f.uv_left.y() < 115.0 && f.age >= 12) ++top_survived_on;
  }

  EXPECT_EQ(rej_off, 0);
  EXPECT_GT(bottom_drifted_off, 5) << "Frame-to-frame KLT should be fooled by slow morph";
  EXPECT_GT(rej_on, 5);
  EXPECT_LT(bottom_drifted_on, bottom_drifted_off);
  EXPECT_GT(top_survived_on, 15);
}

}  // namespace
}  // namespace r680_vio
