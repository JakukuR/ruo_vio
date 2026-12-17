#include "r680_vio/frontend/hf_direct.hpp"
#include "r680_vio/vio_system.hpp"
#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <memory>
#include <opencv2/imgproc.hpp>
#include <random>
#include <unordered_map>
#include <unordered_set>

#include "r680_vio/frontend/hfnet_frontend.hpp"
#include "r680_vio/loop/onnx_backend.hpp"

namespace r680_vio {
namespace {

StereoRigConfig MakeTestRig() {
  StereoRigConfig rig;
  rig.left.model = CameraModelType::kPinholeRadTan;
  rig.left.width = 320;
  rig.left.height = 200;
  rig.left.fx = 250.0;
  rig.left.fy = 250.0;
  rig.left.cx = 160.0;
  rig.left.cy = 100.0;
  rig.left.distortion = {0.0, 0.0, 0.0, 0.0};
  rig.right = rig.left;
  rig.t_b_c0 = SE3d();
  rig.t_b_c1 = SE3d(SO3d(), Vec3d(0.10, 0.0, 0.0));  // 10 cm horizontal baseline
  return rig;
}

cv::Mat MakeTexturedImage(int width, int height, double shift_x, double shift_y) {
  cv::Mat img(height, width, CV_8UC1);
  for (int y = 0; y < height; ++y) {
    uint8_t* row = img.ptr<uint8_t>(y);
    for (int x = 0; x < width; ++x) {
      const double sx = static_cast<double>(x) - shift_x;
      const double sy = static_cast<double>(y) - shift_y;
      const double v = 128.0 + 45.0 * std::sin(sx * 0.22) * std::cos(sy * 0.21) +
                       35.0 * std::sin((sx + sy) * 0.13) +
                       25.0 * std::cos((sx - 0.7 * sy) * 0.31);
      row[x] = static_cast<uint8_t>(std::clamp(std::lround(v), 5L, 250L));
    }
  }
  return img;
}

// Deterministic mock HF-Net backend that emits known keypoints at shifted locations with optional
// quantization jitter and unique 256-D descriptors per scene point.
class SyntheticHfNetBackend final : public INeuralFeatureBackend {
 public:
  struct ScenePoint {
    Vec2d base_uv;
    Eigen::VectorXf desc;
  };

  SyntheticHfNetBackend() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    for (int gy = 0; gy < 5; ++gy) {
      for (int gx = 0; gx < 8; ++gx) {
        ScenePoint pt;
        pt.base_uv = Vec2d(24.0 + gx * 36.0, 24.0 + gy * 36.0);
        pt.desc.resize(256);
        for (int c = 0; c < 256; ++c) {
          pt.desc(c) = dist(rng);
        }
        pt.desc.normalize();
        points_.push_back(std::move(pt));
      }
    }
  }

  void SetShiftAndJitter(const Vec2d& shift, const Vec2d& jitter) {
    shift_ = shift;
    jitter_ = jitter;
  }

  void SetNextCallShift(const Vec2d& shift, const Vec2d& jitter) {
    queued_shifts_.push_back({shift, jitter});
  }

  int call_count() const { return call_count_; }
  int global_false_calls() const { return global_false_calls_; }

  bool Infer(const cv::Mat& gray_image, HfNetRawOutput* raw_out) override {
    return InferWithOptions(gray_image, raw_out, true);
  }

  bool InferWithOptions(const cv::Mat& gray_image, HfNetRawOutput* raw_out,
                        bool compute_global) override {
    ++call_count_;
    if (!compute_global) {
      ++global_false_calls_;
    }
    Vec2d cur_shift = shift_;
    Vec2d cur_jitter = jitter_;
    if (!queued_shifts_.empty()) {
      cur_shift = queued_shifts_.front().first;
      cur_jitter = queued_shifts_.front().second;
      queued_shifts_.erase(queued_shifts_.begin());
    }

    const int w = gray_image.cols;
    const int h = gray_image.rows;
    const int gw = w / 8;
    const int gh = h / 8;
    HfNetRawOutput raw;
    raw.input_width = w;
    raw.input_height = h;
    raw.grid_w = gw;
    raw.grid_h = gh;
    raw.local_dim = 256;
    raw.score_map.assign(static_cast<size_t>(w * h), 0.0F);
    raw.local_desc_map.assign(static_cast<size_t>(256 * gw * gh), 0.0F);
    if (compute_global) {
      raw.global_desc_raw.assign(4096, 0.0F);
      raw.global_desc_raw[0] = 3.0F;
      raw.global_desc_raw[1] = 4.0F;
    }

    const int stride = gw * gh;
    for (const auto& pt : points_) {
      const Vec2d p = pt.base_uv + cur_shift + cur_jitter;
      const int px = static_cast<int>(std::floor(p.x()));
      const int py = static_cast<int>(std::floor(p.y()));
      if (px < 8 || py < 8 || px >= w - 8 || py >= h - 8) {
        continue;
      }
      raw.score_map[static_cast<size_t>(py * w + px)] = 0.85F;
      const int gx = std::clamp(px / 8, 0, gw - 1);
      const int gy = std::clamp(py / 8, 0, gh - 1);
      // Paint a 3x3 neighborhood in the 1/8 descriptor map so bilinear sampling returns exact desc.
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          const int nx = std::clamp(gx + dx, 0, gw - 1);
          const int ny = std::clamp(gy + dy, 0, gh - 1);
          for (int c = 0; c < 256; ++c) {
            raw.local_desc_map[static_cast<size_t>(c * stride + ny * gw + nx)] = pt.desc(c);
          }
        }
      }
    }

    *raw_out = std::move(raw);
    return true;
  }

 private:
  std::vector<ScenePoint> points_;
  Vec2d shift_ = Vec2d::Zero();
  Vec2d jitter_ = Vec2d::Zero();
  std::vector<std::pair<Vec2d, Vec2d>> queued_shifts_;
  int call_count_ = 0;
  int global_false_calls_ = 0;
};

}  // namespace

TEST(HfNetFrontendTest, TemporalMatchingSubpixelRefinementAndVelocity) {
  const auto rig = MakeTestRig();
  const Vec2d true_shift(5.4, -2.6);
  const double disparity = 10.0;  // z = fx * b / d = 250 * 0.1 / 10 = 2.5 m
  const double dt_s = 0.05;

  auto run_mode = [&](bool enable_refine, double* mean_pos_err_out, double* mean_vel_err_out,
                      OpticalFlowResult* res2_out) {
    auto backend = std::make_shared<SyntheticHfNetBackend>();
    OpticalFlowConfig cfg;
    cfg.mode = FrontendMode::kHfNet;
    cfg.hfnet_stereo_mode = HfNetStereoMode::kLeftHfNetRightKlt;
    cfg.hfnet_subpixel_refine = enable_refine;
    cfg.hfnet_search_radius_px = 36.0;
    cfg.grid_cols = 8;
    cfg.grid_rows = 5;
    cfg.max_features = 60;
    cfg.min_feature_dist_px = 12;

    HfNetPrimaryFrontend frontend(cfg, rig, backend, 8);

    StereoFrame f1;
    f1.timestamp_ns = 1'000'000'000;
    f1.left_gray = MakeTexturedImage(320, 200, 0.0, 0.0);
    f1.right_gray = MakeTexturedImage(320, 200, -disparity, 0.0);
    backend->SetShiftAndJitter(Vec2d(0.0, 0.0), Vec2d(0.0, 0.0));
    const auto r1 = frontend.ProcessFrame(f1);
    ASSERT_GE(r1.features.size(), 25u);
    for (const auto& feat : r1.features) {
      EXPECT_EQ(feat.age, 1);
      EXPECT_FALSE(feat.has_left_velocity);
      EXPECT_FALSE(feat.has_right_velocity);
    }

    // Frame 2: true image shift is (5.4, -2.6), but raw HF-Net keypoint is quantized/jittered by
    // (+1.5, -1.2) px to simulate low-res detector quantization.
    StereoFrame f2;
    f2.timestamp_ns = f1.timestamp_ns + static_cast<TimestampNs>(dt_s * kSecToNs);
    f2.left_gray = MakeTexturedImage(320, 200, true_shift.x(), true_shift.y());
    f2.right_gray = MakeTexturedImage(320, 200, true_shift.x() - disparity, true_shift.y());
    backend->SetShiftAndJitter(true_shift, Vec2d(1.5, -1.2));
    const auto r2 = frontend.ProcessFrame(f2);
    *res2_out = r2;

    std::unordered_map<FeatureId, Vec2d> f1_pos;
    for (const auto& feat : r1.features) {
      f1_pos[feat.id] = feat.uv_left;
    }
    double pos_err_sum = 0.0;
    double vel_err_sum = 0.0;
    int matched = 0;
    const Vec2d expected_vel = true_shift / dt_s;
    for (const auto& feat : r2.features) {
      if (feat.age == 2) {
        ASSERT_TRUE(f1_pos.contains(feat.id));
        const Vec2d disp = feat.uv_left - f1_pos[feat.id];
        pos_err_sum += (disp - true_shift).norm();
        if (feat.has_left_velocity) {
          vel_err_sum += (feat.velocity_left - expected_vel).norm();
        }
        ++matched;
      } else {
        EXPECT_FALSE(feat.has_left_velocity);
      }
    }
    ASSERT_GE(matched, 20);
    *mean_pos_err_out = pos_err_sum / static_cast<double>(matched);
    *mean_vel_err_out = vel_err_sum / static_cast<double>(matched);
  };

  double err_raw = 0.0, vel_err_raw = 0.0;
  double err_ref = 0.0, vel_err_ref = 0.0;
  OpticalFlowResult res_raw, res_ref;
  run_mode(false, &err_raw, &vel_err_raw, &res_raw);
  run_mode(true, &err_ref, &vel_err_ref, &res_ref);

  EXPECT_GT(err_raw, 1.0);
  EXPECT_LT(err_ref, 0.25);
  EXPECT_LT(vel_err_ref, 5.0);
  EXPECT_GT(res_ref.mean_refine_shift_px, 0.8);
  EXPECT_GT(res_ref.num_temporal_inliers, 20);
  EXPECT_GE(res_ref.num_temporal_candidates, res_ref.num_temporal_inliers);
}

TEST(HfNetFrontendTest, StereoDualHfNetAndKeyframeNetVlad) {
  const auto rig = MakeTestRig();
  const double disparity = 10.0;
  auto backend = std::make_shared<SyntheticHfNetBackend>();

  OpticalFlowConfig cfg;
  cfg.mode = FrontendMode::kHfNet;
  cfg.hfnet_stereo_mode = HfNetStereoMode::kDualHfNet;
  cfg.hfnet_subpixel_refine = true;
  cfg.grid_cols = 8;
  cfg.grid_rows = 5;
  cfg.max_features = 50;
  cfg.min_feature_dist_px = 12;

  HfNetPrimaryFrontend frontend(cfg, rig, backend, 8);

  StereoFrame frame;
  frame.timestamp_ns = 2'000'000'000;
  frame.left_gray = MakeTexturedImage(320, 200, 0.0, 0.0);
  frame.right_gray = MakeTexturedImage(320, 200, -disparity, 0.0);
  // First InferWithOptions call is left eye (shift 0), second is right eye (shift -disparity).
  backend->SetNextCallShift(Vec2d(0.0, 0.0), Vec2d(0.0, 0.0));
  backend->SetNextCallShift(Vec2d(-disparity, 0.0), Vec2d(0.5, 0.0));

  const auto res = frontend.ProcessFrame(frame);
  EXPECT_EQ(backend->call_count(), 2);
  EXPECT_EQ(backend->global_false_calls(), 1);
  EXPECT_GE(res.num_stereo_matches, 20);
  EXPECT_LT(res.mean_stereo_epipolar_err_px, 0.5);

  // Keyframe NetVLAD + 3D stereo emission should reuse cached left features with zero extra calls.
  const auto kf = frontend.NeuralStereoFeatures(1, frame.timestamp_ns);
  EXPECT_EQ(backend->call_count(), 2);
  EXPECT_EQ(kf.global_descriptor.size(), 4096);
  EXPECT_NEAR(kf.global_descriptor.norm(), 1.0F, 1e-4F);
  EXPECT_FALSE(kf.keypoints_px.empty());
  int count_3d = 0;
  for (uint8_t h : kf.has_3d) {
    count_3d += h ? 1 : 0;
  }
  EXPECT_GE(count_3d, 20);
}

TEST(HfNetFrontendTest, RealPublishedModelOptionAAndB) {
  const char* model_path = std::getenv("R680_TEST_HFNET_MODEL");
  if (model_path == nullptr || model_path[0] == '\0') {
    GTEST_SKIP() << "Set R680_TEST_HFNET_MODEL to test with real HF-Net ONNX model";
  }

  OnnxBackendConfig onnx_cfg;
  onnx_cfg.model_path = model_path;
  onnx_cfg.input_width = 320;
  onnx_cfg.input_height = 200;
  onnx_cfg.intra_op_threads = 4;
  auto backend = LoadHfNetBackend(onnx_cfg);
  ASSERT_NE(backend, nullptr);

  const auto rig = MakeTestRig();
  StereoFrame f1;
  f1.timestamp_ns = 1'000'000'000;
  f1.left_gray = MakeTexturedImage(320, 200, 0.0, 0.0);
  f1.right_gray = MakeTexturedImage(320, 200, -10.0, 0.0);
  StereoFrame f2;
  f2.timestamp_ns = 1'050'000'000;
  f2.left_gray = MakeTexturedImage(320, 200, 4.0, -2.0);
  f2.right_gray = MakeTexturedImage(320, 200, -6.0, -2.0);

  for (const auto stereo_mode :
       {HfNetStereoMode::kLeftHfNetRightKlt, HfNetStereoMode::kDualHfNet}) {
    OpticalFlowConfig cfg;
    cfg.mode = FrontendMode::kHfNet;
    cfg.hfnet_stereo_mode = stereo_mode;
    cfg.hfnet_subpixel_refine = true;
    cfg.max_features = 80;
    cfg.min_feature_dist_px = 14;
    HfNetPrimaryFrontend fe(cfg, rig, backend, 8);
    const auto r1 = fe.ProcessFrame(f1);
    const auto r2 = fe.ProcessFrame(f2);
    EXPECT_GT(r1.features.size(), 10u);
    EXPECT_GT(r1.inference_time_ms, 0.0);
    EXPECT_GT(r2.num_temporal_inliers, 5);
    EXPECT_GT(r2.num_stereo_matches, 5);
    const auto kf = fe.NeuralStereoFeatures(2, f2.timestamp_ns);
    EXPECT_EQ(kf.global_descriptor.size(), 4096);
    EXPECT_NEAR(kf.global_descriptor.norm(), 1.0F, 1e-4F);
  }
}

TEST(HfNetFrontendTest, DirectStereoUsesOneInferenceAndAssociatesBeyondPatchRadius) {
  VioConfig c;
  c.rig = MakeTestRig();
  c.frontend.mode = FrontendMode::kHfDirect;
  c.frontend.max_features = 48;
  c.frontend.min_feature_dist_px = 12;
  auto backend = std::make_shared<SyntheticHfNetBackend>();
  auto fe = MakeHfDirect(c, backend);
  // Use non-periodic texture and a calibrated disparity, with no gyro seed.
  cv::Mat tex(200, 400, CV_8UC1);
  cv::RNG(42).fill(tex, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(tex, tex, {5, 5}, 1.);
  auto image = [&](int left) { return tex(cv::Rect(40 - left, 0, 320, 200)); };
  StereoFrame frame{1000000000, image(0), image(-10)};
  auto f1 = fe->ProcessFrame(frame);
  ASSERT_GE(f1.num_stereo_matches, 30);
  backend->SetShiftAndJitter({20, 0}, {1, 0});
  frame = {1050000000, image(20), image(10)};
  auto f2 = fe->ProcessFrame(frame);
  ASSERT_GE(f2.num_temporal_inliers, 30);
  auto kf = fe->NeuralStereoFeatures(2, frame.timestamp_ns);
  ASSERT_EQ(kf.has_3d.size(), f2.features.size());
  int count = 0;
  for (size_t i = 0; i < kf.has_3d.size(); i++) {
    auto& f = f2.features[i];
    EXPECT_EQ(f.id, kf.feature_ids[i]);
    if (!kf.has_3d[i] || f.age < 2)
      continue;
    ++count;
    EXPECT_NEAR(kf.keypoints_3d_cam[i].z(), 2.5, .08);
    EXPECT_NEAR(f.velocity_left.x(), 400, 5);
    EXPECT_NEAR(f.velocity_right.x(), 400, 5);
  }
  EXPECT_GT(count, 25);
  EXPECT_EQ(backend->call_count(), 2);
  EXPECT_EQ(backend->global_false_calls(), 2);
  EXPECT_TRUE(fe->NeuralStereoFeatures(3, frame.timestamp_ns - 1).has_3d.empty());
  fe->Reset();
  EXPECT_TRUE(fe->NeuralStereoFeatures(2, frame.timestamp_ns).has_3d.empty());
  EXPECT_THROW(MakeHfDirect(c, nullptr), std::runtime_error);
}

TEST(HfNetFrontendTest, DirectReusesMaturePatchButRejectsDuplicateAndFlatMatches) {
  VioConfig c;
  c.rig = MakeTestRig();
  c.frontend.mode = FrontendMode::kHfDirect;
  c.frontend.max_features = 48;
  c.frontend.min_feature_dist_px = 12;
  c.frontend.direct_refine_gain = .5;
  auto fe = MakeHfDirect(c, std::make_shared<SyntheticHfNetBackend>());
  cv::Mat tex(200, 400, CV_8UC1);
  cv::RNG(42).fill(tex, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(tex, tex, {5, 5}, 1.);
  StereoFrame frame{1000000000, tex(cv::Rect(40, 0, 320, 200)), tex(cv::Rect(50, 0, 320, 200))};
  auto result = fe->ProcessFrame(frame);
  ASSERT_GE(result.num_stereo_matches, 30);
  for (const auto& f : result.features)
    EXPECT_FALSE(fe->GetHostTemplate(f.id));
  for (int i = 0; i < 2; ++i) {
    frame.timestamp_ns += 50000000;
    result = fe->ProcessFrame(frame);
  }
  std::vector<HostPatchTemplate> templates;
  for (const auto& f : result.features) {
    auto patch = fe->GetHostTemplate(f.id);
    if (!patch)
      continue;
    Vec2d uv = f.uv_left;
    double theta = 0., score = 0.;
    EXPECT_FALSE(fe->MatchHostTemplate(*patch, frame.left_gray, .87, 4.5, &uv, &theta, &score));
    templates.push_back(*patch);
  }
  ASSERT_GE(templates.size(), 25u);
  fe->Reset();
  cv::Mat shifted;
  tex(cv::Rect(38, 0, 320, 200)).convertTo(shifted, CV_8U, .75, 17.);
  const cv::Mat flat(shifted.size(), CV_8UC1, cv::Scalar(50));
  int good = 0;
  for (const auto& patch : templates) {
    Vec2d uv = patch.birth_uv;
    double theta = 0., score = 0.;
    EXPECT_FALSE(fe->MatchHostTemplate(patch, flat, .87, 4.5, &uv, &theta, &score));
    if (fe->MatchHostTemplate(patch, shifted, .87, 4.5, &uv, &theta, &score)) {
      EXPECT_GT(score, .98);
      EXPECT_LT((uv - patch.birth_uv - Vec2d(2., 0.)).norm(), .15);
      ++good;
    }
  }
  EXPECT_GE(good, 25);
  c.frontend.stereo_refine_gain = 1.01;
  EXPECT_THROW(MakeHfDirect(c, std::make_shared<SyntheticHfNetBackend>()), std::invalid_argument);
}

TEST(HfNetFrontendTest, LongTrackRotationUsesOriginalTemplateCoordinates) {
  VioConfig cfg;
  cfg.rig = MakeTestRig();
  cfg.frontend.mode = FrontendMode::kHfDirect;
  cfg.frontend.max_features = 48;
  cfg.frontend.min_feature_dist_px = 12;
  cfg.frontend.direct_interval = 10;
  cv::Mat texture(200, 320, CV_8U);
  cv::RNG(123).fill(texture, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(texture, texture, {5, 5}, 1.);
  auto measure = [&](bool rotate) {
    cfg.frontend.rotate_direct_host = rotate;
    double sum = 0.;
    int count = 0;
    for (const int sign : {-1, 1}) {
      auto tracker = MakeHfDirect(cfg, std::make_shared<SyntheticHfNetBackend>());
      std::unordered_map<FeatureId, Vec2d> initial;
      for (int k = 0; k <= 5; ++k) {
        const double step = sign * 0.028;
        const cv::Point2f center(160, 100);
        cv::Mat left, right;
        const auto transform = cv::getRotationMatrix2D(center, -k * step * 180. / CV_PI, 1.);
        cv::warpAffine(texture, left, transform, texture.size(), cv::INTER_LINEAR);
        cv::Mat shift = (cv::Mat_<double>(2, 3) << 1, 0, -10, 0, 1, 0);
        cv::warpAffine(left, right, shift, texture.size());
        const StereoFrame frame{1000000000 + k * 50000000, left, right};
        const auto flow = tracker->ProcessFrame(frame, SO3d::rotZ(k ? step : 0.));
        for (const auto& f : flow.features) {
          if (!k)
            initial.emplace(f.id, f.uv_left);
          if (k == 5 && initial.contains(f.id)) {
            const Vec2d offset = initial.at(f.id) - Vec2d(160, 100);
            const Vec2d expected = Eigen::Rotation2Dd(k * step) * offset + Vec2d(160, 100);
            sum += (f.uv_left - expected).squaredNorm();
            ++count;
          }
        }
      }
    }
    EXPECT_GT(count, 40);
    return std::sqrt(sum / std::max(count, 1));
  };
  const double fixed = measure(false);
  const double compensated = measure(true);
  RecordProperty("fixed_px", std::to_string(fixed));
  RecordProperty("compensated_px", std::to_string(compensated));
  EXPECT_LT(compensated, fixed * 0.8);
}

TEST(HfNetFrontendTest, SubpixelDirectStereoWithExposureChange) {
  VioConfig c;
  c.rig = MakeTestRig();
  c.frontend.mode = FrontendMode::kHfDirect;
  c.frontend.max_features = 48;
  c.frontend.min_feature_dist_px = 12;
  cv::Mat tex(200, 400, CV_8UC1);
  cv::RNG(41).fill(tex, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(tex, tex, {5, 5}, 1.);
  auto disparity_rmse = [&](double gain, double base) {
    c.frontend.stereo_refine_gain = gain;
    double error = 0.;
    int n = 0;
    for (const double fraction : {.2, .4, .6, .8}) {
      const double disparity = base + fraction;
      auto fe = MakeHfDirect(c, std::make_shared<SyntheticHfNetBackend>());
      cv::Mat right;
      cv::getRectSubPix(tex, {320, 200}, cv::Point2f(199.5 + disparity, 99.5), right);
      right.convertTo(right, CV_8U, .75, 17.);
      StereoFrame frame{1000000000, tex(cv::Rect(40, 0, 320, 200)), right};
      auto result = fe->ProcessFrame(frame);
      EXPECT_GE(result.num_stereo_matches, 25);
      for (const auto& f : result.features) {
        if (!f.has_right)
          continue;
        const double e = f.uv_left.x() - f.uv_right.x() - disparity;
        error += e * e;
        ++n;
      }
    }
    return std::sqrt(error / std::max(n, 1));
  };
  const double baseline = disparity_rmse(0., 9.);
  const double refined = disparity_rmse(.5, 9.);
  EXPECT_LT(refined, .05);
  EXPECT_LT(refined, .85 * baseline);
  // Large disparities keep the original fit.
  EXPECT_DOUBLE_EQ(disparity_rmse(.5, 16.), disparity_rmse(0., 16.));
  const double near = disparity_rmse(0., 16.);
  c.frontend.symmetric_patch_refinement = true;
  EXPECT_LT(disparity_rmse(0., 9.), baseline);
  EXPECT_LT(disparity_rmse(0., 16.), near);
  c.frontend.direct_refine_gain = .5;
  EXPECT_THROW(MakeHfDirect(c, std::make_shared<SyntheticHfNetBackend>()), std::invalid_argument);
}

TEST(HfNetFrontendTest, NoisyRightImageOnlyAttenuatesStereoMeasurement) {
  VioConfig cfg;
  cfg.rig = MakeTestRig();
  cfg.frontend.max_features = 48;
  cfg.frontend.min_feature_dist_px = 12;
  cv::Mat tex(200, 400, CV_8UC1), noise(200, 320, CV_8SC1);
  cv::RNG rng(13);
  rng.fill(tex, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(tex, tex, {5, 5}, 1.);
  rng.fill(noise, cv::RNG::NORMAL, 0., 5.);
  cv::Mat right;
  cv::add(tex(cv::Rect(50, 0, 320, 200)), noise, right, cv::noArray(), CV_8U);
  for (double gain : {0., 1.}) {
    cfg.frontend.observation_noise_gain = gain;
    auto frontend = MakeHfDirect(cfg, std::make_shared<SyntheticHfNetBackend>());
    auto flow = frontend->ProcessFrame({1000000000, tex(cv::Rect(40, 0, 320, 200)), right});
    ASSERT_GT(flow.num_stereo_matches, 20);
    for (const auto& f : flow.features) {
      EXPECT_EQ(f.obs_sigma_scale, 1.);
      if (f.has_right)
        EXPECT_EQ(f.RightSigmaScale() > 1., gain > 0.);
    }
  }
  cfg.frontend.patch_covariance = true;
  auto tracker = MakeHfDirect(cfg, std::make_shared<SyntheticHfNetBackend>());
  auto initial = tracker->ProcessFrame({1000000000, tex(cv::Rect(40, 0, 320, 200)), right});
  ASSERT_GT(initial.num_stereo_matches, 20);
  for (const auto& f : initial.features) {
    EXPECT_TRUE(f.left_cov_px2.isZero());
    if (f.has_right) {
      EXPECT_GT(f.right_cov_px2.x(), 0.);
      EXPECT_GE(f.right_cov_px2.x() * f.right_cov_px2.z(), std::pow(f.right_cov_px2.y(), 2));
    }
  }
  auto next = tracker->ProcessFrame({1050000000, tex(cv::Rect(41, 0, 320, 200)), right});
  int tracked = 0;
  for (const auto& f : next.features) {
    if (f.age > 1) {
      EXPECT_GT(f.left_cov_px2.x(), 0.);
      ++tracked;
    }
  }
  EXPECT_GT(tracked, 10);
  cfg.frontend.observation_noise_gain = 2.;
  EXPECT_THROW(MakeHfDirect(cfg, std::make_shared<SyntheticHfNetBackend>()), std::invalid_argument);
}

TEST(HfNetFrontendTest, DirectStereoRejectsFlatRightInsteadOfForgingDepth) {
  VioConfig c;
  c.rig = MakeTestRig();
  c.loop_closure.enabled = true;
  auto backend = std::make_shared<SyntheticHfNetBackend>();
  auto fe = MakeHfDirect(c, backend);
  StereoFrame frame{1000000000, MakeTexturedImage(320, 200, 0, 0), cv::Mat::zeros(200, 320, CV_8U)};
  auto f = fe->ProcessFrame(frame);
  EXPECT_GE(f.features.size(), 30u);
  EXPECT_EQ(f.num_stereo_matches, 0);
  auto kf = fe->NeuralStereoFeatures(1, frame.timestamp_ns);
  EXPECT_EQ(kf.global_descriptor.size(), 4096);
  EXPECT_EQ(backend->call_count(), 1);
  EXPECT_EQ(backend->global_false_calls(), 0);
}

TEST(HfNetFrontendTest, ConstantTurnIsNotStaticGyroBias) {
  VioInitializer init(BackendConfig{});
  for (int i = 0; i < 120; ++i) {
    init.AddImuSample({i * 5000000LL, {0, 0, .2}, {0, 0, kGravityMagnitude}});
  }
  EXPECT_FALSE(init.TryInitialize().initialized);
}

TEST(HfNetFrontendTest, DelayedStereoRevisesThePredictionAnchorAtTheSameImuTime) {
  VioConfig c;
  c.rig = MakeTestRig();
  c.guard.min_visual_features = 0;
  c.edge_aligner.mode = EdgeAlignerMode::kOff;
  StereoInertialVio vio(c);
  const TimestampNs base = 1000000000;
  const Vec3d g(0, 0, kGravityMagnitude);
  for (int i = -110; i <= 0; ++i)
    vio.PushImu({base + i * 5000000LL, Vec3d::Zero(), g});
  cv::Mat black = cv::Mat::zeros(200, 320, CV_8U);
  const auto first = vio.PushStereo({base + 2000000, black, black});
  ASSERT_TRUE(first.valid_output);
  for (int i = 1; i <= 30; ++i)
    vio.PushImu({base + i * 5000000LL, Vec3d::Zero(), g + Vec3d(.1, 0, 0)});
  const auto old = vio.PredictLatestOdometry();
  ASSERT_TRUE(old);
  EXPECT_EQ(old->anchor_timestamp_ns, first.timestamp_ns);

  // A late rest update corrects the velocity, leaving the IMU tail unchanged.
  const auto revised = vio.PushStereo({base + 52000000, black, black});
  ASSERT_TRUE(revised.valid_output);
  const auto now = vio.PredictLatestOdometry();
  const auto full = vio.PredictOdometry(old->timestamp_ns);
  ASSERT_TRUE(now && full);
  EXPECT_EQ(now->anchor_timestamp_ns, revised.timestamp_ns);
  EXPECT_EQ(full->anchor_timestamp_ns, revised.timestamp_ns);
  EXPECT_EQ(now->timestamp_ns, old->timestamp_ns);
  EXPECT_GT((old->velocity_w - now->velocity_w).norm(), 1e-3);
  EXPECT_LT((now->velocity_w - full->velocity_w).norm(), 1e-10);
  EXPECT_LT((now->t_w_b.inverse() * full->t_w_b).log().norm(), 1e-10);
  EXPECT_FALSE(vio.PredictOdometry(first.timestamp_ns));
  vio.Reset();
  EXPECT_FALSE(vio.PredictLatestOdometry());
}

TEST(HfNetFrontendTest, PredictionRejectsGapsAndMatchesIncrementalInterpolation) {
  VioConfig c;
  c.rig = MakeTestRig();
  c.guard.min_visual_features = 0;
  c.edge_aligner.mode = EdgeAlignerMode::kOff;
  StereoInertialVio vio(c);
  const TimestampNs base = 1000000000;
  const Vec3d g(0, 0, kGravityMagnitude);
  for (int i = -110; i <= 0; i++)
    vio.PushImu({base + i * 5000000LL, Vec3d::Zero(), g});
  cv::Mat black = cv::Mat::zeros(200, 320, CV_8U);
  ASSERT_TRUE(vio.PushStereo({base + 2000000, black, black}).valid_output);
  for (int i = 1; i <= 25; i++) {
    auto ts = base + i * 5000000LL;
    vio.PushImu({ts, {.2, .1, i * .05}, g});
    auto a = vio.PredictLatestOdometry(), b = vio.PredictOdometry(ts);
    ASSERT_TRUE(a && b);
    EXPECT_LT((a->t_w_b.inverse() * b->t_w_b).log().norm(), 1e-10);
    EXPECT_LT((a->velocity_w - b->velocity_w).norm(), 1e-10);
    if (i == 1) {
      EXPECT_NEAR(a->t_w_b.so3().log().z(), .003 * .035, 1e-10);
    }
  }
  vio.PushImu({base + 375000000, Vec3d::Zero(), g});
  EXPECT_FALSE(vio.PredictLatestOdometry());
  EXPECT_FALSE(vio.PredictOdometry(base + 375000000));
  EXPECT_FALSE(vio.PredictOdometry(base + 126000000));
}

TEST(HfNetFrontendTest, DirectRefreshOnDropAndHalfTurnDoesNotModifyInputs) {
  VioConfig c;
  c.rig = MakeTestRig();
  c.rig.right.cx = 319 - c.rig.right.cx;
  c.rig.right.cy = 199 - c.rig.right.cy;
  c.rig.t_b_c1 = SE3d(SO3d::exp({0, 0, std::acos(-1.)}), Vec3d(0.10, 0, 0));
  c.frontend.direct_interval = 5;
  c.frontend.max_features = 48;
  c.frontend.min_feature_dist_px = 12;
  auto backend = std::make_shared<SyntheticHfNetBackend>();
  auto fe = MakeHfDirect(c, backend);
  cv::Mat tex(200, 400, CV_8UC1);
  cv::RNG(42).fill(tex, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(tex, tex, {5, 5}, 1.);
  auto make_frame = [&](TimestampNs stamp, int shift) {
    cv::Mat right;
    cv::rotate(tex(cv::Rect(50 - shift, 0, 320, 200)), right, cv::ROTATE_180);
    return StereoFrame{stamp, tex(cv::Rect(40 - shift, 0, 320, 200)), right};
  };
  auto frame = make_frame(1000000000, 0);
  cv::Mat reference = frame.right_gray.clone();
  ASSERT_GT(fe->ProcessFrame(frame).num_stereo_matches, 30);
  EXPECT_EQ(cv::norm(reference, frame.right_gray, cv::NORM_INF), 0.);
  EXPECT_GT(fe->ProcessFrame(make_frame(1050000000, 0)).num_temporal_inliers, 30);
  EXPECT_EQ(backend->call_count(), 1);
  backend->SetShiftAndJitter({20, 0}, {1, 0});
  auto fast = fe->ProcessFrame(make_frame(1100000000, 20));
  EXPECT_EQ(backend->call_count(), 2);
  EXPECT_GT(fast.num_temporal_inliers, 30);
  EXPECT_GT(fast.num_stereo_matches, 30);
  EXPECT_TRUE(fe->ProcessFrame(frame).features.empty());
  EXPECT_EQ(backend->call_count(), 2);
}

TEST(HfNetFrontendTest, RealLocalOnlyExportRunsDirectAndRejectsGlobalRetrieval) {
  const char* path = std::getenv("R680_TEST_HFNET_LOCAL");
  if (!path || !*path)
    GTEST_SKIP() << "Set R680_TEST_HFNET_LOCAL to the two-output ONNX model";
  VioConfig cfg;
  cfg.rig = MakeTestRig();
  cfg.frontend.mode = FrontendMode::kHfDirect;
  cfg.loop_closure.onnx_model_path = path;
  OnnxBackendConfig options;
  options.model_path = path;
  auto backend = LoadHfNetBackend(options);
  ASSERT_TRUE(backend);
  ASSERT_FALSE(backend->HasGlobalHead());
  auto fe = MakeHfDirect(cfg, backend);
  StereoFrame frame{1000000000, MakeTexturedImage(320, 200, 0, 0),
                    MakeTexturedImage(320, 200, -10, 0)};
  EXPECT_GT(fe->ProcessFrame(frame).features.size(), 10u);
  EXPECT_EQ(fe->InferenceStats().successful, 1u);
  EXPECT_EQ(fe->NeuralStereoFeatures(0, frame.timestamp_ns).global_descriptor.size(), 0);
  cfg.loop_closure.enabled = true;
  EXPECT_THROW({ StereoInertialVio vio(cfg); }, std::runtime_error);
}

TEST(HfNetFrontendTest, DirectStereoEstimatesSmallConsistentEpipolarShiftOnlyAtStartup) {
  VioConfig c;
  c.rig = MakeTestRig();
  c.frontend.max_features = 48;
  c.frontend.min_feature_dist_px = 12;
  auto fe = MakeHfDirect(c, std::make_shared<SyntheticHfNetBackend>());
  cv::Mat tex(210, 360, CV_8UC1);
  cv::RNG(42).fill(tex, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(tex, tex, {5, 5}, 1.);
  auto run = [&](int i, int offset) {
    return fe->ProcessFrame({1000000000 + 50000000LL * i, tex(cv::Rect(5, 4, 320, 200)),
                             tex(cv::Rect(15, 4 + offset, 320, 200))});
  };
  EXPECT_LT(run(0, 2).num_stereo_matches, 10);
  run(1, 2);
  run(2, 2);
  EXPECT_GT(run(3, 2).num_stereo_matches, 25);
  EXPECT_LT(run(4, -2).num_stereo_matches, 10);
  fe->Reset();
  EXPECT_LT(run(5, 2).num_stereo_matches, 10);
}

TEST(HfNetFrontendTest, DirectCorrectsRepeatableSubpixelPitchButNotAnIsolatedShift) {
  VioConfig c;
  c.rig = MakeTestRig();
  c.frontend.max_features = 48;
  c.frontend.min_feature_dist_px = 12;
  cv::Mat texture(220, 380, CV_8UC1);
  cv::RNG(371).fill(texture, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(texture, texture, {5, 5}, 1.);
  const cv::Matx33d k(250., 0., 160., 0., 250., 100., 0., 0., 1.);
  auto tracker = MakeHfDirect(c, std::make_shared<SyntheticHfNetBackend>());
  auto replay = [&](int i, double pitch_px) {
    const double a = pitch_px / 250.;
    const cv::Matx33d rot(1., 0., 0., 0., cos(a), -sin(a), 0., sin(a), cos(a));
    const cv::Mat left = texture(cv::Rect(16 + i, 10, 320, 200));
    const cv::Mat right = texture(cv::Rect(26 + i, 10, 320, 200));
    cv::Mat shifted;
    cv::warpPerspective(right, shifted, k * rot * k.inv(), right.size(), cv::INTER_CUBIC);
    return tracker->ProcessFrame({1000000000LL + 50000000LL * i, left, shifted});
  };
  for (double pitch : {-.48, .55}) {
    tracker->Reset();
    replay(0, pitch);
    replay(1, pitch);
    replay(2, pitch);
    const auto result = replay(3, pitch);
    ASSERT_GE(result.num_stereo_matches, 25);
    EXPECT_LT(result.mean_stereo_epipolar_err_px, .10);
  }
  tracker->Reset();
  replay(0, 0.);
  replay(1, .55);
  replay(2, 0.);
  replay(3, 0.);
  const auto clean = replay(4, 0.);
  ASSERT_GE(clean.num_stereo_matches, 25);
  EXPECT_LT(clean.mean_stereo_epipolar_err_px, .05);
}

TEST(HfNetFrontendTest, StartupAlignmentReducesFieldDependentEpipolarError) {
  VioConfig c;
  c.rig = MakeTestRig();
  c.frontend.max_features = 48;
  c.frontend.min_feature_dist_px = 12;
  c.frontend.stereo_refine_gain = .5;
  cv::Mat tex(200, 400, CV_8UC1);
  cv::RNG(42).fill(tex, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(tex, tex, {5, 5}, 1.);
  const cv::Mat left = tex(cv::Rect(40, 0, 320, 200));
  const cv::Mat right = tex(cv::Rect(50, 0, 320, 200));
  const cv::Matx33d K(250., 0., 160., 0., 250., 100., 0., 0., 1.);
  const double a = .007;
  const cv::Matx33d pitch(1., 0., 0., 0., std::cos(a), -std::sin(a), 0., std::sin(a), std::cos(a));
  cv::Matx33d changed = K;
  changed(1, 1) *= .997;
  cv::Mat shifted;
  cv::warpPerspective(right, shifted, changed * pitch * K.inv(), right.size());
  auto fe = MakeHfDirect(c, std::make_shared<SyntheticHfNetBackend>());
  auto replay = [&](int i) {
    return fe->ProcessFrame({1000000000 + 50000000LL * i, left, shifted});
  };
  EXPECT_LT(replay(0).num_stereo_matches, 10);
  replay(1);
  replay(2);
  const auto aligned = replay(3);
  EXPECT_GE(aligned.num_stereo_matches, 25);
  EXPECT_LT(aligned.mean_stereo_epipolar_err_px, .09);
  fe->Reset();
  EXPECT_LT(replay(4).num_stereo_matches, 10);
}

TEST(HfNetFrontendTest, ShortOutageRestartRequiresContinuousImuAndNewStereoMotion) {
  const char* path = std::getenv("R680_TEST_HFNET_LOCAL");
  if (!path || !*path)
    GTEST_SKIP() << "Set R680_TEST_HFNET_LOCAL to the two-output ONNX model";
  VioConfig c;
  c.rig = MakeTestRig();
  c.frontend.mode = FrontendMode::kHfDirect;
  c.frontend.max_features = 100;
  c.frontend.min_feature_dist_px = 12;
  c.frontend.direct_interval = 3;
  c.loop_closure.onnx_model_path = path;
  c.edge_aligner.mode = EdgeAlignerMode::kOff;
  c.backend.enable_local_map_reproj = false;
  c.guard.direct_restart_horizon_s = 1.5;
  c.guard.degraded_max_frames = 3;
  cv::Mat old_scene(200, 360, CV_8UC1), new_scene(200, 360, CV_8UC1);
  cv::RNG rng(823);
  for (auto image : {&old_scene, &new_scene}) {
    rng.fill(*image, cv::RNG::UNIFORM, 0, 255);
    for (int j = 0; j < 180; ++j)
      cv::rectangle(
          *image,
          {rng.uniform(0, 340), rng.uniform(0, 180), rng.uniform(6, 24), rng.uniform(6, 24)},
          cv::Scalar(rng.uniform(0, 2) * 255), cv::FILLED);
    cv::GaussianBlur(*image, *image, {5, 5}, 1.);
  }
  const cv::Mat black = cv::Mat::zeros(200, 360, CV_8U);
  for (bool dropout : {false, true}) {
    StereoInertialVio vio(c);
    const TimestampNs start = 1000000000;
    int sample = -110;
    auto push = [&](int k, const cv::Mat& img) {
      for (; sample <= 10 * k; ++sample) {
        if (dropout && sample > 10 && sample < 20)
          continue;
        vio.PushImu({start + sample * 5000000LL, Vec3d::Zero(), {0, 0, kGravityMagnitude}});
      }
      return vio.PushStereo(
          {start + k * 50000000LL, img(cv::Rect(5, 0, 320, 200)), img(cv::Rect(15, 0, 320, 200))});
    };
    auto initial = push(0, old_scene);
    ASSERT_TRUE(initial.valid_output) << initial.tracked_features << "/" << initial.stereo_features;
    for (int i = 1; i <= 5; ++i)
      EXPECT_FALSE(push(i, black).valid_output);
    ASSERT_EQ(vio.RelocEntryCount(), 1u);
    EXPECT_FALSE(push(6, new_scene).valid_output);
    EXPECT_EQ(push(7, new_scene).valid_output, !dropout);
    EXPECT_EQ(vio.InertialRestartCount(), dropout ? 0u : 1u);
    EXPECT_EQ(vio.RelocSuccessCount(), 0u);
    vio.Reset();
    EXPECT_EQ(vio.InertialRestartCount(), 0u);
  }
}

TEST(HfNetFrontendTest, InvalidOrStaleImuDoesNotPolluteConditionerHistory) {
  VioConfig c;
  c.rig = MakeTestRig();
  c.imu.reject_impulses = true;
  StereoInertialVio vio(c);
  vio.PushImu({10000000, Vec3d::Zero(), Vec3d::Zero()});
  for (auto t : {5000000, 10000000})
    vio.PushImu({t, Vec3d::Constant(9.), Vec3d::Zero()});
  vio.PushImu({15000000, Vec3d::Constant(NAN), Vec3d::Zero()});
  EXPECT_EQ(vio.ImuStats().gyro_repairs, 0u);
  vio.PushImu({15000000, Vec3d::Constant(9.), Vec3d::Zero()});
  EXPECT_EQ(vio.ImuStats().gyro_repairs, 3u);
  EXPECT_EQ(vio.ImuStats().timing_resets, 0u);
  vio.Reset();
  EXPECT_EQ(vio.ImuStats().gyro_repairs, 0u);
}

TEST(HfNetFrontendTest, ConsistencyRejectsCoherentLocalMotionButNotWholeImageMotion) {
  VioConfig c;
  c.rig = MakeTestRig();
  c.frontend.max_features = 48;
  c.frontend.min_feature_dist_px = 12;
  c.frontend.motion_consistency = true;
  c.frontend.direct_interval = 3;
  cv::Mat tex(200, 400, CV_8UC1);
  cv::RNG(42).fill(tex, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(tex, tex, {5, 5}, 1.);
  auto frame = [&](int i, bool local) {
    auto view = [&](int x) {
      cv::Mat image = tex(cv::Rect(x, 0, 320, 200)).clone();
      if (i) {
        const int width = local ? 145 : 320;
        tex(cv::Rect(x - 6, 0, width, 200)).copyTo(image(cv::Rect(0, 0, width, 200)));
      }
      return image;
    };
    return StereoFrame{1000000000 + i * 50000000LL, view(40), view(50)};
  };
  // Both an IMU outage and a missed camera frame invalidate the motion gate.
  for (bool gap : {true, false}) {
    auto fe = MakeHfDirect(c, std::make_shared<SyntheticHfNetBackend>());
    ASSERT_GE(fe->ProcessFrame(frame(0, true)).num_stereo_matches, 30);
    if (gap)
      fe->SetTranslationPrediction(Vec3d::Zero());
    else
      fe->SetTranslationPrediction(Vec3d::Zero(), std::nullopt);
    fe->ProcessFrame(frame(gap ? 2 : 1, true));
    EXPECT_EQ(fe->MotionRejections(), 0u);
  }
  for (bool local : {true, false}) {
    auto fe = MakeHfDirect(c, std::make_shared<SyntheticHfNetBackend>());
    ASSERT_GE(fe->ProcessFrame(frame(0, local)).num_stereo_matches, 30);
    fe->SetTranslationPrediction(Vec3d::Zero());
    const auto next = fe->ProcessFrame(frame(1, local));
    if (local) {
      EXPECT_GE(fe->MotionRejections(), 8u);
      EXPECT_GE(next.num_temporal_inliers, 12);
      for (const auto& f : next.features)
        if (f.age > 1) {
          EXPECT_GT(f.uv_left.x(), 140);
        }
    } else {
      EXPECT_EQ(fe->MotionRejections(), 0u);
      EXPECT_GE(next.num_temporal_inliers, 30);
    }
  }
}


namespace {
struct CabinStream {
  cv::Mat wall = cv::Mat(200, 360, CV_8UC1);
  cv::Mat blank = cv::Mat::zeros(200, 360, CV_8U);
  TimestampNs start = 1000000000;
  int sample = -110;
  VioConfig cfg;
  CabinStream() {
    cfg.rig = MakeTestRig();
    cfg.frontend.mode = FrontendMode::kHfDirect;
    cfg.frontend.max_features = 100;
    cfg.frontend.min_feature_dist_px = 12;
    cfg.frontend.direct_interval = 3;
    cfg.edge_aligner.mode = EdgeAlignerMode::kOff;
    cfg.backend.enable_local_map_reproj = false;
    cfg.backend.estimate_td = false;
    cfg.backend.hold_confirmed_rest = true;
    cfg.backend.enable_lm = true;
    cv::RNG rng(823);
    rng.fill(wall, cv::RNG::UNIFORM, 0, 255);
    for (int j = 0; j < 180; ++j)
      cv::rectangle(
          wall, {rng.uniform(0, 340), rng.uniform(0, 180), rng.uniform(6, 24), rng.uniform(6, 24)},
          cv::Scalar(rng.uniform(0, 2) * 255), cv::FILLED);
    cv::GaussianBlur(wall, wall, {5, 5}, 1.);
  }
  VioEstimate Push(StereoInertialVio& vio, int k, bool black = false, double speed = .8,
                   int launch_sample = 400) {
    for (; sample <= 10 * k; ++sample) {
      const int j = sample - launch_sample;
      const double a = speed * ((j > 0 && j <= 200) - (j > 600 && j <= 800));
      vio.PushImu({start + sample * 5000000LL, Vec3d::Zero(), {0, -kGravityMagnitude - a, 0}});
    }
    const auto& img = black ? blank : wall;
    return vio.PushStereo(
        {start + k * 50000000LL, img(cv::Rect(5, 0, 320, 200)), img(cv::Rect(15, 0, 320, 200))});
  }
};
}  // namespace

TEST(HfNetFrontendTest, CabinShadowSeesBlindFacingRideWithoutChangingOdometry) {
  const char* path = std::getenv("R680_TEST_HFNET_LOCAL");
  if (!path || !*path)
    GTEST_SKIP();
  CabinStream a, b;
  a.cfg.loop_closure.onnx_model_path = b.cfg.loop_closure.onnx_model_path = path;
  b.cfg.elevator.mode = ElevatorMode::kShadow;
  StereoInertialVio raw(a.cfg), shadow(b.cfg);
  bool entered = false, stopped = false;
  for (int i = 0; i <= 150; ++i) {
    const auto x = a.Push(raw, i), y = b.Push(shadow, i);
    EXPECT_EQ(x.valid_output, y.valid_output);
    EXPECT_TRUE(x.t_w_b.matrix().isApprox(y.t_w_b.matrix(), 1e-10));
    const auto s = shadow.LatestCabin();
    if (s.event == CabinEvent::kEnter) {
      EXPECT_GT(i, 40);
      EXPECT_LT(i, 60);
      entered = true;
    }
    if (s.height_m) {
      EXPECT_GT(i, 120);
      EXPECT_NEAR(*s.height_m, 2.4, .08);
      stopped = true;
    }
  }
  EXPECT_TRUE(entered);
  EXPECT_TRUE(stopped);
  shadow.Reset();
  EXPECT_EQ(shadow.LatestCabin().event, CabinEvent::kNone);
}

TEST(HfNetFrontendTest, CabinWithoutEnoughRestDoesNotTreatBrakingAsLaunch) {
  const char* path = std::getenv("R680_TEST_HFNET_LOCAL");
  if (!path || !*path)
    GTEST_SKIP();
  CabinStream b;
  b.cfg.loop_closure.onnx_model_path = path;
  b.cfg.elevator.mode = ElevatorMode::kRelative;
  StereoInertialVio vio(b.cfg);
  // Launch before a full second of stationary observations is available.
  // During the following coast, image and IMU alone look just like rest.
  for (int i = 0; i <= 130; ++i) {
    const auto est = b.Push(vio, i, false, .8, 180);
    if (i == 18) {
      ASSERT_TRUE(est.valid_output);
    }
    ASSERT_NE(vio.LatestCabin().event, CabinEvent::kEnter) << i;
  }
}

TEST(HfNetFrontendTest, CabinRelativeCorrectsTheCandidateWindowAndKeepsPredictionsLocal) {
  const char* path = std::getenv("R680_TEST_HFNET_LOCAL");
  if (!path || !*path)
    GTEST_SKIP();
  CabinStream b;
  b.cfg.loop_closure.onnx_model_path = path;
  b.cfg.elevator.mode = ElevatorMode::kRelative;
  StereoInertialVio vio(b.cfg);
  SE3d start;
  bool confirmed = false;
  for (int i = 0; i <= 150; ++i) {
    auto est = b.Push(vio, i);
    if (i == 40) {
      ASSERT_TRUE(est.valid_output);
      start = est.t_w_b;
    }
    auto state = vio.LatestCabin();
    if (state.event == CabinEvent::kEnter) {
      confirmed = true;
      auto history = vio.TakeCabinRevisions();
      ASSERT_GE(history.size(), 5u);
      EXPECT_EQ(history.front().timestamp_ns, b.start + 41 * 50000000LL);
      EXPECT_EQ(history.back().timestamp_ns, est.timestamp_ns - 50000000LL);
      for (const auto& rev : history) {
        EXPECT_TRUE(rev.valid_output);
        EXPECT_LT((rev.t_w_b.translation() - start.translation()).norm(), .01);
      }
      EXPECT_TRUE(vio.TakeCabinRevisions().empty());
    }
    if (confirmed) {
      ASSERT_TRUE(est.valid_output) << i;
      EXPECT_LT((est.t_w_b.translation() - start.translation()).norm(), .01) << i;
      EXPECT_LT((start.so3().inverse() * est.t_w_b.so3()).log().norm(), .01);
      if (i == 51) {
        for (; b.sample <= 520; ++b.sample)
          vio.PushImu(
              {b.start + b.sample * 5000000LL, Vec3d::Zero(), {0, -kGravityMagnitude - .8, 0}});
        const auto prediction = vio.PredictLatestOdometry();
        ASSERT_TRUE(prediction);
        EXPECT_LT(prediction->velocity_w.norm(), .01);
      }
    }
  }
  EXPECT_TRUE(confirmed);
}

TEST(HfNetFrontendTest, CabinWheelHoldRequiresFreshStoppedWheelsAndNeverFakesVision) {
  const char* path = std::getenv("R680_TEST_HFNET_LOCAL");
  if (!path || !*path)
    GTEST_SKIP();
  for (int condition = 0; condition < 4; ++condition) {
    CabinStream b;
    b.cfg.loop_closure.onnx_model_path = path;
    b.cfg.elevator.mode = ElevatorMode::kRelative;
    b.cfg.elevator.require_wheel = true;
    StereoInertialVio vio(b.cfg);
    SE3d last;
    bool held = false, aborted = false, entered = false;
    for (int i = 0; i < 94; ++i) {
      const auto t = b.start + i * 50000000LL;
      if (condition != 3 && !(condition == 1 && i >= 75))
        vio.PushWheel({t, condition == 2 && i >= 75 ? .2 : 0., 0.});
      const auto est = b.Push(vio, i, i >= 68 && i < 89);
      const auto status = vio.LatestCabin();
      if (i == 67)
        last = est.t_w_b;
      if (status.event == CabinEvent::kEnter)
        entered = true;
      if (status.event == CabinEvent::kAbort)
        aborted = true;
      if (condition == 0 && i == 86) {
        ASSERT_TRUE(status.held_pose.has_value());
        EXPECT_FALSE(est.valid_output);
        EXPECT_TRUE(status.held_pose->matrix().isApprox(last.matrix()));
        EXPECT_GT(status.held_s, .8);
        held = true;
      }
      if ((condition == 1 || condition == 2) && i >= 76) {
        EXPECT_FALSE(status.held_pose);
      }
    }
    EXPECT_EQ(condition == 0, held);
    EXPECT_EQ(condition != 3, entered);
    EXPECT_EQ(condition == 1 || condition == 2, aborted);
  }
}

TEST(HfNetFrontendTest, CabinSwitchPreservesRelocalizationAcrossAnAbortedRide) {
  const char* path = std::getenv("R680_TEST_HFNET_LOCAL");
  if (!path || !*path)
    GTEST_SKIP();
  CabinStream b;
  b.cfg.loop_closure.onnx_model_path = path;
  b.cfg.elevator.mode = ElevatorMode::kRelative;
  StereoInertialVio vio(b.cfg);
  bool entered = false, aborted = false;
  for (int i = 0; i < 105; ++i) {
    auto est = b.Push(vio, i, i >= 68 && i < 98);
    const auto status = vio.LatestCabin();
    if (status.event == CabinEvent::kEnter)
      entered = true;
    if (status.event == CabinEvent::kAbort)
      aborted = true;
    if (i >= 68 && i < 98) {
      EXPECT_FALSE(est.valid_output);
      EXPECT_FALSE(status.held_pose);
    }
    if (i >= 99) {
      EXPECT_TRUE(est.valid_output) << i;
    }
  }
  EXPECT_TRUE(entered);
  EXPECT_TRUE(aborted);
  EXPECT_EQ(vio.SegmentId(), 0u);
}

}  // namespace r680_vio
