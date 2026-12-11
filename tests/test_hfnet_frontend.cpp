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

}  // namespace r680_vio
