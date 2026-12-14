#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <opencv2/core.hpp>
#include <random>

#include "r680_vio/loop/feature_net.hpp"
#include "r680_vio/loop/onnx_backend.hpp"

namespace r680_vio {
namespace {

HfNetRawOutput MakeSyntheticHfNetOutput(const std::vector<std::pair<int, int>>& peaks, int seed) {
  HfNetRawOutput raw;
  raw.input_width = 320;
  raw.input_height = 200;
  raw.grid_w = 40;
  raw.grid_h = 25;
  raw.local_dim = 32;  // Compact dim for fast unit test
  raw.global_dim = 64;

  const int spatial = raw.grid_h * raw.grid_w;
  raw.score_logits.assign(static_cast<size_t>(65 * spatial), -5.0F);
  // Set dustbin channel (64) high everywhere by default.
  for (int i = 0; i < spatial; ++i) {
    raw.score_logits[static_cast<size_t>(64 * spatial + i)] = 2.0F;
  }

  // Activate requested pixel peaks in the 64 spatial channels.
  for (const auto& [px, py] : peaks) {
    const int gx = px / 8;
    const int gy = py / 8;
    const int c = (py % 8) * 8 + (px % 8);
    raw.score_logits[static_cast<size_t>(c * spatial + gy * raw.grid_w + gx)] = 6.0F;
  }

  // Deterministic distinctive local descriptors per spatial cell.
  std::mt19937 rng(static_cast<uint32_t>(seed));
  std::normal_distribution<float> dist(0.0F, 1.0F);
  raw.local_desc_map.resize(static_cast<size_t>(raw.local_dim * spatial));
  for (auto& v : raw.local_desc_map) {
    v = dist(rng);
  }
  raw.global_desc_raw.resize(static_cast<size_t>(raw.global_dim));
  for (auto& v : raw.global_desc_raw) {
    v = dist(rng);
  }
  return raw;
}

TEST(FeatureNetTest, PublishedScoreMapRetainsProbabilityAndImageCoordinates) {
  HfNetRawOutput raw = MakeSyntheticHfNetOutput({}, 42);
  raw.score_logits.clear();
  raw.score_map.assign(raw.input_width * raw.input_height, 0.0F);
  raw.score_map[20 * raw.input_width + 24] = 0.25F;
  HfNetLoopDetector detector({});
  const auto features = detector.PostProcess(1, 0, 640, 400, raw);
  ASSERT_EQ(features.scores.size(), 1U);
  EXPECT_FLOAT_EQ(features.scores[0], 0.25F);
  EXPECT_DOUBLE_EQ(features.keypoints_px[0].x(), 49.0);
  EXPECT_DOUBLE_EQ(features.keypoints_px[0].y(), 41.0);
  EXPECT_NEAR(features.local_descriptors.col(0).norm(), 1.0F, 1e-5F);
}

TEST(FeatureNetTest, BoundedDatabaseRetainsOnlyRecentFeatures) {
  HfNetPostProcConfig cfg;
  cfg.max_database_frames = 2;
  HfNetLoopDetector db(cfg);
  for (int i = 1; i <= 3; ++i) {
    LoopKeyframeFeatures f;
    f.frame_id = i;
    db.AddKeyframe(std::move(f));
  }
  EXPECT_EQ(db.DatabaseSize(), 2u);
  EXPECT_FALSE(db.Find(1));
  EXPECT_TRUE(db.Find(2));
  EXPECT_TRUE(db.Find(3));
  db.Reset();
  EXPECT_FALSE(db.Find(3));
}

TEST(FeatureNetTest, MissingModelAllowsOrbFallback) {
  OnnxBackendConfig config;
  config.model_path = "nonexistent-hfnet-model.onnx";
  EXPECT_EQ(LoadHfNetBackend(config), nullptr);
}

TEST(FeatureNetTest, DirectDetectionMatchesPublishedRawHeads) {
  const char* path = std::getenv("R680_TEST_HFNET_MODEL");
  if (!path)
    GTEST_SKIP() << "Set R680_TEST_HFNET_MODEL to the published ONNX export";
  OnnxBackendConfig cfg;
  cfg.model_path = path;
  const auto backend = LoadHfNetBackend(cfg);
  ASSERT_NE(backend, nullptr);
  cv::Mat input(480, 752, CV_8UC1);
  for (int y = 0; y < input.rows; ++y)
    for (int x = 0; x < input.cols; ++x)
      input.at<uchar>(y, x) = ((x / 37 + y / 29) % 2) ? 220 : 30;
  const HfNetLoopDetector detector({});
  LoopKeyframeFeatures live;
  for (const bool global : {true, false}) {
    HfNetRawOutput raw;
    ASSERT_TRUE(backend->InferWithOptions(input, &raw, global));
    auto expected = detector.PostProcess(0, 17, input.cols, input.rows, raw);
    ASSERT_FALSE(expected.keypoints_px.empty());
    ASSERT_TRUE(backend->Detect(input, 17, global, detector, &live));
    EXPECT_EQ(live.timestamp_ns, 17);
    EXPECT_EQ(live.scores, expected.scores);
    EXPECT_EQ(live.keypoints_px, expected.keypoints_px);
    EXPECT_EQ(live.local_descriptors, expected.local_descriptors);
    EXPECT_EQ(live.global_descriptor, expected.global_descriptor);
  }
}

TEST(FeatureNetTest, PublishedModelInference) {
  const char* path = std::getenv("R680_TEST_HFNET_MODEL");
  if (!path)
    GTEST_SKIP() << "Set R680_TEST_HFNET_MODEL to the published ONNX export";
  OnnxBackendConfig config;
  config.model_path = path;
  const auto model = LoadHfNetBackend(config);
  ASSERT_NE(model, nullptr);
  cv::Mat image(400, 640, CV_8UC1);
  for (int row = 0; row < image.rows; ++row) {
    for (int col = 0; col < image.cols; ++col) {
      image.at<uint8_t>(row, col) = ((row / 32 + col / 32) % 2) ? 220 : 30;
    }
  }
  HfNetRawOutput raw;
  ASSERT_TRUE(model->Infer(image, &raw));
  EXPECT_EQ(raw.score_map.size(), static_cast<size_t>(config.input_height * config.input_width));
  const auto features = HfNetLoopDetector({}).PostProcess(1, 2, image.cols, image.rows, raw);
  ASSERT_EQ(features.global_descriptor.size(), 4096);
  EXPECT_NEAR(features.global_descriptor.norm(), 1.0F, 1e-4F);
  ASSERT_FALSE(features.keypoints_px.empty());
  ASSERT_EQ(features.local_descriptors.rows(), 256);
  ASSERT_EQ(features.local_descriptors.cols(),
            static_cast<Eigen::Index>(features.keypoints_px.size()));
  for (Eigen::Index index = 0; index < features.local_descriptors.cols(); ++index) {
    const auto& point = features.keypoints_px[index];
    EXPECT_TRUE(point.x() >= 0 && point.x() < image.cols && point.y() >= 0 &&
                point.y() < image.rows);
    EXPECT_NEAR(features.local_descriptors.col(index).norm(), 1.0F, 1e-4F);
  }
}

TEST(FeatureNetTest, PostProcessNmsAndLoopRetrieval) {
  HfNetPostProcConfig cfg;
  cfg.nms_radius_px = 4;
  cfg.min_local_matches = 15;
  cfg.min_frame_gap = 10;
  HfNetLoopDetector detector(cfg);

  // Build 30 peaks spread out across 320x200 (plus 1 close neighbor that NMS must suppress).
  std::vector<std::pair<int, int>> peaks;
  for (int row = 0; row < 5; ++row) {
    for (int col = 0; col < 6; ++col) {
      peaks.emplace_back(24 + col * 48, 20 + row * 36);
    }
  }
  peaks.emplace_back(25, 21);  // Within 4 px of (24, 20) -> suppressed by NMS

  const auto raw_ref = MakeSyntheticHfNetOutput(peaks, 42);
  const auto kf_ref = detector.PostProcess(1, 1'000'000'000, 640, 400, raw_ref);
  ASSERT_EQ(kf_ref.keypoints_px.size(), 30U);
  EXPECT_NEAR(kf_ref.global_descriptor.norm(), 1.0F, 1e-5F);
  EXPECT_NEAR(kf_ref.local_descriptors.col(0).norm(), 1.0F, 1e-5F);
  detector.AddKeyframe(kf_ref);

  // Add unrelated distractor keyframes.
  for (int k = 2; k <= 12; ++k) {
    const auto raw_other = MakeSyntheticHfNetOutput(peaks, 100 + k);
    detector.AddKeyframe(
        detector.PostProcess(static_cast<FrameId>(k), k * 1'000'000'000LL, 640, 400, raw_other));
  }

  // Query frame 25 revisiting frame 1 with slight descriptor noise.
  auto raw_query = raw_ref;
  for (auto& v : raw_query.global_desc_raw)
    v += 0.05F;
  for (auto& v : raw_query.local_desc_map)
    v += 0.02F;
  const auto kf_query = detector.PostProcess(25, 25'000'000'000LL, 640, 400, raw_query);

  const auto candidates = detector.QueryLoop(kf_query, 3);
  ASSERT_FALSE(candidates.empty());
  EXPECT_EQ(candidates.front().match_frame_id, 1U);
  EXPECT_GT(candidates.front().global_similarity, 0.95F);
  EXPECT_GE(candidates.front().local_matches.size(), 25U);
}

}  // namespace
}  // namespace r680_vio
