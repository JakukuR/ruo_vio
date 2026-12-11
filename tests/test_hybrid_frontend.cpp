#include <gtest/gtest.h>

#include <cmath>
#include <opencv2/imgproc.hpp>

#include "r680_vio/frontend/local_feature_matcher.hpp"
#include "r680_vio/loop/pose_graph.hpp"

namespace r680_vio {
namespace {

cv::Mat MakeRichTextureScene(int w, int h, double shift_x, double brightness_scale,
                             double brightness_offset) {
  cv::Mat img(h, w, CV_8UC1, cv::Scalar(40));
  for (int i = 0; i < 45; ++i) {
    const int cx = static_cast<int>(std::lround(((i * 97 + 41) % (w - 80)) + 40 + shift_x));
    const int cy = ((i * 61 + 29) % (h - 80)) + 40;
    const int sz = 14 + (i % 5) * 6;
    const int col = (i % 2 == 0) ? 210 : 120;
    if (i % 3 == 0) {
      cv::rectangle(img, cv::Point(cx - sz, cy - sz), cv::Point(cx + sz, cy + sz), cv::Scalar(col),
                    -1);
      cv::rectangle(img, cv::Point(cx - sz / 2, cy - sz / 2), cv::Point(cx + sz / 2, cy + sz / 2),
                    cv::Scalar(25), -1);
    } else if (i % 3 == 1) {
      cv::circle(img, cv::Point(cx, cy), sz, cv::Scalar(col), -1);
      cv::line(img, cv::Point(cx - sz, cy), cv::Point(cx + sz, cy), cv::Scalar(20), 2);
    } else {
      std::vector<cv::Point> tri = {{cx, cy - sz}, {cx - sz, cy + sz}, {cx + sz, cy + sz}};
      cv::fillConvexPoly(img, tri, cv::Scalar(col));
    }
  }
  cv::GaussianBlur(img, img, cv::Size(3, 3), 0.7);
  cv::Mat out;
  img.convertTo(out, CV_8UC1, brightness_scale, brightness_offset);
  return out;
}

TEST(HybridFrontendTest, RecoversTracksAcrossSevereBrightnessJumpAndLargeShift) {
  CameraIntrinsics cam;
  cam.model = CameraModelType::kPinholeRadTan;
  cam.width = 640;
  cam.height = 400;
  cam.fx = 320.0;
  cam.fy = 320.0;
  cam.cx = 320.0;
  cam.cy = 200.0;
  cam.distortion = {0.0, 0.0, 0.0, 0.0};

  // Frame 0: normal lighting; Frame 1: shifted by 24 px AND dimmed to 0.35x brightness!
  const cv::Mat img0 = MakeRichTextureScene(640, 400, 0.0, 1.0, 0.0);
  const cv::Mat img1 = MakeRichTextureScene(640, 400, 24.0, 0.35, 10.0);

  LocalFeatureConfig cfg;
  cfg.max_keypoints = 300;
  CpuOrbFeatureExtractor extractor(cfg);
  const auto f0 = extractor.Extract(1, 0, img0);
  const auto f1 = extractor.Extract(2, 33'000'000, img1);

  ASSERT_GT(f0.keypoints_px.size(), 80U);
  ASSERT_GT(f1.keypoints_px.size(), 80U);
  EXPECT_EQ(f0.global_descriptor.size(), 1024);
  EXPECT_GT(f0.global_descriptor.dot(f1.global_descriptor), 0.55F);

  // Pretend previous KLT features lived at f0 keypoints and all KLT tracks were lost.
  std::vector<TrackedFeature> prev_klt;
  for (size_t i = 0; i < f0.keypoints_px.size(); ++i) {
    TrackedFeature tf;
    tf.id = static_cast<FeatureId>(100 + i);
    tf.uv_left = f0.keypoints_px[i];
    tf.age = 5;
    prev_klt.push_back(tf);
  }

  HybridLocalFeatureMatcher matcher(cfg, cam);
  std::vector<TrackedFeature> curr_klt;
  const int recovered = matcher.RecoverLostTracks(f0, f1, prev_klt, SO3d(), 12.0, 150, &curr_klt);
  EXPECT_GT(recovered, 25);
  for (const auto& tf : curr_klt) {
    EXPECT_EQ(tf.age, 6);
    const size_t orig_idx = static_cast<size_t>(tf.id - 100);
    const double dx = tf.uv_left.x() - f0.keypoints_px[orig_idx].x();
    const double dy = tf.uv_left.y() - f0.keypoints_px[orig_idx].y();
    EXPECT_NEAR(dx, 24.0, 3.0);
    EXPECT_NEAR(dy, 0.0, 3.0);
  }
  curr_klt.clear();
  int checked = 0;
  EXPECT_EQ(matcher.RecoverLostTracks(f0, f1, prev_klt, SO3d(), 12.0, 150, &curr_klt,
                                      [&](const Vec2d&, Vec2d*) {
                                        ++checked;
                                        return false;
                                      }),
            0);
  EXPECT_GT(checked, 0);
  EXPECT_TRUE(curr_klt.empty());
}

TEST(HybridFrontendTest, StereoOrbTriangulationPopulatesAccurate3DPoints) {
  CameraIntrinsics cam;
  cam.model = CameraModelType::kPinholeRadTan;
  cam.width = 640;
  cam.height = 400;
  cam.fx = 320.0;
  cam.fy = 320.0;
  cam.cx = 320.0;
  cam.cy = 200.0;
  cam.distortion = {0.0, 0.0, 0.0, 0.0};

  // Baseline = 0.10 m, constant depth Z = 2.0 m => disparity = fx * B / Z = 16 px.
  const SE3d t_c1_c0(SO3d(), Vec3d(-0.10, 0.0, 0.0));
  const cv::Mat left = MakeRichTextureScene(640, 400, 0.0, 1.0, 0.0);
  const cv::Mat right = MakeRichTextureScene(640, 400, -16.0, 1.0, 0.0);

  const auto cam_l = CameraModel::Create(cam);
  const auto cam_r = CameraModel::Create(cam);
  CpuOrbFeatureExtractor extractor;
  const auto feats = extractor.ExtractWithStereo(1, 0, left, right, *cam_l, *cam_r, t_c1_c0);

  int valid_3d = 0;
  double depth_err_sum = 0.0;
  for (size_t i = 0; i < feats.has_3d.size(); ++i) {
    if (feats.has_3d[i] != 0) {
      ++valid_3d;
      depth_err_sum += std::abs(feats.keypoints_3d_cam[i].z() - 2.0);
    }
  }
  ASSERT_GT(valid_3d, 30);
  EXPECT_LT(depth_err_sum / static_cast<double>(valid_3d), 0.12);
}

}  // namespace
}  // namespace r680_vio
