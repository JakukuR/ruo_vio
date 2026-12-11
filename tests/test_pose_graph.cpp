#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <random>

#include "r680_vio/loop/onnx_backend.hpp"
#include "r680_vio/loop/pose_graph.hpp"

namespace r680_vio {
namespace {

TEST(PoseGraphTest, PnPRansacHandlesOutliersOnDoubleSphereFisheye) {
  CameraIntrinsics intr;
  intr.model = CameraModelType::kDoubleSphere;
  intr.width = 640;
  intr.height = 400;
  intr.fx = 280.0;
  intr.fy = 280.0;
  intr.cx = 320.0;
  intr.cy = 200.0;
  intr.distortion = {-0.15, 0.55};

  Mat3d r_bc;
  r_bc << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  const SE3d t_b_c0(SO3d(r_bc), Vec3d(0.1, 0.04, 0.0));
  const auto cam = CameraModel::Create(intr);

  // True body motion from historical frame 1 to query frame 30.
  const SE3d t_b_from_to_gt(SO3d::exp(Vec3d(0.05, -0.08, 0.15)), Vec3d(0.35, -0.25, 0.12));
  const SE3d t_cq_cm_gt = (t_b_c0.inverse() * t_b_from_to_gt * t_b_c0).inverse();

  std::mt19937 rng(77);
  std::uniform_real_distribution<double> dx(-1.5, 1.5);
  std::uniform_real_distribution<double> dy(-1.0, 1.0);
  std::uniform_real_distribution<double> dz(1.5, 5.5);
  std::normal_distribution<double> noise(0.0, 0.5);

  LoopKeyframeFeatures match_kf;
  match_kf.frame_id = 1;
  LoopKeyframeFeatures query_kf;
  query_kf.frame_id = 30;
  LoopMatchCandidate cand;
  cand.query_frame_id = 30;
  cand.match_frame_id = 1;
  cand.global_similarity = 0.96F;

  for (int i = 0; i < 60; ++i) {
    const Vec3d p_cm(dx(rng), dy(rng), dz(rng));
    Vec2d uv_m;
    Vec2d uv_q;
    if (!cam->Project(p_cm, &uv_m) || !cam->Project(t_cq_cm_gt * p_cm, &uv_q)) {
      continue;
    }
    const int idx = static_cast<int>(match_kf.keypoints_px.size());
    match_kf.keypoints_px.push_back(uv_m);
    match_kf.keypoints_3d_cam.push_back(p_cm);
    match_kf.has_3d.push_back(1);

    // Inject 25% gross outlier matches to verify RANSAC robustness.
    if (i % 4 == 0) {
      query_kf.keypoints_px.emplace_back(std::clamp(uv_q.x() + 120.0, 10.0, 620.0),
                                         std::clamp(uv_q.y() - 90.0, 10.0, 380.0));
    } else {
      query_kf.keypoints_px.push_back(uv_q + Vec2d(noise(rng), noise(rng)));
    }
    cand.local_matches.emplace_back(idx, idx);
  }

  LoopGeometryConfig gcfg;
  LoopGeometryVerifier verifier(gcfg, intr, t_b_c0);
  const auto verified = verifier.Verify(query_kf, match_kf, cand);

  ASSERT_TRUE(verified.valid);
  EXPECT_GE(verified.num_inliers, 35);
  const SE3d err = t_b_from_to_gt.inverse() * verified.t_b_from_to;
  EXPECT_LT(err.translation().norm(), 0.02);
  EXPECT_LT(err.so3().log().norm() * 180.0 / std::numbers::pi, 0.5);
}

TEST(PoseGraphTest, AsyncLoopClosureClosesDriftingSixDofSquareLoop) {
  CameraIntrinsics intr;
  intr.model = CameraModelType::kDoubleSphere;
  intr.width = 640;
  intr.height = 400;
  intr.fx = 280.0;
  intr.fy = 280.0;
  intr.cx = 320.0;
  intr.cy = 200.0;
  intr.distortion = {-0.15, 0.55};
  const auto cam = CameraModel::Create(intr);
  const SE3d t_b_c0(SO3d(), Vec3d::Zero());

  HfNetPostProcConfig loop_cfg;
  loop_cfg.min_frame_gap = 15;
  loop_cfg.min_local_matches = 20;
  LoopGeometryConfig geom_cfg;
  PoseGraphConfig pg_cfg;

  AsyncLoopClosureManager manager(loop_cfg, geom_cfg, pg_cfg, intr, t_b_c0);

  // Build 40 keyframes on a 4m x 4m 3D non-flat square loop returning to origin at frame 40,
  // with accumulated odometry drift of ~0.65 m (x:+0.45, y:-0.35, z:+0.30).
  constexpr int kNumKf = 40;
  std::vector<SE3d> gt_poses(kNumKf);
  std::vector<SE3d> odom_poses(kNumKf);
  for (int i = 0; i < kNumKf; ++i) {
    const double s = static_cast<double>(i) / static_cast<double>(kNumKf - 1);
    const double angle = 2.0 * std::numbers::pi * s;
    const Vec3d p_gt(2.0 * (1.0 - std::cos(angle)), 2.0 * std::sin(angle), 0.3 * std::sin(angle));
    const SO3d r_gt = SO3d::rotZ(angle);
    gt_poses[static_cast<size_t>(i)] = SE3d(r_gt, p_gt);

    const Vec3d drift(0.45 * s, -0.35 * s, 0.30 * s);
    odom_poses[static_cast<size_t>(i)] = SE3d(r_gt * SO3d::rotZ(0.08 * s), p_gt + drift);
  }

  // Synthesize distinct HF-Net features for keyframes; keyframe 39 revisits keyframe 0's scene.
  std::mt19937 rng(123);
  std::normal_distribution<float> fdist(0.0F, 1.0F);
  auto make_kf_feats = [&](FrameId fid, const Eigen::VectorXf& gdesc, const Eigen::MatrixXf& ldesc,
                           const std::vector<Vec3d>& pts3d) {
    LoopKeyframeFeatures f;
    f.frame_id = fid;
    f.timestamp_ns = static_cast<TimestampNs>(fid * 500'000'000LL);
    f.global_descriptor = gdesc.normalized();
    f.local_descriptors = ldesc;
    for (const auto& p : pts3d) {
      Vec2d uv;
      if (cam->Project(p, &uv)) {
        f.keypoints_px.push_back(uv);
        f.keypoints_3d_cam.push_back(p);
        f.has_3d.push_back(1);
      }
    }
    return f;
  };

  std::vector<Vec3d> landmark_pts;
  for (int r = -2; r <= 2; ++r) {
    for (int c = -3; c <= 3; ++c) {
      landmark_pts.emplace_back(0.35 * c, 0.25 * r, 2.5 + 0.1 * std::abs(c));
    }
  }
  Eigen::VectorXf ref_g(64);
  for (int i = 0; i < 64; ++i)
    ref_g(i) = fdist(rng);
  Eigen::MatrixXf ref_l(32, static_cast<Eigen::Index>(landmark_pts.size()));
  for (Eigen::Index c = 0; c < ref_l.cols(); ++c) {
    for (Eigen::Index r = 0; r < ref_l.rows(); ++r)
      ref_l(r, c) = fdist(rng);
    ref_l.col(c).normalize();
  }

  for (int i = 0; i < kNumKf; ++i) {
    const FrameId fid = static_cast<FrameId>(i + 1);
    if (i == 0 || i == kNumKf - 1) {
      manager.SubmitKeyframeFeatures(fid, odom_poses[static_cast<size_t>(i)],
                                     make_kf_feats(fid, ref_g, ref_l, landmark_pts));
    } else {
      Eigen::VectorXf g(64);
      for (int k = 0; k < 64; ++k)
        g(k) = fdist(rng);
      Eigen::MatrixXf l(32, 10);
      for (int c = 0; c < 10; ++c) {
        for (int r = 0; r < 32; ++r)
          l(r, c) = fdist(rng);
        l.col(c).normalize();
      }
      manager.SubmitKeyframeFeatures(fid, odom_poses[static_cast<size_t>(i)],
                                     make_kf_feats(fid, g, l, {}));
    }
  }

  manager.WaitUntilIdle();
  ASSERT_EQ(manager.LoopCount(), 1U);

  const auto closed_last = manager.OptimizedPose(static_cast<FrameId>(kNumKf));
  ASSERT_TRUE(closed_last.has_value());
  const double raw_drift = (odom_poses.back().translation() - gt_poses.back().translation()).norm();
  const double closed_err = (closed_last->translation() - gt_poses.back().translation()).norm();
  EXPECT_GT(raw_drift, 0.5);
  EXPECT_LT(closed_err, 0.03) << "Loop closure should collapse 0.64m drift; got " << closed_err;

  // Verify MapFromOdom() maps the drifted final odom pose back onto ground-truth origin,
  // and F1: 4-DoF Pose Graph keeps T_map_odom roll & pitch strictly < 0.1 deg.
  const SE3d t_map_odom = manager.MapFromOdom();
  const Mat3d r_mo = t_map_odom.so3().matrix();
  const double tilt_deg =
      std::acos(std::clamp(r_mo(2, 2), -1.0, 1.0)) * 180.0 / std::numbers::pi;
  EXPECT_LT(tilt_deg, 0.1) << "4-DoF T_map_odom tilt must be < 0.1 deg, got " << tilt_deg;
  const SE3d corrected = t_map_odom * odom_poses.back();
  EXPECT_LT((corrected.translation() - gt_poses.back().translation()).norm(), 0.03);
  manager.Reset();
  EXPECT_EQ(manager.LoopCount(), 0U);
  EXPECT_TRUE(manager.AllOptimizedPoses().empty());
  EXPECT_LT(manager.MapFromOdom().log().norm(), 1e-12);
  manager.SubmitOdometryOnly(1, SE3d());
  manager.WaitUntilIdle();
  ASSERT_EQ(manager.AllOptimizedPoses().size(), 1U);
  EXPECT_LT(manager.OptimizedPose(1)->log().norm(), 1e-12);
}

TEST(PoseGraphTest, RejectsMismatchedDescriptorTypes) {
  HfNetPostProcConfig cfg;
  cfg.min_frame_gap = 1;
  cfg.min_local_matches = 1;
  cfg.min_global_similarity = 0.5F;
  HfNetLoopDetector detector(cfg);

  LoopKeyframeFeatures kf_hf;
  kf_hf.frame_id = 1;
  kf_hf.descriptor_type = DescriptorType::kHfNet;
  kf_hf.global_descriptor = Eigen::VectorXf::Unit(64, 0);
  kf_hf.local_descriptors = Eigen::MatrixXf::Identity(32, 4);
  detector.AddKeyframe(kf_hf);

  LoopKeyframeFeatures kf_orb = kf_hf;
  kf_orb.frame_id = 50;
  kf_orb.descriptor_type = DescriptorType::kOrb;
  EXPECT_TRUE(detector.QueryLoop(kf_orb, 3).empty());

  LoopKeyframeFeatures kf_hf2 = kf_hf;
  kf_hf2.frame_id = 50;
  EXPECT_EQ(detector.QueryLoop(kf_hf2, 3).size(), 1U);
}

TEST(PoseGraphTest, OnnxBackendHandlesMissingModelGracefully) {
  OnnxBackendConfig cfg;
  cfg.model_path = "/nonexistent/hfnet.onnx";
  OnnxFeatureBackend backend(cfg);
  EXPECT_FALSE(backend.IsLoaded());
  HfNetRawOutput raw;
  EXPECT_FALSE(backend.Infer(cv::Mat(200, 320, CV_8UC1, cv::Scalar(128)), &raw));
}

TEST(PoseGraphTest, MergesDisconnectedReinitSegmentViaLoopClosure) {
  PoseGraph6DoF pg(PoseGraphConfig{});
  // Segment 0: moves from (0,0,0) -> (2,0,0) -> (4,0,0)
  pg.AddKeyframe(1, SE3d(SO3d(), Vec3d(0.0, 0.0, 0.0)), 0);
  pg.AddKeyframe(2, SE3d(SO3d(), Vec3d(2.0, 0.0, 0.0)), 0);
  pg.AddKeyframe(3, SE3d(SO3d(), Vec3d(4.0, 0.0, 0.0)), 0);
  EXPECT_TRUE(pg.IsLatestSegmentMerged());

  // Segment 1 (re-initialized after blackout at true map pose (3, 1, 0), yaw=+0.5 rad,
  // but starts at local odom origin (0, 0, 0), yaw=0).
  const SE3d t_map_seg1_true(SO3d::rotZ(0.5), Vec3d(3.0, 1.0, 0.0));
  const SE3d seg1_kf101(SO3d(), Vec3d(0.0, 0.0, 0.0));
  const SE3d seg1_kf102(SO3d::rotZ(0.1), Vec3d(1.0, 0.2, 0.0));
  pg.AddKeyframe(101, seg1_kf101, 1);
  pg.AddKeyframe(102, seg1_kf102, 1);
  EXPECT_FALSE(pg.IsLatestSegmentMerged());

  // Cross-segment loop closure: kf 2 (seg 0) observes kf 102 (seg 1).
  const SE3d true_kf2(SO3d(), Vec3d(2.0, 0.0, 0.0));
  const SE3d true_kf102 = t_map_seg1_true * seg1_kf102;
  VerifiedLoopConstraint lc;
  lc.valid = true;
  lc.from_id = 2;
  lc.to_id = 102;
  lc.t_b_from_to = true_kf2.inverse() * true_kf102;
  lc.num_inliers = 30;
  ASSERT_TRUE(pg.AddLoopConstraint(lc));
  ASSERT_TRUE(pg.Optimize());
  EXPECT_TRUE(pg.IsLatestSegmentMerged());

  const auto opt101 = pg.OptimizedPose(101);
  const auto opt102 = pg.OptimizedPose(102);
  ASSERT_TRUE(opt101.has_value());
  ASSERT_TRUE(opt102.has_value());
  EXPECT_LT((opt101->translation() - (t_map_seg1_true * seg1_kf101).translation()).norm(), 0.02);
  EXPECT_LT((opt102->translation() - true_kf102.translation()).norm(), 0.02);

  // T_map_odom must align Segment 1 local odom continuously onto Segment 0's global map frame,
  // with zero roll/pitch tilt.
  const SE3d t_mo = pg.MapFromOdom();
  const double tilt_deg =
      std::acos(std::clamp(t_mo.so3().matrix()(2, 2), -1.0, 1.0)) * 180.0 / std::numbers::pi;
  EXPECT_LT(tilt_deg, 0.05);
  EXPECT_LT(((t_mo * seg1_kf102).translation() - true_kf102.translation()).norm(), 0.02);
}

}  // namespace
}  // namespace r680_vio
