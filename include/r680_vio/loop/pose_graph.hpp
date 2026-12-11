#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <vector>

#include "r680_vio/common/camera_model.hpp"
#include "r680_vio/common/types.hpp"
#include "r680_vio/loop/feature_net.hpp"

namespace r680_vio {

struct LoopGeometryConfig {
  int min_pnp_inliers = 18;
  double ransac_reproj_thresh_rad = 0.006;  // ~2.5 px in normalized bearing plane
  int ransac_iterations = 250;
  double max_loop_translation_m = 6.0;
  double max_gravity_tilt_diff_rad = 0.20;  // ~11.5 deg gravity-consistency rejection gate
  double min_inlier_ratio = 0.42;
  double max_refined_reproj_rad = 0.0045;
  bool require_temporal_consistency = false;  // Require 2 consistent loop hits (set true in VIO)
};

struct VerifiedLoopConstraint {
  bool valid = false;
  FrameId from_id = 0;  // Historical matched keyframe
  FrameId to_id = 0;    // Current query keyframe
  SE3d t_b_from_to;     // Verified relative body pose T_{b_from, b_to}
  int num_inliers = 0;
  float global_similarity = 0.0F;
};

// 3D-2D PnP + RANSAC geometric verifier on camera bearing rays (works on both
// PinholeRadTan and DoubleSphere fisheye models without image rectification).
class LoopGeometryVerifier {
 public:
  LoopGeometryVerifier(const LoopGeometryConfig& config, const CameraIntrinsics& left_cam,
                       const SE3d& t_b_c0);

  [[nodiscard]] VerifiedLoopConstraint Verify(const LoopKeyframeFeatures& query_kf,
                                              const LoopKeyframeFeatures& match_kf,
                                              const LoopMatchCandidate& candidate) const;

  [[nodiscard]] const LoopGeometryConfig& Config() const noexcept { return config_; }

 private:
  LoopGeometryConfig config_;
  std::unique_ptr<CameraModel> cam_left_;
  SE3d t_b_c0_;
};

struct PoseGraphConfig {
  int max_iterations = 25;
  double odom_trans_sigma_m = 0.035;
  double odom_rot_sigma_rad = 0.01;
  double loop_trans_sigma_m = 0.04;
  double loop_rot_sigma_rad = 0.02;
  double robust_kernel_delta = 3.0;
};

// 4-DoF Pose Graph Optimizer powered by g2o (SparseOptimizer + LinearSolverEigen).
// Optimizes only (x, y, z, yaw) while keeping gravity-aligned roll and pitch fixed to VIO's
// observable gravity estimate, guaranteeing T_map_odom has zero roll/pitch tilt.
class PoseGraph6DoF {
 public:
  explicit PoseGraph6DoF(const PoseGraphConfig& config);

  void Reset();

  // Registers a new VIO keyframe and adds an odometry edge from the previous keyframe if it
  // belongs to the same odometry segment.
  void AddKeyframe(FrameId id, const SE3d& t_odom_b, uint32_t segment_id = 0);

  // Adds a verified loop constraint between historical keyframe `from_id` and `to_id`.
  [[nodiscard]] bool AddLoopConstraint(const VerifiedLoopConstraint& constraint);

  // Runs g2o 4-DoF Levenberg-Marquardt optimization over all connected keyframes and updates
  // map->odom (including merging re-initialized segments back into Segment 0's global map frame).
  [[nodiscard]] bool Optimize();

  [[nodiscard]] SE3d MapFromOdom() const noexcept { return t_map_odom_; }
  [[nodiscard]] std::optional<SE3d> OptimizedPose(FrameId id) const;
  [[nodiscard]] std::optional<SE3d> RawOdomPose(FrameId id) const;
  [[nodiscard]] std::optional<uint32_t> KeyframeSegment(FrameId id) const;
  [[nodiscard]] bool IsLatestSegmentMerged() const noexcept { return latest_segment_merged_; }
  [[nodiscard]] std::vector<std::pair<FrameId, SE3d>> AllOptimizedPoses() const;
  [[nodiscard]] size_t NumKeyframes() const noexcept { return kf_order_.size(); }
  [[nodiscard]] size_t NumLoopConstraints() const noexcept { return loop_edges_.size(); }

 private:
  struct OdometryEdge {
    FrameId from_id = 0;
    FrameId to_id = 0;
    SE3d t_from_to;
  };

  PoseGraphConfig config_;
  std::vector<FrameId> kf_order_;
  std::unordered_map<FrameId, SE3d> raw_odom_poses_;
  std::unordered_map<FrameId, SE3d> optimized_poses_;
  std::unordered_map<FrameId, uint32_t> kf_segments_;
  std::vector<OdometryEdge> odom_edges_;
  std::vector<VerifiedLoopConstraint> loop_edges_;
  SE3d t_map_odom_;
  bool latest_segment_merged_ = true;
};

using PoseGraph4DoF = PoseGraph6DoF;

// Asynchronous background loop-closure & 6-DoF Pose Graph thread (C++20 std::jthread).
// Consumes keyframes at 1-2 Hz so the 30 Hz VIO thread never stalls.
class AsyncLoopClosureManager {
 public:
  AsyncLoopClosureManager(const HfNetPostProcConfig& loop_cfg, const LoopGeometryConfig& geom_cfg,
                          const PoseGraphConfig& pg_cfg, const CameraIntrinsics& left_cam,
                          const SE3d& t_b_c0,
                          std::shared_ptr<INeuralFeatureBackend> backend = nullptr);
  ~AsyncLoopClosureManager();

  AsyncLoopClosureManager(const AsyncLoopClosureManager&) = delete;
  AsyncLoopClosureManager& operator=(const AsyncLoopClosureManager&) = delete;

  // Non-blocking submission of a keyframe with pre-extracted features (for unit tests or
  // external/BPU feature extractors).
  void SubmitKeyframeFeatures(FrameId id, const SE3d& t_odom_b, LoopKeyframeFeatures features,
                              uint32_t segment_id = 0);

  // Non-blocking submission of a raw grayscale keyframe image (inferred via INeuralFeatureBackend).
  void SubmitKeyframeImage(FrameId id, TimestampNs ts_ns, const SE3d& t_odom_b, cv::Mat left_gray,
                           uint32_t segment_id = 0);

  // Non-blocking submission of an odometry-only keyframe pose (keeps PoseGraph dense while
  // visual place recognition runs at a lower 1-2 Hz cadence).
  void SubmitOdometryOnly(FrameId id, const SE3d& t_odom_b, uint32_t segment_id = 0);

  // Blocks until all currently queued keyframes have been processed (useful for offline
  // replay/tests).
  void WaitUntilIdle();
  void Reset();

  [[nodiscard]] SE3d MapFromOdom() const;
  [[nodiscard]] size_t LoopCount() const noexcept { return loop_count_.load(); }
  [[nodiscard]] bool IsLatestSegmentMerged() const;
  [[nodiscard]] std::optional<SE3d> OptimizedPose(FrameId id) const;
  [[nodiscard]] std::vector<std::pair<FrameId, SE3d>> AllOptimizedPoses() const;

  // Synchronous relocalization query against stored historical keyframes (for F4 RELOC state).
  // Returns estimated T_odom_b in the active odometry frame if PnP verification succeeds.
  [[nodiscard]] std::optional<SE3d> TryRelocalize(const LoopKeyframeFeatures& query_kf) const;

 private:
  struct Job {
    FrameId id = 0;
    uint32_t segment_id = 0;
    TimestampNs ts_ns = 0;
    SE3d t_odom_b;
    std::optional<LoopKeyframeFeatures> features;
    cv::Mat left_gray;
  };

  void WorkerLoop(std::stop_token stoken);

  std::shared_ptr<INeuralFeatureBackend> backend_;
  HfNetLoopDetector detector_;
  LoopGeometryVerifier verifier_;
  PoseGraph6DoF pose_graph_;

  // The odometry thread reads the published correction while g2o is optimizing.
  mutable std::mutex correction_mutex_;
  mutable std::mutex state_mutex_;
  std::unordered_map<FrameId, LoopKeyframeFeatures> feature_store_;
  std::optional<std::pair<VerifiedLoopConstraint, SE3d>> pending_loop_;
  SE3d t_map_odom_;
  std::atomic<size_t> loop_count_{0};

  std::mutex queue_mutex_;
  std::condition_variable_any queue_cv_;
  std::deque<Job> queue_;
  bool worker_busy_ = false;
  std::jthread worker_;
};

}  // namespace r680_vio
