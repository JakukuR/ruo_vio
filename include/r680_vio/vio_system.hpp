#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "r680_vio/backend/cabin_monitor.hpp"
#include "r680_vio/backend/initializer.hpp"
#include "r680_vio/backend/safety_guard.hpp"
#include "r680_vio/backend/sliding_window.hpp"
#include "r680_vio/common/camera_model.hpp"
#include "r680_vio/common/config.hpp"
#include "r680_vio/common/types.hpp"
#include "r680_vio/frontend/edge_aligner.hpp"
#include "r680_vio/frontend/feature_frontend.hpp"
#include "r680_vio/frontend/local_feature_matcher.hpp"
#include "r680_vio/frontend/optical_flow.hpp"
#include "r680_vio/imu/conditioner.hpp"
#include "r680_vio/loop/pose_graph.hpp"

namespace r680_vio {

struct OdometryPrediction {
  TimestampNs timestamp_ns = 0;
  SE3d t_w_b;
  SE3d t_map_odom;
  Vec3d velocity_w = Vec3d::Zero();
  int loop_closures = 0;
  // Camera timestamp of the guarded estimate used for this propagation.
  TimestampNs anchor_timestamp_ns = 0;

  [[nodiscard]] SE3d MapPose() const { return t_map_odom * t_w_b; }
};

// Top-level thread-safe Stereo-Inertial VIO system facade.
// Zero ROS / CUDA dependencies in core; portable across x86_64, Orin NX, and RDK-X5.
class StereoInertialVio {
 public:
  explicit StereoInertialVio(const VioConfig& config);

  void Reset();

  void PushImu(const ImuSample& sample);
  [[nodiscard]] ImuConditioningStats ImuStats() const;
  [[nodiscard]] size_t MotionRejections() const;
  // Predict local odometry at a camera-clock timestamp bracketed by received IMU.
  // Both prediction methods retry once if a stereo commit races propagation.
  // A second superseding commit yields nullopt rather than a stale prediction.
  [[nodiscard]] std::optional<OdometryPrediction> PredictOdometry(TimestampNs timestamp_ns) const;
  // Predict local + map odometry at the latest received IMU timestamp (never blocks on PushStereo).
  [[nodiscard]] std::optional<OdometryPrediction> PredictLatestOdometry() const;
  void PushWheel(const WheelSample& sample);
  [[nodiscard]] CabinEstimate LatestCabin() const;
  // At entry, replaces previously published candidate poses by timestamp.
  // Consumed once. A later confirmed ride supersedes an unread revision batch.
  [[nodiscard]] std::vector<VioEstimate> TakeCabinRevisions();

  // Processes a synchronized monochrome stereo frame and returns the guarded estimate.
  [[nodiscard]] VioEstimate PushStereo(const StereoFrame& frame, StageTrace* trace = nullptr);

  // Waits for any queued background loop-closure & g2o Pose Graph jobs to finish.
  void FlushLoopClosure();
  [[nodiscard]] NeuralInferenceStats InferenceStats() const;
  [[nodiscard]] size_t LoopCount() const { return loop_manager_ ? loop_manager_->LoopCount() : 0; }
  [[nodiscard]] bool IsLoopEnabled() const { return loop_manager_ != nullptr; }
  [[nodiscard]] size_t ValidKeyframeCount() const;
  [[nodiscard]] size_t NetVladKeyframeCount() const;
  [[nodiscard]] size_t RecoveryCount() const;
  [[nodiscard]] double MeanRecoveryTimeS() const;
  [[nodiscard]] size_t RelocEntryCount() const;
  [[nodiscard]] size_t RelocSuccessCount() const;
  [[nodiscard]] size_t InertialRestartCount() const;
  [[nodiscard]] bool IsLatestSegmentMerged() const {
    return loop_manager_ ? loop_manager_->IsLatestSegmentMerged() : true;
  }
  [[nodiscard]] uint32_t SegmentId() const;

  // Returns all g2o-optimized keyframe poses (timestamp_ns, T_map_b) when loop closure is enabled.
  [[nodiscard]] std::vector<std::pair<TimestampNs, SE3d>> OptimizedKeyframeTrajectory() const;

  // Extracts HF-Net local features (with stereo 3D points in cam0 frame) and NetVLAD global
  // descriptor from the shared frontend neural backend (for external mappers such as RTAB-Map).
  [[nodiscard]] LoopKeyframeFeatures ExtractLatestNeuralStereoFeatures(FrameId id,
                                                                       TimestampNs timestamp_ns);

  [[nodiscard]] VioEstimate LatestEstimate() const;
  [[nodiscard]] bool IsInitialized() const;

 private:
  [[nodiscard]] std::vector<ImuSample> ExtractImuInterval(TimestampNs t_start_ns,
                                                          TimestampNs t_end_ns);
  [[nodiscard]] std::optional<WheelSample> FindNearestWheel(TimestampNs timestamp_ns) const;
  [[nodiscard]] std::optional<SE3d> TryRelocalizeFromLastKeyframe(const cv::Mat& left_gray,
                                                                  const SE3d& imu_pred_pose,
                                                                  TimestampNs now_ts_ns);

  struct LocalMapPoint {
    FeatureId id = 0;
    Vec3d p_w = Vec3d::Zero();
    Vec3d view_dir_w = Vec3d::UnitZ();
    double depth_m = 1.0;
    SO3d host_r_w_c;
    FrameId last_seen_kf_id = 0;
    HostPatchTemplate tmpl;
  };
  [[nodiscard]] std::vector<LocalMapObservation> QueryLocalMapMicroLoop(
      const cv::Mat& left_gray, const SE3d& t_w_b_pred, FrameId latest_kf_id) const;
  void UpdateLocalMapCache(FrameId kf_id, const SE3d& t_w_b_kf);

  VioConfig config_;
  ImuConditioner imu_conditioner_;
  std::unique_ptr<CameraModel> cam_left_;
  std::unique_ptr<CameraModel> cam_right_;
  std::unique_ptr<IFeatureFrontend> frontend_;
  std::unique_ptr<DirectEdgeAligner> edge_aligner_;
  std::unique_ptr<VioInitializer> initializer_;
  std::unique_ptr<SlidingWindowSmoother> smoother_;
  std::unique_ptr<SafetyGuard> safety_guard_;
  std::unique_ptr<CabinMonitor> cabin_;
  struct CabinTrial {
    std::unique_ptr<SlidingWindowSmoother> window;
    SafetyGuard guard;
    std::vector<VioEstimate> history;
  };
  std::optional<CabinTrial> trial_;
  std::optional<VioEstimate> cabin_commit_;
  std::vector<VioEstimate> cabin_revisions_;
  void AdvanceCabin(const StereoFrame& frame, const OpticalFlowResult& flow,
                    std::vector<ImuSample>& samples);
  std::unique_ptr<CpuOrbFeatureExtractor> loop_extractor_;
  std::unique_ptr<AsyncLoopClosureManager> loop_manager_;

  mutable std::mutex mutex_;
  mutable std::mutex imu_mutex_;
  std::deque<ImuSample> imu_queue_;
  std::optional<OdometryPrediction> PredictAt(std::optional<TimestampNs> target) const;
  // Reuse only complete IMU steps for the same visual anchor, never interpolated requests.
  mutable std::optional<OdometryPrediction> propagation_cache_;
  std::optional<Vec3d> anchor_cabin_reference_;  // Protected by imu_mutex_.
  uint64_t anchor_revision_ = 0;  // Also changes across Reset with reused timestamps.
  void PublishEstimate(const VioEstimate& estimate, double absorbed_td_s = 0.);
  std::optional<TimestampNs> initializer_last_imu_ns_;
  // Retain motion evidence only while the same quiet translation is observed.
  cv::Mat startup_reference_;
  std::optional<Vec3d> cruise_velocity_b_;
  TimestampNs startup_check_until_ns_ = 0;
  std::deque<WheelSample> wheel_queue_;
  TimestampNs last_stereo_ns_ = 0;
  TimestampNs last_loop_query_ns_ = 0;
  double last_mean_intensity_ = -1.0;
  bool pending_edge_template_ = false;
  std::vector<Vec2d> edge_exclusions_;
  FrameId last_kf_edge_frame_id_ = 0;
  std::vector<Vec3d> last_kf_edge_points_3d_;
  std::unordered_map<FrameId, TimestampNs> kf_timestamps_;
  VioEstimate latest_estimate_;

  // F2/F4 state machine & telemetry counters
  TrackingState tracking_state_ = TrackingState::kInit;
  uint32_t segment_id_ = 0;
  TimestampNs degraded_start_ns_ = 0;
  TimestampNs reloc_start_ns_ = 0;
  int degraded_frames_ = 0;
  int consecutive_valid_in_degraded_ = 0;
  size_t valid_keyframe_count_ = 0;
  size_t netvlad_keyframe_count_ = 0;
  size_t recovery_count_ = 0;
  size_t reloc_entry_count_ = 0;
  size_t reloc_success_count_ = 0;
  size_t inertial_restart_count_ = 0;
  bool outage_imu_continuous_ = false;
  LoopKeyframeFeatures restart_reference_;
  double total_recovery_time_s_ = 0.0;
  // F6: Effective fixed camera-IMU offset (t_kalibr + absorbed persistent delta_td).
  double runtime_cam_imu_time_offset_s_ = 0.0;
  // F4: Cached last valid keyframe stereo pair for zero-overhead-until-RELOC ORB+PnP recovery.
  LoopKeyframeFeatures last_direct_features_;
  cv::Mat last_valid_kf_left_;
  cv::Mat last_valid_kf_right_;
  SE3d last_valid_kf_pose_;
  TimestampNs last_valid_kf_ts_ns_ = 0;
  bool last_valid_kf_reloc_ready_ = false;
  cv::Mat last_valid_kf_orb_desc_;
  std::vector<Vec3d> last_valid_kf_orb_pts_w_;
  // Short-term local map of recently marginalized 3D landmarks + birth-frame Host templates.
  std::unordered_map<FeatureId, LocalMapPoint> local_map_;
  std::deque<FeatureId> local_map_order_;
  uint64_t local_map_query_tick_ = 0;
};

}  // namespace r680_vio
