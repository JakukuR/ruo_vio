#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstdint>
#include <opencv2/core/mat.hpp>
#include <sophus/se3.hpp>
#include <sophus/so3.hpp>
#include <string>
#include <string_view>
#include <optional>
#include <vector>

namespace r680_vio {

using TimestampNs = int64_t;
using FeatureId = uint64_t;
using FrameId = uint64_t;

using Vec2d = Eigen::Vector2d;
using Vec3d = Eigen::Vector3d;
using Vec4d = Eigen::Vector4d;
using Vec6d = Eigen::Matrix<double, 6, 1>;
using Mat2d = Eigen::Matrix2d;
using Mat3d = Eigen::Matrix3d;
using Mat6d = Eigen::Matrix<double, 6, 6>;
using Mat9d = Eigen::Matrix<double, 9, 9>;
using Mat15d = Eigen::Matrix<double, 15, 15>;

using SO3d = Sophus::SO3d;
using SE3d = Sophus::SE3d;

constexpr double kGravityMagnitude = 9.81;
constexpr double kNsToSec = 1e-9;
constexpr double kSecToNs = 1e9;

[[nodiscard]] constexpr double NsToSec(TimestampNs dt_ns) noexcept {
  return static_cast<double>(dt_ns) * kNsToSec;
}

// Variance multipliers for the integration interval ending at this sample.
struct ImuNoiseScale {
  double gyro = 1.;
  double accel = 1.;
};

struct ImuSample {
  TimestampNs timestamp_ns = 0;
  Vec3d gyro_radps = Vec3d::Zero();
  Vec3d accel_mps2 = Vec3d::Zero();
  ImuNoiseScale noise{};
  // Synthetic integration boundary, never an additional stationary observation.
  bool interpolated = false;
};

struct WheelSample {
  TimestampNs timestamp_ns = 0;
  double linear_x_mps = 0.0;
  double angular_z_radps = 0.0;
};

struct StereoFrame {
  TimestampNs timestamp_ns = 0;
  cv::Mat left_gray;   // CV_8UC1 raw (distorted) monochrome image
  cv::Mat right_gray;  // CV_8UC1 raw (distorted) monochrome image
  double exposure_time_s = 0.0;  // Optional per-frame exposure duration for midpoint alignment
};

struct TrackedFeature {
  FeatureId id = 0;
  Vec2d uv_left = Vec2d::Zero();
  Vec2d uv_right = Vec2d::Zero();
  bool has_right = false;
  int age = 1;
  double quality_score = 1.0;
  double obs_sigma_scale = 1.0;  // Observation noise multiplier (e.g. 2.0 when subpixel refine fell back)
  Vec2d velocity_left = Vec2d::Zero(), velocity_right = Vec2d::Zero();
  bool has_left_velocity = false, has_right_velocity = false;
  double stereo_sigma_scale = 1.;  // Additional uncertainty from the right-eye match.
  // Additional localization covariance in pixel^2, packed (xx, xy, yy).
  Vec3d left_cov_px2 = Vec3d::Zero(), right_cov_px2 = Vec3d::Zero();
  double RightSigmaScale() const { return obs_sigma_scale * stereo_sigma_scale; }
  bool LeftVelocityKnown() const { return has_left_velocity || !velocity_left.isZero(0); }
  bool RightVelocityKnown() const { return has_right_velocity || !velocity_right.isZero(0); }
};

struct OpticalFlowResult {
  TimestampNs timestamp_ns = 0;
  std::vector<TrackedFeature> features;
  double tracking_time_ms = 0.0;
  double inference_time_ms = 0.0;
  double median_flow_px =
      -1.0;  // Median gyro-derotated 2D pixel flow of surviving tracks (<0 if N/A)
  int num_new_features = 0;
  int num_stereo_matches = 0;
  int num_recovered_tracks = 0;
  int num_temporal_candidates = 0;
  int num_temporal_inliers = 0;
  double mean_refine_shift_px = 0.0;
  double mean_stereo_epipolar_err_px = 0.0;
  double mean_stereo_disparity_px = 0.0;
  int stereo_reject_klt = 0;
  int stereo_reject_fb = 0;
  int stereo_reject_epi = 0;
  int stereo_reject_zncc = 0;
  int stereo_reject_cycle = 0;
  int host_anchor_rejected = 0;
  bool exposure_comp_used = false;
  double mean_photo_residual = 0.0;
  bool hybrid_triggered = false;
  bool sync_emergency_triggered = false;
  int async_aligned_count = 0;
  int async_dropped_stale_count = 0;
  int unrefined_fallback_count = 0;
  std::string hybrid_trigger_reason;
  // Present for velocities measured by differencing this image and its predecessor.
  std::optional<TimestampNs> velocity_reference_ns;
};

struct ImuBias {
  Vec3d gyro = Vec3d::Zero();
  Vec3d accel = Vec3d::Zero();
};

enum class VioHealthStatus : uint8_t {
  kUninitialized = 0,
  kTrackingInertialReady = 1,
  kTrackingVisualReady = 2,
  kTrackingLost = 3,
  kFaultInvalidCovariance = 4,
  kFaultBiasDiverged = 5,
  kFaultPoseJump = 6,
};

enum class TrackingState : uint8_t {
  kInit = 0,
  kTracking = 1,
  kDegraded = 2,
  kReloc = 3,
};

[[nodiscard]] constexpr std::string_view ToString(VioHealthStatus status) noexcept {
  switch (status) {
    case VioHealthStatus::kUninitialized:
      return "uninitialized";
    case VioHealthStatus::kTrackingInertialReady:
      return "tracking_inertial_ready";
    case VioHealthStatus::kTrackingVisualReady:
      return "tracking_visual_ready";
    case VioHealthStatus::kTrackingLost:
      return "tracking_lost";
    case VioHealthStatus::kFaultInvalidCovariance:
      return "invalid_covariance_no_output";
    case VioHealthStatus::kFaultBiasDiverged:
      return "bias_diverged_no_output";
    case VioHealthStatus::kFaultPoseJump:
      return "pose_jump_no_output";
  }
  return "unknown";
}

struct LocalMapObservation {
  FeatureId landmark_id = 0;
  Vec3d p_w = Vec3d::Zero();
  Vec2d uv_left = Vec2d::Zero();
  double sigma_px = 2.5;
};

struct EdgePoseFactor {
  bool valid = false;
  SE3d t_b_prev_curr;  // Relative body pose T_{b_prev, b_curr} from DT edge alignment
  Mat6d sqrt_info = Mat6d::Identity() * 20.0;  // Square-root information in [dp(3), dtheta(3)]
  double mean_dt_error_px = 0.0;
  int num_inliers = 0;
};

// A local increment from a single solve. The previous window state may
// already have been revised since publication. Use its stamp, not the last
// image stamp. These increments are not a replacement for global odometry.
struct KeyframeMotion {
  TimestampNs previous_ns = 0;
  SE3d t_previous_current;  // Maps current body coordinates to previous body coordinates.
  Vec3d delta_velocity_previous = Vec3d::Zero();  // (v_current - v_previous) in previous body.
};

struct VioEstimate {
  TimestampNs timestamp_ns = 0;
  FrameId frame_id = 0;
  SE3d t_w_b;       // Body (IMU) pose in smooth local odom frame (T_odom_b)
  SE3d t_map_odom;  // Loop-closure drift correction transform (identity when loop is off)
  Vec3d velocity_w = Vec3d::Zero();
  ImuBias bias;
  Mat6d pose_covariance = Mat6d::Identity() * 1e-4;  // [position(3), rotation(3)]
  VioHealthStatus status = VioHealthStatus::kUninitialized;
  TrackingState tracking_state = TrackingState::kInit;
  uint32_t segment_id = 0;
  bool valid_output = false;
  bool is_keyframe = false;
  bool is_stationary = false;
  bool edge_aligned = false;
  int tracked_features = 0;
  int stereo_features = 0;
  int recovered_tracks = 0;
  int temporal_candidates = 0;
  int temporal_inliers = 0;
  double mean_track_age = 0.0;
  double mean_refine_shift_px = 0.0;
  double mean_stereo_epipolar_err_px = 0.0;
  double mean_stereo_disparity_px = 0.0;
  int stereo_reject_klt = 0;
  int stereo_reject_fb = 0;
  int stereo_reject_epi = 0;
  int stereo_reject_zncc = 0;
  int stereo_reject_cycle = 0;
  int host_anchor_rejected = 0;
  bool exposure_comp_used = false;
  double mean_reproj_err_px = 0.0;
  double inference_ms = 0.0;
  double td_correction_s = 0.0;
  int edge_inliers = 0;
  int local_map_matches = 0;
  double edge_chi2 = -1.0;  // F8: 6-DoF chi2 of DT edge factor (<0 if not active)
  int loop_closures = 0;
  bool hybrid_triggered = false;
  bool sync_emergency_triggered = false;
  int async_aligned_count = 0;
  int async_dropped_stale_count = 0;
  int unrefined_fallback_count = 0;
  std::string hybrid_trigger_reason;
  double median_flow_px = -1.0;
  double frontend_ms = 0.0;
  double backend_ms = 0.0;

  // Present only for solved keyframes with an earlier anchor in this window.
  // pose_covariance describes t_w_b and does not apply to this increment.
  std::optional<KeyframeMotion> keyframe_motion;

  [[nodiscard]] SE3d MapPose() const noexcept { return t_map_odom * t_w_b; }
};

}  // namespace r680_vio
