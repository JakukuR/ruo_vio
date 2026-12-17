#pragma once

#include <deque>
#include <span>
#include <unordered_map>

#include "r680_vio/common/camera_model.hpp"

namespace r680_vio {

// Keep the stationary specific force and all transverse components.
inline void RemoveCabinAcceleration(std::span<ImuSample> samples, const Vec3d& base) {
  const Vec3d up = base.normalized();
  for (auto& sample : samples)
    sample.accel_mps2 -= up * (sample.accel_mps2 - base).dot(up);
}

enum class CabinEvent { kNone, kEnter, kHold, kResume, kStop, kAbort };

struct CabinEstimate {
  TimestampNs timestamp_ns = 0;
  CabinEvent event = CabinEvent::kNone;
  bool ready = false, candidate = false, active = false;
  int paired = 0;
  double moving_px = 0., fixed_px = 0.;
  // Signed floor change is available only on the confirmed stop frame.
  std::optional<double> height_m;
  // A stale pose, never a replacement for a guarded visual estimate.
  std::optional<SE3d> held_pose;
  double held_s = 0.;
};

// Consumes existing stereo tracks and aligned IMU. No feature extraction or VIO writes.
class CabinMonitor {
 public:
  CabinMonitor(const StereoRigConfig& rig, const CameraModel& left, const CameraModel& right)
      : rig_(rig), left_(left), right_(right) {}
  void Reset();
  void Abort();
  void Observe(const StereoFrame& frame, const OpticalFlowResult& flow,
               std::span<const ImuSample> interval, const VioEstimate& previous,
               const std::optional<WheelSample>& wheel, bool require_wheel);
  const CabinEstimate& Result() const { return out_; }
  const Vec3d& Reference() const { return base_; }

 private:
  enum class Phase { kRest, kCandidate, kActive };
  bool Matches(const OpticalFlowResult& flow);
  void Integrate(double t, double dt, double axial);
  const StereoRigConfig& rig_;
  const CameraModel& left_;
  const CameraModel& right_;
  CabinEstimate out_;
  Phase phase_ = Phase::kRest;
  std::deque<std::pair<double, Vec3d>> rest_;
  cv::Mat reference_;
  std::vector<TrackedFeature> last_stereo_;
  std::unordered_map<FeatureId, std::pair<Vec2d, Vec3d>> points_;
  Vec3d base_ = Vec3d::Zero();
  double candidate_start_ = 0.;
  double start_ = 0., base_time_ = 0., speed_ = 0., height_ = 0., sign_ = 1.;
  double coast_ = 0., coast_bias_ = 0., brake_ = -1., quiet_ = -1.;
  double end_sum_ = 0., end_time_ = 0.;
  int end_count_ = 0;
  bool blocked_ = false;
  std::optional<double> lost_, last_force_, blind_force_;
};

}  // namespace r680_vio
