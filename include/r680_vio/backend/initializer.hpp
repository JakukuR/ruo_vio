#pragma once

#include <deque>
#include <span>
#include <vector>

#include "r680_vio/common/config.hpp"
#include "r680_vio/common/types.hpp"

namespace r680_vio {

struct InitResult {
  bool initialized = false;
  bool initialized_in_motion = false;
  SO3d r_w_b_init;
  Vec3d velocity_w_init = Vec3d::Zero();
  ImuBias bias_init;
  Vec3d gravity_w = Vec3d(0.0, 0.0, -kGravityMagnitude);
};

// Dual-path Stereo-Inertial Initializer (F4):
// 1. Fast stationary path: stationary IMU window -> gravity alignment + gyro bias.
// 2. Motion-in-progress path: 5-10 metric stereo PnP poses aligned with IMU preintegration ->
//    gravity direction, initial velocity, and gyro bias without needing a stationary stop.
class VioInitializer {
 public:
  explicit VioInitializer(const BackendConfig& config);

  void Reset();

  void AddImuSample(const ImuSample& sample);

  void AddStereoObservation(const OpticalFlowResult& flow,
                            std::span<const ImuSample> imu_since_prev);

  // Attempts fast stationary initialization. If use_imu == false, succeeds immediately.
  [[nodiscard]] InitResult TryInitialize() const;

  // IMU pre-roll can satisfy static initialization before the images
  // have had a chance to disambiguate a uniform translation.
  [[nodiscard]] bool HasMotionBaseline() const {
    return motion_buffer_.size() >= 6 &&
           motion_buffer_.back().timestamp_ns - motion_buffer_.front().timestamp_ns >= 250'000'000;
  }

  // Quiet IMU with persistent, stereo-supported image motion.
  [[nodiscard]] InitResult TryConstantVelocityInitialize(const StereoRigConfig& rig,
                                                        const ImuNoiseConfig& imu_cfg) const;

  // Attempts motion-in-progress stereo-inertial alignment over buffered frames (F4).
  [[nodiscard]] InitResult TryMotionInitialize(const StereoRigConfig& rig,
                                               const ImuNoiseConfig& imu_cfg) const;

 private:
  struct MotionFrame {
    TimestampNs timestamp_ns = 0;
    std::vector<TrackedFeature> features;
    std::vector<ImuSample> imu_since_prev;
  };

  BackendConfig config_;
  std::vector<ImuSample> imu_buffer_;
  std::deque<MotionFrame> motion_buffer_;
};

}  // namespace r680_vio
