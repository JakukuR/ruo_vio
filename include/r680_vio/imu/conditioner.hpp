#pragma once

#include <array>
#include <optional>

#include "r680_vio/common/config.hpp"

namespace r680_vio {

struct ImuConditioningStats {
  size_t gyro_repairs = 0;
  size_t accel_repairs = 0;
  size_t notch_samples = 0;
  size_t timing_resets = 0;
  size_t vibration_samples = 0;
  size_t noise_updates = 0;
  double gyro_variance_sum = 0.;
  double accel_variance_sum = 0.;
};

// A causal, fixed-memory filter shared by initialization, high-rate prediction,
// camera motion compensation and the window. One instance per physical IMU.
class ImuConditioner {
 public:
  explicit ImuConditioner(const ImuNoiseConfig& config);
  ImuSample Process(const ImuSample& sample);
  void Reset();
  [[nodiscard]] ImuConditioningStats Stats() const { return stats_; }

 private:
  struct Axis {
    double last = 0;
    int held = 0;
    std::array<double, 64> differences{};
    int write = 0;
    int pending_bin = 0;
    int locked_bin = 0;
    double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    double Filter(double sample, int count, double min_rms, bool* filtered);
    int Peak(double min_rms) const;
  };
  struct NoiseTracker {
    Vec3d last = Vec3d::Zero(), delta = Vec3d::Zero();
    double power = 0.;
    double Update(const Vec3d& value, int count, double dt);
  };
  NoiseTracker gyro_noise_, accel_noise_;
  bool vibrating_ = false;
  ImuNoiseConfig cfg_;
  ImuConditioningStats stats_;
  std::optional<TimestampNs> last_ns_;
  int count_ = 0;
  std::array<Axis, 6> axes_{};
};

}  // namespace r680_vio
