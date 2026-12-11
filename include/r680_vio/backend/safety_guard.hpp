#pragma once

#include <string>

#include "r680_vio/common/config.hpp"
#include "r680_vio/common/types.hpp"

namespace r680_vio {

struct SafetyCheckResult {
  bool passed = false;
  VioHealthStatus status = VioHealthStatus::kUninitialized;
  std::string reason;
};

// Production health and fault-isolation guard derived from R680 field lessons:
// - Rejects non-finite, negative-diagonal, non-PSD, or asymmetric 6x6 pose covariances
// - Detects IMU gyro/accel bias divergence before it corrupts downstream maps
// - Rejects unphysical single-step pose jumps
class SafetyGuard {
 public:
  explicit SafetyGuard(const SafetyGuardConfig& config);

  void Reset();

  [[nodiscard]] static bool IsValidCovariance(const Mat6d& cov, double min_diag,
                                              double max_asymmetry, std::string* reason = nullptr);

  [[nodiscard]] SafetyCheckResult Evaluate(const VioEstimate& candidate, bool use_imu);

 private:
  SafetyGuardConfig config_;
  bool has_last_valid_ = false;
  SE3d last_valid_pose_;
  TimestampNs last_valid_stamp_ns_ = 0;
};

}  // namespace r680_vio
