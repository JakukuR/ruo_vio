#include "r680_vio/backend/safety_guard.hpp"

#include <Eigen/Eigenvalues>
#include <cmath>

namespace r680_vio {

SafetyGuard::SafetyGuard(const SafetyGuardConfig& config) : config_(config) {}

void SafetyGuard::Reset() {
  has_last_valid_ = false;
  last_valid_pose_ = SE3d();
  last_valid_stamp_ns_ = 0;
}

bool SafetyGuard::IsValidCovariance(const Mat6d& cov, double min_diag, double max_asymmetry,
                                    std::string* reason) {
  if (!cov.allFinite()) {
    if (reason != nullptr)
      *reason = "covariance contains NaN/Inf";
    return false;
  }
  for (int i = 0; i < 6; ++i) {
    if (cov(i, i) < min_diag) {
      if (reason != nullptr)
        *reason = "negative diagonal covariance entry";
      return false;
    }
  }
  const double asym = (cov - cov.transpose()).cwiseAbs().maxCoeff();
  if (asym > max_asymmetry) {
    if (reason != nullptr)
      *reason = "asymmetric covariance matrix";
    return false;
  }
  const Mat6d sym = 0.5 * (cov + cov.transpose());
  const Eigen::SelfAdjointEigenSolver<Mat6d> eig(sym, Eigen::EigenvaluesOnly);
  if (eig.info() != Eigen::Success || eig.eigenvalues().minCoeff() < min_diag) {
    if (reason != nullptr)
      *reason = "non-PSD covariance matrix";
    return false;
  }
  return true;
}

SafetyCheckResult SafetyGuard::Evaluate(const VioEstimate& candidate, bool use_imu) {
  SafetyCheckResult out;

  if (!candidate.t_w_b.translation().allFinite() ||
      !candidate.t_w_b.so3().unit_quaternion().coeffs().allFinite() ||
      !candidate.velocity_w.allFinite()) {
    out.passed = false;
    out.status = VioHealthStatus::kFaultInvalidCovariance;
    out.reason = "non-finite state estimate";
    return out;
  }

  std::string cov_reason;
  if (!IsValidCovariance(candidate.pose_covariance, config_.min_cov_diag, config_.max_cov_asymmetry,
                         &cov_reason)) {
    out.passed = false;
    out.status = VioHealthStatus::kFaultInvalidCovariance;
    out.reason = cov_reason;
    return out;
  }

  if (use_imu) {
    if (!candidate.bias.gyro.allFinite() || !candidate.bias.accel.allFinite() ||
        candidate.bias.gyro.norm() > config_.max_gyro_bias_radps ||
        candidate.bias.accel.norm() > config_.max_accel_bias_mps2) {
      out.passed = false;
      out.status = VioHealthStatus::kFaultBiasDiverged;
      out.reason = "IMU bias exceeded physical safety bounds";
      return out;
    }
  }

  const bool has_visual_evidence = candidate.tracked_features >= config_.min_visual_features ||
                                   (candidate.edge_aligned && candidate.edge_inliers >= 30);
  if (!has_visual_evidence) {
    out.passed = false;
    out.status = VioHealthStatus::kTrackingLost;
    out.reason = "insufficient visual tracks";
    return out;
  }

  if (has_last_valid_ && candidate.timestamp_ns > last_valid_stamp_ns_) {
    const double dt_s = std::max(1e-3, NsToSec(candidate.timestamp_ns - last_valid_stamp_ns_));
    // Scale step jump limit linearly with elapsed time so brief visual blackouts (e.g. flash/dark
    // tunnel) never permanently latch SafetyGuard into kFaultPoseJump once tracking recovers.
    const double time_scale = std::max(1.0, dt_s / 0.1);
    const SE3d delta = last_valid_pose_.inverse() * candidate.t_w_b;
    const double d_trans = delta.translation().norm();
    const double d_rot = delta.so3().log().norm();
    if (d_trans > config_.max_step_translation_m * time_scale ||
        d_rot > config_.max_step_rotation_rad * time_scale) {
      out.passed = false;
      out.status = VioHealthStatus::kFaultPoseJump;
      out.reason = "single-step pose jump exceeded threshold";
      return out;
    }
  }

  has_last_valid_ = true;
  last_valid_pose_ = candidate.t_w_b;
  last_valid_stamp_ns_ = candidate.timestamp_ns;

  out.passed = true;
  out.status =
      use_imu ? VioHealthStatus::kTrackingInertialReady : VioHealthStatus::kTrackingVisualReady;
  out.reason = "ok";
  return out;
}

}  // namespace r680_vio
