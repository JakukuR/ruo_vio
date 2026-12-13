#include "r680_vio/backend/sliding_window.hpp"

#include <algorithm>
#include <cmath>

namespace r680_vio {

void SlidingWindowSmoother::ApplyGravityPrior(bool from_motion) {
  const double sigma = backend_cfg_.gravity_alignment_sigma_mps2;
  if (sigma == 0. || from_motion || !backend_cfg_.use_imu)
    return;

  // At rest only the bias along gravity is identifiable from |a| - |g|.
  // The initializer already sets this mean. Combine information along that
  // axis only: a single pose cannot separate tilt from transverse bias.
  const Vec3d up = window_.front().t_w_b.so3().inverse() * (-gravity_w_.normalized());
  const double root = prior_sqrt_info_(12, 12);
  prior_sqrt_info_.block<3, 3>(12, 12) +=
      (std::hypot(root, 1. / sigma) - root) * (up * up.transpose());
}

// LM holds the last published keyframe fixed. A later metric solution can
// lengthen the travelled baseline by moving *older* poses backwards. Transfer
// that incremental revision to the output by choosing the translation gauge
// of the oldest supported interval, without replaying pixels or resizing the
// map. Both endpoints must predate this update, so new motion is never added
// twice. Unit gains preserve the optimized displacement from the older pose.
Vec3d SlidingWindowSmoother::WindowRevision(std::span<const Vec3d> before) const {
  if (before.size() < 2 || !backend_cfg_.use_imu || low_vision_streak_)
    return Vec3d::Zero();
  const auto& last = window_[before.size() - 1];
  const auto& current = window_.back();
  const auto& imu = current.preint_from_prev;
  if (current.is_stationary || !imu || imu->HasSaturation() || imu->MaxAccelNorm() > 32. ||
      imu->MaxGyroNorm() > 8.)
    return Vec3d::Zero();

  int stereo = 0;
  for (const auto& [id, obs] : current.observations) {
    if (obs.has_right && last.observations.contains(id))
      ++stereo;
    if (stereo >= 12)
      break;
  }
  if (stereo < 12)
    return Vec3d::Zero();

  const Vec3d up = -gravity_w_.normalized();
  for (size_t i = 0; i + 1 < before.size(); ++i) {
    const Vec3d chord = before.back() - before[i];
    if (chord.norm() < .025)
      continue;
    const Vec3d change = last.t_w_b.translation() - window_[i].t_w_b.translation() - chord;
    if (!change.allFinite() || change.norm() > .05)
      return Vec3d::Zero();

    // Separate gravity and horizontal components. This constrains changes
    // in the estimated displacement, never the altitude or the climb rate.
    const Vec3d vertical = up * up.dot(change);
    const Vec3d correction = backend_cfg_.scale_revision_gain * (change - vertical) +
                             backend_cfg_.height_revision_gain * vertical;
    constexpr double kMaxRevisionM = .003;
    return correction * (kMaxRevisionM / std::max(kMaxRevisionM, correction.norm()));
  }
  return Vec3d::Zero();
}

}  // namespace r680_vio
