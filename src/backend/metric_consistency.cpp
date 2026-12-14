#include "r680_vio/backend/sliding_window.hpp"

#include <algorithm>
#include <cmath>

#include "r680_vio/backend/revision_weights.hpp"
#include "r680_vio/backend/static_prior.hpp"

namespace r680_vio {

void SlidingWindowSmoother::ApplyGravityPrior(bool from_motion) {
  if (backend_cfg_.coupled_static_prior && !from_motion) {
    const Vec3d up = window_.front().t_w_b.so3().inverse() * (-gravity_w_.normalized());
    const auto joint =
        detail::StaticTiltJacobian(up, gravity_w_.norm(), prior_sqrt_info_.block<3, 3>(3, 3));
    prior_sqrt_info_.block<3, 3>(3, 12) = joint;
  }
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

  const bool guard_track =
      backend_cfg_.guard_longitudinal_revision && backend_cfg_.scale_revision_gain > 0.;
  int stereo = 0;
  int depths = 0;
  double rho_sum = 0.;
  for (const auto& [id, obs] : current.observations) {
    if (!obs.has_right || !last.observations.contains(id))
      continue;
    ++stereo;
    if (!guard_track) {
      if (stereo >= 12)
        break;
      continue;
    }
    const auto lm = landmarks_.find(id);
    if (lm == landmarks_.end() || !lm->second.initialized || lm->second.marginalized ||
        lm->second.is_dynamic || !(lm->second.rho > 0.) || !std::isfinite(lm->second.rho))
      continue;
    rho_sum += lm->second.rho;
    ++depths;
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
    Vec3d horizontal = change - vertical;
    double height_gain = backend_cfg_.height_revision_gain;
    if (guard_track || backend_cfg_.weight_height_by_excitation) {
      const auto& first = window_[i];
      const Vec3d rotation = (last.t_w_b.so3() * first.t_w_b.so3().inverse()).log();
      if (guard_track) {
        if (depths < 12) {
          horizontal.setZero();
        } else {
          const double rho = rho_sum / depths;
          const double baseline =
              (rig_cfg_.t_b_c0.translation() - rig_cfg_.t_b_c1.translation()).norm();
          const double snr = baseline * rig_cfg_.left.fx * rho / backend_cfg_.pixel_noise_sigma;
          const double trust = detail::TranslationExcitationWeight(
              (last.velocity_w - first.velocity_w).norm(), rho, imu->MaxGyroNorm());
          const Vec3d guarded = detail::GuardLongitudinalRevision(
              horizontal, chord - up * up.dot(chord), rotation.norm(), rho, snr);
          horizontal += trust * (guarded - horizontal);
        }
      }
      if (backend_cfg_.weight_height_by_excitation) {
        const double seconds = (last.timestamp_ns - first.timestamp_ns) * 1e-9;
        height_gain *= detail::HeightExcitationWeight(up, rotation,
                                                      last.velocity_w - first.velocity_w, seconds);
      }
    }
    const Vec3d correction = backend_cfg_.scale_revision_gain * horizontal + height_gain * vertical;
    constexpr double kMaxRevisionM = .003;
    return correction * (kMaxRevisionM / std::max(kMaxRevisionM, correction.norm()));
  }
  return Vec3d::Zero();
}

}  // namespace r680_vio
