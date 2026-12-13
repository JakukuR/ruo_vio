#pragma once

#include <algorithm>
#include <cmath>

#include "r680_vio/common/types.hpp"

namespace r680_vio::detail {

// The displacement of a distant point in the image may be dominated by
// rotation. Reduce only the along-track part of the *revision*, preserving
// both the measured motion and the transverse correction. All inputs are
// in the gravity-aligned world frame except for the scalar stereo statistics.
inline Vec3d GuardLongitudinalRevision(const Vec3d& horizontal, const Vec3d& track,
                                       double rotation_rad, double mean_inverse_depth,
                                       double disparity_snr) {
  const double length = track.norm();
  if (length < 1e-6)
    return horizontal;
  const Vec3d direction = track / length;
  const double translation_rad = length * mean_inverse_depth;
  // A 6-sigma disparity still has about 17% relative depth uncertainty.
  // Fade out the guard as the nominal relative error approaches 10%.
  const double weak_depth = std::clamp((10. - disparity_snr) / 4., 0., 1.);
  const double rotation_fraction =
      std::clamp(rotation_rad / std::max(translation_rad, 1e-6), 0., 1.);
  return horizontal - weak_depth * rotation_fraction * direction.dot(horizontal) * direction;
}

// Discount the guard if the IMU supplies little translational evidence
// compared with the latest rotation. Both terms are image angular rates:
// the historical velocity change projected at the scene depth, and the
// peak angular speed over the incoming preintegration. Retain the original
// stereo correction when turning rapidly without sufficient excitation.
inline double TranslationExcitationWeight(double velocity_change_mps, double mean_inverse_depth,
                                          double peak_gyro_radps) {
  const double flow_change = velocity_change_mps * mean_inverse_depth;
  const double reference = .5 * std::max(peak_gyro_radps, .05);
  const double strength = std::clamp(flow_change / reference, 0., 1.);
  return strength * strength;
}

// Average excitation over the same historical interval used for the revision.
// Yaw alone provides no tilt excitation. A constant climb is still propagated
// by the normal pose update even if this delayed correction is suppressed.
inline double HeightExcitationWeight(const Vec3d& up, const Vec3d& rotation_w,
                                     const Vec3d& delta_velocity_w, double seconds) {
  if (!(seconds > 0.))
    return 0.;
  constexpr double kTiltRateRadps = .2;
  constexpr double kVerticalAccelMps2 = .2;
  const double tilt = (rotation_w - up * up.dot(rotation_w)).norm() / kTiltRateRadps;
  const double vertical = std::abs(up.dot(delta_velocity_w)) / kVerticalAccelMps2;
  const double strength = std::min(1., std::max(tilt, vertical) / seconds);
  return strength * strength;
}

}  // namespace r680_vio::detail
