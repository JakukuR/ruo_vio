#include "r680_vio/backend/sliding_window.hpp"

#include <algorithm>
#include <cmath>

namespace r680_vio {

// In the small-parallax limit, sigma_z / z ~= sigma_disparity / disparity.
// Estimate disparity along the tangent of the calibrated epipolar curve at
// infinity, not by subtracting raw columns from two different cameras.
// Inflate only the stereo contribution. Keep the left bearing for rotation
// and allow subsequent temporal parallax to constrain the free depth.
TrackedFeature SlidingWindowSmoother::BackendObservation(const TrackedFeature& input) const {
  const double gain = backend_cfg_.depth_uncertainty_gain;
  if (gain == 0. || !input.has_right)
    return input;
  const SE3d right_left = rig_cfg_.t_b_c1.inverse() * rig_cfg_.t_b_c0;
  Vec3d ray;
  Vec2d infinity;
  Eigen::Matrix<double, 2, 3> jac;
  if (!cam_left_->Unproject(input.uv_left, &ray) ||
      !cam_right_->Project(right_left.so3() * ray, &infinity, &jac))
    return input;
  Vec2d tangent = jac * right_left.translation();
  if (!tangent.allFinite() || tangent.squaredNorm() < 1e-12)
    return input;
  tangent.normalize();
  const double disparity = tangent.dot(input.uv_right - infinity);
  const double ratio = std::hypot(tangent.x() * rig_cfg_.right.fx / rig_cfg_.left.fx,
                                  tangent.y() * rig_cfg_.right.fy / rig_cfg_.left.fy);
  const double sigma = backend_cfg_.pixel_noise_sigma *
                       std::hypot(ratio * input.obs_sigma_scale, input.RightSigmaScale());
  const double relative = sigma / std::max(1e-6, disparity);
  TrackedFeature result = input;
  result.stereo_sigma_scale *= std::sqrt(1. + std::min(3., gain * relative * relative));
  return result;
}

// A missing right pixel otherwise ends the entire depth segment when
// the oldest host leaves. Bridge a stereo dropout only with independent
// depth support in the surviving window and a consistent new left pixel.
bool SlidingWindowSmoother::CanKeepTrack(const Landmark& lm) const {
  if (lm.is_dynamic || lm.dynamic_violations || low_vision_streak_ || lm.host != window_.front().id)
    return false;
  const auto& newest = window_.back();
  const auto it = newest.observations.find(lm.id);
  if (it == newest.observations.end() || it->second.has_right)
    return false;
  // A good fit on the new left pixel alone can hide a biased depth.
  // Check all retained views with raw pixels, before stereo downweighting.
  const Vec3d world = WorldPoint(lm, td_delta_);
  const double limit = backend_cfg_.pixel_noise_sigma;
  const auto consistent = [&](const Vec3d& local, const CameraModel& camera, const Vec2d& obs) {
    Vec2d uv;
    return local.z() > .2 && camera.Project(local, &uv) && (uv - obs).norm() < limit;
  };
  int stereo = 0, support = 0;
  for (size_t i = 1; i < window_.size(); ++i) {
    const auto& state = window_[i];
    if (state.preint_from_prev && state.preint_from_prev->HasShock())
      return false;
    const auto found = state.observations.find(lm.id);
    if (found == state.observations.end())
      continue;
    const auto& obs = found->second;
    const Vec3d body = state.t_w_b.inverse() * world;
    if (!consistent(rig_cfg_.t_b_c0.inverse() * body, *cam_left_, obs.uv_left))
      return false;
    if (obs.has_right) {
      if (!consistent(rig_cfg_.t_b_c1.inverse() * body, *cam_right_, obs.uv_right))
        return false;
      ++stereo;
    }
    ++support;
  }
  return support >= backend_cfg_.min_rehost_keyframes && stereo >= 2;
}

}  // namespace r680_vio
