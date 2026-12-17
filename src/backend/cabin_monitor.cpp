#include "r680_vio/backend/cabin_monitor.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include "r680_vio/frontend/local_feature_matcher.hpp"

namespace r680_vio {
namespace {
// Independently normalize the two eyes. Stereo support is checked on the actual
// tracks so a small textured area need not pass a global contrast threshold.
cv::Mat View(const StereoFrame& frame) {
  cv::Mat result(2, 80 * 50, CV_32F);
  int i = 0;
  for (const auto* eye : {&frame.left_gray, &frame.right_gray}) {
    if (eye->empty())
      return {};
    cv::Mat reduced;
    cv::resize(*eye, reduced, {80, 50}, 0, 0, cv::INTER_AREA);
    cv::Scalar mean, dev;
    cv::meanStdDev(reduced, mean, dev);
    if (dev[0] < 2.)
      return {};
    reduced.reshape(1, 1).convertTo(result.row(i++), CV_32F, 1. / dev[0], -mean[0] / dev[0]);
  }
  return result;
}
double Median(std::vector<double>& values) {
  auto mid = values.begin() + values.size() / 2;
  std::nth_element(values.begin(), mid, values.end());
  return *mid;
}
}  // namespace

void CabinMonitor::Reset() {
  phase_ = Phase::kRest;
  out_ = {};
  rest_.clear();
  points_.clear();
  last_stereo_.clear();
  reference_.release();
  lost_.reset();
  last_force_.reset();
  blind_force_.reset();
  blocked_ = false;
}

void CabinMonitor::Abort() {
  const bool active = phase_ == Phase::kActive;
  const auto stamp = out_.timestamp_ns;
  const bool block = blocked_ || active;
  Reset();
  blocked_ = block;
  out_.timestamp_ns = stamp;
  if (active)
    out_.event = CabinEvent::kAbort;
}

bool CabinMonitor::Matches(const OpticalFlowResult& flow) {
  std::vector<double> moving, fixed;
  const Vec3d shift = rig_.t_b_c0.so3().inverse() * (base_.normalized() * height_);
  for (const auto& f : flow.features) {
    const auto it = points_.find(f.id);
    if (it == points_.end() || !f.has_right)
      continue;
    Vec2d predicted;
    if (!left_.Project(it->second.second - shift, &predicted))
      continue;
    moving.push_back((predicted - f.uv_left).norm());
    fixed.push_back((it->second.first - f.uv_left).norm());
  }
  out_.paired = static_cast<int>(moving.size());
  if (out_.paired < 12)
    return false;
  out_.moving_px = Median(moving);
  out_.fixed_px = Median(fixed);
  return out_.fixed_px < .5 && out_.moving_px > out_.fixed_px + 1.;
}

void CabinMonitor::Observe(const StereoFrame& frame, const OpticalFlowResult& flow,
                           std::span<const ImuSample> samples, const VioEstimate& previous,
                           const std::optional<WheelSample>& wheel, bool require_wheel) {
  const auto last_hold = out_.held_pose;
  out_ = {};
  out_.timestamp_ns = frame.timestamp_ns;
  // Wheel speed can veto a stationary hypothesis, never initiate one.
  if ((require_wheel && !wheel) ||
      (wheel && (!std::isfinite(wheel->linear_x_mps) || !std::isfinite(wheel->angular_z_radps) ||
                 std::abs(wheel->linear_x_mps) > .02 || std::abs(wheel->angular_z_radps) > .03)))
    return Abort();
  const double t = NsToSec(frame.timestamp_ns);
  const double dt = NsToSec(frame.timestamp_ns - previous.timestamp_ns);
  if (dt <= 0. || dt > .15 || samples.empty())
    return Abort();
  Vec3d gyro = Vec3d::Zero(), acc = Vec3d::Zero();
  TimestampNs last = previous.timestamp_ns;
  int n = 0;
  for (const auto& m : samples) {
    if (m.interpolated || m.timestamp_ns <= previous.timestamp_ns)
      continue;
    if (m.timestamp_ns - last > 30000000)
      return Abort();
    last = m.timestamp_ns;
    gyro += m.gyro_radps;
    acc += m.accel_mps2;
    ++n;
  }
  if (n < 2 || frame.timestamp_ns - last > 30000000)
    return Abort();
  acc /= n;
  if ((gyro / n - previous.bias.gyro).norm() > .05) {
    Abort();
    blocked_ = false;
    return;
  }
  if (blocked_)
    return;
  auto view = View(frame);
  if (view.empty() || flow.num_stereo_matches < 12) {
    if (phase_ != Phase::kActive) {
      const auto initial = blind_force_.value_or(last_force_.value_or(acc.norm()));
      Abort();
      blind_force_ = initial;
      blocked_ = std::abs(acc.norm() - initial) > .15;
      return;
    }
    if (!lost_) {
      lost_ = t - dt;
      out_.event = CabinEvent::kHold;
    }
    if (t - *lost_ > (require_wheel ? 2. : .5))
      return Abort();
    out_.held_s = t - *lost_;
    if (require_wheel) {
      if (out_.event == CabinEvent::kHold && previous.valid_output)
        out_.held_pose = previous.t_w_b;
      else
        out_.held_pose = last_hold;
      if (!out_.held_pose)
        return Abort();
    }
  } else {
    if (!reference_.empty()) {
      for (int i = 0; i < 2; ++i)
        if (view.row(i).dot(reference_.row(i)) < .95 * view.cols)
          return Abort();
    } else {
      reference_ = std::move(view);
    }
    if (lost_)
      out_.event = CabinEvent::kResume;
    lost_.reset();
    blind_force_.reset();
  }
  last_force_ = acc.norm();
  if (phase_ == Phase::kRest) {
    if (!previous.valid_output || acc.norm() < 8. || acc.norm() > 12.)
      return Abort();
    if (rest_.empty() || (acc - rest_.front().second).norm() <= .1) {
      rest_.emplace_back(t, acc);
      while (t - rest_.front().first > 1.5)
        rest_.pop_front();
      last_stereo_ = flow.features;
      out_.ready = t - rest_.front().first >= 1.;
      return;
    }
    if (t - rest_.front().first < 1.) {
      // A vertical impulse before readiness can be a missed launch. A
      // subsequent coast is indistinguishable from rest, so its braking
      // pulse must not start a ride in the opposite direction.
      const auto& initial = rest_.front().second;
      blocked_ = std::abs((acc - initial).dot(initial.normalized())) > .1;
      return Abort();
    }
    // Keep the beginning of the launch out of the gravity/bias estimate.
    // Those samples still contribute to the elevator impulse even if they
    // were below the trigger threshold. A tiny bias accumulates over a long coast.
    auto split = rest_.begin();
    base_.setZero();
    base_time_ = 0.;
    while (split != rest_.end() && t - split->first >= .2) {
      base_ += split->second;
      base_time_ += split->first;
      ++split;
    }
    const auto count = split - rest_.begin();
    if (!count)
      return Abort();
    base_ /= count;
    base_time_ /= count;
    speed_ = height_ = 0.;
    start_ = std::prev(split)->first;
    double last_time = start_;
    for (; split != rest_.end(); ++split) {
      const double step = split->first - last_time;
      const double axial = (split->second - base_).dot(base_.normalized());
      height_ += (speed_ + .5 * axial * step) * step;
      speed_ += axial * step;
      last_time = split->first;
    }
    const auto rl = rig_.t_b_c1.inverse() * rig_.t_b_c0;
    for (const auto& f : last_stereo_) {
      Vec3d p;
      if (f.has_right && TriangulateRayPair(left_, right_, rl, f.uv_left, f.uv_right, 20., &p))
        points_.emplace(f.id, std::make_pair(f.uv_left, p));
    }
    if (points_.size() < 12)
      return Abort();
    phase_ = Phase::kCandidate;
    candidate_start_ = t - dt;
  }
  const Vec3d delta = acc - base_, up = base_.normalized();
  const double az = delta.dot(up);
  if ((delta - az * up).norm() > .2)
    return Abort();
  height_ += (speed_ + .5 * az * dt) * dt;
  speed_ += az * dt;
  if (phase_ == Phase::kCandidate) {
    if (t - candidate_start_ > 1.)
      return Abort();
    if (t - candidate_start_ >= .3 && std::abs(speed_) > .25 && Matches(flow)) {
      phase_ = Phase::kActive;
      out_.event = CabinEvent::kEnter;
      sign_ = std::copysign(1., speed_);
      coast_ = coast_bias_ = 0.;
      brake_ = quiet_ = -1.;
    }
  } else {
    Integrate(t, dt, az);
  }
  out_.active = phase_ == Phase::kActive;
  out_.candidate = phase_ == Phase::kCandidate;
}

// Confirm a coast before accepting the opposite pulse. Only estimate height
// after a quiet endpoint and a velocity closure check.
void CabinMonitor::Integrate(double t, double dt, double az) {
  const double excess = az - coast_bias_;
  if (brake_ < 0.) {
    if (coast_ >= .25 && excess * sign_ < -.15)
      brake_ = t;
    else if (coast_ < .25)
      coast_ = std::abs(az) < .1 ? coast_ + dt : 0.;
    else if (std::abs(excess) < .1)
      coast_bias_ += dt * excess;
  }
  if (t - start_ > 120. || (brake_ >= 0. && t - brake_ > 6.))
    return Abort();
  if (brake_ < 0. || lost_ || std::abs(excess) >= .10) {
    quiet_ = -1.;
    return;
  }
  if (quiet_ < 0.) {
    quiet_ = t;
    end_sum_ = end_time_ = 0.;
    end_count_ = 0;
  }
  if (t - quiet_ >= .2) {
    end_sum_ += az;
    end_time_ += t;
    ++end_count_;
  }
  if (t - quiet_ < 1. || !end_count_)
    return;
  const double bias = end_sum_ / end_count_;
  const double slope = std::abs(bias) > .015 ? bias / (end_time_ / end_count_ - base_time_) : 0.;
  const double duration = t - start_;
  const double closure = speed_ - slope * duration * (.5 * (start_ + t) - base_time_);
  if (std::abs(closure) >= .15)
    return;
  const double dz = height_ - .5 * speed_ * duration + slope * duration * duration * duration / 12.;
  const auto stamp = out_.timestamp_ns;
  Reset();
  out_.timestamp_ns = stamp;
  out_.event = CabinEvent::kStop;
  out_.height_m = dz;
}
}  // namespace r680_vio
