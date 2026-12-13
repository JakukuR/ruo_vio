#include "r680_vio/imu/conditioner.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace r680_vio {
namespace {
constexpr double kBin = 2.0 * std::numbers::pi / 256;
// Search only 0.25 ... 0.46 times the sample rate. The lower band contains
// ordinary maneuver energy and is deliberately outside the search.
constexpr int kLow = 64;
constexpr int kHigh = 118;
}  // namespace

ImuConditioner::ImuConditioner(const ImuNoiseConfig& config) : cfg_(config) {
  if ((cfg_.reject_impulses || cfg_.adaptive_notch) &&
      (!(cfg_.nominal_rate_hz > 0) || !std::isfinite(cfg_.nominal_rate_hz) ||
       !(cfg_.max_angular_accel_radps2 > 0) || !std::isfinite(cfg_.max_angular_accel_radps2) ||
       !(cfg_.max_jerk_mps3 > 0) || !std::isfinite(cfg_.max_jerk_mps3)))
    throw std::invalid_argument("Invalid IMU conditioning parameters");
}

void ImuConditioner::Reset() {
  stats_ = {};
  axes_ = {};
  count_ = 0;
  last_ns_.reset();
}

// Fraction of first-difference energy explained by a single sinusoid.
// Goertzel power is invariant to reversal but not a circular shift.
int ImuConditioner::Axis::Peak(double min_rms) const {
  double energy = 0;
  for (double d : differences)
    energy += d * d;
  if (energy < differences.size() * min_rms * min_rms)
    return 0;
  double best = 0;
  int bin = 0;
  for (int k = kLow; k <= kHigh; ++k) {
    const double c = 2 * std::cos(k * kBin);
    double a = 0, b = 0;
    for (int j = 0; j < int(differences.size()); ++j) {
      double next = differences[(write + j) % differences.size()] + c * a - b;
      b = a;
      a = next;
    }
    const double power = a * a + b * b - c * a * b;
    if (power > best) {
      best = power;
      bin = k;
    }
  }
  return 2 * best > .68 * differences.size() * energy ? bin : 0;
}

double ImuConditioner::Axis::Filter(double sample, int count, double min_rms, bool* filtered) {
  differences[write] = sample - last;
  write = (write + 1) % differences.size();
  if (count >= 64 && count % 16 == 0) {
    const int candidate = Peak(min_rms);
    // Two agreeing windows to engage, two misses to release.
    if (candidate && pending_bin && std::abs(candidate - pending_bin) <= 1) {
      if (std::abs(candidate - locked_bin) > 1)
        locked_bin = candidate;
    } else if (!candidate && !pending_bin) {
      locked_bin = 0;
    }
    pending_bin = candidate;
  }
  double result = sample;
  if (locked_bin) {
    // Unity DC gain, Q=6. Keep the input and output histories warm in bypass.
    const double w = locked_bin * kBin;
    const double c = 2 * std::cos(w);
    const double alpha = std::sin(w) / 12;
    result = (sample + x2 - c * (x1 - y1) - (1 - alpha) * y2) / (1 + alpha);
    *filtered = true;
  }
  x2 = x1;
  x1 = sample;
  y2 = y1;
  y1 = result;
  return result;
}

ImuSample ImuConditioner::Process(const ImuSample& sample) {
  if (!cfg_.reject_impulses && !cfg_.adaptive_notch)
    return sample;
  const double dt = last_ns_ ? NsToSec(sample.timestamp_ns - *last_ns_) : 0;
  if (last_ns_ && std::abs(dt * cfg_.nominal_rate_hz - 1) > .25) {
    axes_ = {};
    count_ = 0;
    ++stats_.timing_resets;
  }
  last_ns_ = sample.timestamp_ns;
  ImuSample out = sample;
  bool filtered = false;
  for (int i = 0; i < 6; ++i) {
    Axis& axis = axes_[i];
    double& value = i < 3 ? out.gyro_radps[i] : out.accel_mps2[i - 3];
    const double limit = dt * (i < 3 ? cfg_.max_angular_accel_radps2 : cfg_.max_jerk_mps3);
    // Keep unaffected axes intact. After two anomalous samples, follow a
    // sustained step instead of indefinitely clipping a real change in motion.
    if (count_ && cfg_.reject_impulses && axis.held < 2 && std::abs(value - axis.last) > limit) {
      ++axis.held;
      ++(i < 3 ? stats_.gyro_repairs : stats_.accel_repairs);
      value = axis.last;
    } else {
      axis.held = 0;
    }
    const double repaired = value;
    if (cfg_.adaptive_notch && count_)
      value = axis.Filter(value, count_, i < 3 ? .18 : 3., &filtered);
    axis.last = repaired;
  }
  if (filtered)
    ++stats_.notch_samples;
  // After warm-up we need only the phase of the 16-sample update cycle.
  if (++count_ == 64 + 16)
    count_ = 64;
  return out;
}
}  // namespace r680_vio
