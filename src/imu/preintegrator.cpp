#include "r680_vio/imu/preintegrator.hpp"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <iterator>

namespace r680_vio {

Mat3d RightJacobianSO3(const Vec3d& phi) {
  const double theta2 = phi.squaredNorm();
  const Mat3d hat = SO3d::hat(phi);
  if (theta2 < 1e-10) {
    return Mat3d::Identity() - 0.5 * hat + (1.0 / 6.0) * (hat * hat);
  }
  const double theta = std::sqrt(theta2);
  const double c1 = (1.0 - std::cos(theta)) / theta2;
  const double c2 = (theta - std::sin(theta)) / (theta2 * theta);
  return Mat3d::Identity() - c1 * hat + c2 * (hat * hat);
}

Mat3d RightJacobianInverseSO3(const Vec3d& phi) {
  const double theta2 = phi.squaredNorm();
  const Mat3d hat = SO3d::hat(phi);
  if (theta2 < 1e-10) {
    return Mat3d::Identity() + 0.5 * hat + (1.0 / 12.0) * (hat * hat);
  }
  const double theta = std::sqrt(theta2);
  const double c = (1.0 / theta2) - (1.0 + std::cos(theta)) / (2.0 * theta * std::sin(theta));
  return Mat3d::Identity() + 0.5 * hat + c * (hat * hat);
}

ImuPreintegrator::ImuPreintegrator(const ImuNoiseConfig& noise, const ImuBias& linearization_bias)
    : noise_(noise), lin_bias_(linearization_bias) {
  Reset(linearization_bias);
}

std::vector<ImuSample> ImuPreintegrator::Slice(const std::deque<ImuSample>& queue,
                                               TimestampNs start, TimestampNs end,
                                               double max_gap_s) {
  if (end <= start)
    return {};
  const auto first = std::lower_bound(
      queue.begin(), queue.end(), start,
      [](const ImuSample& sample, TimestampNs t) { return sample.timestamp_ns < t; });
  const auto last = std::upper_bound(
      first, queue.end(), end,
      [](TimestampNs t, const ImuSample& sample) { return t < sample.timestamp_ns; });
  if (first == last)
    return {};

  std::vector<ImuSample> out;
  out.reserve(static_cast<size_t>(last - first) + 2);
  auto boundary = [&](const ImuSample& a, const ImuSample& b, TimestampNs t) {
    const auto span = b.timestamp_ns - a.timestamp_ns;
    if (span <= 0 || NsToSec(span) > max_gap_s)
      return;
    const double f = static_cast<double>(t - a.timestamp_ns) / static_cast<double>(span);
    out.push_back({t, a.gyro_radps + f * (b.gyro_radps - a.gyro_radps),
                   a.accel_mps2 + f * (b.accel_mps2 - a.accel_mps2), b.noise, true});
  };
  if (first != queue.begin() && first->timestamp_ns > start)
    boundary(*std::prev(first), *first, start);
  out.insert(out.end(), first, last);
  if (last != queue.end() && std::prev(last)->timestamp_ns < end)
    boundary(*std::prev(last), *last, end);
  return out;
}

void ImuPreintegrator::Reset(const ImuBias& linearization_bias) {
  lin_bias_ = linearization_bias;
  dt_sum_ = 0.0;
  sample_count_ = 0;
  max_accel_norm_ = 0.0;
  max_gyro_norm_ = 0.0;
  jerk_sq_sum_ = 0.0;
  ang_accel_sq_sum_ = 0.0;
  lin_accel_sq_sum_ = 0.0;
  last_gyro_b_.setZero();
  saturated_samples_ = 0;
  delta_r_ = SO3d();
  delta_v_.setZero();
  delta_p_.setZero();
  d_r_d_bg_.setZero();
  d_v_d_bg_.setZero();
  d_v_d_ba_.setZero();
  d_p_d_bg_.setZero();
  d_p_d_ba_.setZero();
  cov_.setZero();
}

void ImuPreintegrator::Integrate(const Vec3d& gyro_0, const Vec3d& accel_0, const Vec3d& gyro_1,
                                 const Vec3d& accel_1, double dt_s, ImuNoiseScale noise_scale) {
  if (dt_s <= 0.0) {
    return;
  }

  const Vec3d w = 0.5 * (gyro_0 + gyro_1) - lin_bias_.gyro;
  const Vec3d phi = w * dt_s;
  const SO3d d_r_step = SO3d::exp(phi);
  const Mat3d jr = RightJacobianSO3(phi);

  const Mat3d r_k = delta_r_.matrix();
  const SO3d delta_r_next = delta_r_ * d_r_step;
  const Mat3d r_k1 = delta_r_next.matrix();

  const Vec3d a0 = accel_0 - lin_bias_.accel;
  const Vec3d a1 = accel_1 - lin_bias_.accel;
  const Vec3d a_mid_world = 0.5 * (r_k * a0 + r_k1 * a1);
  const Vec3d a_mid_body = 0.5 * (a0 + a1);

  // Covariance propagation in tangent space [d_theta(3), d_v(3), d_p(3)].
  Mat9d f = Mat9d::Identity();
  const Mat3d step_rt = d_r_step.matrix().transpose();
  f.block<3, 3>(0, 0) = step_rt;
  f.block<3, 3>(6, 3) = Mat3d::Identity() * dt_s;

  // Interval-average rate noise [n_g, n_a], with Q_d = Q_c / dt.
  Eigen::Matrix<double, 9, 6> g = Eigen::Matrix<double, 9, 6>::Zero();
  g.block<3, 3>(0, 0) = jr * dt_s;
  if (noise_.midpoint_covariance) {
    // A right rotation error at the start reaches the end via step_rt.
    // Gyro noise also rotates the second endpoint force within this step.
    const Mat3d end = -0.5 * dt_s * r_k1 * SO3d::hat(a1);
    f.block<3, 3>(3, 0) = -0.5 * dt_s * r_k * SO3d::hat(a0) + end * step_rt;
    g.block<3, 3>(3, 0) = end * jr * dt_s;
    g.block<3, 3>(3, 3) = 0.5 * dt_s * (r_k + r_k1);
    f.block<3, 3>(6, 0) = (0.5 * dt_s) * f.block<3, 3>(3, 0);
    g.bottomRows<3>() = (0.5 * dt_s) * g.middleRows<3>(3);
  } else {
    const Mat3d r_mid = (delta_r_ * SO3d::exp(0.5 * phi)).matrix();
    const Mat3d a_hat = SO3d::hat(a_mid_body);
    f.block<3, 3>(3, 0) = -r_mid * a_hat * dt_s;
    f.block<3, 3>(6, 0) = -0.5 * r_mid * a_hat * dt_s * dt_s;
    g.block<3, 3>(3, 3) = r_mid * dt_s;
    g.block<3, 3>(6, 3) = 0.5 * r_mid * dt_s * dt_s;
  }

  // Discrete noise covariance Q_d = Q_c / dt_s (since g already contains dt_s).
  // Under high-G impacts, high-frequency structural resonance/vibration, or near-saturation
  // excitation, MEMS IMUs suffer scale-factor nonlinearity, axis cross-coupling, and parasitic
  // Coriolis errors; track physical anomaly metrics and smoothly inflate step noise variance
  // while keeping normal/brisk motion tightly trusted.
  const double raw_a_peak = std::max(accel_0.norm(), accel_1.norm());
  const double raw_w_peak = std::max(gyro_0.norm(), gyro_1.norm());
  const double step_dt_safe = std::max(dt_s, 1e-4);
  const double step_jerk = (accel_1 - accel_0).norm() / step_dt_safe;
  const double step_ang_accel = (gyro_1 - gyro_0).norm() / step_dt_safe;
  const double step_lin_accel = std::abs(a_mid_body.norm() - kGravityMagnitude);
  max_accel_norm_ = std::max(max_accel_norm_, raw_a_peak);
  max_gyro_norm_ = std::max(max_gyro_norm_, raw_w_peak);
  jerk_sq_sum_ += step_jerk * step_jerk;
  ang_accel_sq_sum_ += step_ang_accel * step_ang_accel;
  lin_accel_sq_sum_ += step_lin_accel * step_lin_accel;
  last_gyro_b_ = gyro_1 - lin_bias_.gyro;
  // Near-saturation guard (catches both +/-8g IMUs like BNO086 and severe +/-16g shocks).
  const bool accel_saturated = (raw_a_peak >= 72.0);
  const bool gyro_saturated = (raw_w_peak >= 28.0);
  if (accel_saturated || gyro_saturated) {
    ++saturated_samples_;
  }

  const double w_excess = std::max(0.0, w.norm() - 4.0);
  const double a_excess = std::max(0.0, std::abs(a_mid_body.norm() - kGravityMagnitude) - 12.0);
  const double jerk_excess = std::max(0.0, step_jerk - 150.0);
  // Keep gyro covariance tight during non-saturated high-G linear whipping / coning so motion-blur
  // visual residuals cannot drag b_g off-center; only inflate strongly on genuine gyro saturation.
  double gyro_dyn_scale =
      1.0 + 0.005 * w_excess * w_excess + std::min(3.0, 2e-6 * jerk_excess * jerk_excess);
  double accel_dyn_scale = 1.0 + 0.04 * a_excess * a_excess + 5e-4 * jerk_excess * jerk_excess;
  // The online high-frequency estimate overlaps with jerk inflation.
  // Use the larger variance, retaining the separate saturation guards.
  if (noise_.adaptive_noise_gain > 0.) {
    gyro_dyn_scale = std::max(gyro_dyn_scale, noise_scale.gyro);
    accel_dyn_scale = std::max(accel_dyn_scale, noise_scale.accel);
  }
  if (gyro_saturated) {
    gyro_dyn_scale *= 16.0;
  } else if (accel_saturated) {
    gyro_dyn_scale *= 4.0;
  }
  if (accel_saturated) {
    accel_dyn_scale *= 25.0;
  }

  Mat6d q_d = Mat6d::Zero();
  const double inv_dt = 1.0 / dt_s;
  q_d.block<3, 3>(0, 0) = Mat3d::Identity() * (noise_.gyro_noise_density *
                                               noise_.gyro_noise_density * inv_dt * gyro_dyn_scale);
  q_d.block<3, 3>(3, 3) =
      Mat3d::Identity() *
      (noise_.accel_noise_density * noise_.accel_noise_density * inv_dt * accel_dyn_scale);

  cov_ = f * cov_ * f.transpose() + g * q_d * g.transpose();
  cov_ = 0.5 * (cov_ + cov_.transpose());

  // First-order bias Jacobians (midpoint consistent).
  const Mat3d d_r_d_bg_next = step_rt * d_r_d_bg_ - jr * dt_s;
  const Mat3d d_v_d_bg_next =
      d_v_d_bg_ -
      0.5 * (r_k * SO3d::hat(a0) * d_r_d_bg_ + r_k1 * SO3d::hat(a1) * d_r_d_bg_next) * dt_s;
  const Mat3d d_v_d_ba_next = d_v_d_ba_ - 0.5 * (r_k + r_k1) * dt_s;
  const Mat3d d_p_d_bg_next =
      d_p_d_bg_ + d_v_d_bg_ * dt_s -
      0.25 * (r_k * SO3d::hat(a0) * d_r_d_bg_ + r_k1 * SO3d::hat(a1) * d_r_d_bg_next) * dt_s * dt_s;
  const Mat3d d_p_d_ba_next = d_p_d_ba_ + d_v_d_ba_ * dt_s - 0.25 * (r_k + r_k1) * dt_s * dt_s;

  // State increments.
  delta_p_ += delta_v_ * dt_s + 0.5 * a_mid_world * dt_s * dt_s;
  delta_v_ += a_mid_world * dt_s;
  delta_r_ = delta_r_next;

  d_r_d_bg_ = d_r_d_bg_next;
  d_v_d_bg_ = d_v_d_bg_next;
  d_v_d_ba_ = d_v_d_ba_next;
  d_p_d_bg_ = d_p_d_bg_next;
  d_p_d_ba_ = d_p_d_ba_next;

  dt_sum_ += dt_s;
  ++sample_count_;
}

SO3d ImuPreintegrator::CorrectedDeltaR(const ImuBias& bias_i) const {
  const Vec3d dbg = bias_i.gyro - lin_bias_.gyro;
  return delta_r_ * SO3d::exp(d_r_d_bg_ * dbg);
}

Vec3d ImuPreintegrator::CorrectedDeltaV(const ImuBias& bias_i) const {
  const Vec3d dbg = bias_i.gyro - lin_bias_.gyro;
  const Vec3d dba = bias_i.accel - lin_bias_.accel;
  return delta_v_ + d_v_d_bg_ * dbg + d_v_d_ba_ * dba;
}

Vec3d ImuPreintegrator::CorrectedDeltaP(const ImuBias& bias_i) const {
  const Vec3d dbg = bias_i.gyro - lin_bias_.gyro;
  const Vec3d dba = bias_i.accel - lin_bias_.accel;
  return delta_p_ + d_p_d_bg_ * dbg + d_p_d_ba_ * dba;
}

void ImuPreintegrator::PredictState(const SE3d& t_w_b_i, const Vec3d& v_w_i, const ImuBias& bias_i,
                                    const Vec3d& gravity_w, SE3d* t_w_b_j, Vec3d* v_w_j) const {
  const SO3d r_j = t_w_b_i.so3() * CorrectedDeltaR(bias_i);
  const Vec3d p_j = t_w_b_i.translation() + v_w_i * dt_sum_ + 0.5 * gravity_w * dt_sum_ * dt_sum_ +
                    t_w_b_i.so3() * CorrectedDeltaP(bias_i);
  *t_w_b_j = SE3d(r_j, p_j);
  *v_w_j = v_w_i + gravity_w * dt_sum_ + t_w_b_i.so3() * CorrectedDeltaV(bias_i);
}

Eigen::Matrix<double, 9, 1> ImuPreintegrator::EvaluateResidual(
    const SE3d& t_w_b_i, const Vec3d& v_w_i, const ImuBias& bias_i, const SE3d& t_w_b_j,
    const Vec3d& v_w_j, const Vec3d& gravity_w, Eigen::Matrix<double, 9, 15>* j_i,
    Eigen::Matrix<double, 9, 15>* j_j) const {
  const SO3d dr_corr = CorrectedDeltaR(bias_i);
  const Vec3d dv_corr = CorrectedDeltaV(bias_i);
  const Vec3d dp_corr = CorrectedDeltaP(bias_i);

  const Mat3d r_i_t = t_w_b_i.so3().matrix().transpose();
  const SO3d err_r = dr_corr.inverse() * (t_w_b_i.so3().inverse() * t_w_b_j.so3());
  const Vec3d r_r = err_r.log();

  const Vec3d dv_world = v_w_j - v_w_i - gravity_w * dt_sum_;
  const Vec3d dv_body = r_i_t * dv_world;
  const Vec3d r_v = dv_body - dv_corr;

  const Vec3d dp_world = t_w_b_j.translation() - t_w_b_i.translation() - v_w_i * dt_sum_ -
                         0.5 * gravity_w * dt_sum_ * dt_sum_;
  const Vec3d dp_body = r_i_t * dp_world;
  const Vec3d r_p = dp_body - dp_corr;

  Eigen::Matrix<double, 9, 1> res;
  res.segment<3>(0) = r_r;
  res.segment<3>(3) = r_v;
  res.segment<3>(6) = r_p;

  if (j_i != nullptr || j_j != nullptr) {
    const Mat3d jr_inv = RightJacobianInverseSO3(r_r);
    const Mat3d r_ji = t_w_b_j.so3().matrix().transpose() * t_w_b_i.so3().matrix();

    if (j_i != nullptr) {
      j_i->setZero();
      // State ordering: [dp(0..2), dtheta(3..5), dv(6..8), dbg(9..11), dba(12..14)]
      const Vec3d dbg = bias_i.gyro - lin_bias_.gyro;
      const Mat3d jr_bg = RightJacobianSO3(d_r_d_bg_ * dbg);

      // d r_R / d x_i
      j_i->block<3, 3>(0, 3) = -jr_inv * r_ji;
      j_i->block<3, 3>(0, 9) = -jr_inv * err_r.matrix().transpose() * jr_bg * d_r_d_bg_;

      // d r_v / d x_i
      j_i->block<3, 3>(3, 3) = SO3d::hat(dv_body);
      j_i->block<3, 3>(3, 6) = -r_i_t;
      j_i->block<3, 3>(3, 9) = -d_v_d_bg_;
      j_i->block<3, 3>(3, 12) = -d_v_d_ba_;

      // d r_p / d x_i
      j_i->block<3, 3>(6, 0) = -r_i_t;
      j_i->block<3, 3>(6, 3) = SO3d::hat(dp_body);
      j_i->block<3, 3>(6, 6) = -r_i_t * dt_sum_;
      j_i->block<3, 3>(6, 9) = -d_p_d_bg_;
      j_i->block<3, 3>(6, 12) = -d_p_d_ba_;
    }

    if (j_j != nullptr) {
      j_j->setZero();
      j_j->block<3, 3>(0, 3) = jr_inv;
      j_j->block<3, 3>(3, 6) = r_i_t;
      j_j->block<3, 3>(6, 0) = r_i_t;
    }
  }

  return res;
}

Mat9d ImuPreintegrator::SqrtInformation() const {
  // Small physically realistic regularization floor so very short single-frame preintegration
  // intervals stay numerically well-conditioned without loosening normal IMU accuracy.
  Mat9d reg_cov = cov_;
  reg_cov.block<3, 3>(0, 0) += Mat3d::Identity() * 1e-8;  // >= 0.1 mrad
  constexpr double velocity_variance = 1e-6;              // 1 mm/s standard deviation
  reg_cov.block<3, 3>(3, 3) += Mat3d::Identity() * velocity_variance;
  if (noise_.integrated_velocity_floor && dt_sum_ > 1e-6) {
    // Model the same endpoint velocity floor as white acceleration integrated
    // over this interval. Integrating [1, T-t] [1, T-t]^T with spectral
    // density velocity_variance/T gives the VP cross term and PP block.
    const double cross = velocity_variance * dt_sum_ * .5;
    reg_cov.block<3, 3>(3, 6).diagonal().array() += cross;
    reg_cov.block<3, 3>(6, 3).diagonal().array() += cross;
    reg_cov.block<3, 3>(6, 6).diagonal().array() += velocity_variance * dt_sum_ * dt_sum_ / 3.;
  } else {
    reg_cov.block<3, 3>(6, 6) += Mat3d::Identity() * 1e-7;
  }
  Eigen::LLT<Mat9d> llt(reg_cov);
  if (llt.info() != Eigen::Success) {
    return Mat9d::Identity() * 10.0;
  }
  const Mat9d l_inv = llt.matrixL().solve(Mat9d::Identity());
  return l_inv;
}

double ImuPreintegrator::JerkRms() const noexcept {
  if (sample_count_ <= 0) {
    return 0.0;
  }
  return std::sqrt(jerk_sq_sum_ / static_cast<double>(sample_count_));
}

double ImuPreintegrator::AngAccelRms() const noexcept {
  if (sample_count_ <= 0) {
    return 0.0;
  }
  return std::sqrt(ang_accel_sq_sum_ / static_cast<double>(sample_count_));
}

double ImuPreintegrator::LinAccelRms() const noexcept {
  if (sample_count_ <= 0) {
    return 0.0;
  }
  return std::sqrt(lin_accel_sq_sum_ / static_cast<double>(sample_count_));
}

bool ImuPreintegrator::HasShock() const noexcept {
  return max_accel_norm_ > 32.0 || JerkRms() > 180.0 || max_gyro_norm_ > 8.0 ||
         saturated_samples_ > 0;
}

}  // namespace r680_vio
