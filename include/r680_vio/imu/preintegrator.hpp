#pragma once

#include <Eigen/Core>
#include <deque>
#include <span>

#include "r680_vio/common/config.hpp"
#include "r680_vio/common/types.hpp"

namespace r680_vio {

// Strip the optional endpoint samples of a single exposure interval.
[[nodiscard]] inline std::span<const ImuSample> MeasuredImu(std::span<const ImuSample> samples) {
  if (!samples.empty() && samples.front().interpolated)
    samples = samples.subspan(1);
  if (!samples.empty() && samples.back().interpolated)
    samples = samples.first(samples.size() - 1);
  return samples;
}

// Right Jacobian of SO(3) and its inverse (Forster et al., TRO 2017).
[[nodiscard]] Mat3d RightJacobianSO3(const Vec3d& phi);
[[nodiscard]] Mat3d RightJacobianInverseSO3(const Vec3d& phi);

// On-manifold IMU preintegrator (Forster / Basalt formulation) with exact
// first-order bias Jacobians and 9x9 measurement covariance propagation.
class ImuPreintegrator {
 public:
  ImuPreintegrator(const ImuNoiseConfig& noise, const ImuBias& linearization_bias);

  void Reset(const ImuBias& linearization_bias);

  // Clip a sorted, already available IMU queue to a camera interval. Preserve
  // empty intervals and do not interpolate across a dropout or extrapolate.
  [[nodiscard]] static std::vector<ImuSample> Slice(const std::deque<ImuSample>& queue,
                                                    TimestampNs start, TimestampNs end,
                                                    double max_gap_s);

  // Midpoint integration over interval [t_k, t_k + dt_s].
  void Integrate(const Vec3d& gyro_0, const Vec3d& accel_0, const Vec3d& gyro_1,
                 const Vec3d& accel_1, double dt_s, ImuNoiseScale noise_scale = {});

  // Predict next state (t_w_b_j, v_w_j) from (t_w_b_i, v_w_i) using current preintegration.
  void PredictState(const SE3d& t_w_b_i, const Vec3d& v_w_i, const ImuBias& bias_i,
                    const Vec3d& gravity_w, SE3d* t_w_b_j, Vec3d* v_w_j) const;

  // Bias-corrected deltas evaluated at bias_i.
  [[nodiscard]] SO3d CorrectedDeltaR(const ImuBias& bias_i) const;
  [[nodiscard]] Vec3d CorrectedDeltaV(const ImuBias& bias_i) const;
  [[nodiscard]] Vec3d CorrectedDeltaP(const ImuBias& bias_i) const;

  // Evaluates 9D residual [r_R(3), r_v(3), r_p(3)] and analytical 9x15 Jacobians
  // wrt state_i = [dp_i, dtheta_i, dv_i, dbg_i, dba_i] and state_j = [dp_j, dtheta_j, dv_j, dbg_j,
  // dba_j].
  [[nodiscard]] Eigen::Matrix<double, 9, 1> EvaluateResidual(
      const SE3d& t_w_b_i, const Vec3d& v_w_i, const ImuBias& bias_i, const SE3d& t_w_b_j,
      const Vec3d& v_w_j, const Vec3d& gravity_w, Eigen::Matrix<double, 9, 15>* j_i = nullptr,
      Eigen::Matrix<double, 9, 15>* j_j = nullptr) const;

  [[nodiscard]] double TotalDt() const noexcept { return dt_sum_; }
  [[nodiscard]] int SampleCount() const noexcept { return sample_count_; }
  [[nodiscard]] const SO3d& DeltaR() const noexcept { return delta_r_; }
  [[nodiscard]] const Vec3d& DeltaV() const noexcept { return delta_v_; }
  [[nodiscard]] const Vec3d& DeltaP() const noexcept { return delta_p_; }
  [[nodiscard]] const ImuBias& LinearizationBias() const noexcept { return lin_bias_; }
  [[nodiscard]] const Mat9d& Covariance() const noexcept { return cov_; }
  [[nodiscard]] Mat9d SqrtInformation() const;

  [[nodiscard]] const Mat3d& DrDbg() const noexcept { return d_r_d_bg_; }
  [[nodiscard]] const Mat3d& DvDbg() const noexcept { return d_v_d_bg_; }
  [[nodiscard]] const Mat3d& DvDba() const noexcept { return d_v_d_ba_; }
  [[nodiscard]] const Mat3d& DpDbg() const noexcept { return d_p_d_bg_; }
  [[nodiscard]] const Mat3d& DpDba() const noexcept { return d_p_d_ba_; }

  // Shock, high-frequency vibration, angular/linear excitation, and near-saturation diagnostics.
  [[nodiscard]] double MaxAccelNorm() const noexcept { return max_accel_norm_; }
  [[nodiscard]] double MaxGyroNorm() const noexcept { return max_gyro_norm_; }
  [[nodiscard]] double JerkRms() const noexcept;
  [[nodiscard]] double AngAccelRms() const noexcept;
  [[nodiscard]] double LinAccelRms() const noexcept;
  [[nodiscard]] const Vec3d& EndGyroBody() const noexcept { return last_gyro_b_; }
  [[nodiscard]] int SaturatedSamples() const noexcept { return saturated_samples_; }
  [[nodiscard]] bool HasSaturation() const noexcept { return saturated_samples_ > 0; }
  [[nodiscard]] bool HasShock() const noexcept;

 private:
  ImuNoiseConfig noise_;
  ImuBias lin_bias_;

  double dt_sum_ = 0.0;
  int sample_count_ = 0;

  double max_accel_norm_ = 0.0;
  double max_gyro_norm_ = 0.0;
  double jerk_sq_sum_ = 0.0;
  double ang_accel_sq_sum_ = 0.0;
  double lin_accel_sq_sum_ = 0.0;
  Vec3d last_gyro_b_ = Vec3d::Zero();
  int saturated_samples_ = 0;

  SO3d delta_r_;
  Vec3d delta_v_ = Vec3d::Zero();
  Vec3d delta_p_ = Vec3d::Zero();

  Mat3d d_r_d_bg_ = Mat3d::Zero();
  Mat3d d_v_d_bg_ = Mat3d::Zero();
  Mat3d d_v_d_ba_ = Mat3d::Zero();
  Mat3d d_p_d_bg_ = Mat3d::Zero();
  Mat3d d_p_d_ba_ = Mat3d::Zero();

  Mat9d cov_ = Mat9d::Zero();  // Ordering: [d_theta(3), d_v(3), d_p(3)]
};

}  // namespace r680_vio
