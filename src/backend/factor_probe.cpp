#include <algorithm>
#include <limits>
#include "r680_vio/backend/prior_probe.hpp"
#include "r680_vio/backend/sliding_window.hpp"

namespace r680_vio {

// Restore into a private smoother, never into the live estimator. Every trial
// starts from the same pre-solve state and marginalized prior. The existing
// prior is deliberately not rebuilt when testing live Jacobians.
void SlidingWindowSmoother::ProbeFactors(SmootherSnapshot&& input, StageTrace& trace) const {
  SlidingWindowSmoother seed(backend_cfg_, rig_cfg_, imu_cfg_);
  seed.RestoreSnapshot(std::move(input));
  auto run = [&](const char* name, auto modify) {
    SlidingWindowSmoother trial(backend_cfg_, rig_cfg_, imu_cfg_);
    trial.RestoreSnapshot(seed.CaptureSnapshot());
    trial.init_bias_ = init_bias_;
    trial.gravity_w_ = gravity_w_;
    trial.recent_imu_ = recent_imu_;
    modify(trial);
    StageTrace steps;
    trial.SolveWindow(nullptr, &steps, false);
    if (trial.window_.back().edge_factor_from_prev.valid &&
        trial.EvaluateLatestEdgeChi2() > edge_chi2_gate_) {
      trial.window_.back().edge_factor_from_prev.valid = false;
      trial.SolveWindow(nullptr, &steps, false);
    }
    const auto& a = trial.window_[trial.window_.size() - 2];
    const auto& b = trial.window_.back();
    trace.trials.push_back(
        {name, a.t_w_b, b.t_w_b, b.velocity_w, a.velocity_w, b.bias, steps.accepted});
  };
  run("control", [](auto&) {});
  // Keep seeds (including triangulation), gates, and the already formed prior
  // fixed. Only remove right-camera residuals in the indicated active views.
  auto remove_right = [](auto& t, bool history, bool latest) {
    for (auto& state : t.window_) {
      if (state.id == t.window_.back().id ? latest : history)
        for (auto& [_, obs] : state.observations)
          obs.has_right = false;
    }
  };
  run("latest_left", [&](auto& t) { remove_right(t, false, true); });
  run("history_left", [&](auto& t) { remove_right(t, true, false); });
  run("left_only", [&](auto& t) { remove_right(t, true, true); });
  if (backend_cfg_.inverse_depth && backend_cfg_.fej)
    run("live_depth", [](auto& t) {
      for (auto& [_, lm] : t.landmarks_)
        lm.rho_fej = lm.rho;
    });
  if (backend_cfg_.inverse_depth && !backend_cfg_.estimate_td &&
      !backend_cfg_.optimize_host_bearing)
    run("free_ray", [](auto& t) { t.backend_cfg_.optimize_host_bearing = true; });
  run("no_velocity_prior", [](auto& t) {
    std::vector<int> columns;
    for (int i = 0; i < static_cast<int>(t.prior_kf_ids_.size()); ++i)
      for (int k = 6; k < 9; ++k)
        columns.push_back(i * kStateDim + k);
    detail::MarginalizeColumns(t.prior_sqrt_info_, t.prior_residual_, columns);
  });
  run("center_prior", [](auto& t) {
    // Cancel just the effective prior residual at the input state. Do not
    // change the prior Jacobian, FEJ charts or information matrix.
    Eigen::VectorXd dx = Eigen::VectorXd::Zero(t.prior_sqrt_info_.cols());
    for (size_t i = 0; i < t.prior_kf_ids_.size(); ++i) {
      const auto kf = std::find_if(t.window_.begin(), t.window_.end(),
                                   [&](const auto& x) { return x.id == t.prior_kf_ids_[i]; });
      if (kf == t.window_.end())
        return;
      dx.segment<kStateDim>(i * kStateDim)
          << kf->t_w_b.translation() - t.prior_lin_poses_[i].translation(),
          (t.prior_lin_poses_[i].so3().inverse() * kf->t_w_b.so3()).log(),
          kf->velocity_w - t.prior_lin_vels_[i], kf->bias.gyro - t.prior_lin_biases_[i].gyro,
          kf->bias.accel - t.prior_lin_biases_[i].accel;
    }
    if (dx.size() == static_cast<int>(t.prior_kf_ids_.size()) * kStateDim + 1)
      dx[dx.size() - 1] = t.td_delta_ - t.prior_td_;
    t.prior_residual_ = -(t.prior_sqrt_info_ * dx);
  });
  run("no_pixels", [](auto& t) { t.window_.back().observations.clear(); });
  if (seed.window_.back().edge_factor_from_prev.valid)
    run("no_edge", [](auto& t) { t.window_.back().edge_factor_from_prev.valid = false; });
  run("quadratic", [](auto& t) {
    t.backend_cfg_.cauchy_scale_px = 0.;
    t.backend_cfg_.huber_delta_px = std::numeric_limits<double>::max();
  });
  if (backend_cfg_.fej)
    run("live", [](auto& t) {
      for (auto& state : t.window_)
        state.frozen.reset();
    });
}
}  // namespace r680_vio
