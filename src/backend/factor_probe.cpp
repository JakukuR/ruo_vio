#include <limits>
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
    trial.SolveWindow(nullptr, &steps);
    if (trial.window_.back().edge_factor_from_prev.valid &&
        trial.EvaluateLatestEdgeChi2() > edge_chi2_gate_) {
      trial.window_.back().edge_factor_from_prev.valid = false;
      trial.SolveWindow(nullptr, &steps);
    }
    const auto& a = trial.window_[trial.window_.size() - 2];
    const auto& b = trial.window_.back();
    trace.trials.push_back(
        {name, a.t_w_b, b.t_w_b, b.velocity_w, a.velocity_w, b.bias, steps.accepted});
  };
  run("control", [](auto&) {});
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
