#include "r680_vio/vio_system.hpp"

#include <algorithm>

namespace r680_vio {

std::unique_ptr<SlidingWindowSmoother> SlidingWindowSmoother::ForkCommitted() const {
  if (!initialized_ || has_pending_commit_)
    return nullptr;
  auto fork = std::make_unique<SlidingWindowSmoother>(backend_cfg_, rig_cfg_, imu_cfg_);
  fork->RestoreSnapshot(CaptureSnapshot());
  fork->initialized_ = true;
  fork->init_bias_ = init_bias_;
  fork->gravity_w_ = gravity_w_;
  fork->recent_imu_ = recent_imu_;
  fork->latest_point_info_min_eig_ = latest_point_info_min_eig_;
  fork->edge_chi2_gate_ = edge_chi2_gate_;
  fork->td_absorb_streak_ = td_absorb_streak_;
  fork->pending_td_absorb_ = pending_td_absorb_;
  return fork;
}

std::vector<VioEstimate> StereoInertialVio::TakeCabinRevisions() {
  std::lock_guard<std::mutex> lock(mutex_);
  return std::exchange(cabin_revisions_, {});
}

void StereoInertialVio::AdvanceCabin(const StereoFrame& frame, const OpticalFlowResult& flow,
                                     std::vector<ImuSample>& samples) {
  // The sensor queue may be ahead of stereo in asynchronous replay.
  // Future measurements cannot license holding a past pose.
  std::optional<WheelSample> wheel;
  const auto it = std::upper_bound(wheel_queue_.begin(), wheel_queue_.end(), frame.timestamp_ns,
                                   [](TimestampNs t, const WheelSample& w) {
                                     return t < w.timestamp_ns;
                                   });
  if (it != wheel_queue_.begin() && frame.timestamp_ns - std::prev(it)->timestamp_ns < 100'000'000)
    wheel = *std::prev(it);
  cabin_->Observe(frame, flow, samples, latest_estimate_, wheel, config_.elevator.require_wheel);
  if (config_.elevator.mode != ElevatorMode::kRelative)
    return;
  const auto& result = cabin_->Result();
  if (!result.candidate && result.event != CabinEvent::kEnter) {
    trial_.reset();
    if (result.active)
      RemoveCabinAcceleration(samples, cabin_->Reference());
    return;
  }
  if (tracking_state_ != TrackingState::kTracking || !latest_estimate_.valid_output) {
    trial_.reset();
    cabin_->Abort();
    return;
  }
  if (!trial_) {
    trial_.emplace(CabinTrial{smoother_->ForkCommitted(), *safety_guard_, {}});
  }
  if (!trial_->window || trial_->history.size() >= 64) {
    trial_.reset();
    cabin_->Abort();
    return;
  }
  // Speculate one corrected step per exposure. Both branches use the exact
  // same frontend observations. No looping, edge-map or local-map writes here.
  auto corrected = samples;
  RemoveCabinAcceleration(corrected, cabin_->Reference());
  auto estimate = trial_->window->Update(flow, corrected, wheel, std::nullopt, true);
  const auto check = trial_->guard.Evaluate(estimate, true);
  if (!check.passed || !estimate.valid_output) {
    cabin_->Abort();
    trial_.reset();
    return;
  }
  // The first confirmed frame is committed by the normal guarded path.
  if (result.event == CabinEvent::kEnter) {
    SafetyGuard transition = *safety_guard_;
    if (!transition.Evaluate(estimate, true).passed) {
      cabin_->Abort();
      trial_.reset();
      return;
    }
    smoother_ = std::move(trial_->window);
    cabin_revisions_ = std::move(trial_->history);
    cabin_commit_ = estimate;
    trial_.reset();
    samples = std::move(corrected);
    // A stationary window can go the whole trip without another keyframe.
    // Keep a verified recovery reference in the revised coordinate system.
    last_valid_kf_left_ = frame.left_gray.clone();
    last_valid_kf_right_ = frame.right_gray.clone();
    last_valid_kf_pose_ = estimate.t_w_b;
    last_valid_kf_ts_ns_ = frame.timestamp_ns;
    last_direct_features_ = frontend_->NeuralStereoFeatures(estimate.frame_id, frame.timestamp_ns);
    last_valid_kf_reloc_ready_ = false;
    last_valid_kf_orb_desc_.release();
    last_valid_kf_orb_pts_w_.clear();
    last_kf_edge_points_3d_.clear();
    last_kf_edge_frame_id_ = 0;
    pending_edge_template_ = false;
    return;
  }
  trial_->window->CommitPendingFrame();
  (void)trial_->window->ConsumeLastGaugeShift();
  estimate.status = check.status;
  estimate.tracking_state = TrackingState::kTracking;
  estimate.segment_id = segment_id_;
  trial_->history.push_back(std::move(estimate));
}
}  // namespace r680_vio
