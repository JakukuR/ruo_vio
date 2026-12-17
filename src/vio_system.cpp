#include "r680_vio/vio_system.hpp"
#include "r680_vio/frontend/hf_direct.hpp"

#include <fmt/format.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <iterator>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <stdexcept>

#include "r680_vio/frontend/hfnet_frontend.hpp"
#include "r680_vio/loop/onnx_backend.hpp"

namespace r680_vio {
namespace {
std::shared_ptr<INeuralFeatureBackend> MakeBackend(const VioConfig& config) {
  const auto& loop = config.loop_closure;
  const bool need_neural = config.frontend.mode == FrontendMode::kHfDirect ||
                           (config.frontend.mode == FrontendMode::kHfNet) ||
                           (config.frontend.mode == FrontendMode::kHybrid) ||
                           config.frontend.enable_hybrid_frontend || loop.enabled;
  if (!need_neural || loop.onnx_model_path.empty())
    return nullptr;
  OnnxBackendConfig onnx;
  onnx.model_path = loop.onnx_model_path;
  onnx.input_width = loop.neural_input_width;
  onnx.input_height = loop.neural_input_height;
  const int auto_threads = (config.frontend.mode == FrontendMode::kHfNet) ? 4 : 2;
  onnx.intra_op_threads =
      (config.frontend.hfnet_intra_threads > 0) ? config.frontend.hfnet_intra_threads : auto_threads;
  auto backend = LoadHfNetBackend(onnx);
  if (backend && loop.enabled && !backend->HasGlobalHead())
    throw std::runtime_error("Loop closure needs HF-Net with a global descriptor head");
  if (!backend && config.frontend.mode != FrontendMode::kHfDirect &&
      config.frontend.mode != FrontendMode::kHfNet)
    fmt::print(stderr, "Cannot run HF-Net model '{}'; using CLAHE+ORB.\n", onnx.model_path);
  return backend;
}

std::unique_ptr<IFeatureFrontend> MakeFrontend(const VioConfig& config) {
  auto backend = MakeBackend(config);
  if (config.frontend.mode == FrontendMode::kHfDirect)
    return MakeHfDirect(config, std::move(backend));
  if (config.frontend.mode == FrontendMode::kHfNet) {
    if (!backend) {
      throw std::runtime_error(
          "frontend.mode=hfnet requires a valid HF-Net ONNX model (loop_closure.onnx_model_path)");
    }
    return std::make_unique<HfNetPrimaryFrontend>(
        config.frontend, config.rig, std::move(backend), config.guard.min_visual_features);
  }
  return std::make_unique<PyramidalOpticalFlow>(
      config.frontend, config.rig, std::move(backend), config.guard.min_visual_features);
}

// A textured moving object can supply nearly all stereo matches. Check
// independent image regions before trusting a quiet-IMU translation. Only
// textured patches with a well-conditioned, near-zero direct shift vote.
// This can veto a velocity seed but cannot establish rest on its own.
bool HasStaticBackground(const cv::Mat& ref, const cv::Mat& image) {
  if (ref.empty() || ref.size() != image.size() || ref.type() != CV_8UC1 ||
      image.type() != CV_8UC1)
    return false;
  unsigned sectors = 0;
  int votes = 0;
  for (int row = 0; row < 8; ++row) {
    for (int col = 0; col < 12; ++col) {
      const int x = (2 * col + 1) * image.cols / 24;
      const int y = (2 * row + 1) * image.rows / 16;
      if (x < 7 || x + 7 >= image.cols || y < 7 || y + 7 >= image.rows)
        continue;
      // Center the gradients and brightness difference to allow a DC offset.
      Vec3d sum = Vec3d::Zero();
      Mat3d cov = Mat3d::Zero();
      for (int j = y - 6; j < y + 6; ++j) {
        const auto* a = ref.ptr<uchar>(j);
        const auto* b = image.ptr<uchar>(j);
        for (int i = x - 6; i < x + 6; ++i) {
          const Vec3d v(.5 * (a[i + 1] - a[i - 1]),
                        .5 * (ref.ptr<uchar>(j + 1)[i] - ref.ptr<uchar>(j - 1)[i]), b[i] - a[i]);
          sum += v;
          cov.noalias() += v * v.transpose();
        }
      }
      cov = cov / 144. - (sum * sum.transpose()) / (144. * 144.);
      const Eigen::Matrix2d h = cov.topLeftCorner<2, 2>();
      // At least 6 gray levels/pixel RMS in both directions and under
      // 5 gray levels RMS change. Reject aperture edges and flat masks.
      if (h.trace() <= 72. || (h - 36. * Eigen::Matrix2d::Identity()).determinant() <= 0. ||
          cov(2, 2) > 25. || (h.inverse() * cov.topRightCorner<2, 1>()).norm() > .1)
        continue;
      sectors |= 1u << (3 * (row * 3 / 8) + col / 4);
      if (++votes >= 8 && std::popcount(sectors) >= 3)
        return true;
    }
  }
  return false;
}

void CopyFlowTelemetry(const OpticalFlowResult& flow, VioEstimate* est) {
  est->temporal_candidates = flow.num_temporal_candidates;
  est->temporal_inliers = flow.num_temporal_inliers;
  est->mean_refine_shift_px = flow.mean_refine_shift_px;
  est->mean_stereo_epipolar_err_px = flow.mean_stereo_epipolar_err_px;
  est->mean_stereo_disparity_px = flow.mean_stereo_disparity_px;
  est->stereo_reject_klt = flow.stereo_reject_klt;
  est->stereo_reject_fb = flow.stereo_reject_fb;
  est->stereo_reject_epi = flow.stereo_reject_epi;
  est->stereo_reject_zncc = flow.stereo_reject_zncc;
  est->stereo_reject_cycle = flow.stereo_reject_cycle;
  est->host_anchor_rejected = flow.host_anchor_rejected;
  est->exposure_comp_used = flow.exposure_comp_used;
  est->inference_ms = flow.inference_time_ms;
  est->hybrid_triggered = flow.hybrid_triggered;
  est->sync_emergency_triggered = flow.sync_emergency_triggered;
  est->async_aligned_count = flow.async_aligned_count;
  est->async_dropped_stale_count = flow.async_dropped_stale_count;
  est->unrefined_fallback_count = flow.unrefined_fallback_count;
  est->hybrid_trigger_reason = flow.hybrid_trigger_reason;
  if (!flow.features.empty()) {
    double age_sum = 0.0;
    for (const auto& f : flow.features) {
      age_sum += static_cast<double>(f.age);
    }
    est->mean_track_age = age_sum / static_cast<double>(flow.features.size());
  }
}
}  // namespace

StereoInertialVio::StereoInertialVio(const VioConfig& config)
    : config_(config),
      imu_conditioner_(config.imu),
      cam_left_(CameraModel::Create(config.rig.left)),
      cam_right_(CameraModel::Create(config.rig.right)),
      frontend_(MakeFrontend(config)),
      edge_aligner_(std::make_unique<DirectEdgeAligner>(config.edge_aligner, config.rig.left)),
      initializer_(std::make_unique<VioInitializer>(config.backend)),
      smoother_(std::make_unique<SlidingWindowSmoother>(config.backend, config.rig, config.imu)),
      safety_guard_(std::make_unique<SafetyGuard>(config.guard)),
      runtime_cam_imu_time_offset_s_(config.rig.cam_imu_time_offset_s) {
  smoother_->SetEdgeChi2Gate(config.edge_aligner.chi2_gate);
  if (config.elevator.mode != ElevatorMode::kOff) {
    if (!config.backend.use_imu || config.frontend.mode != FrontendMode::kHfDirect)
      throw std::invalid_argument("elevator detection requires HF-Direct and IMU");
    if (config.elevator.mode == ElevatorMode::kRelative &&
        (config.loop_closure.enabled || config.backend.enable_local_map_reproj ||
         config.backend.estimate_td))
      throw std::invalid_argument("relative cabin trial requires loop, local map and online td off");
    cabin_ = std::make_unique<CabinMonitor>(config_.rig, *cam_left_, *cam_right_);
  }
  if (config_.loop_closure.enabled) {
    // F2: If HF-Net failed to load and no ORB DBoW vocabulary is configured, disable loop closure
    // explicitly with a WARN log instead of querying unindexed fallback descriptors.
    if (!frontend_->HasNeuralBackend() && config_.loop_closure.orb_vocab_path.empty()) {
      fmt::print(stderr,
                 "[WARN] Loop closure disabled: HF-Net model unavailable and no ORB DBoW "
                 "vocabulary configured.\n");
    } else {
      LocalFeatureConfig lf_cfg;
      lf_cfg.max_keypoints = 360;
      loop_extractor_ = std::make_unique<CpuOrbFeatureExtractor>(lf_cfg);

      HfNetPostProcConfig hf_cfg;
      hf_cfg.max_database_frames = config_.loop_closure.max_database_frames;
      hf_cfg.min_frame_gap = config_.loop_closure.min_frame_gap;
      hf_cfg.min_global_similarity = config_.loop_closure.min_global_similarity;
      hf_cfg.min_local_matches = config_.loop_closure.min_local_matches;
      hf_cfg.ratio_test_thresh = 0.78F;

      LoopGeometryConfig geom_cfg;
      geom_cfg.min_pnp_inliers = config_.loop_closure.min_pnp_inliers;
      geom_cfg.max_gravity_tilt_diff_rad = config_.loop_closure.max_gravity_tilt_diff_rad;
      geom_cfg.require_temporal_consistency = true;

      PoseGraphConfig pg_cfg;
      loop_manager_ = std::make_unique<AsyncLoopClosureManager>(
          hf_cfg, geom_cfg, pg_cfg, config_.rig.left, config_.rig.t_b_c0);
    }
  }
}

void StereoInertialVio::Reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (loop_manager_)
    loop_manager_->Reset();
  std::lock_guard<std::mutex> imu_lock(imu_mutex_);
  if (cabin_)
    cabin_->Reset();
  trial_.reset();
  cabin_commit_.reset();
  cabin_revisions_.clear();
  anchor_cabin_reference_.reset();
  initializer_last_imu_ns_.reset();
  cruise_velocity_b_.reset();
  startup_check_until_ns_ = 0;
  frontend_->Reset();
  initializer_->Reset();
  startup_reference_.release();
  smoother_->Reset();
  safety_guard_->Reset();
  imu_queue_.clear();
  imu_conditioner_.Reset();
  propagation_cache_.reset();
  ++anchor_revision_;
  wheel_queue_.clear();
  last_stereo_ns_ = 0;
  last_direct_features_ = {};
  last_valid_kf_left_.release();
  last_valid_kf_right_.release();
  last_valid_kf_reloc_ready_ = false;
  last_valid_kf_ts_ns_ = 0;
  last_valid_kf_orb_desc_.release();
  last_valid_kf_orb_pts_w_.clear();
  last_loop_query_ns_ = 0;
  last_mean_intensity_ = -1.0;
  last_kf_edge_frame_id_ = 0;
  pending_edge_template_ = false;
  edge_exclusions_.clear();
  last_kf_edge_points_3d_.clear();
  local_map_.clear();
  local_map_order_.clear();
  local_map_query_tick_ = 0;
  kf_timestamps_.clear();
  latest_estimate_ = VioEstimate{};
  tracking_state_ = TrackingState::kInit;
  segment_id_ = 0;
  degraded_start_ns_ = 0;
  reloc_start_ns_ = 0;
  degraded_frames_ = 0;
  consecutive_valid_in_degraded_ = 0;
  valid_keyframe_count_ = 0;
  netvlad_keyframe_count_ = 0;
  recovery_count_ = 0;
  reloc_entry_count_ = 0;
  reloc_success_count_ = 0;
  inertial_restart_count_ = 0;
  restart_reference_ = {};
  outage_imu_continuous_ = false;
  total_recovery_time_s_ = 0.0;
  runtime_cam_imu_time_offset_s_ = config_.rig.cam_imu_time_offset_s;
}

ImuConditioningStats StereoInertialVio::ImuStats() const {
  std::lock_guard<std::mutex> lock(imu_mutex_);
  return imu_conditioner_.Stats();
}

size_t StereoInertialVio::MotionRejections() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return frontend_->MotionRejections();
}

void StereoInertialVio::PushImu(const ImuSample& sample) {
  if (!sample.gyro_radps.allFinite() || !sample.accel_mps2.allFinite())
    return;
  std::lock_guard<std::mutex> imu_lock(imu_mutex_);
  const auto stamp = sample.timestamp_ns -
      static_cast<TimestampNs>(std::llround(runtime_cam_imu_time_offset_s_ * kSecToNs));
  if (!imu_queue_.empty() && stamp <= imu_queue_.back().timestamp_ns) {
    return;
  }
  // Estimate sample intervals in the IMU clock even when online time
  // calibration changes the offset of every queued sample.
  ImuSample aligned = imu_conditioner_.Process(sample);
  aligned.timestamp_ns = stamp;
  imu_queue_.push_back(aligned);
  while (imu_queue_.size() > 4000) {
    imu_queue_.pop_front();
  }
}

void StereoInertialVio::PublishEstimate(const VioEstimate& estimate, double absorbed_td_s) {
  // Re-stamp queued IMU and publish its matching anchor in one transaction.
  std::lock_guard<std::mutex> lock(imu_mutex_);
  if (std::abs(absorbed_td_s) > 1e-9) {
    const auto old_ns = std::llround(runtime_cam_imu_time_offset_s_ * kSecToNs);
    runtime_cam_imu_time_offset_s_ += absorbed_td_s;
    const auto shift_ns = std::llround(runtime_cam_imu_time_offset_s_ * kSecToNs) - old_ns;
    for (auto& sample : imu_queue_)
      sample.timestamp_ns -= shift_ns;
  }
  anchor_cabin_reference_.reset();
  if (config_.elevator.mode == ElevatorMode::kRelative && cabin_->Result().active)
    anchor_cabin_reference_ = cabin_->Reference();
  latest_estimate_ = estimate;
  ++anchor_revision_;
  propagation_cache_.reset();
}

std::optional<OdometryPrediction> StereoInertialVio::PredictOdometry(TimestampNs target) const {
  return PredictAt(target);
}

std::optional<OdometryPrediction> StereoInertialVio::PredictLatestOdometry() const {
  return PredictAt(std::nullopt);
}

std::optional<OdometryPrediction> StereoInertialVio::PredictAt(
    std::optional<TimestampNs> requested) const {
  // Integrate without holding either mutex. Bound work under rapid updates.
  for (int attempt = 0; attempt < 2; ++attempt) {
    uint64_t revision;
    OdometryPrediction state;
    ImuBias bias;
    TimestampNs anchor_ns, target;
    std::vector<ImuSample> samples;
    {
      std::lock_guard<std::mutex> lock(imu_mutex_);
      const auto& anchor = latest_estimate_;
      if (!config_.backend.use_imu || !anchor.valid_output || imu_queue_.empty())
        return std::nullopt;
      target = requested.value_or(imu_queue_.back().timestamp_ns);
      revision = anchor_revision_;
      anchor_ns = anchor.timestamp_ns;
      if (target < anchor_ns || target - anchor_ns > 1'500'000'000LL)
        return std::nullopt;
      state = {anchor_ns,         anchor.t_w_b,         anchor.t_map_odom,
               anchor.velocity_w, anchor.loop_closures, anchor_ns};
      bias = anchor.bias;
      if (!requested && propagation_cache_ && propagation_cache_->timestamp_ns <= target)
        state = *propagation_cache_;
      if (target == state.timestamp_ns)
        return state;
      const auto first = std::upper_bound(
          imu_queue_.begin(), imu_queue_.end(), state.timestamp_ns,
          [](TimestampNs t, const ImuSample& sample) { return t < sample.timestamp_ns; });
      const auto last = std::lower_bound(
          first, imu_queue_.end(), target,
          [](const ImuSample& sample, TimestampNs t) { return sample.timestamp_ns < t; });
      if (first == imu_queue_.begin() || last == imu_queue_.end())
        return std::nullopt;
      samples.assign(std::prev(first), std::next(last));
      if (anchor_cabin_reference_) {
        if (target - anchor_ns > 150'000'000LL)
          return std::nullopt;
        RemoveCabinAcceleration(samples, *anchor_cabin_reference_);
      }
    }
    ImuPreintegrator preint(config_.imu, bias);
    // Bound gaps in the underlying raw stream, even for an interpolated target.
    const double max_gap = std::clamp(4.0 / std::max(1., config_.imu.nominal_rate_hz), .01, .1);
    for (size_t i = 1; i < samples.size(); ++i) {
      const auto& a = samples[i - 1];
      const auto& b = samples[i];
      if (NsToSec(b.timestamp_ns - a.timestamp_ns) > max_gap)
        return std::nullopt;
      const auto start = std::max(state.timestamp_ns, a.timestamp_ns);
      const auto stop = std::min(target, b.timestamp_ns);
      const double span = static_cast<double>(b.timestamp_ns - a.timestamp_ns);
      const double f = (start - a.timestamp_ns) / span, g = (stop - a.timestamp_ns) / span;
      const Vec3d dw = b.gyro_radps - a.gyro_radps, da = b.accel_mps2 - a.accel_mps2;
      preint.Integrate(a.gyro_radps + f * dw, a.accel_mps2 + f * da, a.gyro_radps + g * dw,
                       a.accel_mps2 + g * da, NsToSec(stop - start), b.noise);
    }
    OdometryPrediction output = state;
    output.timestamp_ns = target;
    preint.PredictState(state.t_w_b, state.velocity_w, bias, Vec3d(0, 0, -kGravityMagnitude),
                        &output.t_w_b, &output.velocity_w);
    std::lock_guard<std::mutex> lock(imu_mutex_);
    if (revision != anchor_revision_)
      continue;
    if (!requested && (!propagation_cache_ || propagation_cache_->timestamp_ns < target))
      propagation_cache_ = output;
    return output;
  }
  return std::nullopt;
}

CabinEstimate StereoInertialVio::LatestCabin() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return cabin_ ? cabin_->Result() : CabinEstimate{};
}

void StereoInertialVio::PushWheel(const WheelSample& sample) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!wheel_queue_.empty() && sample.timestamp_ns <= wheel_queue_.back().timestamp_ns) {
    return;
  }
  wheel_queue_.push_back(sample);
  while (wheel_queue_.size() > 500) {
    wheel_queue_.pop_front();
  }
}

std::vector<ImuSample> StereoInertialVio::ExtractImuInterval(TimestampNs t_start_ns,
                                                             TimestampNs t_end_ns) {
  std::lock_guard<std::mutex> imu_lock(imu_mutex_);
  const double limit = std::clamp(4. / std::max(1., config_.imu.nominal_rate_hz), .01, .1);
  auto out = ImuPreintegrator::Slice(imu_queue_, t_start_ns, t_end_ns,
                                     config_.imu.interpolate_boundaries ? limit : 0.);
  while (imu_queue_.size() > 10 && imu_queue_.front().timestamp_ns < t_start_ns - 50'000'000) {
    imu_queue_.pop_front();
  }
  return out;
}

std::optional<WheelSample> StereoInertialVio::FindNearestWheel(TimestampNs timestamp_ns) const {
  if (wheel_queue_.empty()) {
    return std::nullopt;
  }
  const WheelSample* best = nullptr;
  TimestampNs best_diff = 50'000'000;  // 50 ms tolerance
  for (const auto& w : wheel_queue_) {
    const TimestampNs diff = std::abs(w.timestamp_ns - timestamp_ns);
    if (diff < best_diff) {
      best_diff = diff;
      best = &w;
    }
  }
  if (best == nullptr) {
    return std::nullopt;
  }
  return *best;
}

std::optional<SE3d> StereoInertialVio::TryRelocalizeFromLastKeyframe(const cv::Mat& left_gray,
                                                                     const SE3d& imu_pred_pose,
                                                                     TimestampNs now_ts_ns) {
  if (left_gray.empty() || last_valid_kf_left_.empty() || last_valid_kf_right_.empty()) {
    return std::nullopt;
  }
  auto orb = cv::ORB::create(500, 1.2f, 4, 15, 0, 2, cv::ORB::HARRIS_SCORE, 15, 10);
  if (!last_valid_kf_reloc_ready_) {
    last_valid_kf_orb_desc_.release();
    last_valid_kf_orb_pts_w_.clear();
    std::vector<cv::KeyPoint> kps_l, kps_r;
    cv::Mat desc_l, desc_r;
    orb->detectAndCompute(last_valid_kf_left_, cv::noArray(), kps_l, desc_l);
    orb->detectAndCompute(last_valid_kf_right_, cv::noArray(), kps_r, desc_r);
    if (kps_l.size() < 15 || kps_r.size() < 15 || desc_l.empty() || desc_r.empty()) {
      last_valid_kf_reloc_ready_ = true;
      return std::nullopt;
    }
    cv::BFMatcher stereo_matcher(cv::NORM_HAMMING);
    std::vector<std::vector<cv::DMatch>> stereo_knn;
    stereo_matcher.knnMatch(desc_l, desc_r, stereo_knn, 2);
    const SE3d t_c0_c1 = config_.rig.t_b_c0.inverse() * config_.rig.t_b_c1;
    const SE3d t_w_c0 = last_valid_kf_pose_ * config_.rig.t_b_c0;
    const Mat3d r_01 = t_c0_c1.so3().matrix();
    const Vec3d t_01 = t_c0_c1.translation();
    std::vector<int> good_rows;
    good_rows.reserve(stereo_knn.size());
    for (const auto& m : stereo_knn) {
      if (m.size() < 2 || m[0].distance >= 0.85f * m[1].distance || m[0].distance > 64.0f) {
        continue;
      }
      const int idx_l = m[0].queryIdx;
      const int idx_r = m[0].trainIdx;
      const Vec2d uvl(kps_l[static_cast<size_t>(idx_l)].pt.x,
                      kps_l[static_cast<size_t>(idx_l)].pt.y);
      const Vec2d uvr(kps_r[static_cast<size_t>(idx_r)].pt.x,
                      kps_r[static_cast<size_t>(idx_r)].pt.y);
      Vec3d b0, b1;
      if (!cam_left_->Unproject(uvl, &b0) || !cam_right_->Unproject(uvr, &b1)) {
        continue;
      }
      // Midpoint stereo triangulation in cam0 frame.
      const Vec3d d0 = b0.normalized();
      const Vec3d d1 = (r_01 * b1).normalized();
      const double a01 = -d0.dot(d1);
      const double det = 1.0 - a01 * a01;
      if (det < 1e-6) {
        continue;
      }
      const double rhs0 = d0.dot(t_01);
      const double rhs1 = -d1.dot(t_01);
      const double s0 = (rhs0 - a01 * rhs1) / det;
      const double s1 = (-a01 * rhs0 + rhs1) / det;
      if (s0 < 0.15 || s0 > 60.0 || s1 < 0.15 || s1 > 60.0) {
        continue;
      }
      const Vec3d p_c0 = 0.5 * (s0 * d0 + (t_01 + s1 * d1));
      Vec2d reproj_r;
      if (!cam_right_->Project(t_c0_c1.inverse() * p_c0, &reproj_r) ||
          (reproj_r - uvr).norm() > 4.0) {
        continue;
      }
      last_valid_kf_orb_pts_w_.push_back(t_w_c0 * p_c0);
      good_rows.push_back(idx_l);
    }
    if (!good_rows.empty()) {
      last_valid_kf_orb_desc_.create(static_cast<int>(good_rows.size()), desc_l.cols,
                                     desc_l.type());
      for (size_t i = 0; i < good_rows.size(); ++i) {
        desc_l.row(good_rows[i]).copyTo(last_valid_kf_orb_desc_.row(static_cast<int>(i)));
      }
    }
    last_valid_kf_reloc_ready_ = true;
  }

  if (last_valid_kf_orb_pts_w_.size() < 15 || last_valid_kf_orb_desc_.empty()) {
    return std::nullopt;
  }
  std::vector<cv::KeyPoint> q_kps;
  cv::Mat q_desc;
  orb->detectAndCompute(left_gray, cv::noArray(), q_kps, q_desc);
  if (q_kps.size() < 15 || q_desc.empty()) {
    return std::nullopt;
  }
  cv::BFMatcher matcher(cv::NORM_HAMMING);
  std::vector<std::vector<cv::DMatch>> knn;
  matcher.knnMatch(q_desc, last_valid_kf_orb_desc_, knn, 2);

  std::vector<cv::Point3f> pts_3d;
  std::vector<cv::Point2f> pts_norm;
  std::vector<Vec2d> pts_uv;
  pts_3d.reserve(knn.size());
  pts_norm.reserve(knn.size());
  pts_uv.reserve(knn.size());
  for (const auto& m : knn) {
    if (m.size() < 2 || m[0].distance >= 0.80f * m[1].distance || m[0].distance > 64.0f) {
      continue;
    }
    const Vec2d uv(q_kps[static_cast<size_t>(m[0].queryIdx)].pt.x,
                   q_kps[static_cast<size_t>(m[0].queryIdx)].pt.y);
    Vec3d b;
    if (!cam_left_->Unproject(uv, &b) || b.z() < 0.15) {
      continue;
    }
    const Vec3d& pw = last_valid_kf_orb_pts_w_[static_cast<size_t>(m[0].trainIdx)];
    pts_3d.emplace_back(static_cast<float>(pw.x()), static_cast<float>(pw.y()),
                        static_cast<float>(pw.z()));
    pts_norm.emplace_back(static_cast<float>(b.x() / b.z()), static_cast<float>(b.y() / b.z()));
    pts_uv.push_back(uv);
  }
  if (pts_3d.size() < 20) {
    return std::nullopt;
  }
  const cv::Mat k_eye = cv::Mat::eye(3, 3, CV_64F);
  const cv::Mat zero_dist = cv::Mat::zeros(4, 1, CV_64F);
  const double approx_f = std::max(100.0, 0.5 * (config_.rig.left.fx + config_.rig.left.fy));
  cv::Mat rvec, tvec, inliers;
  if (!cv::solvePnPRansac(pts_3d, pts_norm, k_eye, zero_dist, rvec, tvec, false, 150,
                          static_cast<float>(4.0 / approx_f), 0.99, inliers, cv::SOLVEPNP_EPNP) ||
      inliers.rows < 20) {
    return std::nullopt;
  }
  const double inlier_ratio =
      static_cast<double>(inliers.rows) / static_cast<double>(pts_3d.size());
  if (inlier_ratio < 0.35) {
    return std::nullopt;
  }
  cv::Mat r_cv;
  cv::Rodrigues(rvec, r_cv);
  Mat3d r_cw;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      r_cw(r, c) = r_cv.at<double>(r, c);
    }
  }
  const Vec3d t_cw(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
  const SE3d t_c0_w(SO3d::fitToSO3(r_cw), t_cw);
  const SE3d t_w_b = t_c0_w.inverse() * config_.rig.t_b_c0.inverse();
  const SE3d t_w_c0 = t_w_b * config_.rig.t_b_c0;
  std::vector<double> errs;
  errs.reserve(static_cast<size_t>(inliers.rows));
  for (int k = 0; k < inliers.rows; ++k) {
    const int idx = inliers.at<int>(k, 0);
    Vec2d proj;
    if (cam_left_->Project(t_w_c0.inverse() * Vec3d(pts_3d[static_cast<size_t>(idx)].x,
                                                    pts_3d[static_cast<size_t>(idx)].y,
                                                    pts_3d[static_cast<size_t>(idx)].z),
                           &proj)) {
      errs.push_back((proj - pts_uv[static_cast<size_t>(idx)]).norm());
    }
  }
  if (errs.size() < 16) {
    return std::nullopt;
  }
  std::nth_element(errs.begin(), errs.begin() + static_cast<std::ptrdiff_t>(errs.size() / 2),
                   errs.end());
  if (errs[errs.size() / 2] > 4.0) {
    return std::nullopt;
  }
  // Anti-false-positive checks against IMU-propagated pose: gravity direction + bounded drift.
  if (config_.backend.use_imu) {
    const Vec3d g_reloc = t_w_b.so3().inverse() * Vec3d::UnitZ();
    const Vec3d g_imu = imu_pred_pose.so3().inverse() * Vec3d::UnitZ();
    const double tilt_diff_rad = std::acos(std::clamp(g_reloc.dot(g_imu), -1.0, 1.0));
    if (tilt_diff_rad > 0.15) {
      return std::nullopt;
    }
    const double dt_lost = (last_valid_kf_ts_ns_ > 0 && now_ts_ns > last_valid_kf_ts_ns_)
                               ? NsToSec(now_ts_ns - last_valid_kf_ts_ns_)
                               : 1.0;
    const double max_pos_diff_m = 1.5 + 1.5 * std::max(0.0, dt_lost);
    if ((t_w_b.translation() - imu_pred_pose.translation()).norm() > max_pos_diff_m) {
      return std::nullopt;
    }
  }
  return t_w_b;
}

VioEstimate StereoInertialVio::PushStereo(const StereoFrame& input_frame, StageTrace* trace) {
  if (trace)
    trace->Clear();
  std::lock_guard<std::mutex> lock(mutex_);

  // Align hardware timestamp to exposure midpoint when per-frame exposure duration is supplied
  // and camera timestamps are stamped at start/end of exposure (e.g. SOE fraction = 0.0).
  StereoFrame frame = input_frame;
  const double exp_frac_delta = 0.5 - config_.rig.left.exposure_timestamp_fraction;
  if (frame.exposure_time_s > 0.0 && std::abs(exp_frac_delta) > 1e-6) {
    frame.timestamp_ns +=
        static_cast<TimestampNs>(std::llround(exp_frac_delta * frame.exposure_time_s * kSecToNs));
  }

  if (last_stereo_ns_ > 0 && frame.timestamp_ns <= last_stereo_ns_) {
    VioEstimate invalid;
    invalid.timestamp_ns = frame.timestamp_ns;
    invalid.valid_output = false;
    return invalid;
  }

  // F5: Pre-extract IMU interval for gyro-compensated frontend prediction both before and after
  // initialization (using gyro_bias = 0 prior to init, estimated bias after init).
  std::vector<ImuSample> imu_interval;
  SO3d r_c_curr_prev;
  Vec3d inertial_displacement = Vec3d::Zero();
  bool motion_prior_valid = false;
  std::optional<Vec3d> endpoint_gyro_delta_c0;
  if (last_stereo_ns_ > 0) {
    imu_interval = ExtractImuInterval(last_stereo_ns_, frame.timestamp_ns);
    if (config_.backend.use_imu && !imu_interval.empty()) {
      const Vec3d gyro_bias =
          smoother_->IsInitialized() ? latest_estimate_.bias.gyro : Vec3d::Zero();
      SO3d r_b_prev_curr;
      TimestampNs tc = last_stereo_ns_;
      Vec3d prev_g = imu_interval.front().gyro_radps - gyro_bias;
      Vec3d prev_a = imu_interval.front().accel_mps2 - latest_estimate_.bias.accel;
      const SO3d r_bw = latest_estimate_.t_w_b.so3().inverse();
      Vec3d velocity = r_bw * latest_estimate_.velocity_w;
      const Vec3d gravity = r_bw * Vec3d(0, 0, -kGravityMagnitude);
      const double limit = std::clamp(4. / std::max(1., config_.imu.nominal_rate_hz), .01, .1);
      motion_prior_valid = latest_estimate_.valid_output &&
                           latest_estimate_.timestamp_ns == last_stereo_ns_ &&
                           NsToSec(frame.timestamp_ns - tc) <= .25;
      // Midpoint propagation in the previous body frame. An inertial outage
      // disqualifies the translation prior from deciding which points move.
      auto advance = [&](TimestampNs stamp, const Vec3d& gyro, const Vec3d& accel) {
        const double dt = NsToSec(stamp - tc);
        if (dt > limit)
          motion_prior_valid = false;
        if (dt > 0.) {
          const SO3d next = r_b_prev_curr * SO3d::exp(.5 * (prev_g + gyro) * dt);
          if (motion_prior_valid && config_.frontend.motion_consistency) {
            const Vec3d a = .5 * (r_b_prev_curr * prev_a + next * accel) + gravity;
            inertial_displacement += (velocity + .5 * a * dt) * dt;
            velocity += a * dt;
          }
          r_b_prev_curr = next;
          tc = stamp;
        }
        prev_g = gyro;
        prev_a = accel;
      };
      for (const auto& sample : imu_interval)
        advance(sample.timestamp_ns, sample.gyro_radps - gyro_bias,
                sample.accel_mps2 - latest_estimate_.bias.accel);
      if (tc < frame.timestamp_ns)
        advance(frame.timestamp_ns, prev_g, prev_a);
      // R_{c_curr, c_prev} = R_{bc}^T * R_{b_prev, b_curr}^T * R_{bc}
      const SO3d& r_bc = config_.rig.t_b_c0.so3();
      r_c_curr_prev = r_bc.inverse() * r_b_prev_curr.inverse() * r_bc;
      if (smoother_->IsInitialized() && config_.backend.estimate_td &&
          frame.timestamp_ns > last_stereo_ns_) {
        // KLT displacement measures the interval mean. Shift its rotational
        // component to the exposure endpoint using the high-rate gyroscope.
        const SO3d& rotation = r_b_prev_curr;
        const double dt = NsToSec(frame.timestamp_ns - last_stereo_ns_);
        endpoint_gyro_delta_c0 = r_bc.inverse() * (prev_g - rotation.log() / dt);
      }
    }
  }

  if (config_.frontend.mode == FrontendMode::kHfDirect) {
    std::optional<Vec3d> prediction, integrated;
    if (motion_prior_valid) {
      const double dt = NsToSec(frame.timestamp_ns - last_stereo_ns_);
      const auto& bc = config_.rig.t_b_c0;
      const auto& wb = latest_estimate_.t_w_b;
      // Use the smooth velocity prior for local search, and a separately
      // integrated estimate to test motion consistency. Both include the lever arm.
      auto camera_shift = [&](const Vec3d& displacement) -> Vec3d {
        return r_c_curr_prev * (bc.so3().inverse() * (bc.translation() - displacement)) -
               bc.so3().inverse() * bc.translation();
      };
      prediction = camera_shift(wb.so3().inverse() * latest_estimate_.velocity_w * dt);
      if (config_.frontend.motion_consistency)
        integrated = camera_shift(inertial_displacement);
    }
    frontend_->SetTranslationPrediction(prediction, integrated);
  }
  const OpticalFlowResult flow = frontend_->ProcessFrame(
      frame, r_c_curr_prev, nullptr, endpoint_gyro_delta_c0 ? &*endpoint_gyro_delta_c0 : nullptr);
  if (cabin_)
    AdvanceCabin(frame, flow, imu_interval);
  const double mean_intensity = frame.left_gray.empty() ? 0.0 : cv::mean(frame.left_gray)[0];
  const SE3d t_c1_c0 = config_.rig.t_b_c1.inverse() * config_.rig.t_b_c0;
  // Direct tracking reuses local descriptors between refreshes. Submit only
  // odometry on frames without a fresh global descriptor.
  auto process_keyframe_features = [&](const VioEstimate& estimate) {
    ++valid_keyframe_count_;
    if (config_.frontend.mode == FrontendMode::kHfDirect)
      last_direct_features_ = frontend_->NeuralStereoFeatures(estimate.frame_id, estimate.timestamp_ns);
    if (!frame.left_gray.empty() && !frame.right_gray.empty()) {
      last_valid_kf_left_ = frame.left_gray.clone();
      last_valid_kf_right_ = frame.right_gray.clone();
      last_valid_kf_pose_ = estimate.t_w_b;
      last_valid_kf_ts_ns_ = estimate.timestamp_ns;
      last_valid_kf_reloc_ready_ = false;
    }
    if (!loop_manager_) {
      return;
    }
    LoopKeyframeFeatures neural_feats;
    bool has_neural = false;
    if (frontend_->HasNeuralBackend()) {
      neural_feats = config_.frontend.mode == FrontendMode::kHfDirect
                         ? last_direct_features_
                         : frontend_->NeuralStereoFeatures(estimate.frame_id, estimate.timestamp_ns);
      if (neural_feats.global_descriptor.size() > 0) {
        ++netvlad_keyframe_count_;
        has_neural = true;
      }
    }
    kf_timestamps_[estimate.frame_id] = estimate.timestamp_ns;
    const bool due_for_visual_query =
        last_loop_query_ns_ == 0 ||
        NsToSec(estimate.timestamp_ns - last_loop_query_ns_) >=
            config_.loop_closure.min_query_interval_s;
    if (due_for_visual_query && has_neural) {
      loop_manager_->SubmitKeyframeFeatures(estimate.frame_id, estimate.t_w_b,
                                            std::move(neural_feats), segment_id_);
      last_loop_query_ns_ = estimate.timestamp_ns;
    } else if (due_for_visual_query && !frontend_->HasNeuralBackend() && loop_extractor_) {
      auto orb_feats = loop_extractor_->ExtractWithStereo(
          estimate.frame_id, estimate.timestamp_ns, frame.left_gray, frame.right_gray, *cam_left_,
          *cam_right_, t_c1_c0);
      loop_manager_->SubmitKeyframeFeatures(estimate.frame_id, estimate.t_w_b,
                                            std::move(orb_feats), segment_id_);
      last_loop_query_ns_ = estimate.timestamp_ns;
    } else {
      loop_manager_->SubmitOdometryOnly(estimate.frame_id, estimate.t_w_b, segment_id_);
    }
  };

  if (!smoother_->IsInitialized()) {
    tracking_state_ = TrackingState::kInit;
    {
      std::lock_guard<std::mutex> imu_lock(imu_mutex_);
      for (const auto& sample : imu_queue_) {
        if (sample.timestamp_ns > frame.timestamp_ns)
          break;
        if (!initializer_last_imu_ns_ || sample.timestamp_ns > *initializer_last_imu_ns_) {
          initializer_->AddImuSample(sample);
          initializer_last_imu_ns_ = sample.timestamp_ns;
        }
      }
    }
    initializer_->AddStereoObservation(flow, imu_interval);
    InitResult init;
    if (config_.frontend.mode == FrontendMode::kHfDirect && flow.num_stereo_matches >= 15)
      init = initializer_->TryConstantVelocityInitialize(config_.rig, config_.imu);
    if (config_.frontend.mode == FrontendMode::kHfDirect && startup_reference_.empty())
      startup_reference_ = frame.left_gray.clone();
    const bool conflict = init.initialized && HasStaticBackground(startup_reference_, frame.left_gray);
    if (conflict)
      init = {};
    const bool quiet_translation = init.initialized;
    if (!init.initialized)
      init = initializer_->TryInitialize();
    if (!init.initialized && !conflict) {
      // F4: Motion-in-progress stereo-inertial initialization when starting while moving.
      init = initializer_->TryMotionInitialize(config_.rig, config_.imu);
    }
    std::vector<Vec3d> init_edges;
    if (init.initialized && config_.edge_aligner.mode != EdgeAlignerMode::kOff) {
      std::vector<Vec2d> excl_pts;
      excl_pts.reserve(flow.features.size());
      for (const auto& f : flow.features) {
        excl_pts.push_back(f.uv_left);
      }
      init_edges = edge_aligner_->ExtractStereoEdgePoints(
          frame.left_gray, frame.right_gray, *cam_left_, *cam_right_, t_c1_c0,
          config_.edge_aligner.max_stereo_edge_points, excl_pts);
    }
    const bool visual_ok =
        flow.num_stereo_matches >= config_.guard.min_visual_features ||
        static_cast<int>(init_edges.size()) >= config_.edge_aligner.min_inlier_points;
    if (!init.initialized || !visual_ok) {
      VioEstimate waiting;
      waiting.timestamp_ns = frame.timestamp_ns;
      waiting.tracked_features = static_cast<int>(flow.features.size());
      waiting.stereo_features = flow.num_stereo_matches;
      waiting.frontend_ms = flow.tracking_time_ms;
      CopyFlowTelemetry(flow, &waiting);
      waiting.status = VioHealthStatus::kUninitialized;
      waiting.tracking_state = TrackingState::kInit;
      waiting.segment_id = segment_id_;
      waiting.valid_output = false;
      PublishEstimate(waiting);
      last_stereo_ns_ = frame.timestamp_ns;
      last_mean_intensity_ = mean_intensity;
      return waiting;
    }

    cruise_velocity_b_.reset();
    startup_check_until_ns_ = config_.frontend.mode == FrontendMode::kHfDirect &&
                                      config_.backend.use_imu && !init.initialized_in_motion &&
                                      !initializer_->HasMotionBaseline()
                                  ? frame.timestamp_ns + 500'000'000
                                  : 0;
    if (!startup_check_until_ns_)
      startup_reference_.release();
    if (quiet_translation)
      cruise_velocity_b_ = init.r_w_b_init.inverse() * init.velocity_w_init;
    smoother_->Initialize(frame.timestamp_ns, init.r_w_b_init, init.bias_init, flow,
                          init.velocity_w_init, init.initialized_in_motion, quiet_translation);
    last_kf_edge_points_3d_ = std::move(init_edges);
    last_kf_edge_frame_id_ = last_kf_edge_points_3d_.empty() ? 0 : smoother_->LastKeyframeId();
    VioEstimate initial;
    initial.timestamp_ns = frame.timestamp_ns;
    initial.frame_id = smoother_->LastKeyframeId();
    initial.t_w_b = SE3d(init.r_w_b_init, Vec3d::Zero());
    initial.velocity_w = init.velocity_w_init;
    initial.bias = init.bias_init;
    initial.tracked_features = static_cast<int>(flow.features.size());
    initial.stereo_features = flow.num_stereo_matches;
    initial.edge_aligned = !last_kf_edge_points_3d_.empty();
    initial.edge_inliers = static_cast<int>(last_kf_edge_points_3d_.size());
    initial.frontend_ms = flow.tracking_time_ms;
    CopyFlowTelemetry(flow, &initial);
    initial.is_keyframe = true;
    initial.tracking_state = TrackingState::kTracking;
    initial.segment_id = segment_id_;
    const auto check = safety_guard_->Evaluate(initial, config_.backend.use_imu);
    initial.status = check.status;
    initial.valid_output = check.passed;
    if (check.passed) {
      tracking_state_ = TrackingState::kTracking;
      process_keyframe_features(initial);
    }
    PublishEstimate(initial);
    last_stereo_ns_ = frame.timestamp_ns;
    last_mean_intensity_ = mean_intensity;
    return initial;
  }

  // A timestamp gap anywhere in the outage disqualifies inertial continuation.
  auto contiguous_imu = [&]() {
    if (!config_.backend.use_imu || imu_interval.empty())
      return false;
    const double limit = std::clamp(4. / std::max(1., config_.imu.nominal_rate_hz), .01, .1);
    TimestampNs prev = last_stereo_ns_;
    for (const auto& sample : imu_interval) {
      if (NsToSec(sample.timestamp_ns - prev) > limit)
        return false;
      prev = sample.timestamp_ns;
    }
    return NsToSec(frame.timestamp_ns - prev) <= limit;
  };

  // F4: RELOC state — attempt PnP relocalization against local landmarks, keyframe map, or last
  // valid keyframe ORB+stereo map, guarded by IMU gravity-direction & displacement consistency.
  if (tracking_state_ == TrackingState::kReloc) {
    // Propagate from the last accepted state through the entire visual outage.
    VioEstimate propagated = smoother_->RollbackAndPropagateImu(frame.timestamp_ns, imu_interval);
    const SE3d& imu_pred_pose = propagated.t_w_b;

    auto passes_gravity_check = [&](const SE3d& cand_pose) {
      if (!config_.backend.use_imu) {
        return true;
      }
      const Vec3d g_cand = cand_pose.so3().inverse() * Vec3d::UnitZ();
      const Vec3d g_imu = imu_pred_pose.so3().inverse() * Vec3d::UnitZ();
      const double tilt_diff = std::acos(std::clamp(g_cand.dot(g_imu), -1.0, 1.0));
      return tilt_diff <= 0.15;
    };

    std::optional<SE3d> reloc_pose = smoother_->TryRelocalizeLocal(flow);
    if (reloc_pose.has_value() && !passes_gravity_check(*reloc_pose)) {
      reloc_pose.reset();
    }
    // Local descriptors and calibrated stereo depth are sufficient for short
    // outages. No global retrieval head is needed to verify the last keyframe.
    if (!reloc_pose && !last_direct_features_.keypoints_px.empty()) {
      const auto query = frontend_->NeuralStereoFeatures(0, frame.timestamp_ns);
      LoopMatchCandidate match;
      match.local_matches = HfNetLoopDetector({}).MatchLocalDescriptors(
          query.local_descriptors, last_direct_features_.local_descriptors);
      if (match.local_matches.size() >= 18) {
        LoopGeometryVerifier verifier({}, config_.rig.left, config_.rig.t_b_c0);
        const auto verified = verifier.Verify(query, last_direct_features_, match);
        if (verified.valid) {
          const SE3d pose = last_valid_kf_pose_ * verified.t_b_from_to;
          const double elapsed = NsToSec(frame.timestamp_ns - last_valid_kf_ts_ns_);
          if (passes_gravity_check(pose) &&
              (pose.translation() - imu_pred_pose.translation()).norm() < 1.5 * (1. + elapsed))
            reloc_pose = pose;
        }
      }
    }
    if (!reloc_pose.has_value() && loop_manager_ && frontend_->HasNeuralBackend()) {
      const auto qfeats = frontend_->NeuralStereoFeatures(0, frame.timestamp_ns);
      reloc_pose = loop_manager_->TryRelocalize(qfeats);
      if (reloc_pose.has_value() && !passes_gravity_check(*reloc_pose)) {
        reloc_pose.reset();
      }
    }
    if (!reloc_pose.has_value()) {
      reloc_pose = TryRelocalizeFromLastKeyframe(frame.left_gray, imu_pred_pose, frame.timestamp_ns);
    }
    // If overlap with the old scene has vanished, verify *relative* motion
    // between two new stereo frames. This can preserve short-term odometry,
    // but cannot correct accumulated IMU drift or count as map relocalization.
    bool inertial_restart = false;
    outage_imu_continuous_ &= contiguous_imu();
    if (!reloc_pose && config_.frontend.mode == FrontendMode::kHfDirect &&
        outage_imu_continuous_ && config_.guard.direct_restart_horizon_s > 0 &&
        NsToSec(frame.timestamp_ns - degraded_start_ns_) <= config_.guard.direct_restart_horizon_s &&
        flow.num_stereo_matches >= 24 && propagated.velocity_w.allFinite()) {
      auto current = frontend_->NeuralStereoFeatures(0, frame.timestamp_ns);
      if (restart_reference_.timestamp_ns == last_stereo_ns_ &&
          NsToSec(frame.timestamp_ns - last_stereo_ns_) <= .1) {
        LoopMatchCandidate pairs;
        const auto& ids = restart_reference_.feature_ids;
        for (size_t i = 0; i < current.feature_ids.size(); ++i) {
          const auto it = std::find(ids.begin(), ids.end(), current.feature_ids[i]);
          if (it != ids.end() && current.has_3d[i])
            pairs.local_matches.emplace_back(i, it - ids.begin());
        }
        LoopGeometryConfig limits;
        limits.min_pnp_inliers = 24;
        limits.min_inlier_ratio = .7;
        LoopGeometryVerifier verifier(limits, config_.rig.left, config_.rig.t_b_c0);
        const auto fit = verifier.Verify(current, restart_reference_, pairs);
        if (fit.valid) {
          const SE3d delta = (latest_estimate_.t_w_b * fit.t_b_from_to).inverse() * imu_pred_pose;
          if (delta.so3().log().norm() < .035 && delta.translation().norm() < .06) {
            reloc_pose = imu_pred_pose;
            inertial_restart = true;
          }
        }
      }
      restart_reference_ = std::move(current);
    } else {
      restart_reference_ = {};
    }
    if (reloc_pose.has_value()) {
      VioEstimate rec = smoother_->ReanchorRelocalizedPose(frame.timestamp_ns, *reloc_pose, flow,
                                                          propagated.velocity_w);
      rec.frontend_ms = flow.tracking_time_ms;
      CopyFlowTelemetry(flow, &rec);
      rec.segment_id = segment_id_;
      safety_guard_->Reset();
      const auto check = safety_guard_->Evaluate(rec, config_.backend.use_imu);
      rec.status = check.status;
      rec.valid_output = check.passed;
      if (check.passed) {
        if (inertial_restart)
          ++inertial_restart_count_;
        else
          ++reloc_success_count_;
        restart_reference_ = {};
        pending_edge_template_ = false;
        last_kf_edge_points_3d_.clear();
        last_kf_edge_frame_id_ = 0;
        if (loop_manager_) {
          rec.t_map_odom = loop_manager_->MapFromOdom();
          rec.loop_closures = static_cast<int>(loop_manager_->LoopCount());
        }
        if (degraded_start_ns_ > 0 && frame.timestamp_ns >= degraded_start_ns_) {
          ++recovery_count_;
          total_recovery_time_s_ += NsToSec(frame.timestamp_ns - degraded_start_ns_);
        }
        tracking_state_ = TrackingState::kTracking;
        degraded_start_ns_ = 0;
        reloc_start_ns_ = 0;
        degraded_frames_ = 0;
        consecutive_valid_in_degraded_ = 0;
        process_keyframe_features(rec);
        PublishEstimate(rec);
        last_stereo_ns_ = frame.timestamp_ns;
        last_mean_intensity_ = mean_intensity;
        return rec;
      }
    }
    if (NsToSec(frame.timestamp_ns - reloc_start_ns_) >= config_.guard.reloc_timeout_s) {
      // Relocalization timed out: reset into INIT on a new odometry segment (segment_id + 1).
      smoother_->Reset();
      initializer_->Reset();
      startup_reference_.release();
      safety_guard_->Reset();
      last_kf_edge_points_3d_.clear();
      last_kf_edge_frame_id_ = 0;
      pending_edge_template_ = false;
      last_direct_features_ = {};
      last_valid_kf_left_.release();
      last_valid_kf_right_.release();
      last_valid_kf_orb_desc_.release();
      last_valid_kf_orb_pts_w_.clear();
      local_map_.clear();
      local_map_order_.clear();
      last_valid_kf_ts_ns_ = 0;
      last_valid_kf_reloc_ready_ = false;
      if (cabin_) {
        cabin_->Reset();
        trial_.reset();
        cabin_revisions_.clear();
      }
      ++segment_id_;
      tracking_state_ = TrackingState::kInit;
      degraded_start_ns_ = 0;
      reloc_start_ns_ = 0;
      degraded_frames_ = 0;
      consecutive_valid_in_degraded_ = 0;
      VioEstimate reinit;
      reinit.timestamp_ns = frame.timestamp_ns;
      reinit.tracked_features = static_cast<int>(flow.features.size());
      reinit.stereo_features = flow.num_stereo_matches;
      reinit.frontend_ms = flow.tracking_time_ms;
      CopyFlowTelemetry(flow, &reinit);
      reinit.status = VioHealthStatus::kUninitialized;
      reinit.tracking_state = TrackingState::kInit;
      reinit.segment_id = segment_id_;
      reinit.valid_output = false;
      PublishEstimate(reinit);
      last_stereo_ns_ = frame.timestamp_ns;
      last_mean_intensity_ = mean_intensity;
      return reinit;
    }
    VioEstimate reloc_wait = propagated;
    reloc_wait.tracked_features = static_cast<int>(flow.features.size());
    reloc_wait.stereo_features = flow.num_stereo_matches;
    reloc_wait.frontend_ms = flow.tracking_time_ms;
    CopyFlowTelemetry(flow, &reloc_wait);
    reloc_wait.tracking_state = TrackingState::kReloc;
    reloc_wait.segment_id = segment_id_;
    reloc_wait.valid_output = false;
    PublishEstimate(reloc_wait);
    last_stereo_ns_ = frame.timestamp_ns;
    last_mean_intensity_ = mean_intensity;
    return reloc_wait;
  }

  const auto wheel = FindNearestWheel(frame.timestamp_ns);

  // Determine whether to run illumination-invariant DT direct edge alignment.
  int surviving_tracks = 0;
  for (const auto& f : flow.features) {
    if (f.age > 1) {
      ++surviving_tracks;
    }
  }
  const double illum_delta_ratio =
      (last_mean_intensity_ > 1.0)
          ? std::abs(mean_intensity - last_mean_intensity_) / std::max(last_mean_intensity_, 10.0)
          : 0.0;
  // F8: Enable DT edge factor only when point features are genuinely insufficient (low count or
  // weak point Fisher information minimum eigenvalue).
  const bool point_info_weak =
      smoother_->LatestPointInfoMinEigenvalue() < config_.edge_aligner.min_point_info_eig;
  const bool tracks_dropped =
      surviving_tracks < config_.edge_aligner.klt_low_track_threshold || point_info_weak;
  const bool visually_static = smoother_->IsStationary() && surviving_tracks >= 20 &&
                               flow.median_flow_px >= 0.0 && flow.median_flow_px < 0.65;
  const bool run_edge_align =
      !visually_static &&
      (config_.edge_aligner.mode == EdgeAlignerMode::kAlwaysOn ||
       (config_.edge_aligner.mode == EdgeAlignerMode::kAdaptiveFallback &&
        (tracks_dropped || (illum_delta_ratio > config_.edge_aligner.illum_jump_ratio &&
                         surviving_tracks < config_.edge_aligner.klt_low_track_threshold * 2))));

  // Edge alignment and local-map projection need the same exposure-time seed.
  // A future IMU sample need not have arrived yet. Only hold the last sample
  // over a short tail, never over an outage.
  std::optional<SE3d> exposure_pose;
  auto predict_exposure_pose = [&]() -> SE3d {
    if (exposure_pose)
      return *exposure_pose;
    if (!config_.backend.use_imu || imu_interval.empty() ||
        (config_.imu.interpolate_boundaries && !contiguous_imu()))
      return smoother_->LatestPose();
    ImuPreintegrator pre(config_.imu, latest_estimate_.bias);
    TimestampNs tc = last_stereo_ns_;
    const ImuSample* prev = &imu_interval.front();
    for (const auto& sample : imu_interval) {
      if (sample.timestamp_ns > tc) {
        pre.Integrate(prev->gyro_radps, prev->accel_mps2, sample.gyro_radps, sample.accel_mps2,
                      NsToSec(sample.timestamp_ns - tc), sample.noise);
        tc = sample.timestamp_ns;
      }
      prev = &sample;
    }
    if (config_.imu.interpolate_boundaries && tc < frame.timestamp_ns)
      pre.Integrate(prev->gyro_radps, prev->accel_mps2, prev->gyro_radps, prev->accel_mps2,
                    NsToSec(frame.timestamp_ns - tc), prev->noise);
    Vec3d unused_velocity;
    pre.PredictState(smoother_->LatestPose(), latest_estimate_.velocity_w, latest_estimate_.bias,
                     Vec3d(0., 0., -kGravityMagnitude), &exposure_pose.emplace(), &unused_velocity);
    return *exposure_pose;
  };

  std::optional<EdgePoseFactor> edge_factor;
  double edge_ms = 0.0;
  // The recovery cache already owns both keyframe images. Compute its stereo
  // edge template at most once, and only if a subsequent frame needs it.
  if (run_edge_align && pending_edge_template_) {
    pending_edge_template_ = false;
    last_kf_edge_points_3d_ = edge_aligner_->ExtractStereoEdgePoints(
        last_valid_kf_left_, last_valid_kf_right_, *cam_left_, *cam_right_, t_c1_c0,
        config_.edge_aligner.max_stereo_edge_points, edge_exclusions_);
  }
  const bool edge_kf_matches =
      last_kf_edge_frame_id_ != 0 && last_kf_edge_frame_id_ == smoother_->LastKeyframeId();
  if (run_edge_align && edge_kf_matches &&
      static_cast<int>(last_kf_edge_points_3d_.size()) >= config_.edge_aligner.min_inlier_points) {
    // Seed DT alignment from last keyframe -> current relative pose (using IMU delta when
    // available so fast turns stay inside the DT convergence basin).
    const SE3d t_b_kf_curr = smoother_->LastKeyframePose().inverse() * predict_exposure_pose();
    const SE3d t_c_curr_kf =
        (config_.rig.t_b_c0.inverse() * t_b_kf_curr * config_.rig.t_b_c0).inverse();

    const auto align_res =
        edge_aligner_->Align(last_kf_edge_points_3d_, frame.left_gray, t_c_curr_kf);
    edge_ms = align_res.elapsed_ms;
    // Gate out noisy DT matches (e.g., severe motion blur or flash saturation) so DT never
    // degrades healthy IMU+KLT tracking.
    const double max_accept_dt = tracks_dropped ? 2.5 : 1.5;
    if (align_res.converged && align_res.mean_dt_error_px < max_accept_dt) {
      const SE3d t_b_edge =
          config_.rig.t_b_c0 * align_res.t_target_ref.inverse() * config_.rig.t_b_c0.inverse();
      // Reject unphysical DT jumps relative to motion prediction.
      const SE3d delta_vs_pred = t_b_kf_curr.inverse() * t_b_edge;
      const double max_trans_dev = config_.backend.use_imu ? 0.25 : 0.45;
      const double max_rot_dev = config_.backend.use_imu ? 0.25 : 0.40;
      if (delta_vs_pred.translation().norm() < max_trans_dev &&
          delta_vs_pred.so3().log().norm() < max_rot_dev) {
        EdgePoseFactor ef;
        ef.valid = true;
        ef.t_b_prev_curr = t_b_edge;
        // F6: Apply rotational timing correction exp(omega * delta_td) to DT edge relative pose.
        if (config_.backend.estimate_td && !imu_interval.empty() &&
            std::abs(latest_estimate_.td_correction_s) > 1e-6) {
          const Vec3d omega_curr = imu_interval.back().gyro_radps - latest_estimate_.bias.gyro;
          ef.t_b_prev_curr.so3() =
              ef.t_b_prev_curr.so3() * SO3d::exp(omega_curr * latest_estimate_.td_correction_s);
        }
        ef.mean_dt_error_px = align_res.mean_dt_error_px;
        ef.num_inliers = align_res.num_inliers;
        const double err_scale =
            std::max(1.0, align_res.mean_dt_error_px) *
            std::sqrt(std::max(1.0, config_.edge_aligner.covariance_scale));
        ef.sqrt_info = Mat6d::Zero();
        ef.sqrt_info.block<3, 3>(0, 0) =
            Mat3d::Identity() *
            (1.0 / std::max(1e-3, config_.edge_aligner.pose_trans_sigma_m * err_scale));
        ef.sqrt_info.block<3, 3>(3, 3) =
            Mat3d::Identity() *
            (1.0 / std::max(1e-3, config_.edge_aligner.pose_rot_sigma_rad * err_scale));
        if (config_.edge_aligner.hessian_weight) {
          if (EdgeSqrtInformation(align_res, config_.rig.t_b_c0, config_.edge_aligner,
                                  &ef.sqrt_info))
            edge_factor = ef;
        } else
          edge_factor = ef;
      }
    }
  }

  // Short-term local map micro-loop: project recently marginalized 3D landmarks back into
  // the current frame, align their birth-frame Host SE(2) templates, and PnP-verify inliers.
  std::vector<LocalMapObservation> local_map_obs;
  const int lmap_stride = std::max(1, config_.backend.local_map_query_stride);
  const bool run_lmap_query = (local_map_query_tick_++ % static_cast<uint64_t>(lmap_stride) == 0);
  if (config_.backend.enable_local_map_reproj && run_lmap_query &&
      tracking_state_ == TrackingState::kTracking && !local_map_.empty() &&
      !frame.left_gray.empty() && !smoother_->IsStationary()) {
    local_map_obs = QueryLocalMapMicroLoop(frame.left_gray, predict_exposure_pose(),
                                           smoother_->LastKeyframeId());
  }

  // A single interval can be below optical-flow resolution throughout
  // a slow cruise. Continue to check the bounded startup baseline, stopping
  // on lost support, braking, a turn, or a discontinuity.
  if (cruise_velocity_b_ || (startup_check_until_ns_ > 0 &&
                             frame.timestamp_ns <= startup_check_until_ns_)) {
    if (tracking_state_ != TrackingState::kTracking || !latest_estimate_.valid_output ||
        flow.num_stereo_matches < 15 || (cabin_ && cabin_->Result().active) ||
        (!cruise_velocity_b_ && !smoother_->IsStationary())) {
      cruise_velocity_b_.reset();
      startup_check_until_ns_ = 0;
    } else {
      for (const auto& sample : MeasuredImu(imu_interval)) {
        if (!initializer_last_imu_ns_ || sample.timestamp_ns > *initializer_last_imu_ns_) {
          initializer_->AddImuSample(sample);
          initializer_last_imu_ns_ = sample.timestamp_ns;
        }
      }
      initializer_->AddStereoObservation(flow, imu_interval);
      const auto fit = initializer_->TryConstantVelocityInitialize(config_.rig, config_.imu);
      if (!fit.initialized ||
          (!cruise_velocity_b_ && HasStaticBackground(startup_reference_, frame.left_gray))) {
        cruise_velocity_b_.reset();
      } else {
        const Vec3d measured = fit.r_w_b_init.inverse() * fit.velocity_w_init;
        if (!cruise_velocity_b_) {
          cruise_velocity_b_ = measured;
          startup_check_until_ns_ = 0;
        } else if (measured.dot(*cruise_velocity_b_) <= 0. ||
                   (measured - *cruise_velocity_b_).norm() >
                       std::max(.5 * cruise_velocity_b_->norm(), .02)) {
          cruise_velocity_b_.reset();
        }
      }
    }
  }

  if (!startup_reference_.empty() && frame.timestamp_ns >= startup_check_until_ns_)
    startup_reference_.release();

  // F3: Solve candidate with marginalization deferred until SafetyGuard approves.
  VioEstimate candidate;
  if (cabin_commit_) {
    candidate = std::move(*cabin_commit_);
    cabin_commit_.reset();
  } else {
    candidate = smoother_->Update(flow, imu_interval, wheel, edge_factor,
                                  /*defer_commit=*/true, local_map_obs, trace,
                                  cruise_velocity_b_);
  }
  candidate.frontend_ms = flow.tracking_time_ms + edge_ms;
  candidate.recovered_tracks = flow.num_recovered_tracks;
  candidate.local_map_matches = static_cast<int>(local_map_obs.size());
  CopyFlowTelemetry(flow, &candidate);

  const auto check = safety_guard_->Evaluate(candidate, config_.backend.use_imu);
  candidate.status = check.status;
  candidate.valid_output = check.passed;
  candidate.segment_id = segment_id_;

  if (check.passed) {
    // Keep short-term local map points strictly gauge-consistent with any causal translation shift.
    const Vec3d dp_gauge = smoother_->ConsumeLastGaugeShift();
    if (dp_gauge.allFinite() && dp_gauge.squaredNorm() > 0.0) {
      for (auto& [_, lmp] : local_map_) {
        lmp.p_w -= dp_gauge;
      }
    }
    // Harvest refined active landmarks BEFORE marginalization removes retiring keyframes.
    if (config_.backend.enable_local_map_reproj && candidate.is_keyframe) {
      UpdateLocalMapCache(candidate.frame_id, candidate.t_w_b);
    }
    // F3: Commit & marginalize ONLY after SafetyGuard approves the solved state.
    smoother_->CommitPendingFrame(trace);
    if (tracking_state_ == TrackingState::kDegraded) {
      ++consecutive_valid_in_degraded_;
      if (consecutive_valid_in_degraded_ >= config_.guard.degraded_recovery_frames) {
        if (degraded_start_ns_ > 0 && frame.timestamp_ns >= degraded_start_ns_) {
          ++recovery_count_;
          total_recovery_time_s_ += NsToSec(frame.timestamp_ns - degraded_start_ns_);
        }
        tracking_state_ = TrackingState::kTracking;
        degraded_start_ns_ = 0;
        degraded_frames_ = 0;
        consecutive_valid_in_degraded_ = 0;
      }
    } else {
      tracking_state_ = TrackingState::kTracking;
    }
    candidate.tracking_state = tracking_state_;

    if (candidate.is_keyframe) {
      process_keyframe_features(candidate);
    }
    if (loop_manager_) {
      candidate.t_map_odom = loop_manager_->MapFromOdom();
      candidate.loop_closures = static_cast<int>(loop_manager_->LoopCount());
    }
    PublishEstimate(candidate, smoother_->ConsumeAbsorbedTd());
    if (candidate.is_keyframe && config_.edge_aligner.mode != EdgeAlignerMode::kOff) {
      last_kf_edge_points_3d_.clear();
      last_kf_edge_frame_id_ = smoother_->LastKeyframeId();
      edge_exclusions_.clear();
      for (const auto& f : flow.features)
        edge_exclusions_.push_back(f.uv_left);
      pending_edge_template_ = last_valid_kf_ts_ns_ == frame.timestamp_ns;
    }
  } else {
    // F3 & F4: Roll back to pre-solve snapshot (NO marginalization, zero prior contamination),
    // discard bad visual factors, propagate forward via IMU only, and update recovery FSM.
    VioEstimate degraded = smoother_->RollbackAndPropagateImu(frame.timestamp_ns, imu_interval);
    degraded.status = check.status;
    degraded.valid_output = false;
    degraded.tracked_features = candidate.tracked_features;
    degraded.stereo_features = candidate.stereo_features;
    degraded.frontend_ms = candidate.frontend_ms;
    degraded.backend_ms = candidate.backend_ms;
    degraded.recovered_tracks = candidate.recovered_tracks;
    CopyFlowTelemetry(flow, &degraded);
    degraded.segment_id = segment_id_;

    if (tracking_state_ != TrackingState::kDegraded) {
      tracking_state_ = TrackingState::kDegraded;
      degraded_start_ns_ = frame.timestamp_ns;
      outage_imu_continuous_ = contiguous_imu();
      restart_reference_ = {};
      degraded_frames_ = 1;
      consecutive_valid_in_degraded_ = 0;
    } else {
      outage_imu_continuous_ &= contiguous_imu();
      ++degraded_frames_;
      consecutive_valid_in_degraded_ = 0;
    }
    const double degraded_s = NsToSec(frame.timestamp_ns - degraded_start_ns_);
    if (degraded_frames_ >= config_.guard.degraded_max_frames ||
        degraded_s >= config_.guard.degraded_max_duration_s) {
      tracking_state_ = TrackingState::kReloc;
      reloc_start_ns_ = frame.timestamp_ns;
      ++reloc_entry_count_;
    }
    degraded.tracking_state = tracking_state_;
    candidate = degraded;

    PublishEstimate(candidate);
  }

  last_stereo_ns_ = frame.timestamp_ns;
  last_mean_intensity_ = mean_intensity;
  return candidate;
}

void StereoInertialVio::FlushLoopClosure() {
  if (loop_manager_) {
    loop_manager_->WaitUntilIdle();
  }
}

std::vector<std::pair<TimestampNs, SE3d>> StereoInertialVio::OptimizedKeyframeTrajectory() const {
  std::vector<std::pair<TimestampNs, SE3d>> out;
  if (!loop_manager_) {
    return out;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  const auto kfs = loop_manager_->AllOptimizedPoses();
  out.reserve(kfs.size());
  for (const auto& [fid, pose] : kfs) {
    const auto it = kf_timestamps_.find(fid);
    if (it != kf_timestamps_.end()) {
      out.emplace_back(it->second, pose);
    }
  }
  return out;
}

LoopKeyframeFeatures StereoInertialVio::ExtractLatestNeuralStereoFeatures(
    FrameId id, TimestampNs timestamp_ns) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!frontend_ || !frontend_->HasNeuralBackend()) {
    return {};
  }
  return frontend_->NeuralStereoFeatures(id, timestamp_ns);
}

NeuralInferenceStats StereoInertialVio::InferenceStats() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return frontend_->InferenceStats();
}

size_t StereoInertialVio::ValidKeyframeCount() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return valid_keyframe_count_;
}

size_t StereoInertialVio::NetVladKeyframeCount() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return netvlad_keyframe_count_;
}

size_t StereoInertialVio::RecoveryCount() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return recovery_count_;
}

double StereoInertialVio::MeanRecoveryTimeS() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return recovery_count_ > 0 ? (total_recovery_time_s_ / static_cast<double>(recovery_count_))
                             : 0.0;
}

size_t StereoInertialVio::RelocEntryCount() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return reloc_entry_count_;
}

size_t StereoInertialVio::InertialRestartCount() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return inertial_restart_count_;
}

size_t StereoInertialVio::RelocSuccessCount() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return reloc_success_count_;
}

uint32_t StereoInertialVio::SegmentId() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return segment_id_;
}

void StereoInertialVio::UpdateLocalMapCache(FrameId kf_id, const SE3d& t_w_b_kf) {
  const SE3d t_w_c0 = t_w_b_kf * config_.rig.t_b_c0;
  const Vec3d cam_pos = t_w_c0.translation();
  const auto snaps = smoother_->ActiveLandmarkSnapshots();
  for (const auto& snap : snaps) {
    // Admit only mature, tightly-triangulated near/mid-range landmarks to prevent noisy depth bias.
    if (snap.kf_obs_count < 3 || snap.mean_reproj_px > 1.2) continue;
    const Vec3d p_c = t_w_c0.inverse() * snap.p_w;
    if (p_c.z() < 0.40 || p_c.z() > 5.0) continue;
    const Vec3d diff_w = snap.p_w - cam_pos;
    const double dist = diff_w.norm();
    if (dist < 0.40 || dist > 6.0) continue;

    auto it = local_map_.find(snap.id);
    if (it != local_map_.end()) {
      // Update 3D position to latest refined window estimate while preserving original Host template.
      it->second.p_w = snap.p_w;
      it->second.last_seen_kf_id = kf_id;
      continue;
    }
    const auto tmpl_opt = frontend_->GetHostTemplate(snap.id);
    if (!tmpl_opt.has_value() || !tmpl_opt->valid) continue;

    LocalMapPoint pt;
    pt.id = snap.id;
    pt.p_w = snap.p_w;
    pt.view_dir_w = diff_w / dist;
    pt.depth_m = p_c.z();
    pt.host_r_w_c = t_w_c0.so3();
    pt.last_seen_kf_id = kf_id;
    pt.tmpl = *tmpl_opt;
    local_map_.emplace(snap.id, std::move(pt));
    local_map_order_.push_back(snap.id);
  }

  // Prune entries older than local_map_max_kf_age or beyond local_map_max_points.
  const FrameId max_age = static_cast<FrameId>(std::max(5, config_.backend.local_map_max_kf_age));
  const size_t max_pts = static_cast<size_t>(std::max(20, config_.backend.local_map_max_points));
  while (!local_map_order_.empty()) {
    const FeatureId oldest_id = local_map_order_.front();
    const auto it = local_map_.find(oldest_id);
    if (it == local_map_.end()) {
      local_map_order_.pop_front();
      continue;
    }
    const bool too_old = (kf_id > it->second.last_seen_kf_id + max_age);
    const bool over_cap = (local_map_.size() > max_pts);
    if (!too_old && !over_cap) break;
    local_map_.erase(it);
    local_map_order_.pop_front();
  }
}

std::vector<LocalMapObservation> StereoInertialVio::QueryLocalMapMicroLoop(
    const cv::Mat& left_gray, const SE3d& t_w_b_pred, FrameId latest_kf_id) const {
  std::vector<LocalMapObservation> verified;
  if (local_map_.empty() || left_gray.empty()) return verified;

  const SE3d t_w_c0 = t_w_b_pred * config_.rig.t_b_c0;
  const SE3d t_c0_w = t_w_c0.inverse();
  const Vec3d cam_pos = t_w_c0.translation();
  const int cols = left_gray.cols;
  const int rows = left_gray.rows;

  // Spatial grid bucketing (8x6 = up to 48 well-distributed candidates, capped to 40).
  constexpr int kGridCols = 8;
  constexpr int kGridRows = 6;
  struct Cand {
    const LocalMapPoint* pt = nullptr;
    Vec2d uv_pred = Vec2d::Zero();
    double score = -1.0;
  };
  std::array<Cand, kGridCols * kGridRows> grid_best{};

  const FrameId min_revisit_gap =
      static_cast<FrameId>(std::max(6, config_.backend.window_size));
  for (const auto& [fid, lmp] : local_map_) {
    // Strictly exclude any landmark still active in the sliding window or seen within the last
    // window_size keyframes (true micro-loop revisit only, never short KLT blinks).
    if (smoother_->HasActiveLandmark(fid)) continue;
    if (latest_kf_id > lmp.last_seen_kf_id &&
        latest_kf_id - lmp.last_seen_kf_id >
            static_cast<FrameId>(std::max(5, config_.backend.local_map_max_kf_age)))
      continue;
    if (latest_kf_id < lmp.last_seen_kf_id + min_revisit_gap) continue;

    const Vec3d p_c = t_c0_w * lmp.p_w;
    if (p_c.z() < 0.40 || p_c.z() > 5.5) continue;
    const double depth_ratio = p_c.z() / std::max(0.1, lmp.depth_m);
    if (depth_ratio < 0.72 || depth_ratio > 1.38) continue;

    const Vec3d dir_w = (lmp.p_w - cam_pos).normalized();
    const double view_cos = lmp.view_dir_w.dot(dir_w);
    if (view_cos < 0.78) continue;

    Vec2d uv_pred;
    if (!cam_left_->Project(p_c, &uv_pred) || !cam_left_->InBounds(uv_pred, 14.0)) continue;

    const int gc = std::clamp(static_cast<int>(uv_pred.x() * kGridCols / cols), 0, kGridCols - 1);
    const int gr = std::clamp(static_cast<int>(uv_pred.y() * kGridRows / rows), 0, kGridRows - 1);
    auto& cell = grid_best[static_cast<size_t>(gr * kGridCols + gc)];
    if (view_cos > cell.score) {
      cell = {&lmp, uv_pred, view_cos};
    }
  }

  std::vector<Cand> cands;
  cands.reserve(40);
  for (const auto& cell : grid_best) {
    if (cell.pt != nullptr) cands.push_back(cell);
  }
  if (cands.size() < 6) return verified;
  if (cands.size() > 40) {
    std::ranges::partial_sort(cands, cands.begin() + 40,
                              [](const Cand& a, const Cand& b) { return a.score > b.score; });
    cands.resize(40);
  }

  struct RawMatch {
    const LocalMapPoint* pt = nullptr;
    Vec2d uv = Vec2d::Zero();
    Vec3d bearing = Vec3d::Zero();
    double zncc = 0.0;
  };
  std::vector<RawMatch> matches;
  matches.reserve(cands.size());
  const Mat3d r_c0_w = t_c0_w.so3().matrix();

  for (const auto& c : cands) {
    const Mat3d r_rel = r_c0_w * c.pt->host_r_w_c.matrix();
    double pred_theta = std::atan2(r_rel(1, 0), r_rel(0, 0));
    Vec2d matched_uv = c.uv_pred;
    double zncc = -1.0;
    if (!frontend_->MatchHostTemplate(c.pt->tmpl, left_gray, config_.backend.local_map_min_zncc,
                                      4.5, &matched_uv, &pred_theta, &zncc)) {
      continue;
    }
    Vec3d ray;
    if (!cam_left_->Unproject(matched_uv, &ray) || ray.z() <= 0.15) continue;
    // Multiple retired IDs may belong to the same physical corner.
    if (std::any_of(matches.begin(), matches.end(), [&](const RawMatch& other) {
          return (other.uv - matched_uv).squaredNorm() < 25.;
        }))
      continue;
    matches.push_back({c.pt, matched_uv, ray, zncc});
  }

  if (matches.size() < 6) return verified;

  // Geometric PnP RANSAC verification on undistorted bearing rays before injecting any anchor.
  std::vector<cv::Point3f> obj_pts;
  std::vector<cv::Point2f> img_pts;
  obj_pts.reserve(matches.size());
  img_pts.reserve(matches.size());
  for (const auto& m : matches) {
    obj_pts.emplace_back(static_cast<float>(m.pt->p_w.x()), static_cast<float>(m.pt->p_w.y()),
                         static_cast<float>(m.pt->p_w.z()));
    img_pts.emplace_back(static_cast<float>(m.bearing.x() / m.bearing.z()),
                         static_cast<float>(m.bearing.y() / m.bearing.z()));
  }

  const double approx_f = std::max(100.0, 0.5 * (config_.rig.left.fx + config_.rig.left.fy));
  const double reproj_rad = 1.8 / approx_f;
  cv::Mat rvec, tvec, inliers;
  const cv::Mat k_eye = cv::Mat::eye(3, 3, CV_64F);
  const bool pnp_ok =
      cv::solvePnPRansac(obj_pts, img_pts, k_eye, cv::noArray(), rvec, tvec, false, 100,
                         static_cast<float>(reproj_rad), 0.99, inliers, cv::SOLVEPNP_EPNP);
  if (!pnp_ok || inliers.rows < 6) return verified;

  cv::Mat r_cv;
  cv::Rodrigues(rvec, r_cv);
  Mat3d r_cw;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) r_cw(r, c) = r_cv.at<double>(r, c);
  const Vec3d t_cw(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
  const SE3d t_w_c_pnp = SE3d(SO3d::fitToSO3(r_cw), t_cw).inverse();
  const SE3d t_w_b_pnp = t_w_c_pnp * config_.rig.t_b_c0.inverse();

  // Strict consistency check vs IMU prediction (trans < 20 cm, rot < 5 deg, gravity tilt < 2.5 deg).
  const SE3d delta = t_w_b_pred.inverse() * t_w_b_pnp;
  if (delta.translation().norm() > 0.20 || delta.so3().log().norm() > 0.09) return verified;
  const Vec3d g_pred = t_w_b_pred.so3().inverse() * Vec3d::UnitZ();
  const Vec3d g_pnp = t_w_b_pnp.so3().inverse() * Vec3d::UnitZ();
  if (std::acos(std::clamp(g_pred.dot(g_pnp), -1.0, 1.0)) > 0.045) return verified;

  // Keep at most the 10 highest-ZNCC inliers so softened micro-loop factors gently guide drift
  // without overpowering the jointly optimized active sliding-window bundle adjustment.
  std::vector<int> inlier_indices;
  inlier_indices.reserve(static_cast<size_t>(inliers.rows));
  for (int i = 0; i < inliers.rows; ++i) {
    const int idx = inliers.at<int>(i, 0);
    if (idx >= 0 && idx < static_cast<int>(matches.size())) {
      inlier_indices.push_back(idx);
    }
  }
  if (inlier_indices.size() > 10) {
    std::ranges::partial_sort(
        inlier_indices, inlier_indices.begin() + 10,
        [&](int a, int b) { return matches[static_cast<size_t>(a)].zncc > matches[static_cast<size_t>(b)].zncc; });
    inlier_indices.resize(10);
  }

  verified.reserve(inlier_indices.size());
  for (int idx : inlier_indices) {
    const auto& m = matches[static_cast<size_t>(idx)];
    verified.push_back({m.pt->id, m.pt->p_w, m.uv, config_.backend.local_map_obs_sigma_px});
  }
  return verified;
}

VioEstimate StereoInertialVio::LatestEstimate() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return latest_estimate_;
}

bool StereoInertialVio::IsInitialized() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return smoother_->IsInitialized();
}

}  // namespace r680_vio
