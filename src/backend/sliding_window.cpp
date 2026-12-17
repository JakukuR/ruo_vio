#include "r680_vio/backend/sliding_window.hpp"

#include "r680_vio/backend/track_qr.hpp"
#include "r680_vio/common/patch_noise.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/QR>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iterator>
#include <opencv2/calib3d.hpp>
#include <unordered_set>

namespace r680_vio {
namespace {

constexpr double kMotionResolutionPx = .125;

// Use measured samples from the preceding exposure interval only.
std::optional<Vec3d> PreviousGyro(const std::deque<ImuSample>& history,
                                  std::optional<TimestampNs> start, TimestampNs end,
                                  const Vec3d& bias) {
  if (!start || end <= *start || end - *start > 100'000'000)
    return std::nullopt;
  Vec3d sum = Vec3d::Zero();
  int count = 0;
  for (const auto& sample : history) {
    if (sample.timestamp_ns > *start && sample.timestamp_ns <= end) {
      sum += sample.gyro_radps - bias;
      ++count;
    }
  }
  if (count < 6)
    return std::nullopt;
  return sum / count;
}

// A slow turn can have zero *derotated* flow. Compare uncorrected image
// motion to the yaw field before accepting a zero angular rate measurement.
// Evidence can veto rest, never establish it (e.g. during a visual outage).
bool ImageSupportsYaw(const OpticalFlowResult& flow, const CameraModel& camera,
                      const Vec3d& omega_camera) {
  if (!flow.velocity_reference_ns || flow.features.size() < 15)
    return false;
  const double dt = NsToSec(flow.timestamp_ns - *flow.velocity_reference_ns);
  if (!(dt > 0. && dt <= .1))
    return false;
  const SO3d previous_from_current = SO3d::exp(omega_camera * dt);
  int usable = 0, supporting = 0;
  for (const auto& f : flow.features) {
    if (f.age < 2 || !f.LeftVelocityKnown() || !f.velocity_left.allFinite())
      continue;
    Vec3d ray;
    Vec2d previous;
    if (!camera.Unproject(f.uv_left, &ray) ||
        !camera.Project(previous_from_current * ray, &previous))
      continue;
    const Vec2d predicted = f.uv_left - previous;
    // Ignore motion below subpixel resolution. Require agreement in both
    // direction and magnitude to reduce false vetoes from moving objects.
    if (predicted.squaredNorm() < kMotionResolutionPx * kMotionResolutionPx)
      continue;
    ++usable;
    if ((f.velocity_left * dt - predicted).squaredNorm() < .5 * predicted.squaredNorm())
      ++supporting;
  }
  return usable >= 15 && supporting * 3 >= 2 * usable;
}

inline double HuberWeight(double err_norm, double delta) {
  if (err_norm <= delta) {
    return 1.0;
  }
  return delta / err_norm;
}

// Use the same pixel likelihood for LM acceptance, Schur elimination and
// square-root marginalization. The Cauchy knee scales with the observation.
struct PixelLoss {
  double delta;
  bool cauchy;

  PixelLoss(const BackendConfig& cfg, double sigma_scale)
      : delta(cfg.cauchy_scale_px > 0 ? cfg.cauchy_scale_px * std::max(1., sigma_scale)
                                      : cfg.huber_delta_px),
        cauchy(cfg.cauchy_scale_px > 0) {}

  double Cost(double norm) const {
    if (cauchy)
      return .5 * delta * delta * std::log1p(norm * norm / (delta * delta));
    const double q = std::min(norm, delta);
    return q * (norm - .5 * q);
  }

  double Weight(double norm) const {
    return cauchy ? 1. / (1. + norm * norm / (delta * delta)) : HuberWeight(norm, delta);
  }
};

// Lift the measured velocity of the host pixel into its normalized-bearing
// chart. The host's own left reprojection then has zero direct timing column.
bool LiftPixelVelocity(const CameraModel& camera, const Vec3d& ray, const Vec2d& pixel_velocity,
                       Vec3d* ray_velocity) {
  Vec2d pixel;
  Eigen::Matrix<double, 2, 3> projection;
  if (!camera.Project(ray, &pixel, &projection))
    return false;
  const auto jac = projection.leftCols<2>().fullPivLu();
  if (!jac.isInvertible())
    return false;
  const Vec2d derivative = jac.solve(pixel_velocity);
  if (!derivative.allFinite())
    return false;
  *ray_velocity = Vec3d(derivative.x(), derivative.y(), 0.0);
  return true;
}

}  // namespace

SlidingWindowSmoother::SlidingWindowSmoother(const BackendConfig& backend_cfg,
                                             const StereoRigConfig& rig_cfg,
                                             const ImuNoiseConfig& imu_cfg)
    : backend_cfg_(backend_cfg),
      rig_cfg_(rig_cfg),
      imu_cfg_(imu_cfg),
      cam_left_(CameraModel::Create(rig_cfg.left)),
      cam_right_(CameraModel::Create(rig_cfg.right)) {
  if (backend_cfg_.estimate_td || backend_cfg_.fej)
    backend_cfg_.inverse_depth = true;
  if (backend_cfg_.optimize_host_bearing &&
      (!backend_cfg_.inverse_depth || backend_cfg_.estimate_td))
    throw std::invalid_argument("Free host bearing requires inverse depth and fixed time offset");
  if (backend_cfg_.coupled_static_prior && (!backend_cfg_.use_imu || !backend_cfg_.fej))
    throw std::invalid_argument("Coupled static prior requires IMU and FEJ");
  if (backend_cfg_.conditional_marginalization &&
      (!backend_cfg_.inverse_depth || backend_cfg_.estimate_td ||
       rig_cfg_.left.line_readout_time_s > 0 || rig_cfg_.right.line_readout_time_s > 0))
    throw std::invalid_argument(
        "Conditional marginalization requires inverse depth, fixed timing "
        "and global shutters");
  if (backend_cfg_.guard_longitudinal_revision &&
      (!backend_cfg_.inverse_depth || !(backend_cfg_.pixel_noise_sigma > 0.) ||
       !std::isfinite(backend_cfg_.pixel_noise_sigma)))
    throw std::invalid_argument(
        "Longitudinal revision guard requires inverse depth and positive finite pixel noise");
  const double max_height_gain = backend_cfg_.weight_height_by_excitation ? 2. : 1.;
  if (!(backend_cfg_.height_revision_gain >= 0. &&
        backend_cfg_.height_revision_gain <= max_height_gain) ||
      !(backend_cfg_.scale_revision_gain >= 0. && backend_cfg_.scale_revision_gain <= 1.) ||
      !std::isfinite(backend_cfg_.gravity_alignment_sigma_mps2) ||
      (backend_cfg_.gravity_alignment_sigma_mps2 != 0. &&
       backend_cfg_.gravity_alignment_sigma_mps2 < 1e-4))
    throw std::invalid_argument("Invalid gravity uncertainty or window revision gain");
  const int support = backend_cfg_.min_rehost_keyframes;
  if (!(backend_cfg_.depth_uncertainty_gain >= 0.) ||
      !std::isfinite(backend_cfg_.depth_uncertainty_gain))
    throw std::invalid_argument("backend.depth_uncertainty_gain must be finite and non-negative");
  if (support && (support < 3 || support > backend_cfg_.window_size))
    throw std::invalid_argument("backend.min_rehost_keyframes must be zero or in [3, window_size]");
  if (support && (!backend_cfg_.inverse_depth || backend_cfg_.estimate_td ||
                  rig_cfg_.left.line_readout_time_s != 0. ||
                  rig_cfg_.right.line_readout_time_s != 0.))
    throw std::invalid_argument(
        "Track retention requires inverse depth and fixed global shutter timing");
  if (!(backend_cfg_.cauchy_scale_px >= 0.) || !std::isfinite(backend_cfg_.cauchy_scale_px))
    throw std::invalid_argument("backend.cauchy_scale_px must be finite and non-negative");
  if (backend_cfg_.inverse_depth)
    backend_cfg_.enable_lm = true;
}

void SlidingWindowSmoother::Reset() {
  initialized_ = false;
  stationary_observations_.reset();
  td_delta_ = prior_td_ = 0.0;
  last_was_non_kf_ = false;
  low_vision_streak_ = 0;
  imu_quiet_streak_ = 0;
  // Keep FrameId strictly monotonic across re-initialization segments so PoseGraph / LoopClosure
  // never experience keyframe ID collisions between Segment 0 and Segment 1+.
  if (next_frame_id_ > 1) {
    next_frame_id_ += 100;
  } else {
    next_frame_id_ = 1;
  }
  window_.clear();
  imu_since_last_kf_.clear();
  recent_imu_.clear();
  landmarks_.clear();
  prior_sqrt_info_.resize(0, 0);
  prior_residual_.resize(0);
  prior_lin_poses_.clear();
  prior_lin_vels_.clear();
  prior_lin_biases_.clear();
  prior_kf_ids_.clear();
  pending_snapshot_.reset();
  has_pending_commit_ = false;
  pending_is_kf_ = false;
  latest_point_info_min_eig_ = 1e6;
  td_absorb_streak_ = 0;
  pending_td_absorb_ = 0.0;
  pending_gauge_shift_.setZero();
}

void SlidingWindowSmoother::Initialize(TimestampNs timestamp_ns, const SO3d& r_w_b,
                                       const ImuBias& bias, const OpticalFlowResult& first_flow,
                                       const Vec3d& velocity_w_init, bool from_motion,
                                       bool quiet_translation) {
  Reset();
  init_bias_ = bias;

  KeyframeState kf;
  kf.id = next_frame_id_++;
  kf.exposure_ns = kf.timestamp_ns = timestamp_ns;
  kf.velocity_reference_ns = first_flow.velocity_reference_ns;
  kf.t_w_b = SE3d(r_w_b, Vec3d::Zero());
  kf.velocity_w = velocity_w_init;
  kf.bias = bias;
  kf.is_stationary = !from_motion;
  if (quiet_translation)
    kf.stereo_motion = StereoMotion::kTranslation;
  for (const auto& f : first_flow.features) {
    kf.observations[f.id] = BackendObservation(f);
  }

  window_.push_back(std::move(kf));
  TriangulateNewLandmarks(window_.back());

  // Gauge-fixing prior on the initial keyframe: tight position & yaw, moderate roll/pitch/vel/bias.
  prior_sqrt_info_ = Eigen::MatrixXd::Zero(kStateDim, kStateDim);
  prior_sqrt_info_.block<3, 3>(0, 0) = Mat3d::Identity() * 1e3;  // Initial position origin
  prior_sqrt_info_.block<3, 3>(3, 3) = Mat3d::Identity() * 1e2;  // Initial attitude
  prior_sqrt_info_.block<3, 3>(6, 6) =
      Mat3d::Identity() * (from_motion ? 2.0 : 10.0);  // Initial velocity
  prior_sqrt_info_.block<3, 3>(9, 9) = Mat3d::Identity() * 20.0;  // Initial gyro bias
  prior_sqrt_info_.block<3, 3>(12, 12) =
      Mat3d::Identity() * 5.0;  // Initial accel bias anchored around observed static init_bias_
  if (backend_cfg_.fej) {
    const Vec3d axis = window_.front().t_w_b.so3().inverse() * Vec3d::UnitZ();
    prior_sqrt_info_.block<3, 3>(0, 0).setZero();
    prior_sqrt_info_.block<3, 3>(3, 3) = 100.0 * (Mat3d::Identity() - axis * axis.transpose());
    auto& first = window_.front();
    first.frozen = KeyframeState::Point{first.t_w_b, first.velocity_w, first.bias};
  }
  ApplyGravityPrior(from_motion);
  if (quiet_translation) {
    // Attitude and angular-rate bias came from a quiet interval, not PnP.
    // The fit observes a metric velocity, not a zero-velocity constraint.
    prior_sqrt_info_.block<3, 3>(6, 6) = Mat3d::Identity() * 50.;
    prior_sqrt_info_.block<3, 3>(9, 9) = Mat3d::Identity() * 500.;
  }
  prior_residual_ = Eigen::VectorXd::Zero(kStateDim);
  prior_lin_poses_ = {window_.front().t_w_b};
  prior_lin_vels_ = {window_.front().velocity_w};
  prior_lin_biases_ = {window_.front().bias};
  prior_kf_ids_ = {window_.front().id};

  initialized_ = true;
}

SlidingWindowSmoother::RowPoseEval SlidingWindowSmoother::EvalRollingShutterRowPose(
    int kf_idx, double v_px, const CameraIntrinsics& intr, bool use_jac_point) const {
  const auto& kf = window_[static_cast<size_t>(kf_idx)];
  const SE3d& pose_k = use_jac_point ? kf.PoseJac() : kf.t_w_b;
  RowPoseEval out;
  out.t_w_b = pose_k;
  out.idx_a = kf_idx;
  out.idx_b = kf_idx;
  out.w_a = 1.0;
  out.w_b = 0.0;
  if (intr.line_readout_time_s <= 0.0 || intr.height <= 1) {
    return out;
  }

  const double v_mid = 0.5 * static_cast<double>(intr.height - 1);
  const double dt_row = std::clamp((v_px - v_mid) * intr.line_readout_time_s, -0.08, 0.08);
  if (std::abs(dt_row) < 1e-7) {
    return out;
  }

  const int n_kf = static_cast<int>(window_.size());
  // Piecewise-linear SE(3) interpolation between adjacent window keyframes (FAST-LIVO-RS),
  // distributing pose Jacobians to both segment endpoints with weights (1 - alpha, alpha).
  if (dt_row < 0.0 && kf_idx > 0) {
    const auto& kf_prev = window_[static_cast<size_t>(kf_idx - 1)];
    const double dt_seg = NsToSec(kf.timestamp_ns - kf_prev.timestamp_ns);
    if (dt_seg > 1e-5 && dt_seg <= 0.5 && -dt_row <= dt_seg) {
      const double alpha = std::clamp(1.0 + dt_row / dt_seg, 0.0, 1.0);
      const SE3d& pa = use_jac_point ? kf_prev.PoseJac() : kf_prev.t_w_b;
      const SE3d& pb = pose_k;
      const Vec3d p_row = (1.0 - alpha) * pa.translation() + alpha * pb.translation();
      const Vec3d phi = (pa.so3().inverse() * pb.so3()).log();
      const SO3d r_row = pa.so3() * SO3d::exp(alpha * phi);
      out.t_w_b = SE3d(r_row, p_row);
      out.idx_a = kf_idx - 1;
      out.idx_b = kf_idx;
      out.w_a = 1.0 - alpha;
      out.w_b = alpha;
      out.r_row_to_a = (r_row.inverse() * pa.so3()).matrix();
      out.r_row_to_b = (r_row.inverse() * pb.so3()).matrix();
      return out;
    }
  } else if (dt_row > 0.0 && kf_idx + 1 < n_kf) {
    const auto& kf_next = window_[static_cast<size_t>(kf_idx + 1)];
    const double dt_seg = NsToSec(kf_next.timestamp_ns - kf.timestamp_ns);
    if (dt_seg > 1e-5 && dt_seg <= 0.5 && dt_row <= dt_seg) {
      const double alpha = std::clamp(dt_row / dt_seg, 0.0, 1.0);
      const SE3d& pa = pose_k;
      const SE3d& pb = use_jac_point ? kf_next.PoseJac() : kf_next.t_w_b;
      const Vec3d p_row = (1.0 - alpha) * pa.translation() + alpha * pb.translation();
      const Vec3d phi = (pa.so3().inverse() * pb.so3()).log();
      const SO3d r_row = pa.so3() * SO3d::exp(alpha * phi);
      out.t_w_b = SE3d(r_row, p_row);
      out.idx_a = kf_idx;
      out.idx_b = kf_idx + 1;
      out.w_a = 1.0 - alpha;
      out.w_b = alpha;
      out.r_row_to_a = (r_row.inverse() * pa.so3()).matrix();
      out.r_row_to_b = (r_row.inverse() * pb.so3()).matrix();
      return out;
    }
  }

  // Window boundary fallback (newest frame dt_row > 0 or oldest frame dt_row < 0):
  // constant-twist IMU extrapolation anchored at keyframe k.
  const Vec3d& vel_k = use_jac_point ? kf.VelocityJac() : kf.velocity_w;
  const Vec3d p_row = pose_k.translation() + vel_k * dt_row;
  const SO3d r_row = pose_k.so3() * SO3d::exp(kf.omega_b * dt_row);
  out.t_w_b = SE3d(r_row, p_row);
  out.r_row_to_a = (r_row.inverse() * pose_k.so3()).matrix();
  return out;
}

bool SlidingWindowSmoother::ProjectRollingShutter(int kf_idx, const Vec3d& p_w,
                                                  const CameraModel& cam, const SE3d& t_b_c,
                                                  const CameraIntrinsics& intr,
                                                  Vec2d* uv_out) const {
  if (intr.line_readout_time_s <= 0.0) {
    const SE3d t_w_c = window_[static_cast<size_t>(kf_idx)].t_w_b * t_b_c;
    const Vec3d p_c = t_w_c.inverse() * p_w;
    return p_c.z() > 0.05 && cam.Project(p_c, uv_out);
  }

  // FAST-LIVO-RS fixed-point iteration solving v = pi_y(T_row(v)^{-1} p_w).
  double v = 0.5 * static_cast<double>(intr.height - 1);
  Vec2d uv = Vec2d::Zero();
  for (int iter = 0; iter < 4; ++iter) {
    const RowPoseEval rp = EvalRollingShutterRowPose(kf_idx, v, intr, false);
    const SE3d t_w_c = rp.t_w_b * t_b_c;
    const Vec3d p_c = t_w_c.inverse() * p_w;
    if (p_c.z() <= 0.05 || !cam.Project(p_c, &uv)) {
      return false;
    }
    if (std::abs(uv.y() - v) < 1e-3) {
      break;
    }
    v = std::clamp(uv.y(), 0.0, static_cast<double>(intr.height - 1));
  }
  *uv_out = uv;
  return true;
}

bool SlidingWindowSmoother::TriangulateStereo(const SE3d& t_w_b_left, const SE3d& t_w_b_right,
                                              const TrackedFeature& feat, Vec3d* p_w,
                                              double* depth_out) const {
  if (!feat.has_right) {
    return false;
  }
  Vec3d b0 = Vec3d::Zero();
  Vec3d b1 = Vec3d::Zero();
  const Vec2d left = feat.uv_left + feat.velocity_left * td_delta_;
  const Vec2d right = feat.uv_right + feat.velocity_right * td_delta_;
  if (!cam_left_->Unproject(left, &b0) || !cam_right_->Unproject(right, &b1)) {
    return false;
  }

  const SE3d t_w_c0 = t_w_b_left * rig_cfg_.t_b_c0;
  const SE3d t_w_c1 = t_w_b_right * rig_cfg_.t_b_c1;
  const Vec3d o0 = t_w_c0.translation();
  const Vec3d o1 = t_w_c1.translation();
  const Vec3d d0 = t_w_c0.so3() * b0;
  const Vec3d d1 = t_w_c1.so3() * b1;

  // Closest point between two rays o0 + s0 * d0 and o1 + s1 * d1.
  const double a = d0.dot(d0);
  const double b = d0.dot(d1);
  const double c = d1.dot(d1);
  const Vec3d w0 = o0 - o1;
  const double d = d0.dot(w0);
  const double e = d1.dot(w0);
  const double denom = a * c - b * b;
  if (denom < (backend_cfg_.inverse_depth ? 1e-12 : 1e-6)) {
    return false;
  }

  const double s0 = (b * e - c * d) / denom;
  const double s1 = (a * e - b * d) / denom;
  if (s0 < 0.15 || s0 > (backend_cfg_.inverse_depth ? 1e5 : 35.) || s1 < 0.15 ||
      s1 > (backend_cfg_.inverse_depth ? 1e5 : 35.)) {
    return false;
  }

  const Vec3d p0 = o0 + s0 * d0;
  const Vec3d p1 = o1 + s1 * d1;
  const Vec3d mid = 0.5 * (p0 + p1);

  // Verify reprojection error on both stereo views.
  const Vec3d pc0 = t_w_c0.inverse() * mid;
  const Vec3d pc1 = t_w_c1.inverse() * mid;
  Vec2d uv0;
  Vec2d uv1;
  if (!cam_left_->Project(pc0, &uv0) || !cam_right_->Project(pc1, &uv1)) {
    return false;
  }
  if ((uv0 - left).norm() > 3.5 || (uv1 - right).norm() > 3.5) {
    return false;
  }

  *p_w = mid;
  if (depth_out != nullptr) {
    *depth_out = s0;
  }
  return true;
}

bool SlidingWindowSmoother::TriangulateMultiView(FeatureId fid, Vec3d* p_w) const {
  struct ViewRay {
    SE3d t_w_c0;
    Vec3d origin;
    Vec3d dir;
    Vec2d uv;
  };
  std::vector<ViewRay> views;
  views.reserve(window_.size());

  for (size_t i = 0; i < window_.size(); ++i) {
    const auto& kf = window_[i];
    const auto it = kf.observations.find(fid);
    if (it == kf.observations.end()) {
      continue;
    }
    Vec3d b0 = Vec3d::Zero();
    const Vec2d pixel = it->second.uv_left + it->second.velocity_left * td_delta_;
    if (!cam_left_->Unproject(pixel, &b0)) {
      continue;
    }
    const RowPoseEval rp =
        EvalRollingShutterRowPose(static_cast<int>(i), pixel.y(), rig_cfg_.left, false);
    const SE3d t_w_c0 = rp.t_w_b * rig_cfg_.t_b_c0;
    views.push_back(
        {t_w_c0, t_w_c0.translation(), (t_w_c0.so3() * b0).normalized(), pixel});
  }
  if (views.size() < 2) {
    return false;
  }

  // Select the pair of views with maximum angular parallax (and adequate motion baseline).
  int best_i = -1;
  int best_j = -1;
  double best_sin_parallax =
      backend_cfg_.inverse_depth ? 1e-5 : 0.022;  // ~1.25 deg minimum parallax
  for (size_t i = 0; i < views.size(); ++i) {
    for (size_t j = i + 1; j < views.size(); ++j) {
      const double baseline = (views[j].origin - views[i].origin).norm();
      if (baseline < 0.08) {
        continue;
      }
      const double sin_p = views[i].dir.cross(views[j].dir).norm();
      if (sin_p > best_sin_parallax) {
        best_sin_parallax = sin_p;
        best_i = static_cast<int>(i);
        best_j = static_cast<int>(j);
      }
    }
  }
  if (best_i < 0) {
    return false;
  }

  const auto& va = views[static_cast<size_t>(best_i)];
  const auto& vb = views[static_cast<size_t>(best_j)];
  const double a = va.dir.dot(va.dir);
  const double b = va.dir.dot(vb.dir);
  const double c = vb.dir.dot(vb.dir);
  const Vec3d w0 = va.origin - vb.origin;
  const double d = va.dir.dot(w0);
  const double e = vb.dir.dot(w0);
  const double denom = a * c - b * b;
  if (denom < (backend_cfg_.inverse_depth ? 1e-12 : 1e-6)) {
    return false;
  }

  const double sa = (b * e - c * d) / denom;
  const double sb = (a * e - b * d) / denom;
  if (sa < 0.25 || sa > (backend_cfg_.inverse_depth ? 1e5 : 120.) || sb < 0.25 ||
      sb > (backend_cfg_.inverse_depth ? 1e5 : 120.)) {
    return false;
  }

  const Vec3d pa = va.origin + sa * va.dir;
  const Vec3d pb = vb.origin + sb * vb.dir;
  if ((pa - pb).norm() > 0.08 * std::min(sa, sb)) {
    return false;
  }
  const Vec3d mid = 0.5 * (pa + pb);

  // Verify reprojection consistency across all observing keyframes in the window.
  int consistent = 0;
  for (const auto& v : views) {
    const Vec3d pc = v.t_w_c0.inverse() * mid;
    Vec2d uv_proj;
    if (!cam_left_->Project(pc, &uv_proj)) {
      return false;
    }
    if ((uv_proj - v.uv).norm() <= 3.5) {
      ++consistent;
    }
  }
  if (consistent < 2) {
    return false;
  }

  *p_w = mid;
  return true;
}

Vec3d SlidingWindowSmoother::WorldPoint(const Landmark& lm, double td) const {
  if (!lm.host)
    return lm.p_w;
  for (const auto& host : window_)
    if (host.id == lm.host)
      return (host.t_w_b * rig_cfg_.t_b_c0) *
             ((lm.ray + lm.ray_velocity * (td - lm.ray_td)) / lm.rho);
  throw std::logic_error("Missing active landmark host");
}

Vec3d SlidingWindowSmoother::InitialHostBearing(FeatureId id, const SE3d& host_camera,
                                                const Vec3d& local, bool correct_time) const {
  Vec3d bearing = local / local.z();
  // Initialize both scalar and free-bearing landmarks by estimating both
  // angular coordinates from all observations at its triangulated host depth.
  Eigen::Matrix2d angular_hessian = Eigen::Matrix2d::Zero();
  Vec2d angular_gradient = Vec2d::Zero();
  for (const auto& frame : window_) {
    const auto observation = frame.observations.find(id);
    if (observation == frame.observations.end())
      continue;
    auto accumulate = [&](const CameraModel& camera, const SE3d& extr, const Vec2d& pixel,
                          const Vec2d& velocity, double sigma_scale, const Vec3d& cov) {
      const SE3d relative = (frame.t_w_b * extr).inverse() * host_camera;
      const Vec3d scaled = relative.so3() * bearing + relative.translation() / local.z();
      Eigen::Matrix<double, 2, 3> projection;
      Vec2d predicted;
      if (!camera.Project(scaled, &predicted, &projection))
        return;
      Vec2d residual = predicted - pixel;
      if (correct_time)
        residual -= velocity * td_delta_;
      if (!cov.isZero(0)) {
        const Mat2d w =
            PatchWhitener(cov, backend_cfg_.pixel_noise_sigma * std::max(1., sigma_scale));
        residual = w * residual;
        projection = w * projection;
      }
      const Eigen::Matrix2d jac = projection * relative.rotationMatrix().leftCols<2>();
      const double scale = backend_cfg_.cauchy_scale_px > 0 ? std::max(1., sigma_scale) : 1.;
      const double weight =
          PixelLoss(backend_cfg_, scale).Weight(residual.norm()) / (scale * scale);
      angular_hessian += weight * jac.transpose() * jac;
      angular_gradient += weight * jac.transpose() * residual;
    };
    accumulate(*cam_left_, rig_cfg_.t_b_c0, observation->second.uv_left,
               observation->second.velocity_left, observation->second.obs_sigma_scale,
               observation->second.left_cov_px2);
    if (observation->second.has_right)
      accumulate(*cam_right_, rig_cfg_.t_b_c1, observation->second.uv_right,
                 observation->second.velocity_right, observation->second.RightSigmaScale(),
                 observation->second.right_cov_px2);
  }
  Eigen::LDLT<Eigen::Matrix2d> solver(angular_hessian);
  if (solver.info() == Eigen::Success && solver.isPositive()) {
    const Vec2d correction = solver.solve(angular_gradient);
    if (correction.allFinite())
      bearing.head<2>() -= correction;

  }
  return bearing;
}

// Finalize a previous endpoint once its next camera image arrives. A centered
// difference at an interior exposure avoids using that noisy pixel as both
// the observation and its own timing derivative.
void SlidingWindowSmoother::CompleteObservationVelocities() {
  const auto& current = window_.back();
  if (window_.size() < 2 || last_was_non_kf_)
    return;
  auto& previous = window_[window_.size() - 2];
  if (previous.exposure_ns != previous.timestamp_ns ||
      (current.velocity_reference_ns && *current.velocity_reference_ns != previous.exposure_ns))
    return;
  const double dt = NsToSec(current.exposure_ns - previous.exposure_ns);
  if (dt <= 0.0)
    return;
  const double backward_dt = previous.velocity_reference_ns
                                 ? NsToSec(previous.exposure_ns - *previous.velocity_reference_ns)
                                 : 0.0;
  const bool center = current.velocity_reference_ns && backward_dt > 0.0 && !previous.frozen;
  for (const auto& [id, obs] : current.observations) {
    auto found = previous.observations.find(id);
    if (found == previous.observations.end())
      continue;
    auto& prior = found->second;
    auto complete = [&](bool known, const Vec2d& displacement, Vec2d& velocity, bool& valid) {
      if (known && !center)
        return false;
      const Vec2d forward = displacement / dt;
      if (known)
        velocity += (forward - velocity) * (backward_dt / (backward_dt + dt));
      else
        velocity = forward;
      valid = true;
      return true;
    };
    if (obs.LeftVelocityKnown() && complete(prior.LeftVelocityKnown(), obs.uv_left - prior.uv_left,
                                            prior.velocity_left, prior.has_left_velocity)) {
      auto it = landmarks_.find(id);
      if (it != landmarks_.end() && !it->second.marginalized && it->second.host == previous.id) {
        auto& lm = it->second;
        Vec3d slope = Vec3d::Zero();
        const Vec3d nominal = lm.ray - lm.ray_velocity * lm.ray_td;
        if (LiftPixelVelocity(*cam_left_, nominal, prior.velocity_left, &slope)) {
          lm.ray = nominal;
          lm.ray_td = 0.0;
          lm.ray_velocity = slope;
          lm.timed_ray = true;
        }
      }
    }
    if (obs.has_right && prior.has_right && obs.RightVelocityKnown())
      complete(prior.RightVelocityKnown(), obs.uv_right - prior.uv_right, prior.velocity_right,
               prior.has_right_velocity);
  }
}

// Before the first motion there is one pose, no visual marginal prior and
// no earlier observer. Rebuild its stereo reference at the last exposure
// before IMU propagation resumes. Established window landmarks retain their
// original exposure and are never replaced by a later stationary image.
void SlidingWindowSmoother::RefreshStationaryAnchor() {
  if (!stationary_observations_)
    return;
  auto& anchor = window_.back();
  anchor.observations.clear();
  // Preserve the endpoint derivatives measured at this exposure. The
  // stationary detector can remain engaged during the beginning of motion.
  for (const auto& feature : *stationary_observations_)
    anchor.observations.emplace(feature.id, BackendObservation(feature));
  stationary_observations_.reset();
  anchor.exposure_ns = anchor.timestamp_ns;
  // This is still the same inertial state. Keep its first-estimate
  // Jacobian point when replacing the stereo observations.
  landmarks_.clear();
  TriangulateNewLandmarks(anchor);
}

bool SlidingWindowSmoother::SetHost(Landmark& lm, const Vec3d& world, FrameId exclude,
                                    bool initial) {
  Vec3d world_velocity = Vec3d::Zero();
  if (backend_cfg_.estimate_td && !initial) {
    const auto old_host = std::find_if(window_.begin(), window_.end(),
                                       [&](const auto& state) { return state.id == lm.host; });
    if (old_host == window_.end())
      return false;
    world_velocity = (old_host->t_w_b * rig_cfg_.t_b_c0).so3() * (lm.ray_velocity / lm.rho);
  }
  for (const auto& host : window_) {
    if (host.id == exclude || !host.observations.contains(lm.id))
      continue;
    const SE3d host_camera = host.t_w_b * rig_cfg_.t_b_c0;
    const Vec3d local = host_camera.inverse() * world;
    if (!local.allFinite() || !(local.z() >= 0.2 && local.z() <= 1e4))
      continue;
    if (initial)
      lm.timed_ray = backend_cfg_.estimate_td && host.observations.at(lm.id).LeftVelocityKnown();
    lm.ray_velocity.setZero();
    lm.ray = initial ? InitialHostBearing(lm.id, host_camera, local, lm.timed_ray)
                     : Vec3d(local / local.z());
    if (initial && lm.timed_ray)
      lm.timed_ray = LiftPixelVelocity(*cam_left_, lm.ray,
                                       host.observations.at(lm.id).velocity_left, &lm.ray_velocity);
    if (backend_cfg_.estimate_td && !initial) {
      // Preserve the transverse timing derivative when changing coordinates.
      // Its longitudinal component belongs to the new free depth coordinate.
      const Vec3d velocity = host_camera.so3().inverse() * world_velocity;
      lm.ray_velocity = (velocity - lm.ray * velocity.z()) / local.z();
    }
    // Transport the frozen point separately from the current estimate.
    // Mixing the two charts injects apparent motion when the host changes.
    Vec3d first = local;
    if (!initial && backend_cfg_.fej && backend_cfg_.min_rehost_keyframes &&
        lm.host == window_.front().id) {
      const auto old = std::find_if(window_.begin(), window_.end(),
                                    [&](const auto& kf) { return kf.id == lm.host; });
      if (old == window_.end())
        return false;
      const Vec3d first_world = (old->PoseJac() * rig_cfg_.t_b_c0) * (lm.ray_fej / lm.rho_fej);
      first = (host.PoseJac() * rig_cfg_.t_b_c0).inverse() * first_world;
      if (!first.allFinite() || first.z() < .2)
        return false;
    }
    lm.host = host.id;
    lm.ray_td = td_delta_;

    // The marginal prior contains poses and inertial states. A retained track
    // gets its first local inverse-depth estimate in the new host coordinates.
    lm.rho = 1.0 / local.z();
    lm.rho_fej = 1.0 / first.z();
    lm.ray_fej = initial ? lm.ray : Vec3d(first / first.z());
    return true;
  }
  return false;
}

// The newest independent stereo pair can seed the next segment of the
// same track. Exclude it from the outgoing factor before forming the prior.
bool SlidingWindowSmoother::ReserveLatestStereo(const Landmark& landmark) const {
  const auto& latest = window_.back();
  const auto obs = latest.observations.find(landmark.id);
  return latest.id != landmark.host && obs != latest.observations.end() && obs->second.has_right;
}

void SlidingWindowSmoother::EliminatePoint(FeatureId fid, const Vec3d& origin, const Mat3d& h_ll,
                                           const Vec3d& b_l,
                                           std::vector<PoseCrossBlock> pose_blocks,
                                           Eigen::MatrixXd& h, Eigen::VectorXd& b,
                                           std::vector<LandmarkStep>* steps) {
  const Eigen::LDLT<Mat3d> ldlt(h_ll);
  if (ldlt.info() != Eigen::Success) {
    return;
  }
  const Mat3d h_ll_inv = ldlt.solve(Mat3d::Identity());
  const Vec3d h_ll_inv_bl = h_ll_inv * b_l;

  for (size_t a = 0; a < pose_blocks.size(); ++a) {
    const int oa = pose_blocks[a].kf_idx * kStateDim;
    b.segment<6>(oa) -= pose_blocks[a].h_pl * h_ll_inv_bl;
    const Eigen::Matrix<double, 6, 3> h_pl_inv = pose_blocks[a].h_pl * h_ll_inv;
    for (size_t c = 0; c < pose_blocks.size(); ++c) {
      const int oc = pose_blocks[c].kf_idx * kStateDim;
      h.block<6, 6>(oa, oc) -= h_pl_inv * pose_blocks[c].h_pl.transpose();
    }
  }
  if (steps)
    steps->push_back({fid, origin, h_ll_inv, b_l, std::move(pose_blocks), {}});
}

// One LM iteration, fixed gate and linearization point. Damping changes
// the scalar depth curvature, so a rejected step cannot reuse the reduced
// system directly. Replay the same row order, including same-frame stereo
// contributions, to avoid roundoff changes in subsequent LM decisions.
struct SlidingWindowSmoother::RetryCache {
  using Jacobian = Eigen::Matrix<double, 2, 6>;
  struct Row {
    int host, target;
    double weight, depth_energy;
    Vec2d error;
    Jacobian jh, jt;
  };
  // Observation membership is constant for one OptimizeLm call. Only camera
  // poses (including the FEJ poses) must be refreshed for each evaluation.
  struct ObsRef {
    int kf_idx;
    const TrackedFeature* feat;
  };
  using Groups = std::unordered_map<FeatureId, std::vector<ObsRef>>;
  Groups groups;
  struct StereoPose {
    SE3d left, right, left_jac, right_jac;
  };
  std::vector<StereoPose> cameras;
  std::vector<Row> rows;
  std::vector<size_t> ends;
  Eigen::MatrixXd initial_h;
  Eigen::VectorXd initial_b;

  void Begin(const Eigen::MatrixXd& h, const Eigen::VectorXd& b) {
    initial_h = h;
    initial_b = b;
    rows.clear();
    ends.clear();
  }

  void Reduce(double damping, std::vector<LandmarkStep>& steps, Eigen::MatrixXd& hessian,
              Eigen::VectorXd& gradient) const {
    Eigen::MatrixXd h = initial_h;
    gradient = initial_b;
    size_t index = 0;
    for (size_t point = 0; point < steps.size(); ++point) {
      auto& step = steps[point];
      double curvature = 1.e-9 + damping;
      while (index < ends[point]) {
        const auto& r = rows[index++];
        h.block<6, 6>(r.host, r.host) += r.weight * r.jh.transpose() * r.jh;
        gradient.segment<6>(r.host) += r.weight * r.jh.transpose() * r.error;
        const Mat6d off = r.weight * r.jh.transpose() * r.jt;
        h.block<6, 6>(r.target, r.target) += r.weight * r.jt.transpose() * r.jt;
        h.block<6, 6>(r.host, r.target) += off;
        h.block<6, 6>(r.target, r.host) += off.transpose();
        gradient.segment<6>(r.target) += r.weight * r.jt.transpose() * r.error;
        curvature += r.depth_energy;
      }
      const double inverse = 1.0 / curvature;
      step.inverse = Mat3d::Identity() * inverse;
      const auto& cross = step.scalar_cross;
      gradient -= cross * (inverse * step.gradient.x());
      for (int col = 0; col < cross.size(); ++col)
        if (cross[col] != 0)
          h.col(col) -= cross * (inverse * cross[col]);
    }
    hessian = 0.5 * (h + h.transpose());
  }
};


double SlidingWindowSmoother::HostedFactor(const Landmark& lm, double gate, Eigen::MatrixXd* h,
                                           Eigen::VectorXd* b, std::vector<LandmarkStep>* steps,
                                           double damping, bool reserve_latest, RetryCache* cache) const {
  const auto host_it = std::find_if(window_.begin(), window_.end(),
                                    [&](const auto& state) { return state.id == lm.host; });
  if (host_it == window_.end())
    throw std::logic_error("Missing inverse-depth host");
  const int host_offset = (host_it - window_.begin()) * kStateDim;
  const int size = window_.size() * kStateDim + backend_cfg_.estimate_td;
  Eigen::VectorXd cross;
  const bool free_ray = backend_cfg_.optimize_host_bearing;
  Mat3d h_ll = Mat3d::Identity() * (1.e-9 + damping);
  Vec3d b_l = Vec3d::Zero();
  std::vector<PoseCrossBlock> blocks;
  if (h && !free_ray)
    cross = Eigen::VectorXd::Zero(size);
  if (h && free_ray)
    blocks.reserve(window_.size());
  double curvature = 1e-9 + damping, gradient = 0, cost = 0;
  const double invvar = 1.0 / std::pow(backend_cfg_.pixel_noise_sigma, 2);
  const Vec3d& first_ray = (backend_cfg_.min_rehost_keyframes || backend_cfg_.optimize_host_bearing)
                               ? lm.ray_fej
                               : lm.ray;
  const double rho_j = backend_cfg_.fej && host_it->frozen ? lm.rho_fej : lm.rho;
  const auto& extr = rig_cfg_.t_b_c0;
  const Vec3d nominal_ray = lm.ray - lm.ray_velocity * lm.ray_td;
  const Vec3d ray_current = nominal_ray + lm.ray_velocity * td_delta_;

  const size_t count = window_.size() - static_cast<size_t>(reserve_latest);
  for (size_t index = 0; index < count; ++index) {
    const auto& target = window_[index];
    const auto found = target.observations.find(lm.id);
    if (found == target.observations.end())
      continue;
    auto camera_factor = [&](bool left, const CameraModel& camera, const CameraIntrinsics& intr,
                             const SE3d& camera_extr, const Vec2d& uv, const Vec2d& velocity,
                             bool velocity_known, double sigma_scale, const Vec3d& cov) {
      const double obs_invvar = invvar / std::pow(std::max(1.0, sigma_scale), 2);
      const bool timed = backend_cfg_.estimate_td && lm.timed_ray && velocity_known;
      const Vec3d observed_ray = timed ? ray_current : nominal_ray;
      const Vec3d host_scaled = extr.so3() * observed_ray + lm.rho * extr.translation();
      const RowPoseEval rp =
          EvalRollingShutterRowPose(static_cast<int>(index), uv.y(), intr, false);
      const auto target_cam =
          cache ? (left ? cache->cameras[index].left : cache->cameras[index].right)
                : rp.t_w_b * camera_extr;
      const Vec3d scaled = target_cam.so3().inverse() *
                           (host_it->t_w_b.so3() * host_scaled +
                            lm.rho * (host_it->t_w_b.translation() - target_cam.translation()));
      Vec2d predicted;
      const bool visible = camera.Project(scaled, &predicted);
      Vec2d error = Vec2d::Zero();
      if (visible)
        error = predicted - uv - velocity * (timed ? td_delta_ : 0.0);
      const Mat2d w =
          PatchWhitener(cov, backend_cfg_.pixel_noise_sigma * std::max(1., sigma_scale));
      if (!cov.isZero(0))
        error = w * error;
      const double norm = visible ? error.norm() : gate;
      const PixelLoss loss(backend_cfg_, sigma_scale);
      cost += obs_invvar * loss.Cost(std::min(norm, gate));
      if (!h || !visible || norm > gate)
        return;
      const Vec3d host_j =
          extr.so3() * (backend_cfg_.fej && host_it->frozen ? first_ray : observed_ray) +
          rho_j * extr.translation();
      const SE3d& host_pose = host_it->PoseJac();
      const RowPoseEval rp_j =
          EvalRollingShutterRowPose(static_cast<int>(index), uv.y(), intr, true);
      const SE3d& target_pose = rp_j.t_w_b;
      const auto target_cam_j =
          cache ? (left ? cache->cameras[index].left_jac : cache->cameras[index].right_jac)
                : target_pose * camera_extr;
      const Mat3d rot = target_cam_j.rotationMatrix().transpose();
      const Vec3d body = target_pose.so3().inverse() *
                         (host_pose.so3() * host_j +
                          rho_j * (host_pose.translation() - target_pose.translation()));
      const Vec3d local = camera_extr.so3().inverse() * (body - rho_j * camera_extr.translation());
      Eigen::Matrix<double, 2, 3> proj;
      Vec2d unused;
      if (!camera.Project(local, &unused, &proj))
        return;
      if (!cov.isZero(0))
        proj = w * proj;
      Eigen::Matrix<double, 2, 6> jhost, jtarget;
      jhost.leftCols<3>() = rho_j * proj * rot;
      jtarget.leftCols<3>() = -jhost.leftCols<3>();
      jhost.rightCols<3>() = -proj * rot * host_pose.rotationMatrix() * SO3d::hat(host_j);
      jtarget.rightCols<3>() = proj * camera_extr.rotationMatrix().transpose() * SO3d::hat(body);
      const Vec2d depth =
          proj * rot *
          ((cache ? cache->cameras[host_it - window_.begin()].left_jac : host_pose * extr)
               .translation() -
           target_cam_j.translation());
      const double weight = loss.Weight(norm) * obs_invvar;
      if (cache)
        cache->rows.push_back({host_offset, rp_j.idx_a * kStateDim, weight,
                               weight * depth.squaredNorm(), error, jhost, jtarget});

      // Parameters (bearing_x, bearing_y, rho). The host's own left
      // observation now constrains the same ray as every other view.
      Eigen::Matrix<double, 2, 3> j_l;
      if (free_ray) {
        j_l.leftCols<2>() = proj * rot * (host_pose * extr).rotationMatrix().leftCols<2>();
        j_l.col(2) = depth;
        h_ll += weight * j_l.transpose() * j_l;
        b_l += weight * j_l.transpose() * error;
      }
      auto add_cross = [&](int offset, const Eigen::Matrix<double, 2, 6>& jac) {
        if (!free_ray) {
          cross.segment<6>(offset) += weight * jac.transpose() * depth;
          return;
        }
        const int index_kf = offset / kStateDim;
        auto it = std::find_if(blocks.begin(), blocks.end(),
                               [&](const auto& p) { return p.kf_idx == index_kf; });
        if (it == blocks.end()) {
          blocks.push_back({index_kf});
          it = std::prev(blocks.end());
        }
        it->h_pl += weight * jac.transpose() * j_l;
      };
      auto add_target_block = [&](int target_idx, const Eigen::Matrix<double, 2, 6>& jt_blk) {
        const int offset = target_idx * kStateDim;
        const Eigen::Matrix<double, 6, 6> off = weight * jhost.transpose() * jt_blk;
        h->block<6, 6>(offset, offset) += weight * jt_blk.transpose() * jt_blk;
        h->block<6, 6>(host_offset, offset) += off;
        h->block<6, 6>(offset, host_offset) += off.transpose();
        b->segment<6>(offset) += weight * jt_blk.transpose() * error;
        add_cross(offset, jt_blk);
      };

      h->block<6, 6>(host_offset, host_offset) += weight * jhost.transpose() * jhost;
      b->segment<6>(host_offset) += weight * jhost.transpose() * error;
      add_cross(host_offset, jhost);

      Eigen::Matrix<double, 2, 6> jt_a = jtarget;
      Eigen::Matrix<double, 2, 6> jt_b = Eigen::Matrix<double, 2, 6>::Zero();
      const bool split_endpoints = (rp_j.w_b > 0.0 && rp_j.idx_b != rp_j.idx_a);
      if (!split_endpoints) {
        if (intr.line_readout_time_s > 0.0) {
          jt_a.rightCols<3>() = jtarget.rightCols<3>() * rp_j.r_row_to_a;
        }
        add_target_block(rp_j.idx_a, jt_a);
      } else {
        jt_a.leftCols<3>() = rp_j.w_a * jtarget.leftCols<3>();
        jt_a.rightCols<3>() = rp_j.w_a * (jtarget.rightCols<3>() * rp_j.r_row_to_a);
        jt_b.leftCols<3>() = rp_j.w_b * jtarget.leftCols<3>();
        jt_b.rightCols<3>() = rp_j.w_b * (jtarget.rightCols<3>() * rp_j.r_row_to_b);
        add_target_block(rp_j.idx_a, jt_a);
        add_target_block(rp_j.idx_b, jt_b);
        const int oa = rp_j.idx_a * kStateDim;
        const int ob = rp_j.idx_b * kStateDim;
        const Eigen::Matrix<double, 6, 6> h_ab = weight * jt_a.transpose() * jt_b;
        h->block<6, 6>(oa, ob) += h_ab;
        h->block<6, 6>(ob, oa) += h_ab.transpose();
      }

      if (timed) {
        const int time = size - 1;
        const Vec2d jt =
            proj * rot * (host_pose * extr).rotationMatrix() * lm.ray_velocity - w * velocity;
        (*h)(time, time) += weight * jt.squaredNorm();
        (*b)[time] += weight * jt.dot(error);
        cross[time] += weight * jt.dot(depth);
        auto add_time = [&](int start, const auto& jac) {
          const Vec6d mixed = weight * jac.transpose() * jt;
          h->block<6, 1>(start, time) += mixed;
          h->block<1, 6>(time, start) += mixed.transpose();
        };
        add_time(rp_j.idx_a * kStateDim, jt_a);
        if (split_endpoints) {
          add_time(rp_j.idx_b * kStateDim, jt_b);
        }
        add_time(host_offset, jhost);
      }
      gradient += weight * depth.dot(error);
      curvature += weight * depth.squaredNorm();
    };
    const auto& feature = found->second;
    const bool age_ok_for_td = feature.age >= backend_cfg_.td_min_track_age;
    camera_factor(true, *cam_left_, rig_cfg_.left, extr, feature.uv_left, feature.velocity_left,
                  age_ok_for_td && feature.LeftVelocityKnown(), feature.obs_sigma_scale,
                  feature.left_cov_px2);
    if (feature.has_right)
      camera_factor(false, *cam_right_, rig_cfg_.right, rig_cfg_.t_b_c1, feature.uv_right,
                    feature.velocity_right, age_ok_for_td && feature.RightVelocityKnown(),
                    feature.RightSigmaScale(), feature.right_cov_px2);
  }
  if (h && free_ray) {
    EliminatePoint(lm.id, Vec3d(lm.ray.x(), lm.ray.y(), lm.rho), h_ll, b_l, std::move(blocks), *h,
                   *b, steps);
  } else if (h) {
    if (cache)
      cache->ends.push_back(cache->rows.size());
    const double inverse = 1.0 / curvature;
    *b -= cross * (inverse * gradient);
    for (int col = 0; col < size; ++col)
      if (cross[col] != 0)
        h->col(col) -= cross * (inverse * cross[col]);
    if (steps)
      steps->push_back({lm.id,
                        Vec3d(lm.rho, 0, 0),
                        Mat3d::Identity() * inverse,
                        Vec3d(gradient, 0, 0),
                        {},
                        std::move(cross)});
  }
  return cost;
}

void SlidingWindowSmoother::TriangulateNewLandmarks(const KeyframeState& kf) {
  int kf_idx = -1;
  for (int i = 0; i < static_cast<int>(window_.size()); ++i) {
    if (window_[static_cast<size_t>(i)].id == kf.id) {
      kf_idx = i;
      break;
    }
  }
  for (const auto& [fid, feat] : kf.observations) {
    auto it = landmarks_.find(fid);
    if (it != landmarks_.end() &&
        (it->second.initialized || it->second.marginalized || it->second.is_dynamic)) {
      continue;
    }

    Vec3d p_stereo = Vec3d::Zero();
    double stereo_depth = 1e9;
    bool stereo_ok = false;
    if (kf_idx >= 0 &&
        (rig_cfg_.left.line_readout_time_s > 0.0 || rig_cfg_.right.line_readout_time_s > 0.0)) {
      const RowPoseEval rp_l =
          EvalRollingShutterRowPose(kf_idx, feat.uv_left.y(), rig_cfg_.left, false);
      const RowPoseEval rp_r =
          EvalRollingShutterRowPose(kf_idx, feat.uv_right.y(), rig_cfg_.right, false);
      stereo_ok = TriangulateStereo(rp_l.t_w_b, rp_r.t_w_b, feat, &p_stereo, &stereo_depth);
    } else {
      stereo_ok = TriangulateStereo(kf.t_w_b, feat, &p_stereo, &stereo_depth);
    }

    // Prefer accurate close/mid-range stereo (< 12 m); for distant or mono-only tracks, use
    // multi-view motion-baseline triangulation across the sliding window.
    Vec3d p_w = Vec3d::Zero();
    bool ok = false;
    bool used_stereo = false;
    if (stereo_ok && stereo_depth <= 12.0) {
      p_w = p_stereo;
      ok = true;
      used_stereo = true;
    } else if (TriangulateMultiView(fid, &p_w)) {
      ok = true;
    } else if (stereo_ok) {
      p_w = p_stereo;
      ok = true;
      used_stereo = true;
    }

    if (ok) {
      Landmark lm;
      lm.id = fid;
      if (backend_cfg_.inverse_depth && !SetHost(lm, p_w, 0, true))
        continue;
      lm.p_w = p_w;
      lm.initialized = true;
      lm.from_stereo = used_stereo;
      landmarks_[fid] = lm;
    }
  }
}

void SlidingWindowSmoother::RejectImuInconsistentDynamicObservations() {
  if (!backend_cfg_.use_imu || window_.size() < 2) {
    return;
  }
  auto& curr = window_.back();
  const auto& prev = window_[window_.size() - 2];

  // 1. Always drop observations belonging to landmarks already blacklisted as dynamic.
  for (auto it = curr.observations.begin(); it != curr.observations.end();) {
    const auto lm_it = landmarks_.find(it->first);
    if (lm_it != landmarks_.end() && lm_it->second.is_dynamic) {
      it = curr.observations.erase(it);
    } else {
      ++it;
    }
  }

  if (!curr.preint_from_prev) {
    return;
  }
  // Layer 0 (Vestibular Health Gate): Pause dynamic blacklisting when the IMU segment just
  // suffered high-G impact, resonance vibration, or saturation so a transiently disturbed
  // vestibular prediction never falsely blacklists static scene geometry.
  if (curr.preint_from_prev->HasShock()) {
    return;
  }
  const double dt = NsToSec(curr.timestamp_ns - prev.timestamp_ns);
  if (dt <= 0.0 || dt > 0.35 || low_vision_streak_ >= 3) {
    return;  // Only trust short-horizon IMU predictions outside visual-blackout recovery.
  }

  const double approx_f = std::max(100.0, 0.5 * (rig_cfg_.left.fx + rig_cfg_.left.fy));
  const double baseline_m =
      std::max(0.02, (rig_cfg_.t_b_c1.inverse() * rig_cfg_.t_b_c0).translation().norm());
  const double speed = prev.velocity_w.norm();

  std::vector<FeatureId> imu_inliers;
  std::vector<std::pair<FeatureId, double>> imu_outliers;
  imu_inliers.reserve(curr.observations.size());

  for (const auto& [fid, obs] : curr.observations) {
    const auto lm_it = landmarks_.find(fid);
    if (lm_it == landmarks_.end() || !lm_it->second.initialized || lm_it->second.marginalized) {
      continue;
    }
    const double td =
        (backend_cfg_.estimate_td && lm_it->second.timed_ray && obs.LeftVelocityKnown()) ? td_delta_
                                                                                         : 0.0;
    const Vec3d pw = backend_cfg_.inverse_depth ? WorldPoint(lm_it->second, td) : lm_it->second.p_w;
    const int curr_idx = static_cast<int>(window_.size()) - 1;
    const RowPoseEval rp_l =
        EvalRollingShutterRowPose(curr_idx, obs.uv_left.y(), rig_cfg_.left, false);
    const SE3d t_c0_w_row = (rp_l.t_w_b * rig_cfg_.t_b_c0).inverse();
    const Vec3d p_c = t_c0_w_row * pw;
    Vec2d uv_pred;
    if (p_c.z() <= 0.15 || !cam_left_->Project(p_c, &uv_pred)) {
      continue;
    }
    const Vec2d uv_meas = obs.uv_left + obs.velocity_left * td;
    const double err_px = (uv_pred - uv_meas).norm();

    // Layer 1 (Lateral 3D-2D Reprojection Consistency): static world landmarks follow
    // short-horizon IMU motion closely (~1-3 mm over 50 ms), whereas lateral moving objects
    // violate the IMU-predicted projection.
    const double sigma_pos_m =
        curr.is_stationary ? 0.002 : (0.0025 + 0.03 * dt + 0.01 * dt * speed);
    double gate_px = 3.5;
    if (!curr.is_stationary) {
      const double depth = std::max(0.25, p_c.z());
      gate_px = std::clamp(3.2 + approx_f * (sigma_pos_m / depth + 0.003), 4.0, 12.0);
    }

    // Layer 2 (Radial Stereo Depth-Rate Consistency along Optical Axis): catches objects
    // approaching or receding directly along the viewing ray (near-zero 2D pixel motion,
    // strong metric stereo depth shift inconsistent with IMU motion).
    bool radial_outlier = false;
    double effective_err_px = err_px;
    if (obs.has_right && p_c.z() >= 0.25 && p_c.z() <= 3.0 && err_px <= gate_px) {
      Vec3d p_stereo_w;
      double z_stereo = 0.0;
      const RowPoseEval rp_r =
          EvalRollingShutterRowPose(curr_idx, obs.uv_right.y(), rig_cfg_.right, false);
      if (TriangulateStereo(rp_l.t_w_b, rp_r.t_w_b, obs, &p_stereo_w, &z_stereo) &&
          z_stereo >= 0.20 && z_stereo <= 5.0) {
        const double z_ref = std::max(p_c.z(), z_stereo);
        const double stereo_sigma_z = (z_ref * z_ref) / (approx_f * baseline_m) * 2.0;
        const double depth_gate_m = std::clamp(
            std::max(0.20 * z_ref, 3.0 * stereo_sigma_z + 3.0 * sigma_pos_m + 0.12), 0.18, 1.5);
        const double dz = std::abs(z_stereo - p_c.z());
        if (dz > depth_gate_m) {
          radial_outlier = true;
          effective_err_px = std::max(effective_err_px, 8.0 * (dz / depth_gate_m));
        }
      }
    }

    if (err_px <= gate_px && !radial_outlier) {
      imu_inliers.push_back(fid);
    } else {
      imu_outliers.emplace_back(fid, effective_err_px);
    }
  }

  // Only prune dynamic observations when either IMU confirms stationary OR a genuine static
  // consensus (>= 8 landmarks AND >= 30% of checked landmarks) agrees with the IMU prediction.
  // Requiring a minimum inlier fraction when moving prevents a drifted IMU velocity/bias from
  // falsely blacklisting the majority of static close-range landmarks (e.g., desk/tabletop).
  const size_t total_checked = imu_inliers.size() + imu_outliers.size();
  if (imu_outliers.empty() ||
      (!curr.is_stationary &&
       (imu_inliers.size() < 8 || imu_inliers.size() * 10 < 3 * total_checked))) {
    return;
  }

  for (const FeatureId fid : imu_inliers) {
    auto it = landmarks_.find(fid);
    if (it != landmarks_.end() && it->second.dynamic_violations > 0) {
      --it->second.dynamic_violations;
    }
  }

  for (const auto& [fid, err_px] : imu_outliers) {
    curr.observations.erase(fid);
    auto it = landmarks_.find(fid);
    if (it != landmarks_.end()) {
      ++it->second.dynamic_violations;
      if (it->second.dynamic_violations >= 2 || (curr.is_stationary && err_px > 6.5)) {
        it->second.is_dynamic = true;
      }
    }
  }
}

void SlidingWindowSmoother::ReanchorLatestPoseWithPnP() {
  if (window_.size() < 2) {
    return;
  }
  auto& curr = window_.back();
  auto& prev = window_[window_.size() - 2];
  if (curr.is_stationary) {
    return;  // Never allow noisy 1-frame PnP to jump a stationary pose.
  }
  const SE3d t_w_c0 = curr.t_w_b * rig_cfg_.t_b_c0;

  // Prefer metric stereo-triangulated landmarks so runaway monocular scale can never fool PnP.
  std::vector<cv::Point3f> pts_3d;
  std::vector<cv::Point2f> pts_norm;
  std::vector<Vec2d> pts_uv;
  std::vector<double> init_errs;
  pts_3d.reserve(curr.observations.size());
  pts_norm.reserve(curr.observations.size());
  pts_uv.reserve(curr.observations.size());
  init_errs.reserve(curr.observations.size());

  auto collect_landmarks = [&](bool stereo_only) {
    pts_3d.clear();
    pts_norm.clear();
    pts_uv.clear();
    init_errs.clear();
    for (const auto& [fid, feat] : curr.observations) {
      const auto it = landmarks_.find(fid);
      if (it == landmarks_.end() || !it->second.initialized || it->second.marginalized ||
          it->second.is_dynamic) {
        continue;
      }
      if (stereo_only && !it->second.from_stereo) {
        continue;
      }
      Vec3d b = Vec3d::Zero();
      const double td = it->second.timed_ray && feat.LeftVelocityKnown() ? td_delta_ : 0.0;
      const Vec2d pixel = feat.uv_left + feat.velocity_left * td;
      if (!cam_left_->Unproject(pixel, &b) || b.z() < 0.15) {
        continue;
      }
      const Vec3d pw = WorldPoint(it->second, td);
      Vec2d uv_pred;
      if (cam_left_->Project(t_w_c0.inverse() * pw, &uv_pred)) {
        init_errs.push_back((uv_pred - pixel).norm());
      } else {
        init_errs.push_back(100.0);
      }
      pts_3d.emplace_back(static_cast<float>(pw.x()), static_cast<float>(pw.y()),
                          static_cast<float>(pw.z()));
      pts_norm.emplace_back(static_cast<float>(b.x() / b.z()), static_cast<float>(b.y() / b.z()));
      pts_uv.push_back(pixel);
    }
  };

  collect_landmarks(true);
  if (pts_3d.size() < 10) {
    collect_landmarks(false);
  }
  if (pts_3d.size() < 10) {
    return;
  }

  std::nth_element(init_errs.begin(),
                   init_errs.begin() + static_cast<std::ptrdiff_t>(init_errs.size() / 2),
                   init_errs.end());
  const double median_err = init_errs[init_errs.size() / 2];
  if (median_err <= 10.0) {
    return;  // Already inside the visual Gauss-Newton convergence basin.
  }

  const cv::Mat k_eye = cv::Mat::eye(3, 3, CV_64F);
  const cv::Mat zero_dist = cv::Mat::zeros(4, 1, CV_64F);
  const double approx_f = std::max(100.0, 0.5 * (rig_cfg_.left.fx + rig_cfg_.left.fy));
  cv::Mat rvec;
  cv::Mat tvec;
  cv::Mat inliers;
  const bool ok =
      cv::solvePnPRansac(pts_3d, pts_norm, k_eye, zero_dist, rvec, tvec, false, 100,
                         static_cast<float>(5.0 / approx_f), 0.99, inliers, cv::SOLVEPNP_EPNP);
  if (!ok || inliers.rows < 12) {
    return;
  }
  const double inlier_ratio =
      static_cast<double>(inliers.rows) / static_cast<double>(pts_3d.size());
  if (inlier_ratio < 0.40) {
    return;  // Reject minority consensus (e.g., moving LED strips or dynamic foreground objects).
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
  const SE3d t_w_b_pnp = t_c0_w.inverse() * rig_cfg_.t_b_c0.inverse();

  // Verify the PnP pose genuinely lowers overall median reprojection error across all landmarks.
  const SE3d t_w_c0_pnp = t_w_b_pnp * rig_cfg_.t_b_c0;
  std::vector<double> pnp_errs;
  pnp_errs.reserve(pts_3d.size());
  for (size_t i = 0; i < pts_3d.size(); ++i) {
    const Vec3d pw(pts_3d[i].x, pts_3d[i].y, pts_3d[i].z);
    Vec2d uv_proj;
    if (cam_left_->Project(t_w_c0_pnp.inverse() * pw, &uv_proj)) {
      pnp_errs.push_back((uv_proj - pts_uv[i]).norm());
    } else {
      pnp_errs.push_back(100.0);
    }
  }
  std::nth_element(pnp_errs.begin(),
                   pnp_errs.begin() + static_cast<std::ptrdiff_t>(pnp_errs.size() / 2),
                   pnp_errs.end());
  const double pnp_median_err = pnp_errs[pnp_errs.size() / 2];
  if (pnp_median_err > 0.55 * median_err || pnp_median_err > 6.5) {
    return;
  }

  const double dt = std::max(1e-3, NsToSec(curr.timestamp_ns - prev.timestamp_ns));
  const SE3d delta_prev = prev.t_w_b.inverse() * t_w_b_pnp;
  const bool after_visual_drought = (low_vision_streak_ >= 3) || (dt > 0.35);
  const bool strong_stereo_rescue =
      (inliers.rows >= 14 && inlier_ratio >= 0.50 && pnp_median_err < 3.5 && median_err > 20.0);
  if (delta_prev.translation().norm() < 35.0 * dt + 1.5 && delta_prev.so3().log().norm() < 0.8) {
    if (backend_cfg_.use_imu) {
      const double pnp_vs_imu_m = (t_w_b_pnp.translation() - curr.t_w_b.translation()).norm();
      if (!after_visual_drought && !strong_stereo_rescue && pnp_vs_imu_m > 0.65) {
        return;  // Do not let noisy PnP override a healthy short-horizon IMU prediction.
      }
      const Vec3d v_pnp = (t_w_b_pnp.translation() - prev.t_w_b.translation()) / dt;
      const double vel_disc = (v_pnp - curr.velocity_w).norm();
      // F7: PnP supplies pose initial guess only (never added as a factor).
      // Keep IMU-predicted velocity unless it disagrees sharply with position finite difference.
      curr.t_w_b.translation() = t_w_b_pnp.translation();
      const double vel_reset_thresh = strong_stereo_rescue ? 1.0 : 2.0;
      if (v_pnp.norm() < 40.0 && vel_disc > vel_reset_thresh) {
        curr.velocity_w = v_pnp;
        if (((after_visual_drought && vel_disc > 6.0 && inliers.rows >= 16) ||
             (strong_stereo_rescue && vel_disc > 1.5 && inliers.rows >= 14))) {
          // Strong metric consensus rescuing an IMU velocity/bias runaway or blackout:
          // update prev velocity consistently and relax the stale marginalization prior while
          // keeping biases reasonably anchored so accel bias can re-converge cleanly.
          prev.velocity_w = v_pnp;
          prior_sqrt_info_ = Eigen::MatrixXd::Zero(kStateDim, kStateDim);
          prior_sqrt_info_.block<3, 3>(0, 0) = Mat3d::Identity() * 1e2;
          prior_sqrt_info_.block<3, 3>(3, 3) = Mat3d::Identity() * 50.0;
          prior_sqrt_info_.block<3, 3>(9, 9) = Mat3d::Identity() * 100.0;
          prior_sqrt_info_.block<3, 3>(12, 12) = Mat3d::Identity() * 1.5;
          if (backend_cfg_.fej) {
            const Vec3d axis = window_.front().PoseJac().so3().inverse() * Vec3d::UnitZ();
            prior_sqrt_info_.block<3, 3>(0, 0).setZero();
            prior_sqrt_info_.block<3, 3>(3, 3) =
                50.0 * (Mat3d::Identity() - axis * axis.transpose());
          }
          prior_residual_ = Eigen::VectorXd::Zero(kStateDim);
          prior_lin_poses_ = {window_.front().t_w_b};
          prior_lin_vels_ = {window_.front().velocity_w};
          prior_lin_biases_ = {window_.front().bias};
          prior_kf_ids_ = {window_.front().id};
        }
      }
    } else {
      curr.t_w_b = t_w_b_pnp;
    }
  }
}

void SlidingWindowSmoother::PruneBadLandmarks() {
  for (auto it = landmarks_.begin(); it != landmarks_.end();) {
    if (!it->second.initialized || it->second.marginalized) {
      ++it;
      continue;
    }
    double err_sum = 0.0;
    int valid_cnt = 0;
    int bad_cnt = 0;
    for (const auto& kf : window_) {
      const auto obs_it = kf.observations.find(it->first);
      if (obs_it == kf.observations.end()) {
        continue;
      }
      const SE3d t_w_c0 = kf.t_w_b * rig_cfg_.t_b_c0;
      const auto& observation = obs_it->second;
      const double td = it->second.timed_ray && observation.LeftVelocityKnown() ? td_delta_ : 0.0;
      const Vec3d pc0 = t_w_c0.inverse() * WorldPoint(it->second, td);
      Vec2d uv0;
      if (pc0.z() <= 0.05 || !cam_left_->Project(pc0, &uv0)) {
        ++bad_cnt;
        continue;
      }
      const double e = (uv0 - (observation.uv_left + td * observation.velocity_left)).norm();
      err_sum += e;
      ++valid_cnt;
      if (e > 10.0) {
        ++bad_cnt;
      }
    }
    if ((valid_cnt >= 2 && (err_sum / static_cast<double>(valid_cnt)) > 8.0) ||
        (valid_cnt == 0 && bad_cnt >= 2)) {
      it = landmarks_.erase(it);
    } else {
      ++it;
    }
  }
}

bool SlidingWindowSmoother::ShouldBeKeyframe(const OpticalFlowResult& flow) const {
  if (window_.size() <= 2) {
    return true;
  }
  const auto& last_kf = window_[window_.size() - 2];
  // Cap non-keyframe IMU integration horizon so slow/quasi-stationary scenes never accumulate
  // multi-second open-loop preintegration that pushes the initial guess past the visual gate.
  const double dt_since_kf = NsToSec(window_.back().timestamp_ns - last_kf.timestamp_ns);
  if (dt_since_kf >= 0.45) {
    return true;
  }
  // Rotation-angle keyframe trigger: captures sharp turns without over-shortening the sliding
  // window triangulation baseline on gentle curves.
  const double delta_rot_rad =
      (last_kf.t_w_b.so3().inverse() * window_.back().t_w_b.so3()).log().norm();
  if (delta_rot_rad >= 0.14) {
    return true;
  }
  // FAST-LIVO-RS adaptive motion-excitation keyframing: densify trajectory knots automatically
  // during high angular/linear acceleration or jerk while keeping smooth motion sparse.
  if (window_.back().preint_from_prev && dt_since_kf >= 0.09) {
    const auto& pre = *window_.back().preint_from_prev;
    if (pre.AngAccelRms() > 12.0 || pre.LinAccelRms() > 6.0 || pre.JerkRms() > 150.0) {
      return true;
    }
  }
  double parallax_sum = 0.0;
  int shared = 0;
  for (const auto& f : flow.features) {
    const auto it = last_kf.observations.find(f.id);
    if (it != last_kf.observations.end()) {
      parallax_sum += (f.uv_left - it->second.uv_left).norm();
      ++shared;
    }
  }
  if (shared < backend_cfg_.min_tracked_for_non_kf) {
    return true;
  }
  const double mean_parallax = parallax_sum / static_cast<double>(shared);
  return mean_parallax >= backend_cfg_.min_parallax_px;
}

// A stationary IMU origin does not imply a stationary camera centre.
// Compare a pivot about the IMU to motion along the inertially supported
// direction. Never infer rest from distant, missing or uncorrelated tracks.
SlidingWindowSmoother::StereoMotion SlidingWindowSmoother::CheckStereoMotion(
    const OpticalFlowResult& flow, const Vec3d& omega_body, const Vec3d& velocity_body) const {
  if (!flow.velocity_reference_ns || backend_cfg_.estimate_td ||
      rig_cfg_.left.line_readout_time_s != 0. || rig_cfg_.right.line_readout_time_s != 0.)
    return StereoMotion::kUnknown;
  const double dt = NsToSec(flow.timestamp_ns - *flow.velocity_reference_ns);
  if (!(dt > 0. && dt <= .1))
    return StereoMotion::kUnknown;
  // Hysteresis applies only to an already corroborated translation. Continue
  // testing direction on every track even if the next displacement is smaller.
  const double resolution =
      kMotionResolutionPx * (window_.back().stereo_motion == StereoMotion::kTranslation ? .5 : 1.);
  // Only count a vote for rest when transverse motion of 3 sigma is resolvable.
  const double speed = 3. * backend_cfg_.zupt_vel_sigma_mps;
  const double max_range =
      std::min(rig_cfg_.left.fx, rig_cfg_.left.fy) * dt * speed / kMotionResolutionPx;
  const SE3d previous_camera_from_body =
      rig_cfg_.t_b_c0.inverse() * SE3d(SO3d::exp(omega_body * dt), Vec3d::Zero());
  const Vec3d shift = rig_cfg_.t_b_c0.so3().inverse() * (velocity_body * dt);
  // At longer ranges require actual parallax resolution over two intervals.
  // Only consecutive turns starting from rest may extend the baseline.
  const auto& ref = window_.back();
  const bool continuing =
      ref.stereo_motion == StereoMotion::kPivotPending || ref.stereo_motion == StereoMotion::kPivot;
  double older_dt = 0.;
  std::optional<SE3d> older_camera_from_body;
  if (continuing && ref.exposure_ns == ref.timestamp_ns) {
    if (auto gyro =
            PreviousGyro(recent_imu_, ref.velocity_reference_ns, ref.exposure_ns, ref.bias.gyro)) {
      older_dt = NsToSec(ref.exposure_ns - *ref.velocity_reference_ns);
      older_camera_from_body =
          rig_cfg_.t_b_c0.inverse() *
          SE3d(SO3d::exp(*gyro * older_dt) * SO3d::exp(omega_body * dt), Vec3d::Zero());
    }
  }
  int usable = 0, near = 0, pivot = 0, translating = 0;
  int quiet = 0, resolvable = 0, extended = 0, consistent = 0;
  for (const auto& f : flow.features) {
    if (f.age < 2 || !f.has_right || !f.LeftVelocityKnown() || !f.velocity_left.allFinite())
      continue;
    Vec3d point;
    Vec2d previous;
    double range;
    if (!TriangulateStereo(SE3d(), f, &point, &range))
      continue;
    // Keep the measured left bearing. Stereo supplies depth only, so vertical
    // disparity noise cannot enter the subpixel temporal residual.
    Vec3d ray;
    if (!cam_left_->Unproject(f.uv_left, &ray))
      continue;
    const Vec3d body = rig_cfg_.t_b_c0 * (ray * range);
    const Vec3d rotated = previous_camera_from_body * body;
    if (!cam_left_->Project(rotated, &previous))
      continue;
    ++usable;
    near += range <= max_range;
    const Vec2d residual = f.uv_left - f.velocity_left * dt - previous;
    const bool small = residual.squaredNorm() <= resolution * resolution;
    if (older_camera_from_body && range > max_range && range <= max_range * (1. + older_dt / dt)) {
      const auto it = ref.observations.find(f.id);
      if (it != ref.observations.end() && it->second.LeftVelocityKnown() &&
          it->second.velocity_left.allFinite()) {
        ++extended;
        const auto& prev = it->second;
        const Vec2d measured = prev.uv_left - prev.velocity_left * older_dt;
        Vec2d older;
        if (small && cam_left_->Project(*older_camera_from_body * body, &older) &&
            (older - measured).squaredNorm() <= kMotionResolutionPx * kMotionResolutionPx)
          ++consistent;
      }
    }
    if (small) {
      ++quiet;
      resolvable += range <= 2. * max_range;
      if (range <= max_range)
        ++pivot;
      continue;
    }
    Vec2d moving;
    if (!cam_left_->Project(rotated + shift, &moving))
      continue;
    const Vec2d predicted = moving - previous;
    // Require agreement within 45 degrees.
    if (residual.dot(predicted) > std::sqrt(.5 * residual.squaredNorm() * predicted.squaredNorm()))
      ++translating;
  }
  if (usable >= 15 && translating * 3 >= 2 * usable)
    return StereoMotion::kTranslation;
  if (near >= 15 && pivot * 3 >= 2 * near)
    return StereoMotion::kPivot;
  if (near < 15 && usable >= 15 && quiet * 3 >= 2 * usable) {
    if (near + extended >= 15 && (pivot + consistent) * 3 >= 2 * (near + extended))
      return StereoMotion::kPivot;
    if (ref.is_stationary && resolvable >= 15)
      return StereoMotion::kPivotPending;
  }
  return StereoMotion::kUnknown;
}

bool SlidingWindowSmoother::DetectStationary(const OpticalFlowResult& flow,
                                             std::span<const ImuSample> imu_since_prev,
                                             StereoMotion* stereo_motion) {
  *stereo_motion = StereoMotion::kUnknown;
  if (!backend_cfg_.enable_zupt || !backend_cfg_.use_imu || recent_imu_.size() < 6 ||
      window_.empty()) {
    imu_quiet_streak_ = 0;
    return false;
  }

  const auto& ref_kf = window_.back();
  const ImuBias& ref_bias = ref_kf.bias;

  Vec3d accel_mean = Vec3d::Zero();
  Vec3d gyro_mean = Vec3d::Zero();
  double gyro_sq_sum = 0.0;
  for (const auto& s : recent_imu_) {
    const Vec3d w = s.gyro_radps - ref_bias.gyro;
    gyro_mean += w;
    gyro_sq_sum += w.squaredNorm();
    accel_mean += s.accel_mps2;
  }
  const double n = static_cast<double>(recent_imu_.size());
  accel_mean /= n;
  gyro_mean /= n;
  const double rms_gyro = std::sqrt(gyro_sq_sum / n);
  // Net DC angular rate distinguishes zero-mean chassis vibration (motors/fans) from genuine slow
  // handheld rotation/sway (which has near-zero derotated visual flow but non-zero net rotation).
  const double mean_gyro_rate = gyro_mean.norm();

  double accel_var = 0.0;
  for (const auto& s : recent_imu_) {
    accel_var += (s.accel_mps2 - accel_mean).squaredNorm();
  }
  accel_var /= n;

  // Instantaneous 1-frame acceleration checks:
  // 1) step_accel_jump is bias- and tilt-free: immediately releases stationary lock on a real
  //    sudden launch/shock without being fooled by a constant accel-bias or tilt residual.
  // 2) inst_lin_accel_high gates fast Tier 1a / Tier 2 release when bias is healthy, but does
  //    NOT veto bias-free quiet-IMU + zero-flow rest recovery (Tier 2b).
  bool inst_launch_shock = false;
  bool inst_lin_accel_high = false;
  if (!imu_since_prev.empty()) {
    Vec3d step_a = Vec3d::Zero();
    Vec3d step_g = Vec3d::Zero();
    for (const auto& s : imu_since_prev) {
      step_a += s.accel_mps2;
      step_g += s.gyro_radps - ref_bias.gyro;
    }
    const double inv_step = 1.0 / static_cast<double>(imu_since_prev.size());
    step_a *= inv_step;
    step_g *= inv_step;
    if ((step_a - accel_mean).norm() > 0.55) {
      inst_launch_shock = true;
    }
    // Catch instantaneous rotation reversals (e.g. +0.25 -> -0.055 rad/s) before the 0.25 s
    // rolling mean can momentarily cancel through zero and trigger a false stationary lock.
    if (imu_since_prev.size() >= 6 && step_g.norm() > 0.045) {
      inst_launch_shock = true;
    }
    if (!inst_launch_shock && imu_since_prev.size() >= 6 &&
        flow.velocity_reference_ns == ref_kf.timestamp_ns) {
      // Only rotation around gravity is invisible to the accelerometer.
      // Alternating vibration produces coherent pixels too. Require the
      // rolling yaw rate to be closer to this step's rate than to zero.
      const Vec3d up_body = ref_kf.t_w_b.so3().inverse() * Vec3d::UnitZ();
      const double yaw_rate = step_g.dot(up_body);
      const double mean_yaw_rate = gyro_mean.dot(up_body);
      bool sustained = std::abs(mean_yaw_rate - yaw_rate) < std::abs(mean_yaw_rate);
      // At a held startup the rolling mean contains mostly pre-turn samples.
      // Two successive agreeing intervals reject an alternating vibration
      // without waiting for the entire quiet portion to leave the mean.
      if (!sustained && ref_kf.is_stationary && window_.size() == 1) {
        if (auto gyro = PreviousGyro(recent_imu_, ref_kf.velocity_reference_ns, ref_kf.timestamp_ns,
                                     ref_bias.gyro))
          sustained = std::abs(gyro->dot(up_body) - yaw_rate) < .5 * std::abs(yaw_rate);
      }
      const bool yaw =
          sustained && ImageSupportsYaw(flow, *cam_left_,
                                        rig_cfg_.t_b_c0.so3().inverse() * (yaw_rate * up_body));
      // Pure-IMU quietness also occurs during coasting. Use the current
      // velocity, or the measured impulse since launch while still locked.
      const SO3d body_from_world = ref_kf.t_w_b.so3().inverse();
      const double duration =
          NsToSec(recent_imu_.back().timestamp_ns - recent_imu_.front().timestamp_ns);
      Vec3d velocity = body_from_world * ref_kf.velocity_w;
      if (ref_kf.is_stationary || ref_kf.stereo_motion == StereoMotion::kPivot)
        velocity = (accel_mean - ref_bias.accel + body_from_world * gravity_w_) * duration;
      if (yaw || (velocity.norm() > backend_cfg_.zupt_vel_sigma_mps &&
                  (ref_kf.stereo_motion == StereoMotion::kTranslation ||
                   flow.median_flow_px >= kMotionResolutionPx))) {
        const auto motion = CheckStereoMotion(flow, step_g, velocity);
        if (motion == StereoMotion::kTranslation &&
            velocity.norm() > backend_cfg_.zupt_vel_sigma_mps) {
          *stereo_motion = motion;
          imu_quiet_streak_ = 0;
          return false;
        }
        if (yaw) {
          // No pose lock or zero angular rate update during a turn. Only
          // continue an established translational stop with positive evidence.
          if ((motion == StereoMotion::kPivot || motion == StereoMotion::kPivotPending) &&
              !backend_cfg_.enable_wheel_prior &&
              (ref_kf.is_stationary || ref_kf.stereo_motion == StereoMotion::kPivot ||
               ref_kf.stereo_motion == StereoMotion::kPivotPending) &&
              ref_kf.velocity_w.norm() < 3. * backend_cfg_.zupt_vel_sigma_mps &&
              accel_var < backend_cfg_.zupt_accel_var_thresh &&
              (ref_kf.t_w_b.so3() * (step_a - ref_bias.accel) + gravity_w_).norm() < .45)
            *stereo_motion = motion;
          imu_quiet_streak_ = 0;
          return false;
        }
      }
      // Do not infer a stop from one unresolved frame after positive
      // translation evidence. The grace frame carries no vote of its own.
      if (ref_kf.stereo_motion == StereoMotion::kTranslation &&
          flow.timestamp_ns > ref_kf.timestamp_ns &&
          flow.timestamp_ns - ref_kf.timestamp_ns <= 100'000'000) {
        imu_quiet_streak_ = 0;
        return false;
      }
    }
    const double inst_lin_accel =
        (ref_kf.t_w_b.so3() * (step_a - ref_bias.accel) + gravity_w_).norm();
    if (inst_lin_accel > 0.65) {
      inst_lin_accel_high = true;
    }
  }
  if (inst_launch_shock) {
    imu_quiet_streak_ = 0;
    return false;
  }

  // World-frame net linear acceleration detects horizontal braking/launch even when the IMU is
  // pitched (where scalar |accel_mean| can stay close to g despite 1.5+ m/s^2 deceleration).
  const Vec3d lin_accel_w = ref_kf.t_w_b.so3() * (accel_mean - ref_bias.accel) + gravity_w_;
  const double lin_accel_norm = lin_accel_w.norm();
  const double gravity_dev = std::abs((accel_mean - ref_bias.accel).norm() - kGravityMagnitude);
  const double raw_gravity_dev = std::abs(accel_mean.norm() - kGravityMagnitude);
  const double speed = ref_kf.velocity_w.norm();

  if (rms_gyro < std::max(0.045, backend_cfg_.zupt_gyro_thresh_radps) &&
      mean_gyro_rate < 0.028 &&
      accel_var < std::max(0.08, backend_cfg_.zupt_accel_var_thresh) &&
      (gravity_dev < 0.45 || raw_gravity_dev < 1.5)) {
    imu_quiet_streak_ = std::min(imu_quiet_streak_ + 1, 50);
  } else {
    imu_quiet_streak_ = 0;
  }

  // Tier 1a: Pure-IMU ultra-quiet stationary (works even in pitch-black tunnels / dark rooms).
  if (!inst_lin_accel_high && rms_gyro < backend_cfg_.zupt_gyro_thresh_radps &&
      accel_var < backend_cfg_.zupt_accel_var_thresh && lin_accel_norm < 0.45 &&
      gravity_dev < 0.35 && speed < 0.6) {
    return true;
  }

  // Tier 1b: Sustained pure-IMU rest override (>= ~0.5 s dead-quiet IMU breaks ZUPT lockout if
  // dynamic foreground/monitor optical flow previously corrupted estimated speed above 0.6 m/s).
  if (!inst_lin_accel_high && imu_quiet_streak_ >= 10 && lin_accel_norm < 0.55 &&
      gravity_dev < 0.45) {
    return true;
  }

  // Tier 2: Joint IMU + Visual stationary detection.
  // Handles stationary chassis vibration (e.g., motors/fans/launch bay) and chasing LED illusions:
  // requires the majority of static background features to show sub-pixel derotated flow while
  // IMU confirms absence of real translational acceleration or turning.
  int surviving_tracks = 0;
  for (const auto& f : flow.features) {
    if (f.age > 1) {
      ++surviving_tracks;
    }
  }
  if (surviving_tracks < 15 || flow.median_flow_px < 0.0) {
    return false;
  }

  // Tier 2b: Bias- and tilt-free quiet-IMU + sub-pixel visual stationary lock.
  // Breaks accel-bias / tilt runaway lockouts (where |R*(a-ba)+g| > 0.65 m/s^2 on a truly static
  // desk) when gyro RMS, accel variance, raw |a|~=g, and visual flow unanimously confirm rest.
  const double bias_free_flow_gate = ref_kf.is_stationary ? 0.55 : 0.45;
  if (imu_quiet_streak_ >= 6 && flow.median_flow_px < bias_free_flow_gate) {
    return true;
  }

  if (inst_lin_accel_high || surviving_tracks < 20) {
    return false;
  }

  if (ref_kf.is_stationary) {
    // Hysteresis while already locked stationary: survive brief mechanical bumps and chasing-LED
    // flashes without flickering out of stationary state, yet unlock immediately on real launch
    // (where lin_accel_norm > 0.6 m/s^2 or flow > 0.75 px) or slow net rotation (> 0.035 rad/s).
    return flow.median_flow_px < 0.75 && lin_accel_norm < 0.60 && gravity_dev < 0.40 &&
           rms_gyro < 0.25 && mean_gyro_rate < 0.035;
  }

  // Strict entry gate: never snap ZUPT on while still braking/coasting above 1.0 m/s or during
  // slow handheld rotation (which has tiny derotated flow but non-zero mean_gyro_rate).
  return flow.median_flow_px < 0.50 && rms_gyro < 0.14 && mean_gyro_rate < 0.028 &&
         accel_var < 0.90 && lin_accel_norm < 0.45 && gravity_dev < 0.35 && speed < 1.0;
}

double SlidingWindowSmoother::BuildLinearSystem(Eigen::MatrixXd* h_out, Eigen::VectorXd* b_out,
                                                double outlier_gate_px,
                                                std::vector<LandmarkStep>* steps,
                                                double landmark_damping, RetryCache* cache) const {
  const bool linearize = h_out != nullptr;
  const bool evaluate = steps != nullptr || !linearize;
  double cost = 0.0;
  const int n_kf = static_cast<int>(window_.size());
  const int state_size = n_kf * kStateDim + backend_cfg_.estimate_td;
  Eigen::MatrixXd h = Eigen::MatrixXd::Zero(state_size, state_size);
  Eigen::VectorXd b = Eigen::VectorXd::Zero(state_size);

  if (backend_cfg_.estimate_td) {
    // F6: Gaussian prior around calibrated fixed offset (sigma = td_prior_sigma_s, ~1 ms).
    const double sigma_td = std::max(1e-4, backend_cfg_.td_prior_sigma_s);
    const double precision = 1.0 / (sigma_td * sigma_td);
    cost += 0.5 * precision * td_delta_ * td_delta_;
    h(state_size - 1, state_size - 1) += precision;
    b[state_size - 1] += precision * td_delta_;
  }
  // Map FrameId -> window index for matching marginalization prior.
  std::unordered_map<FrameId, int> id_to_idx;
  for (int i = 0; i < n_kf; ++i) {
    id_to_idx[window_[static_cast<size_t>(i)].id] = i;
  }

  // 1. Square-root marginalization prior factor.
  if (prior_sqrt_info_.rows() > 0 && !prior_kf_ids_.empty()) {
    const int n_prior = static_cast<int>(prior_kf_ids_.size());
    std::vector<int> active_win_indices;
    active_win_indices.reserve(static_cast<size_t>(n_prior));
    bool all_present = true;
    for (int k = 0; k < n_prior; ++k) {
      const auto it = id_to_idx.find(prior_kf_ids_[static_cast<size_t>(k)]);
      if (it == id_to_idx.end()) {
        all_present = false;
        break;
      }
      active_win_indices.push_back(it->second);
    }

    if (all_present) {
      const bool prior_has_td = prior_sqrt_info_.cols() == n_prior * kStateDim + 1;
      Eigen::VectorXd dx_lin = Eigen::VectorXd::Zero(prior_sqrt_info_.cols());
      if (prior_has_td)
        dx_lin[dx_lin.size() - 1] = td_delta_ - prior_td_;
      for (int k = 0; k < n_prior; ++k) {
        const auto& kf = window_[static_cast<size_t>(active_win_indices[static_cast<size_t>(k)])];
        const int off = k * kStateDim;
        dx_lin.segment<3>(off + 0) =
            kf.t_w_b.translation() - prior_lin_poses_[static_cast<size_t>(k)].translation();
        dx_lin.segment<3>(off + 3) =
            (prior_lin_poses_[static_cast<size_t>(k)].so3().inverse() * kf.t_w_b.so3()).log();
        dx_lin.segment<3>(off + 6) = kf.velocity_w - prior_lin_vels_[static_cast<size_t>(k)];
        dx_lin.segment<3>(off + 9) = kf.bias.gyro - prior_lin_biases_[static_cast<size_t>(k)].gyro;
        dx_lin.segment<3>(off + 12) =
            kf.bias.accel - prior_lin_biases_[static_cast<size_t>(k)].accel;
      }

      const Eigen::VectorXd r_eff = prior_residual_ + prior_sqrt_info_ * dx_lin;
      if (evaluate)
        cost += 0.5 * r_eff.squaredNorm();
      if (linearize) {
        const Eigen::MatrixXd h_p = prior_sqrt_info_.transpose() * prior_sqrt_info_;
        const Eigen::VectorXd b_p = prior_sqrt_info_.transpose() * r_eff;
        if (prior_has_td) {
          const int time = state_size - 1, prior_time = n_prior * kStateDim;
          h(time, time) += h_p(prior_time, prior_time);
          b[time] += b_p[prior_time];
          for (int index = 0; index < n_prior; ++index) {
            int dest = active_win_indices[index] * kStateDim;
            h.block<kStateDim, 1>(dest, time) +=
                h_p.block<kStateDim, 1>(index * kStateDim, prior_time);
            h.block<1, kStateDim>(time, dest) +=
                h_p.block<1, kStateDim>(prior_time, index * kStateDim);
          }
        }

        for (int a = 0; a < n_prior; ++a) {
          const int wa = active_win_indices[static_cast<size_t>(a)] * kStateDim;
          b.segment<kStateDim>(wa) += b_p.segment<kStateDim>(a * kStateDim);
          for (int c = 0; c < n_prior; ++c) {
            const int wc = active_win_indices[static_cast<size_t>(c)] * kStateDim;
            h.block<kStateDim, kStateDim>(wa, wc) +=
                h_p.block<kStateDim, kStateDim>(a * kStateDim, c * kStateDim);
          }
        }
      }
    }
  }

  // 2. IMU preintegration + bias random-walk factors between consecutive frames.
  if (backend_cfg_.use_imu) {
    // Observability check across the sliding window: when attitude diversity across all
    // keyframes is tiny (< 5.7 deg) and no shock occurred, horizontal accel bias b_a and
    // roll/pitch tilt are collinear (unobservable). Tightening inter-frame b_a random walk
    // prevents b_a from silently absorbing gravity-tilt drift during flat low-excitation motion.
    double max_rot_span_rad = 0.0;
    bool any_window_shock = false;
    const SO3d& r_ref = window_.front().t_w_b.so3();
    for (int i = 1; i < n_kf; ++i) {
      const auto& kf = window_[static_cast<size_t>(i)];
      max_rot_span_rad =
          std::max(max_rot_span_rad, (r_ref.inverse() * kf.t_w_b.so3()).log().norm());
      if (kf.preint_from_prev && kf.preint_from_prev->HasShock()) {
        any_window_shock = true;
      }
    }
    const bool low_ba_observability = (!any_window_shock && n_kf >= 5 && max_rot_span_rad < 0.08);

    for (int i = 0; i < n_kf - 1; ++i) {
      const auto& kf_i = window_[static_cast<size_t>(i)];
      const auto& kf_j = window_[static_cast<size_t>(i + 1)];
      if (!kf_j.preint_from_prev || kf_j.preint_from_prev->TotalDt() <= 1e-6) {
        continue;
      }
      const auto& pre = *kf_j.preint_from_prev;
      Eigen::Matrix<double, 9, 15> j_i;
      Eigen::Matrix<double, 9, 15> j_j;
      const Eigen::Matrix<double, 9, 1> res =
          pre.EvaluateResidual(kf_i.t_w_b, kf_i.velocity_w, kf_i.bias, kf_j.t_w_b, kf_j.velocity_w,
                               gravity_w_, linearize ? &j_i : nullptr, linearize ? &j_j : nullptr);

      if (linearize && backend_cfg_.fej && (kf_i.frozen || kf_j.frozen)) {
        (void)pre.EvaluateResidual(kf_i.PoseJac(), kf_i.VelocityJac(), kf_i.BiasJac(),
                                   kf_j.PoseJac(), kf_j.VelocityJac(), gravity_w_, &j_i, &j_j);
      }
      const Mat9d sqrt_info = pre.SqrtInformation();
      const Eigen::Matrix<double, 9, 1> w_res_raw = sqrt_info * res;

      // Decoupled Huber robust kernels on the lower-triangular whitened 9D IMU residual:
      // rows 0..2 are purely the whitened rotation residual r_R (independent of r_v, r_p),
      // while rows 3..8 are conditioned velocity/position residuals. Decoupling ensures high-G
      // linear whipping/coning shocks cap (r_v, r_p) without weakening gyro rotation stiffness
      // (only relaxing r_R on genuine near-saturation hard impacts), preventing blurry visual
      // noise from twisting yaw or pulling b_g off-center.
      const double r_rot_norm = w_res_raw.head<3>().norm();
      const double r_vp_norm = w_res_raw.tail<6>().norm();
      const double delta_rot = pre.HasSaturation() ? 3.5 : 15.0;
      const double delta_vp = pre.HasShock() ? 3.5 : 15.0;

      double huber_sqrt_w_rot = 1.0;
      if (r_rot_norm > delta_rot) {
        huber_sqrt_w_rot = std::sqrt(delta_rot / r_rot_norm);
        if (evaluate) {
          cost += delta_rot * (r_rot_norm - 0.5 * delta_rot);
        }
      } else if (evaluate) {
        cost += 0.5 * r_rot_norm * r_rot_norm;
      }

      double huber_sqrt_w_vp = 1.0;
      if (r_vp_norm > delta_vp) {
        huber_sqrt_w_vp = std::sqrt(delta_vp / r_vp_norm);
        if (evaluate) {
          cost += delta_vp * (r_vp_norm - 0.5 * delta_vp);
        }
      } else if (evaluate) {
        cost += 0.5 * r_vp_norm * r_vp_norm;
      }

      const int oi = i * kStateDim;
      const int oj = (i + 1) * kStateDim;
      if (linearize) {
        Eigen::Matrix<double, 9, 15> w_ji = sqrt_info * j_i;
        Eigen::Matrix<double, 9, 15> w_jj = sqrt_info * j_j;
        Eigen::Matrix<double, 9, 1> w_res = w_res_raw;
        w_ji.topRows<3>() *= huber_sqrt_w_rot;
        w_jj.topRows<3>() *= huber_sqrt_w_rot;
        w_res.head<3>() *= huber_sqrt_w_rot;
        w_ji.bottomRows<6>() *= huber_sqrt_w_vp;
        w_jj.bottomRows<6>() *= huber_sqrt_w_vp;
        w_res.tail<6>() *= huber_sqrt_w_vp;
        h.block<15, 15>(oi, oi) += w_ji.transpose() * w_ji;
        h.block<15, 15>(oi, oj) += w_ji.transpose() * w_jj;
        h.block<15, 15>(oj, oi) += w_jj.transpose() * w_ji;
        h.block<15, 15>(oj, oj) += w_jj.transpose() * w_jj;
        b.segment<15>(oi) += w_ji.transpose() * w_res;
        b.segment<15>(oj) += w_jj.transpose() * w_res;
      }

      // Bias random walk: bg_j - bg_i ~ N(0, sigma_bg^2 * dt), ba_j - ba_i ~ N(0, sigma_ba^2 * dt).
      // Only relax bias RW on genuine near-saturation hard impacts (HasSaturation, >= 72 m/s^2);
      // during ordinary high-G handheld whipping, keep b_a tightly anchored so motion blur noise
      // cannot pull a well-calibrated zero-g bias off-center.
      const double dt = pre.TotalDt();
      double bg_rw_var_scale = 1.0;
      double ba_rw_var_scale = 1.0;
      if (pre.HasSaturation()) {
        bg_rw_var_scale = 4.0;
        ba_rw_var_scale = 4.0;
      } else if (low_ba_observability) {
        ba_rw_var_scale = 0.25;  // 4x tighter info when horizontal b_a is unobservable
      }
      const double w_bg = 1.0 / (imu_cfg_.gyro_random_walk * imu_cfg_.gyro_random_walk * dt *
                                     bg_rw_var_scale +
                                 1e-12);
      const double w_ba = 1.0 / (imu_cfg_.accel_random_walk * imu_cfg_.accel_random_walk * dt *
                                     ba_rw_var_scale +
                                 1e-12);
      const Vec3d r_bg = kf_j.bias.gyro - kf_i.bias.gyro;
      const Vec3d r_ba = kf_j.bias.accel - kf_i.bias.accel;
      if (evaluate)
        cost += 0.5 * (w_bg * r_bg.squaredNorm() + w_ba * r_ba.squaredNorm());
      if (!linearize)
        continue;

      h.block<3, 3>(oi + 9, oi + 9) += Mat3d::Identity() * w_bg;
      h.block<3, 3>(oj + 9, oj + 9) += Mat3d::Identity() * w_bg;
      h.block<3, 3>(oi + 9, oj + 9) -= Mat3d::Identity() * w_bg;
      h.block<3, 3>(oj + 9, oi + 9) -= Mat3d::Identity() * w_bg;
      b.segment<3>(oi + 9) -= r_bg * w_bg;
      b.segment<3>(oj + 9) += r_bg * w_bg;

      h.block<3, 3>(oi + 12, oi + 12) += Mat3d::Identity() * w_ba;
      h.block<3, 3>(oj + 12, oj + 12) += Mat3d::Identity() * w_ba;
      h.block<3, 3>(oi + 12, oj + 12) -= Mat3d::Identity() * w_ba;
      h.block<3, 3>(oj + 12, oi + 12) -= Mat3d::Identity() * w_ba;
      b.segment<3>(oi + 12) -= r_ba * w_ba;
      b.segment<3>(oj + 12) += r_ba * w_ba;
    }

    // Weak bias regularization anchored around the initialized operating point (init_bias_)
    // prevents unbounded bias drift during visual blackouts WITHOUT pulling real consumer
    // MEMS zero-g offsets (e.g., -1.17 m/s^2) falsely back toward zero.
    const int olast = (n_kf - 1) * kStateDim;
    const auto& kf_last = window_.back();
    const Vec3d bg_dev = kf_last.bias.gyro - init_bias_.gyro;
    const Vec3d ba_dev = kf_last.bias.accel - init_bias_.accel;
    constexpr double kInvVarBg =
        1.0 / (0.015 * 0.015);  // sigma_bg = 0.015 rad/s (~0.86 deg/s) around init_bias_
    constexpr double kInvVarBa = 1.0 / (0.30 * 0.30);  // sigma_ba = 0.30 m/s^2 around init_bias_
    if (evaluate)
      cost += 0.5 * (kInvVarBg * bg_dev.squaredNorm() + kInvVarBa * ba_dev.squaredNorm());
    h.block<3, 3>(olast + 9, olast + 9) += Mat3d::Identity() * kInvVarBg;
    b.segment<3>(olast + 9) += bg_dev * kInvVarBg;
    h.block<3, 3>(olast + 12, olast + 12) += Mat3d::Identity() * kInvVarBa;
    b.segment<3>(olast + 12) += ba_dev * kInvVarBa;
  } else {
    // Visual-only mode: softly pin unused velocity & bias blocks so H stays well-conditioned.
    for (int i = 0; i < n_kf; ++i) {
      const int oi = i * kStateDim;
      h.block<9, 9>(oi + 6, oi + 6) += Mat9d::Identity() * 1e2;
    }
  }

  // 3. ZUPT (Zero-Velocity Update), optional wheel prior, and illumination-invariant DT edge
  // factors.
  for (int i = 0; i < n_kf - 1; ++i) {
    const auto& kf_i = window_[static_cast<size_t>(i)];
    const auto& kf_j = window_[static_cast<size_t>(i + 1)];
    if (!kf_j.edge_factor_from_prev.valid) {
      continue;
    }
    const auto& ef = kf_j.edge_factor_from_prev;
    const Mat3d r_i_t = kf_i.t_w_b.so3().matrix().transpose();
    const Vec3d dp_body = r_i_t * (kf_j.t_w_b.translation() - kf_i.t_w_b.translation());
    const Vec3d r_p = dp_body - ef.t_b_prev_curr.translation();

    const SO3d r_rel_pred = kf_i.t_w_b.so3().inverse() * kf_j.t_w_b.so3();
    const Vec3d r_r = (ef.t_b_prev_curr.so3().inverse() * r_rel_pred).log();

    Vec6d res;
    res.head<3>() = r_p;
    res.tail<3>() = r_r;

    const auto& pi = kf_i.PoseJac();
    const auto& pj = kf_j.PoseJac();
    const Mat3d jac_rot = pi.rotationMatrix().transpose();
    const Vec3d jac_dp = jac_rot * (pj.translation() - pi.translation());
    const Mat3d jr_inv = RightJacobianInverseSO3(
        (ef.t_b_prev_curr.so3().inverse() * pi.so3().inverse() * pj.so3()).log());
    const Mat3d r_ji = pj.rotationMatrix().transpose() * pi.rotationMatrix();
    Mat6d j_i = Mat6d::Zero();
    j_i.block<3, 3>(0, 0) = -jac_rot;
    j_i.block<3, 3>(0, 3) = SO3d::hat(jac_dp);
    j_i.block<3, 3>(3, 3) = -jr_inv * r_ji;

    Mat6d j_j = Mat6d::Zero();
    j_j.block<3, 3>(0, 0) = jac_rot;
    j_j.block<3, 3>(3, 3) = jr_inv;

    const Mat6d w_ji = ef.sqrt_info * j_i;
    const Mat6d w_jj = ef.sqrt_info * j_j;
    const Vec6d w_res = ef.sqrt_info * res;
    if (evaluate)
      cost += 0.5 * w_res.squaredNorm();

    const int oi = i * kStateDim;
    const int oj = (i + 1) * kStateDim;
    h.block<6, 6>(oi, oi) += w_ji.transpose() * w_ji;
    h.block<6, 6>(oi, oj) += w_ji.transpose() * w_jj;
    h.block<6, 6>(oj, oi) += w_jj.transpose() * w_ji;
    h.block<6, 6>(oj, oj) += w_jj.transpose() * w_jj;
    b.segment<6>(oi) += w_ji.transpose() * w_res;
    b.segment<6>(oj) += w_jj.transpose() * w_res;
  }

  for (int i = 0; i < n_kf; ++i) {
    const auto& kf = window_[static_cast<size_t>(i)];
    const int oi = i * kStateDim;

    if (backend_cfg_.use_imu && backend_cfg_.enable_zupt &&
        (kf.is_stationary || kf.stereo_motion == StereoMotion::kPivot)) {
      const double w_zupt =
          1.0 / (backend_cfg_.zupt_vel_sigma_mps * backend_cfg_.zupt_vel_sigma_mps);
      if (evaluate)
        cost += 0.5 * w_zupt * kf.velocity_w.squaredNorm();
      h.block<3, 3>(oi + 6, oi + 6) += Mat3d::Identity() * w_zupt;
      b.segment<3>(oi + 6) += kf.velocity_w * w_zupt;

      // ZARU (Zero Angular Rate Update): stationary gyro mean directly observes true gyro bias.
      if (kf.has_zaru) {
        constexpr double kZaruSigmaRadps = 0.0015;
        const double w_zaru = 1.0 / (kZaruSigmaRadps * kZaruSigmaRadps);
        if (evaluate)
          cost += 0.5 * w_zaru * (kf.bias.gyro - kf.zaru_gyro_mean).squaredNorm();
        h.block<3, 3>(oi + 9, oi + 9) += Mat3d::Identity() * w_zaru;
        b.segment<3>(oi + 9) += (kf.bias.gyro - kf.zaru_gyro_mean) * w_zaru;
      }
    }

    // Zero-displacement & zero-rotation pose lock between consecutive stationary keyframes.
    // Prevents moving light waves / chasing LEDs or foreground pedestrians from dragging pose
    // while the platform is stationary.
    if (i + 1 < n_kf && backend_cfg_.use_imu && backend_cfg_.enable_zupt && kf.is_stationary &&
        window_[static_cast<size_t>(i + 1)].is_stationary &&
        window_[static_cast<size_t>(i + 1)].preint_from_prev != nullptr) {
      const auto& kf_j = window_[static_cast<size_t>(i + 1)];
      const int oj = (i + 1) * kStateDim;

      constexpr double kZeroPosSigma = 0.0015;  // 1.5 mm (keeps stationary pose pinned while bias converges)
      constexpr double kZeroRotSigma = 0.002;   // ~0.11 deg
      const double w_p = 1.0 / (kZeroPosSigma * kZeroPosSigma);
      const double w_r = 1.0 / (kZeroRotSigma * kZeroRotSigma);

      const Vec3d r_p = kf_j.t_w_b.translation() - kf.t_w_b.translation();
      h.block<3, 3>(oi, oi) += Mat3d::Identity() * w_p;
      h.block<3, 3>(oj, oj) += Mat3d::Identity() * w_p;
      h.block<3, 3>(oi, oj) -= Mat3d::Identity() * w_p;
      h.block<3, 3>(oj, oi) -= Mat3d::Identity() * w_p;
      b.segment<3>(oi) -= r_p * w_p;
      b.segment<3>(oj) += r_p * w_p;

      const Vec3d r_r = (kf.t_w_b.so3().inverse() * kf_j.t_w_b.so3()).log();
      if (evaluate)
        cost += 0.5 * (w_p * r_p.squaredNorm() + w_r * r_r.squaredNorm());
      const Mat3d jr_inv =
          RightJacobianInverseSO3((kf.PoseJac().so3().inverse() * kf_j.PoseJac().so3()).log());
      const Mat3d r_ji =
          kf_j.PoseJac().rotationMatrix().transpose() * kf.PoseJac().rotationMatrix();
      const Mat3d j_ri = -jr_inv * r_ji;
      const Mat3d j_rj = jr_inv;
      h.block<3, 3>(oi + 3, oi + 3) += (j_ri.transpose() * j_ri) * w_r;
      h.block<3, 3>(oi + 3, oj + 3) += (j_ri.transpose() * j_rj) * w_r;
      h.block<3, 3>(oj + 3, oi + 3) += (j_rj.transpose() * j_ri) * w_r;
      h.block<3, 3>(oj + 3, oj + 3) += (j_rj.transpose() * j_rj) * w_r;
      b.segment<3>(oi + 3) += (j_ri.transpose() * r_r) * w_r;
      b.segment<3>(oj + 3) += (j_rj.transpose() * r_r) * w_r;
    }

    if (backend_cfg_.use_imu && backend_cfg_.enable_wheel_prior && kf.wheel.has_value()) {
      const Vec3d v_body = kf.t_w_b.so3().inverse() * kf.velocity_w;
      const Vec3d v_meas(kf.wheel->linear_x_mps, 0.0, 0.0);
      const Vec3d r_w = v_body - v_meas;
      if (evaluate)
        cost += 0.5 *
                std::min(r_w.squaredNorm(), std::pow(backend_cfg_.wheel_max_innovation_mps, 2)) /
                std::pow(backend_cfg_.wheel_vel_sigma_mps, 2);
      if (r_w.norm() < backend_cfg_.wheel_max_innovation_mps) {
        const Mat3d r_bw = kf.PoseJac().rotationMatrix().transpose();
        const double inv_var =
            1.0 / (backend_cfg_.wheel_vel_sigma_mps * backend_cfg_.wheel_vel_sigma_mps);
        // J_v = R_bw, J_theta = [v_body]_x
        Eigen::Matrix<double, 3, 6> j_wh;
        j_wh.block<3, 3>(0, 0) = SO3d::hat(r_bw * kf.VelocityJac());
        j_wh.block<3, 3>(0, 3) = r_bw;
        h.block<6, 6>(oi + 3, oi + 3) += j_wh.transpose() * j_wh * inv_var;
        b.segment<6>(oi + 3) += j_wh.transpose() * r_w * inv_var;
      }
    }
  }

  // 4. Stereo visual reprojection factors with per-landmark Schur complement elimination.
  // RetryCache is only enabled for global shutter, fixed timing and fixed rays.
  if (cache) {
    if (linearize)
      cache->Begin(h, b);
    cache->cameras.resize(window_.size());
    for (size_t i = 0; i < window_.size(); ++i) {
      const auto& state = window_[i];
      auto& cams = cache->cameras[i];
      cams.left = state.t_w_b * rig_cfg_.t_b_c0;
      cams.right = state.t_w_b * rig_cfg_.t_b_c1;
      if (linearize) {
        cams.left_jac = state.PoseJac() * rig_cfg_.t_b_c0;
        cams.right_jac = state.PoseJac() * rig_cfg_.t_b_c1;
      }
    }
  }
  RetryCache::Groups scratch;
  auto& lm_obs = cache ? cache->groups : scratch;
  if (lm_obs.empty()) {
    for (int i = 0; i < n_kf; ++i) {
      for (const auto& [fid, feat] : window_[static_cast<size_t>(i)].observations) {
        const auto lm_it = landmarks_.find(fid);
        if (lm_it != landmarks_.end() && lm_it->second.initialized && !lm_it->second.marginalized &&
            !lm_it->second.is_dynamic) {
          lm_obs[fid].push_back({i, &feat});
        }
      }
    }
  }

  const double inv_px_var = 1.0 / (backend_cfg_.pixel_noise_sigma * backend_cfg_.pixel_noise_sigma);
  const Mat3d r_bc0_t = rig_cfg_.t_b_c0.so3().matrix().transpose();
  const Mat3d r_bc1_t = rig_cfg_.t_b_c1.so3().matrix().transpose();

  for (const auto& [fid, obs_list] : lm_obs) {
    // Require at least 2 scalar observations (either stereo or multi-view).
    int num_views = 0;
    for (const auto& o : obs_list) {
      num_views += o.feat->has_right ? 2 : 1;
    }
    if (num_views < 2) {
      continue;
    }

    if (backend_cfg_.inverse_depth) {
      cost += HostedFactor(landmarks_.at(fid), outlier_gate_px, linearize ? &h : nullptr, &b, steps,
                           landmark_damping, false, cache);
      continue;
    }
    const Vec3d& p_w = landmarks_.at(fid).p_w;
    Mat3d h_ll = Mat3d::Identity() * 1e-6;  // Tiny damping for numerical stability
    Vec3d b_l = Vec3d::Zero();

    std::vector<PoseCrossBlock> pose_blocks;
    if (linearize)
      pose_blocks.reserve(obs_list.size() * 2);

    auto add_pose_cross = [&](int idx, const Eigen::Matrix<double, 6, 3>& h_pl_delta) {
      for (auto& pb : pose_blocks) {
        if (pb.kf_idx == idx) {
          pb.h_pl += h_pl_delta;
          return;
        }
      }
      pose_blocks.push_back({idx, h_pl_delta});
    };

    auto accumulate_camera = [&](int kf_idx, const CameraIntrinsics& intr, const SE3d& t_b_c,
                                 const Mat3d& r_bc_t, const CameraModel& cam, const Vec2d& uv_meas,
                                 double sigma_scale) {
      const PixelLoss loss(backend_cfg_, sigma_scale);
      const double obs_inv_var = inv_px_var / std::pow(std::max(1.0, sigma_scale), 2);
      const RowPoseEval rp = EvalRollingShutterRowPose(kf_idx, uv_meas.y(), intr, false);
      const SE3d& t_w_b = rp.t_w_b;
      const Vec3d p_b = t_w_b.so3().inverse() * (p_w - t_w_b.translation());
      const Vec3d p_c = t_b_c.inverse() * p_b;
      Vec2d uv_pred;
      Eigen::Matrix<double, 2, 3> j_proj;
      const bool visible = cam.Project(p_c, &uv_pred, linearize ? &j_proj : nullptr);
      if (evaluate) {
        const double norm = visible ? (uv_pred - uv_meas).norm() : outlier_gate_px;
        const double capped = std::min(norm, outlier_gate_px);
        cost += obs_inv_var * loss.Cost(capped);
      }
      if (!visible || !linearize)
        return;
      const Vec2d err = uv_pred - uv_meas;
      const double err_norm = err.norm();
      if (err_norm > outlier_gate_px) {
        return;  // Graduated outlier gate
      }
      const double w = loss.Weight(err_norm) * obs_inv_var;

      const Mat3d r_wc_t = r_bc_t * t_w_b.so3().matrix().transpose();
      Eigen::Matrix<double, 3, 6> d_pc_d_pose;
      d_pc_d_pose.block<3, 3>(0, 0) = -r_wc_t;
      d_pc_d_pose.block<3, 3>(0, 3) = r_bc_t * SO3d::hat(p_b);

      const Eigen::Matrix<double, 2, 6> j_pose = j_proj * d_pc_d_pose;
      const Eigen::Matrix<double, 2, 3> j_lm = j_proj * r_wc_t;

      h_ll += w * (j_lm.transpose() * j_lm);
      b_l += w * (j_lm.transpose() * err);

      if (rp.w_b <= 0.0 || rp.idx_b == rp.idx_a) {
        Eigen::Matrix<double, 2, 6> j_a = j_pose;
        if (intr.line_readout_time_s > 0.0) {
          j_a.rightCols<3>() = j_pose.rightCols<3>() * rp.r_row_to_a;
        }
        const int oa = rp.idx_a * kStateDim;
        h.block<6, 6>(oa, oa) += w * (j_a.transpose() * j_a);
        b.segment<6>(oa) += w * (j_a.transpose() * err);
        add_pose_cross(rp.idx_a, w * (j_a.transpose() * j_lm));
      } else {
        // FAST-LIVO-RS endpoint Jacobian distribution across piecewise-linear segment [idx_a, idx_b].
        Eigen::Matrix<double, 2, 6> j_a, j_b;
        j_a.leftCols<3>() = rp.w_a * j_pose.leftCols<3>();
        j_a.rightCols<3>() = rp.w_a * (j_pose.rightCols<3>() * rp.r_row_to_a);
        j_b.leftCols<3>() = rp.w_b * j_pose.leftCols<3>();
        j_b.rightCols<3>() = rp.w_b * (j_pose.rightCols<3>() * rp.r_row_to_b);
        const int oa = rp.idx_a * kStateDim;
        const int ob = rp.idx_b * kStateDim;
        const Eigen::Matrix<double, 6, 6> h_ab = w * (j_a.transpose() * j_b);
        h.block<6, 6>(oa, oa) += w * (j_a.transpose() * j_a);
        h.block<6, 6>(ob, ob) += w * (j_b.transpose() * j_b);
        h.block<6, 6>(oa, ob) += h_ab;
        h.block<6, 6>(ob, oa) += h_ab.transpose();
        b.segment<6>(oa) += w * (j_a.transpose() * err);
        b.segment<6>(ob) += w * (j_b.transpose() * err);
        add_pose_cross(rp.idx_a, w * (j_a.transpose() * j_lm));
        add_pose_cross(rp.idx_b, w * (j_b.transpose() * j_lm));
      }
    };

    for (const auto& o : obs_list) {
      accumulate_camera(o.kf_idx, rig_cfg_.left, rig_cfg_.t_b_c0, r_bc0_t, *cam_left_,
                        o.feat->uv_left, o.feat->obs_sigma_scale);
      if (o.feat->has_right) {
        accumulate_camera(o.kf_idx, rig_cfg_.right, rig_cfg_.t_b_c1, r_bc1_t, *cam_right_,
                          o.feat->uv_right, o.feat->RightSigmaScale());
      }
    }

    // Schur complement: H_pp -= H_pl * H_ll^{-1} * H_lp, b_p -= H_pl * H_ll^{-1} * b_l
    if (!linearize)
      continue;
    h_ll.diagonal().array() += landmark_damping;
    EliminatePoint(fid, p_w, h_ll, b_l, std::move(pose_blocks), h, b, steps);
  }

  // 6. Short-term local map micro-loop reprojection factors: applied ONLY to the newest frame
  // window_.back() as softened, Huber-weighted pose priors (never stacked across older KFs or
  // baked into the gauge-free Householder QR marginalization prior).
  if (n_kf > 0 && !window_.back().local_map_obs.empty()) {
    const int i = n_kf - 1;
    const auto& kf = window_.back();
    const int oi = i * kStateDim;
    const SE3d& pose_eval = kf.t_w_b;
    const SE3d& pose_jac = kf.PoseJac();
    const Mat3d r_wc_t_jac = r_bc0_t * pose_jac.so3().matrix().transpose();
    for (const auto& obs : kf.local_map_obs) {
      const Vec3d p_b_eval = pose_eval.so3().inverse() * (obs.p_w - pose_eval.translation());
      const Vec3d p_c_eval = rig_cfg_.t_b_c0.inverse() * p_b_eval;
      Vec2d uv_pred;
      if (!cam_left_->Project(p_c_eval, &uv_pred)) continue;
      const Vec2d err = uv_pred - obs.uv_left;
      const double err_norm = err.norm();
      const double obs_sigma = std::max(1.5, obs.sigma_px);
      const double obs_inv_var = 1.0 / (obs_sigma * obs_sigma);
      const double capped = std::min(err_norm, outlier_gate_px);
      const double quad = std::min(capped, backend_cfg_.huber_delta_px);
      cost += obs_inv_var * quad * (capped - 0.5 * quad);
      if (!linearize || err_norm > outlier_gate_px) continue;

      const Vec3d p_b_jac = pose_jac.so3().inverse() * (obs.p_w - pose_jac.translation());
      const Vec3d p_c_jac = rig_cfg_.t_b_c0.inverse() * p_b_jac;
      Eigen::Matrix<double, 2, 3> j_proj;
      Vec2d unused;
      if (!cam_left_->Project(p_c_jac, &unused, &j_proj)) continue;
      const double w = HuberWeight(err_norm, backend_cfg_.huber_delta_px) * obs_inv_var;
      Eigen::Matrix<double, 3, 6> d_pc_d_pose;
      d_pc_d_pose.block<3, 3>(0, 0) = -r_wc_t_jac;
      d_pc_d_pose.block<3, 3>(0, 3) = r_bc0_t * SO3d::hat(p_b_jac);
      const Eigen::Matrix<double, 2, 6> j_pose = j_proj * d_pc_d_pose;
      h.block<6, 6>(oi, oi) += w * (j_pose.transpose() * j_pose);
      b.segment<6>(oi) += w * (j_pose.transpose() * err);
    }
  }

  if (linearize) {
    *h_out = 0.5 * (h + h.transpose());
    *b_out = std::move(b);
  }
  return cost;
}

void SlidingWindowSmoother::OptimizeLm(StageTrace* trace, bool reuse, bool hold_rest) {
  RetryCache storage;
  RetryCache* cache = reuse && backend_cfg_.inverse_depth && !backend_cfg_.optimize_host_bearing &&
                              !backend_cfg_.estimate_td && rig_cfg_.left.line_readout_time_s == 0 &&
                              rig_cfg_.right.line_readout_time_s == 0 && !window_.empty() &&
                              window_.back().local_map_obs.empty()
                          ? &storage
                          : nullptr;
  struct StateSnapshot {
    SE3d pose;
    Vec3d velocity;
    ImuBias bias;
  };
  double damping = 1e-4;
  double growth = 2.0;
  int trials = 0;
  for (int iteration = 0; iteration < backend_cfg_.max_gn_iterations; ++iteration) {
    const double gate = iteration < 2 ? 80.0 : 15.0;
    Eigen::MatrixXd hessian;
    Eigen::VectorXd gradient;
    std::vector<StateSnapshot> saved;
    saved.reserve(window_.size());
    for (const auto& state : window_)
      saved.push_back({state.t_w_b, state.velocity_w, state.bias});
    const double saved_td = td_delta_;
    bool accepted = false;
    std::vector<LandmarkStep> steps;
    double old_cost = 0.0;
    for (int attempt = 0; attempt < 8 && std::isfinite(damping); ++attempt) {
      if (backend_cfg_.max_lm_trials > 0 && trials >= backend_cfg_.max_lm_trials)
        return;
      ++trials;
      if (trace)
        ++trace->attempts;
      if (attempt && cache) {
        cache->Reduce(damping, steps, hessian, gradient);
        if (trace)
          ++trace->reused_linearizations;
      } else {
        steps.clear();
        // A final trial cannot reuse a new linearization.
        const bool last = backend_cfg_.max_lm_trials == trials;
        old_cost =
            BuildLinearSystem(&hessian, &gradient, gate, &steps, damping, last ? nullptr : cache);
      }
      if (!std::isfinite(old_cost))
        return;
      double eliminated_gain = 0.0;
      for (const auto& step : steps)
        eliminated_gain += 0.5 * step.gradient.dot(step.inverse * step.gradient);
      Eigen::MatrixXd damped = hessian;
      // F6: Freeze delta_td when held at nominal OR when motion excitation (gyro rate & pixel
      // speed) is too low to observe timing cleanly.
      bool freeze_td = backend_cfg_.estimate_td && backend_cfg_.hold_td_at_nominal;
      if (backend_cfg_.estimate_td && !freeze_td) {
        double max_gyro = 0.0;
        if (!window_.empty()) {
          const Vec3d bg = window_.back().bias.gyro;
          for (const auto& s : recent_imu_) {
            max_gyro = std::max(max_gyro, (s.gyro_radps - bg).norm());
          }
        }
        double vel_sum = 0.0;
        int vel_cnt = 0;
        if (!window_.empty()) {
          for (const auto& [fid, obs] : window_.back().observations) {
            if (obs.LeftVelocityKnown()) {
              vel_sum += obs.velocity_left.norm();
              ++vel_cnt;
            }
          }
        }
        const double mean_px_vel = (vel_cnt > 0) ? (vel_sum / static_cast<double>(vel_cnt)) : 0.0;
        if (max_gyro < 0.10 && mean_px_vel < 15.0) {
          freeze_td = true;
        }
      }
      if (freeze_td) {
        const Eigen::Index clock = gradient.size() - 1;
        damped.row(clock).setZero();
        damped.col(clock).setZero();
        gradient[clock] = 0.0;
      }
      // At confirmed rest the seed is the stationary anchor with zero velocity.
      // Solve only for the free coordinates. Do not inject artificial precision
      // into the marginal prior or the reported sensor-based covariance.
      if (hold_rest) {
        const int offset = (static_cast<int>(window_.size()) - 1) * kStateDim;
        for (int first : {offset, offset + 6}) {
          damped.middleRows(first, 3).setZero();
          damped.middleCols(first, 3).setZero();
          damped.block<3, 3>(first, first).setIdentity();
          gradient.segment<3>(first).setZero();
        }
      }
      damped.diagonal().array() += damping;
      Eigen::LDLT<Eigen::MatrixXd> solver(damped);
      if (solver.info() == Eigen::Success && solver.isPositive()) {
        Eigen::VectorXd delta = solver.solve(-gradient);
        if (backend_cfg_.fej) {
          // Choose a representative of the four-dimensional gauge for this LM
          // step. The equality C * delta = 0 holds the previous keyframe's
          // translation and heading fixed without adding information to the prior.
          const int anchor = std::max(0, static_cast<int>(window_.size()) - 2);
          Eigen::MatrixXd constraints = Eigen::MatrixXd::Zero(4, delta.size());
          constraints.block<3, 3>(0, anchor * kStateDim).setIdentity();
          constraints.block<1, 3>(3, anchor * kStateDim + 3) =
              (window_[anchor].PoseJac().so3().inverse() * Vec3d::UnitZ()).transpose();
          const Eigen::MatrixXd directions = solver.solve(constraints.transpose());
          const Eigen::Matrix4d covariance = constraints * directions;
          const Eigen::Vector4d violation = constraints * delta;
          const Eigen::Vector4d multipliers = covariance.ldlt().solve(violation);
          delta -= directions * multipliers;
        }
        double predicted = eliminated_gain + 0.5 * delta.dot(damping * delta - gradient);
        if (delta.allFinite() && std::isfinite(predicted) && predicted > 0.0) {
          for (size_t index = 0; index < window_.size(); ++index) {
            auto& state = window_[index];
            const Eigen::Index offset = index * kStateDim;
            state.t_w_b.translation() += delta.segment<3>(offset);
            state.t_w_b.so3() *= SO3d::exp(delta.segment<3>(offset + 3));
            if (backend_cfg_.use_imu) {
              state.velocity_w += delta.segment<3>(offset + 6);
              state.bias.gyro += delta.segment<3>(offset + 9);
              state.bias.accel += delta.segment<3>(offset + 12);
            }
          }
          double max_landmark_step = 0.0;
          bool finite = true;
          if (backend_cfg_.estimate_td) {
            td_delta_ = std::clamp(td_delta_ + delta[delta.size() - 1], -backend_cfg_.td_max_abs_s,
                                   backend_cfg_.td_max_abs_s);
          }
          for (const auto& step : steps) {
            if (step.scalar_cross.size()) {
              const double dr =
                  -step.inverse(0, 0) * (step.gradient.x() + step.scalar_cross.dot(delta));
              auto& lm = landmarks_.at(step.id);
              lm.rho = std::clamp(step.origin.x() + dr, 1e-4, 5.0);
              const double actual = lm.rho - step.origin.x();
              const double clipped = actual - dr;
              finite = finite && std::isfinite(dr);
              predicted += 0.5 * (damping * actual * actual - clipped * clipped / step.inverse(0, 0));
              max_landmark_step = std::max(max_landmark_step, std::abs(actual));
              continue;
            }
            Vec3d rhs = step.gradient;
            for (const auto& block : step.cross)
              rhs += block.h_pl.transpose() * delta.segment<6>(block.kf_idx * kStateDim);
            const Vec3d displacement = -step.inverse * rhs;
            predicted += 0.5 * damping * displacement.squaredNorm();
            if (backend_cfg_.optimize_host_bearing) {
              auto& lm = landmarks_.at(step.id);
              lm.ray.head<2>() = step.origin.head<2>() + displacement.head<2>();
              lm.rho = std::clamp(step.origin.z() + displacement.z(), 1e-4, 5.);
              const double actual = lm.rho - step.origin.z();
              const double clipped = actual - displacement.z();
              // Adjust predicted reduction for the constrained depth increment.
              if (clipped != 0.)
                predicted +=
                    .5 * damping * (actual * actual - displacement.z() * displacement.z()) -
                    .5 * clipped * clipped * step.inverse.inverse()(2, 2);
              finite = finite && displacement.allFinite();
              max_landmark_step = std::max(max_landmark_step, displacement.norm());
              continue;
            }
            auto& position = landmarks_.at(step.id).p_w;
            position = step.origin + displacement;
            finite = finite && position.allFinite();
            max_landmark_step = std::max(max_landmark_step, displacement.norm());
          }
          double rho = -1.0;
          if (finite && predicted > 0.0) {
            const double cost = BuildLinearSystem(nullptr, nullptr, gate, nullptr, 0., cache);
            rho = (old_cost - cost) / predicted;
          }
          if (std::isfinite(rho) && rho > 0.0) {
            damping *= std::max(1.0 / 3.0, 1.0 - std::pow(2.0 * rho - 1.0, 3));
            growth = 2.0;
            accepted = true;
            if (trace)
              ++trace->accepted;
            if (delta.norm() < 1e-4 && max_landmark_step < 1e-4)
              return;
            break;
          }
          for (size_t index = 0; index < window_.size(); ++index) {
            window_[index].t_w_b = saved[index].pose;
            window_[index].velocity_w = saved[index].velocity;
            window_[index].bias = saved[index].bias;
          }
          td_delta_ = saved_td;
          for (const auto& step : steps) {
            if (step.scalar_cross.size())
              landmarks_.at(step.id).rho = step.origin.x();
            else if (backend_cfg_.optimize_host_bearing) {
              auto& lm = landmarks_.at(step.id);
              lm.ray.head<2>() = step.origin.head<2>();
              lm.rho = step.origin.z();
            } else
              landmarks_.at(step.id).p_w = step.origin;
          }
        }
      }
      damping *= growth;
      growth *= 2.0;
    }
    if (!accepted)
      return;
  }
}

void SlidingWindowSmoother::ShiftGauge(const Vec3d& dp_gauge) {
  if (dp_gauge.allFinite() && dp_gauge.squaredNorm() > 0.0) {
    for (auto& kf : window_) {
      kf.t_w_b.translation() -= dp_gauge;
      if (kf.frozen)
        kf.frozen->pose.translation() -= dp_gauge;
      for (auto& lmo : kf.local_map_obs) {
        lmo.p_w -= dp_gauge;
      }
    }
    for (auto& [fid, lm] : landmarks_) {
      lm.p_w -= dp_gauge;
    }
    for (auto& lp : prior_lin_poses_) {
      lp.translation() -= dp_gauge;
    }
    pending_gauge_shift_ += dp_gauge;
  }
}

void SlidingWindowSmoother::SolveWindow(Mat6d* latest_pose_cov, StageTrace* trace, bool reuse,
                                        bool hold_rest) {
  const int n_kf = static_cast<int>(window_.size());
  const int state_size = n_kf * kStateDim + backend_cfg_.estimate_td;

  const int anchor_idx = (n_kf >= 2) ? (n_kf - 2) : 0;
  const Vec3d origin_p_anchor = window_[static_cast<size_t>(anchor_idx)].t_w_b.translation();
  Eigen::MatrixXd h;
  Eigen::VectorXd b;
  double lambda = 1e-4;

  if (backend_cfg_.enable_lm)
    OptimizeLm(trace, reuse, hold_rest);
  for (int iter = 0; !backend_cfg_.enable_lm && iter < backend_cfg_.max_gn_iterations; ++iter) {
    // Graduated outlier gating: keep a wide capture basin on early iterations (Huber loss bounds
    // gradient) so vision can recover from IMU drift after dark blackouts, then tighten to 15 px.
    const double gate_px = (iter < 2) ? 80.0 : 15.0;
    BuildLinearSystem(&h, &b, gate_px);

    // Constant tiny Tikhonov damping (independent of diagonal scale h_ii) so stiff IMU/bias
    // blocks (~1e8..1e10) never inject fake torque into the global yaw gauge or freeze biases.
    Eigen::MatrixXd h_damped = h;
    for (int i = 0; i < state_size; ++i) {
      h_damped(i, i) += lambda;
    }

    const Eigen::LDLT<Eigen::MatrixXd> solver(h_damped);
    if (solver.info() != Eigen::Success) {
      lambda *= 10.0;
      continue;
    }
    const Eigen::VectorXd dx = solver.solve(-b);
    if (!dx.allFinite()) {
      lambda *= 10.0;
      continue;
    }

    // Apply manifold updates to all states in the sliding window.
    for (int i = 0; i < n_kf; ++i) {
      auto& kf = window_[static_cast<size_t>(i)];
      const int oi = i * kStateDim;
      kf.t_w_b.translation() += dx.segment<3>(oi + 0);
      kf.t_w_b.so3() = kf.t_w_b.so3() * SO3d::exp(dx.segment<3>(oi + 3));
      if (backend_cfg_.use_imu) {
        kf.velocity_w += dx.segment<3>(oi + 6);
        kf.bias.gyro += dx.segment<3>(oi + 9);
        kf.bias.accel += dx.segment<3>(oi + 12);
      }
    }

    // Refine landmark 3D positions via 1 Gauss-Newton step given updated poses.
    const double inv_px_var =
        1.0 / (backend_cfg_.pixel_noise_sigma * backend_cfg_.pixel_noise_sigma);
    for (auto& [fid, lm] : landmarks_) {
      if (!lm.initialized || lm.marginalized)
        continue;
      Mat3d h_ll = Mat3d::Identity() * 1e-4;
      Vec3d b_l = Vec3d::Zero();
      int obs_cnt = 0;
      for (const auto& kf : window_) {
        const auto it = kf.observations.find(fid);
        if (it == kf.observations.end())
          continue;
        auto add_lm = [&](const SE3d& t_b_c, const CameraModel& cam, const Vec2d& uv_meas,
                          double scale) {
          const SE3d t_w_c = kf.t_w_b * t_b_c;
          const Vec3d p_c = t_w_c.inverse() * lm.p_w;
          Vec2d uv_pred;
          Eigen::Matrix<double, 2, 3> j_proj;
          if (!cam.Project(p_c, &uv_pred, &j_proj))
            return;
          const Vec2d err = uv_pred - uv_meas;
          if (err.norm() > gate_px)
            return;
          const double sigma = backend_cfg_.cauchy_scale_px > 0 ? std::max(1., scale) : 1.;
          const double w =
              PixelLoss(backend_cfg_, sigma).Weight(err.norm()) * inv_px_var / (sigma * sigma);
          const Eigen::Matrix<double, 2, 3> j_lm = j_proj * t_w_c.so3().matrix().transpose();
          h_ll += w * (j_lm.transpose() * j_lm);
          b_l += w * (j_lm.transpose() * err);
          ++obs_cnt;
        };
        add_lm(rig_cfg_.t_b_c0, *cam_left_, it->second.uv_left, it->second.obs_sigma_scale);
        if (it->second.has_right) {
          add_lm(rig_cfg_.t_b_c1, *cam_right_, it->second.uv_right, it->second.RightSigmaScale());
        }
      }
      if (obs_cnt >= 2) {
        const Vec3d dp = h_ll.ldlt().solve(-b_l);
        if (dp.allFinite() && dp.norm() < 2.0) {
          const Vec3d cand_pw = lm.p_w + dp;
          const Vec3d pc_last = (window_.back().t_w_b * rig_cfg_.t_b_c0).inverse() * cand_pw;
          if (pc_last.z() > 0.15) {
            lm.p_w = cand_pw;
          }
        }
      }
    }

    if (dx.norm() < 1e-4) {
      break;
    }
  }

  // Causal 3-DoF translation gauge anchor on the last published keyframe window_[n-2]:
  // Shifting all window poses, landmarks, and prior linearization points by -dp_gauge leaves
  // every factor residual identically invariant while preventing long-horizon cov(p, v)
  // correlations from retroactively teleporting the latest published trajectory.
  ShiftGauge(window_[static_cast<size_t>(anchor_idx)].t_w_b.translation() - origin_p_anchor);

  PruneBadLandmarks();

  // Extract marginal 6x6 pose covariance of the latest keyframe from final information matrix.
  if (latest_pose_cov != nullptr) {
    BuildLinearSystem(&h, &b, 15.0);
    Eigen::MatrixXd h_reg = h + Eigen::MatrixXd::Identity(state_size, state_size) * 1e-6;
    if (backend_cfg_.fej) {
      // The published covariance is conditional on the same translation and yaw
      // gauge as the accepted step. Project both H and the query into that
      // subspace before solving; the four decoupled coordinates contribute zero.
      const int pos = anchor_idx * kStateDim, rot = pos + 3;
      const Vec3d up = window_[anchor_idx].PoseJac().so3().inverse() * Vec3d::UnitZ();
      const Mat3d yaw = up * up.transpose();
      const Mat3d tilt = Mat3d::Identity() - yaw;
      const double roundoff = 32.0 * std::numeric_limits<double>::epsilon() * state_size *
                              std::max(1.0, h.cwiseAbs().maxCoeff());
      h_reg.diagonal().array() += roundoff;
      h_reg.middleRows(pos, 3).setZero();
      h_reg.middleCols(pos, 3).setZero();
      h_reg.block<3, 3>(pos, pos).setIdentity();
      h_reg.middleCols(rot, 3) = (h_reg.middleCols(rot, 3) * tilt).eval();
      h_reg.middleRows(rot, 3) = (tilt * h_reg.middleRows(rot, 3)).eval();
      h_reg.block<3, 3>(rot, rot) += yaw;
      Eigen::MatrixXd query = Eigen::MatrixXd::Zero(state_size, 6);
      query.block<6, 6>((n_kf - 1) * kStateDim, 0).setIdentity();
      query.middleRows(pos, 3).setZero();
      query.middleRows(rot, 3) = (tilt * query.middleRows(rot, 3)).eval();
      Eigen::LLT<Eigen::MatrixXd> factorization(h_reg);
      if (factorization.info() == Eigen::Success) {
        const Eigen::MatrixXd solved = factorization.matrixL().solve(query);
        *latest_pose_cov = solved.transpose() * solved;
      } else {
        latest_pose_cov->setConstant(std::numeric_limits<double>::quiet_NaN());
      }
      return;
    }
    const Eigen::LDLT<Eigen::MatrixXd> ldlt(h_reg);
    if (ldlt.info() == Eigen::Success) {
      const int last_off = (n_kf - 1) * kStateDim;
      Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(state_size, 6);
      rhs.block<6, 6>(last_off, 0) = Mat6d::Identity();
      const Eigen::MatrixXd sol = ldlt.solve(rhs);
      Mat6d cov = sol.block<6, 6>(last_off, 0);
      *latest_pose_cov = 0.5 * (cov + cov.transpose());
    } else {
      *latest_pose_cov = Mat6d::Identity() * 1e-2;
    }
  }
}

int SlidingWindowSmoother::SelectKeyframeToMarginalize() const {
  const int n_kf = static_cast<int>(window_.size());
  // Basalt-style split window: keep the 3 most recent frames intact in the active IMU chain,
  // and select an older keyframe from [0 .. n_kf - 4] to marginalize.
  constexpr int kProtectRecentFrames = 3;
  const int max_cand = n_kf - 1 - kProtectRecentFrames;
  if (max_cand <= 0) {
    return 0;
  }

  const auto& last_kf = window_.back();

  // Rule 1 (Covisibility drop): if an older keyframe shares <20% (or <10) active landmarks with
  // the current view (e.g. forward-only corridors), marginalize the oldest disconnected keyframe
  // first to keep the IMU chain intact and prevent stale non-FEJ linearization drift.
  for (int i = 0; i <= max_cand; ++i) {
    const auto& kf = window_[static_cast<size_t>(i)];
    int total_active = 0;
    int shared_active = 0;
    for (const auto& [fid, _] : kf.observations) {
      const auto lm_it = landmarks_.find(fid);
      if (lm_it == landmarks_.end() || !lm_it->second.initialized || lm_it->second.marginalized) {
        continue;
      }
      ++total_active;
      if (last_kf.observations.contains(fid)) {
        ++shared_active;
      }
    }
    if (total_active == 0 || shared_active < 10 ||
        static_cast<double>(shared_active) / static_cast<double>(total_active) < 0.20) {
      return i;
    }
  }

  // Rule 2 (Basalt Eq. 21 spatial redundancy): when all older keyframes still share strong
  // covisibility (e.g. hovering, turning, or revisiting a room), preserve wide-baseline anchor
  // keyframes and marginalize the most spatially redundant intermediate keyframe.
  int best_idx = 0;
  double best_score = -1.0;
  for (int i = 0; i <= max_cand; ++i) {
    const Vec3d& pi = window_[static_cast<size_t>(i)].t_w_b.translation();
    const double dist_to_last = (pi - last_kf.t_w_b.translation()).norm();
    double inv_dist_sum = 0.0;
    for (int j = 0; j <= max_cand; ++j) {
      if (j == i) {
        continue;
      }
      const double d = (pi - window_[static_cast<size_t>(j)].t_w_b.translation()).norm();
      inv_dist_sum += 1.0 / (d + 1e-3);
    }
    const double score = std::sqrt(dist_to_last + 1e-3) * inv_dist_sum;
    if (score > best_score) {
      best_score = score;
      best_idx = i;
    }
  }
  return best_idx;
}

void SlidingWindowSmoother::BuildMarginalizationSquareRootSystem(
    int marg_idx, Eigen::MatrixXd* aug_out, std::vector<FeatureId>* marginalized_landmarks,
    StageTrace* trace) const {
  const int n_kf = static_cast<int>(window_.size());
  const int m = kStateDim;
  const int r = (n_kf - 1) * kStateDim + (backend_cfg_.estimate_td ? 1 : 0);
  const int state_size = m + r;
  const int col_e = state_size;
  marginalized_landmarks->clear();

  // Column layout: [marg_idx (0..m-1) | remaining KFs in window order (m..m+(n-1)*15-1) | td | e]
  std::vector<int> kf_col(static_cast<size_t>(n_kf), 0);
  int rem_slot = 0;
  for (int i = 0; i < n_kf; ++i) {
    if (i == marg_idx) {
      kf_col[static_cast<size_t>(i)] = 0;
    } else {
      kf_col[static_cast<size_t>(i)] = m + rem_slot * kStateDim;
      ++rem_slot;
    }
  }
  const int td_col = backend_cfg_.estimate_td ? (state_size - 1) : -1;

  std::unordered_map<FrameId, int> id_to_idx;
  id_to_idx.reserve(static_cast<size_t>(n_kf));
  for (int i = 0; i < n_kf; ++i) {
    id_to_idx[window_[static_cast<size_t>(i)].id] = i;
  }

  Eigen::MatrixXd aug = Eigen::MatrixXd::Zero(512, state_size + 1);
  int cur_row = 0;
  auto alloc_rows = [&](int num_rows) -> int {
    const int needed = cur_row + num_rows;
    if (needed > aug.rows()) {
      const Eigen::Index new_cap = std::max<Eigen::Index>(needed, aug.rows() * 2);
      Eigen::MatrixXd grown = Eigen::MatrixXd::Zero(new_cap, state_size + 1);
      if (cur_row > 0) {
        grown.topRows(cur_row) = aug.topRows(cur_row);
      }
      aug.swap(grown);
    }
    const int start = cur_row;
    cur_row += num_rows;
    return start;
  };

  // 0. Tiny square-root Tikhonov regularization on marginalized columns (1e-3 <=> 1e-6 on H_mm)
  // so R_mm is always strictly nonsingular even if a marginalized state has partial observability.
  {
    const int row0 = alloc_rows(m);
    aug.block(row0, 0, m, m).diagonal().setConstant(1e-3);
  }

  // 1. Existing square-root marginalization prior (copied directly without squaring into H!).
  if (prior_sqrt_info_.rows() > 0 && !prior_kf_ids_.empty()) {
    const int n_prior = static_cast<int>(prior_kf_ids_.size());
    std::vector<int> active_win_indices;
    active_win_indices.reserve(static_cast<size_t>(n_prior));
    bool all_present = true;
    for (int k = 0; k < n_prior; ++k) {
      const auto it = id_to_idx.find(prior_kf_ids_[static_cast<size_t>(k)]);
      if (it == id_to_idx.end()) {
        all_present = false;
        break;
      }
      active_win_indices.push_back(it->second);
    }

    if (all_present) {
      const bool prior_has_td = prior_sqrt_info_.cols() == n_prior * kStateDim + 1;
      Eigen::VectorXd dx_lin = Eigen::VectorXd::Zero(prior_sqrt_info_.cols());
      if (prior_has_td) {
        dx_lin[dx_lin.size() - 1] = td_delta_ - prior_td_;
      }
      for (int k = 0; k < n_prior; ++k) {
        const auto& kf = window_[static_cast<size_t>(active_win_indices[static_cast<size_t>(k)])];
        const int off = k * kStateDim;
        dx_lin.segment<3>(off + 0) =
            kf.t_w_b.translation() - prior_lin_poses_[static_cast<size_t>(k)].translation();
        dx_lin.segment<3>(off + 3) =
            (prior_lin_poses_[static_cast<size_t>(k)].so3().inverse() * kf.t_w_b.so3()).log();
        dx_lin.segment<3>(off + 6) = kf.velocity_w - prior_lin_vels_[static_cast<size_t>(k)];
        dx_lin.segment<3>(off + 9) = kf.bias.gyro - prior_lin_biases_[static_cast<size_t>(k)].gyro;
        dx_lin.segment<3>(off + 12) =
            kf.bias.accel - prior_lin_biases_[static_cast<size_t>(k)].accel;
      }

      const Eigen::VectorXd r_eff = prior_residual_ + prior_sqrt_info_ * dx_lin;
      const int n_p_rows = static_cast<int>(prior_sqrt_info_.rows());
      const int row0 = alloc_rows(n_p_rows);
      for (int k = 0; k < n_prior; ++k) {
        const int dst_col = kf_col[static_cast<size_t>(active_win_indices[static_cast<size_t>(k)])];
        aug.block(row0, dst_col, n_p_rows, kStateDim) =
            prior_sqrt_info_.middleCols(k * kStateDim, kStateDim);
      }
      if (prior_has_td && td_col >= 0) {
        aug.block(row0, td_col, n_p_rows, 1) = prior_sqrt_info_.col(n_prior * kStateDim);
      }
      aug.block(row0, col_e, n_p_rows, 1) = r_eff;
    }
  }

  const auto& kf_m = window_[static_cast<size_t>(marg_idx)];

  // 2. ONLY the IMU + bias random-walk factors directly touching window_[marg_idx].
  auto add_imu_pair = [&](int i, int j) {
    const auto& kf_i = window_[static_cast<size_t>(i)];
    const auto& kf_j = window_[static_cast<size_t>(j)];
    if (!kf_j.preint_from_prev || kf_j.preint_from_prev->TotalDt() <= 1e-6) {
      return;
    }
    const auto& pre = *kf_j.preint_from_prev;
    Eigen::Matrix<double, 9, 15> j_i;
    Eigen::Matrix<double, 9, 15> j_j;
    const Eigen::Matrix<double, 9, 1> res =
        pre.EvaluateResidual(kf_i.t_w_b, kf_i.velocity_w, kf_i.bias, kf_j.t_w_b, kf_j.velocity_w,
                             gravity_w_, &j_i, &j_j);
    if (backend_cfg_.fej && (kf_i.frozen || kf_j.frozen)) {
      (void)pre.EvaluateResidual(kf_i.PoseJac(), kf_i.VelocityJac(), kf_i.BiasJac(), kf_j.PoseJac(),
                                 kf_j.VelocityJac(), gravity_w_, &j_i, &j_j);
    }
    const Mat9d sqrt_info = pre.SqrtInformation();
    const Eigen::Matrix<double, 9, 1> w_res_raw = sqrt_info * res;
    const double r_rot_norm = w_res_raw.head<3>().norm();
    const double r_vp_norm = w_res_raw.tail<6>().norm();
    const double delta_rot = pre.HasSaturation() ? 3.5 : 15.0;
    const double delta_vp = pre.HasShock() ? 3.5 : 15.0;
    const double huber_sqrt_w_rot =
        (r_rot_norm > delta_rot) ? std::sqrt(delta_rot / r_rot_norm) : 1.0;
    const double huber_sqrt_w_vp =
        (r_vp_norm > delta_vp) ? std::sqrt(delta_vp / r_vp_norm) : 1.0;
    Eigen::Matrix<double, 9, 15> w_ji = sqrt_info * j_i;
    Eigen::Matrix<double, 9, 15> w_jj = sqrt_info * j_j;
    Eigen::Matrix<double, 9, 1> w_res = w_res_raw;
    w_ji.topRows<3>() *= huber_sqrt_w_rot;
    w_jj.topRows<3>() *= huber_sqrt_w_rot;
    w_res.head<3>() *= huber_sqrt_w_rot;
    w_ji.bottomRows<6>() *= huber_sqrt_w_vp;
    w_jj.bottomRows<6>() *= huber_sqrt_w_vp;
    w_res.tail<6>() *= huber_sqrt_w_vp;

    const int oi = kf_col[static_cast<size_t>(i)];
    const int oj = kf_col[static_cast<size_t>(j)];
    const int row0 = alloc_rows(15);
    aug.block<9, 15>(row0, oi) = w_ji;
    aug.block<9, 15>(row0, oj) = w_jj;
    aug.block<9, 1>(row0, col_e) = w_res;

    const double dt = pre.TotalDt();
    double bg_rw_var_scale = 1.0;
    double ba_rw_var_scale = 1.0;
    if (pre.HasSaturation()) {
      bg_rw_var_scale = 4.0;
      ba_rw_var_scale = 4.0;
    } else if (n_kf >= 5) {
      double max_rot_span_rad = 0.0;
      bool any_shock = false;
      const SO3d& r_ref = window_.front().t_w_b.so3();
      for (int k = 1; k < n_kf; ++k) {
        const auto& kf_k = window_[static_cast<size_t>(k)];
        max_rot_span_rad =
            std::max(max_rot_span_rad, (r_ref.inverse() * kf_k.t_w_b.so3()).log().norm());
        if (kf_k.preint_from_prev && kf_k.preint_from_prev->HasShock()) any_shock = true;
      }
      if (!any_shock && max_rot_span_rad < 0.08) {
        ba_rw_var_scale = 0.25;
      }
    }
    const double sqrt_w_bg =
        1.0 / std::sqrt(imu_cfg_.gyro_random_walk * imu_cfg_.gyro_random_walk * dt *
                            bg_rw_var_scale +
                        1e-12);
    const double sqrt_w_ba =
        1.0 / std::sqrt(imu_cfg_.accel_random_walk * imu_cfg_.accel_random_walk * dt *
                            ba_rw_var_scale +
                        1e-12);
    const Vec3d r_bg = kf_j.bias.gyro - kf_i.bias.gyro;
    const Vec3d r_ba = kf_j.bias.accel - kf_i.bias.accel;

    aug.block<3, 3>(row0 + 9, oi + 9).diagonal().setConstant(-sqrt_w_bg);
    aug.block<3, 3>(row0 + 9, oj + 9).diagonal().setConstant(sqrt_w_bg);
    aug.block<3, 1>(row0 + 9, col_e) = r_bg * sqrt_w_bg;

    aug.block<3, 3>(row0 + 12, oi + 12).diagonal().setConstant(-sqrt_w_ba);
    aug.block<3, 3>(row0 + 12, oj + 12).diagonal().setConstant(sqrt_w_ba);
    aug.block<3, 1>(row0 + 12, col_e) = r_ba * sqrt_w_ba;
  };

  if (backend_cfg_.use_imu) {
    if (marg_idx > 0) {
      add_imu_pair(marg_idx - 1, marg_idx);
    }
    if (marg_idx + 1 < n_kf) {
      add_imu_pair(marg_idx, marg_idx + 1);
    }
  } else {
    const int row0 = alloc_rows(9);
    aug.block<9, 9>(row0, 6).diagonal().setConstant(10.0);
  }

  // 3. ONLY DT edge factors directly touching window_[marg_idx].
  auto add_edge_pair = [&](int i, int j) {
    const auto& kf_i = window_[static_cast<size_t>(i)];
    const auto& kf_j = window_[static_cast<size_t>(j)];
    if (!kf_j.edge_factor_from_prev.valid) {
      return;
    }
    const auto& ef = kf_j.edge_factor_from_prev;
    const Mat3d r_i_t = kf_i.t_w_b.so3().matrix().transpose();
    const Vec3d dp_body = r_i_t * (kf_j.t_w_b.translation() - kf_i.t_w_b.translation());
    const Vec3d r_p = dp_body - ef.t_b_prev_curr.translation();
    const SO3d r_rel_pred = kf_i.t_w_b.so3().inverse() * kf_j.t_w_b.so3();
    const Vec3d r_r = (ef.t_b_prev_curr.so3().inverse() * r_rel_pred).log();

    Vec6d res;
    res.head<3>() = r_p;
    res.tail<3>() = r_r;

    const auto& pi = kf_i.PoseJac();
    const auto& pj = kf_j.PoseJac();
    const Mat3d jac_rot = pi.rotationMatrix().transpose();
    const Vec3d jac_dp = jac_rot * (pj.translation() - pi.translation());
    const Mat3d jr_inv = RightJacobianInverseSO3(
        (ef.t_b_prev_curr.so3().inverse() * pi.so3().inverse() * pj.so3()).log());
    const Mat3d r_ji = pj.rotationMatrix().transpose() * pi.rotationMatrix();
    Mat6d j_i = Mat6d::Zero();
    j_i.block<3, 3>(0, 0) = -jac_rot;
    j_i.block<3, 3>(0, 3) = SO3d::hat(jac_dp);
    j_i.block<3, 3>(3, 3) = -jr_inv * r_ji;

    Mat6d j_j = Mat6d::Zero();
    j_j.block<3, 3>(0, 0) = jac_rot;
    j_j.block<3, 3>(3, 3) = jr_inv;

    const int oi = kf_col[static_cast<size_t>(i)];
    const int oj = kf_col[static_cast<size_t>(j)];
    const int row0 = alloc_rows(6);
    aug.block<6, 6>(row0, oi) = ef.sqrt_info * j_i;
    aug.block<6, 6>(row0, oj) = ef.sqrt_info * j_j;
    aug.block<6, 1>(row0, col_e) = ef.sqrt_info * res;
  };

  if (marg_idx > 0) {
    add_edge_pair(marg_idx - 1, marg_idx);
  }
  if (marg_idx + 1 < n_kf) {
    add_edge_pair(marg_idx, marg_idx + 1);
  }

  // 4. ONLY ZUPT, ZARU, consecutive stationary pose-locks, and wheel prior touching
  // window_[marg_idx].
  auto add_stationary_lock = [&](int i, int j) {
    const auto& kf_i = window_[static_cast<size_t>(i)];
    const auto& kf_j = window_[static_cast<size_t>(j)];
    if (!kf_i.is_stationary || !kf_j.is_stationary || kf_j.preint_from_prev == nullptr) {
      return;
    }
    const int oi = kf_col[static_cast<size_t>(i)];
    const int oj = kf_col[static_cast<size_t>(j)];
    constexpr double kInvZeroPosSigma = 1.0 / 0.005;
    constexpr double kInvZeroRotSigma = 1.0 / 0.003;

    const int row0 = alloc_rows(6);
    const Vec3d r_p = kf_j.t_w_b.translation() - kf_i.t_w_b.translation();
    aug.block<3, 3>(row0, oi).diagonal().setConstant(-kInvZeroPosSigma);
    aug.block<3, 3>(row0, oj).diagonal().setConstant(kInvZeroPosSigma);
    aug.block<3, 1>(row0, col_e) = r_p * kInvZeroPosSigma;

    const Vec3d r_r = (kf_i.t_w_b.so3().inverse() * kf_j.t_w_b.so3()).log();
    const Mat3d jr_inv =
        RightJacobianInverseSO3((kf_i.PoseJac().so3().inverse() * kf_j.PoseJac().so3()).log());
    const Mat3d r_ji =
        kf_j.PoseJac().rotationMatrix().transpose() * kf_i.PoseJac().rotationMatrix();
    aug.block<3, 3>(row0 + 3, oi + 3) = (-jr_inv * r_ji) * kInvZeroRotSigma;
    aug.block<3, 3>(row0 + 3, oj + 3) = jr_inv * kInvZeroRotSigma;
    aug.block<3, 1>(row0 + 3, col_e) = r_r * kInvZeroRotSigma;
  };

  if (backend_cfg_.use_imu && backend_cfg_.enable_zupt &&
      (kf_m.is_stationary || kf_m.stereo_motion == StereoMotion::kPivot)) {
    const double inv_zupt = 1.0 / backend_cfg_.zupt_vel_sigma_mps;
    const int row_z = alloc_rows(3);
    aug.block<3, 3>(row_z, 6).diagonal().setConstant(inv_zupt);
    aug.block<3, 1>(row_z, col_e) = kf_m.velocity_w * inv_zupt;

    if (kf_m.has_zaru) {
      constexpr double kInvZaruSigma = 1.0 / 0.0015;
      const int row_r = alloc_rows(3);
      aug.block<3, 3>(row_r, 9).diagonal().setConstant(kInvZaruSigma);
      aug.block<3, 1>(row_r, col_e) = (kf_m.bias.gyro - kf_m.zaru_gyro_mean) * kInvZaruSigma;
    }
    if (marg_idx > 0) {
      add_stationary_lock(marg_idx - 1, marg_idx);
    }
    if (marg_idx + 1 < n_kf) {
      add_stationary_lock(marg_idx, marg_idx + 1);
    }
  }
  if (backend_cfg_.use_imu && backend_cfg_.enable_wheel_prior && kf_m.wheel.has_value()) {
    const Vec3d v_body = kf_m.t_w_b.so3().inverse() * kf_m.velocity_w;
    const Vec3d v_meas(kf_m.wheel->linear_x_mps, 0.0, 0.0);
    const Vec3d r_w = v_body - v_meas;
    if (r_w.norm() < backend_cfg_.wheel_max_innovation_mps) {
      const Mat3d r_bw = kf_m.PoseJac().rotationMatrix().transpose();
      const double inv_w = 1.0 / backend_cfg_.wheel_vel_sigma_mps;
      Eigen::Matrix<double, 3, 6> j_wh;
      j_wh.block<3, 3>(0, 0) = SO3d::hat(r_bw * kf_m.VelocityJac());
      j_wh.block<3, 3>(0, 3) = r_bw;
      const int row_w = alloc_rows(3);
      aug.block<3, 6>(row_w, 3) = j_wh * inv_w;
      aug.block<3, 1>(row_w, col_e) = r_w * inv_w;
    }
  }

  // 5. ONLY visual landmarks observed by window_[marg_idx], eliminated in pure Jacobian domain
  // via per-landmark Householder QR nullspace projection (Demmel/Basalt ICCV 2021).
  struct ObsRef {
    int kf_idx = 0;
    const TrackedFeature* feat = nullptr;
  };
  const double inv_px_sigma = 1.0 / backend_cfg_.pixel_noise_sigma;
  const Mat3d r_bc0_t = rig_cfg_.t_b_c0.so3().matrix().transpose();
  const Mat3d r_bc1_t = rig_cfg_.t_b_c1.so3().matrix().transpose();

  for (const auto& [fid, _] : kf_m.observations) {
    const auto lm_it = landmarks_.find(fid);
    if (lm_it == landmarks_.end() || !lm_it->second.initialized || lm_it->second.marginalized) {
      continue;
    }
    // A host change needs a different parameterization. Only split tracks
    // whose host and surviving residuals are independent of the removed pose.
    bool conditional = false;
    if (marg_idx == 0 && backend_cfg_.min_rehost_keyframes && CanKeepTrack(lm_it->second))
      continue;
    if (marg_idx > 0 && window_.back().observations.contains(fid)) {
      int rem_views = 0;
      for (int i = 0; i < n_kf; ++i) {
        if (i == marg_idx) {
          continue;
        }
        const auto oit = window_[static_cast<size_t>(i)].observations.find(fid);
        if (oit != window_[static_cast<size_t>(i)].observations.end()) {
          rem_views += oit->second.has_right ? 2 : 1;
        }
      }
      if (rem_views >= 2) {
        if (trace)
          ++trace->retained_tracks;
        if (!backend_cfg_.conditional_marginalization || lm_it->second.host == kf_m.id)
          continue;
        conditional = true;
      }
    }
    std::vector<ObsRef> obs_list;
    int num_views = 0;
    for (int i = 0; i < n_kf; ++i) {
      const auto oit = window_[static_cast<size_t>(i)].observations.find(fid);
      if (oit != window_[static_cast<size_t>(i)].observations.end()) {
        obs_list.push_back({i, &oit->second});
        num_views += oit->second.has_right ? 2 : 1;
      }
    }
    if (num_views < 2) {
      continue;
    }

    if (backend_cfg_.inverse_depth) {
      // Use the same landmark dimension and FEJ point as the live Schur system.
      const Landmark& lm = lm_it->second;
      const auto host_it = std::find_if(window_.begin(), window_.end(),
                                        [&](const auto& state) { return state.id == lm.host; });
      if (host_it == window_.end()) {
        continue;
      }
      const int host_win_idx = static_cast<int>(host_it - window_.begin());
      const bool reserve_latest = !conditional && ReserveLatestStereo(lm);
      const size_t count = window_.size() - static_cast<size_t>(reserve_latest);
      const Vec3d& first_ray =
          (backend_cfg_.min_rehost_keyframes || backend_cfg_.optimize_host_bearing) ? lm.ray_fej
                                                                                    : lm.ray;
      const double rho_j = backend_cfg_.fej && host_it->frozen ? lm.rho_fej : lm.rho;
      const auto& extr = rig_cfg_.t_b_c0;
      const Vec3d nominal_ray = lm.ray - lm.ray_velocity * lm.ray_td;
      const Vec3d ray_current = nominal_ray + lm.ray_velocity * td_delta_;

      const int max_rows = num_views * 2;
      const bool free_ray = backend_cfg_.optimize_host_bearing;
      Eigen::MatrixXd j_point(max_rows, free_ray ? 3 : 1);
      Eigen::VectorXd e_l(max_rows);
      // Map each touched keyframe to a compact local block index to avoid full-width QR work.
      std::vector<int> touched_kfs;
      touched_kfs.reserve(obs_list.size() + 2);
      auto local_kf_slot = [&](int kidx) -> int {
        for (size_t s = 0; s < touched_kfs.size(); ++s) {
          if (touched_kfs[s] == kidx) return static_cast<int>(s);
        }
        touched_kfs.push_back(kidx);
        return static_cast<int>(touched_kfs.size() - 1);
      };
      const int host_local_slot = local_kf_slot(host_win_idx);
      for (const auto& o : obs_list) {
        if (static_cast<size_t>(o.kf_idx) < count) {
          (void)local_kf_slot(o.kf_idx);
          if (o.kf_idx > 0) (void)local_kf_slot(o.kf_idx - 1);
          if (o.kf_idx + 1 < n_kf) (void)local_kf_slot(o.kf_idx + 1);
        }
      }
      const int local_pose_cols = static_cast<int>(touched_kfs.size()) * 6;
      const int local_td_col = backend_cfg_.estimate_td ? local_pose_cols : -1;
      const int local_cols = local_pose_cols + (backend_cfg_.estimate_td ? 1 : 0);
      Eigen::MatrixXd j_x = Eigen::MatrixXd::Zero(max_rows, local_cols);
      int k_rows = 0, outgoing = -1, outgoing_rows = 0;

      for (size_t index = 0; index < count; ++index) {
        const auto& target = window_[index];
        const auto found = target.observations.find(lm.id);
        if (found == target.observations.end()) {
          continue;
        }
        auto add_cam = [&](const CameraModel& camera, const CameraIntrinsics& intr,
                           const SE3d& camera_extr, const Vec2d& uv, const Vec2d& velocity,
                           bool velocity_known, double sigma_scale, const Vec3d& cov) {
          const bool timed = backend_cfg_.estimate_td && lm.timed_ray && velocity_known;
          const Vec3d observed_ray = timed ? ray_current : nominal_ray;
          const Vec3d host_scaled = extr.so3() * observed_ray + lm.rho * extr.translation();
          const RowPoseEval rp =
              EvalRollingShutterRowPose(static_cast<int>(index), uv.y(), intr, false);
          const auto target_cam = rp.t_w_b * camera_extr;
          const Vec3d scaled =
              target_cam.so3().inverse() *
              (host_it->t_w_b.so3() * host_scaled +
               lm.rho * (host_it->t_w_b.translation() - target_cam.translation()));
          Vec2d predicted;
          if (!camera.Project(scaled, &predicted)) {
            return;
          }
          Vec2d error = predicted - uv - velocity * (timed ? td_delta_ : 0.0);
          const Mat2d w =
              PatchWhitener(cov, backend_cfg_.pixel_noise_sigma * std::max(1., sigma_scale));
          if (!cov.isZero(0))
            error = w * error;
          const double norm = error.norm();
          if (norm > 15.0) {
            return;
          }
          const Vec3d host_j =
              extr.so3() * (backend_cfg_.fej && host_it->frozen ? first_ray : observed_ray) +
              rho_j * extr.translation();
          const SE3d& host_pose = host_it->PoseJac();
          const RowPoseEval rp_j =
              EvalRollingShutterRowPose(static_cast<int>(index), uv.y(), intr, true);
          const SE3d& target_pose = rp_j.t_w_b;
          const auto target_cam_j = target_pose * camera_extr;
          const Mat3d rot = target_cam_j.rotationMatrix().transpose();
          const Vec3d body = target_pose.so3().inverse() *
                             (host_pose.so3() * host_j +
                              rho_j * (host_pose.translation() - target_pose.translation()));
          const Vec3d local =
              camera_extr.so3().inverse() * (body - rho_j * camera_extr.translation());
          Eigen::Matrix<double, 2, 3> proj;
          Vec2d unused;
          if (!camera.Project(local, &unused, &proj)) {
            return;
          }

          if (!cov.isZero(0))
            proj = w * proj;
          const double sqrt_w = std::sqrt(PixelLoss(backend_cfg_, sigma_scale).Weight(norm)) *
                                inv_px_sigma / std::max(1.0, sigma_scale);
          Eigen::Matrix<double, 2, 6> jhost, jtarget;
          jhost.leftCols<3>() = rho_j * proj * rot;
          jtarget.leftCols<3>() = -jhost.leftCols<3>();
          jhost.rightCols<3>() = -proj * rot * host_pose.rotationMatrix() * SO3d::hat(host_j);
          jtarget.rightCols<3>() = proj * camera_extr.rotationMatrix().transpose() * SO3d::hat(body);
          const Vec2d depth =
              proj * rot * ((host_pose * extr).translation() - target_cam_j.translation());

          if (free_ray)
            j_point.block<2, 2>(k_rows, 0) =
                sqrt_w * proj * rot * (host_pose * extr).rotationMatrix().leftCols<2>();
          j_point.block<2, 1>(k_rows, free_ray ? 2 : 0) = sqrt_w * depth;
          e_l.segment<2>(k_rows) = sqrt_w * error;
          j_x.block<2, 6>(k_rows, host_local_slot * 6) += sqrt_w * jhost;

          const bool split_endpoints = (rp_j.w_b > 0.0 && rp_j.idx_b != rp_j.idx_a);
          if (!split_endpoints) {
            Eigen::Matrix<double, 2, 6> jt_a = jtarget;
            if (intr.line_readout_time_s > 0.0) {
              jt_a.rightCols<3>() = jtarget.rightCols<3>() * rp_j.r_row_to_a;
            }
            j_x.block<2, 6>(k_rows, local_kf_slot(rp_j.idx_a) * 6) += sqrt_w * jt_a;
          } else {
            Eigen::Matrix<double, 2, 6> jt_a, jt_b;
            jt_a.leftCols<3>() = rp_j.w_a * jtarget.leftCols<3>();
            jt_a.rightCols<3>() = rp_j.w_a * (jtarget.rightCols<3>() * rp_j.r_row_to_a);
            jt_b.leftCols<3>() = rp_j.w_b * jtarget.leftCols<3>();
            jt_b.rightCols<3>() = rp_j.w_b * (jtarget.rightCols<3>() * rp_j.r_row_to_b);
            j_x.block<2, 6>(k_rows, local_kf_slot(rp_j.idx_a) * 6) += sqrt_w * jt_a;
            j_x.block<2, 6>(k_rows, local_kf_slot(rp_j.idx_b) * 6) += sqrt_w * jt_b;
          }
          if (timed && local_td_col >= 0) {
            const Vec2d jt =
                proj * rot * (host_pose * extr).rotationMatrix() * lm.ray_velocity - w * velocity;
            j_x.block<2, 1>(k_rows, local_td_col) += sqrt_w * jt;
          }
          k_rows += 2;
        };

        if (static_cast<int>(index) == marg_idx)
          outgoing = k_rows;
        const auto& feature = found->second;
        const bool age_ok_for_td = feature.age >= backend_cfg_.td_min_track_age;
        add_cam(*cam_left_, rig_cfg_.left, extr, feature.uv_left, feature.velocity_left,
                age_ok_for_td && feature.LeftVelocityKnown(), feature.obs_sigma_scale,
                feature.left_cov_px2);
        if (feature.has_right) {
          add_cam(*cam_right_, rig_cfg_.right, rig_cfg_.t_b_c1, feature.uv_right,
                  feature.velocity_right, age_ok_for_td && feature.RightVelocityKnown(),
                  feature.RightSigmaScale(), feature.right_cov_px2);
        }
        if (static_cast<int>(index) == marg_idx)
          outgoing_rows = k_rows - outgoing;
      }

      if (conditional &&
          !detail::PrepareConditionalRows(j_point, j_x, e_l, k_rows, outgoing, outgoing_rows))
        continue;
      if (k_rows >= 2) {
        const int rank = detail::EliminateTrack(j_point, j_x, e_l, k_rows);
        if (conditional && rank != j_point.cols())
          continue;
        const int keep_rows = k_rows - rank;
        if (keep_rows > 0 && (rank > 0 || free_ray)) {
          if (conditional && trace)
            trace->conditional_rows += keep_rows;
          const int row0 = alloc_rows(keep_rows);
          for (size_t slot = 0; slot < touched_kfs.size(); ++slot) {
            const int dst_col = kf_col[static_cast<size_t>(touched_kfs[slot])];
            aug.block(row0, dst_col, keep_rows, 6) =
                j_x.block(rank, static_cast<int>(slot) * 6, keep_rows, 6);
          }
          if (local_td_col >= 0 && td_col >= 0)
            aug.block(row0, td_col, keep_rows, 1) = j_x.block(rank, local_td_col, keep_rows, 1);
          aug.block(row0, col_e, keep_rows, 1) = e_l.segment(rank, keep_rows);
        }
      }
      if (conditional)
        continue;  // Surviving views and their landmark remain live.
      marginalized_landmarks->push_back(fid);
      continue;
    }

    // 3-DoF Euclidean XYZ landmark eliminated via Householder QR on J_lm (k x 3).
    const Vec3d& p_w = lm_it->second.p_w;
    const int max_rows = num_views * 2;
    Eigen::Matrix<double, Eigen::Dynamic, 3> j_l(max_rows, 3);
    Eigen::VectorXd e_l(max_rows);
    std::vector<int> touched_kfs;
    touched_kfs.reserve(obs_list.size() + 2);
    auto local_kf_slot = [&](int kidx) -> int {
      for (size_t s = 0; s < touched_kfs.size(); ++s) {
        if (touched_kfs[s] == kidx) return static_cast<int>(s);
      }
      touched_kfs.push_back(kidx);
      return static_cast<int>(touched_kfs.size() - 1);
    };
    for (const auto& o : obs_list) {
      (void)local_kf_slot(o.kf_idx);
      if (o.kf_idx > 0) (void)local_kf_slot(o.kf_idx - 1);
      if (o.kf_idx + 1 < n_kf) (void)local_kf_slot(o.kf_idx + 1);
    }
    Eigen::MatrixXd j_x = Eigen::MatrixXd::Zero(max_rows, static_cast<int>(touched_kfs.size()) * 6);
    int k_rows = 0;

    auto accumulate_camera = [&](int kf_idx, const CameraIntrinsics& intr, const SE3d& t_b_c,
                                 const Mat3d& r_bc_t, const CameraModel& cam, const Vec2d& uv_meas,
                                 double sigma_scale) {
      const RowPoseEval rp = EvalRollingShutterRowPose(kf_idx, uv_meas.y(), intr, false);
      const SE3d& t_w_b = rp.t_w_b;
      const Vec3d p_b = t_w_b.so3().inverse() * (p_w - t_w_b.translation());
      const Vec3d p_c = t_b_c.inverse() * p_b;
      Vec2d uv_pred;
      Eigen::Matrix<double, 2, 3> j_proj;
      if (!cam.Project(p_c, &uv_pred, &j_proj)) {
        return;
      }
      const Vec2d err = uv_pred - uv_meas;
      const double err_norm = err.norm();
      if (err_norm > 15.0) {
        return;
      }
      const double sqrt_w = std::sqrt(PixelLoss(backend_cfg_, sigma_scale).Weight(err_norm)) *
                            inv_px_sigma / std::max(1.0, sigma_scale);

      const Mat3d r_wc_t = r_bc_t * t_w_b.so3().matrix().transpose();
      Eigen::Matrix<double, 3, 6> d_pc_d_pose;
      d_pc_d_pose.block<3, 3>(0, 0) = -r_wc_t;
      d_pc_d_pose.block<3, 3>(0, 3) = r_bc_t * SO3d::hat(p_b);

      const Eigen::Matrix<double, 2, 6> j_pose = j_proj * d_pc_d_pose;
      const Eigen::Matrix<double, 2, 3> j_lm = j_proj * r_wc_t;

      j_l.block<2, 3>(k_rows, 0) = sqrt_w * j_lm;
      e_l.segment<2>(k_rows) = sqrt_w * err;

      if (rp.w_b <= 0.0 || rp.idx_b == rp.idx_a) {
        Eigen::Matrix<double, 2, 6> j_a = j_pose;
        if (intr.line_readout_time_s > 0.0) {
          j_a.rightCols<3>() = j_pose.rightCols<3>() * rp.r_row_to_a;
        }
        j_x.block<2, 6>(k_rows, local_kf_slot(rp.idx_a) * 6) += sqrt_w * j_a;
      } else {
        Eigen::Matrix<double, 2, 6> j_a, j_b;
        j_a.leftCols<3>() = rp.w_a * j_pose.leftCols<3>();
        j_a.rightCols<3>() = rp.w_a * (j_pose.rightCols<3>() * rp.r_row_to_a);
        j_b.leftCols<3>() = rp.w_b * j_pose.leftCols<3>();
        j_b.rightCols<3>() = rp.w_b * (j_pose.rightCols<3>() * rp.r_row_to_b);
        j_x.block<2, 6>(k_rows, local_kf_slot(rp.idx_a) * 6) += sqrt_w * j_a;
        j_x.block<2, 6>(k_rows, local_kf_slot(rp.idx_b) * 6) += sqrt_w * j_b;
      }
      k_rows += 2;
    };

    for (const auto& o : obs_list) {
      accumulate_camera(o.kf_idx, rig_cfg_.left, rig_cfg_.t_b_c0, r_bc0_t, *cam_left_,
                        o.feat->uv_left, o.feat->obs_sigma_scale);
      if (o.feat->has_right) {
        accumulate_camera(o.kf_idx, rig_cfg_.right, rig_cfg_.t_b_c1, r_bc1_t, *cam_right_,
                          o.feat->uv_right, o.feat->RightSigmaScale());
      }
    }

    if (k_rows >= 4) {
      const Eigen::HouseholderQR<Eigen::Matrix<double, Eigen::Dynamic, 3>> qr_l(
          j_l.topRows(k_rows));
      const auto& r_mat = qr_l.matrixQR();
      if (std::abs(r_mat(0, 0)) > 1e-5 && std::abs(r_mat(1, 1)) > 1e-5 &&
          std::abs(r_mat(2, 2)) > 1e-5) {
        const Eigen::MatrixXd q_jx = qr_l.householderQ().transpose() * j_x.topRows(k_rows);
        const Eigen::VectorXd q_e = qr_l.householderQ().transpose() * e_l.head(k_rows);
        const int keep_rows = k_rows - 3;
        const int row0 = alloc_rows(keep_rows);
        for (size_t s_idx = 0; s_idx < touched_kfs.size(); ++s_idx) {
          const int dst_col = kf_col[static_cast<size_t>(touched_kfs[s_idx])];
          aug.block(row0, dst_col, keep_rows, 6) =
              q_jx.block(3, static_cast<int>(s_idx) * 6, keep_rows, 6);
        }
        aug.block(row0, col_e, keep_rows, 1) = q_e.tail(keep_rows);
      }
    }
    marginalized_landmarks->push_back(fid);
  }

  // Note: short-term local map micro-loop observations are intentionally NOT baked into the
  // recursive Householder QR marginalization prior so the prior preserves exact 4-DoF FEJ gauge
  // invariance and never double-counts or distorts inertial state covariances.

  // Guarantee at least (m + r) rows so HouseholderQR directly yields an r x r upper-triangular R_rr.
  if (cur_row < state_size) {
    (void)alloc_rows(state_size - cur_row);
  }
  *aug_out = aug.topRows(cur_row);
}

void SlidingWindowSmoother::MarginalizeKeyframe(int marg_idx, StageTrace* trace) {
  const int n_kf = static_cast<int>(window_.size());
  if (n_kf <= 1 || marg_idx < 0 || marg_idx >= n_kf) {
    return;
  }

  // True Jacobian-domain square-root Householder QR marginalization (never forms H = J^T J).
  Eigen::MatrixXd aug;
  std::vector<FeatureId> marg_landmarks;
  BuildMarginalizationSquareRootSystem(marg_idx, &aug, &marg_landmarks, trace);

  const int m = kStateDim;
  const int r = (n_kf - 1) * kStateDim + (backend_cfg_.estimate_td ? 1 : 0);
  const int state_size = m + r;

  std::vector<int> rem_indices;
  rem_indices.reserve(static_cast<size_t>(n_kf - 1));
  for (int i = 0; i < n_kf; ++i) {
    if (i != marg_idx) {
      rem_indices.push_back(i);
    }
  }

  // Single Householder QR on [A_m | A_r] eliminates the m marginalized columns (top m rows) and
  // leaves an exact upper-triangular square-root information factor R_rr in block(m, m, r, r).
  Eigen::HouseholderQR<Eigen::MatrixXd> qr(aug.leftCols(state_size));
  const Eigen::VectorXd rhs = qr.householderQ().transpose() * aug.col(state_size);
  Eigen::MatrixXd r_rr =
      qr.matrixQR().block(m, m, r, r).triangularView<Eigen::Upper>();
  Eigen::VectorXd e_r = rhs.segment(m, r);

  if (backend_cfg_.fej) {
    // Project the 4-DoF unobservable (x, y, z, yaw) gauge nullspace directly out of the square-root
    // factor: R_proj = R_rr * (I - B B^T), preserving R_proj^T R_proj = P H P and R_proj^T e_r = P b.
    Eigen::MatrixXd gauge = Eigen::MatrixXd::Zero(r, 4);
    for (size_t index = 0; index < rem_indices.size(); ++index) {
      const auto& state = window_[static_cast<size_t>(rem_indices[index])];
      const auto& pose = state.PoseJac();
      const int offset = static_cast<int>(index) * kStateDim;
      gauge.block<3, 3>(offset, 0).setIdentity();
      gauge.block<3, 1>(offset, 3) = Vec3d::UnitZ().cross(pose.translation());
      gauge.block<3, 1>(offset + 3, 3) = pose.so3().inverse() * Vec3d::UnitZ();
      gauge.block<3, 1>(offset + 6, 3) = Vec3d::UnitZ().cross(state.VelocityJac());
    }
    const Eigen::MatrixXd basis =
        gauge.householderQr().householderQ() * Eigen::MatrixXd::Identity(r, 4);
    const Eigen::MatrixXd r_proj = r_rr - (r_rr * basis) * basis.transpose();
    Eigen::HouseholderQR<Eigen::MatrixXd> qr_proj(r_proj);
    prior_sqrt_info_ = qr_proj.matrixQR().topLeftCorner(r, r).triangularView<Eigen::Upper>();
    prior_residual_ = qr_proj.householderQ().transpose() * e_r;
  } else {
    prior_sqrt_info_ = std::move(r_rr);
    prior_residual_ = std::move(e_r);
  }

  // The prior owns the outgoing segment except for any reserved stereo pair.
  // A continuing frontend track can start a new depth segment using later
  // exposures. Erase the consumed pixels as well as the old depth so none
  // of those measurements can enter the new segment a second time.
  for (const FeatureId fid : marg_landmarks) {
    if (backend_cfg_.inverse_depth) {
      const bool reserve_latest = ReserveLatestStereo(landmarks_.at(fid));
      for (auto& kf : window_) {
        if (!reserve_latest || kf.id != window_.back().id)
          kf.observations.erase(fid);
      }
      landmarks_.erase(fid);
    } else {
      landmarks_.at(fid).marginalized = true;
    }
  }

  // Clear pairwise IMU / edge links from window_[marg_idx] -> window_[marg_idx + 1] since those
  // factors have been absorbed into prior_sqrt_info_ (prevents double-counting!).
  if (marg_idx + 1 < n_kf) {
    auto& next_kf = window_[static_cast<size_t>(marg_idx + 1)];
    next_kf.preint_from_prev.reset();
    next_kf.edge_factor_from_prev.valid = false;
  }

  if (backend_cfg_.inverse_depth) {
    const FrameId removed = window_[marg_idx].id;
    for (auto& [id, lm] : landmarks_) {
      if (!lm.marginalized && lm.host == removed) {
        const Vec3d world = WorldPoint(lm, td_delta_);
        if (!SetHost(lm, world, removed, false))
          lm.marginalized = true;
      }
    }
  }
  window_.erase(window_.begin() + marg_idx);

  if (backend_cfg_.inverse_depth)
    TriangulateNewLandmarks(window_.back());

  prior_td_ = td_delta_;
  if (backend_cfg_.fej) {
    for (auto& state : window_)
      if (!state.frozen)
        state.frozen = KeyframeState::Point{state.t_w_b, state.velocity_w, state.bias};
  }
  // Save linearization point for the remaining keyframes in the prior (same order as rem_indices).
  prior_lin_poses_.clear();
  prior_lin_vels_.clear();
  prior_lin_biases_.clear();
  prior_kf_ids_.clear();
  Eigen::VectorXd shift = Eigen::VectorXd::Zero(r);
  for (const auto& kf : window_) {
    if (kf.frozen) {
      const int offset = prior_kf_ids_.size() * kStateDim;
      shift.segment<3>(offset) = kf.t_w_b.translation() - kf.PoseJac().translation();
      shift.segment<3>(offset + 3) = (kf.PoseJac().so3().inverse() * kf.t_w_b.so3()).log();
      shift.segment<3>(offset + 6) = kf.velocity_w - kf.VelocityJac();
      shift.segment<3>(offset + 9) = kf.bias.gyro - kf.BiasJac().gyro;
      shift.segment<3>(offset + 12) = kf.bias.accel - kf.BiasJac().accel;
    }
    prior_lin_poses_.push_back(kf.PoseJac());
    prior_lin_vels_.push_back(kf.VelocityJac());
    prior_lin_biases_.push_back(kf.BiasJac());
    prior_kf_ids_.push_back(kf.id);
  }

  if (backend_cfg_.fej)
    prior_residual_ -= prior_sqrt_info_ * shift;
  PruneDeadLandmarks();
}

void SlidingWindowSmoother::PruneDeadLandmarks() {
  std::unordered_set<FeatureId> alive;
  for (const auto& kf : window_) {
    for (const auto& [fid, _] : kf.observations) {
      alive.insert(fid);
    }
  }
  for (auto it = landmarks_.begin(); it != landmarks_.end();) {
    if (!alive.contains(it->first)) {
      it = landmarks_.erase(it);
    } else {
      ++it;
    }
  }
}

SE3d SlidingWindowSmoother::LastKeyframePose() const noexcept {
  if (window_.empty()) {
    return SE3d();
  }
  if (last_was_non_kf_ && window_.size() >= 2) {
    return window_[window_.size() - 2].t_w_b;
  }
  return window_.back().t_w_b;
}

FrameId SlidingWindowSmoother::LastKeyframeId() const noexcept {
  if (window_.empty()) {
    return 0;
  }
  if (last_was_non_kf_ && window_.size() >= 2) {
    return window_[window_.size() - 2].id;
  }
  return window_.back().id;
}

SlidingWindowSmoother::SmootherSnapshot SlidingWindowSmoother::CaptureSnapshot() const {
  SmootherSnapshot snap;
  for (const auto& kf : window_) {
    KeyframeState copy;
    copy.frozen = kf.frozen;
    copy.id = kf.id;
    copy.timestamp_ns = kf.timestamp_ns;
    copy.exposure_ns = kf.exposure_ns;
    copy.velocity_reference_ns = kf.velocity_reference_ns;
    copy.t_w_b = kf.t_w_b;
    copy.velocity_w = kf.velocity_w;
    copy.omega_b = kf.omega_b;
    copy.bias = kf.bias;
    copy.observations = kf.observations;
    copy.local_map_obs = kf.local_map_obs;
    if (kf.preint_from_prev) {
      copy.preint_from_prev = std::make_unique<ImuPreintegrator>(*kf.preint_from_prev);
    }
    copy.edge_factor_from_prev = kf.edge_factor_from_prev;
    copy.is_stationary = kf.is_stationary;
    copy.stereo_motion = kf.stereo_motion;
    copy.has_zaru = kf.has_zaru;
    copy.zaru_gyro_mean = kf.zaru_gyro_mean;
    copy.wheel = kf.wheel;
    snap.window.push_back(std::move(copy));
  }
  snap.landmarks = landmarks_;
  snap.prior_sqrt_info = prior_sqrt_info_;
  snap.prior_residual = prior_residual_;
  snap.prior_lin_poses = prior_lin_poses_;
  snap.prior_lin_vels = prior_lin_vels_;
  snap.prior_lin_biases = prior_lin_biases_;
  snap.prior_kf_ids = prior_kf_ids_;
  snap.td_delta = td_delta_;
  snap.prior_td = prior_td_;
  snap.last_was_non_kf = last_was_non_kf_;
  snap.imu_since_last_kf = imu_since_last_kf_;
  snap.stationary_observations = stationary_observations_;
  snap.low_vision_streak = low_vision_streak_;
  snap.imu_quiet_streak = imu_quiet_streak_;
  snap.gauge_shift = pending_gauge_shift_;
  snap.next_frame_id = next_frame_id_;
  return snap;
}

void SlidingWindowSmoother::RestoreSnapshot(SmootherSnapshot&& snap) {
  window_ = std::move(snap.window);
  landmarks_ = std::move(snap.landmarks);
  prior_sqrt_info_ = std::move(snap.prior_sqrt_info);
  prior_residual_ = std::move(snap.prior_residual);
  prior_lin_poses_ = std::move(snap.prior_lin_poses);
  prior_lin_vels_ = std::move(snap.prior_lin_vels);
  prior_lin_biases_ = std::move(snap.prior_lin_biases);
  prior_kf_ids_ = std::move(snap.prior_kf_ids);
  td_delta_ = snap.td_delta;
  prior_td_ = snap.prior_td;
  last_was_non_kf_ = snap.last_was_non_kf;
  imu_since_last_kf_ = std::move(snap.imu_since_last_kf);
  stationary_observations_ = std::move(snap.stationary_observations);
  low_vision_streak_ = snap.low_vision_streak;
  imu_quiet_streak_ = snap.imu_quiet_streak;
  pending_gauge_shift_ = snap.gauge_shift;
  next_frame_id_ = snap.next_frame_id;
}

bool SlidingWindowSmoother::IsPriorHealthy() const {
  if (prior_sqrt_info_.rows() == 0 || prior_sqrt_info_.cols() == 0) {
    return true;
  }
  if (!prior_sqrt_info_.allFinite() || !prior_residual_.allFinite() ||
      prior_sqrt_info_.rows() != prior_residual_.size()) {
    return false;
  }
  // Fast O(r^2) upper-triangular norm check: since Householder QR never squares condition numbers,
  // skip expensive O(r^3) JacobiSVD on healthy matrices and only run SVD if bounds look tight.
  const double frob = prior_sqrt_info_.norm();
  if (!std::isfinite(frob)) {
    return false;
  }
  if (frob <= 1e-12) {
    return true;
  }
  const double max_diag = prior_sqrt_info_.diagonal().cwiseAbs().maxCoeff();
  if (max_diag > 1e8) {
    return false;
  }
  if (frob < 1e7) {
    return true;
  }
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(prior_sqrt_info_);
  const auto& sv = svd.singularValues();
  if (sv.size() == 0 || !sv.allFinite()) {
    return false;
  }
  const double max_sv = sv(0);
  if (max_sv > 1e8) {
    return false;
  }
  if (max_sv <= 1e-12) {
    return true;
  }
  double min_active_sv = max_sv;
  for (Eigen::Index i = 0; i < sv.size(); ++i) {
    if (sv(i) > 1e-6 * max_sv) {
      min_active_sv = std::min(min_active_sv, sv(i));
    }
  }
  return (max_sv / std::max(min_active_sv, 1e-12)) < 1e9;
}

void SlidingWindowSmoother::ResetPriorToFrontAnchor() {
  if (window_.empty()) {
    return;
  }
  prior_sqrt_info_ = Eigen::MatrixXd::Zero(kStateDim, kStateDim);
  prior_sqrt_info_.block<3, 3>(0, 0) = Mat3d::Identity() * 1e2;
  prior_sqrt_info_.block<3, 3>(3, 3) = Mat3d::Identity() * 50.0;
  prior_sqrt_info_.block<3, 3>(9, 9) = Mat3d::Identity() * 50.0;
  prior_sqrt_info_.block<3, 3>(12, 12) = Mat3d::Identity() * 10.0;
  if (backend_cfg_.fej) {
    const Vec3d axis = window_.front().PoseJac().so3().inverse() * Vec3d::UnitZ();
    prior_sqrt_info_.block<3, 3>(0, 0).setZero();
    prior_sqrt_info_.block<3, 3>(3, 3) = 50.0 * (Mat3d::Identity() - axis * axis.transpose());
  }
  prior_residual_ = Eigen::VectorXd::Zero(kStateDim);
  prior_lin_poses_ = {window_.front().t_w_b};
  prior_lin_vels_ = {window_.front().velocity_w};
  prior_lin_biases_ = {window_.front().bias};
  prior_kf_ids_ = {window_.front().id};
}

void SlidingWindowSmoother::CommitPendingFrame(StageTrace* trace) {
  if (!has_pending_commit_) {
    return;
  }
  const bool is_kf = pending_is_kf_;
  has_pending_commit_ = false;
  pending_snapshot_.reset();

  if (backend_cfg_.estimate_td && !backend_cfg_.hold_td_at_nominal &&
      backend_cfg_.td_absorb_thresh_s > 0.0) {
    if (std::abs(td_delta_) > backend_cfg_.td_absorb_thresh_s) {
      ++td_absorb_streak_;
      if (td_absorb_streak_ >= 10) {
        pending_td_absorb_ += td_delta_;
        td_delta_ = 0.0;
        prior_td_ = 0.0;
        td_absorb_streak_ = 0;
      }
    } else {
      td_absorb_streak_ = 0;
    }
  }

  if (is_kf) {
    last_was_non_kf_ = false;
    imu_since_last_kf_.clear();
    while (window_.size() > static_cast<size_t>(std::max(1, backend_cfg_.window_size))) {
      const int index = SelectKeyframeToMarginalize();
      if (trace)
        trace->marginal_index = index;
      MarginalizeKeyframe(index, trace);
      if (!IsPriorHealthy()) {
        if (trace)
          trace->reset_prior = true;
        ResetPriorToFrontAnchor();
      }
    }
  } else {
    last_was_non_kf_ = true;
  }
}

// A temporary frame can be replaced during the next update. Integrating
// through it must not split a physical IMU step into extra noise samples.
static void AppendImuInterval(std::vector<ImuSample>& history, std::span<const ImuSample> next) {
  if (!history.empty() && !next.empty()) {
    if (history.back().interpolated)
      history.pop_back();
    if (next.front().interpolated)
      next = next.subspan(1);
  }
  history.insert(history.end(), next.begin(), next.end());
}

VioEstimate SlidingWindowSmoother::RollbackAndPropagateImu(
    TimestampNs timestamp_ns, std::span<const ImuSample> imu_since_prev) {
  if (pending_snapshot_.has_value()) {
    RestoreSnapshot(std::move(*pending_snapshot_));
    pending_snapshot_.reset();
  }
  has_pending_commit_ = false;
  pending_is_kf_ = false;

  for (const auto& s : MeasuredImu(imu_since_prev)) {
    recent_imu_.push_back(s);
  }
  const TimestampNs imu_cutoff_ns = timestamp_ns - 250'000'000;
  while (recent_imu_.size() > 6 && recent_imu_.front().timestamp_ns < imu_cutoff_ns) {
    recent_imu_.pop_front();
  }
  AppendImuInterval(imu_since_last_kf_, imu_since_prev);
  low_vision_streak_ = std::min(low_vision_streak_ + 1, 20);

  VioEstimate est;
  est.timestamp_ns = timestamp_ns;
  est.tracking_state = TrackingState::kDegraded;
  est.valid_output = false;
  est.status = VioHealthStatus::kTrackingLost;
  if (window_.empty()) {
    return est;
  }

  const auto& anchor = window_.back();
  est.frame_id = anchor.id;
  est.bias = anchor.bias;
  est.td_correction_s = td_delta_;
  est.t_w_b = anchor.t_w_b;
  est.velocity_w = anchor.velocity_w;

  if (backend_cfg_.use_imu && !imu_since_last_kf_.empty()) {
    ImuPreintegrator pi(imu_cfg_, anchor.bias);
    TimestampNs t_cursor = anchor.timestamp_ns;
    Vec3d pg = imu_since_last_kf_.front().gyro_radps;
    Vec3d pa = imu_since_last_kf_.front().accel_mps2;
    for (const auto& s : imu_since_last_kf_) {
      if (s.timestamp_ns <= t_cursor) {
        pg = s.gyro_radps;
        pa = s.accel_mps2;
        continue;
      }
      pi.Integrate(pg, pa, s.gyro_radps, s.accel_mps2, NsToSec(s.timestamp_ns - t_cursor), s.noise);
      t_cursor = s.timestamp_ns;
      pg = s.gyro_radps;
      pa = s.accel_mps2;
    }
    if (timestamp_ns > t_cursor) {
      pi.Integrate(pg, pa, pg, pa, NsToSec(timestamp_ns - t_cursor),
                   imu_since_last_kf_.back().noise);
    }
    pi.PredictState(anchor.t_w_b, anchor.velocity_w, anchor.bias, gravity_w_, &est.t_w_b,
                    &est.velocity_w);
    // Apply ZUPT clamp during degraded propagation if IMU indicates static.
    if (backend_cfg_.enable_zupt && recent_imu_.size() >= 10) {
      Vec3d g_mean = Vec3d::Zero();
      Vec3d a_mean = Vec3d::Zero();
      for (const auto& s : recent_imu_) {
        g_mean += s.gyro_radps - anchor.bias.gyro;
        a_mean += s.accel_mps2;
      }
      const double inv_n = 1.0 / static_cast<double>(recent_imu_.size());
      g_mean *= inv_n;
      a_mean *= inv_n;
      double a_var = 0.0;
      for (const auto& s : recent_imu_) {
        a_var += (s.accel_mps2 - a_mean).squaredNorm();
      }
      a_var *= inv_n;
      if (g_mean.norm() < backend_cfg_.zupt_gyro_thresh_radps &&
          a_var < backend_cfg_.zupt_accel_var_thresh) {
        est.velocity_w.setZero();
        est.is_stationary = true;
      }
    }
  }
  return est;
}

std::optional<SE3d> SlidingWindowSmoother::TryRelocalizeLocal(const OpticalFlowResult& flow) const {
  if (!initialized_ || window_.empty() || flow.features.empty()) {
    return std::nullopt;
  }
  std::vector<cv::Point3f> pts_3d;
  std::vector<cv::Point2f> pts_norm;
  std::vector<Vec2d> pts_uv;
  for (const auto& feat : flow.features) {
    const auto it = landmarks_.find(feat.id);
    if (it == landmarks_.end() || !it->second.initialized || it->second.marginalized) {
      continue;
    }
    Vec3d b = Vec3d::Zero();
    if (!cam_left_->Unproject(feat.uv_left, &b) || b.z() < 0.15) {
      continue;
    }
    const Vec3d pw = WorldPoint(it->second, 0.0);
    if (!pw.allFinite()) {
      continue;
    }
    pts_3d.emplace_back(static_cast<float>(pw.x()), static_cast<float>(pw.y()),
                        static_cast<float>(pw.z()));
    pts_norm.emplace_back(static_cast<float>(b.x() / b.z()), static_cast<float>(b.y() / b.z()));
    pts_uv.push_back(feat.uv_left);
  }
  if (pts_3d.size() < 18) {
    return std::nullopt;
  }
  const cv::Mat k_eye = cv::Mat::eye(3, 3, CV_64F);
  const cv::Mat zero_dist = cv::Mat::zeros(4, 1, CV_64F);
  const double approx_f = std::max(100.0, 0.5 * (rig_cfg_.left.fx + rig_cfg_.left.fy));
  cv::Mat rvec, tvec, inliers;
  if (!cv::solvePnPRansac(pts_3d, pts_norm, k_eye, zero_dist, rvec, tvec, false, 150,
                          static_cast<float>(4.0 / approx_f), 0.99, inliers, cv::SOLVEPNP_EPNP) ||
      inliers.rows < 18) {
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
  const SE3d t_w_b = t_c0_w.inverse() * rig_cfg_.t_b_c0.inverse();
  const SE3d t_w_c0 = t_w_b * rig_cfg_.t_b_c0;
  std::vector<double> errs;
  errs.reserve(pts_3d.size());
  for (size_t i = 0; i < pts_3d.size(); ++i) {
    Vec2d proj;
    if (cam_left_->Project(t_w_c0.inverse() * Vec3d(pts_3d[i].x, pts_3d[i].y, pts_3d[i].z),
                           &proj)) {
      errs.push_back((proj - pts_uv[i]).norm());
    }
  }
  if (errs.size() < 15) {
    return std::nullopt;
  }
  std::nth_element(errs.begin(), errs.begin() + static_cast<std::ptrdiff_t>(errs.size() / 2),
                   errs.end());
  if (errs[errs.size() / 2] > 4.5) {
    return std::nullopt;
  }
  return t_w_b;
}

VioEstimate SlidingWindowSmoother::ReanchorRelocalizedPose(TimestampNs timestamp_ns,
                                                           const SE3d& t_w_b,
                                                           const OpticalFlowResult& flow,
                                                           const Vec3d& velocity_w) {
  const ImuBias prev_bias = window_.empty() ? ImuBias{} : window_.back().bias;
  const FrameId next_id = next_frame_id_;
  window_.clear();
  landmarks_.clear();
  imu_since_last_kf_.clear();
  last_was_non_kf_ = false;
  low_vision_streak_ = 0;
  imu_quiet_streak_ = 0;
  pending_snapshot_.reset();
  has_pending_commit_ = false;
  pending_is_kf_ = false;
  next_frame_id_ = next_id;

  KeyframeState kf;
  kf.id = next_frame_id_++;
  kf.exposure_ns = kf.timestamp_ns = timestamp_ns;
  kf.velocity_reference_ns = flow.velocity_reference_ns;
  kf.t_w_b = t_w_b;
  kf.velocity_w = velocity_w;
  kf.bias = prev_bias;
  kf.is_stationary = false;
  for (const auto& f : flow.features) {
    kf.observations[f.id] = BackendObservation(f);
  }
  window_.push_back(std::move(kf));
  TriangulateNewLandmarks(window_.back());
  ResetPriorToFrontAnchor();
  initialized_ = true;

  VioEstimate est;
  est.timestamp_ns = timestamp_ns;
  est.frame_id = window_.back().id;
  est.t_w_b = t_w_b;
  est.velocity_w = velocity_w;
  est.bias = prev_bias;
  est.tracked_features = static_cast<int>(flow.features.size());
  est.stereo_features = flow.num_stereo_matches;
  est.is_keyframe = true;
  est.tracking_state = TrackingState::kTracking;
  est.status = backend_cfg_.use_imu ? VioHealthStatus::kTrackingInertialReady
                                    : VioHealthStatus::kTrackingVisualReady;
  est.valid_output = true;
  return est;
}

double SlidingWindowSmoother::ComputeLatestPointInfoMinEig() const {
  if (window_.empty()) {
    return 0.0;
  }
  const auto& latest = window_.back();
  const Mat3d r_bc0_t = rig_cfg_.t_b_c0.so3().matrix().transpose();
  const Mat3d r_wc0_t = r_bc0_t * latest.t_w_b.so3().matrix().transpose();
  const double inv_var = 1.0 / (backend_cfg_.pixel_noise_sigma * backend_cfg_.pixel_noise_sigma);
  Mat6d h_pt = Mat6d::Zero();
  for (const auto& [fid, obs] : latest.observations) {
    const auto it = landmarks_.find(fid);
    if (it == landmarks_.end() || !it->second.initialized || it->second.marginalized) {
      continue;
    }
    const double td =
        (backend_cfg_.estimate_td && it->second.timed_ray && obs.LeftVelocityKnown()) ? td_delta_
                                                                                      : 0.0;
    const Vec3d pw = backend_cfg_.inverse_depth ? WorldPoint(it->second, td) : it->second.p_w;
    const Vec3d p_b = latest.t_w_b.so3().inverse() * (pw - latest.t_w_b.translation());
    const Vec3d p_c = rig_cfg_.t_b_c0.inverse() * p_b;
    Vec2d proj;
    Eigen::Matrix<double, 2, 3> j_proj;
    if (p_c.z() <= 0.15 || !cam_left_->Project(p_c, &proj, &j_proj)) {
      continue;
    }
    Eigen::Matrix<double, 3, 6> d_pc_dp;
    d_pc_dp.block<3, 3>(0, 0) = -r_wc0_t;
    d_pc_dp.block<3, 3>(0, 3) = r_bc0_t * SO3d::hat(p_b);
    const Eigen::Matrix<double, 2, 6> j = j_proj * d_pc_dp;
    const double w = inv_var / std::pow(std::max(1.0, obs.obs_sigma_scale), 2);
    h_pt += w * (j.transpose() * j);
  }
  const Eigen::SelfAdjointEigenSolver<Mat6d> eig(0.5 * (h_pt + h_pt.transpose()),
                                                 Eigen::EigenvaluesOnly);
  if (eig.info() != Eigen::Success) {
    return 0.0;
  }
  return std::max(0.0, eig.eigenvalues().minCoeff());
}

double SlidingWindowSmoother::EvaluateLatestEdgeChi2() const {
  if (window_.size() < 2 || !window_.back().edge_factor_from_prev.valid) {
    return -1.0;
  }
  const auto& kf_i = window_[window_.size() - 2];
  const auto& kf_j = window_.back();
  const auto& ef = kf_j.edge_factor_from_prev;
  const Mat3d r_i_t = kf_i.t_w_b.so3().matrix().transpose();
  const Vec3d dp_body = r_i_t * (kf_j.t_w_b.translation() - kf_i.t_w_b.translation());
  const Vec3d r_p = dp_body - ef.t_b_prev_curr.translation();
  const SO3d r_rel_pred = kf_i.t_w_b.so3().inverse() * kf_j.t_w_b.so3();
  const Vec3d r_r = (ef.t_b_prev_curr.so3().inverse() * r_rel_pred).log();
  Vec6d res;
  res.head<3>() = r_p;
  res.tail<3>() = r_r;
  return (ef.sqrt_info * res).squaredNorm();
}

std::vector<SlidingWindowSmoother::ActiveLandmarkSnapshot>
SlidingWindowSmoother::ActiveLandmarkSnapshots() const {
  std::vector<ActiveLandmarkSnapshot> out;
  out.reserve(landmarks_.size());
  for (const auto& [fid, lm] : landmarks_) {
    if (!lm.initialized || lm.marginalized || lm.is_dynamic) continue;
    const Vec3d pw = backend_cfg_.inverse_depth ? WorldPoint(lm, td_delta_) : lm.p_w;
    if (!pw.allFinite()) continue;
    int kf_obs = 0;
    int obs_views = 0;
    double reproj_sum = 0.0;
    int reproj_cnt = 0;
    for (const auto& kf : window_) {
      const auto it = kf.observations.find(fid);
      if (it == kf.observations.end()) continue;
      ++kf_obs;
      obs_views += it->second.has_right ? 2 : 1;
      const Vec3d p_c = (kf.t_w_b * rig_cfg_.t_b_c0).inverse() * pw;
      Vec2d uv;
      if (p_c.z() > 0.1 && cam_left_->Project(p_c, &uv)) {
        reproj_sum += (uv - it->second.uv_left).norm();
        ++reproj_cnt;
      }
    }
    if (obs_views < 2 || reproj_cnt == 0) continue;
    const double mean_reproj = reproj_sum / static_cast<double>(reproj_cnt);
    out.push_back({fid, pw, lm.host, kf_obs, mean_reproj});
  }
  return out;
}

bool SlidingWindowSmoother::HasActiveLandmark(FeatureId id) const {
  const auto it = landmarks_.find(id);
  return it != landmarks_.end() && !it->second.marginalized;
}

VioEstimate SlidingWindowSmoother::Update(const OpticalFlowResult& flow,
                                          std::span<const ImuSample> imu_since_prev,
                                          const std::optional<WheelSample>& wheel_sample,
                                          const std::optional<EdgePoseFactor>& edge_factor,
                                          bool defer_commit,
                                          std::span<const LocalMapObservation> local_map_obs,
                                          StageTrace* trace,
                                          const std::optional<Vec3d>& cruise_velocity_b) {
  const auto t0 = std::chrono::steady_clock::now();
  if (trace) {
    trace->Clear();
    trace->matches = flow.features;
  }
  VioEstimate est;
  est.timestamp_ns = flow.timestamp_ns;
  est.td_correction_s = td_delta_;
  est.tracked_features = static_cast<int>(flow.features.size());
  est.stereo_features = flow.num_stereo_matches;

  if (!initialized_ || window_.empty()) {
    est.status = VioHealthStatus::kUninitialized;
    return est;
  }

  has_pending_commit_ = false;
  pending_is_kf_ = false;
  if (defer_commit) {
    pending_snapshot_ = CaptureSnapshot();
  } else {
    pending_snapshot_.reset();
  }

  for (const auto& s : MeasuredImu(imu_since_prev)) {
    recent_imu_.push_back(s);
  }
  const TimestampNs imu_cutoff_ns = flow.timestamp_ns - 250'000'000;  // 0.25 s rolling window
  while (recent_imu_.size() > 6 && recent_imu_.front().timestamp_ns < imu_cutoff_ns) {
    recent_imu_.pop_front();
  }

  StereoMotion stereo_motion;
  bool curr_stationary = false;
  if (cruise_velocity_b) {
    // With IMU pre-roll, the initial state may already have been held
    // before a visual baseline was available. Seed velocity at the last
    // held exposure without moving the published origin or resetting IDs.
    if (window_.size() == 1 && window_.back().is_stationary && stationary_observations_ &&
        prior_lin_vels_.size() == 1 && prior_sqrt_info_.rows() >= 9) {
      RefreshStationaryAnchor();
      auto& anchor = window_.back();
      anchor.is_stationary = false;
      anchor.velocity_w = anchor.t_w_b.so3() * *cruise_velocity_b;
      if (anchor.frozen)
        anchor.frozen->velocity = anchor.velocity_w;
      prior_lin_vels_.front() = anchor.velocity_w;
      prior_sqrt_info_.block<3, 3>(6, 6) = Mat3d::Identity() * 50.;
    }
    // A resolved multi-exposure baseline can veto a one-frame ZUPT. Never
    // add another factor for pixels already used in the sliding window.
    stereo_motion = StereoMotion::kTranslation;
    imu_quiet_streak_ = 0;
  } else {
    curr_stationary = DetectStationary(flow, MeasuredImu(imu_since_prev), &stereo_motion);
  }
  // Preserve the last moving estimate and its preintegration on entry to a
  // stop. Otherwise replacing the temporary frame can join two distinct
  // stationary intervals and jump back to the earlier anchor.
  if (last_was_non_kf_ && curr_stationary && !window_.back().is_stationary) {
    last_was_non_kf_ = false;
    imu_since_last_kf_.clear();
  } else if (last_was_non_kf_ && window_.size() > 1) {
    if (backend_cfg_.inverse_depth) {
      const auto removed = window_.back().id;
      std::erase_if(landmarks_, [&](auto& entry) { return entry.second.host == removed; });
    }
    window_.pop_back();
  }

  // A held startup advances the IMU cursor while retaining the original
  // stereo observations. With sparse tracks the first resolved translation
  // can be several frames late. Reintegrate the onset from the existing
  // 250 ms buffer, only for that first translation with an unchanged anchor.
  if (stereo_motion == StereoMotion::kTranslation && window_.size() == 1 &&
      window_.back().is_stationary && window_.back().has_zaru &&
      flow.num_stereo_matches < backend_cfg_.min_tracked_for_non_kf &&
      !backend_cfg_.estimate_td && !backend_cfg_.refresh_stationary_anchor &&
      !backend_cfg_.enable_wheel_prior && !imu_since_prev.empty() &&
      !recent_imu_.empty() && imu_since_last_kf_.empty()) {
    auto& anchor = window_.back();
    const TimestampNs first = recent_imu_.front().timestamp_ns;
    const double limit = std::clamp(4. / std::max(1., imu_cfg_.nominal_rate_hz), .01, .1);
    TimestampNs last = first;
    bool continuous = first >= anchor.exposure_ns && first < anchor.timestamp_ns &&
                      first >= imu_cutoff_ns;
    for (const auto& m : recent_imu_) {
      const double dt = NsToSec(m.timestamp_ns - last);
      if (dt < 0. || dt > limit || (m.gyro_radps - anchor.bias.gyro).norm() > .045) {
        continuous = false;
        break;
      }
      last = m.timestamp_ns;
    }
    if (continuous && NsToSec(flow.timestamp_ns - last) <= limit) {
      for (const auto& m : recent_imu_) {
        if (m.timestamp_ns >= imu_since_prev.front().timestamp_ns)
          break;
        // Adjacent exposure intervals can share a measured endpoint.
        if (imu_since_last_kf_.empty() || imu_since_last_kf_.back().timestamp_ns < m.timestamp_ns)
          imu_since_last_kf_.push_back(m);
      }
      if (!imu_since_last_kf_.empty())
        anchor.timestamp_ns = first;
    }
  }
  AppendImuInterval(imu_since_last_kf_, imu_since_prev);

  const KeyframeState& prev_kf = window_.back();
  const bool prev_kf_stationary = prev_kf.is_stationary;

  Vec3d recent_gyro_mean = Vec3d::Zero();
  bool strict_zaru_eligible = false;
  if (!recent_imu_.empty()) {
    Vec3d recent_accel_mean = Vec3d::Zero();
    for (const auto& s : recent_imu_) {
      recent_gyro_mean += s.gyro_radps;
      recent_accel_mean += s.accel_mps2;
    }
    const double inv_n = 1.0 / static_cast<double>(recent_imu_.size());
    recent_gyro_mean *= inv_n;
    recent_accel_mean *= inv_n;

    if (recent_imu_.size() >= 10) {
      double recent_accel_var = 0.0;
      double recent_gyro_var = 0.0;
      for (const auto& s : recent_imu_) {
        recent_accel_var += (s.accel_mps2 - recent_accel_mean).squaredNorm();
        recent_gyro_var += (s.gyro_radps - recent_gyro_mean).squaredNorm();
      }
      recent_accel_var *= inv_n;
      const double recent_gyro_std = std::sqrt(recent_gyro_var * inv_n);
      const double bg_delta = (recent_gyro_mean - prev_kf.bias.gyro).norm();
      // Only enable ZARU on genuinely dead-still rigid rest (tabletop / stopped chassis);
      // never let Tier-2 handheld slow-motion holds (0.03-0.14 rad/s hand wobble) corrupt b_g.
      strict_zaru_eligible =
          (recent_accel_var < backend_cfg_.zupt_accel_var_thresh) &&
          (recent_gyro_std < backend_cfg_.zupt_gyro_thresh_radps) &&
          (bg_delta < std::max(0.025, backend_cfg_.zupt_gyro_thresh_radps));
    }
  }

  // A stationary single-state startup has no motion history to optimize.
  // Hold that pose while refining the gyro bias from the stationary IMU.
  if (curr_stationary && prev_kf_stationary && window_.size() == 1) {
    auto& anchor_kf = window_.back();
    anchor_kf.timestamp_ns = flow.timestamp_ns;
    // Retain the last stereo exposure until the type of departure is known.
    // Using startup pixels with a more recent IMU stamp makes a distant
    // turning scene look like a sudden translation during the free first step.
    if (backend_cfg_.estimate_td || backend_cfg_.refresh_stationary_anchor ||
        flow.velocity_reference_ns) {
      stationary_observations_ = flow.features;
      anchor_kf.velocity_reference_ns = flow.velocity_reference_ns;
    } else {
      stationary_observations_.reset();
    }
    anchor_kf.velocity_w.setZero();
    if (strict_zaru_eligible) {
      if (!anchor_kf.has_zaru) {
        anchor_kf.zaru_gyro_mean = recent_gyro_mean;
        anchor_kf.has_zaru = true;
      } else {
        anchor_kf.zaru_gyro_mean = 0.94 * anchor_kf.zaru_gyro_mean + 0.06 * recent_gyro_mean;
      }
      if (window_.size() == 1 && !prior_lin_biases_.empty()) {
        anchor_kf.bias.gyro = anchor_kf.zaru_gyro_mean;
        prior_lin_biases_[0].gyro = anchor_kf.bias.gyro;
        prior_sqrt_info_.block<3, 3>(9, 9) = Mat3d::Identity() * 500.0;
      }
    }
    imu_since_last_kf_.clear();
    last_was_non_kf_ = false;

    est.frame_id = anchor_kf.id;
    est.t_w_b = anchor_kf.t_w_b;
    est.velocity_w.setZero();
    est.bias = anchor_kf.bias;
    est.pose_covariance = Mat6d::Identity() * 1e-4;
    est.is_keyframe = false;
    est.is_stationary = true;
    est.median_flow_px = flow.median_flow_px;
    est.edge_aligned = false;
    est.edge_inliers = 0;
    est.status = VioHealthStatus::kTrackingInertialReady;
    est.valid_output = true;
    const auto t1 = std::chrono::steady_clock::now();
    est.backend_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return est;
  }

  if (backend_cfg_.estimate_td || backend_cfg_.refresh_stationary_anchor ||
      stereo_motion == StereoMotion::kPivotPending)
    RefreshStationaryAnchor();
  else
    stationary_observations_.reset();
  KeyframeState curr;
  curr.id = next_frame_id_++;
  curr.exposure_ns = curr.timestamp_ns = flow.timestamp_ns;
  curr.velocity_reference_ns = flow.velocity_reference_ns;
  curr.bias = prev_kf.bias;
  curr.wheel = wheel_sample;
  curr.is_stationary = curr_stationary;
  curr.stereo_motion = stereo_motion;
  if (curr_stationary && strict_zaru_eligible) {
    curr.has_zaru = true;
    curr.zaru_gyro_mean = recent_gyro_mean;
  }
  if (edge_factor.has_value() && edge_factor->valid && !curr.is_stationary) {
    curr.edge_factor_from_prev = *edge_factor;
  }
  for (const auto& f : flow.features) {
    curr.observations[f.id] = BackendObservation(f);
  }
  curr.local_map_obs.assign(local_map_obs.begin(), local_map_obs.end());

  // Preintegrate IMU from last keyframe to current frame and predict initial pose/velocity.
  if (backend_cfg_.use_imu && !imu_since_last_kf_.empty()) {
    auto preint = std::make_unique<ImuPreintegrator>(imu_cfg_, prev_kf.bias);
    TimestampNs t_cursor = prev_kf.timestamp_ns;
    Vec3d prev_g = imu_since_last_kf_.front().gyro_radps;
    Vec3d prev_a = imu_since_last_kf_.front().accel_mps2;
    for (const auto& s : imu_since_last_kf_) {
      if (s.timestamp_ns <= t_cursor) {
        prev_g = s.gyro_radps;
        prev_a = s.accel_mps2;
        continue;
      }
      const double dt = NsToSec(s.timestamp_ns - t_cursor);
      preint->Integrate(prev_g, prev_a, s.gyro_radps, s.accel_mps2, dt, s.noise);
      t_cursor = s.timestamp_ns;
      prev_g = s.gyro_radps;
      prev_a = s.accel_mps2;
    }
    if (flow.timestamp_ns > t_cursor) {
      const double dt = NsToSec(flow.timestamp_ns - t_cursor);
      preint->Integrate(prev_g, prev_a, prev_g, prev_a, dt, imu_since_last_kf_.back().noise);
    }
    preint->PredictState(prev_kf.t_w_b, prev_kf.velocity_w, prev_kf.bias, gravity_w_, &curr.t_w_b,
                         &curr.velocity_w);
    curr.omega_b = preint->EndGyroBody();
    if (curr.is_stationary &&
        (prev_kf_stationary ||
         (flow.median_flow_px >= 0.0 && flow.median_flow_px < 0.45 &&
          prev_kf.velocity_w.norm() > 0.6))) {
      // Keep stationary initial guess anchored inside the visual reprojection basin even if
      // prev_kf carried a stale velocity or accel-bias residual prior to ZUPT lock.
      curr.t_w_b = prev_kf.t_w_b;
      curr.velocity_w.setZero();
      curr.omega_b.setZero();
    }
    curr.preint_from_prev = std::move(preint);
  } else if (curr.edge_factor_from_prev.valid) {
    curr.t_w_b = prev_kf.t_w_b * curr.edge_factor_from_prev.t_b_prev_curr;
    curr.velocity_w = prev_kf.velocity_w;
  } else {
    curr.t_w_b = prev_kf.t_w_b;
    curr.velocity_w = prev_kf.velocity_w;
  }

  // Only hold an established stop. Keep the usual soft constraints during
  // braking, on missing observations, or when inertial and visual cues disagree.
  const bool hold_rest = backend_cfg_.hold_confirmed_rest && backend_cfg_.enable_lm &&
                         backend_cfg_.fej && curr.is_stationary && curr.has_zaru &&
                         prev_kf_stationary && prev_kf.has_zaru && curr.preint_from_prev &&
                         imu_quiet_streak_ >= 10 && !MeasuredImu(imu_since_prev).empty() &&
                         !backend_cfg_.enable_wheel_prior &&
                         prev_kf.velocity_w.norm() < 3. * backend_cfg_.zupt_vel_sigma_mps &&
                         flow.median_flow_px >= 0. && flow.median_flow_px < 0.45 &&
                         std::count_if(flow.features.begin(), flow.features.end(),
                                       [](const auto& f) { return f.age > 1; }) >= 15;
  if (trace) {
    trace->anchor_ns = prev_kf.timestamp_ns;
    trace->anchor_exposure_ns = prev_kf.exposure_ns;
    trace->anchor = prev_kf.t_w_b;
    trace->anchor_velocity = prev_kf.velocity_w;
    trace->anchor_bias = prev_kf.bias;
    trace->predicted = curr.t_w_b;
    trace->predicted_velocity = curr.velocity_w;
    for (const auto& kf : window_)
      trace->history.push_back({kf.timestamp_ns, kf.t_w_b, kf.t_w_b});
  }
  window_.push_back(std::move(curr));
  if (backend_cfg_.estimate_td)
    CompleteObservationVelocities();
  RejectImuInconsistentDynamicObservations();
  ReanchorLatestPoseWithPnP();
  if (trace) {
    trace->seed = window_.back().t_w_b;
    for (const auto& f : flow.features)
      trace->carried_points += HasActiveLandmark(f.id);
  }
  TriangulateNewLandmarks(window_.back());
  if (trace) {
    for (const auto& f : flow.features)
      trace->initialized_points += HasActiveLandmark(f.id);
    trace->initialized_points -= trace->carried_points;
  }

  // Update visual-drought streak AFTER PnP recovery so the first recovery frames emerging from a
  // dark tunnel or white flash retain blackout-recovery permission.
  int surviving_tracks = 0;
  for (const auto& f : flow.features) {
    if (f.age > 1) {
      ++surviving_tracks;
    }
  }
  if (surviving_tracks < 15 && flow.num_stereo_matches < 15) {
    low_vision_streak_ = std::min(low_vision_streak_ + 1, 20);
  } else {
    low_vision_streak_ = std::max(0, low_vision_streak_ - 1);
  }

  std::vector<Vec3d> before;
  if (backend_cfg_.height_revision_gain || backend_cfg_.scale_revision_gain) {
    before.reserve(window_.size() - 1);
    for (size_t i = 0; i + 1 < window_.size(); ++i)
      before.push_back(window_[i].t_w_b.translation());
  }
  std::optional<SmootherSnapshot> probe_input;
  if (trace && trace->probe_factors && !curr_stationary && backend_cfg_.enable_lm)
    probe_input = CaptureSnapshot();
  Mat6d pose_cov = Mat6d::Identity() * 1e-4;
  SolveWindow(&pose_cov, trace, true, hold_rest);

  // F8: Post-solve chi-squared gating on DT edge factor; drop outlier edge factor and re-solve.
  double edge_chi2 = -1.0;
  if (window_.size() >= 2 && window_.back().edge_factor_from_prev.valid) {
    edge_chi2 = EvaluateLatestEdgeChi2();
    if (edge_chi2 > edge_chi2_gate_) {
      window_.back().edge_factor_from_prev.valid = false;
      SolveWindow(&pose_cov, trace, true, hold_rest);
    }
  }
  if (trace) {
    trace->solved = window_.back().t_w_b;
    for (size_t i = 0; i < trace->history.size(); ++i)
      trace->history[i].after = window_[i].t_w_b;
  }
  // Use only the final solution, even if the edge factor triggered a second solve.
  // The reported covariance remains conditional on the local LM gauge.
  if (!before.empty())
    ShiftGauge(-WindowRevision(before));
  latest_point_info_min_eig_ = ComputeLatestPointInfoMinEig();

  const KeyframeState& solved = window_.back();
  const bool is_kf = (solved.is_stationary && !prev_kf_stationary) || ShouldBeKeyframe(flow) ||
                     solved.edge_factor_from_prev.valid;

  if (probe_input && is_kf)
    ProbeFactors(std::move(*probe_input), *trace);

  // Read-only visual reprojection error telemetry for the solved frame (zero effect on solver).
  {
    const SE3d t_c0_w = (solved.t_w_b * rig_cfg_.t_b_c0).inverse();
    double reproj_sum = 0.0;
    int reproj_cnt = 0;
    for (const auto& [fid, obs] : solved.observations) {
      const auto it = landmarks_.find(fid);
      if (it == landmarks_.end() || !it->second.initialized || it->second.marginalized ||
          it->second.is_dynamic) {
        continue;
      }
      const double td =
          (backend_cfg_.estimate_td && it->second.timed_ray && obs.LeftVelocityKnown()) ? td_delta_
                                                                                        : 0.0;
      const Vec3d pw = backend_cfg_.inverse_depth ? WorldPoint(it->second, td) : it->second.p_w;
      const Vec3d p_c = t_c0_w * pw;
      Vec2d proj;
      if (p_c.z() > 0.1 && cam_left_->Project(p_c, &proj)) {
        const Vec2d meas = obs.uv_left + obs.velocity_left * td;
        const double err = (proj - meas).norm();
        if (err < 25.0) {
          reproj_sum += err;
          ++reproj_cnt;
        }
      }
    }
    if (reproj_cnt > 0) {
      est.mean_reproj_err_px = reproj_sum / static_cast<double>(reproj_cnt);
    }
  }

  est.td_correction_s = td_delta_;
  est.frame_id = solved.id;
  est.t_w_b = solved.t_w_b;
  est.velocity_w = solved.velocity_w;
  est.bias = solved.bias;
  est.pose_covariance = pose_cov;
  est.is_keyframe = is_kf;
  if (is_kf && window_.size() >= 2) {
    const auto& anchor = window_[window_.size() - 2];
    if (anchor.timestamp_ns < solved.timestamp_ns) {
      est.keyframe_motion =
          KeyframeMotion{anchor.timestamp_ns, anchor.t_w_b.inverse() * solved.t_w_b,
                         anchor.t_w_b.so3().inverse() * (solved.velocity_w - anchor.velocity_w)};
    }
  }
  est.is_stationary = solved.is_stationary;
  est.median_flow_px = flow.median_flow_px;
  est.edge_aligned = solved.edge_factor_from_prev.valid;
  est.edge_inliers = solved.edge_factor_from_prev.num_inliers;
  est.edge_chi2 = edge_chi2;
  est.local_map_matches = static_cast<int>(solved.local_map_obs.size());
  est.status = backend_cfg_.use_imu ? VioHealthStatus::kTrackingInertialReady
                                    : VioHealthStatus::kTrackingVisualReady;
  est.tracking_state = TrackingState::kTracking;
  est.valid_output = true;

  has_pending_commit_ = true;
  pending_is_kf_ = is_kf;
  if (!defer_commit) {
    CommitPendingFrame(trace);
  }

  const auto t1 = std::chrono::steady_clock::now();
  est.backend_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return est;
}

}  // namespace r680_vio
