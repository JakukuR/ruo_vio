#include "r680_vio/backend/initializer.hpp"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>
#include <unordered_map>

#include "r680_vio/common/camera_model.hpp"
#include "r680_vio/frontend/local_feature_matcher.hpp"
#include "r680_vio/imu/preintegrator.hpp"

namespace r680_vio {
namespace {

SO3d AlignUpVectorZeroYaw(const Vec3d& up_body) {
  const Vec3d up = up_body.normalized();
  const Vec3d z_world(0.0, 0.0, 1.0);
  const Vec3d axis = up.cross(z_world);
  Eigen::Quaterniond q_align;
  if (1.0 + up.z() < Eigen::NumTraits<double>::dummy_precision()) {
    const double sine_half = std::sqrt(0.5 * (1.0 - up.z()));
    const double sine = axis.norm();
    q_align.w() = sine / (2.0 * sine_half);
    q_align.vec() = (sine > 0.0 ? Vec3d(axis / sine) : Vec3d::UnitX()) * sine_half;
  } else {
    const double twice_cosine_half = std::sqrt(2.0 * (1.0 + up.z()));
    q_align.w() = 0.5 * twice_cosine_half;
    q_align.vec() = axis * (1.0 / twice_cosine_half);
  }
  const Mat3d r_mat = q_align.toRotationMatrix();
  const double yaw = std::atan2(r_mat(1, 0), r_mat(0, 0));
  return SO3d::rotZ(-yaw) * SO3d(r_mat);
}

InitResult QuietImuState(const Vec3d& gyro_mean, const Vec3d& accel_mean) {
  InitResult result;
  result.r_w_b_init = AlignUpVectorZeroYaw(accel_mean);
  result.bias_init.gyro = gyro_mean;
  // Observe the static accelerometer bias component along gravity immediately.
  // Consumer MEMS IMUs commonly exhibit 0.5-1.5 m/s^2 zero-g offset; starting at
  // zero injects a massive uncompensated acceleration error from frame 1.
  const Vec3d expected_up_body =
      result.r_w_b_init.inverse() * Vec3d(0.0, 0.0, kGravityMagnitude);
  const Vec3d ba_init = accel_mean - expected_up_body;
  result.bias_init.accel =
      (ba_init.norm() <= 2.5) ? ba_init : (ba_init.normalized() * 2.5);
  result.velocity_w_init.setZero();
  result.gravity_w = Vec3d(0.0, 0.0, -kGravityMagnitude);
  result.initialized = true;
  result.initialized_in_motion = false;
  return result;
}

Eigen::Matrix<double, 3, 2> TangentBasis(const Vec3d& g0) {
  const Vec3d a = g0.normalized();
  const Vec3d tmp = (std::abs(a.z()) < 0.9) ? Vec3d::UnitZ() : Vec3d::UnitX();
  const Vec3d b1 = (tmp - a * a.dot(tmp)).normalized();
  const Vec3d b2 = a.cross(b1).normalized();
  Eigen::Matrix<double, 3, 2> basis;
  basis.col(0) = b1;
  basis.col(1) = b2;
  return basis;
}

}  // namespace

VioInitializer::VioInitializer(const BackendConfig& config) : config_(config) {}

void VioInitializer::Reset() {
  imu_buffer_.clear();
  motion_buffer_.clear();
}

void VioInitializer::AddImuSample(const ImuSample& sample) {
  if (!sample.gyro_radps.allFinite() || !sample.accel_mps2.allFinite()) {
    return;
  }
  imu_buffer_.push_back(sample);
  // Keep only the most recent 2 seconds of samples.
  while (imu_buffer_.size() > 600) {
    imu_buffer_.erase(imu_buffer_.begin());
  }
}

void VioInitializer::AddStereoObservation(const OpticalFlowResult& flow,
                                          std::span<const ImuSample> imu_since_prev) {
  if (flow.features.empty()) {
    return;
  }
  MotionFrame mf;
  mf.timestamp_ns = flow.timestamp_ns;
  mf.features = flow.features;
  mf.imu_since_prev.assign(imu_since_prev.begin(), imu_since_prev.end());
  motion_buffer_.push_back(std::move(mf));
  while (motion_buffer_.size() > 10) {
    motion_buffer_.pop_front();
  }
}

InitResult VioInitializer::TryInitialize() const {
  InitResult result;
  if (!config_.use_imu) {
    result.initialized = true;
    result.r_w_b_init = SO3d();
    result.bias_init = ImuBias{};
    return result;
  }

  if (static_cast<int>(imu_buffer_.size()) < config_.init_min_imu_samples) {
    return result;
  }

  const double span_s = NsToSec(imu_buffer_.back().timestamp_ns - imu_buffer_.front().timestamp_ns);
  if (span_s < config_.init_stationary_s) {
    return result;
  }

  Vec3d gyro_mean = Vec3d::Zero();
  Vec3d accel_mean = Vec3d::Zero();
  for (const auto& s : imu_buffer_) {
    gyro_mean += s.gyro_radps;
    accel_mean += s.accel_mps2;
  }
  const double inv_n = 1.0 / static_cast<double>(imu_buffer_.size());
  gyro_mean *= inv_n;
  accel_mean *= inv_n;

  double accel_var = 0.0;
  double gyro_var = 0.0;
  for (const auto& s : imu_buffer_) {
    accel_var += (s.accel_mps2 - accel_mean).squaredNorm();
    gyro_var += (s.gyro_radps - gyro_mean).squaredNorm();
  }
  accel_var *= inv_n;
  gyro_var *= inv_n;

  // Reject stationary initialization if robot is moving/shaking or accel norm is unphysical.
  const double accel_norm = accel_mean.norm();
  // A constant yaw rate also has zero variance. Large DC rates are not credible
  // settled gyro biases. Let stereo-inertial initialization handle that motion.
  if (gyro_mean.norm() > config_.init_max_gyro_mean_radps || accel_norm < 7.0 || accel_norm > 12.5 ||
      accel_var > 0.5 || gyro_var > 0.05) {
    return result;
  }

  return QuietImuState(gyro_mean, accel_mean);
}

InitResult VioInitializer::TryConstantVelocityInitialize(const StereoRigConfig& rig,
                                                         const ImuNoiseConfig& imu_cfg) const {
  if (!config_.use_imu || !HasMotionBaseline() || config_.enable_wheel_prior ||
      config_.estimate_td || rig.left.line_readout_time_s || rig.right.line_readout_time_s)
    return {};
  const auto& anchor = motion_buffer_.front();
  const auto end = motion_buffer_.back().timestamp_ns;
  const double span = NsToSec(end - anchor.timestamp_ns);
  if (span > 1. || imu_buffer_.empty())
    return {};

  // Use only samples from the visual baseline. A quiet accelerometer alone
  // cannot distinguish a stop from a constant velocity.
  Vec3d gyro = Vec3d::Zero(), accel = Vec3d::Zero();
  double gyro_sq = 0., accel_sq = 0.;
  int count = 0;
  auto last = anchor.timestamp_ns;
  const double gap = std::clamp(4. / std::max(1., imu_cfg.nominal_rate_hz), .01, .1);
  for (const auto& m : imu_buffer_) {
    if (m.timestamp_ns < anchor.timestamp_ns || m.timestamp_ns > end || m.interpolated)
      continue;
    if (m.timestamp_ns < last || NsToSec(m.timestamp_ns - last) > gap)
      return {};
    last = m.timestamp_ns;
    gyro += m.gyro_radps;
    accel += m.accel_mps2;
    gyro_sq += m.gyro_radps.squaredNorm();
    accel_sq += m.accel_mps2.squaredNorm();
    ++count;
  }
  if (count < config_.init_min_imu_samples || !count || NsToSec(end - last) > gap)
    return {};
  gyro /= count;
  accel /= count;
  if (gyro.norm() > std::min(.005, config_.init_max_gyro_mean_radps) ||
      gyro_sq / count > .01 * .01 || accel_sq / count - accel.squaredNorm() > .01 ||
      std::abs(accel.norm() - kGravityMagnitude) > 1.5)
    return {};

  const auto left = CameraModel::Create(rig.left);
  const auto right = CameraModel::Create(rig.right);
  const SE3d rl = rig.t_b_c1.inverse() * rig.t_b_c0;
  std::unordered_map<FeatureId, Vec3d> points;
  for (const auto& f : anchor.features) {
    Vec3d point, ray;
    if (f.has_right && TriangulateRayPair(*left, *right, rl, f.uv_left, f.uv_right, 20., &point) &&
        left->Unproject(f.uv_left, &ray) && ray.z() > .1 && point.z() > .2)
      points.emplace(f.id, ray * (point.z() / ray.z()));
  }

  // Fixed rotation: for each measured bearing (u,v), P - dt*velocity
  // must lie on that ray. Use the original left bearing and stereo depth,
  // fitting all exposures against one anchor instead of chaining PnPs.
  struct Observation {
    Eigen::Matrix<double, 2, 3> a;
    Vec2d b;
  };
  std::vector<Observation> observations;
  observations.reserve(points.size() * (motion_buffer_.size() - 1));
  std::vector<size_t> starts;
  const double focal = .5 * (rig.left.fx + rig.left.fy);
  for (size_t k = 1; k < motion_buffer_.size(); ++k) {
    const auto& frame = motion_buffer_[k];
    const double dt = NsToSec(frame.timestamp_ns - anchor.timestamp_ns);
    if (frame.timestamp_ns <= motion_buffer_[k - 1].timestamp_ns ||
        NsToSec(frame.timestamp_ns - motion_buffer_[k - 1].timestamp_ns) > .1)
      return {};
    starts.push_back(observations.size());
    for (const auto& f : frame.features) {
      const auto it = points.find(f.id);
      Vec3d ray;
      if (it == points.end() || !f.has_right || !left->Unproject(f.uv_left, &ray) || ray.z() <= .1)
        continue;
      const auto& p = it->second;
      Observation o;
      o.a << 1., 0., -ray.x() / ray.z(), 0., 1., -ray.y() / ray.z();
      o.a *= focal / p.z();
      o.b = o.a * p;
      o.a *= dt;
      observations.push_back(o);
    }
    if (observations.size() - starts.back() < 15)
      return {};
  }

  Vec3d velocity = Vec3d::Zero();
  constexpr double resolution = .25;
  for (int iteration = 0; iteration < 4; ++iteration) {
    Mat3d h = Mat3d::Zero();
    Vec3d b = Vec3d::Zero();
    for (const auto& o : observations) {
      const double w = resolution / std::max(resolution, (o.a * velocity - o.b).norm());
      h += w * o.a.transpose() * o.a;
      b += w * o.a.transpose() * o.b;
    }
    const Eigen::LDLT<Mat3d> factor(h);
    if (!factor.isPositive() || factor.vectorD().minCoeff() < 1e-6)
      return {};
    velocity = factor.solve(b);
    if (!velocity.allFinite())
      return {};
    // Clustered rays barely constrain expansion. Use the transverse fit
    // when the axial component is unresolved at the pixel noise scale.
    if (iteration == 3) {
      const double axial_var = resolution * resolution * factor.solve(Vec3d::UnitZ()).z();
      if (velocity.z() * velocity.z() < 9. * axial_var) {
        velocity.head<2>() = b.head<2>() / h(0, 0);
        velocity.z() = 0.;
      }
    }
  }
  if (velocity.norm() > 1.)
    return {};

  for (size_t k = 0; k < starts.size(); ++k) {
    const size_t stop = k + 1 < starts.size() ? starts[k + 1] : observations.size();
    const bool endpoint = stop == observations.size();
    size_t votes = 0;
    for (size_t i = starts[k]; i < stop; ++i) {
      const auto& o = observations[i];
      const double travel = o.b.norm();
      const double residual = (o.a * velocity - o.b).norm();
      if (residual > std::max(resolution, .15 * travel))
        continue;
      if (endpoint && (travel < std::max(resolution, 2. * gyro.norm() * focal * span) ||
                       residual > .5 * travel))
        continue;
      ++votes;
    }
    if (3 * votes < 2 * (stop - starts[k]))
      return {};
  }
  auto result = QuietImuState(gyro, accel);
  result.velocity_w_init = result.r_w_b_init * (rig.t_b_c0.so3() * velocity);
  result.initialized_in_motion = true;
  return result;
}

InitResult VioInitializer::TryMotionInitialize(const StereoRigConfig& rig,
                                               const ImuNoiseConfig& imu_cfg) const {
  InitResult result;
  if (!config_.use_imu) {
    result.initialized = true;
    return result;
  }

  constexpr size_t kMinFrames = 6;
  if (motion_buffer_.size() < kMinFrames) {
    return result;
  }
  const double total_span =
      NsToSec(motion_buffer_.back().timestamp_ns - motion_buffer_.front().timestamp_ns);
  if (total_span < 0.25 || total_span > 3.0) {
    return result;
  }

  const auto cam_left = CameraModel::Create(rig.left);
  const auto cam_right = CameraModel::Create(rig.right);
  const SE3d t_c1_c0 = rig.t_b_c1.inverse() * rig.t_b_c0;
  const double approx_f = std::max(100.0, 0.5 * (rig.left.fx + rig.left.fy));

  // Step 1: Recover metric relative stereo poses T_{b_{k-1}, b_k} via 3D-2D PnP on stereo tracks.
  // Use the longest valid contiguous suffix of motion_buffer_.
  const size_t n_buf = motion_buffer_.size();
  std::vector<SE3d> rel_poses(n_buf);
  std::vector<bool> rel_valid(n_buf, false);

  for (size_t k = 1; k < n_buf; ++k) {
    const auto& prev_f = motion_buffer_[k - 1];
    const auto& curr_f = motion_buffer_[k];
    if (curr_f.timestamp_ns <= prev_f.timestamp_ns || MeasuredImu(curr_f.imu_since_prev).size() < 2) {
      continue;
    }

    std::unordered_map<FeatureId, Vec3d> prev_3d;
    prev_3d.reserve(prev_f.features.size());
    for (const auto& f : prev_f.features) {
      Vec3d p3d;
      if (f.has_right &&
          TriangulateRayPair(*cam_left, *cam_right, t_c1_c0, f.uv_left, f.uv_right, 20.0, &p3d)) {
        prev_3d.emplace(f.id, p3d);
      }
    }

    std::vector<cv::Point3f> obj_pts;
    std::vector<cv::Point2f> img_pts;
    for (const auto& f : curr_f.features) {
      const auto it = prev_3d.find(f.id);
      if (it == prev_3d.end()) {
        continue;
      }
      Vec3d b;
      if (!cam_left->Unproject(f.uv_left, &b) || b.z() < 0.1) {
        continue;
      }
      obj_pts.emplace_back(static_cast<float>(it->second.x()), static_cast<float>(it->second.y()),
                           static_cast<float>(it->second.z()));
      img_pts.emplace_back(static_cast<float>(b.x() / b.z()), static_cast<float>(b.y() / b.z()));
    }
    if (obj_pts.size() < 12) {
      continue;
    }

    const cv::Mat k_eye = cv::Mat::eye(3, 3, CV_64F);
    const cv::Mat zero_dist = cv::Mat::zeros(4, 1, CV_64F);
    cv::Mat rvec, tvec, inliers;
    const bool ok = cv::solvePnPRansac(obj_pts, img_pts, k_eye, zero_dist, rvec, tvec, false, 150,
                                       static_cast<float>(3.5 / approx_f), 0.99, inliers,
                                       cv::SOLVEPNP_EPNP);
    if (!ok || inliers.rows < 10 ||
        static_cast<double>(inliers.rows) / static_cast<double>(obj_pts.size()) < 0.45) {
      continue;
    }
    std::vector<cv::Point3f> in_obj;
    std::vector<cv::Point2f> in_img;
    in_obj.reserve(static_cast<size_t>(inliers.rows));
    in_img.reserve(static_cast<size_t>(inliers.rows));
    for (int i = 0; i < inliers.rows; ++i) {
      const int idx = inliers.at<int>(i, 0);
      in_obj.push_back(obj_pts[static_cast<size_t>(idx)]);
      in_img.push_back(img_pts[static_cast<size_t>(idx)]);
    }
    cv::solvePnP(in_obj, in_img, k_eye, zero_dist, rvec, tvec, true, cv::SOLVEPNP_ITERATIVE);

    cv::Mat r_cv;
    cv::Rodrigues(rvec, r_cv);
    Mat3d r_ck_cp;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        r_ck_cp(r, c) = r_cv.at<double>(r, c);
      }
    }
    const Vec3d t_ck_cp(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
    if (!r_ck_cp.allFinite() || !t_ck_cp.allFinite()) {
      continue;
    }
    const SE3d t_ck_cp_se3(SO3d::fitToSO3(r_ck_cp), t_ck_cp);
    // T_{b_{k-1}, b_k} = T_{b,c0} * T_{c_k, c_{k-1}}^{-1} * T_{b,c0}^{-1}
    rel_poses[k] = rig.t_b_c0 * t_ck_cp_se3.inverse() * rig.t_b_c0.inverse();
    rel_valid[k] = true;
  }

  // Find longest contiguous valid chain ending at n_buf - 1.
  size_t start_idx = n_buf - 1;
  while (start_idx > 0 && rel_valid[start_idx]) {
    --start_idx;
  }
  const size_t m = n_buf - start_idx;
  if (m < kMinFrames) {
    return result;
  }

  std::vector<SE3d> poses(m);
  poses[0] = SE3d();
  double total_trans = 0.0;
  double total_rot = 0.0;
  for (size_t i = 1; i < m; ++i) {
    const SE3d& rel = rel_poses[start_idx + i];
    poses[i] = poses[i - 1] * rel;
    total_trans += rel.translation().norm();
    total_rot += rel.so3().log().norm();
  }
  if (total_trans < 0.05 && total_rot < 0.08) {
    return result;  // Let stationary path handle purely static startup.
  }

  // Planar, clustered stereo points can trade rotation for translation
  // in PnP. Summing unsigned steps then turns jitter into apparent travel.
  // Check the actual left-image measurements against one fixed exposure,
  // so subpixel motion can accumulate and a return trip is still visible.
  std::unordered_map<FeatureId, Vec2d> anchor;
  for (const auto& f : motion_buffer_[start_idx].features) {
    if (f.has_right)
      anchor.emplace(f.id, f.uv_left);
  }
  constexpr double kStillPx = .25;  // Allow 1/8 px uncertainty at each endpoint.
  bool unresolved = true;
  for (size_t k = start_idx + 1; k < n_buf && unresolved; ++k) {
    int shared = 0, still = 0;
    for (const auto& f : motion_buffer_[k].features) {
      const auto it = anchor.find(f.id);
      if (it == anchor.end())
        continue;
      ++shared;
      if ((f.uv_left - it->second).squaredNorm() <= kStillPx * kStillPx)
        ++still;
    }
    unresolved = shared >= 12 && 3 * still >= 2 * shared;
  }
  if (unresolved)
    return result;  // Defer to the normal IMU checks, never assert zero velocity here.

  auto build_preints = [&](const ImuBias& bias) {
    std::vector<ImuPreintegrator> preints;
    preints.reserve(m - 1);
    for (size_t i = 1; i < m; ++i) {
      const auto& prev_mf = motion_buffer_[start_idx + i - 1];
      const auto& curr_mf = motion_buffer_[start_idx + i];
      ImuPreintegrator pi(imu_cfg, bias);
      TimestampNs t_cur = prev_mf.timestamp_ns;
      Vec3d pg = curr_mf.imu_since_prev.front().gyro_radps;
      Vec3d pa = curr_mf.imu_since_prev.front().accel_mps2;
      for (const auto& s : curr_mf.imu_since_prev) {
        if (s.timestamp_ns <= t_cur) {
          pg = s.gyro_radps;
          pa = s.accel_mps2;
          continue;
        }
        pi.Integrate(pg, pa, s.gyro_radps, s.accel_mps2, NsToSec(s.timestamp_ns - t_cur), s.noise);
        t_cur = s.timestamp_ns;
        pg = s.gyro_radps;
        pa = s.accel_mps2;
      }
      if (curr_mf.timestamp_ns > t_cur) {
        pi.Integrate(pg, pa, pg, pa, NsToSec(curr_mf.timestamp_ns - t_cur),
                     curr_mf.imu_since_prev.back().noise);
      }
      preints.push_back(std::move(pi));
    }
    return preints;
  };

  // Step 2: Gyroscope bias estimation by aligning preintegrated rotations to stereo PnP rotations.
  ImuBias bias_est;
  for (int iter = 0; iter < 2; ++iter) {
    const auto preints = build_preints(bias_est);
    Mat3d a_bg = Mat3d::Identity() * 1e-3;  // Mild prior around 0
    Vec3d b_bg = Vec3d::Zero();
    for (size_t i = 0; i < m - 1; ++i) {
      const SO3d r_vis = poses[i].so3().inverse() * poses[i + 1].so3();
      const Vec3d r_err = (preints[i].DeltaR().inverse() * r_vis).log();
      const Mat3d j = preints[i].DrDbg();
      a_bg += j.transpose() * j;
      b_bg += j.transpose() * r_err;
    }
    const Vec3d dbg = a_bg.ldlt().solve(b_bg);
    if (!dbg.allFinite()) {
      return result;
    }
    bias_est.gyro += dbg;
  }
  if (bias_est.gyro.norm() > 0.25) {
    return result;
  }

  // Step 3: Linear gravity & velocity estimation in initial body frame b_0 (metric stereo scale=1).
  const auto preints = build_preints(bias_est);
  const int dim = static_cast<int>(3 * m + 3);
  Eigen::MatrixXd a_lin = Eigen::MatrixXd::Zero(dim, dim);
  Eigen::VectorXd b_lin = Eigen::VectorXd::Zero(dim);

  for (size_t i = 0; i < m - 1; ++i) {
    const double dt = preints[i].TotalDt();
    if (dt < 1e-3) {
      return result;
    }
    const Mat3d ri_t = poses[i].so3().matrix().transpose();
    const Vec3d dp_vis = ri_t * (poses[i + 1].translation() - poses[i].translation());

    Eigen::Matrix<double, 6, 9> h_blk = Eigen::Matrix<double, 6, 9>::Zero();
    Eigen::Matrix<double, 6, 1> r_blk = Eigen::Matrix<double, 6, 1>::Zero();
    // Position eq: (-R_i^T * dt) v_i + (-0.5 R_i^T dt^2) g_b0 = delta_p - R_i^T (p_{i+1} - p_i)
    const double wp = 1.0 / std::max(0.015, 0.5 * dt);
    h_blk.block<3, 3>(0, 0) = wp * (-ri_t * dt);
    h_blk.block<3, 3>(0, 6) = wp * (-0.5 * ri_t * dt * dt);
    r_blk.segment<3>(0) = wp * (preints[i].DeltaP() - dp_vis);

    // Velocity eq: (-R_i^T) v_i + (R_i^T) v_{i+1} + (-R_i^T dt) g_b0 = delta_v
    const double wv = 1.0;
    h_blk.block<3, 3>(3, 0) = wv * (-ri_t);
    h_blk.block<3, 3>(3, 3) = wv * ri_t;
    h_blk.block<3, 3>(3, 6) = wv * (-ri_t * dt);
    r_blk.segment<3>(3) = wv * preints[i].DeltaV();

    const Eigen::Matrix<double, 9, 9> ht_h = h_blk.transpose() * h_blk;
    const Eigen::Matrix<double, 9, 1> ht_r = h_blk.transpose() * r_blk;

    const int vi = static_cast<int>(3 * i);
    const int vj = static_cast<int>(3 * (i + 1));
    const int gi = static_cast<int>(3 * m);
    const int idxs[3] = {vi, vj, gi};
    for (int r = 0; r < 3; ++r) {
      b_lin.segment<3>(idxs[r]) += ht_r.segment<3>(3 * r);
      for (int c = 0; c < 3; ++c) {
        a_lin.block<3, 3>(idxs[r], idxs[c]) += ht_h.block<3, 3>(3 * r, 3 * c);
      }
    }
  }
  a_lin.diagonal().array() += 1e-6;
  const Eigen::VectorXd x0 = a_lin.ldlt().solve(b_lin);
  if (!x0.allFinite()) {
    return result;
  }

  Vec3d g_b0 = x0.segment<3>(static_cast<int>(3 * m));
  const double g_norm = g_b0.norm();
  if (g_norm < 7.0 || g_norm > 12.5) {
    return result;
  }

  // Step 4: Refine gravity direction on the ||g|| = 9.81 sphere (2-DoF tangent parameterization).
  g_b0 = g_b0.normalized() * kGravityMagnitude;
  Eigen::VectorXd v_sol = x0.head(static_cast<int>(3 * m));
  const int rdim = static_cast<int>(3 * m + 2);
  for (int iter = 0; iter < 3; ++iter) {
    const Eigen::Matrix<double, 3, 2> basis = TangentBasis(g_b0);
    Eigen::MatrixXd ar = Eigen::MatrixXd::Zero(rdim, rdim);
    Eigen::VectorXd br = Eigen::VectorXd::Zero(rdim);

    for (size_t i = 0; i < m - 1; ++i) {
      const double dt = preints[i].TotalDt();
      const Mat3d ri_t = poses[i].so3().matrix().transpose();
      const Vec3d dp_vis = ri_t * (poses[i + 1].translation() - poses[i].translation());

      Eigen::Matrix<double, 6, 8> h_blk = Eigen::Matrix<double, 6, 8>::Zero();
      Eigen::Matrix<double, 6, 1> r_blk = Eigen::Matrix<double, 6, 1>::Zero();
      const double wp = 1.0 / std::max(0.015, 0.5 * dt);
      h_blk.block<3, 3>(0, 0) = wp * (-ri_t * dt);
      h_blk.block<3, 2>(0, 6) = wp * (-0.5 * ri_t * dt * dt * basis);
      r_blk.segment<3>(0) = wp * (preints[i].DeltaP() - dp_vis + 0.5 * ri_t * dt * dt * g_b0);

      h_blk.block<3, 3>(3, 0) = -ri_t;
      h_blk.block<3, 3>(3, 3) = ri_t;
      h_blk.block<3, 2>(3, 6) = -ri_t * dt * basis;
      r_blk.segment<3>(3) = preints[i].DeltaV() + ri_t * dt * g_b0;

      const Eigen::Matrix<double, 8, 8> ht_h = h_blk.transpose() * h_blk;
      const Eigen::Matrix<double, 8, 1> ht_r = h_blk.transpose() * r_blk;

      const int vi = static_cast<int>(3 * i);
      const int vj = static_cast<int>(3 * (i + 1));
      const int gi = static_cast<int>(3 * m);
      ar.block<3, 3>(vi, vi) += ht_h.block<3, 3>(0, 0);
      ar.block<3, 3>(vi, vj) += ht_h.block<3, 3>(0, 3);
      ar.block<3, 2>(vi, gi) += ht_h.block<3, 2>(0, 6);
      ar.block<3, 3>(vj, vi) += ht_h.block<3, 3>(3, 0);
      ar.block<3, 3>(vj, vj) += ht_h.block<3, 3>(3, 3);
      ar.block<3, 2>(vj, gi) += ht_h.block<3, 2>(3, 6);
      ar.block<2, 3>(gi, vi) += ht_h.block<2, 3>(6, 0);
      ar.block<2, 3>(gi, vj) += ht_h.block<2, 3>(6, 3);
      ar.block<2, 2>(gi, gi) += ht_h.block<2, 2>(6, 6);
      br.segment<3>(vi) += ht_r.segment<3>(0);
      br.segment<3>(vj) += ht_r.segment<3>(3);
      br.segment<2>(gi) += ht_r.segment<2>(6);
    }
    ar.diagonal().array() += 1e-6;
    const Eigen::VectorXd xr = ar.ldlt().solve(br);
    if (!xr.allFinite()) {
      return result;
    }
    v_sol = xr.head(static_cast<int>(3 * m));
    g_b0 = (g_b0 + basis * xr.tail<2>()).normalized() * kGravityMagnitude;
  }

  // Validate consistency of final velocity/gravity alignment.
  double vel_err_sq = 0.0;
  for (size_t i = 0; i < m - 1; ++i) {
    const double dt = preints[i].TotalDt();
    const Mat3d ri_t = poses[i].so3().matrix().transpose();
    const Vec3d vi = v_sol.segment<3>(static_cast<int>(3 * i));
    const Vec3d vj = v_sol.segment<3>(static_cast<int>(3 * (i + 1)));
    const Vec3d rv = ri_t * (vj - vi - g_b0 * dt) - preints[i].DeltaV();
    vel_err_sq += rv.squaredNorm();
  }
  const double vel_rms = std::sqrt(vel_err_sq / static_cast<double>(m - 1));
  const Vec3d v_last_b0 = v_sol.segment<3>(static_cast<int>(3 * (m - 1)));
  if (vel_rms > 1.5 || v_last_b0.norm() > 15.0) {
    return result;
  }

  // Step 5: Rotate b_0 frame into gravity-aligned world frame (g_w = [0, 0, -9.81]), zero yaw at
  // the current (latest) frame so trajectory starts cleanly with yaw = 0.
  const SO3d r_w_b0 = AlignUpVectorZeroYaw(-g_b0);
  const SO3d r_w_blast = r_w_b0 * poses.back().so3();
  const Mat3d r_mat = r_w_blast.matrix();
  const double yaw_last = std::atan2(r_mat(1, 0), r_mat(0, 0));
  const SO3d r_yaw_fix = SO3d::rotZ(-yaw_last);

  result.r_w_b_init = r_yaw_fix * r_w_blast;
  result.velocity_w_init = r_yaw_fix * (r_w_b0 * v_last_b0);
  result.bias_init = bias_est;
  result.gravity_w = Vec3d(0.0, 0.0, -kGravityMagnitude);
  result.initialized = true;
  result.initialized_in_motion = true;
  return result;
}

}  // namespace r680_vio
