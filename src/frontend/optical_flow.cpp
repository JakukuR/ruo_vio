#include "r680_vio/frontend/optical_flow.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <ranges>
#include <unordered_map>

namespace r680_vio {
namespace {

// Bilinear intensity and spatial gradient (dx, dy) sampling on CV_8UC1 image.
inline bool SampleBilinearWithGrad(const cv::Mat& img, double x, double y, double* val, double* gx,
                                   double* gy) {
  const int ix = static_cast<int>(std::floor(x));
  const int iy = static_cast<int>(std::floor(y));
  if (ix < 1 || iy < 1 || ix >= img.cols - 2 || iy >= img.rows - 2) {
    return false;
  }
  const double fx = x - static_cast<double>(ix);
  const double fy = y - static_cast<double>(iy);
  const double w00 = (1.0 - fx) * (1.0 - fy);
  const double w10 = fx * (1.0 - fy);
  const double w01 = (1.0 - fx) * fy;
  const double w11 = fx * fy;

  const uint8_t* r0 = img.ptr<uint8_t>(iy);
  const uint8_t* r1 = img.ptr<uint8_t>(iy + 1);
  *val = w00 * r0[ix] + w10 * r0[ix + 1] + w01 * r1[ix] + w11 * r1[ix + 1];

  if (gx != nullptr && gy != nullptr) {
    const uint8_t* rm1 = img.ptr<uint8_t>(iy - 1);
    const uint8_t* rp2 = img.ptr<uint8_t>(iy + 2);
    const double gx00 = 0.5 * (static_cast<double>(r0[ix + 1]) - static_cast<double>(r0[ix - 1]));
    const double gx10 = 0.5 * (static_cast<double>(r0[ix + 2]) - static_cast<double>(r0[ix]));
    const double gx01 = 0.5 * (static_cast<double>(r1[ix + 1]) - static_cast<double>(r1[ix - 1]));
    const double gx11 = 0.5 * (static_cast<double>(r1[ix + 2]) - static_cast<double>(r1[ix]));
    *gx = w00 * gx00 + w10 * gx10 + w01 * gx01 + w11 * gx11;

    const double gy00 = 0.5 * (static_cast<double>(r1[ix]) - static_cast<double>(rm1[ix]));
    const double gy10 = 0.5 * (static_cast<double>(r1[ix + 1]) - static_cast<double>(rm1[ix + 1]));
    const double gy01 = 0.5 * (static_cast<double>(rp2[ix]) - static_cast<double>(r0[ix]));
    const double gy11 = 0.5 * (static_cast<double>(rp2[ix + 1]) - static_cast<double>(r0[ix + 1]));
    *gy = w00 * gy00 + w10 * gy10 + w01 * gy01 + w11 * gy11;
  }
  return true;
}

inline bool SampleBilinear(const cv::Mat& img, double x, double y, double* val) {
  const int ix = static_cast<int>(std::floor(x));
  const int iy = static_cast<int>(std::floor(y));
  if (ix < 0 || iy < 0 || ix >= img.cols - 1 || iy >= img.rows - 1) {
    return false;
  }
  const double fx = x - static_cast<double>(ix);
  const double fy = y - static_cast<double>(iy);
  const uint8_t* r0 = img.ptr<uint8_t>(iy);
  const uint8_t* r1 = img.ptr<uint8_t>(iy + 1);
  *val = (1.0 - fx) * (1.0 - fy) * r0[ix] + fx * (1.0 - fy) * r0[ix + 1] +
         (1.0 - fx) * fy * r1[ix] + fx * fy * r1[ix + 1];
  return true;
}

// Fast Shi-Tomasi minimum-eigenvalue corner score on a 3x3 window.
inline double ShiTomasiScore(const cv::Mat& img, int x, int y) {
  double sxx = 0.0;
  double syy = 0.0;
  double sxy = 0.0;
  for (int dy = -1; dy <= 1; ++dy) {
    const uint8_t* rm1 = img.ptr<uint8_t>(y + dy - 1);
    const uint8_t* r0 = img.ptr<uint8_t>(y + dy);
    const uint8_t* rp1 = img.ptr<uint8_t>(y + dy + 1);
    for (int dx = -1; dx <= 1; ++dx) {
      const double gx =
          0.5 * (static_cast<double>(r0[x + dx + 1]) - static_cast<double>(r0[x + dx - 1]));
      const double gy = 0.5 * (static_cast<double>(rp1[x + dx]) - static_cast<double>(rm1[x + dx]));
      sxx += gx * gx;
      syy += gy * gy;
      sxy += gx * gy;
    }
  }
  const double trace = sxx + syy;
  const double diff = sxx - syy;
  const double disc = std::sqrt(diff * diff + 4.0 * sxy * sxy);
  return 0.5 * (trace - disc);
}

// Exposure-invariant macro-structural coherence = std(down4x) / std(full).
// Real scenes (even very dim 0.25x frames) retain >0.90 of their variance at 4x downscale,
// whereas pitch-black high-ISO sensor grain loses variance rapidly (<0.83).
double ComputeStructuralCoherence(const cv::Mat& img) {
  if (img.cols < 32 || img.rows < 32) {
    return 1.0;
  }
  cv::Scalar m0, s0;
  cv::meanStdDev(img, m0, s0);
  if (s0[0] < 3.0) {
    return 0.0;
  }
  cv::Mat down4;
  cv::resize(img, down4, cv::Size(img.cols / 4, img.rows / 4), 0.0, 0.0, cv::INTER_AREA);
  cv::Scalar m4, s4;
  cv::meanStdDev(down4, m4, s4);
  return s4[0] / s0[0];
}

// Fast 5x5 zero-mean normalized cross-correlation for stereo match verification.
double PatchZncc5x5(const cv::Mat& left_img, const cv::Mat& right_img, const Vec2d& uv_l,
                    const Vec2d& uv_r) {
  std::array<double, 25> lv{};
  std::array<double, 25> rv{};
  double sum_l = 0.0;
  double sum_r = 0.0;
  int k = 0;
  for (int dy = -2; dy <= 2; ++dy) {
    for (int dx = -2; dx <= 2; ++dx) {
      double vl = 0.0;
      double vr = 0.0;
      if (!SampleBilinear(left_img, uv_l.x() + dx, uv_l.y() + dy, &vl) ||
          !SampleBilinear(right_img, uv_r.x() + dx, uv_r.y() + dy, &vr)) {
        return -1.0;
      }
      lv[static_cast<size_t>(k)] = vl;
      rv[static_cast<size_t>(k)] = vr;
      sum_l += vl;
      sum_r += vr;
      ++k;
    }
  }
  const double mean_l = sum_l / 25.0;
  const double mean_r = sum_r / 25.0;
  double num = 0.0;
  double den_l = 0.0;
  double den_r = 0.0;
  for (int i = 0; i < 25; ++i) {
    const double dl = lv[static_cast<size_t>(i)] - mean_l;
    const double dr = rv[static_cast<size_t>(i)] - mean_r;
    num += dl * dr;
    den_l += dl * dl;
    den_r += dr * dr;
  }
  if (den_l < 16.0 || den_r < 16.0) {
    return -1.0;
  }
  return num / std::sqrt(den_l * den_r);
}

}  // namespace

PyramidalOpticalFlow::PyramidalOpticalFlow(const OpticalFlowConfig& config,
                                           const StereoRigConfig& rig,
                                           std::shared_ptr<INeuralFeatureBackend> backend,
                                           int min_startup_stereo)
    : config_(config),
      min_startup_stereo_(min_startup_stereo),
      neural_backend_(std::move(backend)),
      t_c1_c0_(rig.t_b_c1.inverse() * rig.t_b_c0),
      half_turn_right_patches_(t_c1_c0_.rotationMatrix().topLeftCorner<2, 2>().trace() < 0.0),
      cam_left_(CameraModel::Create(rig.left)),
      cam_right_(CameraModel::Create(rig.right)) {
  essential_c1_c0_ = SO3d::hat(t_c1_c0_.translation()) * t_c1_c0_.so3().matrix();
  if (config_.enable_hybrid_frontend || config_.mode == FrontendMode::kHybrid) {
    LocalFeatureConfig lf_cfg;
    lf_cfg.max_keypoints = std::max(240, config_.max_features * 2);
    local_extractor_ = std::make_unique<CpuOrbFeatureExtractor>(lf_cfg);
    hybrid_matcher_ = std::make_unique<HybridLocalFeatureMatcher>(lf_cfg, rig.left);
  }
  if (neural_backend_ && config_.hybrid_async_inference && config_.mode == FrontendMode::kHybrid) {
    async_worker_ = std::jthread([this](std::stop_token st) { AsyncWorkerLoop(st); });
  }
}

PyramidalOpticalFlow::~PyramidalOpticalFlow() {
  if (async_worker_.joinable()) {
    async_worker_.request_stop();
    async_cv_.notify_all();
    async_worker_.join();
  }
}

NeuralInferenceStats PyramidalOpticalFlow::InferenceStats() const {
  std::lock_guard<std::mutex> lock(neural_mutex_);
  return inference_stats_;
}

void PyramidalOpticalFlow::AsyncWorkerLoop(std::stop_token stoken) {
  while (!stoken.stop_requested()) {
    cv::Mat img;
    TimestampNs ts = 0;
    {
      std::unique_lock<std::mutex> lock(async_mutex_);
      async_cv_.wait(lock, stoken, [this] { return has_pending_async_; });
      if (stoken.stop_requested()) {
        break;
      }
      img = std::move(pending_async_img_);
      ts = pending_async_ts_;
      has_pending_async_ = false;
      async_busy_ = true;
    }

    LoopKeyframeFeatures feats = ExtractNeural(img, ts);

    {
      std::lock_guard<std::mutex> lock(async_mutex_);
      if (!feats.keypoints_px.empty()) {
        completed_async_feats_ = std::move(feats);
        completed_async_ts_ = ts;
      }
      async_busy_ = false;
    }
    async_cv_.notify_all();
  }
}

void PyramidalOpticalFlow::SubmitAsyncInference(const cv::Mat& left_gray,
                                                TimestampNs timestamp_ns) {
  if (!async_worker_.joinable() || left_gray.empty()) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(async_mutex_);
    // Single-slot latest-frame policy: never queue stale frames if worker is busy.
    pending_async_img_ = left_gray.clone();
    pending_async_ts_ = timestamp_ns;
    has_pending_async_ = true;
  }
  async_cv_.notify_one();
}

bool PyramidalOpticalFlow::AlignAsyncFeaturesToCurrent(
    const LoopKeyframeFeatures& src, TimestampNs src_ts, const std::vector<cv::Mat>& curr_left_pyr,
    const SO3d& curr_r_c_curr_prev, TimestampNs curr_ts, LoopKeyframeFeatures* out,
    bool* dropped_stale) const {
  *dropped_stale = false;
  if (src.keypoints_px.empty() || curr_left_pyr.empty()) {
    return false;
  }
  if (src_ts == curr_ts) {
    *out = src;
    return true;
  }
  int start_idx = -1;
  for (int i = static_cast<int>(recent_frames_.size()) - 1; i >= 0; --i) {
    if (recent_frames_[static_cast<size_t>(i)].timestamp_ns == src_ts) {
      start_idx = i;
      break;
    }
  }
  if (start_idx < 0) {
    *dropped_stale = true;
    return false;
  }
  const int lag = static_cast<int>(recent_frames_.size()) - start_idx;
  SO3d r_total;
  for (size_t k = static_cast<size_t>(start_idx + 1); k < recent_frames_.size(); ++k) {
    r_total = recent_frames_[k].r_c_curr_prev * r_total;
  }
  r_total = curr_r_c_curr_prev * r_total;
  // Discard async result if too stale or if camera rotated aggressively over >1 lagging frame.
  if (lag > 4 || (lag > 1 && r_total.log().norm() > 0.35)) {
    *dropped_stale = true;
    return false;
  }

  // Build pyramid/rotation chain from src_ts -> ... -> curr_ts.
  std::vector<const std::vector<cv::Mat>*> pyrs;
  std::vector<SO3d> rots;
  pyrs.reserve(static_cast<size_t>(lag + 1));
  rots.reserve(static_cast<size_t>(lag));
  pyrs.push_back(&recent_frames_[static_cast<size_t>(start_idx)].left_pyr);
  for (size_t k = static_cast<size_t>(start_idx + 1); k < recent_frames_.size(); ++k) {
    pyrs.push_back(&recent_frames_[k].left_pyr);
    rots.push_back(recent_frames_[k].r_c_curr_prev);
  }
  pyrs.push_back(&curr_left_pyr);
  rots.push_back(curr_r_c_curr_prev);

  LoopKeyframeFeatures aligned;
  aligned.frame_id = src.frame_id;
  aligned.timestamp_ns = curr_ts;
  aligned.descriptor_type = src.descriptor_type;
  aligned.global_descriptor = src.global_descriptor;
  std::vector<int> kept_rows;
  kept_rows.reserve(src.keypoints_px.size());
  aligned.keypoints_px.reserve(src.keypoints_px.size());
  aligned.scores.reserve(src.keypoints_px.size());

  const double fb_limit = config_.fb_threshold_px * 1.5;
  for (size_t i = 0; i < src.keypoints_px.size(); ++i) {
    Vec2d pt = src.keypoints_px[i];
    bool ok = true;
    for (size_t s = 0; s < rots.size(); ++s) {
      Vec2d next_pt = pt;
      if (rots[s].log().squaredNorm() > 1e-10) {
        Vec3d ray;
        Vec2d pred;
        if (cam_left_->Unproject(pt, &ray) && cam_left_->Project(rots[s] * ray, &pred) &&
            cam_left_->InBounds(pred, 4.0)) {
          next_pt = pred;
        }
      }
      if (!TrackPatch(*pyrs[s], *pyrs[s + 1], pt, &next_pt) || !cam_left_->InBounds(next_pt, 4.0)) {
        ok = false;
        break;
      }
      Vec2d back_pt = pt;
      if (!TrackPatch(*pyrs[s + 1], *pyrs[s], next_pt, &back_pt) ||
          (back_pt - pt).norm() > fb_limit) {
        ok = false;
        break;
      }
      pt = next_pt;
    }
    if (!ok) {
      continue;
    }
    aligned.keypoints_px.push_back(pt);
    if (i < src.scores.size()) {
      aligned.scores.push_back(src.scores[i]);
    }
    kept_rows.push_back(static_cast<int>(i));
  }

  if (aligned.keypoints_px.size() < 12) {
    return false;
  }
  if (src.local_descriptors.cols() == static_cast<Eigen::Index>(src.keypoints_px.size()) &&
      !kept_rows.empty()) {
    aligned.local_descriptors.resize(src.local_descriptors.rows(),
                                     static_cast<Eigen::Index>(kept_rows.size()));
    for (size_t i = 0; i < kept_rows.size(); ++i) {
      aligned.local_descriptors.col(static_cast<Eigen::Index>(i)) =
          src.local_descriptors.col(static_cast<Eigen::Index>(kept_rows[i]));
    }
  }
  *out = std::move(aligned);
  return true;
}

void PyramidalOpticalFlow::Reset() {
  {
    std::unique_lock<std::mutex> lock(async_mutex_);
    has_pending_async_ = false;
    pending_async_img_.release();
    async_cv_.wait(lock, [this] { return !async_busy_; });
    completed_async_feats_.reset();
    completed_async_ts_ = 0;
  }
  last_consumed_async_ts_ = 0;
  recent_frames_.clear();
  has_nominal_stereo_seed_ = false;
  {
    std::lock_guard<std::mutex> lock(neural_mutex_);
    inference_stats_ = {};
  }
  prev_left_pyr_.clear();
  prev_right_pyr_.clear();
  prev_timestamp_ns_ = 0;
  prev_exposure_time_s_ = 0.0;
  prev_left_mean_ = 0.0;
  prev_local_feats_.reset();
  prev_features_.clear();
  host_templates_.clear();
  next_feature_id_ = 1;
  frame_counter_ = 0;
}

void PyramidalOpticalFlow::BuildPyramid(const cv::Mat& img, std::vector<cv::Mat>* pyr) const {
  pyr->clear();
  pyr->reserve(static_cast<size_t>(config_.pyramid_levels));
  pyr->push_back(img);
  for (int lvl = 1; lvl < config_.pyramid_levels; ++lvl) {
    cv::Mat down;
    cv::pyrDown(pyr->back(), down);
    pyr->push_back(std::move(down));
  }
}

bool PyramidalOpticalFlow::BuildHostTemplate(const cv::Mat& img, const Vec2d& uv,
                                             HostPatchTemplate* out) const {
  const int r = std::min(config_.patch_half_size, HostPatchTemplate::kMaxPatchRadius);
  const int n = (2 * r + 1) * (2 * r + 1);
  const double margin = static_cast<double>(r + 2);
  if (img.empty() || uv.x() < margin || uv.y() < margin ||
      uv.x() >= static_cast<double>(img.cols) - margin ||
      uv.y() >= static_cast<double>(img.rows) - margin) {
    return false;
  }

  HostPatchTemplate tmpl;
  tmpl.radius = r;
  tmpl.num_pixels = n;
  tmpl.birth_uv = uv;
  tmpl.last_theta = 0.0;

  std::array<double, HostPatchTemplate::kMaxPatchPixels> raw_vals{};
  double sum_val = 0.0;
  int idx = 0;
  for (int dy = -r; dy <= r; ++dy) {
    for (int dx = -r; dx <= r; ++dx) {
      double val = 0.0;
      double gx = 0.0;
      double gy = 0.0;
      if (!SampleBilinearWithGrad(img, uv.x() + dx, uv.y() + dy, &val, &gx, &gy)) {
        return false;
      }
      raw_vals[static_cast<size_t>(idx)] = val;
      tmpl.jx[static_cast<size_t>(idx)] = gx;
      tmpl.jy[static_cast<size_t>(idx)] = gy;
      sum_val += val;
      ++idx;
    }
  }

  const double raw_mean = sum_val / static_cast<double>(n);
  const double norm_mean = std::max(1.0, raw_mean);
  double zm_sq = 0.0;
  Mat3d h_se2 = Mat3d::Zero();
  idx = 0;
  for (int dy = -r; dy <= r; ++dy) {
    for (int dx = -r; dx <= r; ++dx) {
      const size_t k = static_cast<size_t>(idx);
      const double zm = raw_vals[k] - raw_mean;
      tmpl.tmpl_zm[k] = zm;
      zm_sq += zm * zm;
      tmpl.tmpl[k] = raw_vals[k] / norm_mean;
      const double jx = tmpl.jx[k] / norm_mean;
      const double jy = tmpl.jy[k] / norm_mean;
      const double jth = -jx * static_cast<double>(dy) + jy * static_cast<double>(dx);
      tmpl.jx[k] = jx;
      tmpl.jy[k] = jy;
      tmpl.jth[k] = jth;
      const Vec3d j(jx, jy, jth);
      h_se2 += j * j.transpose();
      ++idx;
    }
  }

  tmpl.tmpl_zm_norm = std::sqrt(zm_sq);
  if (tmpl.tmpl_zm_norm < 4.0) {
    return false;
  }

  const Mat2d h_tt = h_se2.topLeftCorner<2, 2>();
  const double det_tt = h_tt(0, 0) * h_tt(1, 1) - h_tt(0, 1) * h_tt(1, 0);
  if (det_tt < 1e-6) {
    return false;
  }
  tmpl.h_tt_inv = h_tt.inverse();

  // Check Schur complement of the rotational DoF before enabling 3-DoF SE(2) updates.
  const Vec2d h_t_th = h_se2.block<2, 1>(0, 2);
  const double h_th_eff = h_se2(2, 2) - h_t_th.dot(tmpl.h_tt_inv * h_t_th);
  if (h_th_eff > 1e-5 && h_se2.determinant() > 1e-9) {
    tmpl.h_se2_inv = h_se2.inverse();
    tmpl.se2_well_conditioned = tmpl.h_se2_inv.allFinite();
  }
  tmpl.valid = true;
  *out = tmpl;
  return true;
}

bool PyramidalOpticalFlow::AlignToHostTemplate(const HostPatchTemplate& tmpl,
                                               const cv::Mat& curr_img, double min_zncc,
                                               double max_shift_px, Vec2d* uv, double* theta,
                                               double* zncc_out, double* mean_abs_res_out) const {
  if (!tmpl.valid || curr_img.empty()) {
    return false;
  }
  const int r = tmpl.radius;
  const int n = tmpl.num_pixels;
  const double margin = std::ceil(1.42 * static_cast<double>(r)) + 2.0;
  const double max_shift = std::max(0.5, max_shift_px);
  const double max_rot = std::max(0.1, config_.host_anchor_max_rot_rad);
  const Vec2d seed_uv = *uv;
  Vec2d pos = *uv;
  double th = std::clamp(*theta, -max_rot, max_rot);

  std::array<double, HostPatchTemplate::kMaxPatchPixels> curr_vals{};
  double last_mean_abs_res = 0.0;
  double curr_raw_mean = 0.0;
  bool sampled_valid = false;
  const int max_iters = std::max(1, config_.host_anchor_max_iterations);

  auto sample_warped = [&](const Vec2d& p, double ang) -> bool {
    if (p.x() < margin || p.y() < margin || p.x() >= static_cast<double>(curr_img.cols) - margin ||
        p.y() >= static_cast<double>(curr_img.rows) - margin) [[unlikely]] {
      return false;
    }
    const double c = std::cos(ang);
    const double s = std::sin(ang);
    double sum_v = 0.0;
    int k = 0;
    for (int dy = -r; dy <= r; ++dy) {
      for (int dx = -r; dx <= r; ++dx) {
        const double sx = p.x() + c * static_cast<double>(dx) - s * static_cast<double>(dy);
        const double sy = p.y() + s * static_cast<double>(dx) + c * static_cast<double>(dy);
        double v = 0.0;
        if (!SampleBilinear(curr_img, sx, sy, &v)) [[unlikely]] {
          return false;
        }
        curr_vals[static_cast<size_t>(k)] = v;
        sum_v += v;
        ++k;
      }
    }
    curr_raw_mean = sum_v / static_cast<double>(n);
    return true;
  };

  for (int iter = 0; iter < max_iters; ++iter) {
    if (!sample_warped(pos, th)) {
      return false;
    }
    sampled_valid = true;
    const double curr_mean = std::max(1.0, curr_raw_mean);
    Vec3d b = Vec3d::Zero();
    double abs_res_sum = 0.0;
    for (int k = 0; k < n; ++k) {
      const size_t idx = static_cast<size_t>(k);
      const double res = (curr_vals[idx] / curr_mean) - tmpl.tmpl[idx];
      abs_res_sum += std::abs(res);
      b.x() += tmpl.jx[idx] * res;
      b.y() += tmpl.jy[idx] * res;
      b.z() += tmpl.jth[idx] * res;
    }
    last_mean_abs_res = abs_res_sum / static_cast<double>(n);

    Vec3d delta = Vec3d::Zero();
    if (tmpl.se2_well_conditioned) {
      delta = tmpl.h_se2_inv * b;
    } else {
      delta.head<2>() = tmpl.h_tt_inv * b.head<2>();
    }
    if (!delta.allFinite()) {
      return false;
    }

    // Inverse-compositional SE(2) parameter update: W <- W * (dW)^{-1}.
    const double c = std::cos(th);
    const double s = std::sin(th);
    pos.x() -= (c * delta.x() - s * delta.y());
    pos.y() -= (s * delta.x() + c * delta.y());
    th -= std::clamp(delta.z(), -0.25, 0.25);

    if ((pos - seed_uv).squaredNorm() > (max_shift * 1.5) * (max_shift * 1.5) ||
        std::abs(th) > max_rot) {
      return false;
    }
    if (delta.head<2>().squaredNorm() < config_.convergence_eps * config_.convergence_eps &&
        std::abs(delta.z()) < 1e-3) {
      break;
    }
  }

  if (!sampled_valid || (pos - seed_uv).norm() > max_shift || std::abs(th) > max_rot) {
    return false;
  }
  if (!sample_warped(pos, th)) {
    return false;
  }

  // Birth-frame ZNCC identity verification (eliminates T-junction & gradual template drift).
  double num = 0.0;
  double curr_zm_sq = 0.0;
  for (int k = 0; k < n; ++k) {
    const size_t idx = static_cast<size_t>(k);
    const double czm = curr_vals[idx] - curr_raw_mean;
    num += czm * tmpl.tmpl_zm[idx];
    curr_zm_sq += czm * czm;
  }
  const double zncc =
      (curr_zm_sq >= 16.0 && tmpl.tmpl_zm_norm > 0.0)
          ? (num / (std::sqrt(curr_zm_sq) * tmpl.tmpl_zm_norm))
          : -1.0;
  if (zncc_out != nullptr) {
    *zncc_out = zncc;
  }
  if (mean_abs_res_out != nullptr) {
    *mean_abs_res_out = last_mean_abs_res;
  }
  if (zncc < min_zncc) {
    return false;
  }
  *uv = pos;
  *theta = th;
  return true;
}

std::optional<HostPatchTemplate> PyramidalOpticalFlow::GetHostTemplate(FeatureId id) const {
  const auto it = host_templates_.find(id);
  if (it == host_templates_.end() || !it->second.valid) {
    return std::nullopt;
  }
  return it->second;
}

bool PyramidalOpticalFlow::MatchHostTemplate(const HostPatchTemplate& tmpl,
                                             const cv::Mat& curr_left_gray, double min_zncc,
                                             double max_shift_px, Vec2d* uv, double* theta,
                                             double* zncc_out) const {
  if (!tmpl.valid || curr_left_gray.empty() || uv == nullptr || theta == nullptr) {
    return false;
  }
  const Vec2d center_seed = *uv;
  const double init_theta = *theta;
  // Fast primary attempt right at the predicted reprojection pixel (covers <2.5 px drift).
  Vec2d cand_uv = center_seed;
  double cand_th = init_theta;
  double best_zncc = -1.0;
  if (AlignToHostTemplate(tmpl, curr_left_gray, min_zncc, max_shift_px, &cand_uv, &cand_th,
                          &best_zncc)) {
    *uv = cand_uv;
    *theta = cand_th;
    if (zncc_out != nullptr) *zncc_out = best_zncc;
    return true;
  }
  if (max_shift_px <= 2.6) {
    return false;
  }
  // Multi-seed coarse grid fallback (±2.5 px) catches up to ~5 px reprojection drift on micro-loops.
  constexpr std::array<std::pair<double, double>, 4> kOffsets = {
      {{2.5, 0.0}, {-2.5, 0.0}, {0.0, 2.5}, {0.0, -2.5}}};
  bool found = false;
  Vec2d best_uv = center_seed;
  double best_th = init_theta;
  best_zncc = min_zncc - 1e-6;
  for (const auto& [ox, oy] : kOffsets) {
    Vec2d s_uv = center_seed + Vec2d(ox, oy);
    double s_th = init_theta;
    double z = -1.0;
    if (AlignToHostTemplate(tmpl, curr_left_gray, min_zncc, 2.5, &s_uv, &s_th, &z) &&
        (s_uv - center_seed).norm() <= max_shift_px && z > best_zncc) {
      best_zncc = z;
      best_uv = s_uv;
      best_th = s_th;
      found = true;
    }
  }
  if (found) {
    *uv = best_uv;
    *theta = best_th;
    if (zncc_out != nullptr) *zncc_out = best_zncc;
  }
  return found;
}

bool PyramidalOpticalFlow::TrackPatchLevel(const cv::Mat& prev_img, const cv::Mat& curr_img,
                                           const Vec2d& prev_uv, Vec2d* curr_uv,
                                           double* mean_abs_res_out) const {
  constexpr int kMaxPatchRadius = 4;
  constexpr int kMaxPatchPixels = (2 * kMaxPatchRadius + 1) * (2 * kMaxPatchRadius + 1);
  const int r = std::min(config_.patch_half_size, kMaxPatchRadius);
  const int n = (2 * r + 1) * (2 * r + 1);
  const double margin = static_cast<double>(r + 2);
  if (prev_uv.x() < margin || prev_uv.y() < margin ||
      prev_uv.x() >= static_cast<double>(prev_img.cols) - margin ||
      prev_uv.y() >= static_cast<double>(prev_img.rows) - margin) [[unlikely]] {
    return false;
  }

  // Zero-heap-allocation stack buffers for mean-normalized inverse-compositional KLT.
  std::array<double, kMaxPatchPixels> tmpl{};
  std::array<double, kMaxPatchPixels> gx{};
  std::array<double, kMaxPatchPixels> gy{};
  double tmpl_mean = 0.0;
  int idx = 0;
  for (int dy = -r; dy <= r; ++dy) {
    for (int dx = -r; dx <= r; ++dx) {
      double val = 0.0;
      double dx_v = 0.0;
      double dy_v = 0.0;
      if (!SampleBilinearWithGrad(prev_img, prev_uv.x() + dx, prev_uv.y() + dy, &val, &dx_v, &dy_v))
          [[unlikely]] {
        return false;
      }
      tmpl[static_cast<size_t>(idx)] = val;
      gx[static_cast<size_t>(idx)] = dx_v;
      gy[static_cast<size_t>(idx)] = dy_v;
      tmpl_mean += val;
      ++idx;
    }
  }
  tmpl_mean /= static_cast<double>(n);
  if (tmpl_mean < 1.0) {
    tmpl_mean = 1.0;
  }

  // Mean-normalized template values and gradients (gain/exposure invariant).
  Mat2d h = Mat2d::Zero();
  for (int k = 0; k < n; ++k) {
    tmpl[static_cast<size_t>(k)] /= tmpl_mean;
    gx[static_cast<size_t>(k)] /= tmpl_mean;
    gy[static_cast<size_t>(k)] /= tmpl_mean;
    h(0, 0) += gx[static_cast<size_t>(k)] * gx[static_cast<size_t>(k)];
    h(0, 1) += gx[static_cast<size_t>(k)] * gy[static_cast<size_t>(k)];
    h(1, 1) += gy[static_cast<size_t>(k)] * gy[static_cast<size_t>(k)];
  }
  h(1, 0) = h(0, 1);

  const double det = h(0, 0) * h(1, 1) - h(0, 1) * h(1, 0);
  if (det < 1e-6) [[unlikely]] {
    return false;
  }
  const Mat2d h_inv = h.inverse();

  Vec2d pos = *curr_uv;
  std::array<double, kMaxPatchPixels> curr_vals{};
  double last_mean_abs_res = 0.0;
  for (int iter = 0; iter < config_.max_iterations; ++iter) {
    if (pos.x() < margin || pos.y() < margin ||
        pos.x() >= static_cast<double>(curr_img.cols) - margin ||
        pos.y() >= static_cast<double>(curr_img.rows) - margin) [[unlikely]] {
      return false;
    }

    double curr_mean = 0.0;
    int k = 0;
    for (int dy = -r; dy <= r; ++dy) {
      for (int dx = -r; dx <= r; ++dx) {
        double v = 0.0;
        if (!SampleBilinear(curr_img, pos.x() + dx, pos.y() + dy, &v)) [[unlikely]] {
          return false;
        }
        curr_vals[static_cast<size_t>(k)] = v;
        curr_mean += v;
        ++k;
      }
    }
    curr_mean /= static_cast<double>(n);
    if (curr_mean < 1.0) {
      curr_mean = 1.0;
    }

    Vec2d b = Vec2d::Zero();
    double abs_res_sum = 0.0;
    for (int j = 0; j < n; ++j) {
      const double res =
          (curr_vals[static_cast<size_t>(j)] / curr_mean) - tmpl[static_cast<size_t>(j)];
      abs_res_sum += std::abs(res);
      b.x() += gx[static_cast<size_t>(j)] * res;
      b.y() += gy[static_cast<size_t>(j)] * res;
    }
    last_mean_abs_res = abs_res_sum / static_cast<double>(n);

    const Vec2d delta = -h_inv * b;
    pos += delta;
    if (delta.squaredNorm() < config_.convergence_eps * config_.convergence_eps) {
      break;
    }
  }

  if (pos.x() < margin || pos.y() < margin ||
      pos.x() >= static_cast<double>(curr_img.cols) - margin ||
      pos.y() >= static_cast<double>(curr_img.rows) - margin) {
    return false;
  }
  if (mean_abs_res_out != nullptr) {
    *mean_abs_res_out = last_mean_abs_res;
  }
  *curr_uv = pos;
  return true;
}

bool PyramidalOpticalFlow::TrackPatch(const std::vector<cv::Mat>& prev_pyr,
                                      const std::vector<cv::Mat>& curr_pyr, const Vec2d& prev_uv,
                                      Vec2d* curr_uv, double* mean_abs_res_out) const {
  const int levels = static_cast<int>(prev_pyr.size());
  const double top_scale = 1.0 / static_cast<double>(1 << (levels - 1));
  Vec2d est = (*curr_uv) * top_scale;

  for (int lvl = levels - 1; lvl >= 0; --lvl) {
    const double scale = 1.0 / static_cast<double>(1 << lvl);
    const Vec2d prev_lvl = prev_uv * scale;
    if (!TrackPatchLevel(prev_pyr[static_cast<size_t>(lvl)], curr_pyr[static_cast<size_t>(lvl)],
                         prev_lvl, &est, lvl == 0 ? mean_abs_res_out : nullptr)) {
      return false;
    }
    if (lvl > 0) {
      est *= 2.0;
    }
  }

  *curr_uv = est;
  return true;
}

double PyramidalOpticalFlow::EpipolarErrorPx(const Vec2d& uv_left, const Vec2d& uv_right) const {
  Vec3d b0 = Vec3d::Zero();
  Vec3d b1 = Vec3d::Zero();
  if (!cam_left_->Unproject(uv_left, &b0) || !cam_right_->Unproject(uv_right, &b1)) {
    return 1e6;
  }
  // Sampson-like angular epipolar error scaled by approximate focal length.
  const double alg = std::abs(b1.transpose() * essential_c1_c0_ * b0);
  const Vec3d e_b0 = essential_c1_c0_ * b0;
  const double denom = std::sqrt(e_b0.x() * e_b0.x() + e_b0.y() * e_b0.y() + 1e-12);
  const double approx_f = 0.5 * (static_cast<double>(cam_left_->Width()) * 0.7);
  return (alg / denom) * approx_f;
}

// The half turn maps calibrated raw pixels to the right patch pyramid and back.
Vec2d PyramidalOpticalFlow::RightPatchPixel(const Vec2d& pixel, cv::Size image_size) const {
  if (half_turn_right_patches_)
    return {image_size.width - 1 - pixel.x(), image_size.height - 1 - pixel.y()};
  return pixel;
}

void PyramidalOpticalFlow::MatchStereo(const std::vector<cv::Mat>& left_pyr,
                                       const std::vector<cv::Mat>& right_pyr,
                                       std::vector<TrackedFeature>* features,
                                       int* num_stereo,
                                       OpticalFlowResult* stats) const {
  *num_stereo = 0;
  // Carry forward previous-frame triangulated depth per tracked ID so close-range surfaces
  // (e.g. 0.3-0.8 m desktop scenes with 30-60 px disparity) stay inside KLT's capture basin
  // on both rectified pinhole and distorted fisheye/radtan lenses.
  std::unordered_map<FeatureId, double> prev_depth;
  const SE3d t_c0_c1 = t_c1_c0_.inverse();
  const Mat3d r_01 = t_c0_c1.so3().matrix();
  const Vec3d t_01 = t_c0_c1.translation();
  if (t_01.squaredNorm() > 1e-8) {
    prev_depth.reserve(prev_features_.size());
    for (const auto& pf : prev_features_) {
      if (!pf.has_right) continue;
      Vec3d b0, b1;
      if (!cam_left_->Unproject(pf.uv_left, &b0) || !cam_right_->Unproject(pf.uv_right, &b1))
        continue;
      const Vec3d d0 = b0.normalized();
      const Vec3d d1 = (r_01 * b1).normalized();
      const double a01 = -d0.dot(d1);
      const double det = 1.0 - a01 * a01;
      if (det < 1e-6) continue;
      const double s0 = (d0.dot(t_01) - a01 * (-d1.dot(t_01))) / det;
      if (s0 >= 0.15 && s0 <= 25.0) {
        prev_depth.emplace(pf.id, s0);
      }
    }
  }

  struct StereoSlot {
    bool matched = false;
    Vec2d uv_right = Vec2d::Zero();
    uint8_t reject_code = 0;  // 1=klt, 2=fb, 3=epi, 4=zncc
  };
  const size_t n_feat = features->size();
  std::vector<StereoSlot> stereo_slots(n_feat);

  auto try_match = [&](const TrackedFeature& feat, const Vec2d& guess_right, bool record_reject,
                       StereoSlot* out) -> bool {
    Vec2d tracked_right = RightPatchPixel(guess_right, right_pyr.front().size());
    if (!TrackPatch(left_pyr, right_pyr, feat.uv_left, &tracked_right)) {
      if (record_reject) out->reject_code = 1;
      return false;
    }
    Vec2d back_left = feat.uv_left;
    if (!TrackPatch(right_pyr, left_pyr, tracked_right, &back_left) ||
        (back_left - feat.uv_left).norm() > config_.fb_threshold_px * 1.5) {
      if (record_reject) out->reject_code = 2;
      return false;
    }
    const Vec2d raw_right = RightPatchPixel(tracked_right, right_pyr.front().size());
    if (EpipolarErrorPx(feat.uv_left, raw_right) > config_.stereo_epipolar_px) {
      if (record_reject) out->reject_code = 3;
      return false;
    }
    if (PatchZncc5x5(left_pyr[0], right_pyr[0], feat.uv_left, tracked_right) < 0.70) {
      if (record_reject) out->reject_code = 4;
      return false;
    }
    out->matched = true;
    out->uv_right = raw_right;
    out->reject_code = 0;
    return true;
  };

  cv::parallel_for_(cv::Range(0, static_cast<int>(n_feat)), [&](const cv::Range& range) {
    for (int idx = range.start; idx < range.end; ++idx) {
      const auto& feat = (*features)[static_cast<size_t>(idx)];
      auto& slot = stereo_slots[static_cast<size_t>(idx)];
      Vec3d b0 = Vec3d::Zero();
      const bool has_ray = cam_left_->Unproject(feat.uv_left, &b0);

      Vec2d guess_right = feat.uv_left;
      if (has_ray) {
        const Vec3d p_c1 = t_c1_c0_ * (b0 * 2.5);
        Vec2d proj;
        if (cam_right_->Project(p_c1, &proj) && cam_right_->InBounds(proj, 6.0)) {
          guess_right = proj;
        }
      }

      if (has_ray) {
        if (const auto it = prev_depth.find(feat.id); it != prev_depth.end() && it->second < 1.5) {
          Vec2d close_guess;
          if (cam_right_->Project(t_c1_c0_ * (b0 * it->second), &close_guess) &&
              cam_right_->InBounds(close_guess, 6.0) && try_match(feat, close_guess, false, &slot)) {
            continue;
          }
        }
      }
      try_match(feat, guess_right, true, &slot);
    }
  });

  for (size_t idx = 0; idx < n_feat; ++idx) {
    auto& feat = (*features)[idx];
    const auto& slot = stereo_slots[idx];
    if (slot.matched) {
      feat.uv_right = slot.uv_right;
      feat.has_right = true;
      ++(*num_stereo);
    } else {
      feat.has_right = false;
      if (stats != nullptr) {
        if (slot.reject_code == 1) ++stats->stereo_reject_klt;
        else if (slot.reject_code == 2) ++stats->stereo_reject_fb;
        else if (slot.reject_code == 3) ++stats->stereo_reject_epi;
        else if (slot.reject_code == 4) ++stats->stereo_reject_zncc;
      }
    }
  }
}

// The nominal-depth KLT seed can miss close surfaces by tens of pixels.
// Search over inverse range in a coarser image, then validate at native resolution.
void PyramidalOpticalFlow::RecoverStereoDepth(const std::vector<cv::Mat>& left_pyr,
                                             const std::vector<cv::Mat>& right_pyr,
                                             OpticalFlowResult* result, int max_recovered,
                                             double min_coarse_zncc) const {
  const double baseline = t_c1_c0_.translation().norm();
  if (baseline == 0.)
    return;
  const size_t level = std::min<size_t>(1, left_pyr.size() - 1);
  const double scale = 1.0 / (1 << level);
  const double step = 2.0 / (cam_right_->Width() * baseline);
  // Match the minimum ray length accepted by the backend stereo triangulator.
  constexpr double kMinRangeM = 0.15;
  for (auto& feature : result->features) {
    if (result->num_stereo_matches >= max_recovered) {
      break;
    }
    Vec3d bearing;
    if (feature.has_right || !cam_left_->Unproject(feature.uv_left, &bearing))
      continue;
    const Vec3d direction = t_c1_c0_.so3() * bearing;
    std::vector<std::pair<Vec2d, double>> samples;
    samples.reserve(64);
    double best_score = min_coarse_zncc;
    Vec2d best = Vec2d::Zero();
    for (double rho = 0.; rho <= 1. / kMinRangeM; rho += step) {
      Vec2d raw;
      if (!cam_right_->Project(direction + rho * t_c1_c0_.translation(), &raw))
        continue;
      const Vec2d pixel = RightPatchPixel(raw, right_pyr.front().size());
      const double score = PatchZncc5x5(left_pyr[level], right_pyr[level],
                                        feature.uv_left * scale, pixel * scale);
      if (score > 0.60) {
        samples.emplace_back(pixel, score);
      }
      if (score > best_score) {
        best_score = score;
        best = pixel;
      }
    }
    if (best_score <= min_coarse_zncc) {
      continue;
    }
    // Uniqueness check along the epipolar line: reject periodic/repetitive textures (e.g.,
    // checkerboards, blinds, keyboard keys) where multiple disparities score nearly as high.
    double second_best = -1.0;
    for (const auto& [cand_px, cand_score] : samples) {
      if ((cand_px - best).norm() > 4.0 && cand_score > second_best) {
        second_best = cand_score;
      }
    }
    if (second_best > 0.0 && (best_score - second_best) < 0.12) {
      continue;
    }
    if (!TrackPatchLevel(left_pyr[0], right_pyr[0], feature.uv_left, &best))
      continue;
    Vec2d back = feature.uv_left;
    const Vec2d raw = RightPatchPixel(best, right_pyr.front().size());
    if (!TrackPatchLevel(right_pyr[0], left_pyr[0], best, &back) ||
        (back - feature.uv_left).norm() > config_.fb_threshold_px * 1.5 ||
        EpipolarErrorPx(feature.uv_left, raw) > config_.stereo_epipolar_px ||
        PatchZncc5x5(left_pyr[0], right_pyr[0], feature.uv_left, best) < 0.70)
      continue;
    feature.uv_right = raw;
    feature.has_right = true;
    ++result->num_stereo_matches;
  }
}

void PyramidalOpticalFlow::DetectNewFeatures(const cv::Mat& left_img,
                                             std::vector<TrackedFeature>* features,
                                             int* num_added) {
  *num_added = 0;
  if (static_cast<int>(features->size()) >= config_.max_features) {
    return;
  }

  const double coherence = ComputeStructuralCoherence(left_img);
  // Pre-smooth before Shi-Tomasi so high-ISO pixel grain loses energy while true corners survive.
  cv::Mat smooth;
  cv::GaussianBlur(left_img, smooth, cv::Size(3, 3), 0.9);

  const int rows = smooth.rows;
  const int cols = smooth.cols;
  const int cell_w = std::max(16, cols / config_.grid_cols);
  const int cell_h = std::max(16, rows / config_.grid_rows);
  const int border = std::max(config_.patch_half_size + 4, 8);
  const double min_dist_sq =
      static_cast<double>(config_.min_feature_dist_px * config_.min_feature_dist_px);

  const int total_cells = config_.grid_rows * config_.grid_cols;
  const int max_per_cell = std::max(1, (config_.max_features + total_cells - 1) / total_cells);
  std::vector<int> cell_counts(static_cast<size_t>(total_cells), 0);
  for (const auto& f : *features) {
    const int gc = std::clamp(static_cast<int>(f.uv_left.x()) / cell_w, 0, config_.grid_cols - 1);
    const int gr = std::clamp(static_cast<int>(f.uv_left.y()) / cell_h, 0, config_.grid_rows - 1);
    ++cell_counts[static_cast<size_t>(gr * config_.grid_cols + gc)];
  }

  struct Candidate {
    int x = 0;
    int y = 0;
    double score = 0.0;
  };
  std::vector<Candidate> candidates;

  // Raise corner threshold sharply in pure high-ISO noise frames (coherence < 0.83) so only
  // genuine bright structural edges/lights are detected instead of sensor grain.
  double min_corner_score =
      0.20 * static_cast<double>(config_.fast_threshold * config_.fast_threshold);
  if (coherence < 0.83) {
    min_corner_score *= 8.0;
  }

  // Detect localized saturated glare / chasing LED strips (0.2%..25% of pixels >= 248).
  // Softly penalize corners on saturated patches so static scene geometry always wins over
  // moving LED reflections, while still allowing bright lights in pitch-black tunnels.
  int sat_count = 0;
  int sample_count = 0;
  for (int y = border; y < rows - border; y += 4) {
    const uint8_t* raw_row = left_img.ptr<uint8_t>(y);
    for (int x = border; x < cols - border; x += 4) {
      if (raw_row[x] >= 248) {
        ++sat_count;
      }
      ++sample_count;
    }
  }
  const double sat_ratio =
      (sample_count > 0) ? (static_cast<double>(sat_count) / static_cast<double>(sample_count))
                         : 0.0;
  const bool penalize_local_saturation = (sat_ratio > 0.002 && sat_ratio < 0.25);

  auto has_saturated_patch = [&](int cx, int cy) -> bool {
    if (left_img.ptr<uint8_t>(cy)[cx] >= 248) {
      return true;
    }
    int n_sat = 0;
    for (int dy = -2; dy <= 2; ++dy) {
      const uint8_t* r = left_img.ptr<uint8_t>(cy + dy);
      for (int dx = -2; dx <= 2; ++dx) {
        if (r[cx + dx] >= 248) {
          ++n_sat;
          if (n_sat >= 3) {
            return true;
          }
        }
      }
    }
    return false;
  };

  std::vector<std::vector<Candidate>> cell_picked(static_cast<size_t>(total_cells));
  cv::parallel_for_(cv::Range(0, total_cells), [&](const cv::Range& range) {
    for (int cid = range.start; cid < range.end; ++cid) {
      const int gr = cid / config_.grid_cols;
      const int gc = cid % config_.grid_cols;
      const int need = max_per_cell - cell_counts[static_cast<size_t>(cid)];
      if (need <= 0) {
        continue;
      }
      const int x0 = std::max(border, gc * cell_w);
      const int y0 = std::max(border, gr * cell_h);
      const int x1 = std::min(cols - border - 1, (gc + 1) * cell_w);
      const int y1 = std::min(rows - border - 1, (gr + 1) * cell_h);

      std::vector<Candidate> cell_cands;
      // Stride 2 for fast Cortex-A55 detection.
      for (int y = y0; y < y1; y += 2) {
        for (int x = x0; x < x1; x += 2) {
          double s = ShiTomasiScore(smooth, x, y);
          if (s >= min_corner_score) {
            if (penalize_local_saturation && has_saturated_patch(x, y)) {
              s *= 0.05;
            }
            cell_cands.push_back({x, y, s});
          }
        }
      }
      if (cell_cands.empty()) {
        continue;
      }
      std::ranges::sort(cell_cands,
                        [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
      int picked = 0;
      auto& cell_kept = cell_picked[static_cast<size_t>(cid)];
      for (const auto& c : cell_cands) {
        if (picked >= need) {
          break;
        }
        bool close_in_cell = false;
        for (const auto& k : cell_kept) {
          const double dx = static_cast<double>(c.x - k.x);
          const double dy = static_cast<double>(c.y - k.y);
          if (dx * dx + dy * dy < min_dist_sq) {
            close_in_cell = true;
            break;
          }
        }
        if (close_in_cell) {
          continue;
        }
        cell_kept.push_back(c);
        ++picked;
      }
    }
  });
  for (const auto& cell_kept : cell_picked) {
    candidates.insert(candidates.end(), cell_kept.begin(), cell_kept.end());
  }

  std::ranges::sort(candidates,
                    [](const Candidate& a, const Candidate& b) { return a.score > b.score; });

  for (const auto& cand : candidates) {
    if (static_cast<int>(features->size()) >= config_.max_features) {
      break;
    }
    const Vec2d pt(static_cast<double>(cand.x), static_cast<double>(cand.y));
    bool too_close = false;
    for (const auto& f : *features) {
      if ((f.uv_left - pt).squaredNorm() < min_dist_sq) {
        too_close = true;
        break;
      }
    }
    if (too_close) {
      continue;
    }

    TrackedFeature feat;
    feat.id = next_feature_id_++;
    feat.uv_left = pt;
    feat.age = 1;
    feat.quality_score = cand.score;
    features->push_back(feat);
    ++(*num_added);
  }
}

LoopKeyframeFeatures PyramidalOpticalFlow::ExtractNeural(const cv::Mat& image,
                                                         TimestampNs timestamp_ns) {
  HfNetRawOutput raw;
  bool ok = false;
  {
    std::lock_guard<std::mutex> lock(neural_mutex_);
    ok = neural_backend_->Infer(image, &raw);
    if (ok) {
      ++inference_stats_.successful;
    } else {
      ++inference_stats_.failed;
    }
  }
  if (!ok) {
    return {};
  }
  return postprocessor_.PostProcess(0, timestamp_ns, image.cols, image.rows, raw);
}

LoopKeyframeFeatures PyramidalOpticalFlow::NeuralStereoFeatures(FrameId id,
                                                                TimestampNs timestamp_ns) {
  if (!neural_backend_ || timestamp_ns != prev_timestamp_ns_ || prev_right_pyr_.empty())
    return {};
  if (!prev_local_feats_) {
    std::lock_guard<std::mutex> lock(async_mutex_);
    if (completed_async_feats_.has_value() && completed_async_ts_ == timestamp_ns) {
      prev_local_feats_ = completed_async_feats_;
    }
  }
  if (!prev_local_feats_)
    prev_local_feats_ = ExtractNeural(prev_left_pyr_.front(), timestamp_ns);
  auto features = *prev_local_feats_;
  features.frame_id = id;
  features.timestamp_ns = timestamp_ns;
  features.descriptor_type = DescriptorType::kHfNet;
  features.feature_ids.assign(features.keypoints_px.size(), 0);
  for (size_t index = 0; index < features.keypoints_px.size(); ++index) {
    double best_sq = 16.0;  // 4 px association radius to tracked feature IDs
    for (const auto& tf : prev_features_) {
      const double dsq = (tf.uv_left - features.keypoints_px[index]).squaredNorm();
      if (dsq < best_sq) {
        best_sq = dsq;
        features.feature_ids[index] = tf.id;
      }
    }
  }
  OpticalFlowResult stereo_res;
  stereo_res.features.resize(features.keypoints_px.size());
  for (size_t index = 0; index < stereo_res.features.size(); ++index) {
    stereo_res.features[index].id = features.feature_ids[index];
    stereo_res.features[index].uv_left = features.keypoints_px[index];
  }
  MatchStereo(prev_left_pyr_, prev_right_pyr_, &stereo_res.features,
              &stereo_res.num_stereo_matches);
  RecoverStereoDepth(prev_left_pyr_, prev_right_pyr_, &stereo_res,
                     /*max_recovered=*/400, /*min_coarse_zncc=*/0.72);
  const auto& points = stereo_res.features;
  features.has_3d.resize(points.size());
  features.keypoints_3d_cam.resize(points.size(), Vec3d::Zero());
  for (size_t index = 0; index < points.size(); ++index) {
    const auto& point = points[index];
    features.has_3d[index] =
        point.has_right &&
        TriangulateRayPair(*cam_left_, *cam_right_, t_c1_c0_, point.uv_left, point.uv_right,
                           LocalFeatureConfig{}.max_stereo_depth_m,
                           &features.keypoints_3d_cam[index]);
  }
  return features;
}

OpticalFlowResult PyramidalOpticalFlow::ProcessFrame(const StereoFrame& frame,
                                                     const SO3d& r_c_curr_prev,
                                                     const LoopKeyframeFeatures* curr_local_feats,
                                                     const Vec3d* endpoint_gyro_delta_c0) {
  const auto t0 = std::chrono::steady_clock::now();
  OpticalFlowResult result;
  result.timestamp_ns = frame.timestamp_ns;

  if (frame.left_gray.empty() || frame.right_gray.empty() || frame.left_gray.type() != CV_8UC1 ||
      frame.right_gray.type() != CV_8UC1) {
    return result;
  }

  std::vector<cv::Mat> curr_left_pyr;
  std::vector<cv::Mat> curr_right_pyr;
  BuildPyramid(frame.left_gray, &curr_left_pyr);
  cv::Mat right_for_patches;
  if (half_turn_right_patches_)
    cv::rotate(frame.right_gray, right_for_patches, cv::ROTATE_180);
  else
    right_for_patches = frame.right_gray;
  BuildPyramid(right_for_patches, &curr_right_pyr);

  const bool use_rot_prior = r_c_curr_prev.log().squaredNorm() > 1e-8;
  const double curr_left_mean =
      config_.enable_exposure_comp_klt ? cv::mean(frame.left_gray)[0] : 0.0;

  // 1. Temporal tracking of existing left features with gyro-rotation prediction & FB check.
  double photo_res_sum = 0.0;
  int photo_res_cnt = 0;
  struct TrackedPair {
    TrackedFeature feat;
    Vec2d prev_uv;
    Vec2d pred_uv;
  };
  struct TrackSlot {
    bool ok = false;
    TrackedPair pair;
    double patch_res = 0.0;
  };
  if (!prev_left_pyr_.empty()) {
    auto run_temporal_klt = [&](const std::vector<cv::Mat>& prev_pyr,
                                std::vector<TrackedPair>* out_tracked, double* out_res_sum,
                                int* out_res_cnt) {
      out_tracked->clear();
      out_tracked->reserve(prev_features_.size());
      *out_res_sum = 0.0;
      *out_res_cnt = 0;
      const size_t n = prev_features_.size();
      std::vector<TrackSlot> slots(n);
      cv::parallel_for_(cv::Range(0, static_cast<int>(n)), [&](const cv::Range& range) {
        for (int idx = range.start; idx < range.end; ++idx) {
          const auto& prev_f = prev_features_[static_cast<size_t>(idx)];
          Vec2d pred_uv = prev_f.uv_left;
          if (use_rot_prior) {
            Vec3d b_prev;
            Vec2d uv_pred;
            if (cam_left_->Unproject(prev_f.uv_left, &b_prev) &&
                cam_left_->Project(r_c_curr_prev * b_prev, &uv_pred) &&
                cam_left_->InBounds(uv_pred, 6.0)) {
              pred_uv = uv_pred;
            }
          }
          Vec2d curr_uv = pred_uv;
          double patch_res = 0.0;
          if (!TrackPatch(prev_pyr, curr_left_pyr, prev_f.uv_left, &curr_uv, &patch_res)) {
            continue;
          }
          Vec2d back_uv = prev_f.uv_left;
          if (!TrackPatch(curr_left_pyr, prev_pyr, curr_uv, &back_uv)) {
            continue;
          }
          if ((back_uv - prev_f.uv_left).norm() > config_.fb_threshold_px) {
            continue;
          }
          TrackedFeature next_f = prev_f;
          next_f.uv_left = curr_uv;
          next_f.has_right = false;
          next_f.obs_sigma_scale = 1.0;
          next_f.age = prev_f.age + 1;
          slots[static_cast<size_t>(idx)] = {true, {next_f, prev_f.uv_left, pred_uv}, patch_res};
        }
      });
      for (const auto& s : slots) {
        if (!s.ok) continue;
        *out_res_sum += s.patch_res;
        ++(*out_res_cnt);
        out_tracked->push_back(s.pair);
      }
    };

    std::vector<TrackedPair> raw_tracked;
    run_temporal_klt(prev_left_pyr_, &raw_tracked, &photo_res_sum, &photo_res_cnt);

    // 1a. Exposure-ratio / brightness-jump compensated KLT second pass (zero overhead normally).
    if (config_.enable_exposure_comp_klt && !prev_features_.empty()) {
      bool run_comp = false;
      double gain_ratio = 1.0;
      if (prev_exposure_time_s_ > 0.0 && frame.exposure_time_s > 0.0) {
        const double ratio = frame.exposure_time_s / prev_exposure_time_s_;
        if (ratio >= 0.1 && ratio <= 10.0 &&
            std::abs(ratio - 1.0) > config_.exposure_comp_min_ratio_diff) {
          gain_ratio = ratio;
          run_comp = true;
        }
      } else if (prev_left_mean_ >= 8.0 && curr_left_mean >= 8.0) {
        const double raw_ratio = curr_left_mean / prev_left_mean_;
        const size_t drop_thresh = std::max<size_t>(45, (prev_features_.size() * 3) / 4);
        if ((raw_ratio < 0.80 || raw_ratio > 1.25) && raw_tracked.size() < drop_thresh) {
          gain_ratio = std::clamp(raw_ratio, 0.2, 5.0);
          run_comp = true;
        }
      }

      if (run_comp) {
        cv::Mat scaled_prev;
        prev_left_pyr_.front().convertTo(scaled_prev, CV_8UC1, gain_ratio, 0.0);
        std::vector<cv::Mat> scaled_prev_pyr;
        BuildPyramid(scaled_prev, &scaled_prev_pyr);
        std::vector<TrackedPair> comp_tracked;
        double comp_res_sum = 0.0;
        int comp_res_cnt = 0;
        run_temporal_klt(scaled_prev_pyr, &comp_tracked, &comp_res_sum, &comp_res_cnt);
        const double base_mean_res =
            (photo_res_cnt > 0) ? (photo_res_sum / static_cast<double>(photo_res_cnt)) : 1e9;
        const double comp_mean_res =
            (comp_res_cnt > 0) ? (comp_res_sum / static_cast<double>(comp_res_cnt)) : 1e9;
        if (comp_tracked.size() > raw_tracked.size() ||
            (comp_tracked.size() == raw_tracked.size() && comp_res_cnt > 0 &&
             comp_mean_res < base_mean_res - 1e-4)) {
          raw_tracked = std::move(comp_tracked);
          photo_res_sum = comp_res_sum;
          photo_res_cnt = comp_res_cnt;
          result.exposure_comp_used = true;
        }
      }
    }

    // 1a-host. Basalt-style Host-Frame SE(2) anchored inverse-compositional refinement & ZNCC
    // identity verification: locks each track directly to its birth-frame template so subpixel
    // errors stay O(1)-bounded instead of random-walking across frames.
    if (config_.enable_host_anchored_klt && !raw_tracked.empty() && !host_templates_.empty()) {
      const Vec3d rot_vec = use_rot_prior ? r_c_curr_prev.log() : Vec3d::Zero();
      const double eff_min_zncc =
          result.exposure_comp_used ? std::min(config_.host_anchor_min_zncc, 0.50)
                                    : config_.host_anchor_min_zncc;
      struct RejectedCand {
        TrackedPair pair;
        double zncc = -1.0;
        double photo_res = 0.0;
      };
      std::vector<TrackedPair> anchored;
      std::vector<RejectedCand> rejected;
      anchored.reserve(raw_tracked.size());
      double anchored_res_sum = 0.0;
      int anchored_res_cnt = 0;

      struct HostSlot {
        uint8_t status = 0;  // 0=pass-through(no tmpl), 1=accepted, 2=rejected
        Vec2d uv_left = Vec2d::Zero();
        double theta = 0.0;
        double zncc = -1.0;
        double photo_res = 0.0;
      };
      const size_t n_raw = raw_tracked.size();
      std::vector<HostSlot> host_slots(n_raw);
      cv::parallel_for_(cv::Range(0, static_cast<int>(n_raw)), [&](const cv::Range& range) {
        for (int idx = range.start; idx < range.end; ++idx) {
          const auto& tp = raw_tracked[static_cast<size_t>(idx)];
          const auto it = host_templates_.find(tp.feat.id);
          if (it == host_templates_.end() || !it->second.valid) {
            host_slots[static_cast<size_t>(idx)].status = 0;
            continue;
          }
          double pred_theta = it->second.last_theta;
          if (use_rot_prior) {
            Vec3d b_ray = Vec3d::UnitZ();
            if (cam_left_->Unproject(tp.prev_uv, &b_ray)) {
              pred_theta += rot_vec.dot(b_ray.normalized());
            } else {
              pred_theta += rot_vec.z();
            }
          }
          Vec2d refined_uv = tp.feat.uv_left;
          double refined_theta = pred_theta;
          double host_zncc = -1.0;
          double host_res = 0.0;
          if (AlignToHostTemplate(it->second, curr_left_pyr.front(), eff_min_zncc,
                                  config_.host_anchor_max_shift_px, &refined_uv, &refined_theta,
                                  &host_zncc, &host_res)) {
            host_slots[static_cast<size_t>(idx)] = {1, refined_uv, refined_theta, host_zncc,
                                                    host_res};
          } else {
            host_slots[static_cast<size_t>(idx)] = {2, tp.feat.uv_left, pred_theta, host_zncc,
                                                    host_res};
          }
        }
      });

      for (size_t idx = 0; idx < n_raw; ++idx) {
        auto& tp = raw_tracked[idx];
        const auto& hs = host_slots[idx];
        if (hs.status == 0) {
          anchored.push_back(tp);
        } else if (hs.status == 1) {
          tp.feat.uv_left = hs.uv_left;
          host_templates_[tp.feat.id].last_theta = hs.theta;
          anchored.push_back(tp);
          anchored_res_sum += hs.photo_res;
          ++anchored_res_cnt;
        } else {
          rejected.push_back({tp, hs.zncc, hs.photo_res});
          ++result.host_anchor_rejected;
        }
      }

      // Momentary global motion-blur / flash guard: if host anchoring wiped out almost all tracks
      // on a single blurred frame, preserve the top-ZNCC seeds with inflated observation sigma so
      // VIO continuity survives without corrupting host templates.
      if (anchored.size() < 15 && raw_tracked.size() >= 30 && !rejected.empty()) {
        std::ranges::sort(rejected, [](const RejectedCand& a, const RejectedCand& b) {
          return a.zncc > b.zncc;
        });
        const size_t target_keep = std::min<size_t>(20, raw_tracked.size());
        for (auto& rc : rejected) {
          if (anchored.size() >= target_keep || rc.zncc < 0.35) {
            break;
          }
          rc.pair.feat.obs_sigma_scale = std::max(rc.pair.feat.obs_sigma_scale, 1.5);
          anchored.push_back(rc.pair);
          --result.host_anchor_rejected;
        }
      }

      raw_tracked = std::move(anchored);
      if (anchored_res_cnt > 0) {
        photo_res_sum = anchored_res_sum;
        photo_res_cnt = anchored_res_cnt;
      }
    }

    // 1b. Geometric outlier rejection via RANSAC Fundamental matrix on undistorted normalized
    // rays (skips degenerate pure-rotation/stationary frames where gyro-derotated flow is tiny).
    if (raw_tracked.size() >= 10) {
      std::vector<cv::Point2f> pts_prev;
      std::vector<cv::Point2f> pts_curr;
      std::vector<size_t> valid_indices;
      std::vector<double> ang_flows;
      pts_prev.reserve(raw_tracked.size());
      pts_curr.reserve(raw_tracked.size());
      valid_indices.reserve(raw_tracked.size());
      ang_flows.reserve(raw_tracked.size());

      for (size_t i = 0; i < raw_tracked.size(); ++i) {
        Vec3d b0 = Vec3d::Zero();
        Vec3d b1 = Vec3d::Zero();
        if (!cam_left_->Unproject(raw_tracked[i].prev_uv, &b0) ||
            !cam_left_->Unproject(raw_tracked[i].feat.uv_left, &b1)) {
          continue;
        }
        const Vec3d b0_rot = use_rot_prior ? (r_c_curr_prev * b0) : b0;
        if (b0_rot.z() < 0.15 || b1.z() < 0.15) {
          continue;
        }
        const double cos_ang = std::clamp(b0_rot.dot(b1), -1.0, 1.0);
        ang_flows.push_back(std::acos(cos_ang));
        pts_prev.emplace_back(static_cast<float>(b0_rot.x() / b0_rot.z()),
                              static_cast<float>(b0_rot.y() / b0_rot.z()));
        pts_curr.emplace_back(static_cast<float>(b1.x() / b1.z()),
                              static_cast<float>(b1.y() / b1.z()));
        valid_indices.push_back(i);
      }

      std::vector<uint8_t> keep(raw_tracked.size(), 1);
      if (valid_indices.size() >= 10) {
        std::vector<double> sorted_flows = ang_flows;
        std::nth_element(
            sorted_flows.begin(),
            sorted_flows.begin() + static_cast<std::ptrdiff_t>(sorted_flows.size() / 2),
            sorted_flows.end());
        const double med_ang = sorted_flows[sorted_flows.size() / 2];

        if (med_ang > 0.008) {
          // Translational motion: epipolar RANSAC on normalized bearing plane.
          cv::Mat mask;
          const cv::Mat fmat =
              cv::findFundamentalMat(pts_prev, pts_curr, cv::FM_RANSAC, 0.015, 0.99, mask);
          if (!fmat.empty() && mask.rows == static_cast<int>(valid_indices.size())) {
            int inliers = 0;
            for (int r = 0; r < mask.rows; ++r) {
              if (mask.at<uint8_t>(r) != 0) {
                ++inliers;
              }
            }
            if (inliers >= 6) {
              for (size_t k = 0; k < valid_indices.size(); ++k) {
                if (mask.at<uint8_t>(static_cast<int>(k)) == 0) {
                  keep[valid_indices[k]] = 0;
                }
              }
            }
          }
        } else if (use_rot_prior) {
          // Near-pure rotation / stationary: reject tracks contradicting gyro rotation
          // (e.g., chasing LED strips or moving foreground objects while camera is stationary).
          const double max_ang = std::max(0.015, 4.0 * med_ang);
          for (size_t k = 0; k < valid_indices.size(); ++k) {
            if (ang_flows[k] > max_ang) {
              keep[valid_indices[k]] = 0;
            }
          }
        }
      }

      std::vector<double> kept_px_flows;
      kept_px_flows.reserve(raw_tracked.size());
      result.features.reserve(raw_tracked.size());
      for (size_t i = 0; i < raw_tracked.size(); ++i) {
        if (keep[i] != 0) {
          result.features.push_back(raw_tracked[i].feat);
          kept_px_flows.push_back((raw_tracked[i].feat.uv_left - raw_tracked[i].pred_uv).norm());
        }
      }
      if (kept_px_flows.size() >= 10) {
        std::nth_element(
            kept_px_flows.begin(),
            kept_px_flows.begin() + static_cast<std::ptrdiff_t>(kept_px_flows.size() / 2),
            kept_px_flows.end());
        result.median_flow_px = kept_px_flows[kept_px_flows.size() / 2];
      }
    } else {
      result.features.reserve(raw_tracked.size());
      for (const auto& tp : raw_tracked) {
        result.features.push_back(tp.feat);
      }
    }
    result.num_temporal_candidates = static_cast<int>(raw_tracked.size());
    result.num_temporal_inliers = static_cast<int>(result.features.size());
  }

  // 1c. F10: Quality-triggered & periodic HF-Net hybrid recovery + keypoint replenishment.
  result.mean_photo_residual =
      (photo_res_cnt > 0) ? (photo_res_sum / static_cast<double>(photo_res_cnt)) : 0.0;
  size_t continuous_tracks = result.features.size();
  std::optional<LoopKeyframeFeatures> extracted;
  const bool hybrid_enabled =
      (config_.enable_hybrid_frontend || config_.mode == FrontendMode::kHybrid) && hybrid_matcher_;
  const bool is_periodic_mode = (config_.mode == FrontendMode::kHybrid);
  const bool periodic_due = is_periodic_mode && config_.hybrid_redetect_interval > 0 &&
                            (frame_counter_ % static_cast<uint64_t>(config_.hybrid_redetect_interval) == 0);

  std::string trigger_reason;
  bool need_sync_recovery = false;
  if (hybrid_enabled && !prev_left_pyr_.empty()) {
    const int surviving = static_cast<int>(result.features.size());
    double avg_len = 0.0;
    for (const auto& f : result.features) {
      avg_len += static_cast<double>(f.age);
    }
    if (surviving > 0) {
      avg_len /= static_cast<double>(surviving);
    }
    const double survival_rate =
        prev_features_.empty()
            ? 1.0
            : (static_cast<double>(surviving) / static_cast<double>(prev_features_.size()));
    const double dt_step =
        (prev_timestamp_ns_ > 0 && frame.timestamp_ns > prev_timestamp_ns_)
            ? NsToSec(frame.timestamp_ns - prev_timestamp_ns_)
            : 0.05;
    const double gyro_rate =
        (dt_step > 1e-4) ? (r_c_curr_prev.log().norm() / dt_step) : 0.0;

    auto append_reason = [&](const char* r) {
      if (!trigger_reason.empty()) {
        trigger_reason += "+";
      }
      trigger_reason += r;
    };
    if (surviving < config_.hybrid_low_track_threshold) {
      append_reason("low_cnt");
      need_sync_recovery = true;
    }
    if (frame_counter_ > 10 && avg_len < config_.hybrid_min_avg_track_len) {
      append_reason("low_len");
    }
    if (prev_features_.size() >= 25 && survival_rate < config_.hybrid_min_survival_rate) {
      append_reason("low_surv");
      if (survival_rate < 0.45) {
        need_sync_recovery = true;
      }
    }
    if (photo_res_cnt > 0 && result.mean_photo_residual > config_.hybrid_max_photo_residual) {
      append_reason("high_photo");
      need_sync_recovery = true;
    }
    if (gyro_rate > config_.hybrid_max_gyro_radps && (survival_rate < 0.85 || surviving < 70)) {
      append_reason("high_gyro");
    }
    if (periodic_due) {
      append_reason("periodic");
    }
  } else if (hybrid_enabled && periodic_due && prev_left_pyr_.empty()) {
    trigger_reason = "init_periodic";
  }

  const LoopKeyframeFeatures* hybrid_curr_ptr = curr_local_feats;
  const bool periodic_only =
      (trigger_reason == "periodic" || trigger_reason == "init_periodic");
  const bool defer_to_async =
      !need_sync_recovery && hybrid_curr_ptr == nullptr && neural_backend_ &&
      async_worker_.joinable();

  // Priority 1 & 3: Consume any newly completed async HF-Net inference and KLT-align its keypoints
  // from inference timestamp to current frame across cached pyramids (or discard if stale/fast spin).
  std::optional<LoopKeyframeFeatures> aligned_async;
  if (hybrid_enabled && async_worker_.joinable()) {
    std::optional<LoopKeyframeFeatures> raw_async;
    TimestampNs raw_async_ts = 0;
    {
      std::lock_guard<std::mutex> lock(async_mutex_);
      if (completed_async_feats_.has_value() && completed_async_ts_ > last_consumed_async_ts_) {
        raw_async = completed_async_feats_;
        raw_async_ts = completed_async_ts_;
      }
    }
    if (raw_async.has_value()) {
      last_consumed_async_ts_ = raw_async_ts;
      LoopKeyframeFeatures aligned_val;
      bool dropped_stale = false;
      if (AlignAsyncFeaturesToCurrent(*raw_async, raw_async_ts, curr_left_pyr, r_c_curr_prev,
                                      frame.timestamp_ns, &aligned_val, &dropped_stale)) {
        aligned_async = std::move(aligned_val);
        result.async_aligned_count = 1;
      } else if (dropped_stale) {
        result.async_dropped_stale_count = 1;
      }
      // Also populate prev_local_feats_ if the async result happened to match prev_timestamp_ns_.
      if (!prev_local_feats_.has_value() && raw_async_ts == prev_timestamp_ns_) {
        prev_local_feats_ = std::move(*raw_async);
      }
    }
  }

  if (hybrid_enabled && !trigger_reason.empty()) {
    result.hybrid_triggered = true;
    result.hybrid_trigger_reason = trigger_reason;

    if (defer_to_async) {
      // Priority 3: Healthy / non-critical hybrid trigger -> non-blocking async inference (0 ms
      // stall on VIO thread); keeps HF-Net cache warm for keyframes and sudden dropouts.
      SubmitAsyncInference(frame.left_gray, frame.timestamp_ns);
    } else if (hybrid_curr_ptr == nullptr && neural_backend_) {
      if (need_sync_recovery) {
        result.sync_emergency_triggered = true;
      }
      const auto ti0 = std::chrono::steady_clock::now();
      extracted = ExtractNeural(frame.left_gray, frame.timestamp_ns);
      const auto ti1 = std::chrono::steady_clock::now();
      result.inference_time_ms += std::chrono::duration<double, std::milli>(ti1 - ti0).count();
      hybrid_curr_ptr = &*extracted;
    } else if (hybrid_curr_ptr == nullptr && local_extractor_) {
      extracted = local_extractor_->Extract(0, frame.timestamp_ns, frame.left_gray);
      hybrid_curr_ptr = &*extracted;
    }
  }

  // If no synchronous extraction ran on this frame but a KLT-aligned async HF-Net result arrived,
  // use the aligned result for track recovery and repeatable keypoint replenishment (0 ms ONNX stall).
  if (hybrid_curr_ptr == nullptr && aligned_async.has_value()) {
    hybrid_curr_ptr = &*aligned_async;
  }

  const bool allow_recovery =
      hybrid_enabled && !prev_left_pyr_.empty() && hybrid_curr_ptr != nullptr &&
      !hybrid_curr_ptr->keypoints_px.empty() &&
      ((!trigger_reason.empty() && !periodic_only) ||
       (aligned_async.has_value() &&
        static_cast<int>(result.features.size()) < static_cast<int>(prev_features_.size()) - 5));
  if (allow_recovery) {
    LoopKeyframeFeatures prev_desc;
    const LoopKeyframeFeatures* prev_ptr = nullptr;
    if (prev_local_feats_.has_value()) {
      prev_ptr = &(*prev_local_feats_);
    } else if (need_sync_recovery && neural_backend_) {
      const auto ti0 = std::chrono::steady_clock::now();
      prev_desc = ExtractNeural(prev_left_pyr_.front(), prev_timestamp_ns_);
      const auto ti1 = std::chrono::steady_clock::now();
      result.inference_time_ms += std::chrono::duration<double, std::milli>(ti1 - ti0).count();
      prev_ptr = &prev_desc;
    } else if (!neural_backend_ && local_extractor_) {
      prev_desc = local_extractor_->Extract(0, 0, prev_left_pyr_[0]);
      prev_ptr = &prev_desc;
    }

    if (prev_ptr != nullptr && !prev_ptr->keypoints_px.empty()) {
      const size_t before_rec = result.features.size();
      const bool klt_collapsed = (before_rec < 20);
      std::function<bool(const Vec2d&, Vec2d*)> refine;
      if (neural_backend_) {
        refine = [&](const Vec2d& previous, Vec2d* current) {
          const Vec2d raw = *current;
          Vec2d cand = raw;
          Vec2d back = previous;
          const bool ok =
              TrackPatchLevel(prev_left_pyr_.front(), frame.left_gray, previous, &cand) &&
              TrackPatchLevel(frame.left_gray, prev_left_pyr_.front(), cand, &back) &&
              (back - previous).norm() <= config_.fb_threshold_px &&
              PatchZncc5x5(prev_left_pyr_.front(), frame.left_gray, previous, cand) >= 0.65;
          if (ok) {
            if ((cand - raw).norm() > 3.5) {
              return false;
            }
            *current = cand;
            return true;
          }
          // Priority 1 fix: Do NOT continue old subpixel IDs with coarse unrefined raw_uv
          // unless KLT genuinely collapsed (e.g. polarity inversion) AND match agrees tightly
          // with gyro prediction.
          if (!klt_collapsed) {
            return false;
          }
          if (use_rot_prior) {
            Vec3d b_prev;
            Vec2d uv_pred;
            if (cam_left_->Unproject(previous, &b_prev) &&
                cam_left_->Project(r_c_curr_prev * b_prev, &uv_pred) &&
                (raw - uv_pred).norm() > 10.0) {
              return false;
            }
          }
          return true;
        };
      }
      result.num_recovered_tracks = hybrid_matcher_->RecoverLostTracks(
          *prev_ptr, *hybrid_curr_ptr, prev_features_, r_c_curr_prev,
          static_cast<double>(config_.min_feature_dist_px), config_.max_features,
          &result.features, refine);
      // Mark unrefined recovered tracks with downweighted observation noise & count fallbacks.
      for (size_t idx = before_rec; idx < result.features.size(); ++idx) {
        auto& rf = result.features[idx];
        bool matched_raw = false;
        for (const auto& kp : hybrid_curr_ptr->keypoints_px) {
          if ((rf.uv_left - kp).squaredNorm() < 1e-6) {
            matched_raw = true;
            break;
          }
        }
        if (matched_raw && neural_backend_) {
          rf.obs_sigma_scale = std::max(1.0, config_.hfnet_unrefined_sigma_scale);
          ++result.unrefined_fallback_count;
        }
      }
    }
  }

  // 2. Replenish unoccupied grid cells: on healthy frames let Shi-Tomasi pick crisp subpixel
  // corners (avoiding 2.35 px coarse HF-Net grid seeding & async arrival-timing variance). Only
  // seed new corners from HF-Net keypoints when KLT is genuinely starved or in sync recovery.
  const bool klt_starved =
      need_sync_recovery ||
      static_cast<int>(result.features.size()) < (config_.hybrid_low_track_threshold * 3) / 2;
  if (hybrid_enabled && hybrid_curr_ptr != nullptr && !hybrid_curr_ptr->keypoints_px.empty() &&
      klt_starved && static_cast<int>(result.features.size()) < config_.max_features) {
    const double min_dist_sq =
        static_cast<double>(config_.min_feature_dist_px * config_.min_feature_dist_px);
    const int gcols = std::max(1, config_.grid_cols);
    const int grows = std::max(1, config_.grid_rows);
    const int total_cells = gcols * grows;
    const double cell_w = static_cast<double>(frame.left_gray.cols) / static_cast<double>(gcols);
    const double cell_h = static_cast<double>(frame.left_gray.rows) / static_cast<double>(grows);
    const int max_per_cell = std::max(1, (config_.max_features + total_cells - 1) / total_cells);
    std::vector<int> cell_counts(static_cast<size_t>(total_cells), 0);
    for (const auto& f : result.features) {
      const int gc = std::clamp(static_cast<int>(f.uv_left.x() / cell_w), 0, gcols - 1);
      const int gr = std::clamp(static_cast<int>(f.uv_left.y() / cell_h), 0, grows - 1);
      ++cell_counts[static_cast<size_t>(gr * gcols + gc)];
    }
    for (size_t i = 0; i < hybrid_curr_ptr->keypoints_px.size(); ++i) {
      if (static_cast<int>(result.features.size()) >= config_.max_features) {
        break;
      }
      const Vec2d& pt = hybrid_curr_ptr->keypoints_px[i];
      if (!cam_left_->InBounds(pt, 8.0)) {
        continue;
      }
      const int gc = std::clamp(static_cast<int>(pt.x() / cell_w), 0, gcols - 1);
      const int gr = std::clamp(static_cast<int>(pt.y() / cell_h), 0, grows - 1);
      const size_t cid = static_cast<size_t>(gr * gcols + gc);
      if (cell_counts[cid] >= max_per_cell) {
        continue;
      }
      bool too_close = false;
      for (const auto& f : result.features) {
        if ((f.uv_left - pt).squaredNorm() < min_dist_sq) {
          too_close = true;
          break;
        }
      }
      if (too_close) {
        continue;
      }
      TrackedFeature feat;
      feat.id = next_feature_id_++;
      feat.uv_left = pt;
      feat.age = 1;
      feat.quality_score =
          (i < hybrid_curr_ptr->scores.size()) ? static_cast<double>(hybrid_curr_ptr->scores[i])
                                               : 1.0;
      result.features.push_back(feat);
      ++cell_counts[cid];
      ++result.num_new_features;
    }
  }
  int shi_added = 0;
  DetectNewFeatures(frame.left_gray, &result.features, &shi_added);
  result.num_new_features += shi_added;

  // 3. Stereo left -> right matching for all current features.
  MatchStereo(curr_left_pyr, curr_right_pyr, &result.features, &result.num_stereo_matches, &result);

  // Recover close-range stereo matches missed by the 2.5 m nominal KLT seed whenever active
  // stereo support drops below 28 (e.g. near-field desktop scenes with 30-60 px disparity).
  // Once recovered, continuous tracks reuse their previous-frame disparity inside MatchStereo().
  if (config_.enable_hybrid_frontend &&
      result.num_stereo_matches < std::max(min_startup_stereo_, 28)) {
    RecoverStereoDepth(curr_left_pyr, curr_right_pyr, &result);
  }

  // 3b. Stereo temporal cycle consistency check: compare L_{t-1}->L_t->R_t against independent
  // R_{t-1}->R_t tracking to reject repetitive-texture stereo disparity jumps.
  if (config_.stereo_cycle_max_px > 0.0 && !prev_right_pyr_.empty() && !prev_features_.empty() &&
      continuous_tracks > 0) {
    std::unordered_map<FeatureId, Vec2d> prev_right_map;
    prev_right_map.reserve(prev_features_.size());
    for (const auto& pf : prev_features_) {
      if (pf.has_right) {
        prev_right_map.emplace(pf.id, pf.uv_right);
      }
    }
    if (!prev_right_map.empty()) {
      const SO3d r_c1_curr_prev =
          use_rot_prior ? (t_c1_c0_.so3() * r_c_curr_prev * t_c1_c0_.so3().inverse()) : SO3d();
      const cv::Size right_size = curr_right_pyr.front().size();
      const double right_fb_limit = config_.fb_threshold_px * 1.5;
      const size_t check_count = std::min(continuous_tracks, result.features.size());
      std::vector<uint8_t> cycle_reject(check_count, 0);
      cv::parallel_for_(cv::Range(0, static_cast<int>(check_count)), [&](const cv::Range& range) {
        for (int idx = range.start; idx < range.end; ++idx) {
          const auto& feat = result.features[static_cast<size_t>(idx)];
          if (!feat.has_right) {
            continue;
          }
          const auto it = prev_right_map.find(feat.id);
          if (it == prev_right_map.end()) {
            continue;
          }
          const Vec2d prev_r_raw = it->second;
          Vec2d pred_r_raw = prev_r_raw;
          if (use_rot_prior) {
            Vec3d b_r;
            Vec2d uv_r_pred;
            if (cam_right_->Unproject(prev_r_raw, &b_r) &&
                cam_right_->Project(r_c1_curr_prev * b_r, &uv_r_pred) &&
                cam_right_->InBounds(uv_r_pred, 6.0)) {
              pred_r_raw = uv_r_pred;
            }
          }
          const Vec2d prev_r_patch = RightPatchPixel(prev_r_raw, right_size);
          Vec2d tracked_r_patch = RightPatchPixel(pred_r_raw, right_size);
          if (!TrackPatch(prev_right_pyr_, curr_right_pyr, prev_r_patch, &tracked_r_patch)) {
            continue;
          }
          const Vec2d tracked_r_raw = RightPatchPixel(tracked_r_patch, right_size);
          if ((tracked_r_raw - feat.uv_right).norm() <= config_.stereo_cycle_max_px) {
            continue;
          }
          Vec2d back_r_patch = prev_r_patch;
          if (TrackPatch(curr_right_pyr, prev_right_pyr_, tracked_r_patch, &back_r_patch) &&
              (back_r_patch - prev_r_patch).norm() <= right_fb_limit) {
            cycle_reject[static_cast<size_t>(idx)] = 1;
          }
        }
      });
      for (size_t i = 0; i < check_count; ++i) {
        if (cycle_reject[i]) {
          result.features[i].has_right = false;
          if (result.num_stereo_matches > 0) {
            --result.num_stereo_matches;
          }
          ++result.stereo_reject_cycle;
        }
      }
    }
  }
  has_nominal_stereo_seed_ =
      has_nominal_stereo_seed_ || (result.num_stereo_matches >= min_startup_stereo_);

  if (result.num_stereo_matches > 0) {
    double epi_sum = 0.0;
    double disp_sum = 0.0;
    int epi_cnt = 0;
    for (const auto& f : result.features) {
      if (f.has_right) {
        epi_sum += EpipolarErrorPx(f.uv_left, f.uv_right);
        disp_sum += (f.uv_left.x() - f.uv_right.x());
        ++epi_cnt;
      }
    }
    if (epi_cnt > 0) {
      result.mean_stereo_epipolar_err_px = epi_sum / static_cast<double>(epi_cnt);
      result.mean_stereo_disparity_px = disp_sum / static_cast<double>(epi_cnt);
    }
  }

  if (!prev_features_.empty() && frame.timestamp_ns > prev_timestamp_ns_) {
    if (!endpoint_gyro_delta_c0)
      result.velocity_reference_ns = prev_timestamp_ns_;
    const auto angular_flow = [](const CameraModel& camera, const Vec2d& pixel,
                                 const Vec3d& delta_omega) -> Vec2d {
      Vec3d ray;
      Vec2d projected;
      Eigen::Matrix<double, 2, 3> jac;
      if (!camera.Unproject(pixel, &ray) || !camera.Project(ray, &projected, &jac))
        return Vec2d::Zero();
      return jac * ray.cross(delta_omega);
    };
    const double dt = NsToSec(frame.timestamp_ns - prev_timestamp_ns_);
    std::unordered_map<FeatureId, const TrackedFeature*> previous;
    for (const auto& feature : prev_features_)
      previous.emplace(feature.id, &feature);
    for (size_t i = 0; i < result.features.size(); ++i) {
      auto& feature = result.features[i];
      feature.has_left_velocity = feature.has_right_velocity = false;
      feature.velocity_left.setZero();
      feature.velocity_right.setZero();
      if (i >= continuous_tracks)
        continue;
      auto found = previous.find(feature.id);
      if (found == previous.end())
        continue;
      // F6: Compute zero-lag endpoint pixel velocity (backend gates td participation to
      // age >= 3 and applies centered finite differences in CompleteObservationVelocities).
      feature.has_left_velocity = true;
      feature.velocity_left = (feature.uv_left - found->second->uv_left) / dt;
      if (endpoint_gyro_delta_c0)
        feature.velocity_left += angular_flow(*cam_left_, feature.uv_left, *endpoint_gyro_delta_c0);
      if (feature.has_right && found->second->has_right) {
        feature.has_right_velocity = true;
        feature.velocity_right = (feature.uv_right - found->second->uv_right) / dt;
        if (endpoint_gyro_delta_c0)
          feature.velocity_right +=
              angular_flow(*cam_right_, feature.uv_right, t_c1_c0_.so3() * *endpoint_gyro_delta_c0);
      }
    }
  }
  // Right pixels come from a stereo search conditioned on the left KLT
  // track. Their velocity must stay on the moving epipolar line. Preserve
  // the independently measured component along that line (disparity rate).
  if (endpoint_gyro_delta_c0) {
    for (auto& feature : result.features) {
      if (!feature.has_right_velocity || !feature.has_left_velocity)
        continue;
      Vec3d bl, br;
      Vec2d pixel;
      Eigen::Matrix<double, 2, 3> jl, jr;
      if (!cam_left_->Unproject(feature.uv_left, &bl) ||
          !cam_right_->Unproject(feature.uv_right, &br) || !cam_left_->Project(bl, &pixel, &jl) ||
          !cam_right_->Project(br, &pixel, &jr))
        continue;
      const Vec2d gl = (jl * jl.transpose()).ldlt().solve(jl * (essential_c1_c0_.transpose() * br));
      const Vec2d gr = (jr * jr.transpose()).ldlt().solve(jr * (essential_c1_c0_ * bl));
      const double normal_sq = gr.squaredNorm();
      if (normal_sq > 0.0 && gl.allFinite() && gr.allFinite()) {
        const double normal_rate = gl.dot(feature.velocity_left) + gr.dot(feature.velocity_right);
        feature.velocity_right -= gr * (normal_rate / normal_sq);
      }
    }
  }
  if (async_worker_.joinable()) {
    RecentFrameEntry entry;
    entry.timestamp_ns = frame.timestamp_ns;
    entry.left_pyr = curr_left_pyr;  // cv::Mat ref-counted shallow copy (zero pixel copy)
    entry.r_c_curr_prev = r_c_curr_prev;
    recent_frames_.push_back(std::move(entry));
    while (recent_frames_.size() > 6) {
      recent_frames_.pop_front();
    }
  }
  if (config_.enable_host_anchored_klt) {
    std::unordered_map<FeatureId, HostPatchTemplate> next_templates;
    next_templates.reserve(result.features.size());
    const cv::Mat& curr_l0 = curr_left_pyr.front();
    for (const auto& feat : result.features) {
      const auto it = host_templates_.find(feat.id);
      if (it != host_templates_.end() && it->second.valid) {
        next_templates.emplace(feat.id, it->second);
      } else {
        HostPatchTemplate tmpl;
        if (BuildHostTemplate(curr_l0, feat.uv_left, &tmpl)) {
          next_templates.emplace(feat.id, tmpl);
        }
      }
    }
    host_templates_ = std::move(next_templates);
  }
  prev_left_pyr_ = std::move(curr_left_pyr);
  prev_right_pyr_ = std::move(curr_right_pyr);
  prev_timestamp_ns_ = frame.timestamp_ns;
  prev_exposure_time_s_ = frame.exposure_time_s;
  prev_left_mean_ = curr_left_mean;
  if (curr_local_feats != nullptr) {
    prev_local_feats_ = *curr_local_feats;
  } else if (extracted.has_value()) {
    prev_local_feats_ = std::move(extracted);
  } else if (aligned_async.has_value()) {
    prev_local_feats_ = std::move(aligned_async);
  } else {
    prev_local_feats_.reset();
  }
  prev_features_ = result.features;
  ++frame_counter_;

  const auto t1 = std::chrono::steady_clock::now();
  result.tracking_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return result;
}

}  // namespace r680_vio
