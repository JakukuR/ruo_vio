#include "r680_vio/frontend/edge_aligner.hpp"

#include <Eigen/Cholesky>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace r680_vio {
namespace {

inline bool SampleFloatBilinear(const cv::Mat& img, double x, double y, double* val) {
  const int ix = static_cast<int>(std::floor(x));
  const int iy = static_cast<int>(std::floor(y));
  if (ix < 0 || iy < 0 || ix >= img.cols - 1 || iy >= img.rows - 1) {
    return false;
  }
  const double fx = x - static_cast<double>(ix);
  const double fy = y - static_cast<double>(iy);
  const float* r0 = img.ptr<float>(iy);
  const float* r1 = img.ptr<float>(iy + 1);
  *val = (1.0 - fx) * (1.0 - fy) * static_cast<double>(r0[ix]) +
         fx * (1.0 - fy) * static_cast<double>(r0[ix + 1]) +
         (1.0 - fx) * fy * static_cast<double>(r1[ix]) + fx * fy * static_cast<double>(r1[ix + 1]);
  return true;
}

}  // namespace

DirectEdgeAligner::DirectEdgeAligner(const EdgeAlignerConfig& config,
                                     const CameraIntrinsics& camera_intrinsics)
    : config_(config), base_intrinsics_(camera_intrinsics) {}

CameraIntrinsics DirectEdgeAligner::ScaleIntrinsics(const CameraIntrinsics& base, int level) {
  CameraIntrinsics scaled = base;
  const double factor = 1.0 / static_cast<double>(1 << level);
  scaled.width = std::max(1, base.width >> level);
  scaled.height = std::max(1, base.height >> level);
  scaled.fx = base.fx * factor;
  scaled.fy = base.fy * factor;
  scaled.cx = (base.cx + 0.5) * factor - 0.5;
  scaled.cy = (base.cy + 0.5) * factor - 0.5;
  return scaled;
}

cv::Mat DirectEdgeAligner::ExtractEdges(const cv::Mat& gray_image) const {
  // Reject pure high-ISO sensor grain (e.g., pitch-black tunnel frames) via scale-invariant
  // macro-structural coherence std(4x-downscaled) / std(full). Real dim scenes (e.g. 0.25x
  // nighttime room) preserve >0.90 coherence, whereas amplified sensor grain drops below 0.83.
  if (gray_image.cols >= 160 && gray_image.rows >= 100) {
    cv::Scalar m0, s0;
    cv::meanStdDev(gray_image, m0, s0);
    if (s0[0] < 3.0) {
      return cv::Mat::zeros(gray_image.size(), CV_8UC1);
    }
    cv::Mat down4;
    cv::resize(gray_image, down4, cv::Size(gray_image.cols / 4, gray_image.rows / 4), 0.0, 0.0,
               cv::INTER_AREA);
    cv::Scalar m4, s4;
    cv::meanStdDev(down4, m4, s4);
    if (s4[0] / s0[0] < 0.83) {
      return cv::Mat::zeros(gray_image.size(), CV_8UC1);
    }
  }

  cv::Mat smooth;
  cv::GaussianBlur(gray_image, smooth, cv::Size(3, 3), 0.8);

  double low = config_.canny_low;
  double high = config_.canny_high;

  if (config_.adaptive_edge_threshold) {
    // Compute Sobel gradient magnitude histogram to adapt thresholds automatically
    // when room lights switch on/off (preserves structural edges even in dim frames).
    cv::Mat gx;
    cv::Mat gy;
    cv::Sobel(smooth, gx, CV_16S, 1, 0, 3);
    cv::Sobel(smooth, gy, CV_16S, 0, 1, 3);

    std::vector<int> mags;
    mags.reserve(static_cast<size_t>((smooth.rows / 2) * (smooth.cols / 2)));
    for (int y = 1; y < smooth.rows - 1; y += 2) {
      const int16_t* rx = gx.ptr<int16_t>(y);
      const int16_t* ry = gy.ptr<int16_t>(y);
      for (int x = 1; x < smooth.cols - 1; x += 2) {
        const int mag = std::abs(static_cast<int>(rx[x])) + std::abs(static_cast<int>(ry[x]));
        if (mag > 4) {
          mags.push_back(mag);
        }
      }
    }

    if (mags.size() >= 32) {
      const size_t q_idx = std::min(
          mags.size() - 1,
          static_cast<size_t>(config_.adaptive_grad_quantile * static_cast<double>(mags.size())));
      std::nth_element(mags.begin(), mags.begin() + static_cast<std::ptrdiff_t>(q_idx), mags.end());
      const double q_mag = static_cast<double>(mags[q_idx]);
      high = std::clamp(q_mag * 0.75, 16.0, 200.0);
      low = std::max(8.0, 0.45 * high);
    }
  }

  cv::Mat edges;
  cv::Canny(smooth, edges, low, high, 3, true);
  // Guard against noise-floor blowout where Canny fills >24% of pixels with random edges.
  const double edge_ratio =
      static_cast<double>(cv::countNonZero(edges)) / static_cast<double>(edges.total());
  if (edge_ratio > 0.24) {
    edges.setTo(0);
  }
  return edges;
}

std::vector<Vec3d> DirectEdgeAligner::ExtractStereoEdgePoints(
    const cv::Mat& left_gray, const cv::Mat& right_gray, const CameraModel& cam_left,
    const CameraModel& cam_right, const SE3d& t_c1_c0, int max_points,
    std::span<const Vec2d> exclude_points) const {
  std::vector<Vec3d> points_3d;
  if (left_gray.empty() || right_gray.empty() || left_gray.type() != CV_8UC1 ||
      right_gray.type() != CV_8UC1) [[unlikely]] {
    return points_3d;
  }

  cv::Mat left_edges = ExtractEdges(left_gray);
  const cv::Mat right_edges = ExtractEdges(right_gray);

  // F8: Exclude edge pixels within radius r around tracked point features to prevent
  // double-counting visual information already used by point reprojection factors.
  if (!exclude_points.empty() && config_.point_exclude_radius_px > 0) {
    cv::Mat masked = left_edges.clone();
    const int r = config_.point_exclude_radius_px;
    for (const auto& pt : exclude_points) {
      cv::circle(masked, cv::Point(static_cast<int>(std::lround(pt.x())),
                                   static_cast<int>(std::lround(pt.y()))),
                 r, cv::Scalar(0), cv::FILLED);
    }
    // Keep masked edge map as long as sufficient independent edge structure remains.
    if (cv::countNonZero(masked) >= max_points) {
      left_edges = std::move(masked);
    }
  }

  // Distance transform on right edges lets us skip non-edge epipolar samples instantly.
  cv::Mat right_inv;
  cv::bitwise_not(right_edges, right_inv);
  cv::Mat right_dt;
  cv::distanceTransform(right_inv, right_dt, cv::DIST_L2, cv::DIST_MASK_3);

  // Collect spatially stratified edge pixels from left_edges.
  constexpr int kBorder = 8;
  constexpr int kCell = 16;
  const int cols = left_gray.cols;
  const int rows = left_gray.rows;
  std::vector<Vec2d> edge_uvs;
  edge_uvs.reserve(static_cast<size_t>(max_points * 2));

  for (int y = kBorder; y < rows - kBorder; y += 3) {
    const uint8_t* erow = left_edges.ptr<uint8_t>(y);
    for (int x = kBorder; x < cols - kBorder; x += 3) {
      if (erow[x] != 0) {
        edge_uvs.emplace_back(static_cast<double>(x), static_cast<double>(y));
      }
    }
  }
  if (edge_uvs.empty()) {
    return points_3d;
  }

  // Uniformly thin candidates if there are many edge pixels (keeps A55 runtime bounded).
  const size_t step = std::max<size_t>(1, edge_uvs.size() / static_cast<size_t>(max_points * 2));
  points_3d.reserve(static_cast<size_t>(max_points));

  // Helper: subpixel bilinear 5x5 zero-mean normalized cross-correlation (ZNCC).
  const int right_patch_sign = t_c1_c0.rotationMatrix().topLeftCorner<2, 2>().trace() < 0.0 ? -1 : 1;
  auto patch_zncc = [&](int lx, int ly, double rx, double ry) -> double {
    const int irx = static_cast<int>(std::floor(rx));
    const int iry = static_cast<int>(std::floor(ry));
    if (irx < 2 || iry < 2 || irx >= right_gray.cols - 3 || iry >= right_gray.rows - 3) {
      return -1.0;
    }
    const double fx = rx - static_cast<double>(irx);
    const double fy = ry - static_cast<double>(iry);
    const double w00 = (1.0 - fx) * (1.0 - fy);
    const double w10 = fx * (1.0 - fy);
    const double w01 = (1.0 - fx) * fy;
    const double w11 = fx * fy;
    double sum_l = 0.0;
    double sum_r = 0.0;
    double lvals[25];
    double rvals[25];
    int k = 0;
    for (int dy = -2; dy <= 2; ++dy) {
      const uint8_t* rl = left_gray.ptr<uint8_t>(ly + dy);
      const uint8_t* rr0 = right_gray.ptr<uint8_t>(iry + right_patch_sign * dy);
      const uint8_t* rr1 = right_gray.ptr<uint8_t>(iry + right_patch_sign * dy + 1);
      for (int dx = -2; dx <= 2; ++dx) {
        lvals[k] = static_cast<double>(rl[lx + dx]);
        const int rx_i = irx + right_patch_sign * dx;
        rvals[k] = w00 * rr0[rx_i] + w10 * rr0[rx_i + 1] + w01 * rr1[rx_i] + w11 * rr1[rx_i + 1];
        sum_l += lvals[k];
        sum_r += rvals[k];
        ++k;
      }
    }
    const double mean_l = sum_l / 25.0;
    const double mean_r = sum_r / 25.0;
    double num = 0.0;
    double den_l = 0.0;
    double den_r = 0.0;
    for (int i = 0; i < 25; ++i) {
      const double dl = lvals[i] - mean_l;
      const double dr = rvals[i] - mean_r;
      num += dl * dr;
      den_l += dl * dl;
      den_r += dr * dr;
    }
    if (den_l < 25.0 || den_r < 25.0) {
      return -1.0;
    }
    return num / std::sqrt(den_l * den_r);
  };

  // Sweep inverse depth in [1/12.0, 1/0.35] along the true (possibly fisheye) epipolar curve.
  constexpr int kDepthSteps = 64;
  constexpr double kInvDMin = 1.0 / 12.0;
  constexpr double kInvDMax = 1.0 / 0.35;
  constexpr double kInvDStep = (kInvDMax - kInvDMin) / static_cast<double>(kDepthSteps - 1);

  std::vector<int> cell_counts(static_cast<size_t>(((rows / kCell) + 1) * ((cols / kCell) + 1)), 0);
  const int grid_w = (cols / kCell) + 1;

  for (size_t idx = 0; idx < edge_uvs.size() && static_cast<int>(points_3d.size()) < max_points;
       idx += step) {
    const Vec2d& uv_l = edge_uvs[idx];
    const int lx = static_cast<int>(uv_l.x());
    const int ly = static_cast<int>(uv_l.y());
    const int cell_id = (ly / kCell) * grid_w + (lx / kCell);
    if (cell_counts[static_cast<size_t>(cell_id)] >= 2) {
      continue;
    }

    Vec3d bearing_l;
    if (!cam_left.Unproject(uv_l, &bearing_l)) {
      continue;
    }

    double best_zncc = 0.72;
    double second_zncc = -1.0;
    int best_step = -1;
    double scores[kDepthSteps];

    for (int s = 0; s < kDepthSteps; ++s) {
      scores[s] = -1.0;
      const double inv_d = kInvDMin + static_cast<double>(s) * kInvDStep;
      const Vec3d p_c0 = bearing_l / inv_d;
      const Vec3d p_c1 = t_c1_c0 * p_c0;
      Vec2d uv_r;
      if (!cam_right.Project(p_c1, &uv_r) || !cam_right.InBounds(uv_r, 3.0)) {
        continue;
      }
      double dt_r = 10.0;
      if (!SampleFloatBilinear(right_dt, uv_r.x(), uv_r.y(), &dt_r) || dt_r > 1.8) {
        continue;
      }
      const double z = patch_zncc(lx, ly, uv_r.x(), uv_r.y());
      scores[s] = z;
      if (z > best_zncc) {
        if (best_step >= 0 && std::abs(s - best_step) > 2) {
          second_zncc = std::max(second_zncc, best_zncc);
        }
        best_zncc = z;
        best_step = s;
      } else if (best_step >= 0 && std::abs(s - best_step) > 2) {
        second_zncc = std::max(second_zncc, z);
      }
    }

    // Reject ambiguous repetitive textures (must clearly beat distant secondary peaks).
    if (best_step < 0 || (second_zncc > 0.0 && best_zncc - second_zncc < 0.06)) {
      continue;
    }

    // Parabolic sub-step refinement on inverse depth.
    double refined_step = static_cast<double>(best_step);
    if (best_step > 0 && best_step < kDepthSteps - 1 && scores[best_step - 1] > 0.0 &&
        scores[best_step + 1] > 0.0) {
      const double a = scores[best_step - 1];
      const double b = scores[best_step];
      const double c = scores[best_step + 1];
      const double denom = a - 2.0 * b + c;
      if (std::abs(denom) > 1e-6) {
        refined_step += std::clamp(0.5 * (a - c) / denom, -0.5, 0.5);
      }
    }

    const double inv_d = kInvDMin + refined_step * kInvDStep;
    if (inv_d > 0.05) {
      points_3d.push_back(bearing_l / inv_d);
      ++cell_counts[static_cast<size_t>(cell_id)];
    }
  }

  return points_3d;
}

std::vector<DirectEdgeAligner::DistanceFieldLevel> DirectEdgeAligner::BuildDistancePyramid(
    const cv::Mat& gray_image) const {
  std::vector<DistanceFieldLevel> pyr;
  pyr.reserve(static_cast<size_t>(config_.pyramid_levels));

  cv::Mat curr = gray_image;
  for (int lvl = 0; lvl < config_.pyramid_levels; ++lvl) {
    if (lvl > 0) {
      cv::Mat down;
      cv::pyrDown(curr, down);
      curr = down;
    }

    DistanceFieldLevel level_data;
    level_data.edge_mask = ExtractEdges(curr);

    // Distance transform requires 0 at edge pixels and >0 at non-edge pixels.
    cv::Mat inv_edges;
    cv::bitwise_not(level_data.edge_mask, inv_edges);

    cv::distanceTransform(inv_edges, level_data.dt, cv::DIST_L2, cv::DIST_MASK_3);
    cv::min(level_data.dt, static_cast<float>(config_.max_dt_px), level_data.dt);

    // Smooth central-difference gradients (scale 0.5 matches 1-pixel Sobel/central diff).
    cv::Sobel(level_data.dt, level_data.dt_dx, CV_32F, 1, 0, 3, 0.125);
    cv::Sobel(level_data.dt, level_data.dt_dy, CV_32F, 0, 1, 3, 0.125);

    level_data.camera = CameraModel::Create(ScaleIntrinsics(base_intrinsics_, lvl));
    pyr.push_back(std::move(level_data));
  }
  return pyr;
}

EdgeAlignmentResult DirectEdgeAligner::Align(std::span<const Vec3d> ref_edge_points_3d,
                                             const cv::Mat& target_gray,
                                             const SE3d& t_target_ref_init) const {
  const auto t0 = std::chrono::steady_clock::now();
  if (target_gray.empty() || target_gray.type() != CV_8UC1 ||
      static_cast<int>(ref_edge_points_3d.size()) < config_.min_inlier_points) [[unlikely]] {
    EdgeAlignmentResult empty;
    empty.t_target_ref = t_target_ref_init;
    return empty;
  }

  const auto pyr = BuildDistancePyramid(target_gray);
  auto res = AlignToPyramid(ref_edge_points_3d, pyr, t_target_ref_init);
  const auto t1 = std::chrono::steady_clock::now();
  res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return res;
}

EdgeAlignmentResult DirectEdgeAligner::AlignToPyramid(
    std::span<const Vec3d> ref_edge_points_3d, std::span<const DistanceFieldLevel> target_pyr,
    const SE3d& t_target_ref_init) const {
  const auto t0 = std::chrono::steady_clock::now();
  EdgeAlignmentResult result;
  result.t_target_ref = t_target_ref_init;

  if (target_pyr.empty() ||
      static_cast<int>(ref_edge_points_3d.size()) < config_.min_inlier_points) {
    return result;
  }

  SE3d t_tr = t_target_ref_init;
  const double c2 = config_.cauchy_scale_px * config_.cauchy_scale_px;
  int total_iters = 0;

  auto evaluate_cost = [&](const DistanceFieldLevel& lvl, const SE3d& pose, double* mean_err,
                           int* inliers) {
    double cost = 0.0;
    double err_sum = 0.0;
    int valid = 0;
    for (const auto& p_ref : ref_edge_points_3d) {
      const Vec3d p_t = pose * p_ref;
      Vec2d uv;
      if (!lvl.camera->Project(p_t, &uv) || !lvl.camera->InBounds(uv, 2.0)) {
        continue;
      }
      double d = 0.0;
      if (!SampleFloatBilinear(lvl.dt, uv.x(), uv.y(), &d)) {
        continue;
      }
      // Cauchy robust objective: 0.5 * c^2 * log(1 + (d/c)^2).
      cost += 0.5 * c2 * std::log(1.0 + (d * d) / c2);
      err_sum += d;
      ++valid;
    }
    if (mean_err != nullptr) {
      *mean_err = (valid > 0) ? (err_sum / static_cast<double>(valid)) : config_.max_dt_px;
    }
    if (inliers != nullptr) {
      *inliers = valid;
    }
    return (valid > 0) ? (cost / static_cast<double>(valid)) : 1e9;
  };

  auto linearize = [&](const DistanceFieldLevel& lvl, const SE3d& pose, Mat6d& h, Vec6d& b) {
    h.setZero();
    b.setZero();
    int used = 0;

    for (const auto& p_ref : ref_edge_points_3d) {
      const Vec3d p_t = pose * p_ref;
      Vec2d uv;
      Eigen::Matrix<double, 2, 3> j_proj;
      if (!lvl.camera->Project(p_t, &uv, &j_proj) || !lvl.camera->InBounds(uv, 2.0)) {
        continue;
      }
      double d = 0.0;
      double gx = 0.0;
      double gy = 0.0;
      if (!SampleFloatBilinear(lvl.dt, uv.x(), uv.y(), &d) ||
          !SampleFloatBilinear(lvl.dt_dx, uv.x(), uv.y(), &gx) ||
          !SampleFloatBilinear(lvl.dt_dy, uv.x(), uv.y(), &gy)) {
        continue;
      }

      // Skip points that already lie inside the truncated flat plateau (zero sub-gradient).
      if (d >= config_.max_dt_px - 0.25) {
        continue;
      }

      // Cauchy IRLS weight w = 1 / (1 + d^2 / c^2).
      const double w = 1.0 / (1.0 + (d * d) / c2);

      // Left-perturbation on T_target_ref: p' = exp(xi) * p ~= p + rho - [p]_x * phi.
      Eigen::Matrix<double, 3, 6> d_p_d_xi;
      d_p_d_xi.block<3, 3>(0, 0) = Mat3d::Identity();
      d_p_d_xi.block<3, 3>(0, 3) = -SO3d::hat(p_t);

      const Eigen::RowVector2d grad_dt(gx, gy);
      const Eigen::Matrix<double, 1, 6> j = grad_dt * j_proj * d_p_d_xi;

      h += w * (j.transpose() * j);
      b += w * (j.transpose() * d);
      ++used;
    }
    return used;
  };

  bool fine_supported = false;
  Mat6d final_h = Mat6d::Identity() * 1e2;
  double final_mean_err = config_.max_dt_px;
  int final_inliers = 0;

  // Coarse-to-fine sub-gradient Levenberg-Marquardt optimization across pyramid levels.
  for (int lvl_idx = static_cast<int>(target_pyr.size()) - 1; lvl_idx >= 0; --lvl_idx) {
    const auto& lvl = target_pyr[static_cast<size_t>(lvl_idx)];
    double lambda = 1e-3;
    double curr_cost = evaluate_cost(lvl, t_tr, &final_mean_err, &final_inliers);

    for (int iter = 0; iter < config_.max_iterations; ++iter) {
      Mat6d h;
      Vec6d b;
      const int used = linearize(lvl, t_tr, h, b);
      if (used < config_.min_inlier_points) {
        break;
      }

      if (lvl_idx == 0) {
        fine_supported = true;
        final_h = h;
      }

      // Damped LM solve with strict Cauchy objective acceptance (handles DT medial-axis kinks).
      Mat6d h_damped = h;
      for (int k = 0; k < 6; ++k) {
        h_damped(k, k) += lambda * std::max(1.0, h(k, k));
      }
      const Eigen::LDLT<Mat6d> solver(h_damped);
      if (solver.info() != Eigen::Success) {
        lambda *= 10.0;
        continue;
      }
      const Vec6d delta = solver.solve(-b);
      if (!delta.allFinite()) {
        lambda *= 10.0;
        continue;
      }

      const SE3d cand_pose = SE3d::exp(delta) * t_tr;
      double cand_mean_err = 0.0;
      int cand_inliers = 0;
      const double cand_cost = evaluate_cost(lvl, cand_pose, &cand_mean_err, &cand_inliers);

      ++total_iters;
      if (cand_cost < curr_cost && cand_inliers >= config_.min_inlier_points) {
        t_tr = cand_pose;
        curr_cost = cand_cost;
        final_mean_err = cand_mean_err;
        final_inliers = cand_inliers;
        final_h = h;
        lambda = std::max(1e-5, lambda * 0.5);
        if (delta.norm() < config_.convergence_eps) {
          break;
        }
      } else {
        lambda *= 5.0;
        if (lambda > 1e5) {
          break;
        }
      }
    }
  }

  // The last accepted LM step can differ from the pose used to build its normal
  // equations. Whiten the edge factor at its actual finest-level measurement.
  if (config_.hessian_weight) {
    Vec6d gradient;
    final_inliers = linearize(target_pyr.front(), t_tr, final_h, gradient);
  }

  result.t_target_ref = t_tr;
  result.mean_dt_error_px = final_mean_err;
  result.num_inliers = final_inliers;
  result.iterations = total_iters;
  result.converged = fine_supported && final_inliers >= config_.min_inlier_points &&
                     final_mean_err < config_.cauchy_scale_px * 1.5;

  const Mat6d h_reg = 0.5 * (final_h + final_h.transpose()) + Mat6d::Identity() * 1e-4;
  const Eigen::LDLT<Mat6d> cov_solver(h_reg);
  if (cov_solver.info() == Eigen::Success && cov_solver.isPositive()) {
    Mat6d cov = cov_solver.solve(Mat6d::Identity());
    result.covariance = 0.5 * (cov + cov.transpose());
  } else if (config_.hessian_weight)
    result.converged = false;

  const auto t1 = std::chrono::steady_clock::now();
  result.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return result;
}

bool EdgeSqrtInformation(const EdgeAlignmentResult& result, const SE3d& t_b_c,
                         const EdgeAlignerConfig& config, Mat6d* sqrt_info) {
  if (!sqrt_info || !result.converged || !std::isfinite(result.mean_dt_error_px))
    return false;
  const auto body = t_b_c * result.t_target_ref.inverse() * t_b_c.inverse();
  Mat6d transport = t_b_c.Adj();
  transport.topRows<3>() = (body.rotationMatrix() * transport.topRows<3>()).eval();
  const double scale = std::max(1.0, result.mean_dt_error_px);
  // F8: Scale DT covariance by calibrated inflation factor k (default 4.0) to avoid overconfidence.
  const double cov_k = std::max(1.0, config.covariance_scale);
  Mat6d covariance = cov_k * scale * scale * transport * result.covariance * transport.transpose();
  covariance.diagonal().head<3>().array() += cov_k * std::pow(config.pose_trans_sigma_m, 2);
  covariance.diagonal().tail<3>().array() += cov_k * std::pow(config.pose_rot_sigma_rad, 2);
  if (!covariance.allFinite())
    return false;
  Eigen::LLT<Mat6d> chol(covariance);
  if (chol.info() != Eigen::Success)
    return false;
  *sqrt_info = chol.matrixL().solve(Mat6d::Identity());
  return true;
}

}  // namespace r680_vio
