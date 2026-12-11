#include "r680_vio/frontend/hfnet_frontend.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <ranges>
#include <unordered_map>

#include "r680_vio/frontend/local_feature_matcher.hpp"

namespace r680_vio {
namespace {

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

Eigen::VectorXf SampleLocalDescriptor(const HfNetRawOutput& raw, double net_x, double net_y) {
  const int gw = raw.grid_w;
  const int gh = raw.grid_h;
  const int dim = raw.local_dim;
  const int spatial_stride = gh * gw;
  Eigen::VectorXf desc = Eigen::VectorXf::Zero(dim);
  if (raw.local_desc_map.size() < static_cast<size_t>(dim * spatial_stride)) {
    return desc;
  }
  const float fx_full = (static_cast<float>(net_x) + 0.5F) / 8.0F - 0.5F;
  const float fy_full = (static_cast<float>(net_y) + 0.5F) / 8.0F - 0.5F;
  const int x0 = std::clamp(static_cast<int>(std::floor(fx_full)), 0, gw - 1);
  const int y0 = std::clamp(static_cast<int>(std::floor(fy_full)), 0, gh - 1);
  const int x1 = std::min(x0 + 1, gw - 1);
  const int y1 = std::min(y0 + 1, gh - 1);
  const float wx = std::clamp(fx_full - static_cast<float>(x0), 0.0F, 1.0F);
  const float wy = std::clamp(fy_full - static_cast<float>(y0), 0.0F, 1.0F);
  const float w00 = (1.0F - wx) * (1.0F - wy);
  const float w10 = wx * (1.0F - wy);
  const float w01 = (1.0F - wx) * wy;
  const float w11 = wx * wy;

  for (int c = 0; c < dim; ++c) {
    const size_t base = static_cast<size_t>(c * spatial_stride);
    desc(c) = w00 * raw.local_desc_map[base + static_cast<size_t>(y0 * gw + x0)] +
              w10 * raw.local_desc_map[base + static_cast<size_t>(y0 * gw + x1)] +
              w01 * raw.local_desc_map[base + static_cast<size_t>(y1 * gw + x0)] +
              w11 * raw.local_desc_map[base + static_cast<size_t>(y1 * gw + x1)];
  }
  const float norm = desc.norm();
  if (norm > 1e-6F) {
    desc /= norm;
  }
  return desc;
}

}  // namespace

HfNetPrimaryFrontend::HfNetPrimaryFrontend(const OpticalFlowConfig& config,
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
}

void HfNetPrimaryFrontend::Reset() {
  has_nominal_stereo_seed_ = false;
  inference_stats_ = {};
  prev_timestamp_ns_ = 0;
  prev_left_pyr_.clear();
  prev_right_pyr_.clear();
  prev_tracks_.clear();
  last_left_pool_.clear();
  last_global_desc_raw_.clear();
  next_feature_id_ = 1;
}

void HfNetPrimaryFrontend::BuildPyramid(const cv::Mat& img, std::vector<cv::Mat>* pyr) const {
  pyr->clear();
  pyr->reserve(static_cast<size_t>(config_.pyramid_levels));
  pyr->push_back(img);
  for (int lvl = 1; lvl < config_.pyramid_levels; ++lvl) {
    cv::Mat down;
    cv::pyrDown(pyr->back(), down);
    pyr->push_back(std::move(down));
  }
}

bool HfNetPrimaryFrontend::TrackPatchLevel(const cv::Mat& prev_img, const cv::Mat& curr_img,
                                           const Vec2d& prev_uv, Vec2d* curr_uv) const {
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
    for (int j = 0; j < n; ++j) {
      const double res =
          (curr_vals[static_cast<size_t>(j)] / curr_mean) - tmpl[static_cast<size_t>(j)];
      b.x() += gx[static_cast<size_t>(j)] * res;
      b.y() += gy[static_cast<size_t>(j)] * res;
    }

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
  *curr_uv = pos;
  return true;
}

bool HfNetPrimaryFrontend::TrackPatch(const std::vector<cv::Mat>& prev_pyr,
                                      const std::vector<cv::Mat>& curr_pyr, const Vec2d& prev_uv,
                                      Vec2d* curr_uv, int max_level) const {
  const int levels = static_cast<int>(prev_pyr.size());
  const int top_lvl = (max_level >= 0) ? std::min(max_level, levels - 1) : (levels - 1);
  const double top_scale = 1.0 / static_cast<double>(1 << top_lvl);
  Vec2d est = (*curr_uv) * top_scale;

  for (int lvl = top_lvl; lvl >= 0; --lvl) {
    const double scale = 1.0 / static_cast<double>(1 << lvl);
    const Vec2d prev_lvl = prev_uv * scale;
    if (!TrackPatchLevel(prev_pyr[static_cast<size_t>(lvl)], curr_pyr[static_cast<size_t>(lvl)],
                         prev_lvl, &est)) {
      return false;
    }
    if (lvl > 0) {
      est *= 2.0;
    }
  }

  *curr_uv = est;
  return true;
}

double HfNetPrimaryFrontend::EpipolarErrorPx(const Vec2d& uv_left, const Vec2d& uv_right) const {
  Vec3d b0 = Vec3d::Zero();
  Vec3d b1 = Vec3d::Zero();
  if (!cam_left_->Unproject(uv_left, &b0) || !cam_right_->Unproject(uv_right, &b1)) {
    return 1e6;
  }
  const double alg = std::abs(b1.transpose() * essential_c1_c0_ * b0);
  const Vec3d e_b0 = essential_c1_c0_ * b0;
  const double denom = std::sqrt(e_b0.x() * e_b0.x() + e_b0.y() * e_b0.y() + 1e-12);
  const double approx_f = 0.5 * (static_cast<double>(cam_left_->Width()) * 0.7);
  return (alg / denom) * approx_f;
}

Vec2d HfNetPrimaryFrontend::RightPatchPixel(const Vec2d& pixel, cv::Size image_size) const {
  if (half_turn_right_patches_) {
    return {image_size.width - 1 - pixel.x(), image_size.height - 1 - pixel.y()};
  }
  return pixel;
}

std::vector<HfNetPrimaryFrontend::DetectedKeypoint> HfNetPrimaryFrontend::ExtractGridKeypoints(
    const HfNetRawOutput& raw, int orig_width, int orig_height, int max_count) const {
  std::vector<DetectedKeypoint> out;
  const int gw = raw.grid_w;
  const int gh = raw.grid_h;
  const int net_w = gw * 8;
  const int net_h = gh * 8;
  if (net_w <= 8 || net_h <= 8 || max_count <= 0) {
    return out;
  }

  const int spatial_stride = gh * gw;
  std::vector<float> heatmap;
  if (raw.score_map.size() == static_cast<size_t>(net_h * net_w)) {
    heatmap = raw.score_map;
  } else {
    const size_t expected_logits = static_cast<size_t>(65 * gh * gw);
    if (raw.score_logits.size() < expected_logits) {
      return out;
    }
    heatmap.assign(static_cast<size_t>(net_h * net_w), 0.0F);
    for (int gy = 0; gy < gh; ++gy) {
      for (int gx = 0; gx < gw; ++gx) {
        const int cell_idx = gy * gw + gx;
        float max_logit = raw.score_logits[static_cast<size_t>(cell_idx)];
        for (int c = 1; c < 65; ++c) {
          max_logit = std::max(
              max_logit, raw.score_logits[static_cast<size_t>(c * spatial_stride + cell_idx)]);
        }
        float sum_exp = 0.0F;
        float probs[65];
        for (int c = 0; c < 65; ++c) {
          probs[c] = std::exp(raw.score_logits[static_cast<size_t>(c * spatial_stride + cell_idx)] -
                              max_logit);
          sum_exp += probs[c];
        }
        const float inv_sum = 1.0F / std::max(sum_exp, 1e-12F);
        for (int c = 0; c < 64; ++c) {
          const int py = gy * 8 + (c / 8);
          const int px = gx * 8 + (c % 8);
          heatmap[static_cast<size_t>(py * net_w + px)] = probs[c] * inv_sum;
        }
      }
    }
  }

  const double sx = static_cast<double>(orig_width) / static_cast<double>(net_w);
  const double sy = static_cast<double>(orig_height) / static_cast<double>(net_h);
  const int orig_border = std::max(config_.patch_half_size + 4, 8);
  const int border_x = std::max(3, static_cast<int>(std::ceil(orig_border / sx)));
  const int border_y = std::max(3, static_cast<int>(std::ceil(orig_border / sy)));

  struct RawCand {
    int nx = 0;
    int ny = 0;
    double ox = 0.0;
    double oy = 0.0;
    float score = 0.0F;
  };

  auto collect_candidates = [&](float thresh) {
    std::vector<RawCand> cands;
    for (int y = border_y; y < net_h - border_y; ++y) {
      const float* row_m1 = heatmap.data() + (y - 1) * net_w;
      const float* row_0 = heatmap.data() + y * net_w;
      const float* row_p1 = heatmap.data() + (y + 1) * net_w;
      for (int x = border_x; x < net_w - border_x; ++x) {
        const float s = row_0[x];
        if (s < thresh) {
          continue;
        }
        // Strict/non-strict 3x3 local peak check in network score map.
        if (s < row_m1[x - 1] || s < row_m1[x] || s < row_m1[x + 1] || s < row_0[x - 1] ||
            s < row_0[x + 1] || s < row_p1[x - 1] || s < row_p1[x] || s < row_p1[x + 1]) {
          continue;
        }
        cands.push_back(
            {x, y, (static_cast<double>(x) + 0.5) * sx, (static_cast<double>(y) + 0.5) * sy, s});
      }
    }
    return cands;
  };

  std::vector<RawCand> cands = collect_candidates(config_.hfnet_score_threshold);
  if (static_cast<int>(cands.size()) < config_.max_features / 2) {
    cands = collect_candidates(config_.hfnet_score_threshold * 0.25F);
  }
  if (cands.empty()) {
    return out;
  }

  // Grid-partitioned NMS in original image coordinates for uniform spatial coverage.
  const int gcols = std::max(1, config_.grid_cols);
  const int grows = std::max(1, config_.grid_rows);
  const int total_cells = gcols * grows;
  const double cell_w = static_cast<double>(orig_width) / static_cast<double>(gcols);
  const double cell_h = static_cast<double>(orig_height) / static_cast<double>(grows);
  const int quota_per_cell = std::max(1, (max_count + total_cells - 1) / total_cells);
  // Use slightly tighter NMS distance in the raw detection pool so temporal tracking retains
  // candidate matches even when neighboring corners sit near min_feature_dist_px.
  const double pool_min_dist = std::max(6.0, static_cast<double>(config_.min_feature_dist_px) * 0.65);
  const double pool_min_dist_sq = pool_min_dist * pool_min_dist;

  std::vector<std::vector<RawCand>> grid(static_cast<size_t>(total_cells));
  for (const auto& c : cands) {
    const int gc = std::clamp(static_cast<int>(c.ox / cell_w), 0, gcols - 1);
    const int gr = std::clamp(static_cast<int>(c.oy / cell_h), 0, grows - 1);
    grid[static_cast<size_t>(gr * gcols + gc)].push_back(c);
  }

  std::vector<RawCand> selected;
  selected.reserve(static_cast<size_t>(max_count));
  std::vector<RawCand> overflow;

  auto is_too_close = [&](const RawCand& c) {
    for (const auto& s : selected) {
      const double dx = c.ox - s.ox;
      const double dy = c.oy - s.oy;
      if (dx * dx + dy * dy < pool_min_dist_sq) {
        return true;
      }
    }
    return false;
  };

  // Pass 1: per-cell quota (sorted strongest first within each cell).
  for (auto& cell : grid) {
    if (cell.empty()) {
      continue;
    }
    std::ranges::sort(cell, [](const RawCand& a, const RawCand& b) { return a.score > b.score; });
    int taken = 0;
    for (const auto& c : cell) {
      if (taken < quota_per_cell) {
        if (!is_too_close(c)) {
          selected.push_back(c);
          ++taken;
        }
      } else {
        overflow.push_back(c);
      }
    }
  }

  // Pass 2: global backfill if textureless cells left spare capacity.
  if (static_cast<int>(selected.size()) < max_count && !overflow.empty()) {
    std::ranges::sort(overflow,
                      [](const RawCand& a, const RawCand& b) { return a.score > b.score; });
    for (const auto& c : overflow) {
      if (static_cast<int>(selected.size()) >= max_count) {
        break;
      }
      if (!is_too_close(c)) {
        selected.push_back(c);
      }
    }
  }

  if (static_cast<int>(selected.size()) > max_count) {
    std::ranges::sort(selected,
                      [](const RawCand& a, const RawCand& b) { return a.score > b.score; });
    selected.resize(static_cast<size_t>(max_count));
  }

  out.reserve(selected.size());
  for (const auto& c : selected) {
    DetectedKeypoint kp;
    kp.uv = Vec2d(c.ox, c.oy);
    kp.score = c.score;
    kp.desc = SampleLocalDescriptor(raw, c.nx, c.ny);
    out.push_back(std::move(kp));
  }
  return out;
}

void HfNetPrimaryFrontend::MatchStereoKlt(const std::vector<cv::Mat>& left_pyr,
                                          const std::vector<cv::Mat>& right_pyr,
                                          std::vector<TrackedFeature>* features,
                                          int* num_stereo) const {
  *num_stereo = 0;
  for (auto& feat : *features) {
    feat.has_right = false;
    Vec3d b0 = Vec3d::Zero();
    Vec2d guess_right = feat.uv_left;
    if (cam_left_->Unproject(feat.uv_left, &b0)) {
      const Vec3d p_c1 = t_c1_c0_ * (b0 * 2.5);
      Vec2d proj;
      if (cam_right_->Project(p_c1, &proj) && cam_right_->InBounds(proj, 6.0)) {
        guess_right = proj;
      }
    }

    Vec2d tracked_right = RightPatchPixel(guess_right, right_pyr.front().size());
    if (!TrackPatch(left_pyr, right_pyr, feat.uv_left, &tracked_right)) {
      continue;
    }

    Vec2d back_left = feat.uv_left;
    if (!TrackPatch(right_pyr, left_pyr, tracked_right, &back_left)) {
      continue;
    }
    if ((back_left - feat.uv_left).norm() > config_.fb_threshold_px * 1.5) {
      continue;
    }

    const Vec2d raw_right = RightPatchPixel(tracked_right, right_pyr.front().size());
    if (EpipolarErrorPx(feat.uv_left, raw_right) > config_.stereo_epipolar_px) {
      continue;
    }
    if (PatchZncc5x5(left_pyr[0], right_pyr[0], feat.uv_left, tracked_right) < 0.70) {
      continue;
    }

    feat.uv_right = raw_right;
    feat.has_right = true;
    ++(*num_stereo);
  }
}

void HfNetPrimaryFrontend::MatchStereoDualHfNet(const std::vector<cv::Mat>& left_pyr,
                                                const std::vector<cv::Mat>& right_pyr,
                                                const std::vector<Eigen::VectorXf>& left_descs,
                                                const std::vector<DetectedKeypoint>& right_kps,
                                                std::vector<TrackedFeature>* features,
                                                int* num_stereo) const {
  *num_stereo = 0;
  const size_t nl = features->size();
  const size_t nr = right_kps.size();
  if (nl == 0 || nr == 0 || left_descs.size() != nl) {
    return;
  }

  const double raw_epi_gate = std::max(config_.stereo_epipolar_px * 2.5, 6.0);
  const float min_sim = std::min(config_.hfnet_min_cos_sim, 0.58F);
  const float ratio_thresh = std::max(config_.hfnet_ratio_thresh, 0.85F);
  const cv::Size img_size = right_pyr.front().size();

  // Map right keypoints from patch orientation back to raw calibrated right image coordinates.
  std::vector<Vec2d> right_raw_uvs(nr);
  for (size_t j = 0; j < nr; ++j) {
    right_raw_uvs[j] = RightPatchPixel(right_kps[j].uv, img_size);
  }

  // Forward matching: for each left feature, search epipolar-consistent + positive-depth right kps.
  std::vector<int> best_r_for_l(nl, -1);
  std::vector<std::vector<std::pair<size_t, float>>> valid_edges(nr);

  for (size_t i = 0; i < nl; ++i) {
    (*features)[i].has_right = false;
    if (left_descs[i].size() == 0) {
      continue;
    }
    float best1 = -2.0F;
    float best2 = -2.0F;
    int best_j = -1;
    int valid_cnt = 0;

    for (size_t j = 0; j < nr; ++j) {
      if (right_kps[j].desc.size() != left_descs[i].size()) {
        continue;
      }
      if (EpipolarErrorPx((*features)[i].uv_left, right_raw_uvs[j]) > raw_epi_gate) {
        continue;
      }
      Vec3d p3d;
      if (!TriangulateRayPair(*cam_left_, *cam_right_, t_c1_c0_, (*features)[i].uv_left,
                              right_raw_uvs[j], 35.0, &p3d)) {
        continue;
      }
      const float sim = left_descs[i].dot(right_kps[j].desc);
      valid_edges[j].emplace_back(i, sim);
      ++valid_cnt;
      if (sim > best1) {
        best2 = best1;
        best1 = sim;
        best_j = static_cast<int>(j);
      } else if (sim > best2) {
        best2 = sim;
      }
    }

    if (best_j < 0 || best1 < min_sim) {
      continue;
    }
    const float d1 = std::sqrt(std::max(0.0F, 2.0F - 2.0F * best1));
    const float d2 = std::sqrt(std::max(1e-6F, 2.0F - 2.0F * best2));
    if (valid_cnt == 1 || d1 < ratio_thresh * d2) {
      best_r_for_l[i] = best_j;
    }
  }

  // Mutual nearest-neighbor check + optional subpixel KLT refinement.
  const int refine_max_lvl = std::min(1, std::max(0, static_cast<int>(left_pyr.size()) - 1));
  for (size_t i = 0; i < nl; ++i) {
    const int j = best_r_for_l[i];
    if (j < 0) {
      continue;
    }
    size_t best_l = nl;
    float best_s = -2.0F;
    for (const auto& [cand_l, sim] : valid_edges[static_cast<size_t>(j)]) {
      if (sim > best_s) {
        best_s = sim;
        best_l = cand_l;
      }
    }
    if (best_l != i) {
      continue;
    }

    auto& feat = (*features)[i];
    const Vec2d raw_patch_r = right_kps[static_cast<size_t>(j)].uv;
    const Vec2d raw_cal_r = right_raw_uvs[static_cast<size_t>(j)];
    bool accepted = false;

    if (config_.hfnet_subpixel_refine) {
      Vec2d refined_patch_r = raw_patch_r;
      Vec2d back_l = feat.uv_left;
      if (TrackPatch(left_pyr, right_pyr, feat.uv_left, &refined_patch_r, refine_max_lvl) &&
          (refined_patch_r - raw_patch_r).norm() <= 5.0 &&
          TrackPatch(right_pyr, left_pyr, refined_patch_r, &back_l, refine_max_lvl) &&
          (back_l - feat.uv_left).norm() <= config_.fb_threshold_px * 1.5) {
        const Vec2d refined_cal_r = RightPatchPixel(refined_patch_r, img_size);
        if (EpipolarErrorPx(feat.uv_left, refined_cal_r) <= config_.stereo_epipolar_px &&
            PatchZncc5x5(left_pyr[0], right_pyr[0], feat.uv_left, refined_patch_r) >= 0.60) {
          feat.uv_right = refined_cal_r;
          feat.has_right = true;
          accepted = true;
        }
      }
    }

    if (!accepted && EpipolarErrorPx(feat.uv_left, raw_cal_r) <= config_.stereo_epipolar_px * 1.5) {
      feat.uv_right = raw_cal_r;
      feat.has_right = true;
      accepted = true;
    }

    if (accepted) {
      ++(*num_stereo);
    }
  }
}

void HfNetPrimaryFrontend::RecoverStereoDepth(const std::vector<cv::Mat>& left_pyr,
                                              const std::vector<cv::Mat>& right_pyr,
                                              OpticalFlowResult* result) const {
  const double baseline = t_c1_c0_.translation().norm();
  if (baseline == 0.0) {
    return;
  }
  const size_t level = std::min<size_t>(1, left_pyr.size() - 1);
  const double scale = 1.0 / static_cast<double>(1 << level);
  const double step = 2.0 / (cam_right_->Width() * baseline);
  constexpr double kMinRangeM = 0.15;
  for (auto& feature : result->features) {
    Vec3d bearing;
    if (feature.has_right || !cam_left_->Unproject(feature.uv_left, &bearing)) {
      continue;
    }
    const Vec3d direction = t_c1_c0_.so3() * bearing;
    double best_score = 0.70;
    Vec2d best = Vec2d::Zero();
    for (double rho = 0.0; rho <= 1.0 / kMinRangeM; rho += step) {
      Vec2d raw;
      if (!cam_right_->Project(direction + rho * t_c1_c0_.translation(), &raw)) {
        continue;
      }
      const Vec2d pixel = RightPatchPixel(raw, right_pyr.front().size());
      const double score = PatchZncc5x5(left_pyr[level], right_pyr[level], feature.uv_left * scale,
                                        pixel * scale);
      if (score > best_score) {
        best_score = score;
        best = pixel;
      }
    }
    if (best_score <= 0.70 || !TrackPatchLevel(left_pyr[0], right_pyr[0], feature.uv_left, &best)) {
      continue;
    }
    Vec2d back = feature.uv_left;
    const Vec2d raw = RightPatchPixel(best, right_pyr.front().size());
    if (!TrackPatchLevel(right_pyr[0], left_pyr[0], best, &back) ||
        (back - feature.uv_left).norm() > config_.fb_threshold_px * 1.5 ||
        EpipolarErrorPx(feature.uv_left, raw) > config_.stereo_epipolar_px ||
        PatchZncc5x5(left_pyr[0], right_pyr[0], feature.uv_left, best) < 0.70) {
      continue;
    }
    feature.uv_right = raw;
    feature.has_right = true;
    ++result->num_stereo_matches;
  }
}

LoopKeyframeFeatures HfNetPrimaryFrontend::NeuralStereoFeatures(FrameId id,
                                                                TimestampNs timestamp_ns) {
  if (timestamp_ns != prev_timestamp_ns_ || prev_left_pyr_.empty() || prev_right_pyr_.empty() ||
      last_left_pool_.empty()) {
    return {};
  }

  // Work Item #2: NetVLAD global descriptor is L2-normalized and emitted ONLY on keyframes.
  LoopKeyframeFeatures out;
  out.frame_id = id;
  out.timestamp_ns = timestamp_ns;
  out.descriptor_type = DescriptorType::kHfNet;
  if (!last_global_desc_raw_.empty()) {
    out.global_descriptor = Eigen::Map<const Eigen::VectorXf>(
        last_global_desc_raw_.data(), static_cast<Eigen::Index>(last_global_desc_raw_.size()));
    const float gnorm = out.global_descriptor.norm();
    if (gnorm > 1e-6F) {
      out.global_descriptor /= gnorm;
    }
  }

  const size_t n = last_left_pool_.size();
  out.keypoints_px.reserve(n);
  out.feature_ids.assign(n, 0);
  out.scores.reserve(n);
  const int dim = static_cast<int>(last_left_pool_.front().desc.size());
  if (dim > 0) {
    out.local_descriptors.resize(dim, static_cast<Eigen::Index>(n));
  }
  std::vector<TrackedFeature> stereo_pts(n);
  for (size_t i = 0; i < n; ++i) {
    out.keypoints_px.push_back(last_left_pool_[i].uv);
    out.scores.push_back(last_left_pool_[i].score);
    double best_sq = 16.0;
    for (const auto& pt : prev_tracks_) {
      const double dsq = (pt.feat.uv_left - last_left_pool_[i].uv).squaredNorm();
      if (dsq < best_sq) {
        best_sq = dsq;
        out.feature_ids[i] = pt.feat.id;
      }
    }
    if (dim > 0 && last_left_pool_[i].desc.size() == dim) {
      out.local_descriptors.col(static_cast<Eigen::Index>(i)) = last_left_pool_[i].desc;
    }
    stereo_pts[i].uv_left = last_left_pool_[i].uv;
  }

  int num_stereo = 0;
  MatchStereoKlt(prev_left_pyr_, prev_right_pyr_, &stereo_pts, &num_stereo);
  out.has_3d.resize(n, 0);
  out.keypoints_3d_cam.resize(n, Vec3d::Zero());
  for (size_t i = 0; i < n; ++i) {
    out.has_3d[i] =
        stereo_pts[i].has_right &&
        TriangulateRayPair(*cam_left_, *cam_right_, t_c1_c0_, stereo_pts[i].uv_left,
                           stereo_pts[i].uv_right, LocalFeatureConfig{}.max_stereo_depth_m,
                           &out.keypoints_3d_cam[i]);
  }
  return out;
}

OpticalFlowResult HfNetPrimaryFrontend::ProcessFrame(const StereoFrame& frame,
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
  if (half_turn_right_patches_) {
    cv::rotate(frame.right_gray, right_for_patches, cv::ROTATE_180);
  } else {
    right_for_patches = frame.right_gray;
  }
  BuildPyramid(right_for_patches, &curr_right_pyr);

  // 1. Per-frame left-eye HF-Net inference & grid-partitioned NMS (Work Item #2).
  const int pool_limit = std::max(config_.max_features * 2, 260);
  std::vector<DetectedKeypoint> curr_kps;
  last_global_desc_raw_.clear();

  if (curr_local_feats != nullptr && !curr_local_feats->keypoints_px.empty() &&
      curr_local_feats->local_descriptors.cols() ==
          static_cast<Eigen::Index>(curr_local_feats->keypoints_px.size())) {
    const size_t n = std::min(curr_local_feats->keypoints_px.size(), static_cast<size_t>(pool_limit));
    curr_kps.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      DetectedKeypoint kp;
      kp.uv = curr_local_feats->keypoints_px[i];
      kp.score = (i < curr_local_feats->scores.size()) ? curr_local_feats->scores[i] : 1.0F;
      kp.desc = curr_local_feats->local_descriptors.col(static_cast<Eigen::Index>(i));
      curr_kps.push_back(std::move(kp));
    }
    if (curr_local_feats->global_descriptor.size() > 0) {
      last_global_desc_raw_.assign(
          curr_local_feats->global_descriptor.data(),
          curr_local_feats->global_descriptor.data() + curr_local_feats->global_descriptor.size());
    }
  } else if (neural_backend_) {
    const auto ti0 = std::chrono::steady_clock::now();
    HfNetRawOutput raw_left;
    const bool ok =
        neural_backend_->InferWithOptions(frame.left_gray, &raw_left, /*compute_global=*/true);
    const auto ti1 = std::chrono::steady_clock::now();
    result.inference_time_ms += std::chrono::duration<double, std::milli>(ti1 - ti0).count();
    if (ok) {
      ++inference_stats_.successful;
      last_global_desc_raw_ = std::move(raw_left.global_desc_raw);
      curr_kps = ExtractGridKeypoints(raw_left, frame.left_gray.cols, frame.left_gray.rows,
                                      pool_limit);
    } else {
      ++inference_stats_.failed;
    }
  }

  last_left_pool_ = curr_kps;

  // 2. Gyro-windowed temporal association + MNN + Lowe ratio + RANSAC (Work Item #3).
  const bool use_rot_prior = r_c_curr_prev.log().squaredNorm() > 1e-8;
  std::vector<uint8_t> curr_used(curr_kps.size(), 0);
  std::vector<Eigen::VectorXf> active_descs;
  std::vector<uint8_t> velocity_eligible;

  if (!prev_tracks_.empty() && !curr_kps.empty() && !prev_left_pyr_.empty()) {
    const size_t np = prev_tracks_.size();
    const size_t nc = curr_kps.size();
    const double search_r =
        use_rot_prior ? config_.hfnet_search_radius_px
                      : std::max(config_.hfnet_search_radius_px, 48.0);
    const double search_r_sq = search_r * search_r;

    std::vector<Vec2d> pred_uvs(np);
    for (size_t i = 0; i < np; ++i) {
      Vec2d pred = prev_tracks_[i].feat.uv_left;
      if (use_rot_prior) {
        Vec3d b_prev;
        Vec2d uv_pred;
        if (cam_left_->Unproject(prev_tracks_[i].feat.uv_left, &b_prev) &&
            cam_left_->Project(r_c_curr_prev * b_prev, &uv_pred) &&
            cam_left_->InBounds(uv_pred, 4.0)) {
          pred = uv_pred;
        }
      }
      pred_uvs[i] = pred;
    }

    // Forward pass: prev track -> best & second-best current detection within search window.
    std::vector<int> best_c_for_p(np, -1);
    std::vector<std::vector<std::pair<size_t, float>>> reverse_cands(nc);

    for (size_t i = 0; i < np; ++i) {
      const auto& pdesc = prev_tracks_[i].desc;
      if (pdesc.size() == 0) {
        continue;
      }
      float best1 = -2.0F;
      float best2 = -2.0F;
      int best_j = -1;
      int in_win = 0;

      for (size_t j = 0; j < nc; ++j) {
        if ((curr_kps[j].uv - pred_uvs[i]).squaredNorm() > search_r_sq) {
          continue;
        }
        if (curr_kps[j].desc.size() != pdesc.size()) {
          continue;
        }
        const float sim = pdesc.dot(curr_kps[j].desc);
        reverse_cands[j].emplace_back(i, sim);
        ++in_win;
        if (sim > best1) {
          best2 = best1;
          best1 = sim;
          best_j = static_cast<int>(j);
        } else if (sim > best2) {
          best2 = sim;
        }
      }

      if (best_j < 0 || best1 < config_.hfnet_min_cos_sim) {
        continue;
      }
      const float d1 = std::sqrt(std::max(0.0F, 2.0F - 2.0F * best1));
      const float d2 = std::sqrt(std::max(1e-6F, 2.0F - 2.0F * best2));
      if (in_win == 1 || d1 < config_.hfnet_ratio_thresh * d2) {
        best_c_for_p[i] = best_j;
      }
    }

    // Mutual nearest-neighbor verification.
    struct TentativeMatch {
      size_t prev_idx = 0;
      size_t curr_idx = 0;
    };
    std::vector<TentativeMatch> tentative;
    tentative.reserve(np);
    for (size_t i = 0; i < np; ++i) {
      const int j = best_c_for_p[i];
      if (j < 0) {
        continue;
      }
      size_t best_p = np;
      float best_s = -2.0F;
      for (const auto& [cand_p, sim] : reverse_cands[static_cast<size_t>(j)]) {
        if (sim > best_s) {
          best_s = sim;
          best_p = cand_p;
        }
      }
      if (best_p == i) {
        tentative.push_back({i, static_cast<size_t>(j)});
      }
    }

    result.num_temporal_candidates = static_cast<int>(tentative.size());

    // Geometric outlier rejection via RANSAC on undistorted normalized bearing rays.
    std::vector<uint8_t> keep(tentative.size(), 1);
    if (tentative.size() >= 10) {
      std::vector<cv::Point2f> pts_prev;
      std::vector<cv::Point2f> pts_curr;
      std::vector<size_t> valid_indices;
      std::vector<double> ang_flows;
      pts_prev.reserve(tentative.size());
      pts_curr.reserve(tentative.size());
      valid_indices.reserve(tentative.size());
      ang_flows.reserve(tentative.size());

      for (size_t k = 0; k < tentative.size(); ++k) {
        Vec3d b0 = Vec3d::Zero();
        Vec3d b1 = Vec3d::Zero();
        if (!cam_left_->Unproject(prev_tracks_[tentative[k].prev_idx].feat.uv_left, &b0) ||
            !cam_left_->Unproject(curr_kps[tentative[k].curr_idx].uv, &b1)) {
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
        valid_indices.push_back(k);
      }

      if (valid_indices.size() >= 10) {
        std::vector<double> sorted_flows = ang_flows;
        std::nth_element(
            sorted_flows.begin(),
            sorted_flows.begin() + static_cast<std::ptrdiff_t>(sorted_flows.size() / 2),
            sorted_flows.end());
        const double med_ang = sorted_flows[sorted_flows.size() / 2];

        if (med_ang > 0.008) {
          cv::Mat mask;
          // Slightly wider threshold (0.020) before subpixel refinement accounts for HF-Net
          // input-grid quantization (~1.5-2.5 px on 752x480 images).
          const cv::Mat fmat =
              cv::findFundamentalMat(pts_prev, pts_curr, cv::FM_RANSAC, 0.020, 0.99, mask);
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
          const double max_ang = std::max(0.025, 4.0 * med_ang);
          for (size_t k = 0; k < valid_indices.size(); ++k) {
            if (ang_flows[k] > max_ang) {
              keep[valid_indices[k]] = 0;
            }
          }
        }
      }
    }

    // 3. Optional subpixel KLT refinement starting from HF-Net raw match (Work Item #4 + F9 fix).
    // Never inject coarse unrefined grid coordinates onto an existing subpixel track ID during
    // normal photometrically consistent frames (prevents 2-4 px landmark snap-back jumps).
    // Only allow unrefined ID continuation during a genuine photometric shock (e.g., contrast
    // polarity inversion / white flash) AND when the match passes a tight gyro-prediction check,
    // with observation noise inflated by obs_sigma_scale.
    const int refine_max_lvl = std::min(1, std::max(0, static_cast<int>(curr_left_pyr.size()) - 1));
    struct InlierCand {
      size_t prev_idx = 0;
      size_t curr_idx = 0;
      Vec2d raw_uv = Vec2d::Zero();
      Vec2d final_uv = Vec2d::Zero();
      bool refined = false;
      bool outlier = false;
      double shift_px = 0.0;
    };
    std::vector<InlierCand> inlier_cands;
    inlier_cands.reserve(tentative.size());
    int refined_count = 0;

    for (size_t k = 0; k < tentative.size(); ++k) {
      if (keep[k] == 0) {
        continue;
      }
      const size_t pi = tentative[k].prev_idx;
      const size_t cj = tentative[k].curr_idx;
      const auto& prev_f = prev_tracks_[pi].feat;
      const Vec2d raw_uv = curr_kps[cj].uv;
      InlierCand ic;
      ic.prev_idx = pi;
      ic.curr_idx = cj;
      ic.raw_uv = raw_uv;
      ic.final_uv = raw_uv;

      if (config_.hfnet_subpixel_refine) {
        Vec2d cand_uv = raw_uv;
        Vec2d back_uv = prev_f.uv_left;
        const bool klt_ok =
            TrackPatch(prev_left_pyr_, curr_left_pyr, prev_f.uv_left, &cand_uv, refine_max_lvl) &&
            TrackPatch(curr_left_pyr, prev_left_pyr_, cand_uv, &back_uv, refine_max_lvl) &&
            (back_uv - prev_f.uv_left).norm() <= config_.fb_threshold_px &&
            PatchZncc5x5(prev_left_pyr_[0], curr_left_pyr[0], prev_f.uv_left, cand_uv) >= 0.65;
        if (klt_ok) {
          const double shift = (cand_uv - raw_uv).norm();
          if (shift > config_.hfnet_refine_outlier_px) {
            ic.outlier = true;
          } else {
            ic.final_uv = cand_uv;
            ic.shift_px = shift;
            ic.refined = true;
            ++refined_count;
          }
        }
      }
      inlier_cands.push_back(ic);
    }

    const bool photometric_shock =
        config_.hfnet_subpixel_refine && !inlier_cands.empty() && refined_count < 10 &&
        (refined_count * 3 < static_cast<int>(inlier_cands.size()));

    double refine_shift_sum = 0.0;
    int kept_refined_count = 0;
    std::vector<double> kept_px_flows;
    kept_px_flows.reserve(inlier_cands.size());

    for (const auto& ic : inlier_cands) {
      if (ic.outlier) {
        continue;
      }
      if (static_cast<int>(result.features.size()) >= config_.max_features) {
        break;
      }
      const auto& prev_f = prev_tracks_[ic.prev_idx].feat;
      double sigma_scale = 1.0;
      bool vel_ok = true;

      if (config_.hfnet_subpixel_refine && !ic.refined) {
        if (!photometric_shock) {
          // Normal frame: do NOT continue an existing subpixel ID with coarse raw coordinates;
          // unmatched keypoints can still enter as fresh age=1 features in step 4.
          continue;
        }
        // Photometric shock: require gyro-prediction consistency before continuing ID unrefined.
        if (use_rot_prior && (ic.raw_uv - pred_uvs[ic.prev_idx]).norm() > 10.0) {
          continue;
        }
        sigma_scale = std::max(1.0, config_.hfnet_unrefined_sigma_scale);
        vel_ok = false;
        ++result.unrefined_fallback_count;
      }

      if (ic.refined) {
        refine_shift_sum += ic.shift_px;
        ++kept_refined_count;
      }

      TrackedFeature feat = prev_f;
      feat.uv_left = ic.final_uv;
      feat.has_right = false;
      feat.age = prev_f.age + 1;
      feat.quality_score = static_cast<double>(curr_kps[ic.curr_idx].score);
      feat.obs_sigma_scale = sigma_scale;
      result.features.push_back(feat);
      active_descs.push_back(curr_kps[ic.curr_idx].desc);
      velocity_eligible.push_back(vel_ok ? 1 : 0);
      curr_used[ic.curr_idx] = 1;
      kept_px_flows.push_back((ic.final_uv - pred_uvs[ic.prev_idx]).norm());
    }

    result.num_temporal_inliers = static_cast<int>(result.features.size());
    if (kept_refined_count > 0) {
      result.mean_refine_shift_px = refine_shift_sum / static_cast<double>(kept_refined_count);
    }
    if (kept_px_flows.size() >= 10) {
      std::nth_element(
          kept_px_flows.begin(),
          kept_px_flows.begin() + static_cast<std::ptrdiff_t>(kept_px_flows.size() / 2),
          kept_px_flows.end());
      result.median_flow_px = kept_px_flows[kept_px_flows.size() / 2];
    }
  }

  // 4. Allocate fresh IDs to unmatched HF-Net keypoints respecting grid balance & min_dist_px.
  if (static_cast<int>(result.features.size()) < config_.max_features && !curr_kps.empty()) {
    const int gcols = std::max(1, config_.grid_cols);
    const int grows = std::max(1, config_.grid_rows);
    const int total_cells = gcols * grows;
    const double cell_w = static_cast<double>(frame.left_gray.cols) / static_cast<double>(gcols);
    const double cell_h = static_cast<double>(frame.left_gray.rows) / static_cast<double>(grows);
    const int max_per_cell = std::max(1, (config_.max_features + total_cells - 1) / total_cells);
    const double min_dist_sq =
        static_cast<double>(config_.min_feature_dist_px * config_.min_feature_dist_px);

    std::vector<int> cell_counts(static_cast<size_t>(total_cells), 0);
    for (const auto& f : result.features) {
      const int gc = std::clamp(static_cast<int>(f.uv_left.x() / cell_w), 0, gcols - 1);
      const int gr = std::clamp(static_cast<int>(f.uv_left.y() / cell_h), 0, grows - 1);
      ++cell_counts[static_cast<size_t>(gr * gcols + gc)];
    }

    std::vector<size_t> unmatched_order;
    unmatched_order.reserve(curr_kps.size());
    for (size_t j = 0; j < curr_kps.size(); ++j) {
      if (curr_used[j] == 0) {
        unmatched_order.push_back(j);
      }
    }
    std::ranges::sort(unmatched_order, [&](size_t a, size_t b) {
      return curr_kps[a].score > curr_kps[b].score;
    });

    auto try_add = [&](size_t j, bool check_cell_quota) {
      if (static_cast<int>(result.features.size()) >= config_.max_features) {
        return false;
      }
      const Vec2d& pt = curr_kps[j].uv;
      const int gc = std::clamp(static_cast<int>(pt.x() / cell_w), 0, gcols - 1);
      const int gr = std::clamp(static_cast<int>(pt.y() / cell_h), 0, grows - 1);
      const size_t cid = static_cast<size_t>(gr * gcols + gc);
      if (check_cell_quota && cell_counts[cid] >= max_per_cell) {
        return false;
      }
      for (const auto& f : result.features) {
        if ((f.uv_left - pt).squaredNorm() < min_dist_sq) {
          return false;
        }
      }
      TrackedFeature feat;
      feat.id = next_feature_id_++;
      feat.uv_left = pt;
      feat.age = 1;
      feat.quality_score = static_cast<double>(curr_kps[j].score);
      result.features.push_back(feat);
      active_descs.push_back(curr_kps[j].desc);
      velocity_eligible.push_back(0);  // Work Item #6: newly detected points have no velocity.
      curr_used[j] = 1;
      ++cell_counts[cid];
      ++result.num_new_features;
      return true;
    };

    // Pass 1: honor per-cell quota for spatial uniformity.
    for (size_t j : unmatched_order) {
      try_add(j, /*check_cell_quota=*/true);
    }
    // Pass 2: backfill remaining budget up to max_features if sparse cells exist.
    if (static_cast<int>(result.features.size()) < config_.max_features) {
      for (size_t j : unmatched_order) {
        if (curr_used[j] == 0) {
          try_add(j, /*check_cell_quota=*/false);
        }
      }
    }
  }

  // 5. Stereo matching: Option A (left HF-Net + right KLT) or Option B (dual HF-Net) (Work Item #5).
  if (config_.hfnet_stereo_mode == HfNetStereoMode::kDualHfNet && neural_backend_) {
    const auto ti0 = std::chrono::steady_clock::now();
    HfNetRawOutput raw_right;
    const bool ok_r =
        neural_backend_->InferWithOptions(right_for_patches, &raw_right, /*compute_global=*/false);
    const auto ti1 = std::chrono::steady_clock::now();
    result.inference_time_ms += std::chrono::duration<double, std::milli>(ti1 - ti0).count();
    if (ok_r) {
      ++inference_stats_.successful;
      const auto right_kps = ExtractGridKeypoints(raw_right, right_for_patches.cols,
                                                  right_for_patches.rows, pool_limit);
      MatchStereoDualHfNet(curr_left_pyr, curr_right_pyr, active_descs, right_kps, &result.features,
                           &result.num_stereo_matches);
    } else {
      ++inference_stats_.failed;
      MatchStereoKlt(curr_left_pyr, curr_right_pyr, &result.features, &result.num_stereo_matches);
    }
  } else {
    MatchStereoKlt(curr_left_pyr, curr_right_pyr, &result.features, &result.num_stereo_matches);
  }

  // Retain close-range startup stereo bootstrap (Work Item #7).
  if (!has_nominal_stereo_seed_) {
    has_nominal_stereo_seed_ = result.num_stereo_matches >= min_startup_stereo_;
    if (!has_nominal_stereo_seed_) {
      RecoverStereoDepth(curr_left_pyr, curr_right_pyr, &result);
    }
  }

  if (result.num_stereo_matches > 0) {
    double epi_sum = 0.0;
    int epi_cnt = 0;
    for (const auto& f : result.features) {
      if (f.has_right) {
        epi_sum += EpipolarErrorPx(f.uv_left, f.uv_right);
        ++epi_cnt;
      }
    }
    if (epi_cnt > 0) {
      result.mean_stereo_epipolar_err_px = epi_sum / static_cast<double>(epi_cnt);
    }
  }

  // 6. Pixel velocities from consecutive refined positions for online td estimation (Work Item #6).
  if (!prev_tracks_.empty() && frame.timestamp_ns > prev_timestamp_ns_) {
    if (!endpoint_gyro_delta_c0) {
      result.velocity_reference_ns = prev_timestamp_ns_;
    }
    const auto angular_flow = [](const CameraModel& camera, const Vec2d& pixel,
                                 const Vec3d& delta_omega) -> Vec2d {
      Vec3d ray;
      Vec2d projected;
      Eigen::Matrix<double, 2, 3> jac;
      if (!camera.Unproject(pixel, &ray) || !camera.Project(ray, &projected, &jac)) {
        return Vec2d::Zero();
      }
      return jac * ray.cross(delta_omega);
    };
    const double dt = NsToSec(frame.timestamp_ns - prev_timestamp_ns_);
    std::unordered_map<FeatureId, const TrackedFeature*> previous;
    previous.reserve(prev_tracks_.size());
    for (const auto& pt : prev_tracks_) {
      previous.emplace(pt.feat.id, &pt.feat);
    }
    for (size_t i = 0; i < result.features.size(); ++i) {
      auto& feature = result.features[i];
      feature.has_left_velocity = false;
      feature.has_right_velocity = false;
      feature.velocity_left.setZero();
      feature.velocity_right.setZero();
      if (i >= velocity_eligible.size() || velocity_eligible[i] == 0) {
        continue;
      }
      const auto found = previous.find(feature.id);
      if (found == previous.end()) {
        continue;
      }
      feature.has_left_velocity = true;
      feature.velocity_left = (feature.uv_left - found->second->uv_left) / dt;
      if (endpoint_gyro_delta_c0) {
        feature.velocity_left += angular_flow(*cam_left_, feature.uv_left, *endpoint_gyro_delta_c0);
      }
      if (feature.has_right && found->second->has_right) {
        feature.has_right_velocity = true;
        feature.velocity_right = (feature.uv_right - found->second->uv_right) / dt;
        if (endpoint_gyro_delta_c0) {
          feature.velocity_right +=
              angular_flow(*cam_right_, feature.uv_right, t_c1_c0_.so3() * *endpoint_gyro_delta_c0);
        }
      }
    }
  }

  if (endpoint_gyro_delta_c0) {
    for (auto& feature : result.features) {
      if (!feature.has_right_velocity || !feature.has_left_velocity) {
        continue;
      }
      Vec3d bl, br;
      Vec2d pixel;
      Eigen::Matrix<double, 2, 3> jl, jr;
      if (!cam_left_->Unproject(feature.uv_left, &bl) ||
          !cam_right_->Unproject(feature.uv_right, &br) || !cam_left_->Project(bl, &pixel, &jl) ||
          !cam_right_->Project(br, &pixel, &jr)) {
        continue;
      }
      const Vec2d gl = (jl * jl.transpose()).ldlt().solve(jl * (essential_c1_c0_.transpose() * br));
      const Vec2d gr = (jr * jr.transpose()).ldlt().solve(jr * (essential_c1_c0_ * bl));
      const double normal_sq = gr.squaredNorm();
      if (normal_sq > 0.0 && gl.allFinite() && gr.allFinite()) {
        const double normal_rate = gl.dot(feature.velocity_left) + gr.dot(feature.velocity_right);
        feature.velocity_right -= gr * (normal_rate / normal_sq);
      }
    }
  }

  // Persist state for next frame.
  prev_left_pyr_ = std::move(curr_left_pyr);
  prev_right_pyr_ = std::move(curr_right_pyr);
  prev_timestamp_ns_ = frame.timestamp_ns;
  prev_tracks_.clear();
  prev_tracks_.reserve(result.features.size());
  for (size_t i = 0; i < result.features.size(); ++i) {
    prev_tracks_.push_back({result.features[i], active_descs[i]});
  }

  const auto t1 = std::chrono::steady_clock::now();
  result.tracking_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return result;
}

}  // namespace r680_vio
