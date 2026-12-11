#include "r680_vio/frontend/local_feature_matcher.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <unordered_set>

namespace r680_vio {
namespace {

// Unpacks OpenCV 32-byte (256-bit) binary ORB descriptors into column-wise L2-normalized
// float vectors with entries +-1/16. Cosine similarity dot(a, b) = 1 - 2 * hamming / 256.
Eigen::MatrixXf UnpackOrbDescriptors(const cv::Mat& desc_u8) {
  if (desc_u8.empty() || desc_u8.cols != 32 || desc_u8.type() != CV_8UC1) {
    return {};
  }
  const int n = desc_u8.rows;
  Eigen::MatrixXf out(256, n);
  constexpr float kScale = 1.0F / 16.0F;  // 1 / sqrt(256)
  for (int i = 0; i < n; ++i) {
    const uint8_t* row = desc_u8.ptr<uint8_t>(i);
    for (int byte_idx = 0; byte_idx < 32; ++byte_idx) {
      const uint8_t b = row[byte_idx];
      const int base = byte_idx * 8;
      for (int bit = 0; bit < 8; ++bit) {
        out(base + bit, i) = ((b & (1U << bit)) != 0U) ? kScale : -kScale;
      }
    }
  }
  return out;
}

// Computes an illumination-invariant 1024-D 2x2 Spatial-VLAD global descriptor by pooling
// signed ORB descriptors across 4 spatial quadrants and L2-normalizing.
Eigen::VectorXf ComputeSpatialGlobalDescriptor(const std::vector<Vec2d>& kps,
                                               const Eigen::MatrixXf& local_desc, int width,
                                               int height) {
  Eigen::VectorXf global = Eigen::VectorXf::Zero(1024);
  if (kps.empty() || local_desc.rows() != 256 ||
      static_cast<size_t>(local_desc.cols()) != kps.size()) {
    return global;
  }
  const double half_w = 0.5 * static_cast<double>(std::max(1, width));
  const double half_h = 0.5 * static_cast<double>(std::max(1, height));
  for (size_t i = 0; i < kps.size(); ++i) {
    const int qx = (kps[i].x() >= half_w) ? 1 : 0;
    const int qy = (kps[i].y() >= half_h) ? 1 : 0;
    const int q = qy * 2 + qx;
    global.segment<256>(q * 256) += local_desc.col(static_cast<Eigen::Index>(i));
  }
  for (int q = 0; q < 4; ++q) {
    const float qn = global.segment<256>(q * 256).norm();
    if (qn > 1e-6F) {
      global.segment<256>(q * 256) /= qn;
    }
  }
  const float norm = global.norm();
  if (norm > 1e-6F) {
    global /= norm;
  }
  return global;
}

std::vector<std::pair<int, int>> MutualNnMatch(const Eigen::MatrixXf& desc_a,
                                               const Eigen::MatrixXf& desc_b, float ratio_thresh,
                                               float min_sim) {
  std::vector<std::pair<int, int>> matches;
  if (desc_a.cols() == 0 || desc_b.cols() == 0 || desc_a.rows() != desc_b.rows()) {
    return matches;
  }
  const Eigen::MatrixXf sim = desc_a.transpose() * desc_b;
  const int na = static_cast<int>(desc_a.cols());
  const int nb = static_cast<int>(desc_b.cols());

  std::vector<int> best_b_for_a(static_cast<size_t>(na), -1);
  for (int i = 0; i < na; ++i) {
    float best1 = -2.0F;
    float best2 = -2.0F;
    int best_j = -1;
    for (int j = 0; j < nb; ++j) {
      const float s = sim(i, j);
      if (s > best1) {
        best2 = best1;
        best1 = s;
        best_j = j;
      } else if (s > best2) {
        best2 = s;
      }
    }
    if (best_j < 0 || best1 < min_sim) {
      continue;
    }
    const float d1 = std::sqrt(std::max(0.0F, 2.0F - 2.0F * best1));
    const float d2 = std::sqrt(std::max(1e-6F, 2.0F - 2.0F * best2));
    if (nb == 1 || d1 < ratio_thresh * d2) {
      best_b_for_a[static_cast<size_t>(i)] = best_j;
    }
  }

  for (int i = 0; i < na; ++i) {
    const int j = best_b_for_a[static_cast<size_t>(i)];
    if (j < 0) {
      continue;
    }
    int best_i = -1;
    float best_s = -2.0F;
    for (int ii = 0; ii < na; ++ii) {
      if (sim(ii, j) > best_s) {
        best_s = sim(ii, j);
        best_i = ii;
      }
    }
    if (best_i == i) {
      matches.emplace_back(i, j);
    }
  }
  return matches;
}

}  // namespace

bool TriangulateRayPair(const CameraModel& cam_l, const CameraModel& cam_r, const SE3d& t_c1_c0,
                        const Vec2d& uv_l, const Vec2d& uv_r, double max_depth_m, Vec3d* p_c0_out) {
  Vec3d b0 = Vec3d::Zero();
  Vec3d b1 = Vec3d::Zero();
  if (!cam_l.Unproject(uv_l, &b0) || !cam_r.Unproject(uv_r, &b1)) {
    return false;
  }
  const SE3d t_c0_c1 = t_c1_c0.inverse();
  const Vec3d o0 = Vec3d::Zero();
  const Vec3d o1 = t_c0_c1.translation();
  const Vec3d d0 = b0.normalized();
  const Vec3d d1 = (t_c0_c1.so3() * b1).normalized();

  const double a = d0.dot(d0);
  const double b = d0.dot(d1);
  const double c = d1.dot(d1);
  const Vec3d w0 = o0 - o1;
  const double d = d0.dot(w0);
  const double e = d1.dot(w0);
  const double denom = a * c - b * b;
  if (denom < 1e-6) {
    return false;
  }
  const double s0 = (b * e - c * d) / denom;
  const double s1 = (a * e - b * d) / denom;
  if (s0 < 0.20 || s0 > max_depth_m || s1 < 0.20 || s1 > max_depth_m) {
    return false;
  }
  const Vec3d p0 = o0 + s0 * d0;
  const Vec3d p1 = o1 + s1 * d1;
  const Vec3d mid = 0.5 * (p0 + p1);

  Vec2d proj0;
  Vec2d proj1;
  if (!cam_l.Project(mid, &proj0) || !cam_r.Project(t_c1_c0 * mid, &proj1)) {
    return false;
  }
  if ((proj0 - uv_l).norm() > 3.5 || (proj1 - uv_r).norm() > 3.5) {
    return false;
  }
  *p_c0_out = mid;
  return true;
}

CpuOrbFeatureExtractor::CpuOrbFeatureExtractor(const LocalFeatureConfig& config)
    : config_(config) {}

LoopKeyframeFeatures CpuOrbFeatureExtractor::Extract(FrameId frame_id, TimestampNs timestamp_ns,
                                                     const cv::Mat& left_gray) const {
  LoopKeyframeFeatures out;
  out.frame_id = frame_id;
  out.timestamp_ns = timestamp_ns;
  out.descriptor_type = DescriptorType::kOrb;
  if (left_gray.empty() || left_gray.type() != CV_8UC1) {
    return out;
  }

  // Illumination-invariant CLAHE normalization before ORB extraction.
  cv::Mat enhanced;
  auto clahe = cv::createCLAHE(config_.clahe_clip_limit, cv::Size(8, 8));
  clahe->apply(left_gray, enhanced);

  auto orb =
      cv::ORB::create(config_.max_keypoints, 1.2F, 4, 15, 0, 2, cv::ORB::HARRIS_SCORE, 31, 15);
  std::vector<cv::KeyPoint> kps;
  cv::Mat desc;
  orb->detectAndCompute(enhanced, cv::noArray(), kps, desc);
  if (kps.empty() || desc.empty()) {
    return out;
  }

  out.keypoints_px.reserve(kps.size());
  out.scores.reserve(kps.size());
  for (const auto& kp : kps) {
    out.keypoints_px.emplace_back(static_cast<double>(kp.pt.x), static_cast<double>(kp.pt.y));
    out.scores.push_back(kp.response);
  }
  out.local_descriptors = UnpackOrbDescriptors(desc);
  out.global_descriptor = ComputeSpatialGlobalDescriptor(out.keypoints_px, out.local_descriptors,
                                                         left_gray.cols, left_gray.rows);
  out.keypoints_3d_cam.assign(kps.size(), Vec3d::Zero());
  out.has_3d.assign(kps.size(), 0);
  return out;
}

LoopKeyframeFeatures CpuOrbFeatureExtractor::ExtractWithStereo(
    FrameId frame_id, TimestampNs timestamp_ns, const cv::Mat& left_gray, const cv::Mat& right_gray,
    const CameraModel& cam_left, const CameraModel& cam_right, const SE3d& t_c1_c0) const {
  LoopKeyframeFeatures left_feats = Extract(frame_id, timestamp_ns, left_gray);
  if (left_feats.keypoints_px.empty() || right_gray.empty() || right_gray.type() != CV_8UC1) {
    return left_feats;
  }

  const LoopKeyframeFeatures right_feats = Extract(frame_id, timestamp_ns, right_gray);
  if (right_feats.keypoints_px.empty()) {
    return left_feats;
  }

  const Mat3d essential = SO3d::hat(t_c1_c0.translation()) * t_c1_c0.so3().matrix();
  const double approx_f = 0.5 * (static_cast<double>(cam_left.Width()) * 0.7);
  const Eigen::MatrixXf sim =
      left_feats.local_descriptors.transpose() * right_feats.local_descriptors;

  const size_t nl = left_feats.keypoints_px.size();
  const size_t nr = right_feats.keypoints_px.size();
  std::vector<Vec3d> right_bearings(nr, Vec3d::Zero());
  std::vector<uint8_t> right_valid(nr, 0);
  for (size_t j = 0; j < nr; ++j) {
    if (cam_right.Unproject(right_feats.keypoints_px[j], &right_bearings[j])) {
      right_valid[j] = 1;
    }
  }

  for (size_t i = 0; i < nl; ++i) {
    Vec3d b0 = Vec3d::Zero();
    if (!cam_left.Unproject(left_feats.keypoints_px[i], &b0)) {
      continue;
    }
    const Vec3d e_b0 = essential * b0;
    const double denom = std::sqrt(e_b0.x() * e_b0.x() + e_b0.y() * e_b0.y() + 1e-12);

    int best_j = -1;
    float best_sim = 0.62F;
    float second_sim = -2.0F;
    for (size_t j = 0; j < nr; ++j) {
      if (right_valid[j] == 0) {
        continue;
      }
      const double epi_px = (std::abs(right_bearings[j].dot(e_b0)) / denom) * approx_f;
      if (epi_px > config_.stereo_epipolar_px) {
        continue;
      }
      const float s = sim(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
      if (s > best_sim) {
        second_sim = best_sim;
        best_sim = s;
        best_j = static_cast<int>(j);
      } else if (s > second_sim) {
        second_sim = s;
      }
    }
    if (best_j < 0 || (second_sim > 0.0F && (best_sim - second_sim) < 0.04F)) {
      continue;
    }

    Vec3d p_c0 = Vec3d::Zero();
    if (TriangulateRayPair(cam_left, cam_right, t_c1_c0, left_feats.keypoints_px[i],
                           right_feats.keypoints_px[static_cast<size_t>(best_j)],
                           config_.max_stereo_depth_m, &p_c0)) {
      left_feats.keypoints_3d_cam[i] = p_c0;
      left_feats.has_3d[i] = 1;
    }
  }

  return left_feats;
}

HybridLocalFeatureMatcher::HybridLocalFeatureMatcher(const LocalFeatureConfig& config,
                                                     const CameraIntrinsics& left_cam)
    : config_(config), cam_left_(CameraModel::Create(left_cam)) {}

int HybridLocalFeatureMatcher::RecoverLostTracks(
    const LoopKeyframeFeatures& prev_feats, const LoopKeyframeFeatures& curr_feats,
    const std::vector<TrackedFeature>& prev_klt_features, const SO3d& r_c_curr_prev,
    double min_feature_dist_px, int max_features, std::vector<TrackedFeature>* curr_klt_features,
    const std::function<bool(const Vec2d&, Vec2d*)>& refine) const {
  if (curr_klt_features == nullptr || prev_feats.keypoints_px.empty() ||
      curr_feats.keypoints_px.empty() || prev_klt_features.empty()) {
    return 0;
  }

  const auto matches = MutualNnMatch(prev_feats.local_descriptors, curr_feats.local_descriptors,
                                     config_.ratio_test_thresh, config_.min_cosine_sim);
  if (matches.size() < 8) {
    return 0;
  }

  const bool use_rot = r_c_curr_prev.log().squaredNorm() > 1e-8;
  std::vector<cv::Point2f> pts_prev;
  std::vector<cv::Point2f> pts_curr;
  std::vector<size_t> valid_m_idx;
  pts_prev.reserve(matches.size());
  pts_curr.reserve(matches.size());
  valid_m_idx.reserve(matches.size());

  for (size_t k = 0; k < matches.size(); ++k) {
    const auto [pi, ci] = matches[k];
    Vec3d b0 = Vec3d::Zero();
    Vec3d b1 = Vec3d::Zero();
    if (!cam_left_->Unproject(prev_feats.keypoints_px[static_cast<size_t>(pi)], &b0) ||
        !cam_left_->Unproject(curr_feats.keypoints_px[static_cast<size_t>(ci)], &b1)) {
      continue;
    }
    const Vec3d b0_rot = use_rot ? (r_c_curr_prev * b0) : b0;
    if (b0_rot.z() < 0.15 || b1.z() < 0.15) {
      continue;
    }
    // Reject physically impossible consecutive-frame jumps (> 0.30 rad after gyro derotation).
    const double cos_ang = std::clamp(b0_rot.dot(b1), -1.0, 1.0);
    if (std::acos(cos_ang) > 0.30) {
      continue;
    }
    pts_prev.emplace_back(static_cast<float>(b0_rot.x() / b0_rot.z()),
                          static_cast<float>(b0_rot.y() / b0_rot.z()));
    pts_curr.emplace_back(static_cast<float>(b1.x() / b1.z()), static_cast<float>(b1.y() / b1.z()));
    valid_m_idx.push_back(k);
  }
  if (valid_m_idx.size() < 8) {
    return 0;
  }

  // Also reject gross flow-direction/magnitude outliers relative to the median derotated vector.
  std::vector<double> dxs;
  std::vector<double> dys;
  dxs.reserve(valid_m_idx.size());
  dys.reserve(valid_m_idx.size());
  for (size_t k = 0; k < valid_m_idx.size(); ++k) {
    dxs.push_back(static_cast<double>(pts_curr[k].x - pts_prev[k].x));
    dys.push_back(static_cast<double>(pts_curr[k].y - pts_prev[k].y));
  }
  auto median_of = [](std::vector<double> v) {
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
    return v[v.size() / 2];
  };
  const double med_dx = median_of(dxs);
  const double med_dy = median_of(dys);
  const double flow_scale = std::max(0.05, std::hypot(med_dx, med_dy) * 1.5);

  cv::Mat mask;
  const cv::Mat fmat = cv::findFundamentalMat(pts_prev, pts_curr, cv::FM_RANSAC, 0.015, 0.99, mask);
  if (fmat.empty() || mask.rows != static_cast<int>(valid_m_idx.size())) {
    return 0;
  }
  for (size_t k = 0; k < valid_m_idx.size(); ++k) {
    if (std::hypot(dxs[k] - med_dx, dys[k] - med_dy) > flow_scale) {
      mask.at<uint8_t>(static_cast<int>(k)) = 0;
    }
  }

  std::unordered_set<FeatureId> existing_ids;
  existing_ids.reserve(curr_klt_features->size() * 2);
  for (const auto& f : *curr_klt_features) {
    existing_ids.insert(f.id);
  }

  const double min_dist_sq = min_feature_dist_px * min_feature_dist_px;
  constexpr double kSnapRadiusSq = 6.0 * 6.0;
  int recovered = 0;

  for (size_t k = 0; k < valid_m_idx.size(); ++k) {
    if (static_cast<int>(curr_klt_features->size()) >= max_features) {
      break;
    }
    if (mask.at<uint8_t>(static_cast<int>(k)) == 0) {
      continue;
    }
    const auto [pi, ci] = matches[valid_m_idx[k]];
    const Vec2d& uv_prev = prev_feats.keypoints_px[static_cast<size_t>(pi)];
    const Vec2d& uv_curr = curr_feats.keypoints_px[static_cast<size_t>(ci)];

    // Find the closest previous KLT feature to inherit its persistent FeatureId.
    const TrackedFeature* matched_prev_klt = nullptr;
    double best_d2 = kSnapRadiusSq;
    for (const auto& pf : prev_klt_features) {
      if (existing_ids.contains(pf.id)) {
        continue;
      }
      const double d2 = (pf.uv_left - uv_prev).squaredNorm();
      if (d2 < best_d2) {
        best_d2 = d2;
        matched_prev_klt = &pf;
      }
    }
    if (matched_prev_klt == nullptr) {
      continue;
    }
    Vec2d recovered_uv = uv_curr;
    if (refine) {
      recovered_uv += matched_prev_klt->uv_left - uv_prev;
      if (!refine(matched_prev_klt->uv_left, &recovered_uv) ||
          (recovered_uv - uv_curr).squaredNorm() > kSnapRadiusSq)
        continue;
    }

    // Avoid crowding existing tracked pixels in the current frame.
    bool too_close = false;
    for (const auto& cf : *curr_klt_features) {
      if ((cf.uv_left - recovered_uv).squaredNorm() < min_dist_sq * 0.5) {
        too_close = true;
        break;
      }
    }
    if (too_close) {
      continue;
    }

    TrackedFeature rec = *matched_prev_klt;
    rec.uv_left = recovered_uv;
    rec.has_right = false;
    rec.age = matched_prev_klt->age + 1;
    curr_klt_features->push_back(rec);
    existing_ids.insert(rec.id);
    ++recovered;
  }

  return recovered;
}

}  // namespace r680_vio
