#include "r680_vio/loop/feature_net.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <ranges>

namespace r680_vio {

bool INeuralFeatureBackend::Detect(const cv::Mat& image, TimestampNs stamp, bool compute_global,
                                    const HfNetLoopDetector& detector, LoopKeyframeFeatures* out) {
  HfNetRawOutput raw;
  if (!out || !InferWithOptions(image, &raw, compute_global))
    return false;
  *out = detector.PostProcess(0, stamp, image.cols, image.rows, raw);
  return true;
}

HfNetLoopDetector::HfNetLoopDetector(const HfNetPostProcConfig& config) : config_(config) {}

LoopKeyframeFeatures HfNetLoopDetector::PostProcess(FrameId frame_id, TimestampNs timestamp_ns,
                                                    int orig_width, int orig_height,
                                                    const HfNetRawOutput& raw,
                                                    std::span<const float> local_hwc) const {
  LoopKeyframeFeatures out;
  out.frame_id = frame_id;
  out.timestamp_ns = timestamp_ns;
  out.descriptor_type = DescriptorType::kHfNet;

  // 1. L2-normalize global descriptor (NetVLAD 4096-D vector).
  if (!raw.global_desc_raw.empty()) {
    out.global_descriptor = Eigen::Map<const Eigen::VectorXf>(
        raw.global_desc_raw.data(), static_cast<Eigen::Index>(raw.global_desc_raw.size()));
    const float norm = out.global_descriptor.norm();
    if (norm > 1e-6F) {
      out.global_descriptor /= norm;
    }
  }

  // 2. Softmax over 65 channels (64 spatial cells + 1 dustbin) -> 8x8 DepthToSpace heatmap.
  const int gw = raw.grid_w;
  const int gh = raw.grid_h;
  const int net_w = gw * 8;
  const int net_h = gh * 8;
  const size_t expected_logits = static_cast<size_t>(65 * gh * gw);
  const int spatial_stride = gh * gw;
  std::vector<float> decoded;
  std::span<const float> heatmap;
  if (raw.score_map.size() == static_cast<size_t>(net_h * net_w)) {
    heatmap = raw.score_map;
  } else {
    if (raw.score_logits.size() < expected_logits) {
      return out;
    }

    decoded.assign(static_cast<size_t>(net_h * net_w), 0.0F);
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
          decoded[static_cast<size_t>(py * net_w + px)] = probs[c] * inv_sum;
        }
      }
    }
    heatmap = decoded;
  }

  // 3. Border masking + adaptive threshold + greedy NMS + Top-K selection.
  struct RawKp {
    int x = 0;
    int y = 0;
    float score = 0.0F;
  };
  const int border = config_.border_margin_px;
  const int r = config_.nms_radius_px;
  const int target_min_kps = std::min(config_.max_keypoints, 200);

  auto select_with_threshold = [&](float thresh) {
    std::vector<RawKp> cands;
    for (int y = border; y < net_h - border; ++y) {
      for (int x = border; x < net_w - border; ++x) {
        const float s = heatmap[static_cast<size_t>(y * net_w + x)];
        if (s >= thresh) {
          cands.push_back({x, y, s});
        }
      }
    }
    std::ranges::sort(cands, [](const RawKp& a, const RawKp& b) { return a.score > b.score; });

    std::vector<uint8_t> suppressed(static_cast<size_t>(net_h * net_w), 0);
    std::vector<RawKp> out_kept;
    out_kept.reserve(static_cast<size_t>(config_.max_keypoints));
    for (const auto& kp : cands) {
      if (static_cast<int>(out_kept.size()) >= config_.max_keypoints) {
        break;
      }
      if (suppressed[static_cast<size_t>(kp.y * net_w + kp.x)] != 0) {
        continue;
      }
      out_kept.push_back(kp);
      const int y0 = std::max(0, kp.y - r);
      const int y1 = std::min(net_h - 1, kp.y + r);
      const int x0 = std::max(0, kp.x - r);
      const int x1 = std::min(net_w - 1, kp.x + r);
      for (int yy = y0; yy <= y1; ++yy) {
        for (int xx = x0; xx <= x1; ++xx) {
          suppressed[static_cast<size_t>(yy * net_w + xx)] = 1;
        }
      }
    }
    return out_kept;
  };

  std::vector<RawKp> kept = select_with_threshold(config_.score_threshold);
  // Low-texture fallback (e.g. close-range desk/wall) so shared HF-Net loop closure
  // still gets rich coverage without sacrificing NMS spacing or real-peak priority.
  if (static_cast<int>(kept.size()) < target_min_kps && config_.score_threshold > 0.005F) {
    kept = select_with_threshold(0.005F);
  }
  if (static_cast<int>(kept.size()) < std::min(config_.max_keypoints, 140) &&
      config_.score_threshold > 0.002F) {
    kept = select_with_threshold(0.002F);
  }

  // 4. Rescale keypoints to original resolution & bilinearly sample L2-normalized local
  // descriptors.
  const double sx = static_cast<double>(orig_width) / static_cast<double>(net_w);
  const double sy = static_cast<double>(orig_height) / static_cast<double>(net_h);
  const int dim = raw.local_dim;
  const bool interleaved = !local_hwc.empty();
  const auto data = interleaved ? local_hwc : std::span<const float>(raw.local_desc_map);
  const bool has_desc = dim > 0 && data.size() >= static_cast<size_t>(dim) * spatial_stride;
  const size_t cell_stride = interleaved ? dim : 1;
  const size_t channel_stride = interleaved ? 1 : spatial_stride;

  out.keypoints_px.reserve(kept.size());
  out.scores.reserve(kept.size());
  if (has_desc && !kept.empty()) {
    out.local_descriptors.resize(dim, static_cast<Eigen::Index>(kept.size()));
  }

  for (size_t i = 0; i < kept.size(); ++i) {
    out.keypoints_px.emplace_back((static_cast<double>(kept[i].x) + 0.5) * sx,
                                  (static_cast<double>(kept[i].y) + 0.5) * sy);
    out.scores.push_back(kept[i].score);

    if (has_desc) {
      const float fx_full = (static_cast<float>(kept[i].x) + 0.5F) / 8.0F - 0.5F;
      const float fy_full = (static_cast<float>(kept[i].y) + 0.5F) / 8.0F - 0.5F;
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

      const float* a = data.data() + cell_stride * (y0 * gw + x0);
      const float* b = data.data() + cell_stride * (y0 * gw + x1);
      const float* c = data.data() + cell_stride * (y1 * gw + x0);
      const float* d = data.data() + cell_stride * (y1 * gw + x1);
      auto desc = out.local_descriptors.col(static_cast<Eigen::Index>(i));
      for (int channel = 0; channel < dim; ++channel) {
        const size_t k = channel * channel_stride;
        desc(channel) = w00 * a[k] + w10 * b[k] + w01 * c[k] + w11 * d[k];
      }
      const float dnorm = desc.norm();
      if (dnorm > 1e-6F) {
        desc /= dnorm;
      }
    }
  }

  return out;
}

void HfNetLoopDetector::AddKeyframe(LoopKeyframeFeatures kf) {
  database_.push_back(std::move(kf));
  if (config_.max_database_frames && database_.size() > config_.max_database_frames)
    database_.pop_front();
}

const LoopKeyframeFeatures* HfNetLoopDetector::Find(FrameId id) const {
  auto it = std::find_if(database_.rbegin(), database_.rend(),
                         [id](const auto& frame) { return frame.frame_id == id; });
  return it == database_.rend() ? nullptr : &*it;
}

std::vector<std::pair<int, int>> HfNetLoopDetector::MatchLocalDescriptors(
    const Eigen::MatrixXf& desc_a, const Eigen::MatrixXf& desc_b) const {
  std::vector<std::pair<int, int>> matches;
  if (desc_a.cols() == 0 || desc_b.cols() == 0 || desc_a.rows() != desc_b.rows()) {
    return matches;
  }

  // Cosine similarity matrix S = A^T * B (since descriptors are column-wise L2-normalized).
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
    // Convert cosine similarity to Euclidean distance squared: d^2 = 2 - 2*s.
    const float d1 = std::sqrt(std::max(0.0F, 2.0F - 2.0F * best1));
    const float d2 = std::sqrt(std::max(1e-6F, 2.0F - 2.0F * best2));
    if (best_j >= 0 && (nb == 1 || d1 < config_.ratio_test_thresh * d2)) {
      best_b_for_a[static_cast<size_t>(i)] = best_j;
    }
  }

  // Mutual nearest-neighbor verification.
  for (int i = 0; i < na; ++i) {
    const int j = best_b_for_a[static_cast<size_t>(i)];
    if (j < 0)
      continue;
    int best_i_for_j = -1;
    float best_s = -2.0F;
    for (int ii = 0; ii < na; ++ii) {
      if (sim(ii, j) > best_s) {
        best_s = sim(ii, j);
        best_i_for_j = ii;
      }
    }
    if (best_i_for_j == i) {
      matches.emplace_back(i, j);
    }
  }

  return matches;
}

std::vector<LoopMatchCandidate> HfNetLoopDetector::QueryLoop(const LoopKeyframeFeatures& query,
                                                             int top_k) const {
  std::vector<LoopMatchCandidate> results;
  if (query.global_descriptor.size() == 0 || database_.empty()) {
    return results;
  }

  struct GlobalScore {
    size_t db_idx = 0;
    float sim = -1.0F;
  };
  std::vector<GlobalScore> scores;
  scores.reserve(database_.size());

  for (size_t i = 0; i < database_.size(); ++i) {
    const auto& cand = database_[i];
    if (query.frame_id <= cand.frame_id + static_cast<FrameId>(config_.min_frame_gap)) {
      continue;
    }
    if (cand.descriptor_type != query.descriptor_type) {
      continue;
    }
    if (cand.global_descriptor.size() != query.global_descriptor.size()) {
      continue;
    }
    const float s = query.global_descriptor.dot(cand.global_descriptor);
    if (s >= config_.min_global_similarity) {
      scores.push_back({i, s});
    }
  }

  std::ranges::sort(scores,
                    [](const GlobalScore& a, const GlobalScore& b) { return a.sim > b.sim; });

  const int limit = std::min(top_k, static_cast<int>(scores.size()));
  for (int k = 0; k < limit; ++k) {
    const auto& db_kf = database_[scores[static_cast<size_t>(k)].db_idx];
    auto local_matches = MatchLocalDescriptors(query.local_descriptors, db_kf.local_descriptors);
    if (static_cast<int>(local_matches.size()) >= config_.min_local_matches) {
      LoopMatchCandidate cand;
      cand.query_frame_id = query.frame_id;
      cand.match_frame_id = db_kf.frame_id;
      cand.global_similarity = scores[static_cast<size_t>(k)].sim;
      cand.local_matches = std::move(local_matches);
      results.push_back(std::move(cand));
    }
  }

  return results;
}

}  // namespace r680_vio
