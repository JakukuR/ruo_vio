#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <deque>
#include <memory>
#include <opencv2/core/mat.hpp>
#include <span>
#include <vector>

#include "r680_vio/common/types.hpp"

namespace r680_vio {

// Raw convolutional head outputs from HF-Net (split cleanly at the Conv boundary so
// TensorRT on Orin NX and Horizon hbDNN INT8/INT16 on RDK-X5 share the exact same
// C++ post-processor without NetVLAD/NMS quantization degradation).
struct HfNetRawOutput {
  int input_width = 320;
  int input_height = 200;
  int grid_w = 40;  // input_width / 8
  int grid_h = 25;  // input_height / 8

  // 65-channel semi-dense keypoint logits (64 spatial sub-cells + 1 dustbin), layout [65, grid_h,
  // grid_w]
  std::vector<float> score_logits;
  // Optional decoded detector scores at network input resolution.
  std::vector<float> score_map;

  // Dense local descriptor map, layout [local_dim, grid_h, grid_w]
  int local_dim = 256;
  std::vector<float> local_desc_map;

  // Global descriptor (either direct NetVLAD vector or raw VLAD feature + soft assignment)
  int global_dim = 4096;
  std::vector<float> global_desc_raw;
};

enum class DescriptorType : uint8_t {
  kNone = 0,
  kHfNet = 1,
  kOrb = 2,
};

struct LoopKeyframeFeatures {
  FrameId frame_id = 0;
  TimestampNs timestamp_ns = 0;
  DescriptorType descriptor_type = DescriptorType::kNone;
  Eigen::VectorXf global_descriptor;    // L2-normalized global vector
  std::vector<Vec2d> keypoints_px;      // In original image coordinates
  std::vector<FeatureId> feature_ids;   // Optional tracked feature IDs (0 if unassociated)
  std::vector<Vec3d> keypoints_3d_cam;  // Optional stereo-triangulated 3D points in left cam
  std::vector<uint8_t> has_3d;          // 1 if keypoints_3d_cam[i] is valid
  std::vector<float> scores;
  Eigen::MatrixXf local_descriptors;  // [local_dim x N], column-wise L2-normalized
};

struct LoopMatchCandidate {
  FrameId query_frame_id = 0;
  FrameId match_frame_id = 0;
  float global_similarity = 0.0F;
  std::vector<std::pair<int, int>> local_matches;  // (query_idx, match_idx)
};

class HfNetLoopDetector;

// Portable neural inference backend interface:
// - Orin NX: TensorRT FP16 implementation
// - RDK-X5: Horizon hbDNN INT8/INT16 implementation
class INeuralFeatureBackend {
 public:
  virtual ~INeuralFeatureBackend() = default;
  [[nodiscard]] virtual bool HasGlobalHead() const { return true; }
  [[nodiscard]] virtual bool Infer(const cv::Mat& gray_image, HfNetRawOutput* raw_out) = 0;
  [[nodiscard]] virtual bool InferWithOptions(const cv::Mat& gray_image, HfNetRawOutput* raw_out,
                                              bool /*compute_global*/) {
    return Infer(gray_image, raw_out);
  }
  // Synchronous. Backends may sample native tensors while they are alive.
  // Only the selected features escape the call.
  [[nodiscard]] virtual bool Detect(const cv::Mat& image, TimestampNs stamp, bool compute_global,
                                    const HfNetLoopDetector& detector, LoopKeyframeFeatures* out);
};

struct HfNetPostProcConfig {
  float score_threshold = 0.015F;
  int nms_radius_px = 4;
  int border_margin_px = 4;
  int max_keypoints = 400;
  float ratio_test_thresh = 0.80F;
  float min_global_similarity = 0.0F;
  int min_local_matches = 20;
  int min_frame_gap = 20;
  size_t max_database_frames = 0;  // Zero preserves the full history.
};

// Pure C++ HF-Net post-processor & lightweight Top-K loop retriever.
class HfNetLoopDetector {
 public:
  explicit HfNetLoopDetector(const HfNetPostProcConfig& config);

  // Converts raw Conv-head tensors into L2-normalized global descriptor + NMS keypoints + local
  // descriptors.
  // If supplied, local_hwc replaces raw.local_desc_map for this call only.
  [[nodiscard]] LoopKeyframeFeatures PostProcess(FrameId frame_id, TimestampNs timestamp_ns,
                                                 int orig_width, int orig_height,
                                                 const HfNetRawOutput& raw,
                                                 std::span<const float> local_hwc = {}) const;

  void AddKeyframe(LoopKeyframeFeatures kf);
  // Pointer is valid until the next database modification.
  [[nodiscard]] const LoopKeyframeFeatures* Find(FrameId id) const;
  void Reset() { database_.clear(); }

  // Queries Top-K global candidates and verifies via mutual NN + Lowe ratio test on local
  // descriptors.
  [[nodiscard]] std::vector<LoopMatchCandidate> QueryLoop(const LoopKeyframeFeatures& query,
                                                          int top_k = 3) const;

  // Helper: mutual nearest-neighbor local descriptor matching with ratio test.
  [[nodiscard]] std::vector<std::pair<int, int>> MatchLocalDescriptors(
      const Eigen::MatrixXf& desc_a, const Eigen::MatrixXf& desc_b) const;

  [[nodiscard]] size_t DatabaseSize() const noexcept { return database_.size(); }

 private:
  HfNetPostProcConfig config_;
  std::deque<LoopKeyframeFeatures> database_;
};

}  // namespace r680_vio
