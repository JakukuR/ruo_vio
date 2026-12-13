#pragma once

#include <array>
#include <cstddef>
#include <optional>

#include "r680_vio/common/types.hpp"
#include "r680_vio/loop/feature_net.hpp"

namespace r680_vio {

struct HostPatchTemplate {
  static constexpr int kMaxPatchRadius = 4;
  static constexpr int kMaxPatchPixels = (2 * kMaxPatchRadius + 1) * (2 * kMaxPatchRadius + 1);
  int radius = 2;
  int num_pixels = 25;
  Vec2d birth_uv = Vec2d::Zero();
  double last_theta = 0.0;
  std::array<double, kMaxPatchPixels> tmpl{};
  std::array<double, kMaxPatchPixels> tmpl_zm{};
  double tmpl_zm_norm = 0.0;
  std::array<double, kMaxPatchPixels> jx{};
  std::array<double, kMaxPatchPixels> jy{};
  std::array<double, kMaxPatchPixels> jth{};
  Mat3d h_se2_inv = Mat3d::Zero();
  bool se2_well_conditioned = false;
  Mat2d h_tt_inv = Mat2d::Zero();
  bool valid = false;
};

struct NeuralInferenceStats {
  size_t successful = 0;
  size_t failed = 0;
};

// Unified stereo visual frontend interface consumed by StereoInertialVio.
// Both KLT and HF-Net primary frontends emit the exact same OpticalFlowResult contract
// (feature IDs, left/right pixels, pixel velocities, quality scores, and telemetry) so the
// sliding-window backend and its parameters stay 100% identical in A/B comparisons.
class IFeatureFrontend {
 public:
  virtual ~IFeatureFrontend() = default;

  [[nodiscard]] virtual OpticalFlowResult ProcessFrame(
      const StereoFrame& frame, const SO3d& r_c_curr_prev = SO3d(),
      const LoopKeyframeFeatures* curr_local_feats = nullptr,
      const Vec3d* endpoint_gyro_delta_c0 = nullptr) = 0;

  [[nodiscard]] virtual bool HasNeuralBackend() const = 0;
  [[nodiscard]] virtual NeuralInferenceStats InferenceStats() const = 0;
  [[nodiscard]] virtual LoopKeyframeFeatures NeuralStereoFeatures(FrameId id,
                                                                  TimestampNs timestamp_ns) = 0;
  // Optional birth-frame template export & SE(2) matching for short-term local map micro-loops.
  [[nodiscard]] virtual std::optional<HostPatchTemplate> GetHostTemplate(FeatureId /*id*/) const {
    return std::nullopt;
  }
  [[nodiscard]] virtual bool MatchHostTemplate(const HostPatchTemplate& /*tmpl*/,
                                               const cv::Mat& /*curr_left_gray*/,
                                               double /*min_zncc*/, double /*max_shift_px*/,
                                               Vec2d* /*uv*/, double* /*theta*/,
                                               double* /*zncc_out*/ = nullptr) const {
    return false;
  }
  // Translation of the previous left camera origin in the current camera frame.
  // The velocity prediction seeds matching. The optional integrated shift
  // tests residuals only, without inserting a second IMU factor.
  virtual void SetTranslationPrediction(std::optional<Vec3d> /*prediction*/) {}
  virtual void SetTranslationPrediction(std::optional<Vec3d> prediction,
                                        std::optional<Vec3d> /*integrated*/) {
    SetTranslationPrediction(prediction);
  }
  [[nodiscard]] virtual size_t MotionRejections() const { return 0; }
  virtual void Reset() = 0;
};

}  // namespace r680_vio
