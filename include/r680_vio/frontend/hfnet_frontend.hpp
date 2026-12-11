#pragma once

#include <Eigen/Core>
#include <memory>
#include <opencv2/core/mat.hpp>
#include <vector>

#include "r680_vio/common/camera_model.hpp"
#include "r680_vio/common/config.hpp"
#include "r680_vio/common/types.hpp"
#include "r680_vio/frontend/feature_frontend.hpp"
#include "r680_vio/loop/feature_net.hpp"

namespace r680_vio {

// HF-Net primary stereo visual frontend implementing IFeatureFrontend:
// - Per-frame left-eye HF-Net inference with grid-partitioned NMS (uniform spatial coverage)
// - Gyro-predicted search window + 256-D cosine MNN + Lowe ratio test + RANSAC outlier rejection
// - Optional subpixel photometric refinement (mean-normalized IC-KLT seeded from raw match)
// - Two configurable stereo modes:
//     Option A (kLeftHfNetRightKlt): left HF-Net keypoints + right KLT along epipolar line
//     Option B (kDualHfNet): dual-eye HF-Net inference + epipolar-gated descriptor matching
// - Consecutive refined pixel velocity differencing for online td estimation
// - Keyframe-only NetVLAD + 3D stereo descriptor emission for shared loop closure
class HfNetPrimaryFrontend final : public IFeatureFrontend {
 public:
  HfNetPrimaryFrontend(const OpticalFlowConfig& config, const StereoRigConfig& rig,
                       std::shared_ptr<INeuralFeatureBackend> backend,
                       int min_startup_stereo = SafetyGuardConfig{}.min_visual_features);

  [[nodiscard]] OpticalFlowResult ProcessFrame(
      const StereoFrame& frame, const SO3d& r_c_curr_prev = SO3d(),
      const LoopKeyframeFeatures* curr_local_feats = nullptr,
      const Vec3d* endpoint_gyro_delta_c0 = nullptr) override;

  [[nodiscard]] bool HasNeuralBackend() const override { return neural_backend_ != nullptr; }
  [[nodiscard]] NeuralInferenceStats InferenceStats() const override { return inference_stats_; }
  [[nodiscard]] LoopKeyframeFeatures NeuralStereoFeatures(FrameId id,
                                                          TimestampNs timestamp_ns) override;
  void Reset() override;

 private:
  struct DetectedKeypoint {
    Vec2d uv = Vec2d::Zero();
    float score = 0.0F;
    Eigen::VectorXf desc;  // L2-normalized local descriptor (256-D)
  };

  struct PrevTrackState {
    TrackedFeature feat;
    Eigen::VectorXf desc;
  };

  void BuildPyramid(const cv::Mat& img, std::vector<cv::Mat>* pyr) const;

  [[nodiscard]] bool TrackPatchLevel(const cv::Mat& prev_img, const cv::Mat& curr_img,
                                     const Vec2d& prev_uv, Vec2d* curr_uv) const;

  [[nodiscard]] bool TrackPatch(const std::vector<cv::Mat>& prev_pyr,
                                const std::vector<cv::Mat>& curr_pyr, const Vec2d& prev_uv,
                                Vec2d* curr_uv, int max_level = -1) const;

  [[nodiscard]] double EpipolarErrorPx(const Vec2d& uv_left, const Vec2d& uv_right) const;
  [[nodiscard]] Vec2d RightPatchPixel(const Vec2d& pixel, cv::Size image_size) const;

  [[nodiscard]] std::vector<DetectedKeypoint> ExtractGridKeypoints(const HfNetRawOutput& raw,
                                                                   int orig_width, int orig_height,
                                                                   int max_count) const;

  void MatchStereoKlt(const std::vector<cv::Mat>& left_pyr, const std::vector<cv::Mat>& right_pyr,
                      std::vector<TrackedFeature>* features, int* num_stereo) const;

  void MatchStereoDualHfNet(const std::vector<cv::Mat>& left_pyr,
                            const std::vector<cv::Mat>& right_pyr,
                            const std::vector<Eigen::VectorXf>& left_descs,
                            const std::vector<DetectedKeypoint>& right_kps,
                            std::vector<TrackedFeature>* features, int* num_stereo) const;

  void RecoverStereoDepth(const std::vector<cv::Mat>& left_pyr,
                          const std::vector<cv::Mat>& right_pyr, OpticalFlowResult* result) const;

  OpticalFlowConfig config_;
  int min_startup_stereo_;
  std::shared_ptr<INeuralFeatureBackend> neural_backend_;
  NeuralInferenceStats inference_stats_;

  SE3d t_c1_c0_;
  bool half_turn_right_patches_;
  bool has_nominal_stereo_seed_ = false;
  Mat3d essential_c1_c0_;
  std::unique_ptr<CameraModel> cam_left_;
  std::unique_ptr<CameraModel> cam_right_;

  TimestampNs prev_timestamp_ns_ = 0;
  std::vector<cv::Mat> prev_left_pyr_;
  std::vector<cv::Mat> prev_right_pyr_;
  std::vector<PrevTrackState> prev_tracks_;
  std::vector<DetectedKeypoint> last_left_pool_;
  std::vector<float> last_global_desc_raw_;
  FeatureId next_feature_id_ = 1;
};

}  // namespace r680_vio
