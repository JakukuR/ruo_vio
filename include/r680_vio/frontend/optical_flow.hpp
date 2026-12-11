#pragma once

#include <array>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <opencv2/core/mat.hpp>
#include <optional>
#include <thread>
#include <unordered_map>
#include <vector>

#include "r680_vio/common/camera_model.hpp"
#include "r680_vio/common/config.hpp"
#include "r680_vio/common/types.hpp"
#include "r680_vio/frontend/feature_frontend.hpp"
#include "r680_vio/frontend/local_feature_matcher.hpp"
#include "r680_vio/loop/feature_net.hpp"

namespace r680_vio {

// Basalt-inspired pyramidal Inverse-Compositional KLT optical flow frontend with optional
// Factor-VIO style hybrid local-descriptor track recovery (HF-Net or CLAHE+ORB fallback):
// - Mean-normalized 5x5 patch residuals (exposure/gain invariant)
// - Forward-backward consistency + RANSAC geometric outlier rejection
// - Left-to-right stereo optical flow with epipolar + ZNCC check
// - Grid-partitioned corner replenishment (uniform spatial distribution)
class PyramidalOpticalFlow : public IFeatureFrontend {
 public:
  PyramidalOpticalFlow(const OpticalFlowConfig& config, const StereoRigConfig& rig,
                       std::shared_ptr<INeuralFeatureBackend> backend = nullptr,
                       int min_startup_stereo = SafetyGuardConfig{}.min_visual_features);
  ~PyramidalOpticalFlow() override;
  [[nodiscard]] NeuralInferenceStats InferenceStats() const override;
  [[nodiscard]] bool HasNeuralBackend() const override { return neural_backend_ != nullptr; }
  [[nodiscard]] LoopKeyframeFeatures NeuralStereoFeatures(FrameId id,
                                                          TimestampNs timestamp_ns) override;

  // Processes the next synchronized monochrome stereo frame.
  // Optional r_c_curr_prev seeds KLT positions across aggressive angular rates (>300 deg/s).
  // Optional curr_local_feats passes pre-extracted HF-Net/BPU local features for hybrid recovery.
  [[nodiscard]] OpticalFlowResult ProcessFrame(
      const StereoFrame& frame, const SO3d& r_c_curr_prev = SO3d(),
      const LoopKeyframeFeatures* curr_local_feats = nullptr,
      const Vec3d* endpoint_gyro_delta_c0 = nullptr) override;

  // Low-level patch tracker exposed for unit testing.
  [[nodiscard]] bool TrackPatch(const std::vector<cv::Mat>& prev_pyr,
                                const std::vector<cv::Mat>& curr_pyr, const Vec2d& prev_uv,
                                Vec2d* curr_uv, double* mean_abs_res_out = nullptr) const;

  [[nodiscard]] std::optional<HostPatchTemplate> GetHostTemplate(FeatureId id) const override;
  [[nodiscard]] bool MatchHostTemplate(const HostPatchTemplate& tmpl, const cv::Mat& curr_left_gray,
                                       double min_zncc, double max_shift_px, Vec2d* uv,
                                       double* theta, double* zncc_out = nullptr) const override;

  void Reset() override;

 private:
  [[nodiscard]] bool BuildHostTemplate(const cv::Mat& img, const Vec2d& uv,
                                       HostPatchTemplate* out) const;
  [[nodiscard]] bool AlignToHostTemplate(const HostPatchTemplate& tmpl, const cv::Mat& curr_img,
                                         double min_zncc, double max_shift_px, Vec2d* uv,
                                         double* theta, double* zncc_out = nullptr,
                                         double* mean_abs_res_out = nullptr) const;

  void BuildPyramid(const cv::Mat& img, std::vector<cv::Mat>* pyr) const;

  [[nodiscard]] bool TrackPatchLevel(const cv::Mat& prev_img, const cv::Mat& curr_img,
                                     const Vec2d& prev_uv, Vec2d* curr_uv,
                                     double* mean_abs_res_out = nullptr) const;

  void MatchStereo(const std::vector<cv::Mat>& left_pyr, const std::vector<cv::Mat>& right_pyr,
                   std::vector<TrackedFeature>* features, int* num_stereo,
                   OpticalFlowResult* stats = nullptr) const;

  [[nodiscard]] Vec2d RightPatchPixel(const Vec2d& pixel, cv::Size image_size) const;
  void RecoverStereoDepth(const std::vector<cv::Mat>& left_pyr,
                          const std::vector<cv::Mat>& right_pyr, OpticalFlowResult* result,
                          int max_recovered = 70, double min_coarse_zncc = 0.80) const;

  void DetectNewFeatures(const cv::Mat& left_img, std::vector<TrackedFeature>* features,
                         int* num_added);

  [[nodiscard]] double EpipolarErrorPx(const Vec2d& uv_left, const Vec2d& uv_right) const;

  OpticalFlowConfig config_;
  int min_startup_stereo_;
  NeuralInferenceStats inference_stats_;
  std::shared_ptr<INeuralFeatureBackend> neural_backend_;
  HfNetLoopDetector postprocessor_{[] {
    HfNetPostProcConfig cfg;
    cfg.score_threshold = 0.010F;
    cfg.nms_radius_px = 3;
    cfg.max_keypoints = 400;
    return cfg;
  }()};
  TimestampNs prev_timestamp_ns_ = 0;
  double prev_exposure_time_s_ = 0.0;
  double prev_left_mean_ = 0.0;
  std::vector<cv::Mat> prev_right_pyr_;
  LoopKeyframeFeatures ExtractNeural(const cv::Mat& image, TimestampNs timestamp_ns);
  SE3d t_c1_c0_;  // Left camera in right camera frame
  bool half_turn_right_patches_;
  bool has_nominal_stereo_seed_ = false;
  Mat3d essential_c1_c0_;
  std::unique_ptr<CameraModel> cam_left_;
  std::unique_ptr<CameraModel> cam_right_;
  std::unique_ptr<CpuOrbFeatureExtractor> local_extractor_;
  std::unique_ptr<HybridLocalFeatureMatcher> hybrid_matcher_;

  std::vector<cv::Mat> prev_left_pyr_;
  std::optional<LoopKeyframeFeatures> prev_local_feats_;
  std::vector<TrackedFeature> prev_features_;
  std::unordered_map<FeatureId, HostPatchTemplate> host_templates_;
  FeatureId next_feature_id_ = 1;
  uint64_t frame_counter_ = 0;

  // Priority 1 & 3: Asynchronous HF-Net worker thread + KLT pyramid-history alignment.
  struct RecentFrameEntry {
    TimestampNs timestamp_ns = 0;
    std::vector<cv::Mat> left_pyr;
    SO3d r_c_curr_prev;  // Rotation from previous frame to this frame
  };
  void AsyncWorkerLoop(std::stop_token stoken);
  void SubmitAsyncInference(const cv::Mat& left_gray, TimestampNs timestamp_ns);
  [[nodiscard]] bool AlignAsyncFeaturesToCurrent(const LoopKeyframeFeatures& src,
                                                 TimestampNs src_ts,
                                                 const std::vector<cv::Mat>& curr_left_pyr,
                                                 const SO3d& curr_r_c_curr_prev,
                                                 TimestampNs curr_ts,
                                                 LoopKeyframeFeatures* out,
                                                 bool* dropped_stale) const;

  mutable std::mutex neural_mutex_;
  mutable std::mutex async_mutex_;
  std::condition_variable_any async_cv_;
  cv::Mat pending_async_img_;
  TimestampNs pending_async_ts_ = 0;
  bool has_pending_async_ = false;
  bool async_busy_ = false;
  std::optional<LoopKeyframeFeatures> completed_async_feats_;
  TimestampNs completed_async_ts_ = 0;
  TimestampNs last_consumed_async_ts_ = 0;
  std::deque<RecentFrameEntry> recent_frames_;
  std::jthread async_worker_;
};

}  // namespace r680_vio
