#pragma once

#include <functional>
#include <memory>
#include <opencv2/core/mat.hpp>
#include <vector>

#include "r680_vio/common/camera_model.hpp"
#include "r680_vio/common/config.hpp"
#include "r680_vio/common/types.hpp"
#include "r680_vio/loop/feature_net.hpp"

namespace r680_vio {

bool TriangulateRayPair(const CameraModel& cam_l, const CameraModel& cam_r, const SE3d& t_c1_c0,
                        const Vec2d& uv_l, const Vec2d& uv_r, double max_depth_m, Vec3d* p_c0_out);

struct LocalFeatureConfig {
  int max_keypoints = 320;
  float ratio_test_thresh = 0.78F;
  float min_cosine_sim = 0.55F;
  double stereo_epipolar_px = 3.0;
  double max_stereo_depth_m = 25.0;
  double clahe_clip_limit = 2.5;
};

// Zero-weight, illumination-invariant CPU local+global feature extractor (CLAHE + ORB 256-D
// unit-normalized signed descriptors + 1024-D 2x2 Spatial-VLAD global descriptor).
// Produces the exact same LoopKeyframeFeatures representation as HF-Net so:
//   - RDK-X5 BPU (hbDNN HF-Net) / Orin NX (TensorRT HF-Net) / CPU fallback share one pipeline.
class CpuOrbFeatureExtractor {
 public:
  explicit CpuOrbFeatureExtractor(const LocalFeatureConfig& config = LocalFeatureConfig{});

  // Extracts 2D keypoints, column-normalized 256-D local descriptors, and 1024-D global descriptor.
  [[nodiscard]] LoopKeyframeFeatures Extract(FrameId frame_id, TimestampNs timestamp_ns,
                                             const cv::Mat& left_gray) const;

  // Extracts left features AND stereo-triangulates 3D camera points using right_gray epipolar
  // ORB matching (populates keypoints_3d_cam and has_3d for 3D-2D PnP loop verification).
  [[nodiscard]] LoopKeyframeFeatures ExtractWithStereo(FrameId frame_id, TimestampNs timestamp_ns,
                                                       const cv::Mat& left_gray,
                                                       const cv::Mat& right_gray,
                                                       const CameraModel& cam_left,
                                                       const CameraModel& cam_right,
                                                       const SE3d& t_c1_c0) const;

 private:
  LocalFeatureConfig config_;
};

// Factor-VIO style hybrid local-feature matcher for the VIO frontend:
// Recovers FeatureId continuity across sudden lighting flips, white flashes, severe motion blur,
// or aggressive rotations where KLT surviving tracks drop sharply.
// Works seamlessly with both HF-Net 256-D neural descriptors and CpuOrbFeatureExtractor.
class HybridLocalFeatureMatcher {
 public:
  HybridLocalFeatureMatcher(const LocalFeatureConfig& config, const CameraIntrinsics& left_cam);

  // Matches prev_feats -> curr_feats via mutual-NN + ratio test + gyro-derotated bearing RANSAC,
  // and appends recovered TrackedFeatures (carrying original FeatureIds from prev_klt_features
  // when matched within `snap_radius_px`) into `curr_klt_features` without duplicating already
  // tracked IDs or crowding existing pixels.
  int RecoverLostTracks(const LoopKeyframeFeatures& prev_feats,
                        const LoopKeyframeFeatures& curr_feats,
                        const std::vector<TrackedFeature>& prev_klt_features,
                        const SO3d& r_c_curr_prev, double min_feature_dist_px, int max_features,
                        std::vector<TrackedFeature>* curr_klt_features,
                        const std::function<bool(const Vec2d&, Vec2d*)>& refine = {}) const;

 private:
  LocalFeatureConfig config_;
  std::unique_ptr<CameraModel> cam_left_;
};

}  // namespace r680_vio
