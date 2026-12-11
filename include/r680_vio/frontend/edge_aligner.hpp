#pragma once

#include <Eigen/Core>
#include <memory>
#include <opencv2/core/mat.hpp>
#include <span>
#include <vector>

#include "r680_vio/common/camera_model.hpp"
#include "r680_vio/common/config.hpp"
#include "r680_vio/common/types.hpp"

namespace r680_vio {

struct EdgeAlignmentResult {
  bool converged = false;
  SE3d t_target_ref;  // Reference camera frame expressed in target camera frame
  Mat6d covariance = Mat6d::Identity() * 1e-2;
  double mean_dt_error_px = 0.0;
  int num_inliers = 0;
  int iterations = 0;
  double elapsed_ms = 0.0;
};

// Direct Edge Alignment via Multi-Scale Truncated Distance Transform & Sub-gradient LM
// (inspired by Kuse & Shen, ICRA 2016 / Edge-VI Fusion).
// Naturally invariant to dynamic lighting, abrupt light switching, local shadows, and
// contrast polarity flips because optimization operates on geometric edge distance fields
// rather than raw photometric intensities.
bool EdgeSqrtInformation(const EdgeAlignmentResult& result, const SE3d& t_b_c,
                         const EdgeAlignerConfig& config, Mat6d* sqrt_info);

class DirectEdgeAligner {
 public:
  struct DistanceFieldLevel {
    cv::Mat edge_mask;  // CV_8UC1 (255 on edges, 0 elsewhere)
    cv::Mat dt;         // CV_32FC1 truncated Euclidean distance transform
    cv::Mat dt_dx;      // CV_32FC1 spatial x-gradient of DT
    cv::Mat dt_dy;      // CV_32FC1 spatial y-gradient of DT
    std::unique_ptr<CameraModel> camera;
  };

  DirectEdgeAligner(const EdgeAlignerConfig& config, const CameraIntrinsics& camera_intrinsics);

  // Builds multi-scale edge maps + truncated Euclidean distance transforms for a target frame.
  [[nodiscard]] std::vector<DistanceFieldLevel> BuildDistancePyramid(
      const cv::Mat& gray_image) const;

  // Extracts illumination-invariant binary edge mask using adaptive gradient thresholding + Canny.
  [[nodiscard]] cv::Mat ExtractEdges(const cv::Mat& gray_image) const;

  // Extracts 3D structural edge points (in left camera frame) from a synchronized stereo pair
  // using epipolar inverse-depth ZNCC search gated by right-image edges (no rectification needed).
  // Optional exclude_points masks out pixels around tracked point features (F8 deduplication).
  [[nodiscard]] std::vector<Vec3d> ExtractStereoEdgePoints(
      const cv::Mat& left_gray, const cv::Mat& right_gray, const CameraModel& cam_left,
      const CameraModel& cam_right, const SE3d& t_c1_c0, int max_points = 360,
      std::span<const Vec2d> exclude_points = {}) const;

  // Aligns a set of 3D edge points (expressed in reference camera frame) against target_gray.
  [[nodiscard]] EdgeAlignmentResult Align(std::span<const Vec3d> ref_edge_points_3d,
                                          const cv::Mat& target_gray,
                                          const SE3d& t_target_ref_init) const;

  // Aligns against a precomputed distance pyramid (zero redundant DT work when aligning multiple
  // hypotheses or reusing the pyramid inside a sliding window).
  [[nodiscard]] EdgeAlignmentResult AlignToPyramid(std::span<const Vec3d> ref_edge_points_3d,
                                                   std::span<const DistanceFieldLevel> target_pyr,
                                                   const SE3d& t_target_ref_init) const;

 private:
  [[nodiscard]] static CameraIntrinsics ScaleIntrinsics(const CameraIntrinsics& base, int level);

  EdgeAlignerConfig config_;
  CameraIntrinsics base_intrinsics_;
};

}  // namespace r680_vio
