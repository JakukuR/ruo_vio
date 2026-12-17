#pragma once

#include <string>
#include <vector>

#include "r680_vio/common/types.hpp"

namespace r680_vio {

enum class CameraModelType : uint8_t {
  kPinholeRadTan = 0,  // Handles both 4-param plumb_bob and 8-param rational_polynomial
  kDoubleSphere = 1,
  kKannalaBrandt4 = 2,  // ROS equidistant fisheye [k1, k2, k3, k4]
};

struct CameraIntrinsics {
  CameraModelType model = CameraModelType::kPinholeRadTan;
  int width = 640;
  int height = 400;
  double fx = 380.0;
  double fy = 380.0;
  double cx = 320.0;
  double cy = 200.0;
  // PinholeRadTan: [k1, k2, p1, p2]
  // DoubleSphere:  [xi, alpha]
  std::vector<double> distortion;
  // Rolling-shutter readout time per image row in seconds (0.0 = global shutter).
  double line_readout_time_s = 0.0;
  // Fraction of exposure duration at which hardware frame.timestamp_ns is stamped
  // (0.5 = exposure midpoint [default], 0.0 = start-of-exposure, 1.0 = end-of-exposure).
  double exposure_timestamp_fraction = 0.5;
};

struct StereoRigConfig {
  CameraIntrinsics left;
  CameraIntrinsics right;
  SE3d t_b_c0;  // Left camera in IMU/body frame
  SE3d t_b_c1;  // Right camera in IMU/body frame
  double cam_imu_time_offset_s = 0.0;
};

struct ImuNoiseConfig {
  double gyro_noise_density = 1.7e-4;   // rad / (s * sqrt(Hz))
  double accel_noise_density = 2.0e-3;  // m / (s^2 * sqrt(Hz))
  double gyro_random_walk = 2.0e-5;     // rad / (s^2 * sqrt(Hz))
  double accel_random_walk = 3.0e-3;    // m / (s^3 * sqrt(Hz))
  double nominal_rate_hz = 200.0;
  bool reject_impulses = false;
  bool adaptive_notch = false;
  double adaptive_noise_gain = 0.;  // 0 disables online variance feedback, 1 uses full gain.
  double max_angular_accel_radps2 = 240.;
  double max_jerk_mps3 = 4400.;
  // Integrate the velocity regularizer into position over the same interval.
  bool integrated_velocity_floor = false;
  // Differentiate the actual two-endpoint rule for interval noise propagation.
  bool midpoint_covariance = false;
  // Interpolate exposure endpoints from timestamp-bracketing IMU samples.
  bool interpolate_boundaries = false;
};

enum class FrontendMode : uint8_t {
  kKlt = 0,     // Mean-normalized pyramidal IC-KLT primary frontend (default)
  kHfNet = 1,   // Per-frame HF-Net primary frontend (grid NMS + gyro-window matching)
  kHybrid = 2,  // Periodic/quality-triggered HF-Net re-detection + intermediate KLT tracking (F10)
  kHfDirect = 3,  // HF-Net associations and direct patch matching, including stereo.
};

enum class HfNetStereoMode : uint8_t {
  kLeftHfNetRightKlt = 0,  // Option A: left HF-Net keypoints + right KLT along epipolar line
  kDualHfNet = 1,          // Option B: both eyes run HF-Net + descriptor stereo matching
};

struct OpticalFlowConfig {
  FrontendMode mode = FrontendMode::kKlt;
  HfNetStereoMode hfnet_stereo_mode = HfNetStereoMode::kLeftHfNetRightKlt;
  bool motion_consistency = false;
  double direct_refine_gain = 0.;  // Fraction of the normalized photometric correction.
  double stereo_refine_gain = 0.;  // Independently tune stereo subpixel refinement.
  // Use the same normalized subpixel update for forward and reverse matches.
  bool symmetric_patch_refinement = false;
  bool rotate_direct_host = false;  // Resample the temporal template at accumulated image roll.
  bool patch_covariance = false;
  double observation_noise_gain = 0.;  // Interpolate patch covariance with legacy weighting.
  int direct_interval = 1;  // Maximum interval between left-image descriptor refreshes.
  bool hfnet_subpixel_refine = true;
  double hfnet_search_radius_px = 36.0;
  float hfnet_ratio_thresh = 0.82F;
  float hfnet_min_cos_sim = 0.65F;
  float hfnet_score_threshold = 0.015F;
  int hfnet_intra_threads = 0;  // 0 = auto (2 for hybrid/loop, 4 for hfnet primary); >0 overrides
  int pyramid_levels = 3;
  int patch_half_size = 2;  // 5x5 patch (25 pixels)
  int max_iterations = 10;
  double convergence_eps = 1e-3;
  double fb_threshold_px = 0.5;  // Forward-backward check threshold
  double stereo_epipolar_px = 2.5;
  double stereo_cycle_max_px = 1.0;  // Max L_{t-1}->L_t->R_t vs L_{t-1}->R_{t-1}->R_t discrepancy (<=0 disables)
  bool enable_exposure_comp_klt = true;  // Dual-pass exposure/brightness ratio compensated temporal KLT
  double exposure_comp_min_ratio_diff = 0.08;  // Trigger hardware exposure-ratio pass when |exp_t/exp_{t-1} - 1| exceeds this
  // Basalt-style Host-Frame SE(2) anchored optical flow (eliminates frame-to-frame identity drift).
  bool enable_host_anchored_klt = true;
  int host_anchor_max_iterations = 6;
  double host_anchor_min_zncc = 0.72;
  double host_anchor_max_shift_px = 2.5;
  double host_anchor_max_rot_rad = 1.2;
  int grid_cols = 10;
  int grid_rows = 7;
  int max_features = 150;
  int fast_threshold = 20;
  int min_feature_dist_px = 20;
  // Factor-VIO style hybrid descriptor re-association when KLT surviving tracks drop sharply.
  bool enable_hybrid_frontend = false;
  int hybrid_low_track_threshold = 35;
  // F10: Quality-triggered & periodic HF-Net hybrid controls.
  bool hybrid_async_inference = true;         // Run periodic HF-Net asynchronously on worker thread
  int hybrid_redetect_interval = 5;           // Re-detect with HF-Net every N frames in kHybrid mode
  double hybrid_min_avg_track_len = 8.0;      // Trigger when mean track length drops below L
  double hybrid_min_survival_rate = 0.55;     // Trigger when ID survival rate drops below S
  double hybrid_max_photo_residual = 0.35;    // Trigger when mean normalized patch residual > E
  double hybrid_max_gyro_radps = 2.0;         // Trigger when angular rate exceeds W rad/s
  double hfnet_refine_outlier_px = 4.5;       // F9: reject refined match as outlier if shift > bound
  double hfnet_unrefined_sigma_scale = 2.0;   // F9: inflate obs sigma on gyro-verified shock fallback
};

struct BackendConfig {
  bool enable_lm = false;
  bool optimize_host_bearing = false;
  // Experimental. Preserve outgoing observations of surviving inverse-depth tracks.
  bool conditional_marginalization = false;
  // Refresh the stereo anchor at the last stationary exposure, even with fixed td.
  bool refresh_stationary_anchor = false;
  // Model static tilt and transverse accelerometer bias as a joint observation.
  bool coupled_static_prior = false;
  bool inverse_depth = false, fej = false, estimate_td = false;
  double depth_uncertainty_gain = 0.;  // Right-camera variance inflation for weak disparity.
  int min_rehost_keyframes = 0;  // 0 disables retaining mature tracks across oldest KF removal.
  // Optional stationary startup specific-force prior and causal window corrections.
  double gravity_alignment_sigma_mps2 = 0.;
  double height_revision_gain = 0.;
  double scale_revision_gain = 0.;
  bool guard_longitudinal_revision = false;  // Suppress poorly resolved along-track corrections.
  bool weight_height_by_excitation = false;  // Treat height_revision_gain as a maximum (up to 2).
  bool hold_td_at_nominal = false;  // Matched timing ablation with the scalar fixed.
  int max_lm_trials = 0;  // Total attempts per solve, including retries. Zero keeps the old limit.
  // F6: Online time-offset residual bounds (t_imu = t_cam + t_kalibr + delta_td).
  // Struct defaults preserve uncalibrated synthetic unit tests; LoadFromYaml sets tight
  // calibrated residual bounds (sigma = 1 ms, clamp = 2 ms, absorb > 1.5 ms, min_age = 3).
  double td_prior_sigma_s = 0.020;
  double td_max_abs_s = 0.020;
  double td_absorb_thresh_s = 0.0;
  int td_min_track_age = 1;
  bool use_imu = true;
  bool enable_zupt = true;
  bool enable_wheel_prior = false;
  bool hold_confirmed_rest = false;
  int window_size = 8;
  int max_gn_iterations = 5;
  double huber_delta_px = 2.0;
  double cauchy_scale_px = 0.;  // Positive selects Cauchy for tracked pixels, 0 keeps Huber.
  double pixel_noise_sigma = 1.0;
  double min_parallax_px = 12.0;
  int min_tracked_for_non_kf = 55;
  double zupt_gyro_thresh_radps = 0.02;
  double zupt_accel_var_thresh = 0.05;
  double zupt_vel_sigma_mps = 0.01;
  double wheel_vel_sigma_mps = 0.08;
  double wheel_max_innovation_mps = 0.35;
  double init_stationary_s = 0.5;
  double init_max_gyro_mean_radps = 0.12;
  int init_min_imu_samples = 40;
  // Short-term local map reprojection (micro-loop against recently marginalized landmarks).
  bool enable_local_map_reproj = true;
  int local_map_max_points = 400;
  int local_map_max_kf_age = 60;
  double local_map_obs_sigma_px = 3.5;
  double local_map_min_zncc = 0.84;
  int local_map_query_stride = 1;  // Query every N frames (1=every frame, 3=fast embedded profile)
};

struct SafetyGuardConfig {
  double max_gyro_bias_radps = 0.25;
  double max_accel_bias_mps2 = 2.5;
  double max_step_translation_m = 1.5;
  double max_step_rotation_rad = 1.2;
  double min_cov_diag = -1e-9;
  double max_cov_asymmetry = 1e-4;
  int min_visual_features = 12;
  // F4: Failure recovery state machine thresholds.
  double degraded_max_duration_s = 0.8;
  int degraded_max_frames = 15;
  int degraded_recovery_frames = 2;
  double reloc_timeout_s = 2.0;
  // Opt-in continuation on an IMU anchor after independent stereo motion verification.
  double direct_restart_horizon_s = 0.;
};

enum class EdgeAlignerMode : uint8_t {
  kOff = 0,
  kAdaptiveFallback = 1,  // Triggers on illumination jump or KLT dropout (zero overhead normally)
  kAlwaysOn = 2,          // Runs on every frame for continuous dynamic-lighting immunity
};

struct EdgeAlignerConfig {
  bool hessian_weight = false;
  EdgeAlignerMode mode = EdgeAlignerMode::kAdaptiveFallback;
  int pyramid_levels = 3;
  bool adaptive_edge_threshold = true;
  double canny_low = 40.0;
  double canny_high = 100.0;
  double adaptive_grad_quantile = 0.88;
  double max_dt_px = 20.0;
  double cauchy_scale_px = 2.0;
  int max_iterations = 15;
  double convergence_eps = 1e-4;
  int min_inlier_points = 30;
  int max_stereo_edge_points = 360;
  double illum_jump_ratio = 0.15;    // Trigger fallback when mean brightness jumps >15%
  int klt_low_track_threshold = 25;  // Trigger fallback when KLT surviving tracks drop below this
  double pose_trans_sigma_m = 0.03;  // Factor weight sigma for DT relative pose factor
  double pose_rot_sigma_rad = 0.015;
  // F8: Anti-double-counting controls for DT edge factor.
  // LoadFromYaml sets calibrated VIO defaults (covariance_scale=1.5 -> E[chi2_6]~6, excl=4).
  double covariance_scale = 1.0;       // Covariance inflation factor k
  int point_exclude_radius_px = 0;     // Exclude DT edge pixels within r px of tracked point features
  double min_point_info_eig = 50.0;    // Trigger DT when point Fisher min-eig falls below this
  double chi2_gate = 16.81;            // 6-DoF chi2 99% gate (reject outlier DT factor)
};

struct LoopClosureSystemConfig {
  bool enabled = false;
  size_t max_database_frames = 0;
  double min_query_interval_s = 0.45;  // ~2 Hz place recognition cadence
  int min_frame_gap = 40;              // Minimum keyframe ID separation before matching
  float min_global_similarity = 0.40F;
  int min_local_matches = 22;
  int min_pnp_inliers = 18;
  double max_gravity_tilt_diff_rad = 0.10;  // ~5.7 deg gravity-consistency rejection gate
  int neural_input_width = 320;
  int neural_input_height = 200;
  std::string onnx_model_path;              // Optional HF-Net ONNX path
  std::string orb_vocab_path;               // Optional DBoW ORB vocabulary when HF-Net is unavailable
};

enum class ElevatorMode : uint8_t { kOff, kShadow, kRelative };

struct ElevatorConfig {
  ElevatorMode mode = ElevatorMode::kOff;
  bool require_wheel = false;
};

struct VioConfig {
  StereoRigConfig rig;
  ImuNoiseConfig imu;
  OpticalFlowConfig frontend;
  EdgeAlignerConfig edge_aligner;
  BackendConfig backend;
  SafetyGuardConfig guard;
  LoopClosureSystemConfig loop_closure;
  ElevatorConfig elevator;

  [[nodiscard]] static VioConfig LoadFromYaml(const std::string& yaml_path);
};

}  // namespace r680_vio
