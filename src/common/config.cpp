#include "r680_vio/common/config.hpp"

#include <yaml-cpp/yaml.h>

#include <stdexcept>

namespace r680_vio {
namespace {

SE3d ParseSE3(const YAML::Node& node) {
  if (!node || !node.IsSequence() || node.size() != 16) {
    throw std::runtime_error("Expected 4x4 row-major SE3 matrix (16 elements)");
  }
  Eigen::Matrix4d m = Eigen::Matrix4d::Identity();
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      m(r, c) = node[r * 4 + c].as<double>();
    }
  }
  Eigen::JacobiSVD<Mat3d> svd(m.block<3, 3>(0, 0), Eigen::ComputeFullU | Eigen::ComputeFullV);
  Mat3d r_ortho = svd.matrixU() * svd.matrixV().transpose();
  if (r_ortho.determinant() < 0.0) {
    r_ortho.col(2) *= -1.0;
  }
  return SE3d(SO3d(r_ortho), m.block<3, 1>(0, 3));
}

CameraIntrinsics ParseCamera(const YAML::Node& node) {
  CameraIntrinsics cam;
  const std::string model_str = node["model"].as<std::string>("pinhole_radtan");
  if (model_str == "double_sphere") {
    cam.model = CameraModelType::kDoubleSphere;
  } else if (model_str == "kannala_brandt4" || model_str == "equidistant") {
    cam.model = CameraModelType::kKannalaBrandt4;
  } else if (model_str == "pinhole_radtan" || model_str == "plumb_bob" ||
             model_str == "rational_polynomial") {
    cam.model = CameraModelType::kPinholeRadTan;
  } else {
    throw std::runtime_error("Unsupported camera model: " + model_str);
  }
  cam.width = node["width"].as<int>(cam.width);
  cam.height = node["height"].as<int>(cam.height);
  cam.fx = node["fx"].as<double>(cam.fx);
  cam.fy = node["fy"].as<double>(cam.fy);
  cam.cx = node["cx"].as<double>(cam.cx);
  cam.cy = node["cy"].as<double>(cam.cy);
  if (node["distortion"] && node["distortion"].IsSequence()) {
    cam.distortion = node["distortion"].as<std::vector<double>>();
  }
  cam.line_readout_time_s = node["line_readout_time_s"].as<double>(cam.line_readout_time_s);
  cam.exposure_timestamp_fraction =
      node["exposure_timestamp_fraction"].as<double>(cam.exposure_timestamp_fraction);
  return cam;
}

}  // namespace

VioConfig VioConfig::LoadFromYaml(const std::string& yaml_path) {
  const YAML::Node root = YAML::LoadFile(yaml_path);
  VioConfig cfg;

  if (const auto rig = root["rig"]) {
    if (rig["left"]) {
      cfg.rig.left = ParseCamera(rig["left"]);
    }
    if (rig["right"]) {
      cfg.rig.right = ParseCamera(rig["right"]);
    }
    if (rig["t_b_c0"]) {
      cfg.rig.t_b_c0 = ParseSE3(rig["t_b_c0"]);
    }
    if (rig["t_b_c1"]) {
      cfg.rig.t_b_c1 = ParseSE3(rig["t_b_c1"]);
    }
    cfg.rig.cam_imu_time_offset_s =
        rig["cam_imu_time_offset_s"].as<double>(cfg.rig.cam_imu_time_offset_s);
  }

  if (const auto imu = root["imu"]) {
    cfg.imu.gyro_noise_density = imu["gyro_noise_density"].as<double>(cfg.imu.gyro_noise_density);
    cfg.imu.accel_noise_density =
        imu["accel_noise_density"].as<double>(cfg.imu.accel_noise_density);
    cfg.imu.gyro_random_walk = imu["gyro_random_walk"].as<double>(cfg.imu.gyro_random_walk);
    cfg.imu.accel_random_walk = imu["accel_random_walk"].as<double>(cfg.imu.accel_random_walk);
    cfg.imu.reject_impulses = imu["reject_impulses"].as<bool>(false);
    cfg.imu.interpolate_boundaries = imu["interpolate_boundaries"].as<bool>(false);
    cfg.imu.midpoint_covariance = imu["midpoint_covariance"].as<bool>(false);
    cfg.imu.integrated_velocity_floor = imu["integrated_velocity_floor"].as<bool>(false);
    cfg.imu.adaptive_noise_gain = imu["adaptive_noise_gain"].as<double>(0.);
    cfg.imu.adaptive_notch = imu["adaptive_notch"].as<bool>(false);
    cfg.imu.max_angular_accel_radps2 =
        imu["max_angular_accel_radps2"].as<double>(cfg.imu.max_angular_accel_radps2);
    cfg.imu.max_jerk_mps3 = imu["max_jerk_mps3"].as<double>(cfg.imu.max_jerk_mps3);
    cfg.imu.nominal_rate_hz = imu["nominal_rate_hz"].as<double>(cfg.imu.nominal_rate_hz);
  }

  if (const auto fe = root["frontend"]) {
    const std::string fe_mode = fe["mode"].as<std::string>("klt");
    if (fe_mode == "hf_direct") {
      cfg.frontend.mode = FrontendMode::kHfDirect;
    } else if (fe_mode == "hfnet") {
      cfg.frontend.mode = FrontendMode::kHfNet;
    } else if (fe_mode == "hybrid") {
      cfg.frontend.mode = FrontendMode::kHybrid;
    } else if (fe_mode == "klt") {
      cfg.frontend.mode = FrontendMode::kKlt;
    } else {
      throw std::runtime_error("Unsupported frontend mode: " + fe_mode);
    }
    const std::string stereo_mode = fe["hfnet_stereo_mode"].as<std::string>("klt");
    if (stereo_mode == "dual") {
      cfg.frontend.hfnet_stereo_mode = HfNetStereoMode::kDualHfNet;
    } else if (stereo_mode == "klt") {
      cfg.frontend.hfnet_stereo_mode = HfNetStereoMode::kLeftHfNetRightKlt;
    } else {
      throw std::runtime_error("Unsupported hfnet_stereo_mode: " + stereo_mode);
    }
    cfg.frontend.symmetric_patch_refinement = fe["symmetric_patch_refinement"].as<bool>(false);
    cfg.frontend.patch_covariance = fe["patch_covariance"].as<bool>(false);
    cfg.frontend.observation_noise_gain = fe["observation_noise_gain"].as<double>(0.);
    cfg.frontend.direct_refine_gain = fe["direct_refine_gain"].as<double>(0.);
    cfg.frontend.stereo_refine_gain = fe["stereo_refine_gain"].as<double>(0.);
    cfg.frontend.motion_consistency = fe["motion_consistency"].as<bool>(false);
    cfg.frontend.rotate_direct_host = fe["rotate_direct_host"].as<bool>(false);
    cfg.frontend.direct_interval = fe["direct_interval"].as<int>(1);
    if (cfg.frontend.direct_interval < 1 || cfg.frontend.direct_interval > 10)
      throw std::runtime_error("direct_interval must be in [1,10]");
    cfg.frontend.hfnet_subpixel_refine =
        fe["hfnet_subpixel_refine"].as<bool>(cfg.frontend.hfnet_subpixel_refine);
    cfg.frontend.hfnet_search_radius_px =
        fe["hfnet_search_radius_px"].as<double>(cfg.frontend.hfnet_search_radius_px);
    cfg.frontend.hfnet_ratio_thresh =
        fe["hfnet_ratio_thresh"].as<float>(cfg.frontend.hfnet_ratio_thresh);
    cfg.frontend.hfnet_min_cos_sim =
        fe["hfnet_min_cos_sim"].as<float>(cfg.frontend.hfnet_min_cos_sim);
    cfg.frontend.hfnet_score_threshold =
        fe["hfnet_score_threshold"].as<float>(cfg.frontend.hfnet_score_threshold);
    cfg.frontend.hfnet_intra_threads =
        fe["hfnet_intra_threads"].as<int>(cfg.frontend.hfnet_intra_threads);
    cfg.frontend.pyramid_levels = fe["pyramid_levels"].as<int>(cfg.frontend.pyramid_levels);
    cfg.frontend.patch_half_size = fe["patch_half_size"].as<int>(cfg.frontend.patch_half_size);
    cfg.frontend.max_iterations = fe["max_iterations"].as<int>(cfg.frontend.max_iterations);
    cfg.frontend.fb_threshold_px = fe["fb_threshold_px"].as<double>(cfg.frontend.fb_threshold_px);
    cfg.frontend.stereo_epipolar_px =
        fe["stereo_epipolar_px"].as<double>(cfg.frontend.stereo_epipolar_px);
    cfg.frontend.stereo_cycle_max_px =
        fe["stereo_cycle_max_px"].as<double>(cfg.frontend.stereo_cycle_max_px);
    cfg.frontend.enable_exposure_comp_klt =
        fe["enable_exposure_comp_klt"].as<bool>(cfg.frontend.enable_exposure_comp_klt);
    cfg.frontend.exposure_comp_min_ratio_diff =
        fe["exposure_comp_min_ratio_diff"].as<double>(cfg.frontend.exposure_comp_min_ratio_diff);
    cfg.frontend.enable_host_anchored_klt =
        fe["enable_host_anchored_klt"].as<bool>(cfg.frontend.enable_host_anchored_klt);
    cfg.frontend.host_anchor_max_iterations =
        fe["host_anchor_max_iterations"].as<int>(cfg.frontend.host_anchor_max_iterations);
    cfg.frontend.host_anchor_min_zncc =
        fe["host_anchor_min_zncc"].as<double>(cfg.frontend.host_anchor_min_zncc);
    cfg.frontend.host_anchor_max_shift_px =
        fe["host_anchor_max_shift_px"].as<double>(cfg.frontend.host_anchor_max_shift_px);
    cfg.frontend.host_anchor_max_rot_rad =
        fe["host_anchor_max_rot_rad"].as<double>(cfg.frontend.host_anchor_max_rot_rad);
    cfg.frontend.grid_cols = fe["grid_cols"].as<int>(cfg.frontend.grid_cols);
    cfg.frontend.grid_rows = fe["grid_rows"].as<int>(cfg.frontend.grid_rows);
    cfg.frontend.max_features = fe["max_features"].as<int>(cfg.frontend.max_features);
    cfg.frontend.fast_threshold = fe["fast_threshold"].as<int>(cfg.frontend.fast_threshold);
    cfg.frontend.min_feature_dist_px =
        fe["min_feature_dist_px"].as<int>(cfg.frontend.min_feature_dist_px);
    cfg.frontend.enable_hybrid_frontend =
        fe["enable_hybrid_frontend"].as<bool>(cfg.frontend.enable_hybrid_frontend);
    cfg.frontend.hybrid_low_track_threshold =
        fe["hybrid_low_track_threshold"].as<int>(cfg.frontend.hybrid_low_track_threshold);
    cfg.frontend.hybrid_async_inference =
        fe["hybrid_async_inference"].as<bool>(cfg.frontend.hybrid_async_inference);
    cfg.frontend.hybrid_redetect_interval =
        fe["hybrid_redetect_interval"].as<int>(cfg.frontend.hybrid_redetect_interval);
    cfg.frontend.hybrid_min_avg_track_len =
        fe["hybrid_min_avg_track_len"].as<double>(cfg.frontend.hybrid_min_avg_track_len);
    cfg.frontend.hybrid_min_survival_rate =
        fe["hybrid_min_survival_rate"].as<double>(cfg.frontend.hybrid_min_survival_rate);
    cfg.frontend.hybrid_max_photo_residual =
        fe["hybrid_max_photo_residual"].as<double>(cfg.frontend.hybrid_max_photo_residual);
    cfg.frontend.hybrid_max_gyro_radps =
        fe["hybrid_max_gyro_radps"].as<double>(cfg.frontend.hybrid_max_gyro_radps);
    cfg.frontend.hfnet_refine_outlier_px =
        fe["hfnet_refine_outlier_px"].as<double>(cfg.frontend.hfnet_refine_outlier_px);
    cfg.frontend.hfnet_unrefined_sigma_scale =
        fe["hfnet_unrefined_sigma_scale"].as<double>(cfg.frontend.hfnet_unrefined_sigma_scale);
  }

  if (const auto ea = root["edge_aligner"]) {
    cfg.edge_aligner.hessian_weight = ea["hessian_weight"].as<bool>(false);
    const std::string mode = ea["mode"].as<std::string>("adaptive");
    if (mode == "off") {
      cfg.edge_aligner.mode = EdgeAlignerMode::kOff;
    } else if (mode == "always") {
      cfg.edge_aligner.mode = EdgeAlignerMode::kAlwaysOn;
    } else {
      cfg.edge_aligner.mode = EdgeAlignerMode::kAdaptiveFallback;
    }
    cfg.edge_aligner.pyramid_levels = ea["pyramid_levels"].as<int>(cfg.edge_aligner.pyramid_levels);
    cfg.edge_aligner.adaptive_edge_threshold =
        ea["adaptive_edge_threshold"].as<bool>(cfg.edge_aligner.adaptive_edge_threshold);
    cfg.edge_aligner.max_dt_px = ea["max_dt_px"].as<double>(cfg.edge_aligner.max_dt_px);
    cfg.edge_aligner.cauchy_scale_px =
        ea["cauchy_scale_px"].as<double>(cfg.edge_aligner.cauchy_scale_px);
    cfg.edge_aligner.max_stereo_edge_points =
        ea["max_stereo_edge_points"].as<int>(cfg.edge_aligner.max_stereo_edge_points);
    cfg.edge_aligner.illum_jump_ratio =
        ea["illum_jump_ratio"].as<double>(cfg.edge_aligner.illum_jump_ratio);
    cfg.edge_aligner.covariance_scale = ea["covariance_scale"].as<double>(1.5);
    cfg.edge_aligner.point_exclude_radius_px = ea["point_exclude_radius_px"].as<int>(2);
    cfg.edge_aligner.min_point_info_eig =
        ea["min_point_info_eig"].as<double>(cfg.edge_aligner.min_point_info_eig);
    cfg.edge_aligner.chi2_gate = ea["chi2_gate"].as<double>(25.0);
  }

  if (const auto be = root["backend"]) {
    cfg.backend.use_imu = be["use_imu"].as<bool>(cfg.backend.use_imu);
    cfg.backend.hold_confirmed_rest = be["hold_confirmed_rest"].as<bool>(false);
    cfg.backend.enable_zupt = be["enable_zupt"].as<bool>(cfg.backend.enable_zupt);
    cfg.backend.enable_wheel_prior =
        be["enable_wheel_prior"].as<bool>(cfg.backend.enable_wheel_prior);
    cfg.backend.init_max_gyro_mean_radps =
        be["init_max_gyro_mean_radps"].as<double>(cfg.backend.init_max_gyro_mean_radps);
    cfg.backend.window_size = be["window_size"].as<int>(cfg.backend.window_size);
    cfg.backend.optimize_host_bearing = be["optimize_host_bearing"].as<bool>(false);
    cfg.backend.conditional_marginalization = be["conditional_marginalization"].as<bool>(false);
    cfg.backend.refresh_stationary_anchor = be["refresh_stationary_anchor"].as<bool>(false);
    cfg.backend.coupled_static_prior = be["coupled_static_prior"].as<bool>(false);
    cfg.backend.inverse_depth = be["inverse_depth"].as<bool>(false);
    cfg.backend.fej = be["fej"].as<bool>(false);
    cfg.backend.depth_uncertainty_gain = be["depth_uncertainty_gain"].as<double>(0.);
    cfg.backend.gravity_alignment_sigma_mps2 = be["gravity_alignment_sigma_mps2"].as<double>(0.);
    cfg.backend.height_revision_gain = be["height_revision_gain"].as<double>(0.);
    cfg.backend.scale_revision_gain = be["scale_revision_gain"].as<double>(0.);
    cfg.backend.guard_longitudinal_revision = be["guard_longitudinal_revision"].as<bool>(false);
    cfg.backend.weight_height_by_excitation = be["weight_height_by_excitation"].as<bool>(false);
    cfg.backend.min_rehost_keyframes = be["min_rehost_keyframes"].as<int>(0);
    cfg.backend.estimate_td = be["estimate_td"].as<bool>(false);
    cfg.backend.td_prior_sigma_s = be["td_prior_sigma_s"].as<double>(0.001);
    cfg.backend.td_max_abs_s = be["td_max_abs_s"].as<double>(0.002);
    cfg.backend.td_absorb_thresh_s = be["td_absorb_thresh_s"].as<double>(0.0015);
    cfg.backend.td_min_track_age = be["td_min_track_age"].as<int>(3);
    cfg.backend.enable_lm = be["enable_lm"].as<bool>(cfg.backend.enable_lm);
    cfg.backend.max_gn_iterations = be["max_gn_iterations"].as<int>(cfg.backend.max_gn_iterations);
    cfg.backend.max_lm_trials = be["max_lm_trials"].as<int>(cfg.backend.max_lm_trials);
    if (cfg.backend.max_lm_trials < 0)
      throw std::invalid_argument("backend.max_lm_trials must be nonnegative");
    cfg.backend.cauchy_scale_px = be["cauchy_scale_px"].as<double>(0.);
    cfg.backend.huber_delta_px = be["huber_delta_px"].as<double>(cfg.backend.huber_delta_px);
    cfg.backend.pixel_noise_sigma =
        be["pixel_noise_sigma"].as<double>(cfg.backend.pixel_noise_sigma);
    cfg.backend.min_parallax_px = be["min_parallax_px"].as<double>(cfg.backend.min_parallax_px);
    cfg.backend.enable_local_map_reproj =
        be["enable_local_map_reproj"].as<bool>(cfg.backend.enable_local_map_reproj);
    cfg.backend.local_map_max_points =
        be["local_map_max_points"].as<int>(cfg.backend.local_map_max_points);
    cfg.backend.local_map_max_kf_age =
        be["local_map_max_kf_age"].as<int>(cfg.backend.local_map_max_kf_age);
    cfg.backend.local_map_obs_sigma_px =
        be["local_map_obs_sigma_px"].as<double>(cfg.backend.local_map_obs_sigma_px);
    cfg.backend.local_map_min_zncc =
        be["local_map_min_zncc"].as<double>(cfg.backend.local_map_min_zncc);
    cfg.backend.local_map_query_stride =
        be["local_map_query_stride"].as<int>(cfg.backend.local_map_query_stride);
  }

  if (const auto e = root["elevator"]) {
    const auto mode = e["mode"].as<std::string>("off");
    if (mode == "shadow")
      cfg.elevator.mode = ElevatorMode::kShadow;
    else if (mode == "relative")
      cfg.elevator.mode = ElevatorMode::kRelative;
    else if (mode != "off")
      throw std::runtime_error("elevator.mode must be off, shadow or relative");
    cfg.elevator.require_wheel = e["require_wheel"].as<bool>(false);
  }
  if (const auto g = root["guard"]) {
    cfg.guard.max_gyro_bias_radps =
        g["max_gyro_bias_radps"].as<double>(cfg.guard.max_gyro_bias_radps);
    cfg.guard.max_accel_bias_mps2 =
        g["max_accel_bias_mps2"].as<double>(cfg.guard.max_accel_bias_mps2);
    cfg.guard.max_step_translation_m =
        g["max_step_translation_m"].as<double>(cfg.guard.max_step_translation_m);
    cfg.guard.max_step_rotation_rad =
        g["max_step_rotation_rad"].as<double>(cfg.guard.max_step_rotation_rad);
    cfg.guard.direct_restart_horizon_s = g["direct_restart_horizon_s"].as<double>(0.);
    if (!(cfg.guard.direct_restart_horizon_s >= 0 && cfg.guard.direct_restart_horizon_s <= 1.5))
      throw std::runtime_error("direct_restart_horizon_s must be in [0,1.5]");
    cfg.guard.min_visual_features = g["min_visual_features"].as<int>(cfg.guard.min_visual_features);
  }

  if (const auto lc = root["loop_closure"]) {
    cfg.loop_closure.max_database_frames = lc["max_database_frames"].as<size_t>(0);
    cfg.loop_closure.enabled = lc["enabled"].as<bool>(cfg.loop_closure.enabled);
    cfg.loop_closure.min_query_interval_s =
        lc["min_query_interval_s"].as<double>(cfg.loop_closure.min_query_interval_s);
    cfg.loop_closure.min_frame_gap = lc["min_frame_gap"].as<int>(cfg.loop_closure.min_frame_gap);
    cfg.loop_closure.min_global_similarity =
        lc["min_global_similarity"].as<float>(cfg.loop_closure.min_global_similarity);
    cfg.loop_closure.min_local_matches =
        lc["min_local_matches"].as<int>(cfg.loop_closure.min_local_matches);
    cfg.loop_closure.min_pnp_inliers =
        lc["min_pnp_inliers"].as<int>(cfg.loop_closure.min_pnp_inliers);
    cfg.loop_closure.max_gravity_tilt_diff_rad =
        lc["max_gravity_tilt_diff_rad"].as<double>(cfg.loop_closure.max_gravity_tilt_diff_rad);
    cfg.loop_closure.neural_input_width =
        lc["neural_input_width"].as<int>(cfg.loop_closure.neural_input_width);
    cfg.loop_closure.neural_input_height =
        lc["neural_input_height"].as<int>(cfg.loop_closure.neural_input_height);
    cfg.loop_closure.onnx_model_path =
        lc["onnx_model_path"].as<std::string>(cfg.loop_closure.onnx_model_path);
    cfg.loop_closure.orb_vocab_path =
        lc["orb_vocab_path"].as<std::string>(cfg.loop_closure.orb_vocab_path);
  }

  if (cfg.frontend.patch_covariance &&
      (cfg.frontend.mode != FrontendMode::kHfDirect ||
       !(cfg.backend.inverse_depth || cfg.backend.fej || cfg.backend.estimate_td)))
    throw std::invalid_argument("Patch covariance requires hf_direct and hosted landmarks");
  return cfg;
}

}  // namespace r680_vio
