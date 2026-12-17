#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "r680_vio/vio_system.hpp"
#include "stage_writer.hpp"

namespace {

struct CamEntry {
  r680_vio::TimestampNs ts_ns = 0;
  std::string filename;
};

std::vector<r680_vio::ImuSample> LoadImuCsv(const std::string& path) {
  std::vector<r680_vio::ImuSample> samples;
  std::ifstream ifs(path);
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    std::stringstream ss(line);
    std::string tok;
    std::vector<double> vals;
    if (!std::getline(ss, tok, ','))
      continue;
    const r680_vio::TimestampNs ts = std::stoll(tok);
    while (std::getline(ss, tok, ',')) {
      vals.push_back(std::stod(tok));
    }
    if (vals.size() < 6)
      continue;
    r680_vio::ImuSample s;
    s.timestamp_ns = ts;
    s.gyro_radps = r680_vio::Vec3d(vals[0], vals[1], vals[2]);
    s.accel_mps2 = r680_vio::Vec3d(vals[3], vals[4], vals[5]);
    samples.push_back(s);
  }
  return samples;
}

std::vector<CamEntry> LoadCamCsv(const std::string& path) {
  std::vector<CamEntry> entries;
  std::ifstream ifs(path);
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    const auto comma = line.find(',');
    if (comma == std::string::npos)
      continue;
    CamEntry e;
    e.ts_ns = std::stoll(line.substr(0, comma));
    e.filename = line.substr(comma + 1);
    while (!e.filename.empty() && (e.filename.back() == '\r' || e.filename.back() == '\n')) {
      e.filename.pop_back();
    }
    entries.push_back(e);
  }
  return entries;
}

// Simulates realistic nighttime room light switches & dynamic glare on real EuRoC stereo frames:
// cycles every 25 frames (~1.25 s) across normal, dim-off + spotlight, overexposed flash, and
// contrast polarity inversion.
void ApplyDynamicLightStress(cv::Mat* img, size_t frame_idx) {
  if (img == nullptr || img->empty() || frame_idx < 100) {
    return;
  }
  const size_t phase = ((frame_idx - 100) / 25) % 4;
  if (phase == 0) {
    return;  // Normal lighting
  }
  for (int y = 0; y < img->rows; ++y) {
    uint8_t* row = img->ptr<uint8_t>(y);
    for (int x = 0; x < img->cols; ++x) {
      double v = static_cast<double>(row[x]);
      if (phase == 1) {
        // Lights switched OFF + strong directional spotlight gradient.
        const double dx = static_cast<double>(x - img->cols / 3) / 160.0;
        const double dy = static_cast<double>(y - img->rows / 3) / 130.0;
        v = v * 0.25 + 65.0 * std::exp(-0.5 * (dx * dx + dy * dy));
      } else if (phase == 2) {
        // Sudden bright overhead light / flash + opposite spatial gradient.
        const double ramp = 50.0 * (static_cast<double>(x) / static_cast<double>(img->cols));
        v = v * 1.85 + 25.0 + ramp;
      } else {
        // Full contrast polarity inversion (worst-case photometric failure!).
        v = 255.0 - v;
      }
      row[x] = static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L));
    }
  }
}

void ApplyBadFrameCorruption(cv::Mat* left, cv::Mat* right, const std::string& mode) {
  if (left == nullptr || right == nullptr || left->empty() || right->empty()) {
    return;
  }
  if (mode == "blackout") {
    left->setTo(cv::Scalar(0));
    right->setTo(cv::Scalar(255));
  } else if (mode == "stereo_corrupt") {
    // Deceptive stereo corruption: left image is intact, right image is shifted +25 px in x,
    // yielding visually normal texture but systematically wrong stereo disparity/depth.
    cv::Mat M = (cv::Mat_<double>(2, 3) << 1.0, 0.0, 25.0, 0.0, 1.0, 0.0);
    cv::Mat shifted;
    cv::warpAffine(*right, shifted, M, right->size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    *right = shifted;
  } else if (mode == "stereo_corrupt_inbasin") {
    // Deceptive IN-BASIN stereo corruption: shift right image -8 px horizontally so matches stay
    // inside KLT's convergence basin AND produce valid positive disparity along the epipolar line,
    // injecting systematically biased stereo depths into the backend.
    cv::Mat M = (cv::Mat_<double>(2, 3) << 1.0, 0.0, -8.0, 0.0, 1.0, 0.0);
    cv::Mat shifted;
    cv::warpAffine(*right, shifted, M, right->size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    *right = shifted;
  } else if (mode == "shift_both") {
    // Deceptive whole-image translation: both images look completely normal and stereo-consistent,
    // but are shifted (+18, -12) px relative to IMU prediction.
    cv::Mat M = (cv::Mat_<double>(2, 3) << 1.0, 0.0, 18.0, 0.0, 1.0, -12.0);
    cv::Mat sl, sr;
    cv::warpAffine(*left, sl, M, left->size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    cv::warpAffine(*right, sr, M, right->size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    *left = sl;
    *right = sr;
  } else if (mode == "outlier_30pct") {
    // Deceptive 30% patch-swap corruption: normal intensity statistics, 30% of 16x16 blocks
    // swapped to wrong spatial locations to inject massive textured outliers.
    const int bs = 16;
    const int nx = left->cols / bs;
    const int ny = left->rows / bs;
    const int total = nx * ny;
    if (total <= 1) {
      return;
    }
    std::vector<int> idx(static_cast<size_t>(total));
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 rng(424242);
    std::shuffle(idx.begin(), idx.end(), rng);
    const int n_corrupt = std::max(2, static_cast<int>(std::round(0.30 * total)));
    cv::Mat src_l = left->clone();
    cv::Mat src_r = right->clone();
    for (int k = 0; k < n_corrupt; ++k) {
      const int dst_id = idx[static_cast<size_t>(k)];
      const int src_id = idx[static_cast<size_t>((k + 1) % n_corrupt)];
      const cv::Rect dst_rc((dst_id % nx) * bs, (dst_id / nx) * bs, bs, bs);
      const cv::Rect src_rc((src_id % nx) * bs, (src_id / nx) * bs, bs, bs);
      src_l(src_rc).copyTo((*left)(dst_rc));
      src_r(src_rc).copyTo((*right)(dst_rc));
    }
  }
}

void WriteTumPose(std::ostream& out, r680_vio::TimestampNs stamp, const r680_vio::SE3d& pose) {
  const auto& p = pose.translation();
  const auto q = pose.so3().unit_quaternion();
  out << r680_vio::NsToSec(stamp) << " " << p.x() << " " << p.y() << " " << p.z() << " "
      << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
}

double Percentile(std::vector<double> vals, double q) {
  if (vals.empty()) {
    return 0.0;
  }
  std::sort(vals.begin(), vals.end());
  const double idx = std::clamp(q, 0.0, 1.0) * static_cast<double>(vals.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(idx));
  const size_t hi = std::min(vals.size() - 1, lo + 1);
  const double frac = idx - static_cast<double>(lo);
  return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc < 4) {
    std::cerr << "Usage: " << argv[0]
              << " <config.yaml> <euroc_mav0_dir> <output_tum.txt>"
                 " [--frontend klt|hfnet|hybrid|hf_direct] [--hybrid-interval <N>] [--hfnet-stereo "
                 "klt|dual]"
                 " [--no-hfnet-refine] [--hfnet-threads <N>] [--hfnet-size <WxH>]"
                 " [--hfnet-search-radius <px>] [--start-frame <N>] [--inject-bad-frame <N>]"
                 " [--light-stress] [--edge-mode off|adaptive|always] [--no-imu]"
                 " [--enable-hybrid] [--enable-loop] [--hfnet-model <path>] [--out-loop-tum "
                 "<path>] [--out-imu-tum <100hz.tum>] [--stage-trace <prefix>] [--probe-factors] "
                 "[--buffer-imu-end] [--out-kf-motion <csv>] [--out-velocity "
                 "<csv>] [--enable-lm] [--inverse-depth] [--fej] "
                 "[--estimate-td | --hold-td-at-nominal] [--dt-covariance] [--diag]\n";
    return 2;
  }

  auto config = r680_vio::VioConfig::LoadFromYaml(argv[1]);
  const std::string mav0 = argv[2];
  const std::string out_path = argv[3];
  std::string out_loop_path;
  std::string out_map_path;
  std::string stage_prefix;
  bool probe_factors = false;
  bool buffer_imu_end = false;
  std::string velocity_path, motion_path;
  std::string imu_tum_path;
  bool light_stress = false;
  bool verbose_diag = false;
  size_t max_frames = 0;
  size_t start_frame = 0;
  int inject_bad_frame = -1;
  std::string inject_bad_frame_mode = "blackout";
  size_t blackout_start = 0;
  size_t blackout_end = 0;
  int rng_seed = -1;
  size_t diag_start = 0;
  size_t diag_end = 0;

  for (int i = 4; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--light-stress") {
      light_stress = true;
    } else if (arg == "--diag") {
      verbose_diag = true;
    } else if (arg == "--max-frames" && i + 1 < argc) {
      max_frames = static_cast<size_t>(std::stoul(argv[++i]));
    } else if (arg == "--start-frame" && i + 1 < argc) {
      start_frame = static_cast<size_t>(std::stoul(argv[++i]));
    } else if (arg == "--inject-bad-frame" && i + 1 < argc) {
      inject_bad_frame = std::stoi(argv[++i]);
    } else if (arg == "--inject-bad-frame-mode" && i + 1 < argc) {
      inject_bad_frame_mode = argv[++i];
    } else if (arg == "--blackout-range" && i + 2 < argc) {
      blackout_start = static_cast<size_t>(std::stoul(argv[++i]));
      blackout_end = static_cast<size_t>(std::stoul(argv[++i]));
    } else if (arg == "--rng-seed" && i + 1 < argc) {
      rng_seed = std::stoi(argv[++i]);
    } else if (arg == "--no-hybrid-async") {
      config.frontend.hybrid_async_inference = false;
    } else if (arg == "--edge-cov-scale" && i + 1 < argc) {
      config.edge_aligner.covariance_scale = std::stod(argv[++i]);
    } else if (arg == "--diag-range" && i + 2 < argc) {
      verbose_diag = true;
      diag_start = static_cast<size_t>(std::stoul(argv[++i]));
      diag_end = static_cast<size_t>(std::stoul(argv[++i]));
    } else if (arg == "--no-imu") {
      config.backend.use_imu = false;
    } else if (arg == "--frontend" && i + 1 < argc) {
      const std::string fm = argv[++i];
      if (fm == "hf_direct") {
        config.frontend.mode = r680_vio::FrontendMode::kHfDirect;
      } else if (fm == "hfnet") {
        config.frontend.mode = r680_vio::FrontendMode::kHfNet;
      } else if (fm == "hybrid") {
        config.frontend.mode = r680_vio::FrontendMode::kHybrid;
        config.frontend.enable_hybrid_frontend = true;
      } else if (fm == "klt") {
        config.frontend.mode = r680_vio::FrontendMode::kKlt;
      } else {
        std::cerr << "Unknown --frontend mode: " << fm << "\n";
        return 2;
      }
    } else if (arg == "--hybrid-interval" && i + 1 < argc) {
      config.frontend.hybrid_redetect_interval = std::stoi(argv[++i]);
    } else if (arg == "--hfnet-stereo" && i + 1 < argc) {
      const std::string sm = argv[++i];
      if (sm == "dual") {
        config.frontend.hfnet_stereo_mode = r680_vio::HfNetStereoMode::kDualHfNet;
      } else if (sm == "klt") {
        config.frontend.hfnet_stereo_mode = r680_vio::HfNetStereoMode::kLeftHfNetRightKlt;
      } else {
        std::cerr << "Unknown --hfnet-stereo mode: " << sm << "\n";
        return 2;
      }
    } else if (arg == "--no-hfnet-refine") {
      config.frontend.hfnet_subpixel_refine = false;
    } else if (arg == "--hfnet-threads" && i + 1 < argc) {
      config.frontend.hfnet_intra_threads = std::stoi(argv[++i]);
    } else if (arg == "--hfnet-search-radius" && i + 1 < argc) {
      config.frontend.hfnet_search_radius_px = std::stod(argv[++i]);
    } else if (arg == "--hfnet-size" && i + 1 < argc) {
      const std::string sz = argv[++i];
      const auto xpos = sz.find('x');
      if (xpos == std::string::npos) {
        std::cerr << "Invalid --hfnet-size (expected WxH): " << sz << "\n";
        return 2;
      }
      config.loop_closure.neural_input_width = std::stoi(sz.substr(0, xpos));
      config.loop_closure.neural_input_height = std::stoi(sz.substr(xpos + 1));
    } else if (arg == "--enable-hybrid") {
      config.frontend.enable_hybrid_frontend = true;
    } else if (arg == "--inverse-depth") {
      config.backend.inverse_depth = true;
    } else if (arg == "--fej") {
      config.backend.fej = true;
    } else if (arg == "--estimate-td" || arg == "--hold-td-at-nominal") {
      config.backend.estimate_td = true;
      config.backend.hold_td_at_nominal = arg == "--hold-td-at-nominal";
    } else if (arg == "--dt-covariance") {
      config.edge_aligner.hessian_weight = true;
    } else if (arg == "--enable-lm") {
      config.backend.enable_lm = true;
    } else if (arg == "--enable-loop") {
      config.loop_closure.enabled = true;
    } else if (arg == "--hfnet-model" && i + 1 < argc) {
      config.loop_closure.onnx_model_path = argv[++i];
    } else if (arg == "--out-loop-tum" && i + 1 < argc) {
      out_loop_path = argv[++i];
    } else if (arg == "--out-map-tum" && i + 1 < argc) {
      out_map_path = argv[++i];
    } else if (arg == "--out-imu-tum" && i + 1 < argc) {
      imu_tum_path = argv[++i];
    } else if (arg == "--buffer-imu-end") {
      buffer_imu_end = true;
    } else if (arg == "--probe-factors") {
      probe_factors = true;
    } else if (arg == "--stage-trace" && i + 1 < argc) {
      stage_prefix = argv[++i];
    } else if (arg == "--out-kf-motion" && i + 1 < argc) {
      motion_path = argv[++i];
    } else if (arg == "--out-velocity" && i + 1 < argc) {
      velocity_path = argv[++i];
    } else if (arg == "--edge-mode" && i + 1 < argc) {
      const std::string m = argv[++i];
      if (m == "off") {
        config.edge_aligner.mode = r680_vio::EdgeAlignerMode::kOff;
      } else if (m == "always") {
        config.edge_aligner.mode = r680_vio::EdgeAlignerMode::kAlwaysOn;
      } else {
        config.edge_aligner.mode = r680_vio::EdgeAlignerMode::kAdaptiveFallback;
      }
    }
  }

  const auto imu_data = LoadImuCsv(mav0 + "/imu0/data.csv");
  const auto cam0_data = LoadCamCsv(mav0 + "/cam0/data.csv");
  const auto cam1_data = LoadCamCsv(mav0 + "/cam1/data.csv");
  if (cam0_data.empty() || cam1_data.empty()) {
    std::cerr << "Failed to load camera CSV files from " << mav0 << "\n";
    return 1;
  }

  if (rng_seed >= 0) {
    cv::setRNGSeed(rng_seed);
  }
  r680_vio::StereoInertialVio vio(config);
  if (probe_factors &&
      (stage_prefix.empty() || !(config.backend.enable_lm || config.backend.inverse_depth ||
                                 config.backend.fej || config.backend.estimate_td)))
    throw std::invalid_argument("--probe-factors requires --stage-trace and LM");
  r680_vio::StageWriter stages(stage_prefix, probe_factors);
  std::optional<r680_vio::StageTrace> trace;
  if (!stage_prefix.empty())
    trace.emplace().probe_factors = probe_factors;
  std::ofstream tum(out_path);
  std::ofstream map_tum;
  if (!out_map_path.empty()) {
    map_tum.open(out_map_path);
    map_tum << std::fixed << std::setprecision(9);
  }
  std::ofstream imu_tum;
  r680_vio::TimestampNs next_prediction = 0;
  bool publishing_predictions = false;
  if (!imu_tum_path.empty()) {
    imu_tum.open(imu_tum_path);
    if (!imu_tum || !config.backend.use_imu || imu_data.empty()) {
      std::cerr << "100 Hz export requires IMU data and a writable output file\n";
      return 1;
    }
    imu_tum << std::fixed << std::setprecision(9);
  }
  auto publish_predictions = [&](r680_vio::TimestampNs through) {
    while (publishing_predictions && next_prediction <= through) {
      if (const auto prediction = vio.PredictOdometry(next_prediction))
        WriteTumPose(imu_tum, next_prediction, prediction->t_w_b);
      next_prediction += 10'000'000;
    }
  };
  std::ofstream velocity;
  std::ofstream motion;
  if (!motion_path.empty()) {
    motion.open(motion_path);
    if (!motion)
      throw std::runtime_error("Cannot open keyframe motion trace");
    motion << "segment,previous_ns,ns,x,y,z,qx,qy,qz,qw,dvx,dvy,dvz\n" << std::setprecision(17);
  }
  if (!velocity_path.empty()) {
    velocity.open(velocity_path);
    if (!velocity) {
      std::cerr << "Cannot write velocity trace: " << velocity_path << '\n';
      return 1;
    }
    velocity << "frame,timestamp_ns,vx_w,vy_w,vz_w,recovered_tracks\n" << std::setprecision(17);
  }
  tum << std::fixed << std::setprecision(9);

  size_t imu_idx = 0;
  size_t cam1_idx = 0;
  double total_fe_ms = 0.0;
  double total_be_ms = 0.0;
  int valid_frames = 0;
  int lost_frames = 0;
  int edge_aligned_frames = 0;
  int total_recovered_tracks = 0;
  double final_td_correction = 0.0;
  double total_frame_ms = 0.0;
  size_t processed_frames = 0;
  std::vector<double> frame_ms_samples;
  std::vector<double> fe_ms_samples;
  std::vector<double> inf_ms_samples;
  double sum_mean_track_age = 0.0;
  int64_t sum_temporal_candidates = 0;
  int64_t sum_temporal_inliers = 0;
  double sum_refine_shift_px = 0.0;
  size_t refine_shift_frames = 0;
  double sum_stereo_epi_px = 0.0;
  size_t stereo_epi_frames = 0;
  double sum_reproj_err_px = 0.0;
  size_t reproj_err_frames = 0;
  int64_t sum_tracked_features = 0;
  int64_t sum_stereo_features = 0;
  int hybrid_trigger_frames = 0;
  int sync_emerg_frames = 0;
  int async_aligned_frames = 0;
  int async_dropped_frames = 0;
  int unrefined_fb_total = 0;
  double sum_edge_chi2 = 0.0;
  int edge_chi2_frames = 0;
  int edge_chi2_in_95ci = 0;
  int local_map_frames = 0;
  int64_t local_map_matches_total = 0;

  const size_t first_frame = std::min(start_frame, cam0_data.size());
  const size_t total_frames =
      (max_frames > 0) ? std::min(first_frame + max_frames, cam0_data.size()) : cam0_data.size();
  const auto imu_offset_ns = static_cast<r680_vio::TimestampNs>(
      std::llround(config.rig.cam_imu_time_offset_s * r680_vio::kSecToNs));
  if (first_frame > 0 && first_frame < cam0_data.size()) {
    const auto t_start_ns = cam0_data[first_frame].ts_ns + imu_offset_ns - 50'000'000;
    while (imu_idx < imu_data.size() && imu_data[imu_idx].timestamp_ns < t_start_ns) {
      ++imu_idx;
    }
  }
  r680_vio::TimestampNs first_frame_ts_ns =
      (first_frame < cam0_data.size()) ? cam0_data[first_frame].ts_ns : 0;
  double init_latency_s = -1.0;
  for (size_t fi = first_frame; fi < total_frames; ++fi) {
    const auto& c0 = cam0_data[fi];
    while (cam1_idx + 1 < cam1_data.size() && std::abs(cam1_data[cam1_idx + 1].ts_ns - c0.ts_ns) <
                                                  std::abs(cam1_data[cam1_idx].ts_ns - c0.ts_ns)) {
      ++cam1_idx;
    }
    if (std::abs(cam1_data[cam1_idx].ts_ns - c0.ts_ns) > 5'000'000) {
      continue;
    }
    while (imu_idx < imu_data.size() && imu_data[imu_idx].timestamp_ns <= c0.ts_ns + imu_offset_ns) {
      const auto& sample = imu_data[imu_idx++];
      vio.PushImu(sample);
      publish_predictions(std::min(c0.ts_ns - 1, sample.timestamp_ns - imu_offset_ns));
    }

    // Offline latency experiment only. Deliver one additional sample if the
    // camera time falls between readings. Do not emit future predictions.
    if (buffer_imu_end && imu_idx > 0 && imu_idx < imu_data.size() &&
        imu_data[imu_idx - 1].timestamp_ns < c0.ts_ns + imu_offset_ns) {
      vio.PushImu(imu_data[imu_idx++]);
    }

    r680_vio::StereoFrame frame;
    frame.timestamp_ns = c0.ts_ns;
    frame.left_gray = cv::imread(mav0 + "/cam0/data/" + c0.filename, cv::IMREAD_GRAYSCALE);
    frame.right_gray =
        cv::imread(mav0 + "/cam1/data/" + cam1_data[cam1_idx].filename, cv::IMREAD_GRAYSCALE);
    if (frame.left_gray.empty() || frame.right_gray.empty()) {
      continue;
    }

    if (light_stress) {
      ApplyDynamicLightStress(&frame.left_gray, fi);
      ApplyDynamicLightStress(&frame.right_gray, fi);
    }
    if (inject_bad_frame >= 0 && static_cast<int>(fi) == inject_bad_frame) {
      // F3 bad-frame injection test: corrupt stereo images to trigger SafetyGuard rejection.
      ApplyBadFrameCorruption(&frame.left_gray, &frame.right_gray, inject_bad_frame_mode);
    }
    if (blackout_end > blackout_start && fi >= blackout_start && fi < blackout_end) {
      // F4 extended blackout test: force DEGRADED -> RELOC -> TRACKING / INIT transitions.
      frame.left_gray.setTo(cv::Scalar(0));
      frame.right_gray.setTo(cv::Scalar(0));
    }

    const auto start = std::chrono::steady_clock::now();
    const auto est = vio.PushStereo(frame, trace ? &*trace : nullptr);
    if (config.elevator.mode != r680_vio::ElevatorMode::kOff) {
      const auto cabin = vio.LatestCabin();
      if (cabin.event != r680_vio::CabinEvent::kNone)
        std::cerr << "[cabin] " << cabin.timestamp_ns << " " << static_cast<int>(cabin.event)
                  << "\n";
    }
    if (init_latency_s < 0.0 && vio.IsInitialized()) {
      init_latency_s = r680_vio::NsToSec(c0.ts_ns - first_frame_ts_ns);
    }
    if (imu_tum.is_open()) {
      if (!publishing_predictions && est.valid_output)
        next_prediction = est.timestamp_ns;
      publishing_predictions = est.valid_output;
      publish_predictions(est.timestamp_ns);
    }
    if (est.valid_output)
      final_td_correction = est.td_correction_s;
    const double frame_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (trace)
      stages.Write(est, *trace);
    total_frame_ms += frame_ms;
    frame_ms_samples.push_back(frame_ms);
    fe_ms_samples.push_back(est.frontend_ms);
    if (est.inference_ms > 0.0) {
      inf_ms_samples.push_back(est.inference_ms);
    }
    ++processed_frames;
    total_fe_ms += est.frontend_ms;
    total_be_ms += est.backend_ms;
    total_recovered_tracks += est.recovered_tracks;
    sum_mean_track_age += est.mean_track_age;
    sum_temporal_candidates += est.temporal_candidates;
    sum_temporal_inliers += est.temporal_inliers;
    sum_tracked_features += est.tracked_features;
    sum_stereo_features += est.stereo_features;
    if (est.mean_refine_shift_px > 0.0) {
      sum_refine_shift_px += est.mean_refine_shift_px;
      ++refine_shift_frames;
    }
    if (est.stereo_features > 0) {
      sum_stereo_epi_px += est.mean_stereo_epipolar_err_px;
      ++stereo_epi_frames;
    }
    if (est.mean_reproj_err_px > 0.0) {
      sum_reproj_err_px += est.mean_reproj_err_px;
      ++reproj_err_frames;
    }
    if (est.edge_aligned) {
      ++edge_aligned_frames;
    }
    if (est.edge_chi2 >= 0.0) {
      sum_edge_chi2 += est.edge_chi2;
      ++edge_chi2_frames;
      if (est.edge_chi2 <= 12.592) {  // Exact 6-DoF chi2 95% quantile
        ++edge_chi2_in_95ci;
      }
    }
    if (est.sync_emergency_triggered) {
      ++sync_emerg_frames;
    }
    async_aligned_frames += est.async_aligned_count;
    async_dropped_frames += est.async_dropped_stale_count;
    unrefined_fb_total += est.unrefined_fallback_count;
    if (est.local_map_matches > 0) {
      ++local_map_frames;
      local_map_matches_total += est.local_map_matches;
    }
    if (inject_bad_frame >= 0 &&
        (static_cast<int>(fi) == inject_bad_frame - 1 || static_cast<int>(fi) == inject_bad_frame)) {
      std::cout << "[INJECT_DIAG] f=" << fi
                << " injected=" << (static_cast<int>(fi) == inject_bad_frame)
                << " mode=" << inject_bad_frame_mode << " tracked=" << est.tracked_features
                << " stereo=" << est.stereo_features
                << " mean_disp_px=" << est.mean_stereo_disparity_px
                << " epi_px=" << est.mean_stereo_epipolar_err_px
                << " reproj_px=" << est.mean_reproj_err_px
                << " rej_klt=" << est.stereo_reject_klt << " rej_fb=" << est.stereo_reject_fb
                << " rej_epi=" << est.stereo_reject_epi << " rej_zncc=" << est.stereo_reject_zncc
                << " rej_cyc=" << est.stereo_reject_cycle
                << " exp_comp=" << est.exposure_comp_used
                << " valid=" << est.valid_output << "\n";
    }
    if (est.hybrid_triggered) {
      ++hybrid_trigger_frames;
      if (verbose_diag) {
        std::cout << "[HYBRID] f=" << fi << " reason=" << est.hybrid_trigger_reason
                  << " rec=" << est.recovered_tracks << "\n";
      }
    }
    const bool in_diag_range = (diag_end > diag_start && fi >= diag_start && fi <= diag_end);
    if (verbose_diag && (in_diag_range || fi % 60 == 0 || !est.valid_output)) {
      const double t_rel = r680_vio::NsToSec(c0.ts_ns - cam0_data.front().ts_ns);
      if (in_diag_range || fi % 60 == 0 ||
          (vio.IsInitialized() && !est.valid_output && fi % 10 == 0)) {
        const auto& p = est.t_w_b.translation();
        const auto& v = est.velocity_w;
        std::cout << "[DIAG] f=" << fi << " t=" << std::fixed << std::setprecision(2) << t_rel
                  << "s st=" << static_cast<int>(est.status) << " ok=" << est.valid_output
                  << " kf=" << est.is_keyframe << " zupt=" << est.is_stationary
                  << " flow=" << est.median_flow_px << " trk=" << est.tracked_features << "/"
                  << est.stereo_features << " edge=" << est.edge_aligned << "(" << est.edge_inliers
                  << ")"
                  << " p=(" << p.x() << "," << p.y() << "," << p.z() << ")"
                  << " |v|=" << v.norm() << " |bg|=" << est.bias.gyro.norm()
                  << " |ba|=" << est.bias.accel.norm() << " td_ms=" << std::setprecision(5)
                  << 1000.0 * est.td_correction_s << "\n" << std::defaultfloat << std::setprecision(6);
      }
    }
    if (est.valid_output) {
      if (motion.is_open() && est.keyframe_motion) {
        const auto& m = *est.keyframe_motion;
        const auto& p = m.t_previous_current.translation();
        const auto q = m.t_previous_current.unit_quaternion();
        const auto& dv = m.delta_velocity_previous;
        motion << est.segment_id << ',' << m.previous_ns << ',' << est.timestamp_ns << ',' << p.x()
               << ',' << p.y() << ',' << p.z() << ',' << q.x() << ',' << q.y() << ',' << q.z()
               << ',' << q.w() << ',' << dv.x() << ',' << dv.y() << ',' << dv.z() << '\n';
        if (!motion)
          throw std::runtime_error("Keyframe motion write failed");
      }
      if (velocity.is_open()) {
        velocity << fi << ',' << est.timestamp_ns << ',' << est.velocity_w.x() << ','
                 << est.velocity_w.y() << ',' << est.velocity_w.z() << ',' << est.recovered_tracks
                 << '\n';
      }
      ++valid_frames;
      WriteTumPose(tum, est.timestamp_ns, est.t_w_b);
      if (map_tum.is_open()) {
        WriteTumPose(map_tum, est.timestamp_ns, est.t_map_odom * est.t_w_b);
      }
    } else if (vio.IsInitialized()) {
      ++lost_frames;
    }
  }

  vio.FlushLoopClosure();
  const auto opt_traj = vio.OptimizedKeyframeTrajectory();
  if (!out_loop_path.empty() && !opt_traj.empty()) {
    std::ofstream ltum(out_loop_path);
    ltum << std::fixed << std::setprecision(9);
    for (const auto& [ts_ns, pose] : opt_traj) {
      WriteTumPose(ltum, ts_ns, pose);
    }
  }

  const auto neural = vio.InferenceStats();
  const auto divisor = std::max<size_t>(1, processed_frames);
  const double avg_track_len = sum_mean_track_age / static_cast<double>(divisor);
  const double inlier_rate = (sum_temporal_candidates > 0)
                                 ? (static_cast<double>(sum_temporal_inliers) /
                                    static_cast<double>(sum_temporal_candidates))
                                 : 0.0;
  const double stereo_rate = (sum_tracked_features > 0)
                                 ? (static_cast<double>(sum_stereo_features) /
                                    static_cast<double>(sum_tracked_features))
                                 : 0.0;
  const double avg_refine_shift =
      (refine_shift_frames > 0) ? (sum_refine_shift_px / static_cast<double>(refine_shift_frames))
                                : 0.0;
  const double avg_stereo_epi =
      (stereo_epi_frames > 0) ? (sum_stereo_epi_px / static_cast<double>(stereo_epi_frames)) : 0.0;
  const double avg_reproj_err =
      (reproj_err_frames > 0) ? (sum_reproj_err_px / static_cast<double>(reproj_err_frames)) : 0.0;
  const double invalid_ratio =
      (valid_frames + lost_frames > 0)
          ? (static_cast<double>(lost_frames) / static_cast<double>(valid_frames + lost_frames))
          : 0.0;
  const double netvlad_cov =
      (vio.ValidKeyframeCount() > 0)
          ? (static_cast<double>(vio.NetVladKeyframeCount()) /
             static_cast<double>(vio.ValidKeyframeCount()))
          : 0.0;
  const auto latest_est = vio.LatestEstimate();
  const double map_tilt_deg =
      std::acos(std::clamp(latest_est.t_map_odom.so3().matrix()(2, 2), -1.0, 1.0)) * 180.0 /
      3.14159265358979323846;
  const auto imu_stats = vio.ImuStats();
  auto mean_scale = [&](double total) {
    return imu_stats.noise_updates ? total / imu_stats.noise_updates : 1.;
  };
  std::cout << "Processed " << processed_frames << " frames, valid=" << valid_frames
            << ", lost=" << lost_frames << ", invalid_ratio=" << invalid_ratio
            << ", init_s=" << init_latency_s << ", recoveries=" << vio.RecoveryCount()
            << ", mean_recovery_s=" << vio.MeanRecoveryTimeS()
            << ", reloc_entries=" << vio.RelocEntryCount()
            << ", reloc_successes=" << vio.RelocSuccessCount()
            << ", gyro_repairs=" << imu_stats.gyro_repairs
            << ", accel_repairs=" << imu_stats.accel_repairs
            << ", notch_samples=" << imu_stats.notch_samples
            << ", noise_updates=" << imu_stats.noise_updates
            << ", vibration_samples=" << imu_stats.vibration_samples
            << ", gyro_variance_mean=" << mean_scale(imu_stats.gyro_variance_sum)
            << ", accel_variance_mean=" << mean_scale(imu_stats.accel_variance_sum)
            << ", imu_timing_resets=" << imu_stats.timing_resets
            << ", motion_rejections=" << vio.MotionRejections()
            << ", inertial_restarts=" << vio.InertialRestartCount()
            << ", segments=" << (vio.SegmentId() + 1) << ", edge_aligned=" << edge_aligned_frames
            << ", edge_mean_chi2="
            << (edge_chi2_frames > 0 ? sum_edge_chi2 / static_cast<double>(edge_chi2_frames) : 0.0)
            << ", edge_95ci="
            << (edge_chi2_frames > 0 ? static_cast<double>(edge_chi2_in_95ci) /
                                           static_cast<double>(edge_chi2_frames)
                                     : 1.0)
            << ", hybrid_triggers=" << hybrid_trigger_frames
            << ", sync_emerg=" << sync_emerg_frames
            << ", async_aligned=" << async_aligned_frames
            << ", async_dropped=" << async_dropped_frames
            << ", unrefined_fb=" << unrefined_fb_total
            << ", seg_merged=" << (vio.IsLatestSegmentMerged() ? 1 : 0)
            << ", recovered_tracks=" << total_recovered_tracks
            << ", hfnet_inferences=" << neural.successful << ", hfnet_failures=" << neural.failed
            << ", netvlad_cov=" << netvlad_cov << ", loop_closures=" << vio.LoopCount()
            << ", local_map_frames=" << local_map_frames
            << ", local_map_matches=" << local_map_matches_total
            << ", map_tilt_deg=" << map_tilt_deg << ", opt_kfs=" << opt_traj.size()
            << ", avg_track_len=" << avg_track_len << ", inlier_rate=" << inlier_rate
            << ", avg_tracked="
            << static_cast<double>(sum_tracked_features) / static_cast<double>(divisor)
            << ", stereo_rate=" << stereo_rate << ", stereo_epi_px=" << avg_stereo_epi
            << ", reproj_err_px=" << avg_reproj_err
            << ", refine_shift_px=" << avg_refine_shift
            << ", avg_frontend_ms=" << total_fe_ms / divisor
            << ", fe_p50_ms=" << Percentile(fe_ms_samples, 0.50)
            << ", fe_p99_ms=" << Percentile(fe_ms_samples, 0.99)
            << ", inf_p50_ms=" << Percentile(inf_ms_samples, 0.50)
            << ", inf_p99_ms=" << Percentile(inf_ms_samples, 0.99)
            << ", avg_backend_ms=" << total_be_ms / divisor
            << ", td_correction_s=" << final_td_correction
            << ", avg_frame_ms=" << total_frame_ms / divisor
            << ", frame_p50_ms=" << Percentile(frame_ms_samples, 0.50)
            << ", frame_p99_ms=" << Percentile(frame_ms_samples, 0.99) << "\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "euroc_runner failed: " << e.what() << "\n";
  return 1;
}
