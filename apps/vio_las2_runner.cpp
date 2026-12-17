#include <yaml-cpp/yaml.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <optional>
#include <opencv2/core.hpp>
#include <string>
#include <thread>
#include <vector>

#include "r680_vio/vio_system.hpp"

namespace {

int64_t MonotonicNs() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<int64_t>(ts.tv_sec) * 1'000'000'000LL + static_cast<int64_t>(ts.tv_nsec);
}

bool ReadExact(FILE* f, void* dst, size_t n) {
  auto* p = static_cast<uint8_t*>(dst);
  size_t got = 0;
  while (got < n) {
    const size_t r = std::fread(p + got, 1, n - got, f);
    if (r == 0) {
      return false;
    }
    got += r;
  }
  return true;
}

#pragma pack(push, 1)
struct PacketHeader {
  int64_t timestamp_ns;
  uint32_t num_imu;
};

struct RawImuSample {
  int64_t timestamp_ns;
  double wx;
  double wy;
  double wz;
  double ax;
  double ay;
  double az;
};
#pragma pack(pop)

static_assert(sizeof(PacketHeader) == 12);
static_assert(sizeof(RawImuSample) == 56);

}  // namespace

int main(int argc, char** argv) try {
  if (argc < 3) {
    std::fprintf(
        stderr,
        "Usage: %s <rectified_config.yaml> <hfnet_model.bin_or_onnx> [imu_bias.yaml] "
        "[--enable-loop] [--loop-min-gap <N>] [--dump-opt-traj <path>] "
        "[--threads <N>] [--async-imu-odom] [--no-drop]\n",
        argv[0]);
    return 2;
  }

  std::string cfg_path = argv[1];
  std::string model_path = argv[2];
  std::string bias_path;
  bool enable_loop = false;
  int loop_min_gap = 25;
  int cv_threads = 3;
  bool async_imu_odom = false;
  bool no_drop = false;
  std::string dump_opt_traj_path;

  for (int i = 3; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--enable-loop") {
      enable_loop = true;
    } else if (arg == "--loop-min-gap" && i + 1 < argc) {
      loop_min_gap = std::stoi(argv[++i]);
    } else if (arg == "--threads" && i + 1 < argc) {
      cv_threads = std::max(1, std::stoi(argv[++i]));
    } else if (arg == "--async-imu-odom") {
      async_imu_odom = true;
    } else if (arg == "--no-drop") {
      no_drop = true;
    } else if (arg == "--dump-opt-traj" && i + 1 < argc) {
      dump_opt_traj_path = argv[++i];
    } else if (!arg.empty() && arg[0] != '-' && bias_path.empty()) {
      bias_path = arg;
    }
  }

  cv::setNumThreads(cv_threads);
  auto config = r680_vio::VioConfig::LoadFromYaml(cfg_path);
  config.loop_closure.onnx_model_path = model_path;
  config.loop_closure.enabled = enable_loop;
  if (enable_loop) {
    config.loop_closure.min_query_interval_s = 0.50;
    config.loop_closure.min_frame_gap = std::max(10, loop_min_gap);
    config.loop_closure.min_global_similarity = 0.42F;
    config.loop_closure.min_pnp_inliers = 16;
  }

  r680_vio::Vec3d static_ba0 = r680_vio::Vec3d::Zero();
  r680_vio::Vec3d static_bg0 = r680_vio::Vec3d::Zero();
  if (!bias_path.empty()) {
    try {
      const YAML::Node b = YAML::LoadFile(bias_path);
      if (b["accel_bias_mps2"] && b["accel_bias_mps2"].size() == 3) {
        for (int k = 0; k < 3; ++k) static_ba0[k] = b["accel_bias_mps2"][k].as<double>();
      }
      if (b["gyro_bias_radps"] && b["gyro_bias_radps"].size() == 3) {
        for (int k = 0; k < 3; ++k) static_bg0[k] = b["gyro_bias_radps"][k].as<double>();
      }
      std::fprintf(stderr,
                   "[vio_las2_runner] Loaded static IMU bias: ba0=[%.4f,%.4f,%.4f] "
                   "bg0=[%.5f,%.5f,%.5f]\n",
                   static_ba0.x(), static_ba0.y(), static_ba0.z(), static_bg0.x(), static_bg0.y(),
                   static_bg0.z());
    } catch (const std::exception& e) {
      std::fprintf(stderr, "[vio_las2_runner] Warning: failed to load bias yaml (%s): %s\n",
                   bias_path.c_str(), e.what());
    }
  }

  const int width = config.rig.left.width;
  const int height = config.rig.left.height;
  const size_t img_bytes = static_cast<size_t>(width) * static_cast<size_t>(height);

  r680_vio::StereoInertialVio vio(config);
  std::vector<RawImuSample> imu_buf;
  std::vector<uint8_t> left_buf(img_bytes);
  std::vector<uint8_t> right_buf(img_bytes);

  std::mutex origin_mutex;
  bool has_origin = false;
  r680_vio::SE3d t_origin_inv;

  std::mutex out_mutex;
  uint64_t frame_idx = 0;
  uint64_t stereo_processed = 0;
  uint64_t stereo_dropped = 0;
  uint64_t imu_odom_emitted = 0;
  double fe_ms_sum = 0.0;
  double be_ms_sum = 0.0;
  double tot_ms_sum = 0.0;
  int cyc_rej_sum = 0;
  int host_rej_sum = 0;
  int local_map_sum = 0;

  auto process_stereo_frame = [&](uint64_t fid, const r680_vio::StereoFrame& sf, bool tagged) {
    const int64_t t_start = MonotonicNs();
    const r680_vio::VioEstimate est = vio.PushStereo(sf);
    const int64_t t_done = MonotonicNs();
    const double vio_ms = static_cast<double>(t_done - t_start) * 1e-6;

    const int valid = est.valid_output ? 1 : 0;
    const int state = static_cast<int>(est.tracking_state);
    r680_vio::SE3d t_odom_c0;
    r680_vio::SE3d t_map_c0;
    if (est.valid_output) {
      const r680_vio::SE3d raw_odom_c0 = est.t_w_b * config.rig.t_b_c0;
      const r680_vio::SE3d raw_map_c0 = est.MapPose() * config.rig.t_b_c0;
      std::lock_guard<std::mutex> lock(origin_mutex);
      if (!has_origin) {
        // Anchor r680_world / r680_map in standard ROS REP-103 gravity-aligned Z-up coordinates:
        // keep IMU gravity (+Z up), align +X with initial horizontal camera forward direction,
        // and place the first camera position at (0, 0, 0).
        const r680_vio::Vec3d fwd_w = raw_odom_c0.so3().matrix().col(2);
        const double yaw0 =
            (fwd_w.head<2>().norm() > 1e-3) ? std::atan2(fwd_w.y(), fwd_w.x()) : 0.0;
        const r680_vio::SE3d t_origin(r680_vio::SO3d::rotZ(yaw0), raw_odom_c0.translation());
        t_origin_inv = t_origin.inverse();
        has_origin = true;
      }
      t_odom_c0 = t_origin_inv * raw_odom_c0;
      t_map_c0 = t_origin_inv * raw_map_c0;
    }

    if (config.elevator.mode != r680_vio::ElevatorMode::kOff) {
      const auto ride = vio.LatestCabin();
      if (ride.event != r680_vio::CabinEvent::kNone) {
        const auto revisions = vio.TakeCabinRevisions();
        std::fprintf(stderr, "[cabin] %lld %d %d %.5f %.5f %.6f %zu\n",
                     static_cast<long long>(ride.timestamp_ns), static_cast<int>(ride.event),
                     ride.paired, ride.moving_px, ride.fixed_px, ride.height_m.value_or(NAN),
                     revisions.size());
        for (const auto& revision : revisions) {
          const auto pose = t_origin_inv * (revision.t_w_b * config.rig.t_b_c0);
          const auto& p = pose.translation();
          const auto& q = pose.so3().unit_quaternion();
          std::fprintf(stderr, "[revision] %lld %.7f %.7f %.7f %.7f %.7f %.7f %.7f\n",
                       static_cast<long long>(revision.timestamp_ns), p.x(), p.y(), p.z(), q.x(),
                       q.y(), q.z(), q.w());
        }
      }
    }
    const auto& po = t_odom_c0.translation();
    const auto qo = t_odom_c0.so3().unit_quaternion();
    const auto& pm = t_map_c0.translation();
    const auto qm = t_map_c0.so3().unit_quaternion();

    {
      std::lock_guard<std::mutex> lock(out_mutex);
      if (tagged) {
        std::printf("F ");
      }
      std::printf(
          "%llu %lld %lld %d %d %d %d "
          "%.7f %.7f %.7f %.7f %.7f %.7f %.7f "
          "%.7f %.7f %.7f %.7f %.7f %.7f %.7f "
          "%d %d %.2f\n",
          static_cast<unsigned long long>(fid), static_cast<long long>(sf.timestamp_ns),
          static_cast<long long>(t_done), valid, state, est.tracked_features, est.stereo_features,
          po.x(), po.y(), po.z(), qo.x(), qo.y(), qo.z(), qo.w(), pm.x(), pm.y(), pm.z(), qm.x(),
          qm.y(), qm.z(), qm.w(), est.loop_closures, est.local_map_matches, vio_ms);
      std::fflush(stdout);
    }

    fe_ms_sum += est.frontend_ms;
    be_ms_sum += est.backend_ms;
    tot_ms_sum += vio_ms;
    cyc_rej_sum += est.stereo_reject_cycle;
    host_rej_sum += est.host_anchor_rejected;
    local_map_sum += est.local_map_matches;
    ++stereo_processed;
  };

  const bool direct = config.frontend.mode == r680_vio::FrontendMode::kHfDirect;
  std::fprintf(stderr,
               "[vio_las2_runner] READY %dx%d threads=%d async_imu=%d model=%s lm=%d id=%d fej=%d "
               "loop=%d hf_direct=%d host_klt=%d lmap=%d cyc=%.2f exp=%d\n",
               width, height, cv_threads, async_imu_odom ? 1 : 0, model_path.c_str(),
               config.backend.enable_lm ? 1 : 0, config.backend.inverse_depth ? 1 : 0,
               config.backend.fej ? 1 : 0, enable_loop ? 1 : 0,
               direct, !direct && config.frontend.enable_host_anchored_klt ? 1 : 0,
               config.backend.enable_local_map_reproj ? 1 : 0, config.frontend.stereo_cycle_max_px,
               !direct && config.frontend.enable_exposure_comp_klt ? 1 : 0);
  std::fflush(stderr);

  if (!async_imu_odom) {
    PacketHeader hdr{};
    while (ReadExact(stdin, &hdr, sizeof(hdr))) {
      if (hdr.num_imu > 10000U) {
        std::fprintf(stderr, "[vio_las2_runner] Invalid num_imu=%u\n", hdr.num_imu);
        return 3;
      }
      imu_buf.resize(hdr.num_imu);
      if (hdr.num_imu > 0 && !ReadExact(stdin, imu_buf.data(), hdr.num_imu * sizeof(RawImuSample))) {
        break;
      }
      if (!ReadExact(stdin, left_buf.data(), img_bytes) ||
          !ReadExact(stdin, right_buf.data(), img_bytes)) {
        break;
      }
      for (const auto& s : imu_buf) {
        r680_vio::ImuSample sample;
        sample.timestamp_ns = s.timestamp_ns;
        sample.gyro_radps = r680_vio::Vec3d(s.wx, s.wy, s.wz) - static_bg0;
        sample.accel_mps2 = r680_vio::Vec3d(s.ax, s.ay, s.az) - static_ba0;
        vio.PushImu(sample);
      }
      r680_vio::StereoFrame sf;
      sf.timestamp_ns = hdr.timestamp_ns;
      sf.left_gray = cv::Mat(height, width, CV_8UC1, left_buf.data()).clone();
      sf.right_gray = cv::Mat(height, width, CV_8UC1, right_buf.data()).clone();
      process_stereo_frame(frame_idx, sf, /*tagged=*/false);
      ++frame_idx;
    }
  } else {
    // Decoupled industrial dual-rate mode:
    // - Main thread processes every 200 Hz IMU sample & emits IMU-propagated odometry immediately
    //   ('I <stamp_ns> <ox..oqw> <mx..mqw> <vx vy vz>'), never blocking on stereo BA!
    // - Background worker thread processes stereo frames concurrently & emits 'F <24 cols>'.
    struct PendingStereo {
      uint64_t fid = 0;
      r680_vio::StereoFrame sf;
    };
    std::mutex q_mutex;
    std::condition_variable q_cv;
    bool has_pending = false;
    PendingStereo pending;
    bool input_eof = false;

    std::thread stereo_worker([&]() {
      while (true) {
        PendingStereo job;
        {
          std::unique_lock<std::mutex> lk(q_mutex);
          q_cv.wait(lk, [&]() { return has_pending || input_eof; });
          if (!has_pending && input_eof) {
            break;
          }
          job = std::move(pending);
          has_pending = false;
          q_cv.notify_all();
        }
        process_stereo_frame(job.fid, job.sf, /*tagged=*/true);
      }
    });

    PacketHeader hdr{};
    std::optional<int64_t> last_output;
    while (ReadExact(stdin, &hdr, sizeof(hdr))) {
      // Bit 31 marks an IMU-only packet (no trailing images). A producer can
      // transmit these immediately, independently of the camera cadence.
      const bool imu_only = (hdr.num_imu & 0x80000000U) != 0;
      hdr.num_imu &= 0x7fffffffU;
      if (hdr.num_imu > 10000U) {
        std::fprintf(stderr, "[vio_las2_runner] Invalid num_imu=%u\n", hdr.num_imu);
        break;
      }
      imu_buf.resize(hdr.num_imu);
      if (hdr.num_imu > 0 && !ReadExact(stdin, imu_buf.data(), hdr.num_imu * sizeof(RawImuSample))) {
        break;
      }
      // Fast-path 200 Hz IMU push + instant IMU-propagated odometry output!
      for (const auto& s : imu_buf) {
        r680_vio::ImuSample sample;
        sample.timestamp_ns = s.timestamp_ns;
        sample.gyro_radps = r680_vio::Vec3d(s.wx, s.wy, s.wz) - static_bg0;
        sample.accel_mps2 = r680_vio::Vec3d(s.ax, s.ay, s.az) - static_ba0;
        vio.PushImu(sample);

        r680_vio::SE3d origin_inv_copy;
        bool origin_ready = false;
        {
          std::lock_guard<std::mutex> lock(origin_mutex);
          origin_ready = has_origin;
          if (origin_ready) origin_inv_copy = t_origin_inv;
        }
        if (origin_ready) {
          if (const auto pred = vio.PredictLatestOdometry();
              pred && (!last_output || pred->timestamp_ns > *last_output)) {
            last_output = pred->timestamp_ns;
            const r680_vio::SE3d t_odom_c0 = origin_inv_copy * (pred->t_w_b * config.rig.t_b_c0);
            const r680_vio::SE3d t_map_c0 = origin_inv_copy * (pred->MapPose() * config.rig.t_b_c0);
            const r680_vio::Vec3d v_w = origin_inv_copy.so3() * pred->velocity_w;
            const auto& po = t_odom_c0.translation();
            const auto qo = t_odom_c0.so3().unit_quaternion();
            const auto& pm = t_map_c0.translation();
            const auto qm = t_map_c0.so3().unit_quaternion();
            std::lock_guard<std::mutex> lock(out_mutex);
            std::printf(
                "I %lld "
                "%.7f %.7f %.7f %.7f %.7f %.7f %.7f "
                "%.7f %.7f %.7f %.7f %.7f %.7f %.7f "
                "%.4f %.4f %.4f\n",
                static_cast<long long>(pred->timestamp_ns), po.x(), po.y(), po.z(), qo.x(), qo.y(),
                qo.z(), qo.w(), pm.x(), pm.y(), pm.z(), qm.x(), qm.y(), qm.z(), qm.w(), v_w.x(),
                v_w.y(), v_w.z());
            std::fflush(stdout);
            ++imu_odom_emitted;
          }
        }
      }
      if (imu_only)
        continue;
      if (!ReadExact(stdin, left_buf.data(), img_bytes) ||
          !ReadExact(stdin, right_buf.data(), img_bytes)) {
        break;
      }

      // Non-blocking handoff to background stereo VIO worker (drop-to-latest unless --no-drop).
      r680_vio::StereoFrame sf;
      sf.timestamp_ns = hdr.timestamp_ns;
      sf.left_gray = cv::Mat(height, width, CV_8UC1, left_buf.data()).clone();
      sf.right_gray = cv::Mat(height, width, CV_8UC1, right_buf.data()).clone();
      {
        std::unique_lock<std::mutex> lk(q_mutex);
        if (no_drop) {
          q_cv.wait(lk, [&]() { return !has_pending; });
        } else if (has_pending) {
          ++stereo_dropped;
        }
        pending = {frame_idx, std::move(sf)};
        has_pending = true;
      }
      q_cv.notify_one();
      ++frame_idx;
    }

    {
      std::lock_guard<std::mutex> lk(q_mutex);
      input_eof = true;
    }
    q_cv.notify_all();
    stereo_worker.join();
  }

  if (enable_loop) {
    vio.FlushLoopClosure();
  }
  if (!dump_opt_traj_path.empty() && enable_loop && has_origin) {
    const auto opt_kfs = vio.OptimizedKeyframeTrajectory();
    std::ofstream ofs(dump_opt_traj_path);
    ofs << std::fixed << std::setprecision(7);
    ofs << "stamp_ns x y z qx qy qz qw\n";
    for (const auto& [ts_ns, t_map_b] : opt_kfs) {
      const r680_vio::SE3d t_c0 = t_origin_inv * (t_map_b * config.rig.t_b_c0);
      const auto& p = t_c0.translation();
      const auto q = t_c0.so3().unit_quaternion();
      ofs << ts_ns << " " << p.x() << " " << p.y() << " " << p.z() << " " << q.x() << " " << q.y()
          << " " << q.z() << " " << q.w() << "\n";
    }
  }

  if (stereo_processed > 0) {
    std::fprintf(
        stderr,
        "[vio_las2_runner] SUMMARY frames=%llu dropped=%llu imu_odom=%llu avg_fe=%.2fms "
        "avg_be=%.2fms avg_tot=%.2fms loops=%zu cyc_rej=%d host_rej=%d local_map=%d\n",
        static_cast<unsigned long long>(stereo_processed),
        static_cast<unsigned long long>(stereo_dropped),
        static_cast<unsigned long long>(imu_odom_emitted), fe_ms_sum / stereo_processed,
        be_ms_sum / stereo_processed, tot_ms_sum / stereo_processed, vio.LoopCount(), cyc_rej_sum,
        host_rej_sum, local_map_sum);
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "vio_las2_runner failed: " << e.what() << "\n";
  return 1;
}
