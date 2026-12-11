#include <rtabmap/core/GlobalDescriptor.h>
#include <rtabmap/core/Link.h>
#include <rtabmap/core/LocalGrid.h>
#include <rtabmap/core/Parameters.h>
#include <rtabmap/core/Rtabmap.h>
#include <rtabmap/core/SensorData.h>
#include <rtabmap/core/Signature.h>
#include <rtabmap/core/Statistics.h>
#include <rtabmap/core/StereoCameraModel.h>
#include <rtabmap/core/Transform.h>
#include <rtabmap/core/global_map/OccupancyGrid.h>
#include <rtabmap/core/global_map/OctoMap.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "r680_vio/vio_system.hpp"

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
    if (line.empty() || line[0] == '#') continue;
    std::stringstream ss(line);
    std::string tok;
    if (!std::getline(ss, tok, ',')) continue;
    r680_vio::ImuSample s;
    s.timestamp_ns = std::stoll(tok);
    double v[6];
    int k = 0;
    while (k < 6 && std::getline(ss, tok, ',')) v[k++] = std::stod(tok);
    if (k < 6) continue;
    s.gyro_radps = r680_vio::Vec3d(v[0], v[1], v[2]);
    s.accel_mps2 = r680_vio::Vec3d(v[3], v[4], v[5]);
    samples.push_back(s);
  }
  return samples;
}

std::vector<CamEntry> LoadCamCsv(const std::string& path) {
  std::vector<CamEntry> entries;
  std::ifstream ifs(path);
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty() || line[0] == '#') continue;
    const auto comma = line.find(',');
    if (comma == std::string::npos) continue;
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

rtabmap::Transform Se3ToRtabmap(const r680_vio::SE3d& se3) {
  const Eigen::Matrix3d R = se3.so3().matrix();
  const Eigen::Vector3d t = se3.translation();
  return rtabmap::Transform(
      static_cast<float>(R(0, 0)), static_cast<float>(R(0, 1)), static_cast<float>(R(0, 2)),
      static_cast<float>(t.x()), static_cast<float>(R(1, 0)), static_cast<float>(R(1, 1)),
      static_cast<float>(R(1, 2)), static_cast<float>(t.y()), static_cast<float>(R(2, 0)),
      static_cast<float>(R(2, 1)), static_cast<float>(R(2, 2)), static_cast<float>(t.z()));
}

r680_vio::SE3d RtabmapToSe3(const rtabmap::Transform& tf) {
  Eigen::Matrix3d R;
  R << tf(0, 0), tf(0, 1), tf(0, 2), tf(1, 0), tf(1, 1), tf(1, 2), tf(2, 0), tf(2, 1), tf(2, 2);
  Eigen::Vector3d t(tf.x(), tf.y(), tf.z());
  return r680_vio::SE3d(r680_vio::SO3d::fitToSO3(R), t);
}

void WriteTumPose(std::ostream& out, double stamp_s, const r680_vio::SE3d& pose) {
  const auto& p = pose.translation();
  const auto q = pose.so3().unit_quaternion();
  out << stamp_s << " " << p.x() << " " << p.y() << " " << p.z() << " " << q.x() << " " << q.y()
      << " " << q.z() << " " << q.w() << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "Usage: " << argv[0]
              << " <euroc_hybrid_default.yaml> <hfnet_model.onnx> <euroc_mav0_dir> <out_dir>"
                 " [--rtabmap-rate-hz <2.0>] [--cell-size <0.05>] [--max-frames <0>]\n";
    return 2;
  }

  auto config = r680_vio::VioConfig::LoadFromYaml(argv[1]);
  const std::string hfnet_model = argv[2];
  const std::string mav0 = argv[3];
  const std::string out_dir = argv[4];

  double rtabmap_rate_hz = 2.5;
  double cell_size = 0.05;
  size_t max_frames = 0;
  for (int i = 5; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--rtabmap-rate-hz" && i + 1 < argc) {
      rtabmap_rate_hz = std::stod(argv[++i]);
    } else if (arg == "--cell-size" && i + 1 < argc) {
      cell_size = std::stod(argv[++i]);
    } else if (arg == "--max-frames" && i + 1 < argc) {
      max_frames = static_cast<size_t>(std::stoul(argv[++i]));
    }
  }

  std::filesystem::create_directories(out_dir);

  // Follow the Factor-VIO + RTAB-Map architecture:
  // 1) Shared HF-Net Post Processor inside hybrid_default frontend (2 ORT intra-op threads)
  // 2) Factor-VIO (r680_vio) outputs smooth odom -> base_link (internal loop manager OFF;
  //    RTAB-Map owns loop closure, map -> odom, 2D OccupancyGrid, 2.5D Elevation, 3D OctoMap).
  config.loop_closure.onnx_model_path = hfnet_model;
  config.loop_closure.enabled = false;

  const auto imu_data = LoadImuCsv(mav0 + "/imu0/data.csv");
  const auto cam0_data = LoadCamCsv(mav0 + "/cam0/data.csv");
  const auto cam1_data = LoadCamCsv(mav0 + "/cam1/data.csv");
  if (cam0_data.empty() || cam1_data.empty()) {
    std::cerr << "Failed to load camera CSVs from " << mav0 << "\n";
    return 1;
  }

  // Precompute stereo rectification maps for RTAB-Map dense stereo & 3D/2D mapping.
  const cv::Size img_size(config.rig.left.width, config.rig.left.height);
  const cv::Mat K0 = (cv::Mat_<double>(3, 3) << config.rig.left.fx, 0.0, config.rig.left.cx, 0.0,
                      config.rig.left.fy, config.rig.left.cy, 0.0, 0.0, 1.0);
  const cv::Mat K1 = (cv::Mat_<double>(3, 3) << config.rig.right.fx, 0.0, config.rig.right.cx, 0.0,
                      config.rig.right.fy, config.rig.right.cy, 0.0, 0.0, 1.0);
  cv::Mat D0 = cv::Mat::zeros(1, 4, CV_64F);
  cv::Mat D1 = cv::Mat::zeros(1, 4, CV_64F);
  for (size_t i = 0; i < std::min<size_t>(4, config.rig.left.distortion.size()); ++i)
    D0.at<double>(0, static_cast<int>(i)) = config.rig.left.distortion[i];
  for (size_t i = 0; i < std::min<size_t>(4, config.rig.right.distortion.size()); ++i)
    D1.at<double>(0, static_cast<int>(i)) = config.rig.right.distortion[i];

  const r680_vio::SE3d t_c1_c0 = config.rig.t_b_c1.inverse() * config.rig.t_b_c0;
  cv::Mat R_10(3, 3, CV_64F), t_10(3, 1, CV_64F);
  for (int r = 0; r < 3; ++r) {
    t_10.at<double>(r, 0) = t_c1_c0.translation()(r);
    for (int c = 0; c < 3; ++c) R_10.at<double>(r, c) = t_c1_c0.so3().matrix()(r, c);
  }
  cv::Mat R1, R2, P1, P2, Q;
  cv::stereoRectify(K0, D0, K1, D1, img_size, R_10, t_10, R1, R2, P1, P2, Q,
                    cv::CALIB_ZERO_DISPARITY, 0.0, img_size);
  cv::Mat map0x, map0y, map1x, map1y;
  cv::initUndistortRectifyMap(K0, D0, R1, P1, img_size, CV_32FC1, map0x, map0y);
  cv::initUndistortRectifyMap(K1, D1, R2, P2, img_size, CV_32FC1, map1x, map1y);

  const double fx_rect = P1.at<double>(0, 0);
  const double fy_rect = P1.at<double>(1, 1);
  const double cx_rect = P1.at<double>(0, 2);
  const double cy_rect = P1.at<double>(1, 2);
  const double baseline_m = -P2.at<double>(0, 3) / P2.at<double>(0, 0);

  Eigen::Matrix3d R1_eig;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) R1_eig(r, c) = R1.at<double>(r, c);
  const r680_vio::SE3d t_b_c0_rect(
      r680_vio::SO3d::fitToSO3(config.rig.t_b_c0.so3().matrix() * R1_eig.transpose()),
      config.rig.t_b_c0.translation());

  const rtabmap::StereoCameraModel stereo_model("euroc_stereo", fx_rect, fy_rect, cx_rect, cy_rect,
                                                baseline_m, Se3ToRtabmap(t_b_c0_rect), img_size);
  std::cout << "[RTAB-Map] Rectified stereo: fx=" << fx_rect << " fy=" << fy_rect
            << " cx=" << cx_rect << " cy=" << cy_rect << " baseline=" << baseline_m << "m\n";

  // Configure RTAB-Map to consume external HF-Net Local Features + NetVLAD Global Descriptors
  // and Factor-VIO hybrid_default Odometry, building 2D OccupancyGrid + 3D OctoMap + g2o graph.
  rtabmap::ParametersMap params;
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kRtabmapDetectionRate(), "0"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kRtabmapImagesAlreadyRectified(), "true"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kRtabmapLoopThr(), "0.11"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kMemUseOdomFeatures(), "true"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kMemIncrementalMemory(), "true"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kMemSTMSize(), "15"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kMemImageKept(), "false"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kKpNNStrategy(), "1"));  // FLANN KDTree (float32 HF-Net)
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kKpNndrRatio(), "0.82"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kVisCorNNType(), "1"));  // FLANN KDTree
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kVisCorNNDR(), "0.82"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kVisEstimationType(), "1"));  // 3D->2D PnP
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kVisMinInliers(), "15"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kVisInlierDistance(), "0.1"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kRGBDEnabled(), "true"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kRGBDCreateOccupancyGrid(), "true"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kRGBDLinearUpdate(), "0.0"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kRGBDAngularUpdate(), "0.0"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kRGBDLoopClosureReextractFeatures(), "false"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kRGBDProximityBySpace(), "true"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kRGBDProximityPathMaxNeighbors(), "10"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kRGBDOptimizeMaxError(), "3.0"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kOptimizerStrategy(), "2"));  // GTSAM
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kOptimizerGravitySigma(), "0.05"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kOptimizerIterations(), "30"));
  // Dense 3D stereo + 2D/3D occupancy & OctoMap parameters
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kGridSensor(), "1"));  // stereo depth
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kGrid3D(), "true"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kGridCellSize(), std::to_string(cell_size)));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kGridRangeMin(), "0.4"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kGridRangeMax(), "6.0"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kGridDepthDecimation(), "2"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kGridRayTracing(), "true"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kGridNormalsSegmentation(), "true"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kGridMaxGroundAngle(), "45"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kGridNoiseFilteringRadius(), "0.15"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kGridNoiseFilteringMinNeighbors(), "5"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kStereoBMBlockSize(), "15"));
  params.insert(rtabmap::ParametersPair(rtabmap::Parameters::kStereoBMNumDisparities(), "64"));

  const std::string db_path = out_dir + "/rtabmap.db";
  std::filesystem::remove(db_path);
  rtabmap::Rtabmap rtabmap;
  rtabmap.init(params, db_path);

  r680_vio::StereoInertialVio vio(config);

  std::ofstream odom_tum(out_dir + "/odom.tum");
  std::ofstream map_rt_tum(out_dir + "/map_realtime.tum");
  odom_tum << std::fixed << std::setprecision(9);
  map_rt_tum << std::fixed << std::setprecision(9);

  const size_t total_frames =
      (max_frames > 0) ? std::min(max_frames, cam0_data.size()) : cam0_data.size();
  const auto imu_offset_ns = static_cast<r680_vio::TimestampNs>(
      std::llround(config.rig.cam_imu_time_offset_s * r680_vio::kSecToNs));
  const double min_rtabmap_dt = 1.0 / std::max(0.5, rtabmap_rate_hz);

  size_t imu_idx = 0, cam1_idx = 0;
  double last_rtabmap_s = -1e9;
  int rtabmap_nodes = 0;
  int rtabmap_loops = 0;
  int rtabmap_prox_loops = 0;
  int total_hfnet_feats_sent = 0;
  int total_hfnet_3d_sent = 0;
  double sum_vio_ms = 0.0;
  double sum_rtabmap_ms = 0.0;
  std::map<int, double> node_stamps;

  for (size_t fi = 0; fi < total_frames; ++fi) {
    const auto& c0 = cam0_data[fi];
    while (cam1_idx + 1 < cam1_data.size() &&
           std::abs(cam1_data[cam1_idx + 1].ts_ns - c0.ts_ns) <
               std::abs(cam1_data[cam1_idx].ts_ns - c0.ts_ns)) {
      ++cam1_idx;
    }
    if (std::abs(cam1_data[cam1_idx].ts_ns - c0.ts_ns) > 5'000'000) continue;
    while (imu_idx < imu_data.size() && imu_data[imu_idx].timestamp_ns <= c0.ts_ns + imu_offset_ns) {
      vio.PushImu(imu_data[imu_idx++]);
    }

    r680_vio::StereoFrame frame;
    frame.timestamp_ns = c0.ts_ns;
    frame.left_gray = cv::imread(mav0 + "/cam0/data/" + c0.filename, cv::IMREAD_GRAYSCALE);
    frame.right_gray =
        cv::imread(mav0 + "/cam1/data/" + cam1_data[cam1_idx].filename, cv::IMREAD_GRAYSCALE);
    if (frame.left_gray.empty() || frame.right_gray.empty()) continue;

    const auto tv0 = std::chrono::steady_clock::now();
    const auto est = vio.PushStereo(frame);
    const double vio_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
    sum_vio_ms += vio_ms;

    if (!est.valid_output) continue;
    const double stamp_s = r680_vio::NsToSec(est.timestamp_ns);
    WriteTumPose(odom_tum, stamp_s, est.t_w_b);
    const r680_vio::SE3d t_map_odom = RtabmapToSe3(rtabmap.getMapCorrection());
    WriteTumPose(map_rt_tum, stamp_s, t_map_odom * est.t_w_b);

    // Feed RTAB-Map at keyframe cadence (~2.5 Hz) using shared HF-Net features + VIO Odometry.
    if (stamp_s - last_rtabmap_s >= min_rtabmap_dt) {
      last_rtabmap_s = stamp_s;
      const auto tr0 = std::chrono::steady_clock::now();

      cv::Mat left_rect, right_rect;
      cv::remap(frame.left_gray, left_rect, map0x, map0y, cv::INTER_LINEAR);
      cv::remap(frame.right_gray, right_rect, map1x, map1y, cv::INTER_LINEAR);

      const int node_id = rtabmap_nodes + 1;
      rtabmap::SensorData data(left_rect, right_rect, stereo_model, node_id, stamp_s);

      // Shared HF-Net Post Processor -> Local Features (2D rect + 3D base + 256d desc) + NetVLAD
      const auto neural = vio.ExtractLatestNeuralStereoFeatures(est.frame_id, est.timestamp_ns);
      if (!neural.keypoints_px.empty() &&
          neural.local_descriptors.cols() == static_cast<Eigen::Index>(neural.keypoints_px.size())) {
        const size_t n = neural.keypoints_px.size();
        const int dim = static_cast<int>(neural.local_descriptors.rows());
        std::vector<cv::Point2f> raw_pts(n), rect_pts(n);
        for (size_t i = 0; i < n; ++i) {
          raw_pts[i] = cv::Point2f(static_cast<float>(neural.keypoints_px[i].x()),
                                   static_cast<float>(neural.keypoints_px[i].y()));
        }
        cv::undistortPoints(raw_pts, rect_pts, K0, D0, R1, P1);

        std::vector<cv::KeyPoint> kps;
        std::vector<cv::Point3f> kps3d;
        std::vector<size_t> valid_idx;
        kps.reserve(n);
        kps3d.reserve(n);
        valid_idx.reserve(n);
        const float kNaN = std::numeric_limits<float>::quiet_NaN();
        for (size_t i = 0; i < n; ++i) {
          if (rect_pts[i].x < 2.0f || rect_pts[i].y < 2.0f ||
              rect_pts[i].x >= static_cast<float>(img_size.width - 2) ||
              rect_pts[i].y >= static_cast<float>(img_size.height - 2)) {
            continue;
          }
          const float resp = (i < neural.scores.size()) ? neural.scores[i] : 1.0f;
          kps.emplace_back(rect_pts[i], 8.0f, -1.0f, resp, 0, -1);
          if (i < neural.has_3d.size() && neural.has_3d[i] && i < neural.keypoints_3d_cam.size()) {
            const r680_vio::Vec3d p_base = config.rig.t_b_c0 * neural.keypoints_3d_cam[i];
            kps3d.emplace_back(static_cast<float>(p_base.x()), static_cast<float>(p_base.y()),
                               static_cast<float>(p_base.z()));
            ++total_hfnet_3d_sent;
          } else {
            kps3d.emplace_back(kNaN, kNaN, kNaN);
          }
          valid_idx.push_back(i);
        }
        if (!valid_idx.empty()) {
          cv::Mat desc(static_cast<int>(valid_idx.size()), dim, CV_32F);
          for (size_t r = 0; r < valid_idx.size(); ++r) {
            const Eigen::Index col = static_cast<Eigen::Index>(valid_idx[r]);
            float* dst = desc.ptr<float>(static_cast<int>(r));
            for (int d = 0; d < dim; ++d) dst[d] = neural.local_descriptors(d, col);
          }
          data.setFeatures(kps, kps3d, desc);
          total_hfnet_feats_sent += static_cast<int>(valid_idx.size());
        }
      }
      if (neural.global_descriptor.size() > 0) {
        cv::Mat gdesc(1, static_cast<int>(neural.global_descriptor.size()), CV_32F);
        std::memcpy(gdesc.ptr<float>(0), neural.global_descriptor.data(),
                    static_cast<size_t>(neural.global_descriptor.size()) * sizeof(float));
        data.addGlobalDescriptor(rtabmap::GlobalDescriptor(1, gdesc));
      }

      // Odometry covariance (6x6 CV_64F)
      cv::Mat cov = cv::Mat::eye(6, 6, CV_64FC1) * 1e-4;
      for (int r = 0; r < 6; ++r)
        for (int c = 0; c < 6; ++c)
          if (std::isfinite(est.pose_covariance(r, c)))
            cov.at<double>(r, c) = std::clamp(est.pose_covariance(r, c), -1.0, 1.0);
      for (int d = 0; d < 3; ++d) cov.at<double>(d, d) = std::max(cov.at<double>(d, d), 2.5e-4);
      for (int d = 3; d < 6; ++d) cov.at<double>(d, d) = std::max(cov.at<double>(d, d), 1.0e-4);

      const bool added = rtabmap.process(data, Se3ToRtabmap(est.t_w_b), cov);
      const double rt_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
      sum_rtabmap_ms += rt_ms;
      if (added) {
        const int assigned_id = rtabmap.getLastLocationId();
        node_stamps[assigned_id] = stamp_s;
        ++rtabmap_nodes;
        if (rtabmap.getLoopClosureId() > 0) ++rtabmap_loops;
        if (rtabmap.getStatistics().proximityDetectionId() > 0) ++rtabmap_prox_loops;
      }
    }
  }

  // Extract RTAB-Map optimized graph + local 3D grids
  std::map<int, rtabmap::Transform> opt_poses;
  std::multimap<int, rtabmap::Link> links;
  std::map<int, rtabmap::Signature> signatures;
  rtabmap.getGraph(opt_poses, links, /*optimized=*/true, /*global=*/true, &signatures,
                   /*withImages=*/false, /*withScan=*/false, /*withUserData=*/false,
                   /*withGrid=*/true, /*withWords=*/false, /*withGlobalDescriptors=*/false);

  std::ofstream rtab_tum(out_dir + "/rtabmap_poses.tum");
  rtab_tum << std::fixed << std::setprecision(9);
  for (const auto& [id, tf] : opt_poses) {
    const auto it = node_stamps.find(id);
    if (it != node_stamps.end()) {
      WriteTumPose(rtab_tum, it->second, RtabmapToSe3(tf));
    }
  }

  std::ofstream links_ofs(out_dir + "/rtabmap_links.txt");
  int link_odom = 0, link_loop = 0, link_prox = 0;
  for (const auto& [from_id, lk] : links) {
    links_ofs << lk.from() << " " << lk.to() << " " << static_cast<int>(lk.type()) << "\n";
    if (lk.type() == rtabmap::Link::kNeighbor) ++link_odom;
    else if (lk.type() == rtabmap::Link::kGlobalClosure) ++link_loop;
    else if (lk.type() == rtabmap::Link::kLocalSpaceClosure ||
             lk.type() == rtabmap::Link::kLocalTimeClosure)
      ++link_prox;
  }

  // Assemble LocalGridCache -> 2D OccupancyGrid + 3D OctoMap + 2.5D Elevation GridMap
  rtabmap::LocalGridCache grid_cache;
  int nodes_with_grid = 0;
  for (const auto& [id, sig] : signatures) {
    cv::Mat ground, obstacles, empty;
    sig.sensorData().uncompressDataConst(nullptr, nullptr, nullptr, nullptr, &ground, &obstacles,
                                         &empty);
    if (!ground.empty() || !obstacles.empty() || !empty.empty()) {
      grid_cache.add(id, ground, obstacles, empty, sig.sensorData().gridCellSize(),
                     sig.sensorData().gridViewPoint());
      ++nodes_with_grid;
    }
  }

  // 1) 2D Map (OccupancyGrid)
  rtabmap::OccupancyGrid occ_grid(&grid_cache, params);
  occ_grid.update(opt_poses);
  float occ_xmin = 0.0f, occ_ymin = 0.0f;
  const cv::Mat occ_map = occ_grid.getMap(occ_xmin, occ_ymin);
  if (!occ_map.empty()) {
    cv::Mat vis(occ_map.size(), CV_8UC1, cv::Scalar(128));
    for (int r = 0; r < occ_map.rows; ++r) {
      const int8_t* src = occ_map.ptr<int8_t>(r);
      uint8_t* dst = vis.ptr<uint8_t>(r);
      for (int c = 0; c < occ_map.cols; ++c) {
        if (src[c] == 0) dst[c] = 240;        // Free
        else if (src[c] == 100) dst[c] = 15;  // Occupied
        else dst[c] = 128;                    // Unknown
      }
    }
    cv::imwrite(out_dir + "/map_2d_occupancy.png", vis);
    std::ofstream meta(out_dir + "/map_2d_meta.json");
    meta << "{\"xmin\":" << occ_xmin << ",\"ymin\":" << occ_ymin
         << ",\"cell_size\":" << occ_grid.getCellSize()
         << ",\"cols\":" << occ_map.cols << ",\"rows\":" << occ_map.rows << "}\n";
  }

  // 2) 3D Map (OctoMap) & 2.5D Elevation GridMap
  rtabmap::OctoMap octomap(&grid_cache, params);
  octomap.update(opt_poses);
  octomap.writeBinary(out_dir + "/map_3d.bt");
  std::vector<int> obs_idx, empty_idx, gnd_idx;
  auto cloud = octomap.createCloud(0, &obs_idx, &empty_idx, &gnd_idx, true);
  std::ofstream cloud_csv(out_dir + "/map_3d_cloud.csv");
  cloud_csv << std::fixed << std::setprecision(4) << "x,y,z,r,g,b,is_ground\n";
  std::vector<uint8_t> is_gnd(cloud ? cloud->size() : 0, 0);
  for (int idx : gnd_idx) {
    if (idx >= 0 && static_cast<size_t>(idx) < is_gnd.size()) is_gnd[static_cast<size_t>(idx)] = 1;
  }
  size_t occupied_voxels = 0;
  if (cloud) {
    for (int idx : gnd_idx) {
      const auto& p = cloud->points[static_cast<size_t>(idx)];
      cloud_csv << p.x << "," << p.y << "," << p.z << "," << static_cast<int>(p.r) << ","
                << static_cast<int>(p.g) << "," << static_cast<int>(p.b) << ",1\n";
      ++occupied_voxels;
    }
    for (int idx : obs_idx) {
      const auto& p = cloud->points[static_cast<size_t>(idx)];
      cloud_csv << p.x << "," << p.y << "," << p.z << "," << static_cast<int>(p.r) << ","
                << static_cast<int>(p.g) << "," << static_cast<int>(p.b) << ",0\n";
      ++occupied_voxels;
    }
  }

  const r680_vio::SE3d final_corr = RtabmapToSe3(rtabmap.getMapCorrection());
  const double map_tilt_deg =
      std::acos(std::clamp(final_corr.so3().matrix()(2, 2), -1.0, 1.0)) * 180.0 /
      3.14159265358979323846;
  const auto neural_stats = vio.InferenceStats();

  rtabmap.close(true);
  odom_tum.flush();
  map_rt_tum.flush();
  rtab_tum.flush();
  links_ofs.flush();
  cloud_csv.flush();
  std::cout << "RTABMAP_SUMMARY nodes=" << rtabmap_nodes
            << " opt_poses=" << opt_poses.size()
            << " nodes_with_grid=" << nodes_with_grid
            << " global_loops=" << rtabmap_loops
            << " prox_loops=" << rtabmap_prox_loops
            << " graph_links(odom/loop/prox)=" << link_odom << "/" << link_loop << "/" << link_prox
            << " hfnet_infs=" << neural_stats.successful
            << " hfnet_feats_sent=" << total_hfnet_feats_sent
            << " hfnet_3d_sent=" << total_hfnet_3d_sent
            << " occ_size=" << occ_map.cols << "x" << occ_map.rows
            << " octomap_voxels=" << occupied_voxels
            << " gnd_voxels=" << gnd_idx.size()
            << " obs_voxels=" << obs_idx.size()
            << " map_tilt_deg=" << map_tilt_deg
            << " avg_vio_ms=" << (total_frames > 0 ? sum_vio_ms / total_frames : 0.0)
            << " avg_rtabmap_ms=" << (rtabmap_nodes > 0 ? sum_rtabmap_ms / rtabmap_nodes : 0.0)
            << "\n"
            << std::flush;
  // Avoid static destructor collision when host /usr/local/lib/libg2o and ROS libg2o coexist.
  std::_Exit(0);
}
