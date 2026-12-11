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
  if (argc != 4) {
    std::cerr << "usage: live_runner rectified_config.yaml hfnet.onnx new_output_directory\n";
    return 2;
  }
  cv::setNumThreads(2);
  auto config = r680_vio::VioConfig::LoadFromYaml(argv[1]);
  const std::string hfnet_model = argv[2], out_dir = argv[3];
  constexpr double cell_size = 0.05, rtabmap_rate_hz = 2.5;
  // Follow the Factor-VIO + RTAB-Map architecture:
  // 1) Shared HF-Net Post Processor inside hybrid_default frontend (2 ORT intra-op threads)
  // 2) Factor-VIO (r680_vio) outputs smooth odom -> base_link (internal loop manager OFF;
  //    RTAB-Map owns loop closure, map -> odom, 2D OccupancyGrid, 2.5D Elevation, 3D OctoMap).
  config.loop_closure.onnx_model_path = hfnet_model;
  config.loop_closure.enabled = false;

  const auto &cam = config.rig.left;
  const cv::Size img_size(cam.width, cam.height);
  const double baseline_m = (config.rig.t_b_c0.inverse() * config.rig.t_b_c1).translation().x();
  if (!(baseline_m > 0)) throw std::runtime_error("Expected rectified positive disparity");
  const rtabmap::StereoCameraModel stereo_model("TideSense", cam.fx, cam.fy, cam.cx, cam.cy,
      baseline_m, Se3ToRtabmap(config.rig.t_b_c0), img_size);
  std::cout << "TideSense stereo baseline=" << baseline_m << " fx=" << cam.fx
            << " shift_s=" << config.rig.cam_imu_time_offset_s << " hybrid="
            << config.frontend.enable_hybrid_frontend << std::endl;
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
  const char *ros_packet = std::getenv("R680_ROS_PACKET");
  if (!ros_packet && std::filesystem::exists(db_path)) throw std::runtime_error("Choose a fresh output directory");
  rtabmap::Rtabmap rtabmap;
  if (!ros_packet) rtabmap.init(params, db_path);

  r680_vio::StereoInertialVio vio(config);

  std::ofstream odom_tum(out_dir + "/odom.tum");
  std::ofstream map_rt_tum(out_dir + "/map_realtime.tum");
  odom_tum << std::fixed << std::setprecision(9);
  map_rt_tum << std::fixed << std::setprecision(9);

  rtabmap::LocalGridCache live_cache;
  rtabmap::OctoMap live_octomap(&live_cache, params);
  const double min_rtabmap_dt = 1.0 / rtabmap_rate_hz;
  int total_frames = 0, rtabmap_nodes = 0, rtabmap_loops = 0, rtabmap_prox_loops = 0;
  int total_hfnet_feats_sent = 0, total_hfnet_3d_sent = 0;
  double last_rtabmap_s = -1e9, sum_vio_ms = 0, sum_rtabmap_ms = 0;
  std::map<int, double> node_stamps;
  int64_t stamp;
  while (std::cin.read(reinterpret_cast<char*>(&stamp), sizeof(stamp))) {
    uint32_t count = 0;
    std::cin.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (!std::cin || count > 20000) throw std::runtime_error("Bad sensor packet");
    for (uint32_t i = 0; i < count; ++i) {
      int64_t ts;
      double si[6];
      std::cin.read(reinterpret_cast<char*>(&ts), sizeof(ts));
      std::cin.read(reinterpret_cast<char*>(si), sizeof(si));
      if (!std::cin) throw std::runtime_error("Incomplete IMU packet");
      r680_vio::ImuSample imu;
      imu.timestamp_ns = ts;
      imu.gyro_radps = Eigen::Map<r680_vio::Vec3d>(si);
      imu.accel_mps2 = Eigen::Map<r680_vio::Vec3d>(si + 3);
      vio.PushImu(imu);
    }
    r680_vio::StereoFrame frame;
    frame.timestamp_ns = stamp;
    for (cv::Mat* eye : {&frame.left_gray, &frame.right_gray}) {
      eye->create(img_size, CV_8U);
      std::cin.read(reinterpret_cast<char*>(eye->data), eye->total());
      if (!std::cin) throw std::runtime_error("Incomplete stereo packet");
    }
    ++total_frames;
    const auto tv0 = std::chrono::steady_clock::now();
    const auto est = vio.PushStereo(frame);
    const double vio_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
    sum_vio_ms += vio_ms;

    if (total_frames % 60 == 0)
      std::cout << "VIO frames=" << total_frames << " state=" << ToString(est.status) << " valid=" << est.valid_output
                << " stereo=" << est.stereo_features << " hfnet=" << vio.InferenceStats().successful << std::endl;
    if (!est.valid_output) continue;
    const double stamp_s = r680_vio::NsToSec(est.timestamp_ns);
    WriteTumPose(odom_tum, stamp_s, est.t_w_b);
    if (ros_packet) {
      const std::string temp = std::string(ros_packet) + ".tmp";
      std::ofstream packet(temp, std::ios::binary);
      const auto pos = est.t_w_b.translation();
      const auto quat = est.t_w_b.so3().unit_quaternion();
      const double pose[] = {pos.x(), pos.y(), pos.z(), quat.x(), quat.y(), quat.z(), quat.w()};
      packet.write(reinterpret_cast<const char*>(&stamp), sizeof(stamp));
      packet.write(reinterpret_cast<const char*>(pose), sizeof(pose));
      for (int r = 0; r < 6; ++r) for (int c = 0; c < 6; ++c) {
        double value = std::isfinite(est.pose_covariance(r, c))
                           ? std::clamp(est.pose_covariance(r, c), -1.0, 1.0)
                           : (r == c ? 1e-2 : 0.0);
        if (r == c) value = std::max(value, 4e-4);
        packet.write(reinterpret_cast<const char*>(&value), sizeof(value));
      }
      for (const auto *eye : {&frame.left_gray, &frame.right_gray})
        packet.write(reinterpret_cast<const char*>(eye->data), eye->total());
      packet.close();
      if (!packet) throw std::runtime_error("Cannot write aligned ROS input packet");
      std::filesystem::rename(temp, ros_packet);
      odom_tum.flush();
      continue;
    }
    const r680_vio::SE3d t_map_odom = RtabmapToSe3(rtabmap.getMapCorrection());
    WriteTumPose(map_rt_tum, stamp_s, t_map_odom * est.t_w_b);

    odom_tum.flush(); map_rt_tum.flush();

    // Feed RTAB-Map at keyframe cadence (~2.5 Hz) using shared HF-Net features + VIO Odometry.
    if (stamp_s - last_rtabmap_s >= min_rtabmap_dt) {
      last_rtabmap_s = stamp_s;
      const auto tr0 = std::chrono::steady_clock::now();

      const int node_id = rtabmap_nodes + 1;
      rtabmap::SensorData data(frame.left_gray, frame.right_gray, stereo_model, node_id, stamp_s);

      // Shared HF-Net Post Processor -> Local Features (2D rect + 3D base + 256d desc) + NetVLAD
      const auto neural = vio.ExtractLatestNeuralStereoFeatures(est.frame_id, est.timestamp_ns);
      if (!neural.keypoints_px.empty() &&
          neural.local_descriptors.cols() == static_cast<Eigen::Index>(neural.keypoints_px.size())) {
        const size_t n = neural.keypoints_px.size();
        const int dim = static_cast<int>(neural.local_descriptors.rows());
        std::vector<cv::Point2f> rect_pts(n);
        for (size_t i = 0; i < n; ++i)
          rect_pts[i] = cv::Point2f(neural.keypoints_px[i].x(), neural.keypoints_px[i].y());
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
        auto sig = rtabmap.getSignatureCopy(assigned_id, false, false, false, true, false, false);
        cv::Mat ground, obstacles, empty;
        sig.sensorData().uncompressDataConst(nullptr, nullptr, nullptr, nullptr, &ground, &obstacles, &empty);
        if (!ground.empty() || !obstacles.empty() || !empty.empty()) {
          live_cache.add(assigned_id, ground, obstacles, empty, sig.sensorData().gridCellSize(), sig.sensorData().gridViewPoint());
          live_octomap.update(rtabmap.getLocalOptimizedPoses());
          std::vector<int> obs, gnd;
          auto cloud = live_octomap.createCloud(0, &obs, nullptr, &gnd, true);
          std::ofstream out(out_dir + "/cloud.tmp", std::ios::binary);
          for (const auto* group : {&gnd, &obs}) {
            for (int idx : *group) {
              const auto &pt = cloud->points.at(idx);
              const float xyz[] = {pt.x, pt.y, pt.z};
              out.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
            }
          }
          out.close();
          std::filesystem::rename(out_dir + "/cloud.tmp", out_dir + "/cloud.xyz");
          if (rtabmap_nodes == 1 || rtabmap_nodes % 15 == 0)
            std::cout << "RTAB nodes=" << rtabmap_nodes << " points=" << (obs.size()+gnd.size())
                      << " hfnet_features=" << total_hfnet_feats_sent << std::endl;
        }
        if (rtabmap.getLoopClosureId() > 0) ++rtabmap_loops;
        if (rtabmap.getStatistics().proximityDetectionId() > 0) ++rtabmap_prox_loops;
      }
    }
  }

  if (ros_packet) std::_Exit(0);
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
