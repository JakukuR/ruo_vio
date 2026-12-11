#include "r680_vio/loop/pose_graph.hpp"

#include <g2o/core/base_binary_edge.h>
#include <g2o/core/base_vertex.h>
#include <g2o/core/block_solver.h>
#include <g2o/core/optimization_algorithm_levenberg.h>
#include <g2o/core/robust_kernel_impl.h>
#include <g2o/core/sparse_optimizer.h>
#include <g2o/solvers/eigen/linear_solver_eigen.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <opencv2/calib3d.hpp>
#include <queue>
#include <unordered_set>

namespace r680_vio {
namespace {

double WrapPi(double angle) {
  while (angle > std::numbers::pi) {
    angle -= 2.0 * std::numbers::pi;
  }
  while (angle < -std::numbers::pi) {
    angle += 2.0 * std::numbers::pi;
  }
  return angle;
}

double ExtractYaw(const Mat3d& r) {
  return std::atan2(r(1, 0), r(0, 0));
}

Mat3d RotZ(double yaw) {
  const double c = std::cos(yaw);
  const double s = std::sin(yaw);
  Mat3d r = Mat3d::Identity();
  r(0, 0) = c;
  r(0, 1) = -s;
  r(1, 0) = s;
  r(1, 1) = c;
  return r;
}

struct Pose4DoF {
  Vec3d p = Vec3d::Zero();
  double yaw = 0.0;
};

// Custom g2o 4-DoF vertex optimizing only (x, y, z, yaw); roll & pitch stay fixed to VIO gravity.
class Vertex4DoF final : public g2o::BaseVertex<4, Pose4DoF> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  void setToOriginImpl() override { _estimate = Pose4DoF{}; }

  void oplusImpl(const double* update) override {
    _estimate.p.x() += update[0];
    _estimate.p.y() += update[1];
    _estimate.p.z() += update[2];
    _estimate.yaw = WrapPi(_estimate.yaw + update[3]);
  }

  bool read(std::istream&) override { return false; }
  bool write(std::ostream&) const override { return false; }
};

// Custom g2o 4-DoF relative pose edge in gravity-aligned frame of vertex i:
//   e_p   = R_z(-yaw_i) * (p_j - p_i) - dp_ij
//   e_yaw = WrapPi(yaw_j - yaw_i - dyaw_ij)
class Edge4DoF final : public g2o::BaseBinaryEdge<4, Pose4DoF, Vertex4DoF, Vertex4DoF> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  void computeError() override {
    const auto* vi = static_cast<const Vertex4DoF*>(_vertices[0]);
    const auto* vj = static_cast<const Vertex4DoF*>(_vertices[1]);
    const Mat3d rz_inv = RotZ(-vi->estimate().yaw);
    const Vec3d dp_pred = rz_inv * (vj->estimate().p - vi->estimate().p);
    _error.head<3>() = dp_pred - _measurement.p;
    _error(3) = WrapPi(vj->estimate().yaw - vi->estimate().yaw - _measurement.yaw);
  }

  void linearizeOplus() override {
    const auto* vi = static_cast<const Vertex4DoF*>(_vertices[0]);
    const auto* vj = static_cast<const Vertex4DoF*>(_vertices[1]);
    const double yaw_i = vi->estimate().yaw;
    const double c = std::cos(yaw_i);
    const double s = std::sin(yaw_i);
    const Mat3d rz_inv = RotZ(-yaw_i);
    const Vec3d d = vj->estimate().p - vi->estimate().p;

    _jacobianOplusXi.setZero();
    _jacobianOplusXi.block<3, 3>(0, 0) = -rz_inv;
    _jacobianOplusXi(0, 3) = -s * d.x() + c * d.y();
    _jacobianOplusXi(1, 3) = -c * d.x() - s * d.y();
    _jacobianOplusXi(2, 3) = 0.0;
    _jacobianOplusXi(3, 3) = -1.0;

    _jacobianOplusXj.setZero();
    _jacobianOplusXj.block<3, 3>(0, 0) = rz_inv;
    _jacobianOplusXj(3, 3) = 1.0;
  }

  bool read(std::istream&) override { return false; }
  bool write(std::ostream&) const override { return false; }
};

}  // namespace

LoopGeometryVerifier::LoopGeometryVerifier(const LoopGeometryConfig& config,
                                           const CameraIntrinsics& left_cam, const SE3d& t_b_c0)
    : config_(config), cam_left_(CameraModel::Create(left_cam)), t_b_c0_(t_b_c0) {}

VerifiedLoopConstraint LoopGeometryVerifier::Verify(const LoopKeyframeFeatures& query_kf,
                                                    const LoopKeyframeFeatures& match_kf,
                                                    const LoopMatchCandidate& candidate) const {
  VerifiedLoopConstraint result;
  result.from_id = match_kf.frame_id;
  result.to_id = query_kf.frame_id;
  result.global_similarity = candidate.global_similarity;

  if (query_kf.descriptor_type != match_kf.descriptor_type) {
    return result;
  }

  std::vector<cv::Point3f> obj_pts;
  std::vector<cv::Point2f> img_pts;
  obj_pts.reserve(candidate.local_matches.size());
  img_pts.reserve(candidate.local_matches.size());

  for (const auto& [q_idx, m_idx] : candidate.local_matches) {
    if (m_idx < 0 || static_cast<size_t>(m_idx) >= match_kf.has_3d.size() ||
        match_kf.has_3d[static_cast<size_t>(m_idx)] == 0) {
      continue;
    }
    if (q_idx < 0 || static_cast<size_t>(q_idx) >= query_kf.keypoints_px.size()) {
      continue;
    }
    // Unproject query pixel to camera bearing ray and project onto unit z=1 pinhole plane.
    // This makes solvePnPRansac work identically for both PinholeRadTan and DoubleSphere fisheye.
    Vec3d bearing;
    if (!cam_left_->Unproject(query_kf.keypoints_px[static_cast<size_t>(q_idx)], &bearing) ||
        bearing.z() <= 0.05) {
      continue;
    }
    const Vec3d& p3 = match_kf.keypoints_3d_cam[static_cast<size_t>(m_idx)];
    if (!p3.allFinite() || p3.z() <= 0.15 || p3.z() > 15.0) {
      continue;
    }
    obj_pts.emplace_back(static_cast<float>(p3.x()), static_cast<float>(p3.y()),
                         static_cast<float>(p3.z()));
    img_pts.emplace_back(static_cast<float>(bearing.x() / bearing.z()),
                         static_cast<float>(bearing.y() / bearing.z()));
  }

  if (static_cast<int>(obj_pts.size()) < config_.min_pnp_inliers) {
    return result;
  }

  const cv::Mat k_ident = cv::Mat::eye(3, 3, CV_64F);
  const cv::Mat dist_zero = cv::Mat::zeros(4, 1, CV_64F);
  cv::Mat rvec;
  cv::Mat tvec;
  cv::Mat inliers;

  const bool ok = cv::solvePnPRansac(
      obj_pts, img_pts, k_ident, dist_zero, rvec, tvec, false, config_.ransac_iterations,
      static_cast<float>(config_.ransac_reproj_thresh_rad), 0.995, inliers, cv::SOLVEPNP_EPNP);
  if (!ok || inliers.rows < config_.min_pnp_inliers) {
    return result;
  }
  const double inlier_ratio =
      static_cast<double>(inliers.rows) / static_cast<double>(std::max<size_t>(1, obj_pts.size()));
  if (inlier_ratio < config_.min_inlier_ratio) {
    return result;
  }

  // Refine pose on inliers only using iterative Levenberg-Marquardt PnP.
  std::vector<cv::Point3f> inlier_obj;
  std::vector<cv::Point2f> inlier_img;
  inlier_obj.reserve(static_cast<size_t>(inliers.rows));
  inlier_img.reserve(static_cast<size_t>(inliers.rows));
  for (int i = 0; i < inliers.rows; ++i) {
    const int idx = inliers.at<int>(i, 0);
    inlier_obj.push_back(obj_pts[static_cast<size_t>(idx)]);
    inlier_img.push_back(img_pts[static_cast<size_t>(idx)]);
  }
  cv::solvePnP(inlier_obj, inlier_img, k_ident, dist_zero, rvec, tvec, true,
               cv::SOLVEPNP_ITERATIVE);

  cv::Mat r_cv;
  cv::Rodrigues(rvec, r_cv);
  Mat3d r_q_m;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      r_q_m(r, c) = r_cv.at<double>(r, c);
    }
  }
  const Vec3d t_q_m(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
  if (!r_q_m.allFinite() || !t_q_m.allFinite() || t_q_m.norm() > config_.max_loop_translation_m) {
    return result;
  }

  // Verify tight post-refinement reprojection error in normalized bearing coordinates.
  double reproj_sum = 0.0;
  for (size_t i = 0; i < inlier_obj.size(); ++i) {
    const Vec3d pm(inlier_obj[i].x, inlier_obj[i].y, inlier_obj[i].z);
    const Vec3d pq = r_q_m * pm + t_q_m;
    if (pq.z() <= 0.05) {
      return result;
    }
    const double dx = pq.x() / pq.z() - static_cast<double>(inlier_img[i].x);
    const double dy = pq.y() / pq.z() - static_cast<double>(inlier_img[i].y);
    reproj_sum += std::hypot(dx, dy);
  }
  const double mean_reproj = reproj_sum / static_cast<double>(inlier_obj.size());
  if (mean_reproj > config_.max_refined_reproj_rad) {
    return result;
  }

  // solvePnP yields T_{c_query, c_match}; convert to T_{b_match, b_query}.
  const SE3d t_cq_cm(SO3d(r_q_m), t_q_m);
  result.t_b_from_to = t_b_c0_ * t_cq_cm.inverse() * t_b_c0_.inverse();
  result.num_inliers = inliers.rows;
  result.valid = true;
  return result;
}

PoseGraph6DoF::PoseGraph6DoF(const PoseGraphConfig& config) : config_(config) {}

void PoseGraph6DoF::Reset() {
  kf_order_.clear();
  raw_odom_poses_.clear();
  optimized_poses_.clear();
  kf_segments_.clear();
  odom_edges_.clear();
  loop_edges_.clear();
  t_map_odom_ = SE3d();
  latest_segment_merged_ = true;
}

void PoseGraph6DoF::AddKeyframe(FrameId id, const SE3d& t_odom_b, uint32_t segment_id) {
  if (raw_odom_poses_.contains(id)) {
    return;
  }
  if (!kf_order_.empty()) {
    const FrameId prev_id = kf_order_.back();
    if (kf_segments_.at(prev_id) == segment_id) {
      const SE3d rel = raw_odom_poses_.at(prev_id).inverse() * t_odom_b;
      odom_edges_.push_back({prev_id, id, rel});
    } else {
      // Entering a new re-initialized odometry segment: do NOT connect with an odometry edge;
      // wait for a verified cross-segment loop closure to align this segment into Segment 0's map.
      latest_segment_merged_ = false;
    }
  }
  kf_order_.push_back(id);
  raw_odom_poses_[id] = t_odom_b;
  kf_segments_[id] = segment_id;
  optimized_poses_[id] = latest_segment_merged_ ? (t_map_odom_ * t_odom_b) : t_odom_b;
}

bool PoseGraph6DoF::AddLoopConstraint(const VerifiedLoopConstraint& constraint) {
  if (!constraint.valid || !raw_odom_poses_.contains(constraint.from_id) ||
      !raw_odom_poses_.contains(constraint.to_id) || constraint.from_id == constraint.to_id) {
    return false;
  }
  loop_edges_.push_back(constraint);
  return true;
}

bool PoseGraph6DoF::Optimize() {
  if (kf_order_.size() < 2 || loop_edges_.empty()) {
    return false;
  }

  // BFS from the global anchor (kf_order_.front()) over odometry + loop edges to:
  // (1) find all keyframes connected to Segment 0's map frame, and
  // (2) seed newly merged re-initialized segments with accurate initial 4-DoF poses before LM.
  struct AdjEdge {
    FrameId neighbor = 0;
    SE3d t_curr_neighbor;
    bool is_loop = false;
  };
  std::unordered_map<FrameId, std::vector<AdjEdge>> adj;
  for (const auto& oe : odom_edges_) {
    adj[oe.from_id].push_back({oe.to_id, oe.t_from_to, false});
    adj[oe.to_id].push_back({oe.from_id, oe.t_from_to.inverse(), false});
  }
  for (const auto& le : loop_edges_) {
    adj[le.from_id].push_back({le.to_id, le.t_b_from_to, true});
    adj[le.to_id].push_back({le.from_id, le.t_b_from_to.inverse(), true});
  }

  std::unordered_set<FrameId> connected;
  std::unordered_map<FrameId, SE3d> init_poses;
  std::queue<FrameId> q;
  const FrameId root_id = kf_order_.front();
  const uint32_t root_seg = kf_segments_.at(root_id);
  connected.insert(root_id);
  init_poses[root_id] = optimized_poses_.at(root_id);
  q.push(root_id);
  while (!q.empty()) {
    const FrameId u = q.front();
    q.pop();
    const auto it_adj = adj.find(u);
    if (it_adj == adj.end()) {
      continue;
    }
    const SE3d& pose_u = init_poses.at(u);
    for (const auto& e : it_adj->second) {
      if (connected.contains(e.neighbor)) {
        continue;
      }
      connected.insert(e.neighbor);
      if (kf_segments_.at(e.neighbor) == root_seg) {
        init_poses[e.neighbor] = optimized_poses_.at(e.neighbor);
      } else {
        // Propagate global map pose across cross-segment loop or along merged segment odom.
        init_poses[e.neighbor] = pose_u * e.t_curr_neighbor;
      }
      q.push(e.neighbor);
    }
  }
  if (connected.size() < 2) {
    return false;
  }

  using BlockSolverType = g2o::BlockSolver<g2o::BlockSolverTraits<4, 4>>;
  using LinearSolverType = g2o::LinearSolverEigen<BlockSolverType::PoseMatrixType>;

  auto linear_solver = std::make_unique<LinearSolverType>();
  auto block_solver = std::make_unique<BlockSolverType>(std::move(linear_solver));
  auto* algo = new g2o::OptimizationAlgorithmLevenberg(std::move(block_solver));

  g2o::SparseOptimizer optimizer;
  optimizer.setAlgorithm(algo);
  optimizer.setVerbose(false);

  // Decompose each VIO keyframe pose into R_z(yaw) * R_rp so roll/pitch stay strictly immutable.
  std::unordered_map<FrameId, int> id_to_vid;
  std::unordered_map<FrameId, Mat3d> fixed_rp;
  std::unordered_map<FrameId, double> raw_yaw;
  int next_vid = 0;
  for (const FrameId kf_id : kf_order_) {
    if (!connected.contains(kf_id)) {
      continue;
    }
    const SE3d& raw_pose = raw_odom_poses_.at(kf_id);
    const double yaw0 = ExtractYaw(raw_pose.so3().matrix());
    raw_yaw[kf_id] = yaw0;
    fixed_rp[kf_id] = RotZ(-yaw0) * raw_pose.so3().matrix();

    const SE3d& opt_pose = init_poses.at(kf_id);
    auto* v = new Vertex4DoF();
    v->setId(next_vid);
    v->setEstimate(Pose4DoF{opt_pose.translation(), ExtractYaw(opt_pose.so3().matrix())});
    if (kf_id == root_id) {
      v->setFixed(true);
    }
    optimizer.addVertex(v);
    id_to_vid[kf_id] = next_vid++;
  }

  Eigen::Matrix4d info_odom = Eigen::Matrix4d::Zero();
  info_odom.block<3, 3>(0, 0) =
      Mat3d::Identity() * (1.0 / (config_.odom_trans_sigma_m * config_.odom_trans_sigma_m));
  info_odom(3, 3) = 1.0 / (config_.odom_rot_sigma_rad * config_.odom_rot_sigma_rad);

  Eigen::Matrix4d info_loop = Eigen::Matrix4d::Zero();
  info_loop.block<3, 3>(0, 0) =
      Mat3d::Identity() * (1.0 / (config_.loop_trans_sigma_m * config_.loop_trans_sigma_m));
  info_loop(3, 3) = 1.0 / (config_.loop_rot_sigma_rad * config_.loop_rot_sigma_rad);

  for (const auto& oe : odom_edges_) {
    if (!id_to_vid.contains(oe.from_id) || !id_to_vid.contains(oe.to_id)) {
      continue;
    }
    const SE3d& ti = raw_odom_poses_.at(oe.from_id);
    const SE3d& tj = raw_odom_poses_.at(oe.to_id);
    const double yi = raw_yaw.at(oe.from_id);
    const double yj = raw_yaw.at(oe.to_id);
    Pose4DoF meas;
    meas.p = RotZ(-yi) * (tj.translation() - ti.translation());
    meas.yaw = WrapPi(yj - yi);

    auto* e = new Edge4DoF();
    e->setVertex(0, optimizer.vertex(id_to_vid.at(oe.from_id)));
    e->setVertex(1, optimizer.vertex(id_to_vid.at(oe.to_id)));
    e->setMeasurement(meas);
    e->setInformation(info_odom);
    optimizer.addEdge(e);
  }

  int active_loops = 0;
  for (const auto& le : loop_edges_) {
    if (!id_to_vid.contains(le.from_id) || !id_to_vid.contains(le.to_id)) {
      continue;
    }
    const Mat3d& rp_i = fixed_rp.at(le.from_id);
    const Mat3d& rp_j = fixed_rp.at(le.to_id);
    Pose4DoF meas;
    meas.p = rp_i * le.t_b_from_to.translation();
    const Mat3d r_yaw_rel = rp_i * le.t_b_from_to.so3().matrix() * rp_j.transpose();
    meas.yaw = ExtractYaw(r_yaw_rel);

    auto* e = new Edge4DoF();
    e->setVertex(0, optimizer.vertex(id_to_vid.at(le.from_id)));
    e->setVertex(1, optimizer.vertex(id_to_vid.at(le.to_id)));
    e->setMeasurement(meas);
    e->setInformation(info_loop);
    auto* rk = new g2o::RobustKernelHuber();
    rk->setDelta(config_.robust_kernel_delta);
    e->setRobustKernel(rk);
    optimizer.addEdge(e);
    ++active_loops;
  }
  if (active_loops == 0) {
    return false;
  }

  optimizer.initializeOptimization();
  optimizer.optimize(config_.max_iterations);

  for (const FrameId kf_id : kf_order_) {
    if (!id_to_vid.contains(kf_id)) {
      continue;
    }
    const auto* v = static_cast<const Vertex4DoF*>(optimizer.vertex(id_to_vid.at(kf_id)));
    const Mat3d r_opt = RotZ(v->estimate().yaw) * fixed_rp.at(kf_id);
    optimized_poses_[kf_id] = SE3d(SO3d::fitToSO3(r_opt), v->estimate().p);
  }

  const FrameId latest_id = kf_order_.back();
  if (id_to_vid.contains(latest_id)) {
    const auto* v_last = static_cast<const Vertex4DoF*>(optimizer.vertex(id_to_vid.at(latest_id)));
    const double dyaw = WrapPi(v_last->estimate().yaw - raw_yaw.at(latest_id));
    const SO3d r_map_odom = SO3d::rotZ(dyaw);
    const Vec3d t_map_odom =
        v_last->estimate().p - r_map_odom * raw_odom_poses_.at(latest_id).translation();
    t_map_odom_ = SE3d(r_map_odom, t_map_odom);
    latest_segment_merged_ = true;
  } else {
    latest_segment_merged_ = false;
  }
  return true;
}

std::optional<SE3d> PoseGraph6DoF::OptimizedPose(FrameId id) const {
  const auto it = optimized_poses_.find(id);
  if (it == optimized_poses_.end()) {
    return std::nullopt;
  }
  return it->second;
}

std::optional<SE3d> PoseGraph6DoF::RawOdomPose(FrameId id) const {
  const auto it = raw_odom_poses_.find(id);
  if (it == raw_odom_poses_.end()) {
    return std::nullopt;
  }
  return it->second;
}

std::optional<uint32_t> PoseGraph6DoF::KeyframeSegment(FrameId id) const {
  const auto it = kf_segments_.find(id);
  if (it == kf_segments_.end()) {
    return std::nullopt;
  }
  return it->second;
}

std::vector<std::pair<FrameId, SE3d>> PoseGraph6DoF::AllOptimizedPoses() const {
  std::vector<std::pair<FrameId, SE3d>> out;
  out.reserve(kf_order_.size());
  for (const FrameId id : kf_order_) {
    out.emplace_back(id, optimized_poses_.at(id));
  }
  return out;
}

AsyncLoopClosureManager::AsyncLoopClosureManager(const HfNetPostProcConfig& loop_cfg,
                                                 const LoopGeometryConfig& geom_cfg,
                                                 const PoseGraphConfig& pg_cfg,
                                                 const CameraIntrinsics& left_cam,
                                                 const SE3d& t_b_c0,
                                                 std::shared_ptr<INeuralFeatureBackend> backend)
    : backend_(std::move(backend)),
      detector_(loop_cfg),
      verifier_(geom_cfg, left_cam, t_b_c0),
      pose_graph_(pg_cfg),
      worker_([this](std::stop_token st) { WorkerLoop(st); }) {}

AsyncLoopClosureManager::~AsyncLoopClosureManager() {
  worker_.request_stop();
  queue_cv_.notify_all();
}

void AsyncLoopClosureManager::SubmitKeyframeFeatures(FrameId id, const SE3d& t_odom_b,
                                                     LoopKeyframeFeatures features,
                                                     uint32_t segment_id) {
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (queue_.size() >= 512) {
      queue_.pop_front();
    }
    Job job;
    job.id = id;
    job.segment_id = segment_id;
    job.ts_ns = features.timestamp_ns;
    job.t_odom_b = t_odom_b;
    job.features = std::move(features);
    queue_.push_back(std::move(job));
  }
  queue_cv_.notify_one();
}

void AsyncLoopClosureManager::SubmitKeyframeImage(FrameId id, TimestampNs ts_ns,
                                                  const SE3d& t_odom_b, cv::Mat left_gray,
                                                  uint32_t segment_id) {
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (queue_.size() >= 64) {
      queue_.pop_front();
    }
    Job job;
    job.id = id;
    job.segment_id = segment_id;
    job.ts_ns = ts_ns;
    job.t_odom_b = t_odom_b;
    job.left_gray = std::move(left_gray);
    queue_.push_back(std::move(job));
  }
  queue_cv_.notify_one();
}

void AsyncLoopClosureManager::SubmitOdometryOnly(FrameId id, const SE3d& t_odom_b,
                                                 uint32_t segment_id) {
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    Job job;
    job.id = id;
    job.segment_id = segment_id;
    job.t_odom_b = t_odom_b;
    queue_.push_back(std::move(job));
  }
  queue_cv_.notify_one();
}

void AsyncLoopClosureManager::WaitUntilIdle() {
  std::unique_lock<std::mutex> lock(queue_mutex_);
  queue_cv_.wait(lock, [this] { return queue_.empty() && !worker_busy_; });
}

void AsyncLoopClosureManager::Reset() {
  std::unique_lock<std::mutex> queue_lock(queue_mutex_);
  queue_.clear();
  queue_cv_.wait(queue_lock, [this] { return !worker_busy_; });
  // A producer can enqueue while the wait releases the queue lock. Those jobs
  // also precede the reset and must not enter the new graph.
  queue_.clear();
  std::lock_guard<std::mutex> state_lock(state_mutex_);
  detector_.Reset();
  pose_graph_.Reset();
  feature_store_.clear();
  pending_loop_.reset();
  loop_count_.store(0);
  std::lock_guard<std::mutex> publish(correction_mutex_);
  t_map_odom_ = SE3d();
  queue_cv_.notify_all();
}

SE3d AsyncLoopClosureManager::MapFromOdom() const {
  std::lock_guard<std::mutex> lock(correction_mutex_);
  return t_map_odom_;
}

bool AsyncLoopClosureManager::IsLatestSegmentMerged() const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  return pose_graph_.IsLatestSegmentMerged();
}

std::optional<SE3d> AsyncLoopClosureManager::OptimizedPose(FrameId id) const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  return pose_graph_.OptimizedPose(id);
}

std::vector<std::pair<FrameId, SE3d>> AsyncLoopClosureManager::AllOptimizedPoses() const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  return pose_graph_.AllOptimizedPoses();
}

std::optional<SE3d> AsyncLoopClosureManager::TryRelocalize(
    const LoopKeyframeFeatures& query_kf) const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  if (query_kf.global_descriptor.size() == 0 || feature_store_.empty()) {
    return std::nullopt;
  }
  LoopKeyframeFeatures probe = query_kf;
  // Use a large synthetic frame_id so QueryLoop searches all stored historical keyframes.
  probe.frame_id = std::numeric_limits<FrameId>::max() / 2;
  const auto candidates = detector_.QueryLoop(probe, 5);
  for (const auto& cand : candidates) {
    const auto it = feature_store_.find(cand.match_frame_id);
    if (it == feature_store_.end()) {
      continue;
    }
    const auto verified = verifier_.Verify(probe, it->second, cand);
    if (!verified.valid) {
      continue;
    }
    const auto match_odom = pose_graph_.RawOdomPose(cand.match_frame_id);
    if (!match_odom.has_value()) {
      continue;
    }
    return (*match_odom) * verified.t_b_from_to;
  }
  return std::nullopt;
}

void AsyncLoopClosureManager::WorkerLoop(std::stop_token stoken) {
  while (!stoken.stop_requested()) {
    Job job;
    {
      std::unique_lock<std::mutex> lock(queue_mutex_);
      queue_cv_.wait(lock, stoken, [this] { return !queue_.empty(); });
      if (stoken.stop_requested()) {
        break;
      }
      job = std::move(queue_.front());
      queue_.pop_front();
      worker_busy_ = true;
    }

    LoopKeyframeFeatures kf_feats;
    bool has_feats = false;
    if (job.features.has_value()) {
      kf_feats = std::move(*job.features);
      has_feats = true;
    } else if (backend_ && !job.left_gray.empty()) {
      HfNetRawOutput raw;
      if (backend_->Infer(job.left_gray, &raw)) {
        kf_feats =
            detector_.PostProcess(job.id, job.ts_ns, job.left_gray.cols, job.left_gray.rows, raw);
        has_feats = true;
      }
    }

    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      pose_graph_.AddKeyframe(job.id, job.t_odom_b, job.segment_id);

      if (has_feats) {
        const auto candidates = detector_.QueryLoop(kf_feats, 3);
        bool added_loop = false;
        for (const auto& cand : candidates) {
          const auto it = feature_store_.find(cand.match_frame_id);
          if (it == feature_store_.end()) {
            continue;
          }
          const auto verified = verifier_.Verify(kf_feats, it->second, cand);
          if (!verified.valid) {
            continue;
          }
          // Gravity-tilt consistency check: VIO already knows roll/pitch accurately from gravity,
          // so reject false-positive loops whose relative rotation contradicts gravity direction.
          const auto match_ref = pose_graph_.OptimizedPose(cand.match_frame_id);
          if (match_ref.has_value()) {
            const Mat3d r_pred_to =
                match_ref->so3().matrix() * verified.t_b_from_to.so3().matrix();
            const Vec3d g_pred = r_pred_to.row(2).transpose();
            const Vec3d g_vio = job.t_odom_b.so3().matrix().row(2).transpose();
            const double cos_tilt = std::clamp(g_pred.dot(g_vio), -1.0, 1.0);
            if (std::acos(cos_tilt) > verifier_.Config().max_gravity_tilt_diff_rad) {
              continue;
            }
          }
          if (verifier_.Config().require_temporal_consistency && match_ref.has_value()) {
            // Implied transform T_corr = T_map_from * T_loop * T_odom_to^{-1} (constant within a
            // segment AND constant across cross-segment re-initialization merges).
            const SE3d t_corr = (*match_ref) * verified.t_b_from_to * job.t_odom_b.inverse();
            bool confirmed = false;
            if (pending_loop_.has_value()) {
              const auto& [prev_c, prev_corr] = *pending_loop_;
              const SE3d diff = prev_corr.inverse() * t_corr;
              if (verified.to_id > prev_c.to_id && verified.to_id <= prev_c.to_id + 180 &&
                  diff.translation().norm() < 0.35 && diff.so3().log().norm() < 0.15) {
                confirmed = true;
              }
            }
            pending_loop_ = std::make_pair(verified, t_corr);
            if (!confirmed) {
              continue;  // Wait for a second temporally consistent loop before modifying graph.
            }
          }
          if (pose_graph_.AddLoopConstraint(verified)) {
            added_loop = true;
            loop_count_.fetch_add(1);
            break;
          }
        }
        if (added_loop && pose_graph_.Optimize()) {
          std::lock_guard<std::mutex> publish(correction_mutex_);
          t_map_odom_ = pose_graph_.MapFromOdom();
        }
        feature_store_[job.id] = kf_feats;
        detector_.AddKeyframe(std::move(kf_feats));
      }
    }

    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      worker_busy_ = false;
    }
    queue_cv_.notify_all();
  }
}

}  // namespace r680_vio
