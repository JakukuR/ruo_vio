#pragma once

#include <Eigen/Core>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "r680_vio/backend/stage_trace.hpp"
#include "r680_vio/common/camera_model.hpp"
#include "r680_vio/common/config.hpp"
#include "r680_vio/common/types.hpp"
#include "r680_vio/imu/preintegrator.hpp"

namespace r680_vio {

// Basalt-inspired Square-Root Fixed-Lag Stereo-Inertial Smoother.
// Per-keyframe state (15D): [p(3), theta(3), v(3), bg(3), ba(3)].
// Features:
// - Stereo visual reprojection factors with Huber loss + Schur landmark elimination
// - On-manifold IMU preintegration + bias random-walk factors
// - Zero-velocity update (ZUPT) factor during stationary intervals
// - Optional gated wheel-velocity prior factor
// - Householder QR square-root marginalization when sliding the window
class SlidingWindowSmoother {
 public:
  SlidingWindowSmoother(const BackendConfig& backend_cfg, const StereoRigConfig& rig_cfg,
                        const ImuNoiseConfig& imu_cfg);

  void Reset();
  [[nodiscard]] std::unique_ptr<SlidingWindowSmoother> ForkCommitted() const;

  void Initialize(TimestampNs timestamp_ns, const SO3d& r_w_b, const ImuBias& bias,
                  const OpticalFlowResult& first_flow, const Vec3d& velocity_w_init = Vec3d::Zero(),
                  bool from_motion = false, bool quiet_translation = false);

  [[nodiscard]] bool IsInitialized() const noexcept { return initialized_; }

  // Processes a new stereo optical-flow frame along with IMU samples since the previous frame
  // and an optional illumination-invariant DT edge alignment relative pose factor.
  // When defer_commit is true (F3), marginalization is deferred until CommitPendingFrame() is
  // called after SafetyGuard approves the estimate; on rejection call RollbackAndPropagateImu().
  struct ActiveLandmarkSnapshot {
    FeatureId id = 0;
    Vec3d p_w = Vec3d::Zero();
    FrameId host_kf_id = 0;
    int kf_obs_count = 0;
    double mean_reproj_px = 0.0;
  };

  [[nodiscard]] VioEstimate Update(const OpticalFlowResult& flow,
                                   std::span<const ImuSample> imu_since_prev,
                                   const std::optional<WheelSample>& wheel_sample,
                                   const std::optional<EdgePoseFactor>& edge_factor = std::nullopt,
                                   bool defer_commit = false,
                                   std::span<const LocalMapObservation> local_map_obs = {},
                                   StageTrace* trace = nullptr,
                                   const std::optional<Vec3d>& cruise_velocity_b = std::nullopt);

  [[nodiscard]] std::vector<ActiveLandmarkSnapshot> ActiveLandmarkSnapshots() const;
  [[nodiscard]] bool HasActiveLandmark(FeatureId id) const;
  [[nodiscard]] Vec3d ConsumeLastGaugeShift() noexcept {
    const Vec3d v = pending_gauge_shift_;
    pending_gauge_shift_.setZero();
    return v;
  }

  // F3: Finalizes deferred marginalization and verifies post-marginalization prior health.
  void CommitPendingFrame(StageTrace* trace = nullptr);

  // F3/F4: Discards the rejected frame by restoring the pre-solve snapshot (no marginalization),
  // retains IMU samples for continuity, and returns an IMU-propagated degraded estimate.
  [[nodiscard]] VioEstimate RollbackAndPropagateImu(TimestampNs timestamp_ns,
                                                    std::span<const ImuSample> imu_since_prev);

  // F4: Attempts 3D-2D PnP relocalization against current local window landmarks.
  [[nodiscard]] std::optional<SE3d> TryRelocalizeLocal(const OpticalFlowResult& flow) const;

  // F4: Re-anchors the sliding window at a relocalized pose in the same odom frame.
  [[nodiscard]] VioEstimate ReanchorRelocalizedPose(TimestampNs timestamp_ns, const SE3d& t_w_b,
                                                    const OpticalFlowResult& flow,
                                                    const Vec3d& velocity_w = Vec3d::Zero());

  [[nodiscard]] bool IsPriorHealthy() const;
  [[nodiscard]] double LatestPointInfoMinEigenvalue() const noexcept {
    return latest_point_info_min_eig_;
  }
  [[nodiscard]] double ConsumeAbsorbedTd() noexcept {
    const double val = pending_td_absorb_;
    pending_td_absorb_ = 0.0;
    return val;
  }
  void SetEdgeChi2Gate(double gate) noexcept { edge_chi2_gate_ = gate; }

  [[nodiscard]] SE3d LatestPose() const noexcept {
    return window_.empty() ? SE3d() : window_.back().t_w_b;
  }
  [[nodiscard]] SE3d LastKeyframePose() const noexcept;
  [[nodiscard]] FrameId LastKeyframeId() const noexcept;
  [[nodiscard]] bool IsStationary() const noexcept {
    return !window_.empty() && window_.back().is_stationary;
  }

 private:
  static constexpr int kStateDim = 15;

  // Pending carries evidence across one exposure. It never adds a factor.
  enum class StereoMotion { kUnknown, kPivot, kTranslation, kPivotPending };

  struct KeyframeState {
    struct Point {
      SE3d pose;
      Vec3d velocity;
      ImuBias bias;
    };
    std::optional<Point> frozen;
    const SE3d& PoseJac() const { return frozen ? frozen->pose : t_w_b; }
    const Vec3d& VelocityJac() const { return frozen ? frozen->velocity : velocity_w; }
    const ImuBias& BiasJac() const { return frozen ? frozen->bias : bias; }
    FrameId id = 0;
    TimestampNs timestamp_ns = 0;
    TimestampNs exposure_ns = 0;
    std::optional<TimestampNs> velocity_reference_ns;
    SE3d t_w_b;
    Vec3d velocity_w = Vec3d::Zero();
    Vec3d omega_b = Vec3d::Zero();  // Bias-corrected body angular velocity at frame exposure
    ImuBias bias;
    std::unordered_map<FeatureId, TrackedFeature> observations;
    std::vector<LocalMapObservation> local_map_obs;
    std::unique_ptr<ImuPreintegrator> preint_from_prev;
    EdgePoseFactor edge_factor_from_prev;
    bool is_stationary = false;
    StereoMotion stereo_motion = StereoMotion::kUnknown;
    bool has_zaru = false;
    Vec3d zaru_gyro_mean = Vec3d::Zero();
    std::optional<WheelSample> wheel;
  };

  struct Landmark {
    FrameId host = 0;
    Vec3d ray = Vec3d::Zero();
    double rho = 0.0, rho_fej = 0.0;
    Vec3d ray_fej = Vec3d::Zero();
    Vec3d ray_velocity = Vec3d::Zero();
    double ray_td = 0.0;
    bool timed_ray = false;
    FeatureId id = 0;
    Vec3d p_w = Vec3d::Zero();
    bool initialized = false;
    bool marginalized = false;
    bool from_stereo = false;
    bool is_dynamic = false;
    int dynamic_violations = 0;
  };

  struct RowPoseEval {
    SE3d t_w_b;
    int idx_a = 0;
    int idx_b = 0;
    double w_a = 1.0;
    double w_b = 0.0;
    Mat3d r_row_to_a = Mat3d::Identity();  // R_row^T * R_a
    Mat3d r_row_to_b = Mat3d::Identity();  // R_row^T * R_b
  };

  // FAST-LIVO-RS inspired piecewise-linear SE(3) row-pose evaluation and endpoint Jacobian
  // weights. Zero-cost fast path returns window_[kf_idx].t_w_b when line_readout_time_s == 0.
  [[nodiscard]] RowPoseEval EvalRollingShutterRowPose(int kf_idx, double v_px,
                                                      const CameraIntrinsics& intr,
                                                      bool use_jac_point = false) const;
  // Fixed-point iteration solving u,v = pi(T_row(v)^{-1} p_w) for rolling-shutter projection.
  [[nodiscard]] bool ProjectRollingShutter(int kf_idx, const Vec3d& p_w, const CameraModel& cam,
                                           const SE3d& t_b_c, const CameraIntrinsics& intr,
                                           Vec2d* uv_out) const;

  [[nodiscard]] bool ShouldBeKeyframe(const OpticalFlowResult& flow) const;
  [[nodiscard]] bool DetectStationary(const OpticalFlowResult& flow,
                                      std::span<const ImuSample> imu_since_prev,
                                      StereoMotion* stereo_motion);
  [[nodiscard]] StereoMotion CheckStereoMotion(const OpticalFlowResult& flow,
                                               const Vec3d& omega_body,
                                               const Vec3d& velocity_body) const;
  [[nodiscard]] bool TriangulateStereo(const SE3d& t_w_b_left, const SE3d& t_w_b_right,
                                       const TrackedFeature& feat, Vec3d* p_w,
                                       double* depth_out = nullptr) const;
  [[nodiscard]] bool TriangulateStereo(const SE3d& t_w_b, const TrackedFeature& feat, Vec3d* p_w,
                                       double* depth_out = nullptr) const {
    return TriangulateStereo(t_w_b, t_w_b, feat, p_w, depth_out);
  }
  [[nodiscard]] bool TriangulateMultiView(FeatureId fid, Vec3d* p_w) const;

  [[nodiscard]] int SelectKeyframeToMarginalize() const;
  void RejectImuInconsistentDynamicObservations();
  TrackedFeature BackendObservation(const TrackedFeature& feature) const;
  bool CanKeepTrack(const Landmark& lm) const;
  void TriangulateNewLandmarks(const KeyframeState& kf);
  void ReanchorLatestPoseWithPnP();
  void PruneBadLandmarks();
  void ApplyGravityPrior(bool from_motion);
  void ShiftGauge(const Vec3d& dp_gauge);
  Vec3d WindowRevision(std::span<const Vec3d> before) const;
  void SolveWindow(Mat6d* latest_pose_cov, StageTrace* trace, bool reuse = true,
                   bool hold_rest = false);
  void MarginalizeKeyframe(int marg_idx, StageTrace* trace);
  void PruneDeadLandmarks();

  // Helper to assemble linearized normal equations (H, b) with Schur complement
  // over all landmarks for the current window.
  struct PoseCrossBlock {
    int kf_idx = 0;
    Eigen::Matrix<double, 6, 3> h_pl = Eigen::Matrix<double, 6, 3>::Zero();
  };
  struct LandmarkStep {
    FeatureId id;
    Vec3d origin;
    Mat3d inverse;
    Vec3d gradient;
    std::vector<PoseCrossBlock> cross;
    Eigen::VectorXd scalar_cross;
  };
  static void EliminatePoint(FeatureId fid, const Vec3d& origin, const Mat3d& h_ll,
                             const Vec3d& b_l, std::vector<PoseCrossBlock> pose_blocks,
                             Eigen::MatrixXd& h, Eigen::VectorXd& b,
                             std::vector<LandmarkStep>* steps);
  struct RetryCache;
  double BuildLinearSystem(Eigen::MatrixXd* h_out, Eigen::VectorXd* b_out,
                           double outlier_gate_px = 15.0,
                           std::vector<LandmarkStep>* steps = nullptr,
                           double landmark_damping = 0.0, RetryCache* cache = nullptr) const;
  bool ReserveLatestStereo(const Landmark& landmark) const;
  double HostedFactor(const Landmark& lm, double gate, Eigen::MatrixXd* h, Eigen::VectorXd* b,
                      std::vector<LandmarkStep>* steps, double damping, bool reserve_latest = false,
                      RetryCache* cache = nullptr) const;
  Vec3d InitialHostBearing(FeatureId id, const SE3d& host_camera, const Vec3d& local,
                           bool correct_time) const;
  void CompleteObservationVelocities();
  void RefreshStationaryAnchor();
  bool SetHost(Landmark& lm, const Vec3d& world, FrameId exclude, bool initial);
  Vec3d WorldPoint(const Landmark& lm, double td) const;
  double td_delta_ = 0.0, prior_td_ = 0.0;
  void OptimizeLm(StageTrace* trace, bool reuse, bool hold_rest);

  // Assembles ONLY the Markov blanket factors touching window_[marg_idx] directly in
  // square-root Jacobian-residual form [J_m | J_r | e] (with per-landmark Householder QR
  // nullspace elimination, never forming H = J^T J) for true square-root QR marginalization.
  void BuildMarginalizationSquareRootSystem(int marg_idx, Eigen::MatrixXd* aug_out,
                                            std::vector<FeatureId>* marginalized_landmarks,
                                            StageTrace* trace) const;

  BackendConfig backend_cfg_;
  StereoRigConfig rig_cfg_;
  ImuNoiseConfig imu_cfg_;

  std::unique_ptr<CameraModel> cam_left_;
  std::unique_ptr<CameraModel> cam_right_;

  bool initialized_ = false;
  bool last_was_non_kf_ = false;
  std::optional<std::vector<TrackedFeature>> stationary_observations_;
  int low_vision_streak_ = 0;
  int imu_quiet_streak_ = 0;
  FrameId next_frame_id_ = 1;
  Vec3d gravity_w_ = Vec3d(0.0, 0.0, -kGravityMagnitude);
  ImuBias init_bias_{};

  std::deque<KeyframeState> window_;
  std::vector<ImuSample> imu_since_last_kf_;
  std::deque<ImuSample> recent_imu_;  // Rolling ~0.25 s IMU buffer for ZUPT stationary detection
  std::unordered_map<FeatureId, Landmark> landmarks_;

  // Square-root marginalization prior on the remaining keyframes:
  // residual = r_prior + J_prior * dx  (stacked into H_prior = J^T J, b_prior = J^T r)
  Eigen::MatrixXd prior_sqrt_info_;
  Eigen::VectorXd prior_residual_;
  std::vector<SE3d> prior_lin_poses_;
  std::vector<Vec3d> prior_lin_vels_;
  std::vector<ImuBias> prior_lin_biases_;
  std::vector<FrameId> prior_kf_ids_;

  // F3: Pre-solve state snapshot for exact rollback on SafetyGuard rejection.
  struct SmootherSnapshot {
    std::deque<KeyframeState> window;
    std::unordered_map<FeatureId, Landmark> landmarks;
    Eigen::MatrixXd prior_sqrt_info;
    Eigen::VectorXd prior_residual;
    std::vector<SE3d> prior_lin_poses;
    std::vector<Vec3d> prior_lin_vels;
    std::vector<ImuBias> prior_lin_biases;
    std::vector<FrameId> prior_kf_ids;
    double td_delta = 0.0;
    double prior_td = 0.0;
    bool last_was_non_kf = false;
    std::vector<ImuSample> imu_since_last_kf;
    std::optional<std::vector<TrackedFeature>> stationary_observations;
    int low_vision_streak = 0;
    int imu_quiet_streak = 0;
    Vec3d gauge_shift = Vec3d::Zero();
    FrameId next_frame_id = 1;
  };

  [[nodiscard]] SmootherSnapshot CaptureSnapshot() const;
  void RestoreSnapshot(SmootherSnapshot&& snap);
  void ProbeFactors(SmootherSnapshot&& input, StageTrace& trace) const;
  void ResetPriorToFrontAnchor();
  [[nodiscard]] double ComputeLatestPointInfoMinEig() const;
  [[nodiscard]] double EvaluateLatestEdgeChi2() const;

  std::optional<SmootherSnapshot> pending_snapshot_;
  bool has_pending_commit_ = false;
  bool pending_is_kf_ = false;
  double latest_point_info_min_eig_ = 1e6;
  double edge_chi2_gate_ = 16.81;
  int td_absorb_streak_ = 0;
  double pending_td_absorb_ = 0.0;
  Vec3d pending_gauge_shift_ = Vec3d::Zero();
};

}  // namespace r680_vio
