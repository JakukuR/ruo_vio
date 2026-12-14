#pragma once

#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

#include "r680_vio/backend/stage_trace.hpp"

namespace r680_vio {

// All disk I/O is outside the PushStereo timer. The trace is optional and
// copies observations, so latency benchmarks should still run without it.
class StageWriter {
 public:
  explicit StageWriter(const std::string& prefix, bool probe = false) {
    if (prefix.empty())
      return;
    if (probe) {
      trials_.open(prefix + ".trials.csv");
      if (!trials_)
        throw std::runtime_error("Unable to open factor probes for " + prefix);
      trials_ << std::setprecision(16)
              << "ns,trial,accepted,ax,ay,az,aqx,aqy,aqz,aqw,bx,by,bz,bqx,bqy,bqz,bqw,"
                 "vx,vy,vz,avx,avy,avz,bgx,bgy,bgz,bax,bay,baz\n";
    }
    frames_.open(prefix + ".frames.csv");
    history_.open(prefix + ".history.csv");
    matches_.open(prefix + ".matches.csv");
    if (!frames_ || !history_ || !matches_)
      throw std::runtime_error("Unable to open stage outputs for " + prefix);
    frames_ << std::setprecision(16)
            << "ns,anchor_ns,valid,segment,kf,still,edge,tracks,stereo,carried,new_points,attempts,"
               "accepted,marg,reset,reproj,flow,retained,conditional_rows,anchor_exposure_ns";
    for (auto prefix_name : {"anchor", "imu", "seed", "solve", "out"})
      for (auto key : {"x", "y", "z", "qx", "qy", "qz", "qw"})
        frames_ << ',' << prefix_name << '_' << key;
    for (auto key : {"av", "abg", "aba", "v", "bg", "ba", "pred_v"})
      for (auto axis : {"x", "y", "z"})
        frames_ << ',' << key << '_' << axis;
    frames_ << ",reused_linearizations\n";
    history_ << std::setprecision(16)
             << "ns,knot_ns,bx,by,bz,bqx,bqy,bqz,bqw,ax,ay,az,aqx,aqy,aqz,aqw\n";
    matches_ << std::setprecision(10) << "ns,id,age,x,y,stereo,u,v,scale,stereo_scale\n";
  }

  void Write(const VioEstimate& e, const StageTrace& t) {
    frames_ << e.timestamp_ns << ',' << t.anchor_ns << ',' << e.valid_output << ',' << e.segment_id
            << ',' << e.is_keyframe << ',' << e.is_stationary << ',' << e.edge_aligned << ','
            << e.tracked_features << ',' << e.stereo_features << ',' << t.carried_points << ','
            << t.initialized_points << ',' << t.attempts << ',' << t.accepted << ','
            << t.marginal_index << ',' << t.reset_prior << ',' << e.mean_reproj_err_px << ','
            << e.median_flow_px << ',' << t.retained_tracks << ',' << t.conditional_rows << ','
            << t.anchor_exposure_ns;
    for (const auto* pose : {&t.anchor, &t.predicted, &t.seed, &t.solved, &e.t_w_b})
      Pose(frames_, *pose);
    for (const auto* v : {&t.anchor_velocity, &t.anchor_bias.gyro, &t.anchor_bias.accel,
                          &e.velocity_w, &e.bias.gyro, &e.bias.accel, &t.predicted_velocity})
      Vector(frames_, *v);
    frames_ << ',' << t.reused_linearizations << '\n';
    for (const auto& trial : t.trials) {
      trials_ << e.timestamp_ns << ',' << trial.name << ',' << trial.accepted;
      Pose(trials_, trial.anchor);
      Pose(trials_, trial.current);
      Vector(trials_, trial.velocity);
      Vector(trials_, trial.anchor_velocity);
      Vector(trials_, trial.bias.gyro);
      Vector(trials_, trial.bias.accel);
      trials_ << '\n';
    }
    if (!t.trials.empty() && !trials_)
      throw std::runtime_error("Factor probe write failed");
    for (const auto& knot : t.history) {
      history_ << e.timestamp_ns << ',' << knot.stamp;
      Pose(history_, knot.before);
      Pose(history_, knot.after);
      history_ << '\n';
    }
    for (const auto& f : t.matches)
      matches_ << e.timestamp_ns << ',' << f.id << ',' << f.age << ',' << f.uv_left.x() << ','
               << f.uv_left.y() << ',' << f.has_right << ',' << f.uv_right.x() << ','
               << f.uv_right.y() << ',' << f.obs_sigma_scale << ',' << f.stereo_sigma_scale << '\n';
    if (!frames_ || !matches_ || !history_)
      throw std::runtime_error("Stage trace write failed");
  }

 private:
  std::ofstream frames_, history_, matches_, trials_;
  static void Vector(std::ostream& out, const Vec3d& v) {
    out << ',' << v.x() << ',' << v.y() << ',' << v.z();
  }
  static void Pose(std::ostream& out, const SE3d& pose) {
    Vector(out, pose.translation());
    const auto q = pose.unit_quaternion();
    out << ',' << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w();
  }
};
}  // namespace r680_vio
