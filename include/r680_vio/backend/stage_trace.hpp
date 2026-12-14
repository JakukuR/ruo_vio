#pragma once

#include "r680_vio/common/types.hpp"

namespace r680_vio {

// An optional, caller-owned snapshot of ONE update. No reference trajectory
// enters the estimator. States refer to the same local odometry coordinates.
struct StageTrace {
  struct Knot {
    TimestampNs stamp;
    SE3d before, after;
  };
  TimestampNs anchor_ns = 0, anchor_exposure_ns = 0;
  SE3d anchor, predicted, seed, solved;
  Vec3d anchor_velocity = Vec3d::Zero();
  ImuBias anchor_bias;
  std::vector<Knot> history;
  std::vector<TrackedFeature> matches;
  int attempts = 0, accepted = 0, marginal_index = -1;
  int initialized_points = 0, carried_points = 0;
  int retained_tracks = 0, conditional_rows = 0;
  bool reset_prior = false;
};
}  // namespace r680_vio
