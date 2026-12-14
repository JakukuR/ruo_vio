#pragma once

#include "r680_vio/common/types.hpp"

namespace r680_vio {

struct KeyframeVelocity {
  TimestampNs timestamp_ns;
  uint32_t segment_id;
  Vec3d velocity_w;
};

// Historical velocity in the local odometry frame. Use (segment_id, timestamp_ns)
// to update a buffered sample. The returned timestamp precedes this estimate.
[[nodiscard]] inline std::optional<KeyframeVelocity> RevisedKeyframeVelocity(
    const VioEstimate& est) {
  if (!est.valid_output || !est.is_keyframe || !est.keyframe_motion)
    return std::nullopt;
  const auto& m = *est.keyframe_motion;
  if (m.previous_ns >= est.timestamp_ns)
    return std::nullopt;
  const SO3d previous = est.t_w_b.so3() * m.t_previous_current.so3().inverse();
  return KeyframeVelocity{m.previous_ns, est.segment_id,
                          est.velocity_w - previous * m.delta_velocity_previous};
}

}  // namespace r680_vio
