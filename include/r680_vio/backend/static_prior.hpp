#pragma once

#include "r680_vio/common/types.hpp"

namespace r680_vio::detail {

// Right perturbation of the static measurement f = g*u + ba, u = R^T e_z,
// gives df = g*[u]x dtheta + dba. In tilt coordinates, -[u]x df/g
// equals (I-uu^T)dtheta - [u]x dba/g. Keep the original tilt precision,
// the independent bias prior and the unobservable yaw direction unchanged.
inline Mat3d StaticTiltJacobian(const Vec3d& up, double gravity, const Mat3d& tilt_root) {
  return -tilt_root * SO3d::hat(up) / gravity;
}

}  // namespace r680_vio::detail
