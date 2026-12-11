#include "r680_vio/common/camera_model.hpp"

#include <cmath>
#include <stdexcept>

namespace r680_vio {

std::unique_ptr<CameraModel> CameraModel::Create(const CameraIntrinsics& intrinsics) {
  switch (intrinsics.model) {
    case CameraModelType::kPinholeRadTan:
      return std::make_unique<PinholeRadTanCamera>(intrinsics);
    case CameraModelType::kDoubleSphere:
      return std::make_unique<DoubleSphereCamera>(intrinsics);
    case CameraModelType::kKannalaBrandt4:
      return std::make_unique<KannalaBrandt4Camera>(intrinsics);
  }
  throw std::invalid_argument("Unknown camera model type");
}

PinholeRadTanCamera::PinholeRadTanCamera(const CameraIntrinsics& intrinsics)
    : width_(intrinsics.width),
      height_(intrinsics.height),
      fx_(intrinsics.fx),
      fy_(intrinsics.fy),
      cx_(intrinsics.cx),
      cy_(intrinsics.cy) {
  if (width_ <= 0 || height_ <= 0 || fx_ <= 0.0 || fy_ <= 0.0) {
    throw std::invalid_argument("Invalid PinholeRadTan camera intrinsics");
  }
  if (intrinsics.distortion.size() >= 1)
    k1_ = intrinsics.distortion[0];
  if (intrinsics.distortion.size() >= 2)
    k2_ = intrinsics.distortion[1];
  if (intrinsics.distortion.size() >= 3)
    p1_ = intrinsics.distortion[2];
  if (intrinsics.distortion.size() >= 4)
    p2_ = intrinsics.distortion[3];
  if (intrinsics.distortion.size() >= 5)
    k3_ = intrinsics.distortion[4];
  if (intrinsics.distortion.size() >= 6)
    k4_ = intrinsics.distortion[5];
  if (intrinsics.distortion.size() >= 7)
    k5_ = intrinsics.distortion[6];
  if (intrinsics.distortion.size() >= 8)
    k6_ = intrinsics.distortion[7];
}

bool PinholeRadTanCamera::Project(const Vec3d& p_c, Vec2d* uv,
                                  Eigen::Matrix<double, 2, 3>* d_uv_d_pc) const {
  if (p_c.z() <= 1e-6) {
    return false;
  }
  const double inv_z = 1.0 / p_c.z();
  const double mx = p_c.x() * inv_z;
  const double my = p_c.y() * inv_z;
  const double mx2 = mx * mx;
  const double my2 = my * my;
  const double mxy = mx * my;
  const double r2 = mx2 + my2;
  const double r4 = r2 * r2;
  const double r6 = r4 * r2;

  const double num = 1.0 + k1_ * r2 + k2_ * r4 + k3_ * r6;
  const double den = 1.0 + k4_ * r2 + k5_ * r4 + k6_ * r6;
  if (std::abs(den) < 1e-9) {
    return false;
  }
  const double radial = num / den;

  const double xd = mx * radial + 2.0 * p1_ * mxy + p2_ * (r2 + 2.0 * mx2);
  const double yd = my * radial + p1_ * (r2 + 2.0 * my2) + 2.0 * p2_ * mxy;

  uv->x() = fx_ * xd + cx_;
  uv->y() = fy_ * yd + cy_;

  if (d_uv_d_pc != nullptr) {
    const double d_num = k1_ + 2.0 * k2_ * r2 + 3.0 * k3_ * r4;
    const double d_den = k4_ + 2.0 * k5_ * r2 + 3.0 * k6_ * r4;
    const double d_rad_d_r2 = (d_num * den - num * d_den) / (den * den);

    const double d_xd_d_mx = radial + 2.0 * mx2 * d_rad_d_r2 + 2.0 * p1_ * my + 6.0 * p2_ * mx;
    const double d_xd_d_my = 2.0 * mxy * d_rad_d_r2 + 2.0 * p1_ * mx + 2.0 * p2_ * my;
    const double d_yd_d_mx = d_xd_d_my;
    const double d_yd_d_my = radial + 2.0 * my2 * d_rad_d_r2 + 6.0 * p1_ * my + 2.0 * p2_ * mx;

    Eigen::Matrix2d d_uv_d_m;
    d_uv_d_m(0, 0) = fx_ * d_xd_d_mx;
    d_uv_d_m(0, 1) = fx_ * d_xd_d_my;
    d_uv_d_m(1, 0) = fy_ * d_yd_d_mx;
    d_uv_d_m(1, 1) = fy_ * d_yd_d_my;

    Eigen::Matrix<double, 2, 3> d_m_d_pc;
    d_m_d_pc << inv_z, 0.0, -mx * inv_z, 0.0, inv_z, -my * inv_z;

    *d_uv_d_pc = d_uv_d_m * d_m_d_pc;
  }
  return true;
}

bool PinholeRadTanCamera::Unproject(const Vec2d& uv, Vec3d* bearing) const {
  const double xd_target = (uv.x() - cx_) / fx_;
  const double yd_target = (uv.y() - cy_) / fy_;

  double mx = xd_target;
  double my = yd_target;

  // Damped Gauss-Newton undistortion (handles both 4-param plumb_bob and 8-param rational_poly).
  for (int iter = 0; iter < 15; ++iter) {
    const double mx2 = mx * mx;
    const double my2 = my * my;
    const double mxy = mx * my;
    const double r2 = mx2 + my2;
    const double r4 = r2 * r2;
    const double r6 = r4 * r2;
    const double num = 1.0 + k1_ * r2 + k2_ * r4 + k3_ * r6;
    const double den = 1.0 + k4_ * r2 + k5_ * r4 + k6_ * r6;
    if (std::abs(den) < 1e-9) {
      return false;
    }
    const double radial = num / den;

    const double xd = mx * radial + 2.0 * p1_ * mxy + p2_ * (r2 + 2.0 * mx2);
    const double yd = my * radial + p1_ * (r2 + 2.0 * my2) + 2.0 * p2_ * mxy;
    const double ex = xd_target - xd;
    const double ey = yd_target - yd;
    if (ex * ex + ey * ey < 1e-18) {
      break;
    }

    const double d_num = k1_ + 2.0 * k2_ * r2 + 3.0 * k3_ * r4;
    const double d_den = k4_ + 2.0 * k5_ * r2 + 3.0 * k6_ * r4;
    const double d_rad_d_r2 = (d_num * den - num * d_den) / (den * den);
    const double j00 = radial + 2.0 * mx2 * d_rad_d_r2 + 2.0 * p1_ * my + 6.0 * p2_ * mx;
    const double j01 = 2.0 * mxy * d_rad_d_r2 + 2.0 * p1_ * mx + 2.0 * p2_ * my;
    const double j11 = radial + 2.0 * my2 * d_rad_d_r2 + 6.0 * p1_ * my + 2.0 * p2_ * mx;
    const double det = j00 * j11 - j01 * j01;
    if (std::abs(det) < 1e-12) {
      return false;
    }
    mx += (j11 * ex - j01 * ey) / det;
    my += (-j01 * ex + j00 * ey) / det;
  }

  *bearing = Vec3d(mx, my, 1.0).normalized();
  return true;
}

DoubleSphereCamera::DoubleSphereCamera(const CameraIntrinsics& intrinsics)
    : width_(intrinsics.width),
      height_(intrinsics.height),
      fx_(intrinsics.fx),
      fy_(intrinsics.fy),
      cx_(intrinsics.cx),
      cy_(intrinsics.cy) {
  if (width_ <= 0 || height_ <= 0 || fx_ <= 0.0 || fy_ <= 0.0) {
    throw std::invalid_argument("Invalid DoubleSphere camera intrinsics");
  }
  if (intrinsics.distortion.size() >= 1)
    xi_ = intrinsics.distortion[0];
  if (intrinsics.distortion.size() >= 2)
    alpha_ = intrinsics.distortion[1];
  if (alpha_ < 0.0 || alpha_ > 1.0) {
    throw std::invalid_argument("DoubleSphere alpha must be in [0, 1]");
  }
}

bool DoubleSphereCamera::Project(const Vec3d& p_c, Vec2d* uv,
                                 Eigen::Matrix<double, 2, 3>* d_uv_d_pc) const {
  const double x = p_c.x();
  const double y = p_c.y();
  const double z = p_c.z();
  const double r2 = x * x + y * y;
  const double d1 = std::sqrt(r2 + z * z);
  if (d1 < 1e-9) {
    return false;
  }

  const double w1 = (alpha_ <= 0.5) ? (alpha_ / (1.0 - alpha_)) : ((1.0 - alpha_) / alpha_);
  const double w2 = (w1 + xi_) / std::sqrt(2.0 * w1 * xi_ + xi_ * xi_ + 1.0);
  if (z <= -w2 * d1) {
    return false;
  }

  const double z1 = xi_ * d1 + z;
  const double d2 = std::sqrt(r2 + z1 * z1);
  const double m = alpha_ * d2 + (1.0 - alpha_) * z1;
  if (m <= 1e-9) {
    return false;
  }

  const double inv_m = 1.0 / m;
  uv->x() = fx_ * x * inv_m + cx_;
  uv->y() = fy_ * y * inv_m + cy_;

  if (d_uv_d_pc != nullptr) {
    const double inv_d1 = 1.0 / d1;
    const double inv_d2 = 1.0 / d2;
    const double dz1_dx = xi_ * x * inv_d1;
    const double dz1_dy = xi_ * y * inv_d1;
    const double dz1_dz = xi_ * z * inv_d1 + 1.0;

    const double dd2_dx = (x + z1 * dz1_dx) * inv_d2;
    const double dd2_dy = (y + z1 * dz1_dy) * inv_d2;
    const double dd2_dz = (z1 * dz1_dz) * inv_d2;

    const double dm_dx = alpha_ * dd2_dx + (1.0 - alpha_) * dz1_dx;
    const double dm_dy = alpha_ * dd2_dy + (1.0 - alpha_) * dz1_dy;
    const double dm_dz = alpha_ * dd2_dz + (1.0 - alpha_) * dz1_dz;

    const double inv_m2 = inv_m * inv_m;
    (*d_uv_d_pc)(0, 0) = fx_ * (m - x * dm_dx) * inv_m2;
    (*d_uv_d_pc)(0, 1) = -fx_ * x * dm_dy * inv_m2;
    (*d_uv_d_pc)(0, 2) = -fx_ * x * dm_dz * inv_m2;
    (*d_uv_d_pc)(1, 0) = -fy_ * y * dm_dx * inv_m2;
    (*d_uv_d_pc)(1, 1) = fy_ * (m - y * dm_dy) * inv_m2;
    (*d_uv_d_pc)(1, 2) = -fy_ * y * dm_dz * inv_m2;
  }
  return true;
}

bool DoubleSphereCamera::Unproject(const Vec2d& uv, Vec3d* bearing) const {
  const double mx = (uv.x() - cx_) / fx_;
  const double my = (uv.y() - cy_) / fy_;
  const double r2 = mx * mx + my * my;
  if (alpha_ > 0.5 && r2 >= 1.0 / (2.0 * alpha_ - 1.0)) {
    return false;
  }
  const double disc1 = 1.0 - (2.0 * alpha_ - 1.0) * r2;
  if (disc1 < 0.0) {
    return false;
  }
  const double mz = (1.0 - alpha_ * alpha_ * r2) / (alpha_ * std::sqrt(disc1) + 1.0 - alpha_);
  const double mz2 = mz * mz;
  const double disc2 = mz2 + (1.0 - xi_ * xi_) * r2;
  if (disc2 < 0.0) {
    return false;
  }
  const double k = (mz * xi_ + std::sqrt(disc2)) / (mz2 + r2);
  *bearing = Vec3d(k * mx, k * my, k * mz - xi_).normalized();
  return true;
}

KannalaBrandt4Camera::KannalaBrandt4Camera(const CameraIntrinsics& intrinsics)
    : width_(intrinsics.width),
      height_(intrinsics.height),
      fx_(intrinsics.fx),
      fy_(intrinsics.fy),
      cx_(intrinsics.cx),
      cy_(intrinsics.cy) {
  if (width_ <= 0 || height_ <= 0 || fx_ <= 0.0 || fy_ <= 0.0) {
    throw std::invalid_argument("Invalid KannalaBrandt4 camera intrinsics");
  }
  if (intrinsics.distortion.size() >= 1)
    k1_ = intrinsics.distortion[0];
  if (intrinsics.distortion.size() >= 2)
    k2_ = intrinsics.distortion[1];
  if (intrinsics.distortion.size() >= 3)
    k3_ = intrinsics.distortion[2];
  if (intrinsics.distortion.size() >= 4)
    k4_ = intrinsics.distortion[3];
}

bool KannalaBrandt4Camera::Project(const Vec3d& p_c, Vec2d* uv,
                                   Eigen::Matrix<double, 2, 3>* d_uv_d_pc) const {
  const double x = p_c.x();
  const double y = p_c.y();
  const double z = p_c.z();
  const double r2 = x * x + y * y;
  const double r = std::sqrt(r2);
  const double d2 = r2 + z * z;
  if (d2 < 1e-12) {
    return false;
  }

  if (r < 1e-8) {
    if (z <= 0.0) {
      return false;
    }
    const double inv_z = 1.0 / z;
    uv->x() = fx_ * x * inv_z + cx_;
    uv->y() = fy_ * y * inv_z + cy_;
    if (d_uv_d_pc != nullptr) {
      *d_uv_d_pc << fx_ * inv_z, 0.0, -fx_ * x * inv_z * inv_z, 0.0, fy_ * inv_z,
          -fy_ * y * inv_z * inv_z;
    }
    return true;
  }

  const double theta = std::atan2(r, z);
  const double t2 = theta * theta;
  const double t4 = t2 * t2;
  const double t6 = t4 * t2;
  const double t8 = t4 * t4;
  const double poly = 1.0 + k1_ * t2 + k2_ * t4 + k3_ * t6 + k4_ * t8;
  const double theta_d = theta * poly;
  const double scale = theta_d / r;

  uv->x() = fx_ * scale * x + cx_;
  uv->y() = fy_ * scale * y + cy_;

  if (d_uv_d_pc != nullptr) {
    const double d_td_d_t = 1.0 + 3.0 * k1_ * t2 + 5.0 * k2_ * t4 + 7.0 * k3_ * t6 + 9.0 * k4_ * t8;
    const double d_t_d_r = z / d2;
    const double d_t_d_z = -r / d2;
    const double d_scale_d_r = (d_td_d_t * d_t_d_r * r - theta_d) / r2;
    const double d_scale_d_z = (d_td_d_t * d_t_d_z) / r;

    const double inv_r = 1.0 / r;
    const double dr_dx = x * inv_r;
    const double dr_dy = y * inv_r;

    (*d_uv_d_pc)(0, 0) = fx_ * (scale + x * d_scale_d_r * dr_dx);
    (*d_uv_d_pc)(0, 1) = fx_ * (x * d_scale_d_r * dr_dy);
    (*d_uv_d_pc)(0, 2) = fx_ * (x * d_scale_d_z);
    (*d_uv_d_pc)(1, 0) = fy_ * (y * d_scale_d_r * dr_dx);
    (*d_uv_d_pc)(1, 1) = fy_ * (scale + y * d_scale_d_r * dr_dy);
    (*d_uv_d_pc)(1, 2) = fy_ * (y * d_scale_d_z);
  }
  return true;
}

bool KannalaBrandt4Camera::Unproject(const Vec2d& uv, Vec3d* bearing) const {
  const double mx = (uv.x() - cx_) / fx_;
  const double my = (uv.y() - cy_) / fy_;
  const double r_d = std::sqrt(mx * mx + my * my);
  if (r_d < 1e-9) {
    *bearing = Vec3d(0.0, 0.0, 1.0);
    return true;
  }

  double theta = r_d;
  for (int iter = 0; iter < 10; ++iter) {
    const double t2 = theta * theta;
    const double t4 = t2 * t2;
    const double t6 = t4 * t2;
    const double t8 = t4 * t4;
    const double f = theta * (1.0 + k1_ * t2 + k2_ * t4 + k3_ * t6 + k4_ * t8) - r_d;
    const double df = 1.0 + 3.0 * k1_ * t2 + 5.0 * k2_ * t4 + 7.0 * k3_ * t6 + 9.0 * k4_ * t8;
    if (std::abs(df) < 1e-12) {
      return false;
    }
    const double step = f / df;
    theta -= step;
    if (std::abs(step) < 1e-12) {
      break;
    }
  }
  const double s = std::sin(theta) / r_d;
  *bearing = Vec3d(mx * s, my * s, std::cos(theta)).normalized();
  return true;
}

}  // namespace r680_vio
