#pragma once
#include <algorithm>
#include <cmath>
#include "r680_vio/common/types.hpp"

namespace r680_vio {
// Both patches are zero-mean unit vectors. Differentiate the matched
// image in its pixel coordinates. Project out the two photometric modes
// (offset and gain) removed by normalization. The residual estimates the
// local noise power, with two more fitted parameters for translation.
template <int Side>
Vec3d PatchCovariance(const float* ref, const float* image) {
  static_assert(Side >= 3 && Side % 2 == 1);
  constexpr int n = Side * Side;
  Vec2d sum = Vec2d::Zero(), gain = Vec2d::Zero();
  Mat2d h = Mat2d::Zero();
  double rss = 0.;
  for (int i = 0; i < n; ++i) {
    const int x = i % Side, y = i / Side;
    const auto diff = [&](int pos, int stride) {
      const int lo = pos ? i - stride : i;
      const int hi = pos + 1 < Side ? i + stride : i;
      return (image[hi] - image[lo]) * (lo == i || hi == i ? 1. : .5);
    };
    const Vec2d g(diff(x, 1), diff(y, Side));
    sum += g;
    gain += image[i] * g;
    h += g * g.transpose();
    const double e = image[i] - ref[i];
    rss += e * e;
  }
  h -= sum * sum.transpose() / n + gain * gain.transpose();
  // Finite support prior: an unobservable direction has at most the
  // variance of a uniform displacement over the template footprint.
  constexpr double prior_var = (n - 1.) / 12.;
  const double variance = std::max(1.e-12, rss / (n - 4));
  h.diagonal().array() += variance / prior_var;
  const double det = h.determinant();
  if (!(det > 0.) || !(h.trace() > 0.))
    return {prior_var, 0., prior_var};
  return Vec3d(h(1, 1), -h(0, 1), h(0, 0)) * (variance / det);
}

// Inverse Cholesky of I + C / sigma^2. The scalar noise and robust
// kernel are still applied in the original pixel units by the caller.
inline Mat2d PatchWhitener(const Vec3d& cov, double sigma) {
  if (cov.isZero(0) || !cov.allFinite() || !(sigma > 0.) || cov.x() < 0. || cov.z() < 0. ||
      cov.y() * cov.y() > cov.x() * cov.z())
    return Mat2d::Identity();
  const Vec3d q = cov / (sigma * sigma);
  const double a = 1. / std::sqrt(1. + q.x());
  const double b = q.y() * a;
  const double c = 1. / std::sqrt(1. + q.z() - b * b);
  return Mat2d{{a, 0.}, {-a * b * c, c}};
}
}  // namespace r680_vio
