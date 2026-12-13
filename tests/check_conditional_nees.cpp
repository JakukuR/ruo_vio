// Offline consistency diagnostic. First update only: the previous keyframe
// is then exactly the known position/yaw origin used by the covariance query.
// A sliding anchor would require the cross-time covariance or a new ground
// truth gauge. Do not compare this covariance with globally aligned ATE.
#include <Eigen/Cholesky>
#include <cmath>
#include <iostream>
#include <random>
#include "r680_vio/backend/sliding_window.hpp"

namespace r680_vio {
namespace {
void Trial(int seed, bool anisotropic, bool combined) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> normal;
  auto gaussian = [&]() { return Vec3d{normal(rng), normal(rng), normal(rng)}; };
  StereoRigConfig rig;
  rig.left.distortion = {0., 0., 0., 0.};
  rig.right = rig.left;
  rig.t_b_c1 = SE3d(SO3d(), Vec3d(.12, 0., 0.));
  ImuNoiseConfig noise;
  constexpr double dt = .005, duration = .1, sigma = .4;
  // Sample errors from the actual moving-initialization priors. Yaw
  // and translation are fixed, tilt, velocity and biases are uncertain.
  const Vec3d omega = .35 * gaussian(), accel = .7 * gaussian();
  const Vec3d velocity = .5 * gaussian();
  const SO3d initial = SO3d::exp(Vec3d{.01 * normal(rng), .01 * normal(rng), 0.});
  // The live objective ALSO penalizes deviations of the latest bias
  // from the initial value. Report both the initialization-only spread
  // and the combined precision limit (negligible random walk over .1s).
  auto spread = [combined](double init, double latest) {
    return combined ? 1. / std::hypot(1. / init, 1. / latest) : init;
  };
  const ImuBias bias{spread(.05, .015) * gaussian(), spread(.2, .30) * gaussian()};
  const Vec3d truth = duration * velocity + .5 * duration * duration * accel;
  auto rot = [&](double t) { return initial * SO3d::exp(omega * t); };
  std::vector<ImuSample> imus;
  for (int k = 0; k <= 20; ++k) {
    ImuSample m;
    m.timestamp_ns = k * 5000000;
    m.gyro_radps = omega + bias.gyro + noise.gyro_noise_density / std::sqrt(dt) * gaussian();
    const Vec3d specific = rot(dt * k).inverse() * (accel + kGravityMagnitude * Vec3d::UnitZ());
    m.accel_mps2 = specific + bias.accel + noise.accel_noise_density / std::sqrt(dt) * gaussian();
    imus.push_back(m);
  }
  OpticalFlowResult first, second;
  second.timestamp_ns = 100000000;
  const auto cam = CameraModel::Create(rig.left);
  std::uniform_real_distribution<double> uniform(0., 1.);
  for (int id = 1; id <= 80; ++id) {
    const Vec3d p = (2. + 5. * uniform(rng)) * Vec3d{uniform(rng) - .5, .6 * uniform(rng) - .3, 1.};
    for (auto* flow : {&first, &second}) {
      const Vec3d local = flow == &first ? p : rot(duration).inverse() * (initial * p - truth);
      TrackedFeature f;
      f.id = id;
      f.age = flow == &first ? 1 : 2;
      f.has_right = true;
      auto measure = [&](const Vec3d& point, Vec2d& uv, Vec3d& cov) {
        if (!cam->Project(point, &uv))
          throw std::runtime_error("Invalid synthetic projection");
        const double theta = 6.283185307179586 * uniform(rng);
        const Vec2d axis(std::cos(theta), std::sin(theta));
        const double extra = anisotropic ? .9 * uniform(rng) : 0.;
        uv += sigma * Vec2d{normal(rng), normal(rng)} + extra * normal(rng) * axis;
        cov = extra * extra * Vec3d(axis.x() * axis.x(), axis.x() * axis.y(), axis.y() * axis.y());
        // Rank-one covariance plus tiny isotropic roundoff allowance.
        cov.x() += 1.e-14;
        cov.z() += 1.e-14;
      };
      measure(local, f.uv_left, f.left_cov_px2);
      measure(local - rig.t_b_c1.translation(), f.uv_right, f.right_cov_px2);
      flow->features.push_back(f);
      ++flow->num_stereo_matches;
    }
  }
  for (const bool bearing : {false, true}) {
    for (const bool covariance : {false, true}) {
      if (!anisotropic && covariance)
        continue;
      BackendConfig cfg;
      cfg.fej = cfg.inverse_depth = true;
      cfg.enable_local_map_reproj = cfg.enable_zupt = false;
      cfg.huber_delta_px = 1.e6;  // Gaussian likelihood for the calibration check.
      cfg.optimize_host_bearing = bearing;
      cfg.pixel_noise_sigma = sigma;
      auto a = first, b = second;
      if (!covariance)
        for (auto* flow : {&a, &b})
          for (auto& f : flow->features) {
            f.left_cov_px2.setZero();
            f.right_cov_px2.setZero();
          }
      SlidingWindowSmoother solver(cfg, rig, noise);
      solver.Initialize(0, SO3d(), {}, a, Vec3d::Zero(), true);
      const auto out = solver.Update(b, imus, std::nullopt);
      const Vec3d error = out.t_w_b.translation() - truth;
      Eigen::LLT<Mat3d> llt(out.pose_covariance.topLeftCorner<3, 3>());
      if (!out.valid_output || llt.info() != Eigen::Success || !error.allFinite())
        throw std::runtime_error("Invalid trial");
      const double nees = error.dot(llt.solve(error));
      std::cout << combined << ',' << seed << ',' << anisotropic << ',' << bearing << ','
                << covariance << ',' << 1000. * error.norm() << ',' << nees << ','
                << (nees <= 7.814727903) << '\n';
    }
  }
}
}  // namespace
}  // namespace r680_vio

int main() {
  std::cout << "combined_prior,seed,anisotropic,bearing,known_cov,error_mm,nees3,covered95\n";
  for (int seed = 1000; seed < 1256; ++seed)
    for (bool anisotropic : {false, true})
      for (bool combined : {false, true})
        r680_vio::Trial(seed, anisotropic, combined);
}
