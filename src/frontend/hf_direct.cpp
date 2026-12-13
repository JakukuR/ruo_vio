#include "r680_vio/frontend/hf_direct.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <limits>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "r680_vio/frontend/local_feature_matcher.hpp"

namespace r680_vio {
namespace {
constexpr int kRadius = 4;
constexpr int kSide = 2 * kRadius + 1;
constexpr int kPixels = kSide * kSide;
constexpr int kBorder = kRadius + 2;
using Clock = std::chrono::steady_clock;
using Pixels = std::array<float, kPixels>;

// Zero-mean unit norm templates remove constant exposure gain and offset.
// Search evaluates the actual correlation surface, without optical-flow linearization.
struct Patch {
  Pixels zm{};
  bool Read(const cv::Mat& im, const Vec2d& uv, double angle = 0) {
    const double c = std::cos(angle), s = std::sin(angle);
    const double margin = kRadius * (std::abs(c) + std::abs(s));
    if (!(uv.x() >= margin && uv.y() >= margin && uv.x() < im.cols - 1 - margin &&
          uv.y() < im.rows - 1 - margin))
      return false;
    int i = 0;
    float sum = 0;
    for (int y = -kRadius; y <= kRadius; y++) {
      for (int x = -kRadius; x <= kRadius; x++) {
        double u = uv.x() + x * c - y * s, v = uv.y() + y * c + x * s;
        int ix = int(u), iy = int(v);
        float a = u - ix, b = v - iy;
        const auto* row = im.ptr<uchar>(iy) + ix;
        const auto* next = row + im.step;
        float value =
            (1 - b) * (row[0] + a * (row[1] - row[0])) + b * (next[0] + a * (next[1] - next[0]));
        zm[i++] = value;
        sum += value;
      }
    }
    float n = 0;
    for (float& v : zm) {
      v -= sum / kPixels;
      n += v * v;
    }
    if (n < kPixels * 5.f)
      return false;
    const float inv = 1.f / std::sqrt(n);
    for (float& v : zm)
      v *= inv;
    return true;
  }

  float Score(const cv::Mat& im, int x, int y) const {
    if (x < kRadius || y < kRadius || x >= im.cols - kRadius || y >= im.rows - kRadius)
      return -2;
    int sum = 0, sq = 0;
    float dot = 0;
    for (int r = 0; r < kSide; r++) {
      const auto* row = im.ptr<uchar>(y + r - kRadius) + x - kRadius;
      for (int col = 0; col < kSide; col++) {
        int v = row[col];
        sum += v;
        sq += v * v;
        dot += zm[r * kSide + col] * v;
      }
    }
    float n = float(sq) - float(sum) * sum / kPixels;
    return n > kPixels * 4.f ? dot / std::sqrt(n) : -2;
  }

  float Score(const cv::Mat& im, const Vec2d& uv) const {
    Patch p;
    if (!p.Read(im, uv))
      return -2;
    return Eigen::Map<const Eigen::VectorXf>(zm.data(), kPixels)
        .dot(Eigen::Map<const Eigen::VectorXf>(p.zm.data(), kPixels));
  }
};

struct Peak {
  Vec2d uv = Vec2d::Zero();
  float score = -2;
  float curvature = 0;
  // The harmonic mean of the two peak curvatures approximates
  // localization precision. A narrow ridge is weak along its long axis.
  double ExcessVariance(double cycle_sq) const {
    const double mismatch = std::max(0., 1. - score);
    return std::min(4., 2. * cycle_sq + .2 * mismatch / std::max(.01f, curvature));
  }
  void Consider(const Patch& p, const cv::Mat& im, int x, int y) {
    const float v = p.Score(im, x, y);
    if (v > score) {
      score = v;
      uv = {double(x), double(y)};
    }
  }
  void Search(const Patch& p, const cv::Mat& im, const Vec2d& center, int radius) {
    if (!center.allFinite() || center.x() < -radius || center.y() < -radius ||
        center.x() >= im.cols + radius || center.y() >= im.rows + radius)
      return;
    int cx = cvRound(center.x()), cy = cvRound(center.y());
    for (int y = cy - radius; y <= cy + radius; y++)
      for (int x = cx - radius; x <= cx + radius; x++)
        Consider(p, im, x, y);
  }

  // Fit a full 2-D quadratic (including the mixed derivative), rejecting ridges.
  bool Refine(const Patch& p, const cv::Mat& im) {
    const int x = int(uv.x()), y = int(uv.y());
    if (x < kBorder || y < kBorder || x >= im.cols - kBorder || y >= im.rows - kBorder)
      return false;
    const float a = p.Score(im, x - 1, y), b = p.Score(im, x + 1, y);
    const float c = p.Score(im, x, y - 1), d = p.Score(im, x, y + 1);
    const float xx = 2 * score - a - b, yy = 2 * score - c - d;
    const float xy = .25f * (p.Score(im, x - 1, y + 1) + p.Score(im, x + 1, y - 1) -
                             p.Score(im, x - 1, y - 1) - p.Score(im, x + 1, y + 1));
    const float det = xx * yy - xy * xy;
    if (xx <= 0 || yy <= 0 || det < 0.002f * (xx + yy))
      return false;
    curvature = 2 * det / (xx + yy);
    Vec2d delta(.5 * (yy * (b - a) - xy * (d - c)) / det, .5 * (xx * (d - c) - xy * (b - a)) / det);
    if (delta.squaredNorm() > 1.44)
      return false;
    Vec2d trial = uv + delta;
    float fit = p.Score(im, trial);
    if (fit > score) {
      score = fit;
      uv = trial;
    }
    return true;
  }
};

bool Consistent(const cv::Mat& source, const cv::Mat& target, const Vec2d& src, const Vec2d& dst,
                double roll, double limit, double& cycle_sq) {
  Patch back;
  if (!back.Read(target, dst, roll))
    return false;
  Peak reverse;
  reverse.Search(back, source, src, 2);
  if (!reverse.Refine(back, source))
    return false;
  cycle_sq = (reverse.uv - src).squaredNorm();
  return cycle_sq < limit * limit;
}

struct Track {
  TrackedFeature f;
  // Last confirmed descriptor for this track. Only export a global vector
  // when inference ran on the query image itself.
  Eigen::VectorXf desc;
  Vec2d drift = Vec2d::Zero();
  Vec3d point = Vec3d::Zero();
  Patch host;
  double angle = 0;
};

class HfDirect final : public IFeatureFrontend {
 public:
  HfDirect(const VioConfig& c, std::shared_ptr<INeuralFeatureBackend> backend)
      : cfg_(c.frontend),
        backend_(std::move(backend)),
        left_(CameraModel::Create(c.rig.left)),
        right_(CameraModel::Create(c.rig.right)),
        t_rl_(c.rig.t_b_c1.inverse() * c.rig.t_b_c0),
        flip_(t_rl_.rotationMatrix().topLeftCorner<2, 2>().trace() < 0),
        global_(c.loop_closure.enabled),
        focal_(c.rig.left.fx) {
    if (!(cfg_.observation_noise_gain >= 0 && cfg_.observation_noise_gain <= 1))
      throw std::invalid_argument("observation_noise_gain must be in [0, 1]");
    if (!backend_)
      throw std::runtime_error("hf_direct requires an HF-Net model");
    if (cfg_.max_features < 1 || cfg_.grid_cols <= 0 || cfg_.grid_rows <= 0 ||
        cfg_.direct_interval < 1 || cfg_.min_feature_dist_px < 1)
      throw std::invalid_argument("Invalid hf_direct feature budget or grid");
  }
  void SetTranslationPrediction(std::optional<Vec3d> prediction) override {
    SetTranslationPrediction(prediction, prediction);
  }
  void SetTranslationPrediction(std::optional<Vec3d> prediction,
                                std::optional<Vec3d> integrated) override {
    integrated_ = std::move(integrated);
    translation_ = std::move(prediction);
  }
  void Reset() override {
    translation_.reset();
    integrated_.reset();
    stereo_rotation_.reset();
    probe_frames_ = 0;
    pitch_samples_.clear();
    tracks_.clear();
    previous_.release();
    stamp_ = 0;
    last_dt_ = 0;
    next_ = 1;
    ticks_ = 0;
    global_desc_.resize(0);
    stats_ = {};
    motion_rejections_ = 0;
    dynamic_frames_left_ = 0;
    exclusion_.clear();
  }
  size_t MotionRejections() const override { return motion_rejections_; }
  bool HasNeuralBackend() const override { return true; }
  NeuralInferenceStats InferenceStats() const override { return stats_; }
  OpticalFlowResult ProcessFrame(const StereoFrame&, const SO3d&, const LoopKeyframeFeatures*,
                                 const Vec3d*) override;
  LoopKeyframeFeatures NeuralStereoFeatures(FrameId id, TimestampNs stamp) override;

 private:
  Vec2d RightPixel(const Vec2d& v) const {
    if (!flip_)
      return v;
    return {right_->Width() - 1 - v.x(), right_->Height() - 1 - v.y()};
  }
  size_t motion_rejections_ = 0;
  int dynamic_frames_left_ = 0;
  std::vector<int> exclusion_;
  std::vector<Vec2d> RejectMoving(const SO3d&, std::vector<Track>&, size_t&) const;
  void RejectOutliers(const SO3d&, std::vector<Track>&) const;
  bool Stereo(const cv::Mat&, const cv::Mat&, Track&, double&) const;
  void CheckStereoAlignment(std::vector<double>& estimates);
  bool Probing() const {
    return cfg_.stereo_epipolar_px > 0 && probe_frames_ < 8 && pitch_samples_.size() < 3 &&
           t_rl_.translation().squaredNorm() > 1e-8;
  }
  std::optional<SO3d> stereo_rotation_;
  int probe_frames_ = 0;
  std::vector<double> pitch_samples_;
  std::optional<Vec3d> translation_, integrated_;
  OpticalFlowConfig cfg_;
  std::shared_ptr<INeuralFeatureBackend> backend_;
  std::unique_ptr<CameraModel> left_, right_;
  SE3d t_rl_;
  bool flip_, global_;
  double focal_;
  NeuralInferenceStats stats_;
  std::vector<Track> tracks_;
  cv::Mat previous_;
  Eigen::VectorXf global_desc_;
  TimestampNs stamp_ = 0;
  double last_dt_ = 0;
  FeatureId next_ = 1;
  int ticks_ = 0;
};

// A small rotation about the stereo baseline shifts the epipolar curve
// without changing disparity scale. Estimate only this observable component
// from verified patch pairs at startup. Freeze it before normal tracking.
void HfDirect::CheckStereoAlignment(std::vector<double>& estimates) {
  if (!Probing())
    return;
  ++probe_frames_;
  std::erase_if(estimates, [](double x) { return !std::isfinite(x); });
  if (estimates.size() < 20)
    return;
  auto median = [](std::vector<double>& v) {
    auto mid = v.begin() + v.size() / 2;
    std::nth_element(v.begin(), mid, v.end());
    return *mid;
  };
  const double pitch = median(estimates);
  int votes = 0;
  for (double x : estimates)
    votes += std::abs(x - pitch) * focal_ < .75;
  if (votes * 10 < int(estimates.size()) * 7 ||
      std::abs(pitch) * focal_ > std::min(3., cfg_.stereo_epipolar_px))
    return;
  if (!pitch_samples_.empty() && std::abs(pitch - pitch_samples_.back()) * focal_ > .4)
    pitch_samples_.clear();
  pitch_samples_.push_back(pitch);
  if (pitch_samples_.size() == 3) {
    const double angle = median(pitch_samples_);
    if (std::abs(angle) * focal_ > .75)
      stereo_rotation_ = SO3d::exp(angle * t_rl_.translation().normalized());
  }
}

bool HfDirect::Stereo(const cv::Mat& left, const cv::Mat& right, Track& t, double& pitch) const {
  auto& f = t.f;
  Vec3d ray;
  Patch p;
  if (!left_->Unproject(f.uv_left, &ray) || !p.Read(left, f.uv_left))
    return false;
  const Vec3d dir = t_rl_.so3() * ray;
  const bool probing = Probing();
  const bool compensate = stereo_rotation_.has_value();
  // Piecewise linear approximation of the distorted epipolar curve. A valid
  // previous range narrows the interval; new landmarks use the full depth range.
  const double prior = t.point.norm();
  const double lo = prior > 0 ? std::max(.025, .7 / prior - .13) : .025;
  const double hi = prior > 0 ? std::min(4., 1.4 / prior + .13) : 4.;
  Vec2d prev = Vec2d::Zero();
  Peak best;
  std::array<Peak, 512> peaks;
  int count = 0;
  bool valid = false;
  for (int i = 0; i <= 8; i++) {
    const double rho = lo + (hi - lo) * i / 8;
    Vec2d pos;
    Vec3d search_ray = dir + t_rl_.translation() * rho;
    if (compensate)
      search_ray = *stereo_rotation_ * search_ray;
    if (!right_->Project(search_ray, &pos) || !pos.allFinite()) {
      valid = false;
      continue;
    }
    pos = RightPixel(pos);
    if (valid) {
      Vec2d delta = pos - prev;
      int steps = std::max(1, int(std::min(128., std::ceil(delta.norm()))));
      for (int j = 0; j <= steps && count < int(peaks.size()); j++) {
        const Vec2d v = prev + delta * (double(j) / steps);
        if (!v.allFinite() || v.x() < kBorder || v.y() < kBorder || v.x() >= right.cols - kBorder ||
            v.y() >= right.rows - kBorder)
          continue;
        Peak& peak = peaks[count++];
        peak.Consider(p, right, cvRound(v.x()), cvRound(v.y()));
        if (probing) {
          peak.Consider(p, right, cvRound(v.x()), cvRound(v.y()) + 2);
          peak.Consider(p, right, cvRound(v.x()), cvRound(v.y()) - 2);
        }
        if (peak.score > best.score)
          best = peak;
      }
    }
    prev = pos;
    valid = true;
  }
  if (best.score < .60f)
    return false;
  Vec2d seed = best.uv;
  best.Search(p, right, seed, 1);
  if (!best.Refine(p, right) || best.score < .81f)
    return false;
  for (int i = 0; i < count; i++)
    if (peaks[i].score > best.score - .045 && (peaks[i].uv - best.uv).squaredNorm() > 16)
      return false;
  Vec3d xyz;
  Vec2d uv = RightPixel(best.uv);
  double cycle_sq;
  if (!Consistent(left, right, f.uv_left, best.uv, 0, .65, cycle_sq))
    return false;
  if (probing || compensate) {
    Vec3d measured;
    if (!right_->Unproject(uv, &measured))
      return false;
    if (probing) {
      const Vec3d axis = t_rl_.translation().normalized();
      const Vec3d normal = axis.cross(dir);
      const double slope = normal.dot(axis.cross(measured));
      if (std::abs(slope) > .25)
        pitch = normal.dot(measured) / slope;
    }
    // Backend observations stay in the configured, nominal right camera.
    if (compensate && !right_->Project(stereo_rotation_->inverse() * measured, &uv))
      return false;
  }
  if (!TriangulateRayPair(*left_, *right_, t_rl_, f.uv_left, uv, 40., &xyz))
    return false;
  Vec2d check;
  if (!right_->Project(t_rl_ * xyz, &check) || (check - uv).norm() > .7)
    return false;

  f.uv_right = uv;
  if (cfg_.observation_noise_gain > 0) {
    const double excess = best.ExcessVariance(cycle_sq) + 2. * (check - uv).squaredNorm();
    f.stereo_sigma_scale = std::sqrt(1. + cfg_.observation_noise_gain * excess);
  }
  t.point = xyz;
  return true;
}

LoopKeyframeFeatures HfDirect::NeuralStereoFeatures(FrameId id, TimestampNs stamp) {
  if (stamp != stamp_ || tracks_.empty())
    return {};
  LoopKeyframeFeatures out;
  out.descriptor_type = DescriptorType::kHfNet;
  out.frame_id = id;
  out.timestamp_ns = stamp;
  out.global_descriptor = global_desc_;
  out.local_descriptors.resize(tracks_[0].desc.size(), tracks_.size());
  int i = 0;
  for (const auto& t : tracks_) {
    out.local_descriptors.col(i++) = t.desc;
    out.feature_ids.push_back(t.f.id);
    out.keypoints_px.push_back(t.f.uv_left);
    out.scores.push_back(t.f.quality_score);
    out.has_3d.push_back(t.f.has_right);
    out.keypoints_3d_cam.push_back(t.point);
  }
  return out;
}

// A textured moving plane can win a global RANSAC vote. Before fitting a
// pose, check whether nearby depth-bearing tracks disagree coherently with
// the inertial prediction while a spatially distributed background agrees.
std::vector<Vec2d> HfDirect::RejectMoving(const SO3d& rotation, std::vector<Track>& next,
                                          size_t& rejected) const {
  std::vector<Vec2d> moving;
  if (!cfg_.motion_consistency || !integrated_)
    return moving;

  struct Sample {
    size_t index;
    Vec2d error;
  };
  std::vector<Sample> suspect;
  int background = 0;
  unsigned sectors = 0;
  for (size_t i = 0; i < next.size(); ++i) {
    if (!next[i].f.id || !tracks_[i].f.has_right)
      continue;
    Vec2d uv;
    if (!left_->Project(rotation * tracks_[i].point + *integrated_, &uv) || !uv.allFinite())
      continue;
    const Vec2d& observation = next[i].f.uv_left;
    const Vec2d residual = observation - uv;
    if (residual.squaredNorm() < 9.) {
      ++background;
      int x = int(3 * observation.x() / left_->Width());
      int y = int(3 * observation.y() / left_->Height());
      sectors |= 1u << (3 * y + x);
    } else if (residual.squaredNorm() > 16.) {
      suspect.push_back({i, residual});
    }
  }
  if ((!dynamic_frames_left_ && (background < 5 || std::popcount(sectors) < 3)) ||
      suspect.size() < 4)
    return moving;

  const double radius = .17 * left_->Width();
  for (const auto& s : suspect) {
    const Vec2d& center = next[s.index].f.uv_left;
    int support = 0;
    for (const auto& t : suspect) {
      if (s.index == t.index || (center - next[t.index].f.uv_left).squaredNorm() > radius * radius)
        continue;
      if (s.error.dot(t.error) > .6 * s.error.norm() * t.error.norm())
        ++support;
    }
    if (support >= 2)
      moving.push_back(center);
  }
  // Require a stronger consensus to enter dynamic mode than to maintain it.
  if (moving.size() < (dynamic_frames_left_ ? 4u : 10u))
    return {};
  for (const auto& s : suspect) {
    if (std::any_of(moving.begin(), moving.end(), [&](const Vec2d& v) {
          return (v - next[s.index].f.uv_left).squaredNorm() < .25 * radius * radius;
        })) {
      next[s.index].f.id = 0;
      ++rejected;
    }
  }
  return moving;
}

void HfDirect::RejectOutliers(const SO3d& rotation, std::vector<Track>& next) const {
  const int n = int(next.size());
  // Estimate the inter-frame transform only for outlier rejection. No pose is
  // inserted into BA a second time. Fall back to the photometric tests if weak.
  std::vector<cv::Point3f> object;
  std::vector<cv::Point2f> image;
  for (int i = 0; i < n; i++) {
    if (!next[i].f.id || !tracks_[i].f.has_right)
      continue;
    Vec3d b;
    if (!left_->Unproject(next[i].f.uv_left, &b) || b.z() < .2)
      continue;
    const auto& p = tracks_[i].point;
    object.emplace_back(p.x(), p.y(), p.z());
    image.emplace_back(b.x() / b.z(), b.y() / b.z());
  }
  cv::Mat rvec, tvec, inliers;
  if (object.size() >= 12 &&
      cv::solvePnPRansac(object, image, cv::Mat::eye(3, 3, CV_64F), cv::noArray(), rvec, tvec,
                         false, 48, 4.f / focal_, .99, inliers, cv::SOLVEPNP_EPNP) &&
      inliers.rows >= std::max(10, int(object.size() / 2))) {
    const SO3d fit = SO3d::exp({rvec.at<double>(0), rvec.at<double>(1), rvec.at<double>(2)});
    const Vec3d shift(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
    if ((fit.inverse() * rotation).log().norm() < .06) {
      for (int i = 0; i < n; i++) {
        if (!next[i].f.id)
          continue;
        if (tracks_[i].f.has_right) {
          Vec2d uv;
          if (!left_->Project(fit * tracks_[i].point + shift, &uv) ||
              (uv - next[i].f.uv_left).norm() > 3.5)
            next[i].f.id = 0;
        } else {
          Vec3d prev_ray, ray;
          if (left_->Unproject(tracks_[i].f.uv_left, &prev_ray) &&
              left_->Unproject(next[i].f.uv_left, &ray)) {
            Vec3d normal = shift.cross(fit * prev_ray);
            if (normal.norm() > .003 && std::abs(ray.dot(normal.normalized())) * focal_ > 2.5)
              next[i].f.id = 0;
          }
        }
      }
    }
  }
}

OpticalFlowResult HfDirect::ProcessFrame(const StereoFrame& frame, const SO3d& rotation,
                                         const LoopKeyframeFeatures* external,
                                         const Vec3d* gyro_delta) {
  const auto start = Clock::now();
  OpticalFlowResult out;
  out.timestamp_ns = frame.timestamp_ns;
  const cv::Mat& left = frame.left_gray;
  cv::Mat right;
  if (left.type() != CV_8UC1 || frame.right_gray.type() != CV_8UC1 ||
      left.size() != cv::Size(left_->Width(), left_->Height()) ||
      frame.right_gray.size() != cv::Size(right_->Width(), right_->Height()) ||
      (!previous_.empty() && frame.timestamp_ns <= stamp_))
    return out;
  if (flip_)
    cv::rotate(frame.right_gray, right, cv::ROTATE_180);
  else
    right = frame.right_gray;
  const double dt = NsToSec(frame.timestamp_ns - stamp_);
  if (dt > .25) {
    tracks_.clear();
    dynamic_frames_left_ = 0;
    exclusion_.clear();
  }
  global_desc_.resize(0);
  LoopKeyframeFeatures pool;
  const bool refresh = dynamic_frames_left_ || tracks_.empty() ||
                       tracks_.size() < size_t(cfg_.max_features / 2) ||
                       ticks_ + 1 >= cfg_.direct_interval || rotation.log().norm() > .1;
  if (external)
    pool = *external;
  else if (refresh) {
    HfNetRawOutput raw;
    const auto begin = Clock::now();
    if (backend_->InferWithOptions(left, &raw, global_)) {
      ++stats_.successful;
      HfNetPostProcConfig pc;
      pc.max_keypoints = std::max(260, cfg_.max_features * 2);
      pc.score_threshold = cfg_.hfnet_score_threshold;
      if (dynamic_frames_left_) {
        pc.max_keypoints = std::max(600, 4 * cfg_.max_features);
        pc.score_threshold = .002;
      }
      pool = HfNetLoopDetector(pc).PostProcess(0, frame.timestamp_ns, left.cols, left.rows, raw);
      for (auto& uv : pool.keypoints_px)
        uv.array() -= .5;
    } else
      ++stats_.failed;
    out.inference_time_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
  }
  if (pool.local_descriptors.cols() != int(pool.keypoints_px.size()) ||
      pool.local_descriptors.rows() <= 0 || !pool.local_descriptors.allFinite() ||
      !pool.global_descriptor.allFinite() ||
      (!tracks_.empty() && tracks_[0].desc.size() != pool.local_descriptors.rows()))
    pool = {};
  global_desc_ = std::move(pool.global_descriptor);
  const int n = tracks_.size(), m = pool.keypoints_px.size();
  ticks_ = m > 0 ? 0 : std::min(cfg_.direct_interval, ticks_ + 1);
  const Mat3d r = rotation.matrix();
  const double roll = std::atan2(r(1, 0), r(0, 0));
  const double ratio = last_dt_ > 0 ? std::clamp(dt / last_dt_, .3, 2.) : 1.;
  std::vector<Vec2d> gyro(n), pred(n);
  std::vector<int> best(n, -1), reverse(m, -1);
  std::vector<float> top(m, -2);
  // Mutual descriptor search. The ratio uses squared distances between unit vectors.
  for (int i = 0; i < n; i++) {
    const auto& t = tracks_[i];
    Vec3d bearing;
    if (!left_->Unproject(t.f.uv_left, &bearing) || !left_->Project(rotation * bearing, &gyro[i]) ||
        !gyro[i].allFinite())
      gyro[i] = t.f.uv_left;
    pred[i] = gyro[i] + ratio * t.drift;
    if (translation_ && t.f.has_right) {
      Vec2d reproj;
      if (left_->Project(rotation * t.point + *translation_, &reproj) &&
          left_->InBounds(reproj, kBorder))
        pred[i] = reproj;
    }
    const double radius = cfg_.hfnet_search_radius_px;
    float first = -2, second = -2;
    for (int j = 0; j < m; j++) {
      if ((pool.keypoints_px[j] - pred[i]).squaredNorm() > radius * radius)
        continue;
      const float sim = t.desc.dot(pool.local_descriptors.col(j));
      if (sim > top[j]) {
        top[j] = sim;
        reverse[j] = i;
      }
      if (sim > first) {
        second = first;
        first = sim;
        best[i] = j;
      } else if (sim > second)
        second = sim;
    }
    if (first < cfg_.hfnet_min_cos_sim ||
        1 - first >= cfg_.hfnet_ratio_thresh * cfg_.hfnet_ratio_thresh * (1 - second))
      best[i] = -1;
  }
  std::vector<Track> next(n);
  std::vector<uint8_t> matched(n);
  cv::parallel_for_(cv::Range(0, n), [&](const cv::Range& range) {
    for (int i = range.start; i < range.end; i++) {
      const Track& t = tracks_[i];
      Patch patch;
      if (!patch.Read(previous_, t.f.uv_left, -roll))
        continue;
      const int j = best[i];
      bool hit = j >= 0 && reverse[j] == i;
      Peak peak;
      if (hit)
        peak.Search(patch, left, pool.keypoints_px[j], 4);
      if (!hit || peak.score < .84f) {
        Peak near;
        near.Search(patch, left, pred[i], t.f.age > 1 ? 4 : 7);
        if (near.score > peak.score + .015f) {
          peak = near;
          hit = false;
        }
      }
      if (peak.score < (hit ? .56f : .74f) || !peak.Refine(patch, left) ||
          peak.score < (hit ? .72f : .87f))
        continue;
      if (hit && (peak.uv - pool.keypoints_px[j]).squaredNorm() > 25)
        continue;
      // Verify the original appearance while the viewpoint is compatible.
      const double angle = t.angle + roll;
      Peak anchor;
      anchor.Search(t.host, left, peak.uv, 2);
      const bool anchored = std::abs(angle) < .16 && anchor.score > .75f &&
                            anchor.Refine(t.host, left) && anchor.score > .85f;
      if (anchored && (anchor.uv - peak.uv).squaredNorm() > 2.25)
        continue;
      if (anchored)
        peak.uv = anchor.uv;
      double cycle_sq;
      if (!left_->InBounds(peak.uv, kBorder) ||
          !Consistent(previous_, left, t.f.uv_left, peak.uv, roll, .65, cycle_sq))
        continue;
      Track& u = next[i];
      u = t;
      if (!anchored && (anchor.score < .72f || std::abs(angle) >= .16)) {
        if (!u.host.Read(left, peak.uv))
          continue;
        u.angle = 0;
      } else
        u.angle = angle;
      u.drift = peak.uv - gyro[i];
      if (hit) {
        u.desc = pool.local_descriptors.col(j);
        matched[i] = 1;
      }
      auto& f = u.f;
      f.age++;
      f.uv_left = peak.uv;
      f.quality_score = peak.score;
      f.obs_sigma_scale = 1. + std::max(0., .94 - peak.score) * 3;
      if (cfg_.observation_noise_gain > 0) {
        const double excess = (anchored ? anchor : peak).ExcessVariance(cycle_sq);
        f.obs_sigma_scale *= std::sqrt(1. + cfg_.observation_noise_gain * excess);
      }
      f.stereo_sigma_scale = 1.;
      f.velocity_left = (f.uv_left - t.f.uv_left) / dt;
      f.has_left_velocity = true;
      f.has_right_velocity = false;
      f.velocity_right.setZero();
      f.has_right = false;
    }
  });
  // With a long frame gap, the predicted pixel error is no longer
  // comparable to that for an adjacent frame. Keep geometric RANSAC.
  size_t rejected = 0;
  auto moving = dt <= .075 ? RejectMoving(rotation, next, rejected) : std::vector<Vec2d>{};
  RejectOutliers(rotation, next);
  std::vector<uint8_t> used(m);
  std::vector<Track> active;
  std::vector<int> parent;
  std::vector<double> motion;
  const int rows = cfg_.grid_rows, cols = cfg_.grid_cols;
  std::vector<int> cells(rows * cols);
  auto cell = [&](const Vec2d& v) {
    return int(v.x() * cols / left.cols) + int(v.y() * rows / left.rows) * cols;
  };
  auto crowded = [&](const Vec2d& p, double distance) {
    return std::any_of(active.begin(), active.end(), [&](const Track& t) {
      return (p - t.f.uv_left).squaredNorm() < distance * distance;
    });
  };
  for (int i = 0; i < n; i++) {
    if (next[i].f.id == 0 || crowded(next[i].f.uv_left, 5))
      continue;
    if (matched[i])
      used[best[i]] = 1;
    motion.push_back(next[i].drift.norm());
    ++cells[cell(next[i].f.uv_left)];
    active.push_back(std::move(next[i]));
    parent.push_back(i);
  }
  // On a skipped inference frame, a sudden view or lighting change can
  // invalidate the prediction. Retry this image before committing any track.
  if (!refresh && !external && active.size() < size_t(std::min(24, cfg_.max_features / 3))) {
    ticks_ = cfg_.direct_interval;
    auto retry = ProcessFrame(frame, rotation, nullptr, gyro_delta);
    retry.tracking_time_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return retry;
  }
  motion_rejections_ += rejected;
  if (!moving.empty())
    dynamic_frames_left_ = 10;
  else if (dynamic_frames_left_)
    --dynamic_frames_left_;
  if (exclusion_.empty())
    exclusion_.resize(cells.size());
  for (int& tick : exclusion_)
    tick = std::max(0, tick - 1);
  for (const auto& uv : moving)
    exclusion_[cell(uv)] = 5;
  out.num_temporal_candidates = n;
  out.num_temporal_inliers = active.size();
  if (motion.size() >= 8) {
    auto mid = motion.begin() + motion.size() / 2;
    std::nth_element(motion.begin(), mid, motion.end());
    out.median_flow_px = *mid;
  }
  int quota = (cfg_.max_features + rows * cols - 1) / (rows * cols);
  for (int pass = 0; pass < 2; pass++) {
    for (int j = 0; j < m && int(active.size()) < cfg_.max_features; j++) {
      const Vec2d& v = pool.keypoints_px[j];
      if (used[j] || !left_->InBounds(v, kBorder) || (!pass && cells[cell(v)] >= quota) ||
          crowded(v, cfg_.min_feature_dist_px) || pool.local_descriptors.col(j).squaredNorm() < .5)
        continue;
      if (dynamic_frames_left_ && (cells[cell(v)] >= quota || exclusion_[cell(v)]))
        continue;
      // Avoid respawning rejected tracks under new IDs on this image.
      if (std::any_of(moving.begin(), moving.end(),
                      [&](const Vec2d& p) { return (v - p).norm() < .07 * left.cols; }))
        continue;
      Track t;
      if (!t.host.Read(left, v))
        continue;
      t.f.id = next_++;
      t.f.uv_left = v;
      t.desc = pool.local_descriptors.col(j);
      active.push_back(std::move(t));
      parent.push_back(-1);
      ++cells[cell(v)];
      ++out.num_new_features;
      used[j] = 1;
    }
  }
  if (!gyro_delta && !tracks_.empty())
    out.velocity_reference_ns = stamp_;
  std::vector<double> pitch(active.size(), std::numeric_limits<double>::quiet_NaN());
  cv::parallel_for_(cv::Range(0, int(active.size())), [&](const cv::Range& range) {
    for (int i = range.start; i < range.end; i++) {
      auto& t = active[i];
      auto& f = t.f;
      f.has_right = Stereo(left, right, t, pitch[i]);
      if (!f.has_right)
        t.point.setZero();
      if (f.has_right && parent[i] >= 0 && tracks_[parent[i]].f.has_right) {
        f.velocity_right = (f.uv_right - tracks_[parent[i]].f.uv_right) / dt;
        f.has_right_velocity = true;
      }
      if (gyro_delta && f.has_left_velocity) {
        auto correct = [](const CameraModel& cam, const Vec2d& pixel, const Vec3d& delta,
                          Vec2d& vel) {
          Vec3d ray;
          Vec2d uv;
          Eigen::Matrix<double, 2, 3> jac;
          if (cam.Unproject(pixel, &ray) && cam.Project(ray, &uv, &jac))
            vel += jac * ray.cross(delta);
        };
        correct(*left_, f.uv_left, *gyro_delta, f.velocity_left);
        if (f.has_right_velocity)
          correct(*right_, f.uv_right, t_rl_.so3() * (*gyro_delta), f.velocity_right);
      }
    }
  });
  for (const auto& t : active) {
    out.features.push_back(t.f);
    if (t.f.has_right) {
      ++out.num_stereo_matches;
      Vec2d projected;
      if (right_->Project(t_rl_ * t.point, &projected))
        out.mean_stereo_epipolar_err_px += (projected - t.f.uv_right).norm();
      out.mean_stereo_disparity_px += (t.f.uv_left - RightPixel(t.f.uv_right)).norm();
    }
  }
  if (out.num_stereo_matches) {
    out.mean_stereo_epipolar_err_px /= out.num_stereo_matches;
    out.mean_stereo_disparity_px /= out.num_stereo_matches;
  }
  CheckStereoAlignment(pitch);
  tracks_ = std::move(active);
  previous_ = left.clone();
  stamp_ = frame.timestamp_ns;
  last_dt_ = dt;
  out.tracking_time_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  return out;
}
}  // namespace

std::unique_ptr<IFeatureFrontend> MakeHfDirect(const VioConfig& c,
                                               std::shared_ptr<INeuralFeatureBackend> backend) {
  return std::make_unique<HfDirect>(c, std::move(backend));
}
}  // namespace r680_vio
