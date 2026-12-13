// Controlled image-space experiment. Apply a known fractional translation
// to real stereo textures. No VIO output or reference trajectory involved.
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <unordered_map>

#include "r680_vio/frontend/hf_direct.hpp"
#include "r680_vio/loop/onnx_backend.hpp"

namespace fs = std::filesystem;
using namespace r680_vio;

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: check_patch_noise config model sequence...\n";
    return 1;
  }
  const auto cfg = VioConfig::LoadFromYaml(argv[1]);
  if (!cfg.frontend.patch_covariance)
    return 2;
  cv::setNumThreads(1);
  cv::RNG rng(7341);
  OnnxBackendConfig model;
  model.model_path = argv[2];
  auto backend = LoadHfNetBackend(model);
  std::cout << "sequence,index,noise,original,tracked,err2,weak2,strong2,variance,scalar_var\n";
  for (int i = 3; i < argc; ++i) {
    const fs::path root(argv[i]);
    std::vector<fs::path> images;
    for (auto& file : fs::directory_iterator(root / "mav0/cam0/data"))
      if (file.path().extension() == ".png")
        images.push_back(file.path());
    std::sort(images.begin(), images.end());
    for (int k = 1; k <= 16; ++k) {
      const fs::path path = images.at(k * images.size() / 17);
      StereoFrame original{
          1000000000, cv::imread(path.string(), cv::IMREAD_GRAYSCALE),
          cv::imread((root / "mav0/cam1/data" / path.filename()).string(), cv::IMREAD_GRAYSCALE)};
      const Vec2d shift(k % 2 ? 1.375 : -1.375, (k / 2) % 2 ? -.625 : .625);
      const cv::Matx23d transform(1, 0, shift.x(), 0, 1, shift.y());
      for (double sigma : {0., 4., 12.}) {
        auto warp = [&](const cv::Mat& source) {
          cv::Mat target, noise(source.size(), CV_16S);
          cv::warpAffine(source, target, transform, source.size(), cv::INTER_CUBIC,
                         cv::BORDER_REFLECT_101);
          rng.fill(noise, cv::RNG::NORMAL, 0., sigma);
          cv::add(target, noise, target, cv::noArray(), CV_8U);
          return target;
        };
        auto frontend = MakeHfDirect(cfg, backend);
        const auto a = frontend->ProcessFrame(original);
        const auto b = frontend->ProcessFrame(
            {1050000000, warp(original.left_gray), warp(original.right_gray)});
        std::unordered_map<FeatureId, Vec2d> start;
        for (const auto& f : a.features)
          start[f.id] = f.uv_left;
        int n = 0;
        for (const auto& f : b.features)
          n += start.contains(f.id);
        if (!n)
          throw std::runtime_error("No surviving features");
        for (const auto& f : b.features) {
          if (!start.contains(f.id))
            continue;
          const Vec2d e = f.uv_left - start.at(f.id) - shift;
          const auto& c = f.left_cov_px2;
          const double angle = .5 * std::atan2(2. * c.y(), c.x() - c.z());
          const double weak = e.dot(Vec2d(std::cos(angle), std::sin(angle)));
          const double strong = e.dot(Vec2d(-std::sin(angle), std::cos(angle)));
          std::cout << root.filename().string() << ',' << k << ',' << sigma << ',' << start.size()
                    << ',' << n << ',' << e.squaredNorm() << ',' << weak * weak << ','
                    << strong * strong << ',' << c.x() + c.z() << ','
                    << std::pow(cfg.backend.pixel_noise_sigma * f.obs_sigma_scale, 2) << '\n';
        }
      }
    }
  }
}
