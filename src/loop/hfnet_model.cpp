#include "r680_vio/loop/onnx_backend.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#ifdef R680_HAVE_ORT
#include <onnxruntime_cxx_api.h>
#endif

namespace r680_vio {
#ifdef R680_HAVE_HBDNN
std::shared_ptr<INeuralFeatureBackend> LoadX5HfNet(const OnnxBackendConfig& cfg);
#endif
#ifdef R680_HAVE_ORT
namespace {
// HFNet-SLAM's published export consumes NHWC grayscale intensities in [0,255].
// The graph applies its own normalization, decodes detector scores and performs NetVLAD.
class HfNetSlamModel final : public INeuralFeatureBackend {
 public:
  explicit HfNetSlamModel(const OnnxBackendConfig& config)
      : width_(config.input_width),
        height_(config.input_height),
        env_(ORT_LOGGING_LEVEL_WARNING, "HF-Net"),
        session_(nullptr) {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(std::max(1, config.intra_op_threads));
    options.SetInterOpNumThreads(1);
    session_ = Ort::Session(env_, config.model_path.c_str(), options);
    Ort::AllocatorWithDefaultOptions allocator;
    for (size_t i = 0; i < session_.GetOutputCount(); ++i)
      has_global_ |= std::string(session_.GetOutputNameAllocated(i, allocator).get()) == outputs_[2];
  }

  bool HasGlobalHead() const override { return has_global_; }

  bool HasPublishedSignature() const {
    Ort::AllocatorWithDefaultOptions allocator;
    if (session_.GetInputCount() != 1 ||
        std::string(session_.GetInputNameAllocated(0, allocator).get()) != "image:0")
      return false;
    std::vector<std::string> names;
    for (size_t i = 0; i < session_.GetOutputCount(); ++i)
      names.emplace_back(session_.GetOutputNameAllocated(i, allocator).get());
    return std::all_of(outputs_.begin(), outputs_.begin() + 2, [&](const char* name) {
      return std::find(names.begin(), names.end(), name) != names.end();
    });
  }

  bool Infer(const cv::Mat& gray, HfNetRawOutput* out) override {
    return InferWithOptions(gray, out, /*compute_global=*/true);
  }

  bool InferWithOptions(const cv::Mat& gray, HfNetRawOutput* out, bool compute_global) override {
    if (!out)
      return false;
    return Run(gray, compute_global, [&](HfNetRawOutput raw, const float* local) {
      const int cells = raw.grid_w * raw.grid_h;
      raw.local_desc_map.resize(cells * raw.local_dim);
      cv::Mat src(cells, raw.local_dim, CV_32F, const_cast<float*>(local));
      cv::Mat dst(raw.local_dim, cells, CV_32F, raw.local_desc_map.data());
      cv::transpose(src, dst);
      *out = std::move(raw);
    });
  }

  bool Detect(const cv::Mat& gray, TimestampNs stamp, bool compute_global,
              const HfNetLoopDetector& detector, LoopKeyframeFeatures* out) override {
    if (!out)
      return false;
    return Run(gray, compute_global, [&](const HfNetRawOutput& raw, const float* local) {
      const size_t count = static_cast<size_t>(raw.grid_w) * raw.grid_h * raw.local_dim;
      *out = detector.PostProcess(0, stamp, gray.cols, gray.rows, raw, {local, count});
    });
  }

 private:
  template <typename Consumer>
  bool Run(const cv::Mat& gray, bool compute_global, Consumer consume) {
    if (gray.empty() || gray.type() != CV_8UC1)
      return false;
    cv::Mat resized, input;
    cv::resize(gray, resized, {width_, height_}, 0, 0, cv::INTER_LINEAR);
    resized.convertTo(input, CV_32F);
    const std::array<int64_t, 4> shape{1, height_, width_, 1};
    const char* name = "image:0";
    compute_global = compute_global && has_global_;
    const size_t num_outputs = compute_global ? outputs_.size() : 2;
    try {
      auto tensor = Ort::Value::CreateTensor<float>(memory_, input.ptr<float>(), input.total(),
                                                    shape.data(), shape.size());
      auto values = session_.Run(Ort::RunOptions{nullptr}, &name, &tensor, 1, outputs_.data(),
                                 num_outputs);
      const int gw = width_ / 8, gh = height_ / 8;
      const std::array<std::vector<int64_t>, 3> expected{
          std::vector<int64_t>{1, height_, width_}, {1, gh, gw, 256}, {1, 4096}};
      for (size_t i = 0; i < values.size(); ++i) {
        const auto info = values[i].GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            info.GetShape() != expected[i])
          return false;
      }
      HfNetRawOutput raw;
      raw.input_width = width_;
      raw.input_height = height_;
      raw.grid_w = gw;
      raw.grid_h = gh;
      const float* scores = values[0].GetTensorData<float>();
      const float* local = values[1].GetTensorData<float>();
      raw.score_map.assign(scores, scores + width_ * height_);
      if (compute_global && values.size() >= 3) {
        const float* global = values[2].GetTensorData<float>();
        raw.global_desc_raw.assign(global, global + raw.global_dim);
      }
      consume(std::move(raw), local);
      return true;
    } catch (const Ort::Exception&) {
      return false;
    }
  }

  bool has_global_ = false;
  int width_, height_;
  Ort::Env env_;
  Ort::Session session_;
  Ort::MemoryInfo memory_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const std::array<const char*, 3> outputs_{"scores_dense_nms:0", "local_descriptor_map:0",
                                            "global_descriptor:0"};
};
}  // namespace
#endif

std::shared_ptr<INeuralFeatureBackend> LoadHfNetBackend(const OnnxBackendConfig& config) {
  if (config.input_width <= 0 || config.input_height <= 0 || config.input_width % 8 != 0 ||
      config.input_height % 8 != 0)
    throw std::invalid_argument("HF-Net input dimensions must be positive multiples of eight");
  if (config.model_path.ends_with(".bin")) {
#ifdef R680_HAVE_HBDNN
    return LoadX5HfNet(config);
#else
    throw std::runtime_error("This build has no RDK X5 BPU backend");
#endif
  }
#ifdef R680_HAVE_ORT
  try {
    auto published = std::make_shared<HfNetSlamModel>(config);
    HfNetRawOutput probe;
    if (published->HasPublishedSignature() &&
        published->Infer(cv::Mat::zeros(config.input_height, config.input_width, CV_8UC1), &probe)) {
      std::fputs("HF-Net inference backend: ONNX Runtime (published export)\n", stderr);
      return published;
    }
  } catch (const Ort::Exception&) {
  }
#endif
  auto raw_heads = std::make_shared<OnnxFeatureBackend>(config);
  HfNetRawOutput probe;
  if (!raw_heads->IsLoaded() ||
      !raw_heads->Infer(cv::Mat::zeros(config.input_height, config.input_width, CV_8UC1), &probe))
    return nullptr;
  std::fputs("HF-Net inference backend: OpenCV DNN (raw heads)\n", stderr);
  return raw_heads;
}
}  // namespace r680_vio
