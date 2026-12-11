#pragma once

#include <opencv2/dnn.hpp>
#include <string>

#include "r680_vio/loop/feature_net.hpp"

namespace r680_vio {

struct OnnxBackendConfig {
  std::string model_path;
  int input_width = 320;
  int input_height = 200;
  std::string score_output_name = "scores_dense";
  std::string local_desc_output_name = "local_descriptor_map";
  std::string global_desc_output_name = "global_descriptor";
  bool use_cuda = false;
  int intra_op_threads = 1;
};

// Portable ONNX implementation of INeuralFeatureBackend powered by OpenCV DNN.
// Runs on x86_64 workstation and Orin NX out of the box; shares the exact Conv-boundary
// HfNetRawOutput contract with TensorRT (Orin) and Horizon hbDNN (RDK-X5) backends.
class OnnxFeatureBackend final : public INeuralFeatureBackend {
 public:
  explicit OnnxFeatureBackend(const OnnxBackendConfig& config);

  [[nodiscard]] bool IsLoaded() const noexcept { return loaded_; }

  [[nodiscard]] bool Infer(const cv::Mat& gray_image, HfNetRawOutput* raw_out) override;

 private:
  OnnxBackendConfig config_;
  cv::dnn::Net net_;
  std::vector<std::string> output_names_;
  bool loaded_ = false;
};

std::shared_ptr<INeuralFeatureBackend> LoadHfNetBackend(const OnnxBackendConfig& config);

}  // namespace r680_vio
