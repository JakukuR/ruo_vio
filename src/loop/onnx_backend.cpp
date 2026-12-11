#include "r680_vio/loop/onnx_backend.hpp"

#include <algorithm>
#include <cstring>
#include <opencv2/imgproc.hpp>

namespace r680_vio {

OnnxFeatureBackend::OnnxFeatureBackend(const OnnxBackendConfig& config) : config_(config) {
  if (config_.model_path.empty()) {
    return;
  }
  try {
    net_ = cv::dnn::readNetFromONNX(config_.model_path);
    if (net_.empty()) {
      return;
    }
    if (config_.use_cuda) {
      net_.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
      net_.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA_FP16);
    } else {
      net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
      net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    }
    output_names_ = {config_.score_output_name, config_.local_desc_output_name,
                     config_.global_desc_output_name};
    loaded_ = true;
  } catch (const cv::Exception&) {
    loaded_ = false;
  }
}

bool OnnxFeatureBackend::Infer(const cv::Mat& gray_image, HfNetRawOutput* raw_out) {
  if (!loaded_ || gray_image.empty() || raw_out == nullptr) [[unlikely]] {
    return false;
  }

  cv::Mat mono = gray_image;
  if (mono.channels() == 3) {
    cv::cvtColor(mono, mono, cv::COLOR_BGR2GRAY);
  }
  cv::Mat resized;
  if (mono.cols != config_.input_width || mono.rows != config_.input_height) {
    cv::resize(mono, resized, cv::Size(config_.input_width, config_.input_height), 0.0, 0.0,
               cv::INTER_LINEAR);
  } else {
    resized = mono;
  }

  // Normalize uint8 [0, 255] -> float32 [0, 1] NCHW tensor [1, 1, H, W].
  cv::Mat blob = cv::dnn::blobFromImage(resized, 1.0 / 255.0,
                                        cv::Size(config_.input_width, config_.input_height),
                                        cv::Scalar(0.0), false, false, CV_32F);

  std::vector<cv::Mat> outs;
  try {
    net_.setInput(blob);
    net_.forward(outs, output_names_);
  } catch (const cv::Exception&) {
    return false;
  }
  const int height = config_.input_height / 8, width = config_.input_width / 8;
  auto valid_map = [&](const cv::Mat& map) {
    return map.type() == CV_32F && map.dims == 4 && map.size[0] == 1 && map.size[2] == height &&
           map.size[3] == width;
  };
  if (outs.size() != 3 || !valid_map(outs[0]) || outs[0].size[1] != 65 || !valid_map(outs[1]) ||
      outs[2].empty() || outs[2].type() != CV_32F) {
    return false;
  }

  raw_out->score_map.clear();
  raw_out->input_width = config_.input_width;
  raw_out->input_height = config_.input_height;
  raw_out->grid_w = config_.input_width / 8;
  raw_out->grid_h = config_.input_height / 8;

  auto copy_flat = [](const cv::Mat& m, std::vector<float>* dst) {
    cv::Mat cont = m.isContinuous() ? m : m.clone();
    const size_t n = cont.total();
    dst->resize(n);
    std::memcpy(dst->data(), cont.ptr<float>(), n * sizeof(float));
  };

  copy_flat(outs[0], &raw_out->score_logits);
  copy_flat(outs[1], &raw_out->local_desc_map);
  copy_flat(outs[2], &raw_out->global_desc_raw);

  if (outs[1].dims >= 2) {
    raw_out->local_dim = outs[1].size[1];
  }
  raw_out->global_dim = static_cast<int>(raw_out->global_desc_raw.size());
  return true;
}

}  // namespace r680_vio
