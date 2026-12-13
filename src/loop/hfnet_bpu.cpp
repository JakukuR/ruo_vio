#include "r680_vio/loop/onnx_backend.hpp"

#include <dnn/hb_dnn.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace r680_vio {
namespace {
void Check(int rc, const char* op) {
  if (rc != 0) throw std::runtime_error(std::string(op) + ": " + std::to_string(rc));
}

// This X5 artifact exports contiguous float NCHW tensors. Validate both the
// layout and byte strides before reading; a mismatched binary must fail at load.
void CheckOutput(const hbDNNTensorProperties& p, int channels, int h, int w) {
  const auto& s = p.validShape;
  if (p.tensorType != HB_DNN_TENSOR_TYPE_F32 || p.tensorLayout != HB_DNN_LAYOUT_NCHW ||
      s.numDimensions != 4 || s.dimensionSize[0] != 1 || s.dimensionSize[1] != channels ||
      s.dimensionSize[2] != h || s.dimensionSize[3] != w ||
      p.stride[1] != 4*h*w || p.stride[2] != 4*w || p.stride[3] != 4)
    throw std::runtime_error("Unexpected HF-Net BPU output shape, layout or stride");
}

struct Task {
  hbDNNTaskHandle_t handle = nullptr;
  ~Task() { if (handle) hbDNNReleaseTask(handle); }
};

void DecodeScores(float* logits, HfNetRawOutput& raw) {
  const int cells = raw.grid_w * raw.grid_h;
  cv::Mat scores(65, cells, CV_32F, logits), mx, sum, probs(65, cells, CV_32F);
  cv::reduce(scores, mx, 0, cv::REDUCE_MAX);
  for (int c=0; c<65; ++c) cv::subtract(scores.row(c), mx, probs.row(c));
  cv::exp(probs, probs);
  cv::reduce(probs, sum, 0, cv::REDUCE_SUM);
  for (int c=0; c<64; ++c) cv::divide(probs.row(c), sum, probs.row(c));
  cv::Mat heat(raw.input_height, raw.input_width, CV_32F);
  for (int y=0; y<heat.rows; ++y) {
    auto* line = heat.ptr<float>(y);
    for (int x=0; x<heat.cols; ++x)
      line[x] = probs.ptr<float>((y%8)*8+x%8)[(y/8)*raw.grid_w+x/8];
  }
  // The published export does two passes of 9x9 max-pool NMS.
  static const cv::Mat kernel = cv::Mat::ones(9,9,CV_8UC1);
  cv::Mat peaks, pooled, suppressed;
  cv::dilate(heat, pooled, kernel);
  cv::compare(heat, pooled, peaks, cv::CMP_EQ);
  cv::dilate(peaks, suppressed, kernel);
  cv::Mat rest = heat.clone();
  rest.setTo(0,suppressed);
  cv::dilate(rest, pooled, kernel);
  cv::Mat mask = peaks | ((rest == pooled) & ~suppressed);
  raw.score_map.resize(heat.total());
  cv::Mat output(heat.size(), CV_32F, raw.score_map.data());
  output.setTo(0);
  heat.copyTo(output, mask);
}

class BpuModel final : public INeuralFeatureBackend {
 public:
  ~BpuModel() override {
    for (auto& t : outputs_) if (t.sysMem[0].virAddr) hbSysFreeMem(&t.sysMem[0]);
    if (input_.sysMem[0].virAddr) hbSysFreeMem(&input_.sysMem[0]);
    if (packed_) hbDNNRelease(packed_);
  }
  void Load(const OnnxBackendConfig& cfg) {
    w_=cfg.input_width; h_=cfg.input_height;
    const char* path=cfg.model_path.c_str();
    Check(hbDNNInitializeFromFiles(&packed_, &path, 1), "load HF-Net binary");
    const char** names=nullptr;
    int count=0;
    Check(hbDNNGetModelNameList(&names,&count,packed_), "model list");
    if (count!=1) throw std::runtime_error("Expected one HF-Net model");
    Check(hbDNNGetModelHandle(&net_,packed_,names[0]), "model handle");
    Check(hbDNNGetInputCount(&count,net_), "input count");
    if (count!=1) throw std::runtime_error("Expected one grayscale image");
    auto& p=input_.properties;
    Check(hbDNNGetInputTensorProperties(&p,net_,0), "input properties");
    const auto& s=p.validShape;
    if (p.tensorType!=HB_DNN_IMG_TYPE_Y || p.tensorLayout!=HB_DNN_LAYOUT_NHWC ||
        s.numDimensions!=4 || s.dimensionSize[0]!=1 || s.dimensionSize[1]!=h_ ||
        s.dimensionSize[2]!=w_ || s.dimensionSize[3]!=1 || p.stride[1]<w_)
      throw std::runtime_error("HF-Net BPU input does not match configured resolution");
    Check(hbSysAllocCachedMem(&input_.sysMem[0],p.alignedByteSize), "input allocation");
    std::memset(input_.sysMem[0].virAddr,0,p.alignedByteSize);
    Check(hbDNNGetOutputCount(&count,net_), "output count");
    if (count!=2 && count!=3) throw std::runtime_error("Expected two or three HF-Net outputs");
    for (int i=0;i<count;++i) {
      const char* name=nullptr;
      Check(hbDNNGetOutputName(&name,net_,i), "output name");
      auto& t=outputs_[i];
      Check(hbDNNGetOutputTensorProperties(&t.properties,net_,i), "output properties");
      std::string key(name);
      if (key=="detector") { det_=i; CheckOutput(t.properties,65,h_/8,w_/8); }
      else if (key=="local") { local_=i; CheckOutput(t.properties,256,h_/8,w_/8); }
      else if (key=="global_raw") { global_=i; CheckOutput(t.properties,4096,1,1); }
      else throw std::runtime_error("Unexpected HF-Net BPU output: "+key);
      Check(hbSysAllocCachedMem(&t.sysMem[0],t.properties.alignedByteSize), "output allocation");
    }
    if (det_<0 || local_<0 || (count==3 && global_<0)) throw std::runtime_error("Missing HF-Net output");
  }

  bool HasGlobalHead() const override { return global_>=0; }
  bool Infer(const cv::Mat& gray, HfNetRawOutput* out) override {
    return InferWithOptions(gray,out,true);
  }
  bool InferWithOptions(const cv::Mat& gray, HfNetRawOutput* out,bool compute_global) override {
    if (!out || gray.empty() || gray.type()!=CV_8UC1) return false;
    std::scoped_lock lock(mutex_);
    try {
      cv::Mat image(h_,w_,CV_8U,input_.sysMem[0].virAddr,input_.properties.stride[1]);
      cv::resize(gray,image,image.size(),0,0,cv::INTER_LINEAR);
      cv::bitwise_xor(image,cv::Scalar(128),image);
      Check(hbSysFlushMem(&input_.sysMem[0],HB_SYS_MEM_CACHE_CLEAN),"flush input");
      hbDNNInferCtrlParam ctrl{};
      HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&ctrl);
      auto* outputs=outputs_.data();
      Task task;
      Check(hbDNNInfer(&task.handle,&outputs,&input_,net_,&ctrl),"BPU inference");
      Check(hbDNNWaitTaskDone(task.handle,0),"BPU wait");
      auto data=[&](int i){
        auto& mem=outputs_[i].sysMem[0];
        Check(hbSysFlushMem(&mem,HB_SYS_MEM_CACHE_INVALIDATE),"invalidate output");
        return reinterpret_cast<float*>(mem.virAddr);
      };
      HfNetRawOutput raw;
      raw.input_width=w_; raw.input_height=h_; raw.grid_w=w_/8; raw.grid_h=h_/8;
      DecodeScores(data(det_),raw);
      const int cells=raw.grid_w*raw.grid_h;
      cv::Mat local(raw.local_dim,cells,CV_32F,data(local_)), norms;
      cv::reduce(local.mul(local),norms,0,cv::REDUCE_SUM);
      cv::max(norms,1e-12,norms);
      cv::sqrt(norms,norms);
      raw.local_desc_map.resize(local.total());
      cv::Mat normalized(local.size(),CV_32F,raw.local_desc_map.data());
      for (int c=0;c<raw.local_dim;++c) cv::divide(local.row(c),norms,normalized.row(c));
      if (compute_global && HasGlobalHead()) {
        const auto* g=data(global_);
        raw.global_desc_raw.assign(g,g+raw.global_dim);
        auto vec=cv::Mat(raw.global_desc_raw);
        vec /= std::max(cv::norm(vec),1e-6);
      }
      *out=std::move(raw);
      return true;
    } catch (const std::exception& e) {
      std::fprintf(stderr,"HF-Net X5 inference failed: %s\n",e.what());
      return false;
    }
  }
 private:
  int w_=0,h_=0,det_=-1,local_=-1,global_=-1;
  hbPackedDNNHandle_t packed_=nullptr;
  hbDNNHandle_t net_=nullptr;
  hbDNNTensor input_{};
  std::array<hbDNNTensor,3> outputs_{};
  std::mutex mutex_;
};
}  // namespace

std::shared_ptr<INeuralFeatureBackend> LoadX5HfNet(const OnnxBackendConfig& cfg) {
  auto model=std::make_shared<BpuModel>();
  model->Load(cfg);
  std::fprintf(stderr,"HF-Net inference backend: RDK X5 BPU (hbDNN), %dx%d\n",
               cfg.input_width,cfg.input_height);
  return model;
}
}  // namespace r680_vio
