#pragma once
#include <memory>
#include "r680_vio/common/config.hpp"
#include "r680_vio/frontend/feature_frontend.hpp"

namespace r680_vio {
// Left-image HF-Net associations and sparse normalized intensity search in both eyes.
// The direct mode never instantiates an optical-flow tracker.
std::unique_ptr<IFeatureFrontend> MakeHfDirect(const VioConfig& config,
                                               std::shared_ptr<INeuralFeatureBackend> backend);
}  // namespace r680_vio
