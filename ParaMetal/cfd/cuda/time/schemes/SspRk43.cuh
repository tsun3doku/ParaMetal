#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#include <glm/glm.hpp>

#include "../../../../cuda/SubcycleTimestep.cuh"

namespace cfd::timeIntegration {

constexpr uint32_t SspRk43StageCount = 4u;

constexpr float SspRk43Weights[SspRk43StageCount] = {
    1.0f,
    1.0f,
    1.0f / 3.0f,
    1.0f,
};

constexpr float SspRk43StabilityFactor = 1.5f;

bool launchSspRk43Stage(
    uint32_t count,
    const glm::vec4* initial,
    glm::vec4* stage,
    const glm::vec4* rhs,
    const cudaSubcycle::SubcycleTimestep* timestep,
    float weight,
    cudaStream_t stream);

} // namespace cfd::timeIntegration
