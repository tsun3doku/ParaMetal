#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#include <glm/glm.hpp>

#include "../../../../cuda/SubcycleTimestep.cuh"

namespace cfd::timeIntegration {

constexpr uint32_t SspRk33StageCount = 3u;

constexpr float SspRk33Weights[SspRk33StageCount] = {
    1.0f,
    0.25f,
    2.0f / 3.0f,
};

bool launchSspRk33Stage(
    uint32_t count,
    const glm::vec4* initial,
    glm::vec4* stage,
    const glm::vec4* rhs,
    const cudaSubcycle::SubcycleTimestep* timestep,
    float weight,
    cudaStream_t stream);

} // namespace cfd::timeIntegration
