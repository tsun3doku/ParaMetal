#pragma once

#include "../../cuda/FragmentQuery.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace cfd {

struct CFDStreamlineLaunch {
    fragmentQuery::DeviceFragmentGeometry geometry{};
    const uint32_t *fragmentToFluid = nullptr;
    const float4 *seeds = nullptr;
    const uint32_t *seedFragments = nullptr;
    const float4 *velocity = nullptr;
    const float4 *gradients = nullptr;
    const float4 *centroids = nullptr;
    float4 *outVertices = nullptr;
    uint32_t seedCount = 0;
    uint32_t fluidNodeCount = 0;
    uint32_t maxSegmentsPerLine = 256;
    float stepLength = 0.0f;
};

bool launchCFDStreamlines(
    const CFDStreamlineLaunch &input,
    cudaStream_t stream);

} // namespace cfd
