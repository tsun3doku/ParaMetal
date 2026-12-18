#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace cfd::subcycleRates {

void launchComputeCellRates(
    uint32_t cellCount,
    const uint32_t* incidenceOffsets,
    const uint32_t* incidenceFaces,
    const float* faceFlux,
    const float* viscousRateInput,
    const float* cellVolumes,
    float viscosity,
    float advectiveCfl,
    float viscousCfl,
    float* cellRates,
    uint32_t* invalidFlag,
    cudaStream_t stream);

} // namespace cfd::subcycleRates
