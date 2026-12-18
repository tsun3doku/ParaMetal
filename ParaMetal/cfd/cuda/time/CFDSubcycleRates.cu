#include "CFDSubcycleRates.cuh"

#include "../../CFDGpuStructs.hpp"
#include "../../../cuda/CudaCheck.cuh"

#include <cmath>

namespace cfd::subcycleRates {

constexpr uint32_t RateBlockSize = 256u;

__global__ void computeCellRatesKernel(
    uint32_t cellCount,
    const uint32_t* __restrict__ incidenceOffsets,
    const uint32_t* __restrict__ incidenceFaces,
    const float* __restrict__ faceFlux,
    const float* __restrict__ viscousRateInput,
    const float* __restrict__ cellVolumes,
    float viscosity,
    float advectiveCfl,
    float viscousCfl,
    float* __restrict__ cellRates,
    uint32_t* __restrict__ invalidFlag) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;
    const double volume = double(cellVolumes[cell]);
    const double viscousRate = double(viscousRateInput[cell]);
    if (!(volume > 0.0) || !isfinite(volume) || !isfinite(viscousRate) || viscousRate < 0.0) {
        cellRates[cell] = 0.0f;
        atomicOr(invalidFlag, 1u);
        return;
    }

    double outgoingFlux = 0.0;
    const uint32_t begin = incidenceOffsets[cell];
    const uint32_t end = incidenceOffsets[cell + 1u];
    for (uint32_t incidence = begin; incidence < end; ++incidence) {
        const uint32_t entry = incidenceFaces[incidence];
        const uint32_t face = incidenceFaceIndex(entry);
        const double outward = incidenceIsNegative(entry)
            ? -double(faceFlux[face])
            : double(faceFlux[face]);
        if (!isfinite(outward)) {
            cellRates[cell] = 0.0f;
            atomicOr(invalidFlag, 1u);
            return;
        }
        outgoingFlux += fmax(outward, 0.0);
    }

    const double advectiveRate = outgoingFlux / volume;
    const double viscousContribution = double(viscosity) * viscousRate;
    if (!(advectiveCfl > 0.0f) || !isfinite(advectiveCfl) ||
        !(viscousCfl > 0.0f) || !isfinite(viscousCfl)) {
        cellRates[cell] = 0.0f;
        atomicOr(invalidFlag, 1u);
        return;
    }
    const double normalizedAdvective = advectiveRate / double(advectiveCfl);
    const double normalizedViscous = viscousContribution / double(viscousCfl);
    cellRates[cell] = float(normalizedAdvective + normalizedViscous);
}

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
    cudaStream_t stream) {
    if (cellCount == 0u || incidenceOffsets == nullptr ||
        incidenceFaces == nullptr || faceFlux == nullptr ||
        viscousRateInput == nullptr ||
        cellVolumes == nullptr || cellRates == nullptr ||
        invalidFlag == nullptr) {
        return;
    }
    const uint32_t blocks = (cellCount + RateBlockSize - 1u) / RateBlockSize;
    computeCellRatesKernel<<<
        blocks, RateBlockSize, 0u, stream>>>(
        cellCount, incidenceOffsets, incidenceFaces,
        faceFlux, viscousRateInput, cellVolumes, viscosity, advectiveCfl,
        viscousCfl, cellRates, invalidFlag);
}

} // namespace cfd::subcycleRates
